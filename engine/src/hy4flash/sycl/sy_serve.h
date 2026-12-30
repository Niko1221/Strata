// sy_serve.h - the `strata-hy4 --serve` front end of the Intel Arc (SYCL) runner: Strata's engine line protocol over Runner.
// SYCL port of the HY4-STRIX hy4_serve.hip.h (f-hy4-dfly2 a70c0e8fc); protocol: phaseA-tests/hy4/HY4-INTEGRATION-DESIGN.md section 1.
//
//   stdout, at start:        INFO engine=... arch=hy4flash ... drafter=dfly2|off draft_window=N   then exactly one   READY <max_context> stop
//   stdin, per request:      GEN <max_new> [temperature=F top_p=F top_k=N min_p=F penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N seed=N] <id>,<id>,...
//   stdout, per request:     [RESUME n]  PP <read> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)  DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <acc> <off> <reused>
//   stdin, any time:         STOP (end the running request at the next token / chunk boundary: DONE ... cancel)   QUIT (or EOF: free the GPU and exit)
// Only protocol lines go to stdout; everything else goes to stderr. Each GEN reads its whole prompt (no session kept) unless --session-reuse 1: then a prompt that extends the tokens whose
// KV is resident exactly reads only the rest and says RESUME n. Images are not read by this engine yet (`image=` keys are answered with ERR image: ...; --info says images=0).
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>

#include "hy4_session_g3g4.h"
#include "sy_convcache_3tier.h"
#include "sy_spec.h"

namespace hy4s {

// Lightweight zero-VRAM RAM SWA-ring prompt-end checkpoint for SYCL (mirrors HIP ConvCache RAM rewind):
// saves all 30 SWA rings at prompt-end `ck_pos` so long replies or client edits never force a full RESUME 0!
struct SySwaCheckpoint {
    int ring = 0, window = 512, kv_fmt = KV_FP16, ck_pos = -1;
    std::vector<int> swa_layers;
    std::vector<uint8_t> buf;

    void init(const Runner& r) {
        ring = r.ring;
        window = r.c.window;
        kv_fmt = r.kv_fmt;
        ck_pos = -1;
        swa_layers.clear();
        for (int il = 0; il < r.c.n_layers; ++il)
            if (r.c.is_swa[il]) swa_layers.push_back(il);
        const size_t ring_b = mla_cache_bytes_fmt(ring, kv_fmt);
        buf.resize(swa_layers.size() * ring_b);
    }
    bool ready() const { return !swa_layers.empty() && !buf.empty(); }
    int rewind_limit() const { return std::max(0, ring - window - 32); }
    int start_for(int lcp, int P, int T0, const std::vector<hy4::ImageSpan>& spans) const {
        if (P <= 0 || lcp <= 0) return -1;
        int s = hy4::align_prefix_for_images(std::min(lcp, P), spans, T0, 4);
        if (s <= 0 || P - s > rewind_limit()) return -1;
        return s;
    }
    void save(const Runner& r, int pos) {
        if (!ready()) return;
        wait();
        const size_t ring_b = mla_cache_bytes_fmt(ring, kv_fmt);
        for (size_t k = 0; k < swa_layers.size(); ++k) {
            d2h(buf.data() + k * ring_b, r.kcache[swa_layers[k]], ring_b);
        }
        wait();
        ck_pos = pos;
    }
    void restore(Runner& r) const {
        if (!ready()) return;
        wait();
        const size_t ring_b = mla_cache_bytes_fmt(ring, kv_fmt);
        for (size_t k = 0; k < swa_layers.size(); ++k) {
            h2d(r.kcache[swa_layers[k]], buf.data() + k * ring_b, ring_b);
        }
        wait();
    }
};

struct ServeOpts {
    std::string model, engram, draft_model;
    int max_ctx = 131072;
    int chunk = 1024;
    int index_topk = 2048;
    int threads = 6;
    int gx_mb = 384;
    int kv_host_above = 24000;
    int kv_host_above_cli = -1;
    int kv_resident = -1;  // --kv-resident <cells>: -1=auto, 0=off, >0=hot VRAM window cells
    int kv_fmt = KV_FP16;
    bool kv_explicit = false;
    float route_prior = 0.0f;
    std::string expert_mask_path;
    std::string expert_stats_out;
    double vram_experts_gb = -1.0;  // < 0: auto from free VRAM
    double ram_experts_gb = -1.0;   // < 0: auto from RAM budget
    bool hi_act = false;
    bool no_index = false, no_engram = false;
    bool session_reuse = false;
    std::string cc_dir;         // C5: --session-cache-dir / --conversation-cache-dir (empty=auto default-ON, "off"=disabled)
    double cc_gib = 32.0;       // --session-cache-max-gib / --conversation-cache-gib
    int cc_ssd_slots = 64;      // --session-cache-slots
    double cc_ram_mib = -1.0;   // --conversation-cache-mib (-1=auto from free RAM)
    int cc_ram_slots = 4;       // --conversation-cache-slots
    int cc_min = 256;           // --conversation-cache-min-tokens
    std::string draft = "auto";
    bool spec_k_explicit = false;
    std::string vision;
    VisionMode vision_mode = VisionMode::Auto;
    int64_t image_max_pixels = 1048576;
    bool vision_requested = false;
    int primary_gpu = 0;
    std::vector<int> peer_devs;
    SpecCfg spec;
};

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// ---- stdin on its own thread: STOP is seen while a request runs
class LineInput {
public:
    std::atomic<bool> stop{false};
    void start() {
        th_ = std::thread([this] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    stop.store(true);
                    continue;
                }
                std::lock_guard<std::mutex> lk(m_);
                q_.push_back(line);
                cv_.notify_one();
            }
            std::lock_guard<std::mutex> lk(m_);
            eof_ = true;
            cv_.notify_all();
        });
        th_.detach();
    }
    bool next(std::string& out) {  // false at EOF with nothing left
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [this] { return !q_.empty() || eof_; });
        if (q_.empty()) return false;
        out = q_.front();
        q_.pop_front();
        return true;
    }

private:
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::string> q_;
    bool eof_ = false;
};

struct GenReq {
    int max_new = 0;
    SampleOpts s;
    std::vector<int32_t> ids;
    std::vector<std::string> images;
    bool prefill_only = false;
    bool cache_prompt = true;
    bool preserve_reply = true;  // G3: exact reply-token preservation across BPE re-tokenization (default ON)
};

inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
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
        err = "expected: GEN <max_new> [key=value ...] <ids>";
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
        // I13: Lift hardcoded top-64 truncation! top_k <= 0 means disabled (full vocab); top_k > 0 is honored verbatim.
        else if (key == "top_k") { const int tk = (int)d; r.s.top_k = (tk <= 0) ? 0 : tk; }
        else if (key == "min_p") r.s.min_p = (float)d;
        else if (key == "penalty_repeat") r.s.rep = (float)d;
        else if (key == "penalty_freq") r.s.freq = (float)d;
        else if (key == "penalty_present") r.s.pres = (float)d;
        else if (key == "penalty_last_n") r.s.last_n = (int)d;
        else if (key == "seed") r.s.seed = (uint64_t)strtoull(val.c_str(), nullptr, 10);
        else if (key == "prefill") r.prefill_only = d != 0;
        else if (key == "cache_prompt") r.cache_prompt = (val != "0");
        else if (key == "preserve_reply") r.preserve_reply = (val != "0");
        else if (key == "image") r.images.push_back(hy4::pct_decode(val));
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

// I13: Exact host sampling sharing single-source-of-truth compute_dist_full (supports full-vocab top_k=0 and arbitrary top_k!).
inline int sample_host(const float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    SparseDist dist;
    compute_dist_full(lg, V, s, hist, dist);
    return sample_from_dist(dist, rng);
}

// I17: Exact full-vocab finite check (checks EVERY logit in [0, V), zero stride-97 blind spots!).
inline bool finite_row(const float* lg, int V) {
    return finite_logits_full(lg, V);
}

// I14: Decide prefill slice width for `[done, T0)`: restrict 512-tok slicing STRICTLY to chunks
// containing uncached image tokens (NOT subsequent pure-text turns or text chunks after an image!).
inline int prefill_chunk_for_position(int done, int T0, int base_tc,
                                      bool has_uncached_images,
                                      const std::vector<hy4::ImageSpan>& spans) noexcept {
    if (!has_uncached_images) return base_tc;
    const int end_full = std::min(T0, done + base_tc);
    for (const auto& sp : spans) {
        if (sp.start < end_full && (sp.start + sp.n) > done) {
            return std::min(base_tc, 512);
        }
    }
    return base_tc;
}

inline bool manifest_has_drafter(const hy4::Manifest& m) {
    return m.T.count("model.dfly_layers.0.self_attn.q_a_proj.weight") && m.T.count("model.dfly_layers.hidden_correction.gate_proj.weight");
}

// ---- the loop
inline int hy4s_serve_main(const ServeOpts& o) {
    try {
        auto dev = Q().get_device();
        fprintf(stderr, "[gpu] %s, %.2f GiB (runtime: %s)\n", dev.get_info<sycl::info::device::name>().c_str(), dev.get_info<sycl::info::device::global_mem_size>() / 1073741824.0,
                dev.get_platform().get_info<sycl::info::platform::name>().c_str());
        print_non_xe2_telemetry_if_needed();  // I15: clear Alchemist/A770 fallback banner
        SyModel g;
        std::string err;
        const double t_load0 = now_s();
        if (!g.load(o.model, err)) {
            proto("ERR cannot load %s: %s", o.model.c_str(), err.c_str());
            return 1;
        }
        // F13 + I6: Strictly honor `--draft off` (never auto-discover DFly!) and never reserve dead `sy_mtp42`!
        const bool has_strata_dfly2 = !g.is_gguf && manifest_has_drafter(g.man);
        const DraftResolution dres = resolve_draft_selection(o.draft, o.draft_model, o.model, g.is_gguf, has_strata_dfly2, o.chunk);
        if (!dres.error.empty()) {
            proto("ERR %s", dres.error.c_str());
            return 2;
        }
        const std::string& resolved_dfly21 = dres.resolved_dfly21;
        const bool has_dfly21 = g.is_gguf && !resolved_dfly21.empty();
        const bool want_dfly = dres.want_dfly;
        const int max_ctx = o.max_ctx;
        hy4::CpuExperts ucx;
        SyVramExpertCache vcache;
        SyPeerExperts peers;
        SyGgufExperts gexp;
        Runner r(g, ucx, max_ctx, std::max(o.chunk, 1), want_dfly ? 8 : 1);
        r.index_topk = o.index_topk;
        r.index_on = o.no_index ? 0 : 1;
        r.kv_fmt = o.kv_fmt;
        // Zero-env default: enable Tiled ESIMD Q8_0 MLA KV on Xe2 < 36 GiB GGUF unless user explicitly pinned --kv / STRATA_HY4_FLASH_KV!
        if (!o.kv_explicit && g.is_gguf && dev_caps().is_xe2_plus && dev_caps().global_mem < (36ull << 30)) {
            r.kv_fmt = KV_Q8_0;
        }
        // I12: Size-based default_kv_host_above_for_vram using finalized kv_fmt and consistent 21 GiB threshold (fixes 24 GB B60!).
        r.kv_host_above = (o.kv_host_above_cli >= 0) ? o.kv_host_above : default_kv_host_above_for_vram(dev_caps().global_mem, r.kv_fmt);
        if (o.kv_host_above_cli < 0 && r.kv_fmt == KV_Q8_0 && dev_caps().global_mem >= kVram24GbFloorBytes) {
            r.kv_host_above = std::max(r.kv_host_above, 262144);
        }
        r.kv_host_above_cli = o.kv_host_above_cli;
        r.kv_resident_req = o.kv_resident;
        r.route_prior_lambda = o.route_prior;
        r.expert_act = 1;
        if (!r.init(o.no_engram ? std::string("__NONE__") : o.engram, err)) {
            proto("ERR init: %s", err.c_str());
            return 1;
        }
        strata::hy4_flash::ExpertMask emask;
        if (!o.expert_mask_path.empty()) {
            if (!emask.load_file(o.expert_mask_path, 41, 512, 16, err)) {
                proto("ERR expert-mask: %s", err.c_str());
                return 2;
            }
            r.init_expert_mask_bias(emask);
            fprintf(stderr, "[expert-mask] loaded %s: %lld/%lld masked (%.1f%%)\n",
                    o.expert_mask_path.c_str(), (long long)emask.masked_count(),
                    (long long)emask.total_experts(), emask.masked_fraction() * 100.0);
        }
        DFly2 df(r);
        bool use_spec = false;
        if (want_dfly) {
            const bool ok_df = has_dfly21 ? df.init_gguf(resolved_dfly21, err) : df.init(err);
            if (ok_df) use_spec = true;
            else if (o.draft == "dfly2" || o.draft == "dfly21") {
                proto("ERR --draft %s: %s", o.draft.c_str(), err.c_str());
                return 2;
            }
        }
        // Size VRAM expert cache + unified CPU expert pool AFTER trunk/KV/drafter are allocated!
        const size_t gx_reserve = (!g.is_gguf && o.gx_mb > 0) ? ((size_t)o.gx_mb * 2 / 3 + 220) * (1ull << 20) : 0;
        const size_t host_oh = r.kv_host_bytes + g.host_bytes_total + ((size_t)std::max(o.gx_mb, 0) << 20) + (640ull << 20);
        if (g.is_gguf) {
            if (!gexp.init(g.gguf, o.threads, o.vram_experts_gb, o.ram_experts_gb, gx_reserve, host_oh, err, 1400, o.peer_devs,
                           emask.active() ? &emask : nullptr)) {
                proto("ERR gguf-experts: %s", err.c_str());
                return 1;
            }
            r.gguf_exp = &gexp;
        } else {
            if (!setup_experts_unified(o.model, o.threads, o.vram_experts_gb, o.ram_experts_gb, gx_reserve, host_oh, o.hi_act, vcache, ucx, err, o.peer_devs, &peers)) {
                proto("ERR experts: %s", err.c_str());
                return 1;
            }
            r.vcache = vcache.active() ? &vcache : nullptr;
            r.peers = peers.active() ? &peers : nullptr;
        }
        GpuExperts gxe;
        if (!g.is_gguf && o.gx_mb > 0) {
            std::string gerr;
            try {
                if (gxe.init_unified(o.model, &ucx, r.vcache, (size_t)o.gx_mb << 20, r.Tc, gerr, o.threads)) {
                    r.gx = &gxe;
                    r.gx_min_T = 32;
                } else {
                    fprintf(stderr, "[gpu-experts] disabled: %s\n", gerr.c_str());
                }
            } catch (const sycl::exception& e) {
                fprintf(stderr, "[gpu-experts] disabled: %s\n", e.what());
            }
        }
        std::unique_ptr<Spec> spec;
        int eff_k = o.spec.K;
        if (use_spec) {
            SpecCfg sc = o.spec;
            if (df.is_v21 && !o.spec_k_explicit) {
                // RAM/SSD expert offload: K=3 avoids multiplying CPU/SSD miss I/O; VRAM-resident (>=70% across primary+peers): K=7!
                const bool offload_heavy = gexp.active() && ((gexp.vram_slots() + gexp.peer_slots()) * 10 < 7 * 41 * 512);
                sc.K = offload_heavy ? 3 : 7;
            }
            eff_k = sc.K;
            spec.reset(new Spec(r, df, sc));
            spec_set_batch_invariant();
        }
        const std::string peer_desc = peers.active() ? peers.describe() : gexp.peer_describe();
        fprintf(stderr, "[load] total %.1f s, GPU%d allocated %.2f GiB of %.2f GiB%s%s\n", now_s() - t_load0,
                o.primary_gpu,
                (dev_bytes_allocated() + (r.gx ? gxe.device_bytes() : 0)) / 1073741824.0, dev_caps().global_mem / 1073741824.0,
                !peer_desc.empty() ? ", peers: " : "", peer_desc.c_str());
        // G3: load lightweight token_id -> decoded byte piece table for exact reply-token preservation
        hy4::VocabTable vocab;
        hy4::ReplyTokenLedger reply_ledger;
        const bool g3_env_on = hy4::exact_reply_tokens_env_on();
        if (g3_env_on && vocab.load_from_model_file(o.model)) {
            fprintf(stderr, "[g3] exact reply-token preservation ready (%d vocab pieces)\n", vocab.size());
        }
        // pictures need the Vision shard (mmproj-Hy4.1-flash-bf16.gguf or Hy4-Flash-Vision.strata): probe it now (cheap, no GPU)
        bool images_ok = false;
        hy4::VisionShardInfo vprobe_info;
        VisionEncoder venc;
        VisionCtx vctx;
        if (!o.vision.empty()) {
            std::string verr;
            bool vis_is_gguf = false;
            if (vision_probe_any(o.vision, vprobe_info, vis_is_gguf, verr)) images_ok = true;
            else fprintf(stderr, "[vision] disabled: %s\n", verr.c_str());
        }
        // C5: Unified 3-Tier Session Offloading (VRAM <-> Host RAM LRU <-> NVMe SSD STHY4PK2), default-ON with 0 user env vars!
        SyConvCache3Tier cc;
        const auto hram_cc = v3::query_host_ram_info_v3();
        const double avail_ram_gb = hram_cc.avail_ram_bytes > 0 ? (double)hram_cc.avail_ram_bytes / 1073741824.0 : -1.0;
        cc.init(r, o.cc_dir, o.cc_gib, o.cc_ssd_slots, o.cc_ram_mib, o.cc_ram_slots, o.cc_min, o.model,
                strata::hy4_flash::SessionDiskStore::kDefaultMinFreeBytes, avail_ram_gb);
        cc.set_ram_admit([](std::size_t need_bytes) -> bool {
            const auto hr = v3::query_host_ram_info_v3();
            if (hr.avail_ram_bytes == 0) return true;
            return hr.avail_ram_bytes >= (2ull << 30) + need_bytes;
        });
        fprintf(stderr, "%s\n", cc.telemetry_info_line().c_str());
        const bool reuse = o.session_reuse || cc.on;
        const int V = r.c.vocab, EOS = r.c.eos, EOT = 120008;
        std::vector<int32_t> tok;
        tok.reserve((size_t)max_ctx + 16);      // real model token IDs [0, V): the Engram prefetch thread reads it
        std::vector<int32_t> key_tok;           // G4 prefix-matching keys: text tokens verbatim, image positions = synthetic hash IDs >= V
        key_tok.reserve((size_t)max_ctx + 16);
        std::vector<strata::hy4_flash::SessionImageSpan> live_img_spans;
        int fwd = 0;                            // positions whose KV is resident (tok[0, fwd) went through forward_chunk)
        bool dirty = false;
        std::vector<float> hl((size_t)V);
        std::string base = o.model;
        size_t sl = base.find_last_of("/\\");
        if (sl != std::string::npos) base = base.substr(sl + 1);
        const char* drafter_name = use_spec ? (df.is_v21 ? "dfly2.1" : "dfly2") : "off";
        const int draft_win = use_spec ? eff_k : 0;
        print_hy4_active_features(g, r, drafter_name, draft_win);
        print_hy4_v2_active_features(g, r, drafter_name, draft_win);
        print_hy4_v3_active_features(g, r, drafter_name, draft_win, cc.on);
        print_hy4_pp_turbo_active_features(g, r);
        print_hy4_w0123_active_features(r, drafter_name);
        proto("INFO engine=hy4-serve-sycl-0 arch=hy4flash backend=sycl format=%s model=%s layers=%d vocab=%d chunk=%d session_reuse=%d session_3tier_spill=%d drafter=%s draft_window=%d images=%d kv_resident=%d g3_exact_reply=%d g4_image_reuse=1",
              g.is_gguf ? "gguf" : "strata", base.c_str(), r.c.n_layers, V,
              r.Tc, reuse ? 1 : 0, cc.ssd_on ? 1 : 0, drafter_name, draft_win, images_ok ? 1 : 0,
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
            // pictures (protocol 1.6b): image=<path> keys, one per image-pad token of the ids. Decode + resize the pictures (CPU), expand each pad to its run, tell serve with IMG lines.
            r.vis = nullptr;
            vctx.release();
            const bool has_images = !q.images.empty();
            const double t_req = now_s();
            const hy4::VitCfg active_vcfg = images_ok ? vprobe_info.c : hy4::VitCfg();
            std::vector<hy4::ImageRec> recs;
            std::vector<uint64_t> img_hashes;
            std::vector<int32_t> key_ids;
            std::vector<hy4::ImageSpan> req_spans;
            hy4::RopePos req_pos;
            if (has_images) {
                std::string ierr;
                if (!images_ok) {
                    proto("ERR image: this engine was started without the Vision shard (--vision Hy4-Flash-Vision.strata)");
                    continue;
                }
                bool bad = false;
                for (const std::string& f : q.images) {
                    hy4::ImageRec rc;
                    if (!hy4::prepare_picture(f, active_vcfg.min_pixels, o.image_max_pixels, rc, ierr)) {
                        bad = true;
                        break;
                    }
                    img_hashes.push_back(hy4::hash_image_rec(rc, active_vcfg, o.image_max_pixels));
                    recs.push_back(std::move(rc));
                }
                std::vector<int32_t> ex;
                if (bad || !hy4::expand_image_pads(q.ids, active_vcfg.image_token, recs, ex, ierr)) {
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
                q.ids.swap(ex);
                if (!hy4::build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
                for (size_t i = 0; i < recs.size(); ++i) proto("IMG %zu %d", i + 1, hy4::image_token_count(recs[i].h, recs[i].w));
            } else {
                if (std::find(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token) != q.ids.end()) {
                    proto("ERR image: 0 files for %d image placeholders", (int)std::count(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token));
                    continue;
                }
                key_ids = q.ids;
            }
            // G3: canonicalize re-tokenized assistant replies back to exact original generated tokens BEFORE prefix matching!
            if (g3_env_on && q.preserve_reply && vocab.ready()) {
                int replaced_toks = 0;
                const size_t max_prompt = max_ctx > 1 ? static_cast<size_t>(max_ctx - 1) : 0u;
                const int splices = reply_ledger.canonicalize(q.ids, key_ids, vocab, V, &replaced_toks, max_prompt);
                if (splices > 0) {
                    fprintf(stderr, "[g3] preserved exact reply tokens (%d span(s), %d re-tokenized tokens canonicalized)\n", splices, replaced_toks);
                    if (has_images) {
                        std::string ierr;
                        if (!hy4::build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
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
            // G4 + C5 3-tier KV reuse: Tier-1 live VRAM/host -> Tier-2 RAM LRU -> Tier-3 NVMe SSD (STHY4PK2)!
            std::vector<strata::hy4_flash::SessionImageSpan> prompt_img_spans;
            prompt_img_spans.reserve(req_spans.size());
            for (size_t i = 0; i < req_spans.size(); ++i) {
                const uint64_t ih = (i < img_hashes.size()) ? img_hashes[i] : 0ull;
                prompt_img_spans.push_back(strata::hy4_flash::SessionImageSpan{req_spans[i].start, req_spans[i].n, ih});
            }
            int start = 0;
            bool from_ck = false;
            if (reuse && q.cache_prompt && fwd > 0 && (int)key_tok.size() >= fwd) {
                int lcp = 0;
                const int lim = std::min(fwd, T0);
                while (lcp < lim && key_tok[lcp] == key_ids[lcp]) ++lcp;
                if (lcp == fwd && fwd < T0) {
                    start = hy4::clamp_prefix_for_images(fwd, req_spans, T0);
                    if (start < fwd) start = hy4::align_prefix_for_images(start, req_spans, T0, 4);
                } else if (lcp >= 4) {
                    const int s_live_cand = hy4::align_prefix_for_images(lcp, req_spans, T0, 4);
                    const int s_live = (s_live_cand > 0 && std::max(0, s_live_cand - r.c.window + 1) >= std::max(0, fwd - r.ring)) ? s_live_cand : -1;
                    const int s_ck = (cc.rewind_on && cc.ck_pos > 0 && cc.ck_pos <= fwd)
                                         ? cc.start_for(lcp, cc.ck_pos, T0, prompt_img_spans)
                                         : -1;
                    if (s_live > 0 && s_live >= s_ck) start = s_live;
                    else if (s_ck > 0) {
                        start = s_ck;
                        from_ck = true;
                    }
                }
            }
            SyConvCache3Tier::Pick pk;
            if (cc.on && q.cache_prompt) {
                pk = cc.best(key_ids, prompt_img_spans, start);
                if (pk.valid()) {
                    pk.start = hy4::clamp_prefix_for_images(pk.start, req_spans, T0);
                    pk.start = (pk.start / 4) * 4;
                    if (pk.start <= start + 64) pk = SyConvCache3Tier::Pick();
                }
            }
            const bool same_conv = start > 0 && (cc.ck_pos > 0 ? start >= cc.ck_pos - 64 : fwd - start <= 512);
            if (cc.on && dirty && fwd >= cc.min_tokens && (pk.valid() || !same_conv)) {
                cc.park(r, key_tok, fwd,
                        [](void* h, const void* d, size_t n) { d2h(h, d, n); },
                        []() { wait(); },
                        pk.id, live_img_spans);
                dirty = false;
            }
            if (pk.valid()) {
                std::string cerr;
                if (cc.restore(r, pk,
                               [](void* d, const void* h, size_t n) { h2d(d, h, n); },
                               []() { wait(); },
                               cerr)) {
                    start = pk.start;
                    from_ck = false;
                    fprintf(stderr, "[session-3tier] restored %d tokens from %s\n",
                            start, pk.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd ? "NVMe SSD" : "Host RAM");
                } else {
                    fprintf(stderr, "[session-3tier] restore failed (%s); falling back to start=%d\n", cerr.c_str(), start);
                }
            } else if (from_ck) {
                cc.restore_swa_checkpoint(r, [](void* d, const void* h, size_t n) { h2d(d, h, n); }, []() { wait(); });
            }
            if (start == 0 || pk.valid()) cc.ck_pos = -1;
            // G4 Vision setup AFTER `start` is chosen: skip ViT encoding for already-cached pictures while preserving 3D mRoPE `pos.delta`!
            if (has_images) {
                std::string ierr;
                const int need_enc = hy4::count_uncached_images(req_spans, start);
                if (need_enc > 0) {
                    venc.cancel = &in.stop;
                    if (!venc.load(o.vision, ierr, o.vision_mode)) {
                        if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                        if (in.stop.load()) {
                            proto("DONE 0 %d %.1f 0.0 cancel", T0, (now_s() - t_req) * 1000.0);
                            continue;
                        }
                        proto("ERR image: %s", ierr.c_str());
                        continue;
                    }
                }
                int encoded_pics = 0;
                if (!vctx.setup_for_resume(need_enc > 0 ? &venc : nullptr, q.ids, recs, start, r.Tc, active_vcfg.image_token, ierr, &encoded_pics)) {
                    if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                    if (in.stop.load()) {
                        proto("DONE 0 %d %.1f 0.0 cancel", T0, (now_s() - t_req) * 1000.0);
                        continue;
                    }
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
                if (encoded_pics > 0) {
                    fprintf(stderr, "[vision] %d/%zu picture(s) encoded (%d image rows, %zu cached) in %.2f s\n",
                            encoded_pics, recs.size(), vctx.n_rows, recs.size() - (size_t)encoded_pics, vctx.t_encode);
                } else {
                    fprintf(stderr, "[vision] G4 reused all %zu picture(s) from KV prefix (RESUME %d, pos.delta=%d, 0 ms ViT)\n",
                            recs.size(), start, vctx.pos.delta);
                }
                r.vis = &vctx;
            }
            tok.assign(q.ids.begin(), q.ids.end());
            key_tok.assign(key_ids.begin(), key_ids.end());
            live_img_spans = prompt_img_spans;
            fwd = start;
            if (r.gguf_engram_ready) {
                r.gguf_eng.cancel_all();
                r.gguf_eng.advance_carry(tok.data(), start);
            }
            if (start > 0) proto("RESUME %d", start);
            std::mt19937_64 rng(q.s.seed ? q.s.seed : std::random_device{}());
            const double t0 = has_images ? t_req : now_s();  // the prompt time of a picture request includes the picture encoding
            int done = start;
            bool cancelled = false, failed = false;
            // I14: Restrict 512-tok slicing & Layer-Major exclusion STRICTLY to turns with uncached images!
            // Subsequent pure-text turns in a chat containing earlier cached images run at full r.Tc / Layer-Major!
            const bool has_uncached_images = has_images && vctx.n_rows > 0;
            const bool use_layer_major = (!has_uncached_images && (T0 - start) > r.Tc && g.is_gguf &&
                                          gexp.active() && gexp.all_layers_raw_v2() && !gexp.has_peers());
            if (use_layer_major) {
                int last_T = 0;
                auto prog_cb = [&](int cur_done, int tot) -> bool {
                    done = cur_done;
                    fwd = done;
                    const bool last = (done == tot);
                    if (last) {
                        r.head(last_T, last_T - 1);
                        if (use_spec) df.snap_h(0);
                        wait();
                    }
                    const double ms = (now_s() - t0) * 1000.0;
                    proto("PP %d %d %.0f %.1f", done, tot, ms, (done - start) / std::max(1e-9, ms / 1000.0));
                    if (last && cc.rewind_on) {
                        cc.save_swa_checkpoint(r, tot, [](void* h, const void* d, size_t n) { d2h(h, d, n); }, []() { wait(); });
                    }
                    if (!last && in.stop.load()) {
                        cancelled = true;
                        return false;
                    }
                    return true;
                };
                if (!r.forward_prefill_layer_major(tok.data(), start, T0, last_T, err, prog_cb)) {
                    failed = true;
                }
            } else {
                // C6 (#521) + I14: Cap vision prefill sub-chunk at <= 512 tokens/slice ONLY on chunks overlapping uncached images!
                const int first_chunk = prefill_chunk_for_position(done, T0, r.Tc, has_uncached_images, req_spans);
                r.prefetch_engram(tok.data(), done, std::min(first_chunk, T0 - done));
                while (done < T0) {
                    const int eff_chunk = prefill_chunk_for_position(done, T0, r.Tc, has_uncached_images, req_spans);
                    const int T = std::min(eff_chunk, T0 - done);
                    if (done + T < T0) {
                        const int next_chunk = prefill_chunk_for_position(done + T, T0, r.Tc, has_uncached_images, req_spans);
                        r.prefetch_engram(tok.data(), done + T, std::min(next_chunk, T0 - (done + T)));
                    }
                    if (!r.forward_chunk(tok.data(), done, T, err)) {
                        failed = true;
                        break;
                    }
                    done += T;
                    const bool last = done == T0;
                    if (last) {
                        r.head(T, T - 1);
                        if (use_spec) df.snap_h(0);
                    }
                    if (r.gguf_engram_ready) r.gguf_eng.advance_carry(tok.data(), done);
                    wait();
                    const double ms = (now_s() - t0) * 1000.0;
                    proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
                    fwd = done;
                    if (last && cc.rewind_on) {
                        cc.save_swa_checkpoint(r, T0, [](void* h, const void* d, size_t n) { d2h(h, d, n); }, []() { wait(); });
                    }
                    if (!last && in.stop.load()) {
                        cancelled = true;
                        break;
                    }
                }
                if (!failed && !cancelled && gexp.active()) gexp.seed_prefill_heat();
            }
            if (failed) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (fwd > start) dirty = true;
            const double prompt_ms = (now_s() - t0) * 1000.0;
            int made = 0;
            const char* finish = "length";
            const double t1 = now_s();
            if (cancelled) {
                // Preserve completed prefill chunks in resident KV + SWA checkpoint so next turn resumes cleanly!
                if (reuse && q.cache_prompt && fwd > 0) {
                    tok.resize((size_t)fwd);
                    key_tok.resize((size_t)fwd);
                    if (cc.rewind_on) {
                        cc.save_swa_checkpoint(r, fwd, [](void* h, const void* d, size_t n) { d2h(h, d, n); }, []() { wait(); });
                    }
                } else {
                    fwd = 0;
                    key_tok.clear();
                    live_img_spans.clear();
                    cc.ck_pos = -1;
                    dirty = false;
                }
                proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d", T0, prompt_ms, start);
                continue;
            }
            const int room = max_ctx - T0 - 1;
            const int limit = std::min(q.max_new, std::max(0, room));
            bool nonfinite = false;
            const bool greedy_fast = q.s.greedy() && !q.s.penalties();
            // G4: keep lossless speculative drafting ON even for picture chats across ALL KV formats (FP16/Q8_0/Q4_0)!
            const bool spec_path = use_spec && limit > 0;
            long acc0 = spec ? spec->S.accepted : 0, off0 = spec ? spec->S.drafted : 0;
            if (spec_path) {
                const bool saved_tree = spec->cfg.tree;
                if (has_images) spec->cfg.tree = false;
                std::string fin, e2;
                fwd = spec->run(tok, limit, max_ctx, EOS, EOT, [&](int t) { proto("T %d", t); return !in.stop.load(); }, fin, e2, made, &q.s, &rng);
                spec->cfg.tree = saved_tree;
                if (fin == "error") {
                    proto("ERR spec: %s", e2.c_str());
                    return 1;
                }
                if (fin == "nonfinite") {
                    nonfinite = true;
                    finish = "nonfinite";
                } else {
                    finish = fin == "stop" ? "stop" : fin == "cancel" ? "cancel" : "length";
                }
            }
            while (!spec_path && made < limit) {
                int next = 0;
                if (greedy_fast) {
                    argmax_row(r.logits, V, r.d_argmax);
                    int32_t nx = 0;
                    d2h(&nx, r.d_argmax, 4);
                    wait();
                    // I17: Full-path NaN/Inf guard in plain greedy decode (argmax_row returns -1 on any NaN/Inf)!
                    if (nx < 0) {
                        nonfinite = true;
                        break;
                    }
                    next = nx;
                } else {
                    d2h(hl.data(), r.logits, (size_t)V * 4);
                    wait();
                    if (!finite_row(hl.data(), V)) {
                        nonfinite = true;
                        break;
                    }
                    next = sample_host(hl.data(), V, q.s, tok, rng);
                }
                tok.push_back(next);
                ++made;
                proto("T %d", next);
                if (next == EOS || next == EOT) {
                    finish = "stop";
                    break;
                }
                if (in.stop.load()) {
                    finish = "cancel";
                    break;
                }
                if (made >= limit) break;
                const int pos = (int)tok.size() - 1;
                if (!r.forward_chunk(tok.data(), pos, 1, err)) {
                    failed = true;
                    break;
                }
                fwd = pos + 1;
                if (r.gguf_engram_ready) r.gguf_eng.advance_carry(tok.data(), fwd);
                r.head(1, 0);
                wait();
                r.step_adapt();
            }
            if (failed) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (nonfinite) finish = "nonfinite";
            // Sync key_tok with generated reply tokens and record exact reply tokens in G3 ledger!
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
                cc.ck_pos = -1;
                dirty = false;
                if (nonfinite) cc.clear_ram();
            }
            r.vis = nullptr;
            const double decode_ms = (now_s() - t1) * 1000.0;
            print_hy4_dispatch_stats(r);
            print_hy4_v2_dispatch_stats(r);
            print_hy4_v3_dispatch_stats(r);
            print_hy4_pp_turbo_dispatch_stats(r);
            print_hy4_w0123_dispatch_stats(r,
                                           spec ? static_cast<uint64_t>(spec->S.capture_steps_excluded) : 0ull,
                                           spec ? static_cast<uint64_t>(spec->S.periodic_plain_probes) : 0ull);
            if (gexp.active()) {
                const auto& gs = gexp.stats();
                const uint64_t tot = gs.vram_hits + gs.cpu_ram_hits + gs.cpu_ssd_hits;
                fprintf(stderr, "[gguf-experts] vram %llu (%.1f%%) ram %llu (evict2ram %llu) ssd %llu (%.2f GB) warmup %llu promotions %llu gpu %.2f s cpu %.2f s\n",
                        (unsigned long long)gs.vram_hits, tot ? 100.0 * gs.vram_hits / tot : 0.0,
                        (unsigned long long)gs.cpu_ram_hits, (unsigned long long)gs.vram_evicts_to_ram,
                        (unsigned long long)gs.cpu_ssd_hits, gs.ssd_bytes / 1e9,
                        (unsigned long long)gs.prefill_warmup_swaps, (unsigned long long)gs.promotions,
                        gs.gpu_seconds, gs.cpu_seconds);
            }
            fprintf(stderr, "%s\n", cc.stats_line().c_str());
            {
                const auto mv = xe2_v2::get_moe_v2_stats();
                const auto ml = mla_v2::get_mla_v2_stats();
                const auto mx = mla_v3::get_mla_xmx_v3_stats();
                const auto md = xe2_v3::get_moe_decode_v3_stats();
                const GgufExpertStats gs = gexp.active() ? gexp.stats() : GgufExpertStats{};
                fprintf(stderr,
                        "[hy4-sycl-v3-proof] moe_v2_pf=%llu moe_dec_v3=%llu mla_q8=%llu mla_xmx_v3=%llu "
                        "idx_xmx=%llu bf16_mv=%llu ce_waves=%llu evw_avoided=%llu fused_cpu=%llu sam_hits=%llu\n",
                        (unsigned long long)(mv.raw_gu_fused_launches + mv.raw_gu_mixed_launches),
                        (unsigned long long)md.decode_v3_calls,
                        (unsigned long long)ml.mla_q8_esimd_launches,
                        (unsigned long long)(mx.prep_q_xmx_launches + mx.vup_xmx_launches),
                        (unsigned long long)ml.indexer_xmx_launches,
                        (unsigned long long)xe2::get_dispatch_stats().bf16_mv,
                        (unsigned long long)gs.ce_waves,
                        (unsigned long long)gs.wddm_evw_waits_avoided,
                        (unsigned long long)gs.fused_gu_cpu_experts,
                        (unsigned long long)r.dfly_turbo_stats.sam_bypass_hits);
            }
            proto("DONE %d %d %.1f %.1f %s %ld %ld %d", made, T0, prompt_ms, decode_ms, finish, spec ? spec->S.accepted - acc0 : 0L, spec ? spec->S.drafted - off0 : 0L, start);
        }
        if (cc.on && dirty && fwd >= cc.min_tokens) {
            cc.park(r, key_tok, fwd,
                    [](void* h, const void* d, size_t n) { d2h(h, d, n); },
                    []() { wait(); },
                    0, live_img_spans);
        }
        wait();
        if (!o.expert_stats_out.empty() && gexp.active()) {
            std::string serr;
            if (!gexp.write_expert_stats(o.expert_stats_out, serr)) {
                fprintf(stderr, "[expert-stats] failed: %s\n", serr.c_str());
            } else {
                fprintf(stderr, "[expert-stats] wrote %s\n", o.expert_stats_out.c_str());
            }
        }
        print_hy4_dispatch_stats(r);
        print_hy4_v2_dispatch_stats(r);
        print_hy4_v3_dispatch_stats(r);
        print_hy4_pp_turbo_dispatch_stats(r);
        print_hy4_w0123_dispatch_stats(r,
                                       spec ? static_cast<uint64_t>(spec->S.capture_steps_excluded) : 0ull,
                                       spec ? static_cast<uint64_t>(spec->S.periodic_plain_probes) : 0ull);
        fprintf(stderr, "%s\n", cc.stats_line().c_str());
        hy4s_exit_fast(0);
    } catch (const std::bad_alloc& e) {
        proto("ERR oom: %s", e.what());
        fprintf(stderr, "ERR oom: %s\n", e.what());
        return 3;
    } catch (const sycl::exception& e) {
        proto("ERR sycl: %s", e.what());
        fprintf(stderr, "ERR sycl: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        proto("ERR %s", e.what());
        fprintf(stderr, "ERR %s\n", e.what());
        return 1;
    }
}

}  // namespace hy4s
