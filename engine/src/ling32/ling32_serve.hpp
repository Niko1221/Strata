// src/ling32/ling32_serve.hpp - `strata-ling32 --serve`: Strata's engine line protocol over Ling32Engine (the same protocol as hy4_serve.hip.h).
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-ling32 --serve <args>` with text pipes and talks to it in lines; the tokenizer, the chat template,
// tool-call parsing and the HTTP APIs stay in Python (ids in, ids out).
//
//   stdout, at start:      INFO engine=strata-ling32-serve-0 arch=ling32 backend=cuda model=... layers=42 vocab=157184 chunk=N session_reuse=1 tier=A|B|C vram_ranks=N ram_ranks=N
//                          ssd_ranks=N dyn_slots=N lookahead_k=N prefetch=0|1 turbo_ssd=0|1 spec=off|mtp images=0     then exactly one     READY <max_context> stop
//   stdin, per request:    GEN <max_new> [temperature=F top_p=F top_k=N seed=N] [image=<path> ...] id,id,...
//                          pictures (needs --vision FILE.strata, INFO images=1): one image=<path> key per <|image_pad|> placeholder of the ids, in prompt order (the chat template writes
//                          <|vision_start|><|image_pad|><|vision_end|>); a path ends at the next space: %20 is a space, %25 a percent sign (any %XX is decoded).  The engine decodes and
//                          resizes the pictures, encodes them, expands every placeholder to its run (<|vision_start|> + N x <|image_pad|> + <|vision_end|> + "\n", like the model's processor;
//                          ids that already carry the full runs are taken as they are) and answers  IMG <i> <n_tokens>  per picture before the first PP line; PP / DONE count the expanded prompt.
//                          Picture requests never reuse the resident prefix and leave nothing to reuse; they are refused with --spec (ERR image: ...).
//   stdout, per request:   [RESUME n]  PP <done> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)
//                          STAT prefetch_hit=<0..1> h2d_mb_per_tok=<x> ssd_mb_per_tok=<x> decode_tps=<x> prefill_tps=<x> [spec_accept=<x> tok_per_verify=<x>]
//                          DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> <drafts_accepted> <drafts_offered> <reused> <hits> <lookups>
//   stdin, any time:       STOP (end the running request at the next token / chunk boundary: DONE ... cancel)     QUIT (or EOF: free the GPU and exit)
//   errors:                ERR <text>   (a bad request line: the engine stays up; a failed forward: ERR forward: ... and exit 1)
//
// Only protocol lines go to stdout; everything else goes to stderr.  Unknown GEN keys are refused (`ERR unsupported key X`), like hy4: penalty_* are not supported, `thinking` is accepted
// and ignored (the template is Python-side), the tuning keys of the Strata engine (pcie_frac, spec_min_p, prefill_pipe) are ignored.
//
// Prefix reuse (always on): the latent cache and the KDA state stay between requests.  A prompt that extends the resident tokens continues from there; a prompt that shares the previous
// request's tokens up to the start of that request's last prefill chunk (regenerate, an edited last turn) rewinds to the checkpoint taken there; anything else resets.  RESUME n says
// how many prompt tokens were not read again.  The prompt is prefilled in the same chunks as the batch mode, so a request's tokens are identical to `--jobs` for the same ids.
#pragma once

#include "ling32_engine.hpp"
#include "ling32_vision_run.hpp"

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
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace strata::ling32 {

// counters of the expert store (Mode B / C) as the serve loop needs them; all zero without a store
struct ServeCounters {
    uint64_t hits = 0, lookups = 0;     // distinct experts a prefetch had staged / distinct experts needed that were not in the card prefix
    double h2d_bytes = 0, ssd_bytes = 0;
};

struct ServeSpecResult {
    long drafted = 0, accepted = 0, cycles = 0;
    double tokens_per_verify = 0;
    int fed = 0;   // engine positions that stay fed after the request (MTP: the next request of the chat can resume there), 0: none
};

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base;
    int layers = 42, vocab = 157184;
    int eos[2] = {156895, 156892};
    // INFO
    std::string tier = "A";
    int vram_ranks = 0, ram_ranks = 0, ssd_ranks = 0, dyn_slots = 0, lookahead_k = 0;
    bool prefetch = false, turbo_ssd = false;
    double h2d_gbps = 0.0;   // the measured host-to-device link at start (tier B / C), 0 = not measured
    std::function<ServeCounters()> counters;   // the store's counters (null: Mode A)
    // speculative generation (null: off): runs a whole request, calling emit(token) for every generated token (false = stop); the request's first token included
    using SpecRun = std::function<bool(const std::vector<int>& ids, int limit, float temp, float top_p, int top_k, uint64_t seed, int resume_from, const std::function<bool(int)>& emit, ServeSpecResult& res, std::string& err)>;
    SpecRun spec_run;
    bool spec_mtp = false;   // the speculative run is MTP drafting (INFO says spec=mtp)
    // pictures (null: refused with ERR image): the encoder object (CPU or GPU, idle unload of the GPU weights), its options (picture budget, newline token)
    VisionRun* vision = nullptr;
    VisionRunOpts vopts;
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// stdin on its own thread: STOP is seen while a request runs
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
    bool next(std::string& out) {   // false at EOF with nothing left
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f;
    int top_k = 64;
    uint64_t seed = 0;
    std::vector<int> ids;
    std::vector<std::string> images;   // image=<path> keys (percent-decoded), in prompt order
};

inline std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() + 0 && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

// "GEN <max_new> [k=v ...] <ids>"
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
    const long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = static_cast<int>(mn);
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        const double d = std::atof(val.c_str());
        if (key == "image") r.images.push_back(pct_decode(val));
        else if (key == "temperature") r.temperature = static_cast<float>(d);
        else if (key == "top_p") r.top_p = static_cast<float>(d);
        else if (key == "top_k") { const int tk = static_cast<int>(d); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "seed") r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;   // not ours (the template is Python-side) / tuning keys of other engines
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        const long v = std::strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(static_cast<int>(v));
        p = static_cast<size_t>(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// greedy: the first index of the maximum.  Sampling: the top-k (<= 64, sorted by logit, ties by index), softmax(/T), the top-p cut (the token that crosses is kept), renormalise, draw.
inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {   // insertion into a sorted list of the K best (descending value, ascending index on ties)
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < n; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded, store attached) and idle.  Returns the process exit code.
inline int ling32_serve(Ling32Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    proto("INFO engine=strata-ling32-serve-0 arch=ling32 backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d ram_ranks=%d ssd_ranks=%d dyn_slots=%d lookahead_k=%d "
          "prefetch=%d turbo_ssd=%d spec=%s h2d_gbps=%.1f images=%d%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.ram_ranks, cfg.ssd_ranks, cfg.dyn_slots, cfg.lookahead_k, cfg.prefetch ? 1 : 0, cfg.turbo_ssd ? 1 : 0,
          cfg.spec_run ? "mtp" : "off", cfg.h2d_gbps, cfg.vision ? 1 : 0, cfg.vision ? (" vision=" + cfg.vision->backend()).c_str() : "");
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line, err;
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    int fed = 0;               // positions of tok whose KV / KDA state is resident (== E.pos() when valid)
    int ck_pos = -1;           // the position of the checkpoint (start of the last prefill chunk of a request), -1: none
    bool spec_ok = false;      // the resident state is a speculative (MTP) request's: its MTP cache rows are valid for the fed positions
    std::vector<float> lg;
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
        // ---- pictures: encode, expand the placeholders, rope positions (no prefix reuse for such a request)
        const bool has_images = !q.images.empty();
        MmPrompt mp;
        double t_pics = 0;
        {
            const int pads = static_cast<int>(std::count(q.ids.begin(), q.ids.end(), cfg.vision ? cfg.vision->cfg().image_token : 157157));
            if (has_images || pads > 0) {
                if (!has_images) { proto("ERR image: 0 files for %d image placeholders", pads); continue; }
                if (!cfg.vision) { proto("ERR image: this engine was started without the Vision shard (--vision Ling-3.2-Air-Vision.strata)"); continue; }
                {   // one file per placeholder run (a prompt that already carries the full runs has one run per picture too)
                    const int img_tok = cfg.vision->cfg().image_token;
                    int runs = 0;
                    for (size_t i = 0; i < q.ids.size(); ++i)
                        if (q.ids[i] == img_tok && (i == 0 || q.ids[i - 1] != img_tok)) ++runs;
                    if (runs != static_cast<int>(q.images.size())) { proto("ERR image: %zu files for %d image placeholders", q.images.size(), runs); continue; }
                }
                VisionRunOpts vo = cfg.vopts;
                vo.images = q.images;
                std::string ierr;
                const double tp = now_s();
                if (!build_mm_prompt(*cfg.vision, vo, q.ids, cfg.vision->cfg().out_dim, mp, ierr, false)) { proto("ERR image: %s", ierr.c_str()); continue; }
                t_pics = now_s() - tp;
                for (size_t i = 0; i < mp.tokens.size(); ++i) proto("IMG %zu %d", i + 1, mp.tokens[i]);
                std::fprintf(stderr, "[vision] %zu picture(s), %zu picture rows, encoded in %.2f s (%s)\n", mp.tokens.size(), mp.emb.size() / static_cast<size_t>(mp.D), t_pics, cfg.vision->backend().c_str());
                q.ids = mp.ids;
            }
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        const double t_req = now_s();

        // ---- speculative request: the whole request through the engine's speculative loop (no prefix reuse)
        // pictures take the plain path (the speculative loop does not know picture rows): per request, no restart
        if (cfg.spec_run && limit > 0 && !has_images) {
            int made = 0;
            const char* finish = "length";
            ServeSpecResult sr;
            std::string e2;
            double t_first = 0;
            // MTP: the previous request was a speculative one that left its state resident (spec_ok): resume after the common prefix instead of prefilling the whole history again
            int resume = 0;
            if (spec_ok && fed > 0 && !has_images) {
                int common2 = 0;
                const int m2 = std::min<int>(static_cast<int>(tok.size()), T0);
                while (common2 < m2 && tok[common2] == q.ids[common2]) ++common2;
                if (E.pos() == fed && fed < T0 && common2 > fed) resume = fed;   // the token after the last fed position must be the one the MTP row was computed with
                else {   // a re-rendered conversation: rewind to the checkpoint 16 tokens before the previous prompt's end when this prompt still shares the tokens up to it
                    const int cpk = E.checkpoint_pos();
                    if (cpk > 0 && cpk < T0 && common2 > cpk) {
                        E.restore();
                        if (E.pos() == cpk) resume = cpk;
                        else { tok.clear(); fed = 0; }
                    }
                }
            }
            if (resume > 0) proto("RESUME %d", resume);
            std::vector<int> gen_toks;
            const bool ok = cfg.spec_run(q.ids, limit, q.temperature, q.top_p, q.top_k, q.seed, resume, [&](int t) {
                if (made == 0) {   // the prompt was read and the first token sampled
                    t_first = now_s();
                    proto("PP %d %d %.0f %.1f", T0, T0, (t_first - t_req) * 1000.0, T0 / std::max(1e-9, t_first - t_req));
                }
                proto("T %d", t);
                gen_toks.push_back(t);
                ++made;
                if (t == cfg.eos[0] || t == cfg.eos[1]) { finish = "stop"; return false; }
                if (in.stop.load()) { finish = "cancel"; return false; }
                return made < limit;
            }, sr, e2);
            tok.clear();
            fed = 0;
            ck_pos = -1;
            spec_ok = false;
            if (ok && sr.fed > 0) {   // the engine kept its state up to the last shown token (minus the one that is not fed yet): the next request of the chat can continue from here
                tok.assign(q.ids.begin(), q.ids.end());
                tok.insert(tok.end(), gen_toks.begin(), gen_toks.end());
                fed = sr.fed;
                spec_ok = true;
            }
            if (!ok) { proto("ERR spec: %s", e2.c_str()); return 1; }
            const double t_end = now_s();
            const double prompt_ms = ((made ? t_first : t_end) - t_req) * 1000.0, decode_ms = made ? (t_end - t_first) * 1000.0 : 0.0;
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f spec_accept=%.3f tok_per_verify=%.3f spec_k=%.2f", made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
                  T0 / std::max(1e-9, prompt_ms / 1000.0), sr.drafted ? static_cast<double>(sr.accepted) / sr.drafted : 0.0, sr.tokens_per_verify, sr.cycles ? static_cast<double>(sr.drafted) / sr.cycles : 0.0);
            proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0", made, T0, prompt_ms, decode_ms, finish, sr.accepted, sr.drafted, resume);
            continue;
        }

        // ---- prefix reuse
        if (spec_ok) { tok.clear(); fed = 0; ck_pos = -1; spec_ok = false; }   // the plain path does not write MTP cache rows: a speculative state is not resumed by it
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        bool rewound = false;
        if (!has_images && fed > 0 && E.pos() == fed) {
            if (common >= fed && fed < T0) start = fed;                              // the resident state is a prefix of this prompt
            else if (ck_pos > 0 && common >= ck_pos && ck_pos < T0) { start = ck_pos; rewound = true; }   // same tokens up to the checkpoint
        }
        if (rewound) {
            E.restore();
            if (E.pos() != start) { start = 0; rewound = false; }
        }
        if (start == 0) {
            E.reset();
            fed = 0;
            ck_pos = -1;
        }
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks (the checkpoint goes in front of the last one)
        const double t0 = has_images ? t_req : now_s();   // the prompt time of a picture request includes the picture encoding
        int done = start;
        bool cancelled = false;
        lg.clear();
        if (has_images) {   // forward_mm with the picture rows and the M-RoPE positions; the rope delta of the text that follows is set at the end
            bool stopped = false;
            std::vector<float> last_row;
            if (!prefill_mm(E, cfg.chunk, mp, &last_row, err, [&](int d, int total) {
                    done = d;
                    fed = d;
                    const double ms = (now_s() - t0) * 1000.0;
                    proto("PP %d %d %.0f %.1f", d, total, ms, d / std::max(1e-9, ms / 1000.0));
                    return !(d < total && in.stop.load());
                }, &stopped)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            cancelled = stopped;
            lg = last_row;
            done = T0;   // the plain loop below is skipped
        }
        while (done < T0) {
            int n = std::min(cfg.chunk, T0 - done);
            if (E.tiered() && T0 - done > cfg.chunk) {   // tiers: layer-major spans of up to 4 chunks (each layer's experts stream once per span); the last chunk stays alone, behind the checkpoint
                const int rest = T0 - done, lastc = (rest - 1) % cfg.chunk + 1;
                n = std::min(4 * cfg.chunk, rest - lastc);
            }
            const bool last = done + n >= T0;
            if (last) {
                E.checkpoint();
                ck_pos = done;
            }
            if (!(E.tiered() ? E.forward_span(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err) : E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err))) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            if (has_images) { tok.clear(); fed = 0; ck_pos = -1; }
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        // ---- decode
        int made = 0;
        const char* finish = "length";
        const ServeCounters c0 = cfg.counters ? cfg.counters() : ServeCounters{};
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            const int next = pick(lg.data(), V, q, rng);
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (next == cfg.eos[0] || next == cfg.eos[1]) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (!E.forward(&next, 1, 1, &lg, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        const ServeCounters c1 = cfg.counters ? cfg.counters() : ServeCounters{};
        const double dl = static_cast<double>(c1.lookups - c0.lookups), dh = static_cast<double>(c1.hits - c0.hits);
        proto("STAT prefetch_hit=%.3f h2d_mb_per_tok=%.2f ssd_mb_per_tok=%.2f decode_tps=%.2f prefill_tps=%.1f", dl > 0 ? dh / dl : 0.0, made ? (c1.h2d_bytes - c0.h2d_bytes) / 1048576.0 / made : 0.0,
              made ? (c1.ssd_bytes - c0.ssd_bytes) / 1048576.0 / made : 0.0, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d %llu %llu", made, T0, prompt_ms, decode_ms, finish, start, static_cast<unsigned long long>(c1.hits - c0.hits), static_cast<unsigned long long>(c1.lookups - c0.lookups));
        if (has_images) { tok.clear(); fed = 0; ck_pos = -1; }   // nothing of a picture request is reused (the rope delta belongs to it; the next request resets the engine)
    }
    return 0;
}

}  // namespace strata::ling32
