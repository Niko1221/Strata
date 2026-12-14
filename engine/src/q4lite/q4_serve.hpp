// src/q4lite/q4_serve.hpp - `strata-q4-lite --serve`: Strata's engine line protocol over Q4Engine (the same protocol as ling32_serve.hpp / hy4_serve.hip.h).
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-q4-lite --serve <args>` with text pipes and talks to it in lines; the tokenizer, the chat template,
// tool-call parsing and the HTTP APIs stay in Python (ids in, ids out): the engine has no tokenizer.
//
//   stdout, at start:      INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=... layers=40 vocab=248320 chunk=N session_reuse=1 tier=A|B|C
//                          vram_ranks=N host_ranks=N ... spec=off images=0 loop=0       then exactly one      READY <max_context> stop
//   stdin, per request:    GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N pen_from=N] id,id,...
//                          (Ling's keys plus min_p / penalty_* / pen_from of the Flash-Next engine; `thinking`, pcie_frac, spec_min_p, prefill_pipe are accepted and ignored;
//                          image=<path> is refused with ERR image: the picture reader is not built yet.)
//   stdout, per request:   [RESUME n]  PP <done> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)
//                          STAT prefetch_hit=0 h2d_mb_per_tok=<x> ssd_mb_per_tok=0 decode_tps=<x> prefill_tps=<x>
//                          DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin, any time:       STOP (end the running request at the next token / chunk boundary: DONE ... cancel)     QUIT (or EOF: free the GPU and exit)
//   errors:                ERR <text>   (a bad request line: the engine stays up; a failed forward: ERR forward: ... and exit 1)
//
// Only protocol lines go to stdout; everything else (the loader's reports, notes about ignored flags) goes to stderr.
//
// Prefix reuse (always on): the KV caches and the GDN / conv state stay between requests.  A prompt that extends the resident tokens (the previous prompt plus what it generated, minus the
// last token that was never fed) continues from there; anything else resets (the recurrent state cannot be rewound).  RESUME n says how many prompt tokens were not read again.
#pragma once

#include "q4_dflash2_bw.hpp"
#include "q4_engine.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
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
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A", extra_info;   // extra_info: more key=value words for the INFO line
    int loop_passes = 0;                              // the owner's Loop: T when it is loaded (INFO loop_passes=T; a request's loop_passes=1 runs the stock single pass), 0 = not loaded
    int layers = 40, vocab = 248320;
    std::vector<int> eos = {248046, 248044};          // <|im_end|>, <|endoftext|> (generation_config.json)
    int vram_ranks = 0, host_ranks = 0;
    double h2d_mb_per_tok = 0.0;                      // expert bytes the kernels read from host memory per decoded token (tier B), reported in STAT
    Q4Mtp* mtp = nullptr;                             // the MTP drafter (--mtp): speculative decoding, `spec=mtp` in INFO
    Q4Dflash2* dflash2 = nullptr;                     // NVIDIA DFlash2 drafter (--draft dflash2 --draft-model / --dflash2): `spec=dflash2` in INFO
    Q4Dflash2Runner* df2_runner = nullptr;            // pre-initialized runner (optional; created on demand if null)
    int df2_tree_n = 16;                              // DFlash2 verify window width (6..16)
    float draft_conf = 0.35f;                         // --draft-conf threshold (default 0.35 on sm_120)
    int spec_k = 2;                                   // drafts per round
    int n_embd = 2048;                                // the model width (the picture rows must match it)
    int slots = 1;                                    // --parallel N: batch slots (q4_serve_batch.hpp); 1 = the single-request loop below
    LookupCfg lookup;                                 // host draft sources (--lookup / --num-draft); off by default
    Q4Vision* vision = nullptr;                       // --vision: the picture reader (header checked, weights on the card at the first picture); null = pictures are off (ERR image)
    int64_t prefill_yield_tokens = 0;                 // STRATA_PREFILL_YIELD_TOKENS / --prefill-yield-tokens (q4_serve_batch.hpp): 0 = off (every pass reads `chunk` tokens)
    bool prefill_yield_exact = false;                 // STRATA_PREFILL_YIELD_TOKENS_EXACT: whole chunks only (prefill_yield.hpp)
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}

inline void proto_raw_line(const std::string& s) {
    FILE* o = g_out ? g_out : stdout;
    fputs(s.c_str(), o);
    fputc('\n', o);
    fflush(o);
}

inline bool parse_csv_ints(const std::string& s, std::vector<int>& out, int V) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) break;
        char* ee = nullptr;
        const long v = std::strtol(s.c_str() + i, &ee, 10);
        if (ee == s.c_str() + i || v < 0 || v >= V) return false;
        out.push_back(static_cast<int>(v));
        i = static_cast<size_t>(ee - s.c_str());
    }
    return !out.empty();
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
    bool try_next(std::string& out) {   // a line if one is waiting (never blocks)
        std::lock_guard<std::mutex> lk(state_->mutex);
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
    bool at_eof() {   // stdin is closed and every line was taken
        std::lock_guard<std::mutex> lk(state_->mutex);
        return state_->eof && state_->lines.empty();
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
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_image = false;
    std::vector<std::string> images;   // image=<path> keys (percent-decoded), in prompt order
    int loop_passes = 0;       // GEN loop_passes=N (0: not given)
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

// a picture path as the protocol writes it: %20 is a space, %25 a percent sign (any %XX is decoded)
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
        if (key == "image") { r.has_image = true; r.images.push_back(pct_decode(val)); }
        else if (key == "temperature") r.temperature = static_cast<float>(d);
        else if (key == "top_p") r.top_p = static_cast<float>(d);
        else if (key == "top_k") { const int tk = static_cast<int>(d); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "min_p") r.min_p = static_cast<float>(d);
        else if (key == "seed") r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "penalty_repeat") r.pen_repeat = static_cast<float>(d);
        else if (key == "penalty_freq") r.pen_freq = static_cast<float>(d);
        else if (key == "penalty_present") r.pen_present = static_cast<float>(d);
        else if (key == "penalty_last_n") r.pen_last_n = static_cast<int>(d);
        else if (key == "pen_from") r.pen_from = static_cast<int>(d);
        else if (key == "loop_passes") r.loop_passes = static_cast<int>(d);
        else if (key == "loop_cd_omega" || key == "loop_cd_thinking") continue;   // the owner's Loop has its own </think> gate: nothing to set per request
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

// llama-style penalties over the window of the sequence so far (repeat: divide a positive / multiply a negative logit; then minus freq * count and minus present once)
inline void apply_penalties(float* lg, int V, const GenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// greedy: the first index of the maximum.  Sampling: the top-k (<= 64, sorted by logit, ties by index), softmax(/T), the min_p and top-p cuts (the token that crosses is kept), renormalise, draw.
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
    if (q.min_p > 0.0f) {   // relative to the best candidate (pr[0] == 1)
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

// Pictures of a GEN request: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run and builds the M-RoPE table.
// Returns 1: a picture request (q.ids expanded, mp built, the IMG lines sent); 0: text; -1: an ERR line was sent and the request is over.
inline int pictures_prepare(const Q4Engine& E, const ServeCfg& cfg, GenReq& q, MmPrompt& mp) {
    const int img_tok = cfg.vision ? cfg.vision->cfg().image_token : 248056;
    if (!q.has_image && std::find(q.ids.begin(), q.ids.end(), img_tok) == q.ids.end()) return 0;
    if (!q.has_image) { proto("ERR image: 0 files for the image placeholders"); return -1; }
    if (!cfg.vision || !E.mm_enabled()) { proto("ERR image: this engine runs without its picture reader (start it with --vision Qwen4-35B-A3B-Vision.strata; pictures are off)"); return -1; }
    if (cfg.loop_passes >= 2 && q.loop_passes != 1) { proto("ERR image: pictures with the Loop are not supported yet (send loop_passes=1)"); return -1; }
    std::string ierr;
    if (!cfg.vision->build(q.ids, q.images, cfg.max_ctx, cfg.n_embd, mp, ierr)) { proto("ERR image: %s", ierr.c_str()); return -1; }
    for (size_t i = 0; i < mp.tokens.size(); ++i) proto("IMG %zu %d", i + 1, mp.tokens[i]);
    std::fprintf(stderr, "[vision] %zu picture(s), %zu picture rows, encoded in %.2f s (%s%s)\n", mp.tokens.size(), mp.emb.size() / static_cast<size_t>(mp.D), mp.encode_ms / 1000.0,
                 cfg.vision->backend().c_str(), mp.any_cpu ? ", CPU for at least one" : "");
    q.ids = mp.ids;
    return 1;
}

// The device M-RoPE table for this request: a picture request's own; a text request puts the identity back when the last one left a picture's (the resident cells were rotated by that picture's
// positions: the caller then starts from an empty context).  `dirty` follows the table.  Returns true when the table was changed back (the caller drops its resident conversation).
inline bool mm_table_for(Q4Engine& E, bool mm_req, const MmPrompt& mp, bool& dirty, std::string& err, bool& failed) {
    failed = false;
    if (mm_req) {
        if (!E.set_mm_positions(mp.table.data(), static_cast<int>(mp.table.size() / 3), err)) { failed = true; return false; }
        dirty = true;
        return false;
    }
    if (dirty) {
        if (!E.set_mm_positions(nullptr, 0, err)) { failed = true; return false; }
        dirty = false;
        return true;
    }
    return false;
}

// the picture rows of the prefill chunk done .. done+n go to the engine's next forward() (rows of text tokens stay null)
inline void chunk_rows(Q4Engine& E, const MmPrompt& mp, int done, int n, std::vector<const float*>& crow) {
    crow.assign(static_cast<size_t>(n), nullptr);
    bool any = false;
    for (int i = 0; i < n; ++i) { crow[static_cast<size_t>(i)] = mp.row[static_cast<size_t>(done + i)]; any = any || crow[static_cast<size_t>(i)] != nullptr; }
    E.set_embd_rows(any ? crow.data() : nullptr);
}

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded) and idle.  Returns the process exit code.
inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    std::string err;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    std::unique_ptr<Q4Dflash2Runner> df2_run_own;
    Q4Dflash2* df2_dev = cfg.dflash2;
    Q4Dflash2Runner* df2_run = cfg.df2_runner;
    if (df2_dev && !df2_run) {
        df2_run_own.reset(new Q4Dflash2Runner());
        if (!df2_run_own->init(E, *df2_dev, err)) {
            std::fprintf(stderr, "strata-q4-lite: DFlash2 runner unavailable (%s); falling back to %s\n",
                         err.c_str(), cfg.mtp ? "MTP" : "plain decode");
            df2_run_own.reset();
            df2_dev = nullptr;
            err.clear();
        } else {
            df2_run = df2_run_own.get();
        }
    }
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d loop=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks,
          df2_dev ? "dflash2" : (cfg.mtp ? "mtp" : "off"),
          cfg.vision && E.mm_enabled() ? 1 : 0, cfg.loop_passes >= 2 ? 1 : 0,
          cfg.loop_passes >= 2 ? (" loop_passes=" + std::to_string(cfg.loop_passes)).c_str() : "", cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line;
    bool mm_dirty = false;     // the device M-RoPE table holds a picture request's positions
    bool res_bypass = false;   // the Loop mode the resident state was built in (a request of the other mode reads its prompt again)
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    int fed = 0;               // positions of tok whose KV / state is resident (== E.pos() when valid)
    std::vector<float> lg;
    std::vector<int> cnt;
    if (spec && cfg.lookup.enabled()) {
        spec->set_lookup(cfg.lookup, static_cast<size_t>(max_ctx) + 4096);
        std::string werr;
        if (cfg.lookup.warm && !spec->warm(werr)) { proto("ERR lookup warm-up: %s", werr.c_str()); return 1; }
        std::fprintf(stderr, "q4-lite: host drafts on (lookup min match %d, max window %d, numeric digit0 %d)\n", cfg.lookup.min_match, cfg.lookup.max_t, cfg.lookup.digit0);
    }
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        if (E.sgf_enabled() && line.rfind("SGF_", 0) == 0) {
            in.stop.store(false);
            if (line == "SGF_RESET") {
                E.select_slot(0);
                E.reset();
                tok.clear();
                fed = 0;
                proto("OK SGF_RESET");
                continue;
            }
            if (line == "SGF_CLEAR_RECALL") {
                E.sgf_clear_recall();
                proto("OK SGF_CLEAR_RECALL");
                continue;
            }
            if (line == "SGF_STATS") {
                const SgfStats st = E.sgf_stats();
                proto("SGF_STAT true_len=%lld anchor=%d gist=%d recall=%d bridge=%d win=%d merges=%lld sinks=%lld resident_mib=%.2f",
                      (long long)st.true_len, st.n_anchor, st.n_gist, st.n_recall, st.n_bridge, st.n_window,
                      (long long)st.total_merges, (long long)st.sinks_filtered, st.resident_bytes / 1048576.0);
                continue;
            }
            if (line.rfind("SGF_REHYDRATE ", 0) == 0) {
                int rec_off = 0, rec_len = 0, orig_pos = 0;
                int consumed = 0;
                if (std::sscanf(line.c_str() + 14, "%d %d %d %n", &rec_off, &rec_len, &orig_pos, &consumed) < 3 || consumed <= 0) {
                    proto("ERR SGF_REHYDRATE usage: SGF_REHYDRATE <rec_off> <rec_len> <orig_pos> <csv_ids>");
                    continue;
                }
                std::vector<int> rids;
                if (!parse_csv_ints(line.substr(14 + consumed), rids, V)) {
                    proto("ERR SGF_REHYDRATE invalid token ids");
                    continue;
                }
                const double tr0 = now_s();
                if (!E.sgf_rehydrate(rids.data(), static_cast<int>(rids.size()), rec_off, rec_len, static_cast<float>(orig_pos), err)) {
                    proto("ERR SGF_REHYDRATE: %s", err.c_str());
                    continue;
                }
                const double rms = (now_s() - tr0) * 1000.0;
                proto("OK SGF_REHYDRATE recall=%d ms=%.2f", E.sgf_stats().n_recall, rms);
                continue;
            }
            if (line.rfind("SGF_FEED ", 0) == 0) {
                int surp_mode = 0;
                std::string sink_str;
                size_t p = 9;
                while (p < line.size()) {
                    while (p < line.size() && line[p] == ' ') ++p;
                    size_t sp = line.find(' ', p);
                    std::string word = (sp == std::string::npos) ? line.substr(p) : line.substr(p, sp - p);
                    if (word.find('=') != std::string::npos) {
                        if (word == "surprisal=1" || word == "surprisal=fast") surp_mode = 1;
                        else if (word == "surprisal=exact") surp_mode = 2;
                        else if (word.rfind("sinks=", 0) == 0) sink_str = word.substr(6);
                        p = (sp == std::string::npos) ? line.size() : sp + 1;
                    } else {
                        break;
                    }
                }
                std::vector<int> fids;
                if (p >= line.size() || !parse_csv_ints(line.substr(p), fids, V)) {
                    proto("ERR SGF_FEED invalid token ids");
                    continue;
                }
                const int NF = static_cast<int>(fids.size());
                std::vector<uint8_t> sink_vec;
                if (!sink_str.empty()) {
                    sink_vec.resize(NF, 0);
                    for (int i = 0; i < NF && i < static_cast<int>(sink_str.size()); ++i)
                        sink_vec[i] = (sink_str[i] == '1') ? 1 : 0;
                }
                std::vector<float> nlls(surp_mode > 0 ? NF : 0, 0.0f);
                std::vector<int> targets;
                E.select_slot(0);
                const double tf0 = now_s();
                int done = 0;
                bool fok = true;
                while (done < NF) {
                    const int n = std::min(cfg.chunk, NF - done);
                    if (done + n < NF) E.hint_next(fids.data() + done + n, std::min(cfg.chunk, NF - done - n));
                    E.sgf_set_sink_flags(sink_vec.empty() ? nullptr : (sink_vec.data() + done));
                    if (!E.forward(fids.data() + done, n, 0, nullptr, err, nullptr)) { fok = false; break; }
                    E.sgf_set_sink_flags(nullptr);
                    if (surp_mode == 1) {
                        if (!E.compute_fast_surprisal(n, nlls.data() + done, err)) { fok = false; break; }
                    } else if (surp_mode == 2) {
                        targets.resize(n);
                        for (int i = 0; i < n; ++i) targets[i] = (done + i + 1 < NF) ? fids[done + i + 1] : -1;
                        if (!E.compute_last_surprisal(targets.data(), n, nlls.data() + done, err)) { fok = false; break; }
                    }
                    done += n;
                }
                E.sgf_set_sink_flags(nullptr);
                if (!fok) { proto("ERR SGF_FEED: %s", err.c_str()); return 1; }
                tok.insert(tok.end(), fids.begin(), fids.end());
                fed = E.pos();
                const double fms = (now_s() - tf0) * 1000.0;
                const SgfStats st = E.sgf_stats();
                char hdr[256];
                std::snprintf(hdr, sizeof hdr, "SGF_FED tok=%d true_len=%lld ms=%.2f prefill_tps=%.1f",
                              NF, (long long)st.true_len, fms, NF / std::max(1e-9, fms / 1000.0));
                std::string out_line = hdr;
                if (surp_mode > 0) {
                    out_line += " nll=";
                    char nb[32];
                    for (int i = 0; i < NF; ++i) {
                        if (i > 0) out_line.push_back(',');
                        std::snprintf(nb, sizeof nb, "%.4f", nlls[i]);
                        out_line += nb;
                    }
                }
                proto_raw_line(out_line);
                continue;
            }
            if (line.rfind("SGF_GEN ", 0) == 0) {
                size_t p = 8;
                while (p < line.size() && line[p] == ' ') ++p;
                char* ee = nullptr;
                const int max_new = static_cast<int>(std::strtol(line.c_str() + p, &ee, 10));
                if (ee == line.c_str() + p || max_new <= 0) { proto("ERR SGF_GEN bad max_new"); continue; }
                p = static_cast<size_t>(ee - line.c_str());
                GenReq sq;
                sq.max_new = max_new;
                std::string sink_str;
                while (p < line.size()) {
                    while (p < line.size() && line[p] == ' ') ++p;
                    size_t sp = line.find(' ', p);
                    std::string word = (sp == std::string::npos) ? line.substr(p) : line.substr(p, sp - p);
                    if (word.find('=') != std::string::npos) {
                        if (word.rfind("temperature=", 0) == 0) sq.temperature = static_cast<float>(std::atof(word.c_str() + 12));
                        else if (word.rfind("sinks=", 0) == 0) sink_str = word.substr(6);
                        p = (sp == std::string::npos) ? line.size() : sp + 1;
                    } else {
                        break;
                    }
                }
                std::vector<int> gids;
                if (p >= line.size() || !parse_csv_ints(line.substr(p), gids, V)) {
                    proto("ERR SGF_GEN invalid token ids");
                    continue;
                }
                const int NG = static_cast<int>(gids.size());
                std::vector<uint8_t> sink_vec;
                if (!sink_str.empty()) {
                    sink_vec.resize(NG, 0);
                    for (int i = 0; i < NG && i < static_cast<int>(sink_str.size()); ++i)
                        sink_vec[i] = (sink_str[i] == '1') ? 1 : 0;
                }
                E.select_slot(0);
                std::mt19937_64 srng(42);
                const double t0 = now_s();
                int done = 0;
                lg.clear();
                while (done < NG) {
                    const int n = std::min(cfg.chunk, NG - done);
                    const bool last = (done + n >= NG);
                    if (!last) E.hint_next(gids.data() + done + n, std::min(cfg.chunk, NG - done - n));
                    E.sgf_set_sink_flags(sink_vec.empty() ? nullptr : (sink_vec.data() + done));
                    if (!E.forward(gids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err, nullptr)) {
                        E.sgf_set_sink_flags(nullptr);
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    E.sgf_set_sink_flags(nullptr);
                    done += n;
                }
                const double prompt_ms = (now_s() - t0) * 1000.0;
                tok.insert(tok.end(), gids.begin(), gids.end());
                fed = E.pos();

                int made = 0;
                const char* finish = "length";
                const double t1 = now_s();
                while (made < max_new) {
                    if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                    const int next = pick(lg.data(), V, sq, srng);
                    tok.push_back(next);
                    ++made;
                    proto("T %d", next);
                    if (is_eos(next)) { finish = "stop"; break; }
                    if (in.stop.load()) { finish = "cancel"; break; }
                    if (made >= max_new) break;
                    if (!E.forward(&next, 1, 1, &lg, err, nullptr)) {
                        proto("ERR forward: %s", err.c_str());
                        return 1;
                    }
                    fed = E.pos();
                }
                const double decode_ms = (now_s() - t1) * 1000.0;
                if (std::string(finish) == "stop" && !tok.empty()) {
                    const int eos_t = tok.back();
                    if (!E.forward(&eos_t, 1, 0, nullptr, err, nullptr)) {
                        proto("ERR forward eos: %s", err.c_str());
                        return 1;
                    }
                    fed = E.pos();
                }
                size_t s_free_b = 0, s_tot_b = 0;
                (void)cudaMemGetInfo(&s_free_b, &s_tot_b);
                const double s_vram_mib = (s_tot_b > s_free_b) ? (s_tot_b - s_free_b) / 1048576.0 : 0.0;
                const SgfStats sst = E.sgf_stats();
                proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f vram_used_mib=%.1f sgf_true_len=%lld sgf_resident_mib=%.2f sgf_gist=%d sgf_recall=%d sgf_merges=%lld",
                      cfg.h2d_mb_per_tok,
                      made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
                      NG / std::max(1e-9, prompt_ms / 1000.0),
                      s_vram_mib,
                      (long long)sst.true_len, sst.resident_bytes / 1048576.0, sst.n_gist, sst.n_recall, (long long)sst.total_merges);
                proto("DONE %d %d %.1f %.1f %s 0 0 0 0 0", made, NG, prompt_ms, decode_ms, finish);
                continue;
            }
            proto("ERR unknown SGF command");
            continue;
        }
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        // ---- pictures: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run, builds the M-RoPE table.  No prefix reuse, no MTP for such a request.
        const double t_pic0 = now_s();
        MmPrompt mp;
        bool mm_req = false;
        {
            const int pr = pictures_prepare(E, cfg, q, mp);
            if (pr < 0) continue;
            mm_req = pr > 0;
        }
        bool bypass = false;   // the owner's Loop: loop_passes=1 = the stock single pass, loop_passes=T (or none) = the loop
        if (q.loop_passes != 0) {
            if (q.loop_passes == 1) bypass = cfg.loop_passes >= 2;
            else if (q.loop_passes != cfg.loop_passes) { proto("ERR loop_passes: 1 or %d (the loaded --loop), got %d", cfg.loop_passes >= 2 ? cfg.loop_passes : 1, q.loop_passes); continue; }
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (!E.sgf_enabled() && T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); continue; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = E.sgf_enabled() ? q.max_new : std::min(q.max_new, std::max(0, room));
        const double t_req = now_s();
        // ---- the M-RoPE table: a picture request has its own; the first text request after one puts the identity back and starts from an empty context (the resident cells were rotated by the picture's positions)
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { tok.clear(); fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        // ---- prefix reuse
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (!mm_req && fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;   // the resident state is a prefix of this prompt (never for a picture request)
        if (start > 0 && bypass != res_bypass) start = 0;
        if (start == 0) {
            E.reset();
            if (df2_dev) df2_dev->reset(E.stream());
            if (df2_run) df2_run->reset_suffix(E.stream());
            fed = 0;
        } else if (df2_run) {
            // Re-sync rolling GPU suffix index to the exact reused prefix [0 .. start)
            df2_run->reset_suffix(E.stream());
            df2_run->ingest_suffix_host(q.ids.data(), start, E.stream());
        }
        if (cfg.loop_passes >= 2) { E.set_loop_bypass(bypass); res_bypass = bypass; }
        if (spec) spec->resume_at(start);   // keeps the drafter only when it covers exactly the resident positions
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        // STRATA_HALO_Q4 (Strix Halo): a greedy request without penalties takes its tokens from the device argmax (the first index of the maximum, as pick) and the device's finite check
        // (every 97th logit, as finite_row) instead of copying the 248,320 logits of every token to the host
        const bool dev_pick = E.halo_mode() != 0 && q.temperature <= 0.0f && !q.has_penalty();
        int dev_tok = -1;
        std::vector<const float*> crow;
        int done = start;
        bool cancelled = false;
        int last_off = 0, last_n = 0;   // the last prefill chunk: the drafter's rows need it once the first token is known
        lg.clear();
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));   // the engine gathers the next chunk's PLE rows while the GPU runs this one
            if (mm_req) chunk_rows(E, mp, done, n, crow);   // the picture rows of this chunk replace the token embeddings
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, (last && !dev_pick) ? &lg : nullptr, err, (last && dev_pick) ? &dev_tok : nullptr)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (df2_dev && !mm_req) {
                if (!df2_dev->ingest_taps(E.taps_dev(), n, done, E.stream(), err)) {
                    proto("ERR dflash2: %s", err.c_str());
                    return 1;
                }
                if (df2_run) df2_run->ingest_suffix_host(q.ids.data() + done, n, E.stream());
            }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        // ---- decode
        int made = 0;
        long spec_offered = 0, spec_accepted = 0;
        SpecStats sstats;   // this request's rounds: DONE reports offered / accepted drafts, SPEC the window statistics
        bool have_stats = false;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            int next = -1;
            if (dev_pick) {
                if (dev_tok < 0 || dev_tok >= V || !E.last_argmax_finite()) { finish = "nonfinite"; break; }
                next = dev_tok;
            } else {
                if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                apply_penalties(lg.data(), V, q, tok, cnt);
                next = pick(lg.data(), V, q, rng);
            }
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (df2_run && df2_dev && !mm_req && made == 1) {
                const bool sampled = q.temperature > 0.0f || q.has_penalty();
                Q4Dflash2Runner::Stats df2_st;
                bool need_plain = false;
                auto on_stop = [&]() -> bool {
                    if (in.stop.load()) { finish = "cancel"; return true; }
                    return false;
                };
                if (!sampled && E.window_ok(cfg.df2_tree_n)) {
                    std::vector<int> df2_out;
                    auto on_tok = [&](int dt) -> bool {
                        tok.push_back(dt);
                        ++made;
                        proto("T %d", dt);
                        if (is_eos(dt)) { finish = "stop"; return false; }
                        if (in.stop.load()) { finish = "cancel"; return false; }
                        return true;
                    };
                    if (!df2_run->decode_greedy(E, *df2_dev, next, limit, cfg.eos, cfg.df2_tree_n, cfg.draft_conf,
                                                df2_out, df2_st, err, on_tok, on_stop, &need_plain)) {
                        proto("ERR dflash2: %s", err.c_str());
                        return 1;
                    }
                    spec_offered += static_cast<long>(df2_st.rounds) * std::max(1, cfg.df2_tree_n - 1);
                    spec_accepted += std::max<long>(0, static_cast<long>(df2_out.size()) - 1 - df2_st.rounds);
                } else {
                    SpecSampling sp;
                    sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                    sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                    auto on_tok_sampled = [&](int dt) -> bool {
                        proto("T %d", dt);
                        if (is_eos(dt)) { finish = "stop"; return false; }
                        if (in.stop.load()) { finish = "cancel"; return false; }
                        return true;
                    };
                    const int s_n = std::max(2, std::min(8, cfg.df2_tree_n));
                    if (!df2_run->decode_sampled(E, *df2_dev, tok, made, limit, sp, rng, s_n, cfg.draft_conf,
                                                 on_tok_sampled, on_stop, df2_st, need_plain, err)) {
                        proto("ERR dflash2: %s", err.c_str());
                        return 1;
                    }
                    spec_offered += static_cast<long>(df2_st.rounds) * std::max(1, s_n - 1);
                    spec_accepted += std::max<long>(0, static_cast<long>(df2_st.tokens) - df2_st.rounds);
                }
                fed = E.pos();
                if (!need_plain || made >= limit || std::string(finish) != "length") break;
                const int pos0 = E.pos();
                dev_tok = -1;
                if (!E.forward(&tok.back(), 1, 1, dev_pick ? nullptr : &lg, err, dev_pick ? &dev_tok : nullptr)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                if (!df2_dev->ingest_taps(E.taps_dev(), 1, pos0, E.stream(), err)) {
                    proto("ERR dflash2: %s", err.c_str());
                    return 1;
                }
                df2_run->ingest_suffix_host(&tok.back(), 1, E.stream());
                fed = E.pos();
                continue;
            }
            if (spec && !mm_req && made == 1) {
                // speculative rounds for the rest of the request (the first token above came from the prefill logits through the normal sampler)
                SpecSampling sp;
                sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                have_stats = true;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                    !spec->decode(tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto("T %d", t);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      if (in.stop.load()) { finish = "cancel"; return false; }
                                      return true;
                                  },
                                  [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, &sstats, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                for (int j = 0; j < 8; ++j) { spec_offered += sstats.tried[j]; spec_accepted += sstats.accepted[j]; }   // MTP windows (the default path: unchanged) ...
                spec_offered += sstats.ext_drafted; spec_accepted += sstats.ext_accepted;                                // ... plus the drafts of host windows (--lookup / --num-draft)
                fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                // no room for another window: feed the pending token and finish one token at a time
                dev_tok = -1;
                if (!E.forward(&tok.back(), 1, 1, dev_pick ? nullptr : &lg, err, dev_pick ? &dev_tok : nullptr)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                fed = E.pos();
                continue;
            }
            dev_tok = -1;
            if (!E.forward(&next, 1, 1, dev_pick ? nullptr : &lg, err, dev_pick ? &dev_tok : nullptr)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::string(finish) == "nonfinite") {
            tok.clear();
            fed = 0;
            E.reset();
            if (spec) spec->reset();
            if (df2_dev) df2_dev->reset(E.stream());
            if (df2_run) df2_run->reset_suffix(E.stream());
        }   // drop the cached state: the next request reads its prompt from the start
        if (have_stats && sstats.rounds > 0)   // spec rounds of this request: tokens kept, window widths, tokens that came from host drafts ("forced"), per source rounds / drafted / accepted
            proto("SPEC rounds=%ld tokens=%ld width=%ld forced=%ld ext_rounds=%ld ext_drafted=%ld mtp_rounds=%ld mtp_drafted=%ld mtp_accepted=%ld lk_rounds=%ld lk_drafted=%ld lk_accepted=%ld num_rounds=%ld num_drafted=%ld num_accepted=%ld verify_ms=%.1f",
                  sstats.rounds, sstats.tokens, sstats.width_sum, sstats.ext_accepted, sstats.ext_rounds, sstats.ext_drafted, sstats.src_rounds[0], sstats.src_drafted[0], sstats.src_accepted[0],
                  sstats.src_rounds[1], sstats.src_drafted[1], sstats.src_accepted[1], sstats.src_rounds[2], sstats.src_drafted[2], sstats.src_accepted[2], sstats.verify_ms);
        if (have_stats && sstats.rounds > 0 && sstats.src_rounds[0] > 0) {   // MTP chain: acceptance per depth (accepted/tried over the MTP rounds, comma separated)
            std::string d;
            for (int j = 0; j < 8 && sstats.tried[j] > 0; ++j) d += (j ? "," : "") + std::to_string(sstats.accepted[j]) + "/" + std::to_string(sstats.tried[j]);
            proto("SPEC2 depth=%s", d.c_str());
        }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0", made, T0, prompt_ms, decode_ms, finish, spec_accepted, spec_offered, start);
        (void)t_req;
    }
    return 0;
}

}  // namespace strata::q4lite
