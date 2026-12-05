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

#include "q4_engine.hpp"
#include "q4_mtp.hpp"

#include <algorithm>
#include <atomic>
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
    int spec_k = 2;                                   // drafts per round
    // q4dev: called once after the warm-up requests (every CUDA graph and lazily allocated workspace exists then): the caller fills the card with experts
    std::function<void()> after_warmup;
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline bool g_quiet = false;    // q4dev: the warm-up requests before READY print nothing
inline void proto(const char* fmt, ...) {
    if (g_quiet) return;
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

// q4dev conversation cache: pinned host blobs (fast DMA), snapshots of the forward state and parked conversations
struct Pinned {
    uint8_t* p = nullptr;
    size_t n = 0;
    Pinned() = default;
    explicit Pinned(size_t bytes) {
        if (bytes && cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocDefault) == cudaSuccess) n = bytes;
        else { (void)cudaGetLastError(); p = nullptr; }
    }
    ~Pinned() { if (p) cudaFreeHost(p); }
    Pinned(Pinned&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Pinned& operator=(Pinned&& o) noexcept { if (this != &o) { if (p) cudaFreeHost(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; } return *this; }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
};
struct Snap { int pos = 0; Pinned b; };                       // Q4Engine::snap at pos (needs the KV of [0, pos) in place)
struct Parked {                                               // a conversation set aside: its KV (and the drafter's) up to kv_pos and its snapshots
    std::vector<int> tok;
    int kv_pos = 0;
    Pinned kv, mtp;
    std::vector<Snap> snaps;
    uint64_t stamp = 0;
    size_t bytes() const { size_t b = kv.n + mtp.n; for (const Snap& x : snaps) b += x.b.n; return b; }
};
inline int env_or(const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; }
inline int lcp(const std::vector<int>& a, const std::vector<int>& b) { const size_t m = std::min(a.size(), b.size()); size_t i = 0; while (i < m && a[i] == b[i]) ++i; return static_cast<int>(i); }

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
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_image = false;
    int loop_passes = 0;       // GEN loop_passes=N (0: not given)
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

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
        if (key == "image") r.has_image = true;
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

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded) and idle.  Returns the process exit code.
inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;

    LineInput in;
    std::string err;
    bool res_bypass = false;   // the Loop mode the resident state was built in (a request of the other mode reads its prompt again)
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    int fed = 0;               // positions of tok whose KV / state is resident (== E.pos() when valid)
    std::vector<float> lg;
    std::vector<int> cnt;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };

    // ---- q4dev conversation cache (see Snap / Parked).  STRATA_Q4_CONV_CACHE_MIB (16384; 0 = off: the stock single-conversation reuse), STRATA_Q4_CKPT_EVERY (4096 tokens),
    // STRATA_Q4_CONV_MIN (1024: shorter prompts take no snapshots and are not parked), STRATA_Q4_CONV_SLOTS (4 parked conversations)
    const uint64_t cc_budget = static_cast<uint64_t>(std::max(0, env_or("STRATA_Q4_CONV_CACHE_MIB", 16384))) << 20;
    const int cc_every = std::max(256, env_or("STRATA_Q4_CKPT_EVERY", 4096)), cc_min = std::max(16, env_or("STRATA_Q4_CONV_MIN", 1024)), cc_slots = std::max(0, env_or("STRATA_Q4_CONV_SLOTS", 4));
    bool cc_on = cc_budget > 0 && cfg.loop_passes < 2;
    std::vector<Snap> rs;            // snapshots of the resident conversation, ascending pos
    std::vector<Parked> parked;
    uint64_t cc_tick = 0;
    auto cc_used = [&]() { size_t b = 0; for (const Snap& x : rs) b += x.b.n; for (const Parked& P : parked) b += P.bytes(); return static_cast<uint64_t>(b); };
    auto cc_log = [&](const char* what, int tokens, uint64_t bytes) {
        std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens (%.0f MiB) parked=%zu bytes=%llu\n", what, tokens, bytes / 1048576.0, parked.size(), static_cast<unsigned long long>(cc_used()));
    };
    auto cc_room = [&](uint64_t need) -> bool {   // evict parked conversations (least recently used first), then thin the resident snapshots (keep the first and the last)
        if (cc_used() + need > cc_budget) { std::string se; E.sync(se); }   // q4dev: no queued snapshot copy may still write into a buffer freed here
        while (cc_used() + need > cc_budget && !parked.empty()) {
            size_t lru = 0;
            for (size_t i = 1; i < parked.size(); ++i) if (parked[i].stamp < parked[lru].stamp) lru = i;
            std::fprintf(stderr, "strata serve: conversation cache: dropped 1 superseded conversation of %d tokens parked=%zu\n", parked[lru].kv_pos, parked.size() - 1);
            parked.erase(parked.begin() + static_cast<long>(lru));
        }
        while (cc_used() + need > cc_budget && rs.size() > 2) rs.erase(rs.begin() + 1);
        return cc_used() + need <= cc_budget;
    };
    auto cc_snap = [&]() {   // a snapshot of the resident state at E.pos()
        const int at = E.pos();
        if (!rs.empty() && rs.back().pos >= at) { std::string se; E.sync(se); }
        while (!rs.empty() && rs.back().pos >= at) rs.pop_back();
        const size_t need = E.snap_bytes();
        if (!cc_room(need)) { std::fprintf(stderr, "strata serve: conversation cache: skip parking (no room for a snapshot at %d)\n", at); return; }
        Snap sn;
        sn.pos = at;
        sn.b = Pinned(need);
        std::string e2;
        if (!sn.b.p) { std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking\n"); return; }
        if (!E.snap_save(sn.b.p, e2)) { std::fprintf(stderr, "q4dev cache: snapshot at %d failed: %s\n", at, e2.c_str()); return; }
        rs.push_back(std::move(sn));
    };
    // the resident conversation into a parked slot (its KV up to its last snapshot); false: not worth it / no room
    auto cc_park = [&]() -> bool {
        if (rs.empty() || rs.back().pos < cc_min || cc_slots == 0) return false;
        const int R = rs.back().pos;
        const size_t kvb = E.kv_bytes(R), mb = cfg.mtp ? cfg.mtp->kv_bytes(R) : 0;
        Parked P;
        P.snaps = std::move(rs);
        rs.clear();
        parked.push_back(std::move(P));   // counted while room is made (its snapshots are already in the budget)
        Parked* pp = &parked.back();
        pp->stamp = ~0ull;                // not evicted by the room it needs itself
        if (!cc_room(kvb + mb)) { parked.pop_back(); std::fprintf(stderr, "strata serve: conversation cache: skip parking (no room for %d tokens)\n", R); return false; }
        pp = nullptr;
        for (Parked& x : parked) if (x.stamp == ~0ull) pp = &x;
        if (!pp) return false;
        pp->tok.assign(tok.begin(), tok.begin() + std::min<size_t>(tok.size(), static_cast<size_t>(R)));
        pp->kv_pos = R;
        pp->kv = Pinned(kvb);
        if (mb) pp->mtp = Pinned(mb);
        std::string e2;
        bool ok = pp->kv.p && (!mb || pp->mtp.p) && E.kv_save(R, pp->kv.p, e2) && (!mb || cfg.mtp->kv_io(R, pp->mtp.p, true, e2));
        if (!ok) {
            std::fprintf(stderr, "strata serve: conversation cache: allocation failed; skip parking (%s)\n", e2.c_str());
            for (size_t i = 0; i < parked.size(); ++i) if (parked[i].stamp == ~0ull) { parked.erase(parked.begin() + static_cast<long>(i)); break; }
            return false;
        }
        pp->stamp = ++cc_tick;
        while (static_cast<int>(parked.size()) > cc_slots) {
            size_t lru = 0;
            for (size_t i = 1; i < parked.size(); ++i) if (parked[i].stamp < parked[lru].stamp) lru = i;
            std::fprintf(stderr, "strata serve: conversation cache: dropped 1 superseded conversation of %d tokens parked=%zu\n", parked[lru].kv_pos, parked.size() - 1);
            parked.erase(parked.begin() + static_cast<long>(lru));
        }
        cc_log("parked", R, kvb + mb);
        return true;
    };

    // one request: 0 = answered (or refused with ERR), 1 = fatal (the engine exits)
    auto handle = [&](GenReq& q) -> int {
        in.stop.store(false);
        if (q.has_image) { proto("ERR image: this engine has no picture reader yet (--vision is not built)"); return 0; }
        bool bypass = false;   // the owner's Loop: loop_passes=1 = the stock single pass, loop_passes=T (or none) = the loop
        if (q.loop_passes != 0) {
            if (q.loop_passes == 1) bypass = cfg.loop_passes >= 2;
            else if (q.loop_passes != cfg.loop_passes) { proto("ERR loop_passes: 1 or %d (the loaded --loop), got %d", cfg.loop_passes >= 2 ? cfg.loop_passes : 1, q.loop_passes); return 0; }
        }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); return 0; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return 0; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); return 0; }
        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));

        // ---- prefix reuse
        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[common] == q.ids[common]) ++common;
        }
        int start = 0;
        if (fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;   // the resident state is a prefix of this prompt
        if (start > 0 && bypass != res_bypass) start = 0;
        bool cc_restored = false;
        if (cc_on && start == 0) {
            const int lim = std::min(common, T0 - 1);
            int bpos = 0;                                       // the best snapshot of the resident conversation inside the common prefix
            for (const Snap& x : rs) if (x.pos <= lim && x.pos > bpos) bpos = x.pos;
            if (bypass != res_bypass) bpos = 0;
            int cpos = 0, ci = -1;                              // ... and of the parked ones
            for (size_t i = 0; i < parked.size(); ++i) {
                const int li = std::min(lcp(parked[i].tok, q.ids), T0 - 1);
                for (const Snap& x : parked[i].snaps) if (x.pos <= li && x.pos <= parked[i].kv_pos && x.pos > cpos) { cpos = x.pos; ci = static_cast<int>(i); }
            }
            std::string e2;
            if (bpos > 0 && bpos >= cpos) {
                // back to a snapshot of this conversation.  When the resident goes much further (another branch of a shared prefix: a sub-agent, a retry), park it first.
                const int R = rs.empty() ? 0 : rs.back().pos;
                int p_loaded = 0;
                if (R >= bpos + cc_min && cc_park()) {
                    Parked& P = parked.back();
                    for (const Snap& x : P.snaps) if (x.pos == bpos && E.snap_load(x.b.p, p_loaded, e2)) break;
                } else {
                    for (const Snap& x : rs) if (x.pos == bpos && E.snap_load(x.b.p, p_loaded, e2)) break;
                    while (!rs.empty() && rs.back().pos > bpos) rs.pop_back();
                }
                if (p_loaded == bpos) {
                    start = bpos;
                    cc_restored = true;
                    if (rs.empty()) cc_snap();   // the new branch starts with its fork point
                    std::fprintf(stderr, "q4dev cache: back to the snapshot at %d of the resident conversation (common prefix %d of %d)\n", bpos, common, T0);
                }
            } else if (cpos > 0 && cpos < parked[static_cast<size_t>(ci)].snaps.back().pos) {
                // a fork inside a parked conversation (a shared prefix): load a copy, the parked conversation stays as it is
                const uint64_t kKeep = ~0ull - 1;
                parked[static_cast<size_t>(ci)].stamp = kKeep;
                cc_park();
                size_t k = 0;
                while (k < parked.size() && parked[k].stamp != kKeep) ++k;
                Parked& P = parked[k];
                P.stamp = ++cc_tick;
                int p_loaded = 0;
                bool ok = E.kv_load(P.kv_pos, P.kv.p, e2) && (!cfg.mtp || !P.mtp.p || cfg.mtp->kv_io(P.kv_pos, P.mtp.p, false, e2));
                if (ok) { ok = false; for (const Snap& x : P.snaps) if (x.pos == cpos && E.snap_load(x.b.p, p_loaded, e2)) { ok = p_loaded == cpos; break; } }
                rs.clear();
                if (ok) {
                    start = cpos;
                    cc_restored = true;
                    cc_snap();   // the fork point, the new resident conversation's first snapshot
                    cc_log("restored", cpos, P.kv.n + P.mtp.n);
                } else std::fprintf(stderr, "q4dev cache: restore failed (%s): reading the prompt from the start\n", e2.c_str());
            } else if (cpos > 0) {
                // the new prompt continues a whole parked conversation: it becomes the resident one
                const uint64_t kKeep = ~0ull - 1;                       // the chosen slot: never the least recently used while the resident one is parked
                parked[static_cast<size_t>(ci)].stamp = kKeep;
                cc_park();
                size_t k = 0;
                while (k < parked.size() && parked[k].stamp != kKeep) ++k;
                Parked P = std::move(parked[k]);
                parked.erase(parked.begin() + static_cast<long>(k));
                int p_loaded = 0;
                bool ok = E.kv_load(P.kv_pos, P.kv.p, e2) && (!cfg.mtp || !P.mtp.p || cfg.mtp->kv_io(P.kv_pos, P.mtp.p, false, e2));
                if (ok) { ok = false; for (const Snap& x : P.snaps) if (x.pos == cpos && E.snap_load(x.b.p, p_loaded, e2)) { ok = p_loaded == cpos; break; } }
                if (ok) {
                    rs.clear();
                    for (Snap& x : P.snaps) if (x.pos <= cpos) rs.push_back(std::move(x));
                    start = cpos;
                    cc_restored = true;
                    cc_log("restored", cpos, P.kv.n + P.mtp.n);
                } else {
                    std::fprintf(stderr, "q4dev cache: restore failed (%s): reading the prompt from the start\n", e2.c_str());
                    rs.clear();
                }
            } else if (fed > 0) {
                cc_park();   // a different conversation: set the resident one aside
                rs.clear();
            }
        }
        if (start == 0) {
            E.reset();
            fed = 0;
            rs.clear();
        } else if (cc_restored) fed = start;
        if (cfg.loop_passes >= 2) { E.set_loop_bypass(bypass); res_bypass = bypass; }
        if (spec) spec->resume_at(start);   // keeps the drafter only when it covers exactly the resident positions
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks
        const double t0 = now_s();
        int done = start;
        bool cancelled = false;
        int last_off = 0, last_n = 0;   // the last prefill chunk: the drafter's rows need it once the first token is known
        lg.clear();
        const bool cc_take = cc_on && !g_quiet && T0 - 1 >= cc_min;
        auto next_n = [&](int d) {   // the chunk at d: at most cfg.chunk, ending on a snapshot point (every cc_every tokens and T0 - 1) when the cache takes snapshots
            int n = std::min(cfg.chunk, T0 - d);
            if (cc_take) {
                if (d < T0 - 1 && d + n > T0 - 1) n = T0 - 1 - d;
                const int nb = (d / cc_every + 1) * cc_every;
                if (nb < T0 - 1 && d + n > nb) n = nb - d;
            }
            return n;
        };
        while (done < T0) {
            const int n = next_n(done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, next_n(done + n));   // the engine gathers the next chunk's PLE rows while the GPU runs this one
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (spec) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) {   // q4dev: queued on the last stage's thread
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
            }
            done += n;
            fed = done;
            if (cc_take && !last && done >= cc_min && (done == T0 - 1 || done % cc_every == 0)) cc_snap();
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        if (!E.sync(err)) {   // q4dev: the stage threads are done with this prompt (a cancelled one too)
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            return 0;
        }

        // ---- decode
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
            apply_penalties(lg.data(), V, q, tok, cnt);
            const int next = pick(lg.data(), V, q, rng);
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load()) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && made == 1) {
                // speculative rounds for the rest of the request (the first token above came from the prefill logits through the normal sampler)
                SpecSampling sp;
                sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
                sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                    !spec->decode(tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto("T %d", t);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      if (in.stop.load()) { finish = "cancel"; return false; }
                                      return true;
                                  },
                                  [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; }, nullptr, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                // no room for another window: feed the pending token and finish one token at a time
                if (!E.forward(&tok.back(), 1, 1, &lg, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                fed = E.pos();
                continue;
            }
            if (!E.forward(&next, 1, 1, &lg, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::string(finish) == "nonfinite") { tok.clear(); fed = 0; E.reset(); if (spec) spec->reset(); rs.clear(); }   // drop the cached state: the next request reads its prompt from the start
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s 0 0 %d 0 0", made, T0, prompt_ms, decode_ms, finish, start);
        return 0;
    };

    // ---- q4dev warm-up: every CUDA graph (plain decode, the verify / commit windows greedy and sampled, each window size, the plain tail after the
    // last window) and every lazily allocated workspace (a full prefill chunk) exists before READY, so nothing is allocated later on a full card.
    // Then the caller fills the card with experts down to its floor.  STRATA_Q4_NO_WARMUP=1 skips it.
    if (!std::getenv("STRATA_Q4_NO_WARMUP")) {
        const double tw = now_s();
        g_quiet = true;
        std::mt19937_64 wr(12345);
        auto prompt = [&](int n) {
            std::vector<int> v(static_cast<size_t>(n));
            for (int& x : v) x = 1000 + static_cast<int>(wr() % 90000);
            return v;
        };
        int rc = 0;
        for (int pass = 0; pass < 2 && rc == 0; ++pass) {          // twice: the first run of a window is eager, the second captures its graphs
            GenReq big;
            big.max_new = 12;
            big.ids = prompt(std::min(cfg.chunk + 16, max_ctx / 2));   // one full prefill chunk and a short one
            rc = handle(big);
            for (int t = 0; t < 2 && rc == 0; ++t)                    // greedy and sampled windows
                for (int n = 2; n <= 10 && rc == 0; ++n) {
                    GenReq q;
                    q.max_new = n;
                    q.temperature = t ? 0.7f : 0.0f;
                    q.ids = prompt(24);
                    rc = handle(q);
                }
        }
        g_quiet = false;
        rs.clear();
        parked.clear();
        tok.clear();
        fed = 0;
        E.reset();
        if (spec) spec->reset();
        if (rc != 0) { proto("ERR warm-up: %s", err.c_str()); return 1; }
        std::fprintf(stderr, "q4dev: warm-up %.1f s\n", now_s() - tw);
    }
    if (cfg.after_warmup) cfg.after_warmup();
    if (cc_on) std::fprintf(stderr, "q4dev cache: on: %.0f MiB of pinned RAM, a snapshot every %d tokens and at each prompt's end, %d parked conversations, from %d tokens\n", cc_budget / 1048576.0, cc_every, cc_slots, cc_min);

    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=0 loop=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.loop_passes >= 2 ? 1 : 0,
          cfg.loop_passes >= 2 ? (" loop_passes=" + std::to_string(cfg.loop_passes)).c_str() : "", cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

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
        if (handle(q) != 0) return 1;
    }
    return 0;
}

}  // namespace strata::q4lite
