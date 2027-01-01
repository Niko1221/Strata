// engine/src/inkling2/ink_serve.h - Continuous-Batching (1..64 slots) `--serve` Protocol Engine for strata-inkling
// Speaks Strata's native line protocol (INFO / READY / GEN / BGEN / BCO / STOP / BSTOP / BYIELD / QUIT -> PP / T / DONE / BADM / BT / BDONE / BCOK / IMG / ERR)
// PLUS extended protocol commands (HELLO / GENERATE <req_id> / CANCEL <req_id> / STATS) on the same non-blocking stdin loop.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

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
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ink_backend.h"
#include "strata/models/inkling2/execution.hpp"
#include "ink_batch.h"
#include "ink_conv_disk.h"
#include "ink_gov.h"
#include "ink_manifest.h"
#include "ink_pic_reuse.h"
#include "ink_vision.h"
#include "ink_vision_policy.h"

namespace ink2 {

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

struct SampleOpts {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 64;
    float min_p = 0.0f;
    float rep = 1.0f;
    float freq = 0.0f;
    float pres = 0.0f;
    int last_n = 64;
    uint64_t seed = 0;
    int hold_budget = 0;       // hold=N:ID reasoning budget
    int32_t hold_token_id = -1;
    int pen_from = 0;

    bool greedy() const noexcept { return temperature <= 0.0f; }
    bool penalties() const noexcept { return rep != 1.0f || freq != 0.0f || pres != 0.0f; }
};

// The K best token ids of lg[0..V-1], best first: larger logit first, the smaller id first on equal logits.  Exactly what
// std::partial_sort over an iota with that order leaves in idx[0..K-1], but one pass over the row (about 0.1 ms for V = 200058
// instead of a few ms), because every sampled token of every slot pays it on the host (#6779: 16..64 slots, temperature > 0).
inline void ink_top_k_ids(const float* lg, int V, int K, std::vector<int>& idx) {
    K = std::max(0, std::min(K, V));
    idx.assign((size_t)K, 0);
    if (K == 0) return;
    std::vector<float> val((size_t)K);
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float v = lg[i];
        if (n == K && !(v > val[K - 1])) continue;   // a later id with an equal logit sorts after the kept ones
        int j = (n < K) ? n++ : K - 1;
        while (j > 0 && v > val[j - 1]) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; --j; }
        val[j] = v;
        idx[j] = i;
    }
}

// The sampling step once the K best candidates are known: tv[i] is the logit of token ti[i], best first (larger logit first, the
// smaller id first on equal logits), K = min(top_k, vocab, 128).  Shared by sample_logits (candidates found on the host) and the
// candidate rows a backend returns (forward_batch_cand), so both give the same token for the same seed.
inline int32_t ink_sample_top(const float* tv, const int* ti, int K, const SampleOpts& s, std::mt19937_64& rng) {
    std::vector<double> p(K);
    double mx = tv[0], sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((tv[i] - mx) / static_cast<double>(s.temperature));
        sum += p[i];
    }
    for (double& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.0f) {
        const double thr = static_cast<double>(s.min_p) * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= static_cast<double>(s.top_p)) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    for (int i = 0; i < keep; ++i) z += p[i];
    std::uniform_real_distribution<double> u(0.0, z);
    const double r = u(rng);
    double c = 0.0;
    for (int i = 0; i < keep; ++i) {
        c += p[i];
        if (r <= c) return ti[i];
    }
    return ti[keep - 1];
}

// Sampling from a candidate row (ink2::CandRows, `cand` = the row's kInkCandidates entries).  Only for a slot without penalties:
// a penalty changes logits anywhere in the row before the best are picked, so such a slot needs its full row.
inline int32_t sample_candidates(const float* cv, const int32_t* ci, int V, const SampleOpts& s, std::mt19937_64& rng) {
    if (s.greedy()) return ci[0];
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    return ink_sample_top(cv, ci, K, s, rng);
}

inline int32_t sample_logits(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.penalties() && s.last_n > 0) {
        size_t start = static_cast<size_t>(std::max(0, s.pen_from));
        if (hist.size() > start) {
            size_t from = (hist.size() - start > static_cast<size_t>(s.last_n)) ? (hist.size() - static_cast<size_t>(s.last_n)) : start;
            std::unordered_map<int32_t, int> cnt;
            for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
            for (const auto& kv : cnt) {
                if (kv.first < 0 || kv.first >= V) continue;
                float& x = lg[kv.first];
                if (s.rep != 1.0f) x = (x > 0.0f) ? (x / s.rep) : (x * s.rep);
                x -= static_cast<float>(kv.second) * s.freq + (s.pres != 0.0f ? s.pres : 0.0f);
            }
        }
    }
    if (s.greedy()) {
        int32_t best = 0;
        float mx = lg[0];
        for (int i = 1; i < V; ++i) {
            if (lg[i] > mx) { mx = lg[i]; best = i; }
        }
        return best;
    }
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    std::vector<int> idx;
    ink_top_k_ids(lg, V, K, idx);
    std::vector<float> tv((size_t)K);
    for (int i = 0; i < K; ++i) tv[(size_t)i] = lg[idx[(size_t)i]];
    return ink_sample_top(tv.data(), idx.data(), K, s, rng);
}

inline bool finite_logits(const float* lg, int V) noexcept {
    for (int i = 0; i < V; i += 67) if (!std::isfinite(lg[i])) return false;
    return true;
}

// Exact lossless speculative verification sampler for DSpark (Leviathan et al., 2023):
// Given target logits `lg[0..V-1]` and a deterministic draft token `draft_tok`:
//   - If greedy: picks argmax and accepts iff argmax == draft_tok.
//   - If non-greedy (temperature > 0 / top_k / min_p / top_p / penalties):
//     Computes exact target distribution p(x), accepts `draft_tok` with probability p(draft_tok),
//     else samples from exact residual p(x) / (1 - p(draft_tok)) over x != draft_tok.
// Marginal distribution of emitted tokens is 100% mathematically identical to sample_logits()!
inline int32_t verify_draft_logits(
    float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist,
    std::mt19937_64& rng, int32_t draft_tok, bool& accepted) {
    accepted = false;
    if (s.greedy()) {
        const int32_t tok = sample_logits(lg, V, s, hist, rng);
        accepted = (tok == draft_tok);
        return tok;
    }
    if (s.penalties() && s.last_n > 0) {
        size_t start = static_cast<size_t>(std::max(0, s.pen_from));
        if (hist.size() > start) {
            size_t from = (hist.size() - start > static_cast<size_t>(s.last_n)) ? (hist.size() - static_cast<size_t>(s.last_n)) : start;
            std::unordered_map<int32_t, int> cnt;
            for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
            for (const auto& kv : cnt) {
                if (kv.first < 0 || kv.first >= V) continue;
                float& x = lg[kv.first];
                if (s.rep != 1.0f) x = (x > 0.0f) ? (x / s.rep) : (x * s.rep);
                x -= static_cast<float>(kv.second) * s.freq + (s.pres != 0.0f ? s.pres : 0.0f);
            }
        }
    }
    const int K = std::min(std::max(1, s.top_k), std::min(V, 128));
    std::vector<int> idx;
    ink_top_k_ids(lg, V, K, idx);
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0.0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / static_cast<double>(s.temperature));
        sum += p[i];
    }
    for (double& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.0f) {
        const double thr = static_cast<double>(s.min_p) * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.0f) {
        double c = 0.0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= static_cast<double>(s.top_p)) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0.0;
    int draft_pos = -1;
    for (int i = 0; i < keep; ++i) {
        z += p[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    if (z <= 0.0) return idx[0];
    const double p_draft = (draft_pos >= 0) ? (p[draft_pos] / z) : 0.0;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    if (draft_pos >= 0 && (keep == 1 || u01(rng) < p_draft)) {
        accepted = true;
        return draft_tok;
    }
    // Rejected: sample from residual p(x) over i != draft_pos
    const double z_rem = z - (draft_pos >= 0 ? p[draft_pos] : 0.0);
    if (z_rem <= 0.0) {
        accepted = (draft_pos >= 0);
        return (draft_pos >= 0) ? draft_tok : idx[0];
    }
    const double r = u01(rng) * z_rem;
    double c = 0.0;
    int last_valid = idx[0];
    for (int i = 0; i < keep; ++i) {
        if (i == draft_pos) continue;
        last_valid = idx[i];
        c += p[i];
        if (r <= c) return idx[i];
    }
    return last_valid;
}

// Anti-loop repetition detector (#8178 / INK-05): raised thresholds (256 repeats for 1..4-token periods,
// 64 repeats for 5..32-token periods) so legitimate long runs of repeated characters, tables, or zero grids
// are never falsely truncated while genuine infinite repetition loops still terminate cleanly.
inline bool detect_repetition_loop(const std::vector<int32_t>& gen_ids) noexcept {
    const size_t n = gen_ids.size();
    if (n < 256) return false;
    for (size_t period = 1; period <= 32; ++period) {
        const size_t need_reps = (period <= 4) ? 256 : 64;
        if (n < period * need_reps) continue;
        bool match = true;
        for (size_t k = 0; k < period * (need_reps - 1); ++k) {
            if (gen_ids[n - 1 - k] != gen_ids[n - 1 - k - period]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

struct ParsedGen {
    std::string cmd;      // GEN, BGEN, GENERATE
    int slot = 0;         // for BGEN <slot> ...
    std::string req_id;   // for GENERATE <req_id> ...
    int max_new = 128;
    SampleOpts s;
    std::vector<int32_t> ids;
    std::vector<std::string> images;
    int pin = 0;          // shared-prefix checkpoint boundary (tokens)
    bool prefill_only = false;
    bool slot_read = false;
    bool no_ckpt = false; // ckpt=0: save no prompt-end checkpoint for this request and keep the slot's (a continuation pass)
};

inline bool parse_id_list(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        char* ee = nullptr;
        long v = std::strtol(s.c_str() + p, &ee, 10);
        if (ee == s.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(ee - s.c_str());
        if (p < s.size() && s[p] == ',') ++p;
    }
    return !out.empty();
}

inline bool parse_gen_cmd(const std::string& line, ParsedGen& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.empty()) return false;
    r.cmd = w[0];
    size_t arg_idx = 1;
    if (r.cmd == "BGEN") {
        if (w.size() < 4) { err = "expected: BGEN <slot> <max_new> [k=v ...] <ids>"; return false; }
        r.slot = std::atoi(w[1].c_str());
        arg_idx = 2;
    } else if (r.cmd == "GENERATE") {
        if (w.size() < 4) { err = "expected: GENERATE <req_id> <max_new> [k=v ...] <ids>"; return false; }
        r.req_id = w[1];
        arg_idx = 2;
    } else if (r.cmd == "GEN") {
        if (w.size() < 3) { err = "expected: GEN <max_new> [k=v ...] <ids>"; return false; }
        r.slot = 0;
        arg_idx = 1;
    } else {
        err = "unknown command " + r.cmd;
        return false;
    }
    char* e = nullptr;
    long mn = std::strtol(w[arg_idx].c_str(), &e, 10);
    if (*e || mn < 0) { err = "bad max_new"; return false; }
    r.max_new = static_cast<int>(mn);

    for (size_t k = arg_idx + 1; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) { err = "bad key " + w[k]; return false; }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        double d = std::atof(val.c_str());
        if (key == "temperature") r.s.temperature = static_cast<float>(d);
        else if (key == "top_p") r.s.top_p = static_cast<float>(d);
        else if (key == "top_k") r.s.top_k = std::max(1, std::min(128, static_cast<int>(d)));
        else if (key == "min_p") r.s.min_p = static_cast<float>(d);
        else if (key == "penalty_repeat") r.s.rep = static_cast<float>(d);
        else if (key == "penalty_freq") r.s.freq = static_cast<float>(d);
        else if (key == "penalty_present") r.s.pres = static_cast<float>(d);
        else if (key == "penalty_last_n") r.s.last_n = static_cast<int>(d);
        else if (key == "pen_from") r.s.pen_from = static_cast<int>(d);
        else if (key == "seed") r.s.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "pin") {
            char* end = nullptr;
            const long n = std::strtol(val.c_str(), &end, 10);
            if (end == val.c_str() || *end || n <= 0 || n > INT32_MAX) {
                err = "bad pin boundary";
                return false;
            }
            r.pin = static_cast<int>(n);
        }
        else if (key == "prefill") r.prefill_only = (d != 0.0);
        else if (key == "slot_read") r.slot_read = (d != 0.0);
        else if (key == "ckpt") r.no_ckpt = (d == 0.0);
        else if (key == "image") r.images.push_back(pct_decode(val));
        else if (key == "hold") {
            size_t col = val.find(':');
            if (col != std::string::npos) {
                r.s.hold_budget = std::atoi(val.substr(0, col).c_str());
                r.s.hold_token_id = std::atoi(val.substr(col + 1).c_str());
            }
        } else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") {
            continue;
        } else {
            err = "unsupported key " + key;
            return false;
        }
    }
    return parse_id_list(w.back(), r.ids, err);
}

// ---- Non-blocking stdin reader thread ----
//
// The reader is detached: it sits in getline() on stdin and cannot be woken, so it can outlive run_serve_loop().  Its mutex, queue
// and flags therefore live in a State that the thread owns a share of (shared_ptr), never in this object: after QUIT the serve loop
// returns, `in` is destroyed while the backend is still being torn down (seconds on a big GPU model), and the harness closing stdin
// then woke the reader, which locked a destroyed mutex ("terminate called after throwing std::system_error: Invalid argument") or
// wrote into a freed stack frame (segmentation fault), in about 1 of 6 runs on every build.
class ServeInput {
public:
    void start() {
        auto st = st_;
        std::thread([st] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") st->solo_stop.store(true);
                std::lock_guard<std::mutex> lk(st->m);
                st->q.push_back(std::move(line));
                st->cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(st->m);
            st->eof = true;
            st->cv.notify_all();
        }).detach();
    }

    bool poll(std::string& out) {
        std::lock_guard<std::mutex> lk(st_->m);
        if (st_->q.empty()) return false;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return true;
    }

    bool wait_next(std::string& out) {
        std::unique_lock<std::mutex> lk(st_->m);
        st_->cv.wait(lk, [this] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return false;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return true;
    }

    // Like wait_next, for at most ms milliseconds: 1 = a line was read, 0 = nothing came in time, -1 = the input has ended.
    int wait_next_for(std::string& out, int ms) {
        std::unique_lock<std::mutex> lk(st_->m);
        st_->cv.wait_for(lk, std::chrono::milliseconds(std::max(1, ms)), [this] { return !st_->q.empty() || st_->eof; });
        if (st_->q.empty()) return st_->eof ? -1 : 0;
        out = std::move(st_->q.front());
        st_->q.pop_front();
        return 1;
    }

    bool is_eof() {
        std::lock_guard<std::mutex> lk(st_->m);
        return st_->eof && st_->q.empty();
    }

private:
    struct State {
        std::mutex m;
        std::condition_variable cv;
        std::deque<std::string> q;
        std::atomic<bool> solo_stop{false};
        bool eof = false;
    };
    std::shared_ptr<State> st_ = std::make_shared<State>();
};

/// After QUIT, with the backend already released: leave the process without exit()'s own teardown.  The stdin reader above is a detached thread
/// blocked in getline(); with stdin still open, exit() waits for it on glibc (it holds the stdio lock) and the engine never ended until its client
/// killed it.  Nothing is left to flush or free that matters here.
[[noreturn]] inline void leave_after_quit(int rc) {
    std::cout.flush();
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}

struct ActiveReq {
    bool active = false;
    bool is_solo = false;       // GEN vs BGEN / GENERATE
    bool is_ext_gen = false;    // GENERATE <req_id>
    std::string req_id;
    int slot = 0;
    int max_new = 0;
    int generated = 0;
    int prompt_len = 0;
    int prefill_pos = 0;        // next prompt token index to feed
    int cur_pos = 0;            // next decode position in slot
    int32_t next_tok = -1;      // token ready to feed in decode step
    SampleOpts s;
    std::mt19937_64 rng;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> prompt_img_idx;
    std::vector<float> img_embeds;
    std::vector<int32_t> hist;
    std::vector<int32_t> gen_ids;
    std::vector<int32_t> cached_prefix;       // tokens currently resident in slot KV
    std::vector<int32_t> prompt_ckpt_prefix;  // prompt-end checkpoint prefix saved before generation (#6627)
    // Pictures (0.2.25, ink_pic_reuse.h): the pad runs of this request's prompt with a SHA-256 of their pixels, those of the prompt the slot's cached_prefix
    // started from, and those inside prompt_ckpt_prefix. A resident prefix is reused only when the pictures inside it are the same pictures.
    std::vector<PicSpan> prompt_pics, cached_pics, ckpt_pics;
    int reused_tokens = 0;                    // prefix tokens reused for this request
    std::vector<int32_t> shared_prefix;
    int pin = 0;
    bool shared_pending = false;
    bool ckpt_pending = false;                // true while prefilling up to ckpt_at to save the prompt checkpoint
    int ckpt_at = 0;                          // where that checkpoint is taken: prompt_len - 1, or one token before the trailing level turn (--tail-role-token)
    double t_start = 0.0;
    double prompt_ms = 0.0;
    double decode_t0 = 0.0;
    int drafts_offered = 0;
    int drafts_accepted = 0;
    bool cancelled = false;
    bool admitted = false;
    bool slot_read = false;
    // STRATA_INK_SPEC=adapt governor state (measurement experiment, see run_serve_loop)
    int gov_plain_left = 0;    // plain decode steps still to run before the next speculative probe
    int gov_fail = 0;          // consecutive failed windows (the pause grows with it, ink_gov.h)
    int gov_calib_left = 0;    // plain steps to run first to learn what one plain step costs
    int gov_win_steps = 0;     // speculative steps in the current window
    int gov_win_emit = 0;      // tokens those steps produced
    double gov_gain = -1.0;    // smoothed gain of the last windows (< 0: none yet)
};

struct ServeConfig {
    bool engine_builder = false;
    std::string model_path;
    std::string vision_path;
    BackendOpts bopts;
    std::string draft_mode = "auto";  // auto | dspark | off
    bool force_cpu = false;
    bool anti_loop = true;
    // --tail-role-token ID (#7241, opt-in, -1 = off): the id of the token that opens a system turn (<|message_system|>).  A prompt that ends with a
    // short turn of that role (the thinking-effort turn Control puts at the END of the prompt, effort_position "end") has its prompt checkpoint one
    // token in front of that turn instead of at the end of the prompt, so a request that changes only the level reads only the tail.
    int64_t tail_role_token = -1;
    // --slot-cache-mib N (#7620, opt-in, 0 = off): host RAM for conversations parked when another request is about to overwrite their slot, and put back when
    // a later request continues one (a title, a summary request, a helper agent between two steps of a chat; the app puts a 12 GB card on one slot).
    int64_t slot_cache_bytes = 0;
    int park_min_tokens = 512;       // the shortest conversation worth parking (a shorter one is read again faster than it is moved); tests lower it
    // --conversation-cache-dir DIR / --conversation-cache-gb N (0.2.25 item 1, opt-in): a conversation parked (or still in its slot when the engine stops) is also written to a file in DIR,
    // and read back by the first request that continues it, also after a restart. Files of another model, engine build or K/V layout are ignored and removed; the folder is capped (LRU).
    std::string conv_cache_dir;
    int64_t conv_cache_bytes = 0;
    std::string version = "0.1.101";
};

/// Where the prompt checkpoint of `ids` goes: prompt_len - 1 (the end of the prompt; the default), or with tail_role_token >= 0 and a system turn
/// that starts within the last kTailTurnMaxTokens tokens: one token in front of that turn (the checkpoint then holds the conversation, whichever
/// level the next request asks for).  The turn must start after the first 16 tokens (the head's own level / tool turns are not a tail).
constexpr int kTailTurnMaxTokens = 64;
inline int prompt_ckpt_position(const std::vector<int32_t>& ids, int64_t tail_role_token) {
    const int n = static_cast<int>(ids.size());
    int at = n - 1;
    if (tail_role_token < 0) return at;
    for (int i = n - 1; i > 16 && n - i <= kTailTurnMaxTokens; --i)
        if (ids[i] == tail_role_token) return std::min(at, i - 1);
    return at;
}

inline int run_serve_loop(const ServeConfig& cfg, InkModelFile& mf, InkBackend& backend) {
    const InkCfg& c = mf.m.c;
    const int V = c.vocab_unpadded;
    const int chunk_sz = std::max(1, backend.effective_chunk() > 0 ? backend.effective_chunk() : cfg.bopts.chunk);
    // STRATA_INK_PREFILL_CAP=N: tokens of prompt read per step while another slot decodes (default 0 = no cap, as before).
    // It only moves time between the request that reads and the ones that decode (measured on an RTX 5090, 4096-token prompt read
    // while another request decodes: cap 64 / 128 / 256 / none = decode 24 / 21 / 17 / 12.6 tok/s, prompt first token after
    // 2.75 / 1.63 / 1.05 / 0.88 s), so it is opt-in; answers are identical for every value.
    int prefill_cap = 0;
    // STRATA_INK_NO_CAND=1: always copy the full logit rows to the host (the old way) instead of the backend's candidate rows.
    bool cand_ok = !(std::getenv("STRATA_INK_NO_CAND") && std::getenv("STRATA_INK_NO_CAND")[0] == '1');
    if (const char* e = std::getenv("STRATA_INK_PREFILL_CAP"); e && *e) prefill_cap = std::max(0, std::atoi(e));
    else prefill_cap = backend.preferred_prefill_cap_with_decoders();   // 0 on every backend except one that opts in (HIP R9700 / Strix fast mode)
    // STRATA_INK_PREFILL_MIN_SLOT=N: with many prompts queued at once, read at least N prompt tokens of a slot per step (oldest first) instead of
    // splitting the step's budget over all of them (default: the backend's own number, 0 on every backend except CUDA; 0 = the old split).
    int min_slot_chunk = backend.min_prefill_tokens_per_slot();
    if (const char* e = std::getenv("STRATA_INK_PREFILL_MIN_SLOT"); e && *e) min_slot_chunk = std::max(0, std::atoi(e));
    // STRATA_INK_PIC_REUSE=0: a prompt with pictures is read whole every turn (before 0.2.25). Default on: the prefix of the last prompt, its prompt-end checkpoint and the
    // encoded pictures are kept for a chat with pictures too, keyed by a SHA-256 of the exact pixels (ink_pic_reuse.h). STRATA_INK_PIC_CACHE_MB: cap of the encoded
    // pictures kept (default 256; 0 = none kept, the prefix is still reused).
    // The default (owner / coordinator decision 12-02: ON, because a resumed picture turn differs from a cold one exactly where a resumed text turn already does, see
    // phaseA-tests/notes-ink-025.md): kPicReuseDefault is the one line that flips it to opt-in (the variable then needs 1).
    constexpr bool kPicReuseDefault = true;
    const char* pic_reuse_env = std::getenv("STRATA_INK_PIC_REUSE");
    const bool pic_reuse = (pic_reuse_env && *pic_reuse_env) ? (pic_reuse_env[0] != '0') : kPicReuseDefault;
    PicCache pic_cache(256ull << 20);
    if (const char* e = std::getenv("STRATA_INK_PIC_CACHE_MB"); e && *e) pic_cache.set_cap(static_cast<size_t>(std::max(0, std::atoi(e))) << 20);
    const bool use_dspark = (cfg.draft_mode != "off") && backend.dspark_ready();   // the backend says whether a drafter runs: DSpark from the model file, or the DFlash 2 sidecar beside it
    // STRATA_INK_SPEC=block: measurement switch, greedy requests use the linear block-8 drafter + batch verify instead of the beam tree
    const char* spec_env = std::getenv("STRATA_INK_SPEC");
    const bool spec_tree = !(spec_env && std::string(spec_env) == "block");
    // STRATA_INK_SPEC=adapt: greedy drafting stays on only while one verify window is worth its cost. Per request, after every 12 speculative
    // steps: the smoothed tokens per step / (spec step ms / plain step ms) below 0.93 turns drafting off for 40 plain steps, then it probes again. The plain step
    // time is measured on the first 4 decode steps of the first request and refreshed by every plain step after that.
    const bool spec_adapt = (spec_env && std::string(spec_env) == "adapt") || cfg.bopts.spec_adapt;
    double gov_t_plain = 0.0, gov_t_spec = 0.0;
    // STRATA_INK_GOV_BACKOFF=0: the pause after a failed window stays 40 plain steps (before 0.2.25); default: it grows with consecutive failures (ink_gov.h)
    const bool gov_backoff = !(std::getenv("STRATA_INK_GOV_BACKOFF") && std::getenv("STRATA_INK_GOV_BACKOFF")[0] == '0');
    // one speculative step (the greedy tree step or the sampled block step) took `ms` and produced `n_emit` tokens
    auto gov_step = [&](ActiveReq& rq, int n_emit, double ms) {
        gov_t_spec = (gov_t_spec <= 0.0) ? ms : 0.8 * gov_t_spec + 0.2 * ms;
        rq.gov_win_steps += 1;
        rq.gov_win_emit += n_emit;
        if (rq.gov_win_steps >= 12) {
            const double per_step = static_cast<double>(rq.gov_win_emit) / rq.gov_win_steps;
            const double gain = (gov_t_plain > 0.0 && gov_t_spec > 0.0) ? per_step / (gov_t_spec / gov_t_plain) : 2.0;
            rq.gov_gain = (rq.gov_gain < 0.0) ? gain : 0.5 * rq.gov_gain + 0.5 * gain;
            if (rq.gov_gain < 0.93) {
                rq.gov_plain_left = gov_plain_steps(rq.gov_fail, gov_backoff);   // 40, 80, 160, 320 after consecutive failed windows (ink_gov.h)
                ++rq.gov_fail;
                rq.gov_gain = -1.0;
            } else {
                rq.gov_fail = 0;
            }
            rq.gov_win_steps = 0;
            rq.gov_win_emit = 0;
        }
    };

    // Probe Vision shard lazily (zero VRAM/RAM until first image request)
    bool images_ok = false;
    VisionShardInfo vprobe;
    CpuVisionEncoder cpu_vit;
    if (!cfg.vision_path.empty()) {
        std::string verr;
        if (vision_probe(cfg.vision_path, vprobe, verr)) images_ok = true;
        else fprintf(stderr, "[inkling2-vision] disabled: %s\n", verr.c_str());
    }
    // Which reader reads pictures: the card's encoder or the CPU reference (ink_vision_policy.h, the rule Qwen3.8-Flash-Next uses).  The backend's
    // encode_image is only asked when the rule says GPU; a picture it cannot take (no room, no encoder) is read on the CPU, with one line.
    bool vision_gpu = false;
    if (images_ok) {
        const VisionPlan vplan = plan_vision_reader(vision_ask_from(cfg.bopts.vision_reader), backend.backend_name(),
                                                    static_cast<double>(backend.primary_device_bytes()) / 1073741824.0);
        vision_gpu = vplan.gpu;
        fprintf(stderr, "[inkling2-vision] picture reader: %s - %s\n", vision_gpu ? "GPU" : "CPU", vplan.reason.c_str());
    }
    bool vision_gpu_failed_noted = false;

    int P = std::max(1, std::min(kMaxParallelSlots, cfg.bopts.parallel));
    strata::execution::ExecutionSchedule planned_exec{};
    const auto actual_kv = strata::memory::kv_format(kv_dtype_name(backend.stats().kv_dtype));
    const std::optional<strata::memory::KvFormat> requested_kv =
        cfg.bopts.kv_dtype_auto ? std::nullopt : strata::memory::kv_format(kv_dtype_name(cfg.bopts.kv_dtype));
    const bool draft_forced = cfg.bopts.draft_forced || cfg.draft_mode == "dspark" || cfg.draft_mode == "dflash2";
    if (cfg.engine_builder) {
        planned_exec = strata::models::inkling2::serve_schedule(
            {backend.backend_name(), backend.stats().max_slots, backend.batched_dspark_prefill_first(),
             backend.supports_shared_checkpoint(), use_dspark,
             spec_tree && backend.supports_batched_dspark(), backend.supports_sampled_spec(),
             0, actual_kv},
            cfg.bopts.parallel, draft_forced, 1, requested_kv);
        if (!planned_exec) {
            proto("ERR EngineBuilder: %s", planned_exec.error);
            return 2;
        }
        P = planned_exec.sequences;
        fprintf(stderr, "[inkling] EngineBuilder: %d slots, %d decode rows, %d verify rows\n",
                P, planned_exec.decode_rows, planned_exec.verify_rows);
    }

    // Allocate all P slots (lazy paged KV uses near-zero memory until populated!)
    for (int s = 0; s < P; ++s) {
        std::string aerr;
        if (!backend.alloc_slot(s, cfg.bopts.max_ctx, cfg.bopts.kv_dtype, aerr)) {
            proto("ERR alloc_slot %d: %s", s, aerr.c_str());
            return 1;
        }
    }
    if (cfg.engine_builder) {
        const int alloc_writers = std::min(P, backend.stats().max_slots);
        const bool alloc_batched_dspark = use_dspark && spec_tree && backend.supports_batched_dspark();
        const int alloc_verify_rows = !use_dspark
            ? alloc_writers
            : ((alloc_writers > 1 && !alloc_batched_dspark) ? alloc_writers : alloc_writers * 8);
        strata::execution::AllocationSnapshot alloc{};
        alloc.allocated_sequences = P;
        alloc.allocated_decode_writers = alloc_writers;
        alloc.allocated_verify_rows = alloc_verify_rows;
        alloc.allocated_kv = strata::memory::kv_format(kv_dtype_name(backend.stats().kv_dtype));
        alloc.drafter_loaded = (draft_forced && use_dspark)
            ? strata::execution::DrafterKind::dspark
            : strata::execution::DrafterKind::none;
        alloc.drafter_max_tokens = alloc.drafter_loaded != strata::execution::DrafterKind::none ? 7 : 0;
        const auto rec = strata::execution::reconcile_allocation(planned_exec, alloc);
        if (!rec) {
            proto("ERR EngineBuilder post-allocation check failed: %s", rec.reason);
            return 2;
        }
    }

    std::string base = cfg.model_path;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);

    // A budget this load cannot use (a layer split over two cards, a backend without the hooks) is not announced: INFO says slot_cache_mib=0 and the host, which asks for a title only when
    // the engine keeps the chat, skips it (a title that wipes the chat costs a full re-read: 27 s at 42K tokens on two A6000).
    const bool slot_cache_usable = backend.can_park();
    if (cfg.slot_cache_bytes > 0 && !slot_cache_usable)
        std::fprintf(stderr, "[ink-serve] --slot-cache-mib %lld: this load cannot park a conversation (layer split over several cards, or a backend without the hooks): off\n",
                     static_cast<long long>(cfg.slot_cache_bytes / 1048576));
    const int64_t slot_cache_eff = slot_cache_usable ? cfg.slot_cache_bytes : 0;
    const int eff_max_ctx = (backend.effective_max_ctx() > 0) ? backend.effective_max_ctx() : cfg.bopts.max_ctx;
    const auto kv_str = [&]() -> const char* {
        const KvDtype kd = backend.stats().kv_dtype;
        if (kd == KvDtype::FP8_E4M3) return "fp8";
        if (kd == KvDtype::K8V8)     return "k8v8";
        if (kd == KvDtype::K8V4)     return "k8v4";
        return "fp16";
    }();
    const BackendStats bstats0 = backend.stats();
    const char* drafter_nm = backend.drafter_name();
    const char* info_drafter = (drafter_nm && std::strcmp(drafter_nm, "none") != 0) ? drafter_nm
                             : (mf.m.dspark.present ? "dflash2" : "none");
    const char* info_drafting = use_dspark ? info_drafter : "off";
    proto("INFO engine=strata-inkling-%s arch=inkling2_loop backend=%s model=%s layers=%d visits=%d vocab=%d chunk=%d batch_slots=%d slot_read=1 shared_prefix=%d kv_dtype=%s drafter=%s drafting=%s images=%d image_pad=%d parallel=%d ckpt_key=1 vision_reader=%s slot_cache_mib=%d vram_experts=%zu ram_experts=%zu total_experts=%zu hold_clear=1",
          cfg.version.c_str(), backend.backend_name(), base.c_str(), c.n_phys, c.n_visits, V, chunk_sz,
          P, backend.supports_shared_checkpoint() ? 1 : 0, kv_str,
          info_drafter,
          info_drafting,
          images_ok ? 1 : 0, c.image_token_id, kMaxParallelSlots, images_ok ? (vision_gpu ? "gpu" : "cpu") : "off",
          static_cast<int>(std::max<int64_t>(0, slot_cache_eff) / 1048576),
          bstats0.vram_experts_loaded, bstats0.ram_experts_loaded, bstats0.total_experts);
    proto("READY %d stop hold holdb", eff_max_ctx);

    std::vector<ActiveReq> reqs(P);
    std::unordered_map<std::string, int> req_id_to_slot;
    ServeInput in;
    in.start();

    // #7620: conversations parked in host RAM (--slot-cache-mib). A slot holds one conversation; a request that continues nothing of it used to wipe it
    // (a title between two steps of an agent: the next step read the whole prompt again, 30 to 46 s at 11 to 16K tokens on a 12 GB card). With a budget the
    // slot's conversation (its prompt-end checkpoint and the global K/V up to it) is parked before it is overwritten and put back when a later prompt
    // starts with it. Least recently used goes first when the budget is full.
    struct ParkedConv {
        std::vector<int32_t> prefix;                       // the tokens the parked state covers (the checkpoint's prefix)
        std::vector<PicSpan> pics;                         // the pictures inside it (SHA-256 of their pixels): the same ids behind another picture are another conversation
        std::unique_ptr<InkBackend::ParkedState> st;
        size_t bytes = 0;
        double used = 0.0;
    };
    std::vector<ParkedConv> parked;
    size_t parked_bytes = 0;
    const size_t park_budget = static_cast<size_t>(std::max<int64_t>(0, slot_cache_eff));
    const int kParkMinTokens = std::max(1, cfg.park_min_tokens);   // a conversation shorter than this is cheaper to read again than to move
    // 0.2.25 item 1: the disk layer (ink_conv_disk.h). Its identity string says what the bytes mean: this engine build, the model file (name, size, build string, a hash of its first and last
    // MiB), and the backend's layout parts (K/V type, window, drafter state). A backend that cannot export a conversation answers "" and nothing is written or read.
    ConvDisk conv_disk;
    bool disk_on = false;
    if (!cfg.conv_cache_dir.empty() && cfg.conv_cache_bytes > 0) {
        const std::string bid = backend.conversation_identity();
        if (bid.empty()) {
            std::fprintf(stderr, "[ink-serve] --conversation-cache-dir: this load cannot export a conversation (layer split, the elastic 1M tiers, or a backend without the hooks): no file is written or read\n");
        } else {
            uint64_t fp = 0;
            uint64_t fsz = 0;
            {
                std::error_code fec;
                fsz = static_cast<uint64_t>(std::filesystem::file_size(mf.path, fec));
                if (FILE* mfp = std::fopen(mf.path.c_str(), "rb")) {
                    std::vector<uint8_t> chunk(1u << 20);
                    size_t got = std::fread(chunk.data(), 1, chunk.size(), mfp);
                    fp = conv_hash64(chunk.data(), got);
                    if (fsz > (2u << 20) && std::fseek(mfp, -static_cast<long>(1u << 20), SEEK_END) == 0) {
                        got = std::fread(chunk.data(), 1, chunk.size(), mfp);
                        fp = conv_hash64(chunk.data(), got, fp);
                    }
                    std::fclose(mfp);
                }
            }
            char idb[512];
            std::snprintf(idb, sizeof idb, "strata-inkling-%s;model=%s;size=%llu;build=%s;fp=%016llx;", cfg.version.c_str(), base.c_str(), static_cast<unsigned long long>(fsz),
                          mf.m.build.c_str(), static_cast<unsigned long long>(fp));
            std::string derr;
            disk_on = conv_disk.open(cfg.conv_cache_dir, static_cast<uint64_t>(cfg.conv_cache_bytes), std::string(idb) + bid, derr);
            if (!disk_on) std::fprintf(stderr, "[ink-serve] --conversation-cache-dir: %s: not used\n", derr.c_str());
            else std::fprintf(stderr, "[ink-serve] conversation cache on: %s, %zu conversation file(s), %.0f of %.0f MiB (%zu of another build / damaged removed)\n", cfg.conv_cache_dir.c_str(),
                              conv_disk.count(), conv_disk.total_bytes() / 1048576.0, conv_disk.cap() / 1048576.0, conv_disk.dropped());
        }
    }
    // 0.2.25 item 1 + #12666: background writer for evicted/oversized conversations (offloads serialize + O_DIRECT NVMe write off the serving thread).
    struct BgDiskJob {
        std::vector<int32_t> prefix;
        std::vector<PicSpan> pics;
        std::unique_ptr<InkBackend::ParkedState> st;
        int slot = -1;
        std::string why;
    };
    struct BgDiskWorker {
        ConvDisk& disk;
        std::mutex disk_mu;
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<BgDiskJob> queue;
        bool active = false;
        std::vector<int32_t> active_prefix;
        std::vector<PicSpan> active_pics;
        bool stop = false;
        std::thread thr;

        explicit BgDiskWorker(ConvDisk& d) : disk(d) {}
        ~BgDiskWorker() { shutdown(); }

        void start() {
            if (thr.joinable()) return;
            thr = std::thread([this] { loop(); });
        }
        void shutdown() {
            if (!thr.joinable()) return;
            {
                std::lock_guard<std::mutex> lk(q_mu);
                stop = true;
            }
            q_cv.notify_all();
            thr.join();
        }
        void drain() {
            if (!thr.joinable()) return;
            std::unique_lock<std::mutex> lk(q_mu);
            q_cv.wait(lk, [&] { return queue.empty() && !active; });
        }
        void enqueue(BgDiskJob&& job) {
            {
                std::lock_guard<std::mutex> lk(q_mu);
                queue.push_back(std::move(job));
            }
            q_cv.notify_all();
        }
        bool steal_queued_best(const std::vector<int32_t>& ids, const std::vector<PicSpan>& pics,
                               int min_prefix, ParkedConv& out) {
            std::lock_guard<std::mutex> lk(q_mu);
            int bi = -1, bl = min_prefix;
            for (size_t i = 0; i < queue.size(); ++i) {
                const int n = static_cast<int>(queue[i].prefix.size());
                if (n > bl && n < static_cast<int>(ids.size()) &&
                    std::equal(queue[i].prefix.begin(), queue[i].prefix.end(), ids.begin()) &&
                    pics_match(queue[i].pics, n, pics) && pics_match(pics, n, queue[i].pics)) {
                    bi = static_cast<int>(i); bl = n;
                }
            }
            if (bi < 0) return false;
            BgDiskJob stolen = std::move(queue[static_cast<size_t>(bi)]);
            queue.erase(queue.begin() + bi);
            out.prefix = std::move(stolen.prefix);
            out.pics = std::move(stolen.pics);
            out.bytes = stolen.st ? stolen.st->bytes() : 0;
            out.st = std::move(stolen.st);
            return out.st != nullptr;
        }
        void wait_if_active_matches(const std::vector<int32_t>& ids, const std::vector<PicSpan>& pics, int min_prefix) {
            std::unique_lock<std::mutex> lk(q_mu);
            auto matches = [&]() {
                if (!active) return false;
                const int n = static_cast<int>(active_prefix.size());
                return n > min_prefix && n < static_cast<int>(ids.size()) &&
                       std::equal(active_prefix.begin(), active_prefix.end(), ids.begin()) &&
                       pics_match(active_pics, n, pics) && pics_match(pics, n, active_pics);
            };
            q_cv.wait(lk, [&] { return !matches(); });
        }
        void loop() {
            for (;;) {
                BgDiskJob job;
                {
                    std::unique_lock<std::mutex> lk(q_mu);
                    q_cv.wait(lk, [&] { return stop || !queue.empty(); });
                    if (queue.empty()) { if (stop) return; continue; }
                    job = std::move(queue.front());
                    queue.pop_front();
                    active = true;
                    active_prefix = job.prefix;
                    active_pics = job.pics;
                }
                const double t0 = now_s();
                std::vector<uint8_t> bytes;
                std::string derr;
                char who[24] = "";
                if (job.slot >= 0) std::snprintf(who, sizeof who, "slot %d: ", job.slot);
                bool covered = false;
                {
                    std::lock_guard<std::mutex> dlk(disk_mu);
                    covered = disk.covered(job.prefix, job.pics);
                }
                if (!covered && job.st && job.st->serialize(bytes)) {
                    ConvDisk::SavePlan plan;
                    {
                        std::lock_guard<std::mutex> dlk(disk_mu);
                        plan = disk.prepare_save(job.prefix, job.pics, bytes.size(), derr);
                    }
                    if (plan.ok && ConvDisk::write_planned_unlocked(plan, job.prefix, job.pics, bytes.data(), bytes.size(), derr)) {
                        std::lock_guard<std::mutex> dlk(disk_mu);
                        disk.commit_save(plan, job.prefix, job.pics);
                        std::fprintf(stderr, "[ink-serve] %sconversation of %zu tokens written to the conversation cache (%s; %.0f MiB, %.2f s; %zu file(s), %.0f of %.0f MiB)\n",
                                     who, job.prefix.size(), job.why.c_str(), bytes.size() / 1048576.0, now_s() - t0,
                                     disk.count(), disk.total_bytes() / 1048576.0, disk.cap() / 1048576.0);
                    } else {
                        std::fprintf(stderr, "[ink-serve] %sconversation of %zu tokens not written to the conversation cache (%s)%s%s\n",
                                     who, job.prefix.size(), job.why.c_str(), derr.empty() ? "" : ": ", derr.c_str());
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    active = false;
                    active_prefix.clear();
                    active_pics.clear();
                }
                q_cv.notify_all();
            }
        }
    };
    BgDiskWorker bg_disk(conv_disk);
    if (disk_on) bg_disk.start();

    auto disk_write = [&](const std::vector<int32_t>& prefix, const std::vector<PicSpan>& pics, const InkBackend::ParkedState& st, int slot, const char* why) {
        if (!disk_on) return;
        std::lock_guard<std::mutex> dlk(bg_disk.disk_mu);
        if (conv_disk.covered(prefix, pics)) return;
        const double t0 = now_s();
        std::vector<uint8_t> bytes;
        std::string derr;
        char who[24] = "";      // a conversation held in the RAM park cache has no slot (slot < 0)
        if (slot >= 0) std::snprintf(who, sizeof who, "slot %d: ", slot);
        if (st.serialize(bytes) && conv_disk.save(prefix, pics, bytes.data(), bytes.size(), derr))
            std::fprintf(stderr, "[ink-serve] %sconversation of %zu tokens written to the conversation cache (%s; %.0f MiB, %.2f s; %zu file(s), %.0f of %.0f MiB)\n", who, prefix.size(), why,
                         bytes.size() / 1048576.0, now_s() - t0, conv_disk.count(), conv_disk.total_bytes() / 1048576.0, conv_disk.cap() / 1048576.0);
        else
            std::fprintf(stderr, "[ink-serve] %sconversation of %zu tokens not written to the conversation cache (%s)%s%s\n", who, prefix.size(), why, derr.empty() ? "" : ": ", derr.c_str());
    };
    auto disk_write_async = [&](std::vector<int32_t> prefix, std::vector<PicSpan> pics, std::unique_ptr<InkBackend::ParkedState> st, int slot, const char* why) {
        if (!disk_on || !st) return;
        if (st->bytes() < (4u << 20)) {
            disk_write(prefix, pics, *st, slot, why);
            return;
        }
        {
            std::lock_guard<std::mutex> dlk(bg_disk.disk_mu);
            if (conv_disk.covered(prefix, pics)) return;
        }
        bg_disk.enqueue(BgDiskJob{std::move(prefix), std::move(pics), std::move(st), slot, why});
    };
    auto park_forget = [&](size_t i) { parked_bytes -= parked[i].bytes; parked.erase(parked.begin() + static_cast<std::ptrdiff_t>(i)); };
    auto park_make_room = [&](size_t need) {
        while (!parked.empty() && parked_bytes + need > park_budget) {
            size_t lru = 0;
            for (size_t i = 1; i < parked.size(); ++i) if (parked[i].used < parked[lru].used) lru = i;
            std::fprintf(stderr, "[ink-serve] parked conversation of %zu tokens dropped (the budget is full)\n", parked[lru].prefix.size());
            if (parked[lru].st) disk_write_async(std::move(parked[lru].prefix), std::move(parked[lru].pics), std::move(parked[lru].st), -1, "dropped from the RAM park cache");
            park_forget(lru);
        }
    };
    // the slot's conversation (rq.prompt_ckpt_prefix is what its checkpoint covers) goes to host RAM; false: nothing parked (too short, off, no room, the backend cannot)
    auto park_current = [&](ActiveReq& rq) -> bool {
        const int n = static_cast<int>(rq.prompt_ckpt_prefix.size());
        if ((park_budget == 0 && !disk_on) || n < kParkMinTokens) return false;
        for (auto& p : parked) if (p.prefix == rq.prompt_ckpt_prefix && pics_match(p.pics, n, rq.ckpt_pics) && pics_match(rq.ckpt_pics, n, p.pics)) { p.used = now_s(); return false; }   // already parked
        if (park_budget == 0) {
            std::lock_guard<std::mutex> dlk(bg_disk.disk_mu);
            if (conv_disk.covered(rq.prompt_ckpt_prefix, rq.ckpt_pics)) return false;
        }
        auto st = backend.park_slot(rq.slot, n);
        if (!st) return false;
        if (park_budget == 0) {      // disk only (no RAM park cache): offload write to background writer
            disk_write_async(rq.prompt_ckpt_prefix, rq.ckpt_pics, std::move(st), rq.slot, "slot overwritten");
            return true;
        }
        const size_t b = st->bytes();
        if (b > park_budget) {
            std::fprintf(stderr, "[ink-serve] a conversation of %d tokens (%.0f MiB) does not fit the %.0f MiB slot cache: not parked\n", n, b / 1048576.0, park_budget / 1048576.0);
            disk_write_async(rq.prompt_ckpt_prefix, rq.ckpt_pics, std::move(st), rq.slot, "does not fit the RAM park cache");
            return false;
        }
        park_make_room(b);
        ParkedConv pc;
        pc.prefix = rq.prompt_ckpt_prefix;
        pc.pics = rq.ckpt_pics;
        pc.st = std::move(st);
        pc.bytes = b;
        pc.used = now_s();
        parked.push_back(std::move(pc));
        parked_bytes += b;
        std::fprintf(stderr, "[ink-serve] slot %d: conversation of %d tokens parked in host RAM (%.0f MiB; %zu parked, %.0f of %.0f MiB)\n", rq.slot, n, b / 1048576.0,
                     parked.size(), parked_bytes / 1048576.0, park_budget / 1048576.0);
        return true;
    };

    auto is_stop_tok = [&](int32_t tok) -> bool {
        return tok == c.eos_token_id || tok == c.eot_token_id;
    };

    auto finish_req = [&](ActiveReq& rq, const char* reason) {
        const double dec_ms = (rq.decode_t0 > 0.0) ? (now_s() - rq.decode_t0) * 1000.0 : 0.0;
        if (rq.is_solo) {
            // Emit full 9-field DONE line so server.py _parse_done() records drafts_accepted, drafts_offered, reused (#6633, #6627)!
            proto("DONE %d %d %.1f %.1f %s %d %d %d",
                  rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
        } else if (rq.is_ext_gen) {
            proto("DONE %s %d %d %.1f %.1f %s %d %d %d",
                  rq.req_id.c_str(), rq.generated, rq.prompt_len, rq.prompt_ms, dec_ms, reason,
                  rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
            req_id_to_slot.erase(rq.req_id);
        } else {
            if (!rq.admitted) {
                proto("DONE %d %d %.1f 0.0 %s %d %d %d",
                      rq.generated, rq.prompt_len, rq.prompt_ms, reason,
                      rq.drafts_accepted, rq.drafts_offered, rq.reused_tokens);
                proto("BADM %d 0", rq.slot);
            } else {
                char dstr[64] = "";
                if (rq.drafts_offered > 0) snprintf(dstr, sizeof(dstr), " drafts=%d:%d", rq.drafts_offered, rq.drafts_accepted);
                proto("BDONE %d %d %s %.1f read=%.1f%s", rq.slot, rq.generated, reason, dec_ms, rq.prompt_ms, dstr);
            }
        }
        rq.active = false;
    };

    auto prepare_req = [&](const ParsedGen& pg, ActiveReq& rq, std::string& err) -> bool {
        rq.active = true;
        rq.is_solo = (pg.cmd == "GEN");
        rq.is_ext_gen = (pg.cmd == "GENERATE");
        rq.req_id = pg.req_id;
        rq.slot = pg.slot;
        rq.max_new = pg.max_new;
        rq.generated = 0;
        rq.s = pg.s;
        rq.rng.seed(pg.s.seed ? pg.s.seed : 20261121ULL);
        rq.cancelled = false;
        rq.admitted = false;
        rq.slot_read = pg.slot_read;
        rq.drafts_offered = 0;
        rq.drafts_accepted = 0;
        rq.t_start = now_s();
        rq.prompt_ms = 0.0;
        rq.decode_t0 = 0.0;
        rq.gen_ids.clear();
        rq.img_embeds.clear();
        rq.prompt_img_idx.clear();
        rq.prompt_pics.clear();

        if (!pg.images.empty()) {
            if (!images_ok) {
                err = "image: engine started without --vision Inkling-2-Mini-Vision.strata";
                rq.active = false;
                return false;
            }
            std::vector<ImageRec> recs;
            for (const auto& f : pg.images) {
                ImageRec rc;
                if (!prepare_picture(f, vprobe.c, rc, err)) { rq.active = false; return false; }
                recs.push_back(std::move(rc));
            }
            if (!expand_image_pads(pg.ids, c.image_token_id, recs, rq.prompt_ids, rq.prompt_img_idx, err)) {
                rq.active = false;
                return false;
            }
            // The digest of each picture's exact encoder input (ink_pic_reuse.h): the key of the encoded-picture cache and of the prefix test
            std::vector<PicDigest> digs;
            if (pic_reuse) for (const auto& rc : recs) digs.push_back(picture_digest(rc));
            // Encode images (try GPU backend first, fallback to 70%-capped CPU ViT); a picture seen lately comes from the cache
            auto is_cancelled = [&]() -> bool { return rq.cancelled; };
            for (size_t k = 0; k < recs.size(); ++k) {
                std::vector<float> emb;
                std::string verr;
                const std::vector<float>* hit = pic_reuse ? pic_cache.find(digs[k]) : nullptr;
                if (hit) {
                    emb = *hit;
                } else {
                    if (!(vision_gpu && backend.encode_image_cancellable(recs[k], emb, is_cancelled, verr))) {
                        if (verr == "cancelled" || rq.cancelled) {
                            err = "cancelled";
                            rq.active = false;
                            return false;
                        }
                        if (vision_gpu && !verr.empty() && !vision_gpu_failed_noted) {
                            vision_gpu_failed_noted = true;
                            fprintf(stderr, "[inkling2-vision] the GPU reader could not read this picture (%s): reading it on the CPU\n", verr.c_str());
                        }
                        if (!cpu_vit.loaded && !cpu_vit.load(cfg.vision_path, err)) { rq.active = false; return false; }
                        if (!cpu_vit.encode(recs[k], emb, err, is_cancelled)) { rq.active = false; return false; }
                    }
                    if (pic_reuse) pic_cache.put(digs[k], emb);
                }
                rq.img_embeds.insert(rq.img_embeds.end(), emb.begin(), emb.end());
                proto("IMG %zu %d %d %d", k, recs[k].grid_h, recs[k].grid_w, recs[k].num_lm_tokens());
            }
            if (pic_reuse) rq.prompt_pics = picture_spans(rq.prompt_img_idx, recs, digs);
        } else {
            rq.prompt_ids = pg.ids;
            rq.prompt_img_idx.assign(rq.prompt_ids.size(), -1);
        }

        rq.prompt_len = static_cast<int>(rq.prompt_ids.size());
        if (rq.prompt_len <= 0 || rq.prompt_len >= eff_max_ctx) {
            err = "prompt length out of range (1.." + std::to_string(eff_max_ctx - 1) + ")";
            rq.active = false;
            return false;
        }
        if (const int reach = backend.kv_reachable_tokens(); reach > 0 && rq.prompt_len >= reach) {
            err = "prompt of " + std::to_string(rq.prompt_len) + " tokens does not fit: this card holds " + std::to_string(reach) + " tokens of context right now (the video memory that is free "
                  "has shrunk since the start; close the other program that uses the card, use --kv-offload auto to keep the rest in host RAM, or start with a smaller --max-context)";
            rq.active = false;
            return false;
        }
        if (pg.images.empty() && pg.pin >= rq.prompt_len) {
            err = "bad pin boundary";
            rq.active = false;
            return false;
        }
        // Prefix reuse check (#6627): prefer full cached_prefix match, else restore prompt-end checkpoint!
        // Because prompt_ckpt_prefix is saved at prompt_len - 1 before generation, BOTH multi-turn follow-ups
        // (even if hidden thinking or stop tokens differed) AND exact repeats reuse the full prior prompt!
        // A prompt with pictures (STRATA_INK_PIC_REUSE, default on) takes the same test, plus: the pictures inside the resident prefix must be the same pictures
        // (a SHA-256 of the exact pixels and the pad run's position, ink_pic_reuse.h). The shared (pinned) prefix stays text only.
        int reuse = 0;
        if (pg.images.empty() || pic_reuse) {
            int full_match = 0;
            if (!rq.cached_prefix.empty() && static_cast<int>(rq.cached_prefix.size()) < rq.prompt_len) {
                const int clen = static_cast<int>(rq.cached_prefix.size());
                int m = 0;
                while (m < clen && rq.cached_prefix[m] == rq.prompt_ids[m]) ++m;
                if (m == clen && pics_match(rq.cached_pics, clen, rq.prompt_pics)) full_match = clen;
            }
            int ckpt_match = 0;
            if (!rq.prompt_ckpt_prefix.empty() && static_cast<int>(rq.prompt_ckpt_prefix.size()) < rq.prompt_len) {
                const int plen = static_cast<int>(rq.prompt_ckpt_prefix.size());
                int m = 0;
                while (m < plen && rq.prompt_ckpt_prefix[m] == rq.prompt_ids[m]) ++m;
                if (m == plen && pics_match(rq.ckpt_pics, plen, rq.prompt_pics)) ckpt_match = plen;
            }
            int shared_match = 0;
            if (pg.images.empty() && pg.pin > 0 && static_cast<int>(rq.shared_prefix.size()) == pg.pin &&
                std::equal(rq.shared_prefix.begin(), rq.shared_prefix.end(), rq.prompt_ids.begin())) {
                shared_match = pg.pin;
            }
            // #7620 (--slot-cache-mib): a parked conversation this prompt starts with, longer than anything the slot itself offers, comes back; and the slot's
            // own conversation is parked first when this request is about to overwrite it (neither its stream nor its checkpoint continues into this prompt)
            bool parked_done = false;
            if (park_budget > 0 || disk_on) {
                const int best_here = std::max({full_match, ckpt_match, shared_match});
                int pi = -1, pl = 0;
                for (size_t i = 0; i < parked.size(); ++i) {
                    const int n = static_cast<int>(parked[i].prefix.size());
                    if (n > pl && n > best_here && n < rq.prompt_len &&
                        std::equal(parked[i].prefix.begin(), parked[i].prefix.end(), rq.prompt_ids.begin()) &&
                        pics_match(parked[i].pics, n, rq.prompt_pics) && pics_match(rq.prompt_pics, n, parked[i].pics)) { pi = static_cast<int>(i); pl = n; }
                }
                // 0.2.25 item 1 + #12666: first try rescuing a queued background eviction from DRAM (0 disk I/O), else read from disk.
                ParkedConv from_file;
                bool have_file = false;
                if (pi < 0 && disk_on) {
                    const int min_p = std::max(best_here, pl);
                    if (bg_disk.steal_queued_best(rq.prompt_ids, rq.prompt_pics, min_p, from_file)) {
                        have_file = true;
                        pl = static_cast<int>(from_file.prefix.size());
                    } else {
                        bg_disk.wait_if_active_matches(rq.prompt_ids, rq.prompt_pics, min_p);
                        std::vector<uint8_t> payload;
                        std::string fnote;
                        int fn = 0;
                        const double t0 = now_s();
                        bool loaded = false;
                        {
                            std::lock_guard<std::mutex> dlk(bg_disk.disk_mu);
                            loaded = conv_disk.load_best(rq.prompt_ids, rq.prompt_pics, payload, fn, fnote, min_p);
                        }
                        if (loaded) {
                            auto st = backend.parked_from_bytes(payload.data(), payload.size());
                            if (st && static_cast<int>(rq.prompt_ids.size()) > fn) {
                                from_file.prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + fn);
                                for (const PicSpan& ps : rq.prompt_pics) if (ps.start < fn) from_file.pics.push_back(ps);
                                from_file.bytes = payload.size();
                                from_file.st = std::move(st);
                                have_file = true;
                                pl = fn;
                                std::fprintf(stderr, "[ink-serve] slot %d: conversation of %d tokens read from the conversation cache (%.0f MiB, %.2f s)\n", rq.slot, fn, payload.size() / 1048576.0, now_s() - t0);
                            } else {
                                std::fprintf(stderr, "[ink-serve] slot %d: the conversation file of %d tokens does not fit this engine's layout: not used\n", rq.slot, fn);
                            }
                        } else if (!fnote.empty()) {
                            std::fprintf(stderr, "[ink-serve] %s\n", fnote.c_str());
                        }
                    }
                }
                if (pi >= 0 || have_file) {
                    ParkedConv taken;
                    if (have_file) {
                        taken = std::move(from_file);
                    } else {
                        taken = std::move(parked[static_cast<size_t>(pi)]);
                        park_forget(static_cast<size_t>(pi));
                    }
                    park_current(rq);                                  // the slot's own conversation changes places with the parked one
                    parked_done = true;
                    if (backend.unpark_slot(rq.slot, pl, *taken.st)) {
                        reuse = pl;
                        rq.cached_prefix = taken.prefix;
                        rq.prompt_ckpt_prefix = taken.prefix;          // the checkpoint came back with it: the next request can use it again
                        rq.ckpt_pics = taken.pics;
                        rq.shared_prefix.clear();                      // the K/V it pinned was rewritten
                        std::fprintf(stderr, "[ink-serve] slot %d: parked conversation of %d tokens put back (%zu parked, %.0f MiB)\n", rq.slot, pl, parked.size(), parked_bytes / 1048576.0);
                    } else {
                        backend.reset_slot(rq.slot);                   // the K/V may be half written: read from the start
                        rq.cached_prefix.clear();
                        rq.prompt_ckpt_prefix.clear();
                        rq.shared_prefix.clear();
                        std::fprintf(stderr, "[ink-serve] slot %d: the parked conversation of %d tokens could not be put back\n", rq.slot, pl);
                    }
                } else if (full_match == 0 && ckpt_match == 0) {
                    park_current(rq);
                }
            }
            if (parked_done) {
                // decided above
            } else if (shared_match > full_match && shared_match > ckpt_match &&
                backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                // The next branch overwrites global KV after the shared boundary.
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0 && full_match >= ckpt_match) {
                reuse = full_match;
            } else if (ckpt_match > 0 && backend.restore_prompt_checkpoint(rq.slot, ckpt_match)) {
                reuse = ckpt_match;
                rq.cached_prefix = rq.prompt_ckpt_prefix;
            } else if (shared_match > 0 && shared_match > full_match &&
                       backend.restore_shared_checkpoint(rq.slot, shared_match)) {
                reuse = shared_match;
                rq.cached_prefix = rq.shared_prefix;
                rq.prompt_ckpt_prefix.clear();
            } else if (full_match > 0) {
                reuse = full_match;
            }
        }
        if (reuse == 0) {
            backend.reset_slot(rq.slot);
            rq.cached_prefix.clear();
            rq.prompt_ckpt_prefix.clear();
            rq.ckpt_pics.clear();
            rq.shared_prefix.clear();
        } else {
            proto("RESUME %d", reuse);
        }
        // the slot's resident prefix now continues as this request's prompt: its pictures are this prompt's pictures (the ones inside the reused part are equal by the test above)
        rq.cached_pics = rq.prompt_pics;
        if (reuse < static_cast<int>(rq.shared_prefix.size())) rq.shared_prefix.clear();
        rq.pin = pg.images.empty() ? pg.pin : 0;
        rq.shared_pending = rq.pin > reuse && static_cast<int>(rq.shared_prefix.size()) != rq.pin;
        rq.reused_tokens = reuse;
        // ckpt=0 (a later pass of one request: the thinking budget's wrap-up, a reply written again): the checkpoint of the
        // request's first pass, at the end of the prompt the client sends back, stays; this pass's longer prompt would replace it.
        // A prompt with pictures (pic_reuse) takes the checkpoint at its end too (or at the tail-role position when that is not inside a picture).
        const bool ckpt_ok = pg.images.empty() || pic_reuse;
        rq.ckpt_at = pg.images.empty() ? prompt_ckpt_position(rq.prompt_ids, cfg.tail_role_token) : rq.prompt_len - 1;
        if (!pg.images.empty() && pic_reuse && cfg.tail_role_token >= 0) {
            const int at = prompt_ckpt_position(rq.prompt_ids, cfg.tail_role_token);
            if (!inside_picture(rq.prompt_pics, at)) rq.ckpt_at = at;
        }
        rq.ckpt_pending = (ckpt_ok && !pg.no_ckpt && rq.prompt_len >= 16 && reuse < rq.ckpt_at);
        rq.prefill_pos = reuse;
        rq.cur_pos = reuse;
        backend.hint_prompt_len(rq.slot, rq.prompt_len);
        rq.hist = rq.prompt_ids;
        rq.next_tok = -1;
        rq.gov_plain_left = 0; rq.gov_win_steps = 0; rq.gov_win_emit = 0; rq.gov_gain = -1.0; rq.gov_fail = 0;
        rq.gov_calib_left = (spec_adapt && gov_t_plain <= 0.0) ? 4 : 0;
        return true;
    };

    bool quit_requested = false;
    auto handle_line = [&](const std::string& line) -> bool {
        if (line.empty()) return true;
        if (line == "QUIT") { quit_requested = true; return false; }
        if (line == "HELLO") {
            proto("HELLO ok engine=strata-inkling-%s arch=inkling2_loop backend=%s max_ctx=%d parallel=%d",
                  cfg.version.c_str(), backend.backend_name(), eff_max_ctx, P);
            return true;
        }
        if (line == "STATS") {
            auto st = backend.stats();
            proto("STATS active_slots=%d max_slots=%d vram_experts=%zu ram_experts=%zu total_experts=%zu kv=%s expert_selections=%llu expert_misses=%llu",
                  st.active_slots, st.max_slots, st.vram_experts_loaded, st.ram_experts_loaded, st.total_experts,
                  st.kv_dtype == KvDtype::FP8_E4M3 ? "fp8" : "fp16",
                  (unsigned long long)st.expert_selections, (unsigned long long)st.expert_misses);
            return true;
        }
        if (line == "STOP") {
            for (auto& rq : reqs) if (rq.active && rq.is_solo) rq.cancelled = true;
            return true;
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            int s = std::atoi(line.c_str() + 6);
            if (s >= 0 && s < P && reqs[s].active) reqs[s].cancelled = true;
            return true;
        }
        if (line.rfind("CANCEL ", 0) == 0) {
            std::string rid = line.substr(7);
            auto it = req_id_to_slot.find(rid);
            if (it != req_id_to_slot.end() && reqs[it->second].active) reqs[it->second].cancelled = true;
            return true;
        }
        if (line.rfind("BYIELD ", 0) == 0) {
            // Interleaved continuous batching already prevents long-prompt head-of-line blocking!
            return true;
        }
        if (line.rfind("BCO ", 0) == 0) {
            // BCO <slot> <ids>: pre-register coalesced prompt read into free slot
            size_t sp = line.find(' ', 4);
            if (sp != std::string::npos) {
                int s = std::atoi(line.substr(4, sp - 4).c_str());
                std::vector<int32_t> cids;
                std::string cerr;
                if (s >= 0 && s < P && !reqs[s].active && parse_id_list(line.substr(sp + 1), cids, cerr)) {
                    backend.reset_slot(s);
                    reqs[s].cached_prefix.clear();
                    reqs[s].prompt_ckpt_prefix.clear();
                    reqs[s].shared_prefix.clear();
                    reqs[s].cached_pics.clear();
                    reqs[s].ckpt_pics.clear();
                    if (backend.supports_bco_prewarm() && !cids.empty() && static_cast<int>(cids.size()) < eff_max_ctx) {
                        std::string berr;
                        if (backend.bco_prewarm(s, cids.data(), static_cast<int>(cids.size()), berr)) {
                            reqs[s].cached_prefix = cids;
                        }
                    }
                    proto("BCOK %d %zu", s, cids.size());
                }
            }
            return true;
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("BGEN ", 0) == 0 || line.rfind("GENERATE ", 0) == 0) {
            ParsedGen pg;
            std::string perr;
            if (!parse_gen_cmd(line, pg, perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                int free_s = -1;
                for (int s = 0; s < P; ++s) if (!reqs[s].active) { free_s = s; break; }
                if (free_s < 0) {
                    proto("ERR busy: all %d parallel slots active", P);
                    return true;
                }
                pg.slot = free_s;
            }
            if (pg.slot < 0 || pg.slot >= P) {
                proto("ERR BGEN: slot %d out of range 0..%d", pg.slot, P - 1);
                return true;
            }
            if (reqs[pg.slot].active) {
                proto("ERR BGEN: slot %d is busy", pg.slot);
                return true;
            }
            if (!prepare_req(pg, reqs[pg.slot], perr)) {
                proto("ERR %s", perr.c_str());
                return true;
            }
            if (pg.cmd == "GENERATE") {
                req_id_to_slot[pg.req_id] = pg.slot;
            } else if (pg.cmd == "BGEN" && pg.slot_read && pg.max_new > 0) {
                // Zero-HoL admission: immediately release server.py control lines so concurrent
                // HTTP requests 1..64 all prefill and decode together in the coalesced StepBatch!
                proto("DONE 0 %d 0.0 0.0 admit 0 0 %d", reqs[pg.slot].prompt_len, reqs[pg.slot].reused_tokens);
                proto("BADM %d 1", pg.slot);
                reqs[pg.slot].admitted = true;
            }
            return true;
        }
        proto("ERR unknown command");
        return true;
    };

    // Main continuous batching event loop!
    StepBatch batch;
    std::vector<float> merged_img_embeds;
    std::vector<int> logit_slots;
    std::vector<float> logits_buf;

    const bool admit_prof = std::getenv("STRATA_INK_ADMIT_PROF") != nullptr;
    long admit_step = 0;
    double admit_t_end_prev = now_s();
    double admit_ckpt_ms = 0.0;
    while (true) {
        const double admit_t_loop0 = now_s();
        admit_ckpt_ms = 0.0;
        // 1. Drain all queued stdin commands without blocking while any slot is active
        bool any_active = false;
        for (const auto& rq : reqs) if (rq.active) { any_active = true; break; }

        std::string line;
        if (!any_active) {
            if (quit_requested) break;
            // While nothing runs, an elastic GPU resource (the NVIDIA picture reader) is given back once it has been idle long enough.
            bool got = false;
            for (;;) {
                const int due_ms = backend.idle_release_in_ms();
                if (due_ms < 0) { got = in.wait_next(line); break; }
                if (due_ms == 0) { backend.idle_release(); continue; }
                const int r = in.wait_next_for(line, due_ms);
                if (r != 0) { got = (r > 0); break; }
            }
            if (!got) break;
            handle_line(line);
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        } else {
            while (!quit_requested && in.poll(line)) {
                handle_line(line);
            }
        }

        // Handle cancellations immediately
        for (auto& rq : reqs) {
            if (rq.active && rq.cancelled) finish_req(rq, "cancel");
        }

        // Count active slots
        int n_active = 0;
        int sole_slot = -1;
        for (int s = 0; s < P; ++s) {
            if (reqs[s].active) { ++n_active; sole_slot = s; }
        }
        if (n_active == 0) {
            if (quit_requested || in.is_eof()) break;
            continue;
        }

        // The thinking budget's hold (GEN hold=N:ID) ends a pass the way the plain step below does (#10691 / #12294 / #7225):
        // at the first token past N that is not ID. A drafting step emits at most up to N, so the pass ends with the session
        // at the exact tokens emitted and the wrap-up continues seamlessly. Once ID is written, hold_budget clears to 0.
        auto holds = [](const ActiveReq& r) { return r.s.hold_budget > 0 && !r.is_ext_gen; };
        auto spec_cap = [&](const ActiveReq& r) { return std::min(r.max_new, holds(r) ? r.s.hold_budget : r.max_new) - r.generated; };
        auto hit_hold_tok = [&](ActiveReq& r, int32_t t) {
            if (!holds(r)) return false;
            if (t == r.s.hold_token_id) { r.s.hold_budget = 0; return false; }
            return r.generated >= r.s.hold_budget;
        };
        auto check_repeat = [&](const ActiveReq& r) -> bool {
            if (!cfg.anti_loop || !detect_repetition_loop(r.gen_ids)) return false;
            fprintf(stderr, "[ink-serve] slot %d: repetition loop guard triggered at %d generated tokens (use --no-anti-loop to disable)\n",
                    r.slot, r.generated);
            return true;
        };

        // 2. Fast-path: Single-stream DSpark Adaptive Beam Tree (greedy) / Block-8 Rejection Sampling (temperature >= 0) (#6633)!
        if (use_dspark && n_active == 1 && reqs[sole_slot].prefill_pos >= reqs[sole_slot].prompt_len &&
            spec_cap(reqs[sole_slot]) >= 2 &&
            reqs[sole_slot].cur_pos + 8 < eff_max_ctx &&
            !backend.draft_plain_now(reqs[sole_slot].cur_pos) &&   // the one drafter rule: a plain step skips the whole block (the tree step AND the dspark_draft path below)
            !(spec_adapt && (reqs[sole_slot].gov_plain_left > 0 || reqs[sole_slot].gov_calib_left > 0))) {
            auto& rq = reqs[sole_slot];
            // 2a. Zero-D2H fused greedy Beam Tree speculative step (when greedy, no penalties, and headroom >= 12)
            if (spec_tree && rq.s.greedy() && !rq.s.penalties() && rq.cur_pos + 12 < eff_max_ctx) {
                int32_t emitted[32]{};
                int drafted = 0;
                std::string serr;
                const int max_emit = std::min(spec_cap(rq), std::max(1, eff_max_ctx - rq.cur_pos - 2));
                const double gov_t0 = now_s();
                const int n_emit = backend.dspark_spec_step_greedy(
                    rq.slot, rq.next_tok, rq.cur_pos, max_emit, emitted, &drafted, serr);
                if (n_emit < 0) {
                    proto("ERR fatal GPU error: %s", serr.c_str());
                    return 1;
                }
                if (n_emit > 0) {
                    rq.drafts_offered += drafted;
                    if (spec_adapt) gov_step(rq, n_emit, (now_s() - gov_t0) * 1000.0);
                    int kept = 0;
                    bool done = false;
                    const char* fin = nullptr;
                    for (int i = 0; i < n_emit; ++i) {
                        const int32_t tok = emitted[i];
                        rq.hist.push_back(tok);
                        rq.gen_ids.push_back(tok);
                        rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emitted[i - 1]);
                        ++rq.generated;
                        ++kept;
                        if (i + 1 < n_emit) ++rq.drafts_accepted;
                        if (rq.is_solo) proto("T %d", tok);
                        else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                        else proto("BT %d %d", rq.slot, tok);

                        if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                        if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
                        if (hit_hold_tok(rq, tok)) { fin = "hold"; done = true; break; }
                        if (check_repeat(rq)) { fin = "repeat"; done = true; break; }
                    }
                    if (!done) {
                        rq.next_tok = emitted[n_emit - 1];
                        rq.cur_pos += n_emit;
                    } else {
                        if (kept < n_emit) {
                            backend.rollback_slot(rq.slot, rq.cur_pos + kept);
                        }
                        rq.cur_pos += kept;
                        if (fin) finish_req(rq, fin);
                    }
                    continue;
                }
            }
            // 2a-sampled. Optional on-GPU lossless stochastic tree speculative step (temperature > 0, no penalties)
            if (spec_tree && !rq.s.greedy() && !rq.s.penalties() && backend.supports_sampled_spec() && rq.cur_pos + 16 < eff_max_ctx) {
                int32_t emitted[16]{};
                int drafted = 0;
                std::string serr;
                const int max_emit = std::min(spec_cap(rq), std::max(1, eff_max_ctx - rq.cur_pos - 1));
                const double gov_t0 = now_s();
                const uint64_t rng_seed = rq.s.seed ? rq.s.seed : rq.rng();
                const uint64_t rng_off = static_cast<uint64_t>(rq.cur_pos) * 65537ULL + static_cast<uint64_t>(rq.generated) * 131ULL;
                const int n_emit = backend.dspark_spec_step_sampled(
                    rq.slot, rq.next_tok, rq.cur_pos, max_emit,
                    rq.s.temperature, rq.s.top_k, rq.s.top_p, rq.s.min_p,
                    rng_seed, rng_off, emitted, &drafted, serr);
                if (n_emit < 0) {
                    proto("ERR fatal GPU error: %s", serr.c_str());
                    return 1;
                }
                if (n_emit > 0) {
                    rq.drafts_offered += drafted;
                    if (spec_adapt) gov_step(rq, n_emit, (now_s() - gov_t0) * 1000.0);
                    int kept = 0;
                    bool done = false;
                    const char* fin = nullptr;
                    for (int i = 0; i < n_emit; ++i) {
                        const int32_t tok = emitted[i];
                        rq.hist.push_back(tok);
                        rq.gen_ids.push_back(tok);
                        rq.cached_prefix.push_back(i == 0 ? rq.next_tok : emitted[i - 1]);
                        ++rq.generated;
                        ++kept;
                        if (i + 1 < n_emit) ++rq.drafts_accepted;
                        if (rq.is_solo) proto("T %d", tok);
                        else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                        else proto("BT %d %d", rq.slot, tok);

                        if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                        if (rq.generated >= rq.max_new) { fin = "length"; done = true; break; }
                        if (hit_hold_tok(rq, tok)) { fin = "hold"; done = true; break; }
                        if (check_repeat(rq)) { fin = "repeat"; done = true; break; }
                    }
                    if (!done) {
                        rq.next_tok = emitted[n_emit - 1];
                        rq.cur_pos += n_emit;
                    } else {
                        if (kept < n_emit) {
                            backend.rollback_slot(rq.slot, rq.cur_pos + kept);
                        }
                        rq.cur_pos += kept;
                        if (fin) finish_req(rq, fin);
                    }
                    continue;
                }
            }
            int32_t draft_ids[8]{};
            std::string derr;
            const int max_d = std::min(7, spec_cap(rq) - 1);
            const double gov_b0 = now_s();
            int nd = backend.dspark_draft(rq.slot, rq.next_tok, rq.cur_pos, max_d, draft_ids, derr);
            if (nd > 0) {
                backend.snapshot_slot(rq.slot);
                batch.clear();
                batch.capture_taps = true;
                batch.push(rq.slot, rq.cur_pos, rq.next_tok, true);
                for (int i = 0; i < nd; ++i) {
                    batch.push(rq.slot, rq.cur_pos + 1 + i, draft_ids[i], true);
                }
                logits_buf.resize(static_cast<size_t>(nd + 1) * V);
                std::string ferr;
                if (!backend.forward_batch(batch, logits_buf.data(), nullptr, ferr)) {
                    proto("ERR fatal GPU error: %s", ferr.c_str());
                    return 1;
                }
                rq.drafts_offered += nd;
                int accepted = 0;
                bool done = false;
                const char* fin = nullptr;
                for (int i = 0; i <= nd; ++i) {
                    float* lg = logits_buf.data() + static_cast<size_t>(i) * V;
                    if (!finite_logits(lg, V)) {
                        // Never leave poisoned KV/ShortConv prefix cached across retries (#879)!
                        rq.cached_prefix.clear();
                        rq.prompt_ckpt_prefix.clear();
                        rq.shared_prefix.clear();
                        backend.reset_slot(rq.slot);
                        finish_req(rq, "nonfinite");
                        done = true;
                        break;
                    }
                    bool draft_ok = false;
                    int32_t tok = (i < nd)
                        ? verify_draft_logits(lg, V, rq.s, rq.hist, rq.rng, draft_ids[i], draft_ok)
                        : sample_logits(lg, V, rq.s, rq.hist, rq.rng);
                    rq.hist.push_back(tok);
                    rq.gen_ids.push_back(tok);
                    rq.cached_prefix.push_back(i == 0 ? rq.next_tok : draft_ids[i - 1]);
                    ++rq.generated;
                    if (rq.is_solo) proto("T %d", tok);
                    else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                    else proto("BT %d %d", rq.slot, tok);

                    if (is_stop_tok(tok)) { fin = "stop"; done = true; ++accepted; break; }
                    if (rq.generated >= rq.max_new) { fin = "length"; done = true; ++accepted; break; }
                    if (hit_hold_tok(rq, tok)) { fin = "hold"; done = true; ++accepted; break; }
                    if (check_repeat(rq)) { fin = "repeat"; done = true; ++accepted; break; }
                    if (i < nd && draft_ok) {
                        ++accepted;
                        ++rq.drafts_accepted;
                    } else {
                        rq.next_tok = tok;
                        ++accepted;
                        break;
                    }
                }
                if (!done) {
                    if (accepted <= nd) {
                        // Rolled back to anchor + accepted tokens
                        backend.rollback_slot(rq.slot, rq.cur_pos + accepted);
                    }
                    rq.cur_pos += accepted;
                    if (spec_adapt) gov_step(rq, accepted, (now_s() - gov_b0) * 1000.0);
                } else if (fin) {
                    // #12294: take the slot back to the rows it kept when ending inside the window
                    if (accepted <= nd) backend.rollback_slot(rq.slot, rq.cur_pos + accepted);
                    rq.cur_pos += accepted;
                    finish_req(rq, fin);
                }
                continue;
            }
        }

        // 2b. Opt-in Batched Multi-Slot Greedy Speculative Step (B >= 2 concurrent decoding slots in ONE pass!)
        if (use_dspark && spec_tree && n_active >= 2 && backend.supports_batched_dspark()) {
            bool all_bspec_ok = true;
            std::vector<int> bs_slots; bs_slots.reserve(n_active);
            std::vector<int32_t> bs_anc; bs_anc.reserve(n_active);
            std::vector<int> bs_pos; bs_pos.reserve(n_active);
            std::vector<int> bs_rem; bs_rem.reserve(n_active);
            for (int s = 0; s < P; ++s) {
                auto& rq = reqs[s];
                if (!rq.active) continue;
                if (rq.prefill_pos < rq.prompt_len || !rq.s.greedy() || rq.s.penalties() ||
                    rq.s.hold_budget > 0 || rq.generated + 2 > rq.max_new || rq.cur_pos + 8 >= eff_max_ctx) {
                    all_bspec_ok = false;
                    break;
                }
                bs_slots.push_back(s);
                bs_anc.push_back(rq.next_tok);
                bs_pos.push_back(rq.cur_pos);
                bs_rem.push_back(rq.max_new - rq.generated);
            }
            if (all_bspec_ok && bs_slots.size() >= 2) {
                const int B = static_cast<int>(bs_slots.size());
                std::vector<int32_t> bs_emit(static_cast<size_t>(B) * 8, 0);
                std::vector<int> bs_ne(B, 0), bs_dr(B, 0);
                std::string berr;
                const int tot = backend.dspark_spec_step_batched_greedy(
                    B, bs_slots.data(), bs_anc.data(), bs_pos.data(), bs_rem.data(),
                    8, bs_emit.data(), bs_ne.data(), bs_dr.data(), berr);
                if (tot < 0) {
                    proto("ERR fatal GPU error: %s", berr.c_str());
                    return 1;
                }
                if (tot > 0) {
                    for (int b = 0; b < B; ++b) {
                        auto& rq = reqs[bs_slots[b]];
                        const int ne = bs_ne[b];
                        rq.drafts_offered += bs_dr[b];
                        int kept = 0;
                        bool done = false;
                        const char* fin = nullptr;
                        for (int i = 0; i < ne; ++i) {
                            const int32_t tok = bs_emit[static_cast<size_t>(b) * 8 + i];
                            rq.hist.push_back(tok);
                            rq.gen_ids.push_back(tok);
                            rq.cached_prefix.push_back(i == 0 ? rq.next_tok : bs_emit[static_cast<size_t>(b) * 8 + i - 1]);
                            ++rq.generated;
                            ++kept;
                            if (i + 1 < ne) ++rq.drafts_accepted;
                            if (rq.is_solo) proto("T %d", tok);
                            else if (rq.is_ext_gen) proto("T %s %d", rq.req_id.c_str(), tok);
                            else proto("BT %d %d", rq.slot, tok);

                            if (is_stop_tok(tok)) { fin = "stop"; done = true; break; }
                            if (rq.generated >= rq.max_new || rq.cur_pos + kept + 1 >= eff_max_ctx) { fin = "length"; done = true; break; }
                            if (check_repeat(rq)) { fin = "repeat"; done = true; break; }
                        }
                        if (!done) {
                            rq.next_tok = bs_emit[static_cast<size_t>(b) * 8 + (ne - 1)];
                            rq.cur_pos += ne;
                        } else {
                            rq.cur_pos += kept;
                            if (fin) finish_req(rq, fin);
                        }
                    }
                    continue;
                }
            }
        }

        // 3. Continuous Batched 48-Visit Step across ALL active slots (B = 1..64)!
        // Coalesces chunked-prefill tokens + decode tokens from every active request into ONE StepBatch!
        batch.clear();
        batch.capture_taps = use_dspark;
        merged_img_embeds.clear();
        logit_slots.clear();
        int token_budget = std::max(chunk_sz, n_active);
        if (n_active == 1) {
            const int macro_cap = backend.max_macro_prefill_tokens();
            if (macro_cap > token_budget) token_budget = macro_cap;
        }
        std::vector<int> prefill_fed(P, 0);
        double t_step0 = now_s();

        // First schedule 1 decode token for every decoding slot (zero head-of-line blocking!)
        // Under opt-in multi-slot C64 batched mode (supports_batched_dspark), finish all queued prompt prefills
        // in full per-slot chunks BEFORE starting batched decode so all 64 slots lock-step into B=64 decode!
        bool c64_prefill_first = false;
        if (backend.batched_dspark_prefill_first() && n_active >= 2) {
            for (int s = 0; s < P; ++s) {
                if (reqs[s].active && reqs[s].prefill_pos < reqs[s].prompt_len) { c64_prefill_first = true; break; }
            }
        }
        if (!c64_prefill_first) {
            for (int s = 0; s < P; ++s) {
                auto& rq = reqs[s];
                if (!rq.active || rq.prefill_pos < rq.prompt_len) continue;
                if (rq.cur_pos >= eff_max_ctx) {
                    finish_req(rq, "length");
                    continue;
                }
                batch.push(s, rq.cur_pos, rq.next_tok, true);
                logit_slots.push_back(s);
                --token_budget;
            }
        }
        // While some slot decodes, a prompt is read at most `prefill_cap` tokens per step: one step then costs the decode tokens plus
        // that chunk, so the decoding slots keep their cadence while a long prompt is read (a 2048-token chunk was ~0.5 s per decode token).
        if (prefill_cap > 0 && !logit_slots.empty()) token_budget = std::min(token_budget, prefill_cap);

        // Then fill remaining budget with chunked-prefill tokens across prefilling slots (round-robin!)
        if (token_budget > 0) {
            std::vector<int> pf_slots;
            for (int s = 0; s < P; ++s) if (reqs[s].active && reqs[s].prefill_pos < reqs[s].prompt_len) pf_slots.push_back(s);
            if (!pf_slots.empty()) {
                if (c64_prefill_first) {
                    // Whole-slot sequential prefill (1 full forward_seq per slot instead of 64x M=5 -> 15x faster C64 prefill!)
                    int s = pf_slots[0];
                    auto& rq = reqs[s];
                    const int rem = rq.prompt_len - rq.prefill_pos;
                    int take = std::min(rem, token_budget);
                    // the checkpoint position is rq.ckpt_at (the prompt end - 1, or the tail-role checkpoint of #7241); a backend that saves the prompt-end checkpoint asynchronously
                    // (prefers_async_prompt_ckpt) does not pause the prompt-end one
                    if (rq.ckpt_pending && (!backend.prefers_async_prompt_ckpt() || rq.ckpt_at != rq.prompt_len - 1) && rq.prefill_pos < rq.ckpt_at && rq.prefill_pos + take > rq.ckpt_at) {
                        take = rq.ckpt_at - rq.prefill_pos;
                    }
                    if (rq.shared_pending && rq.prefill_pos < rq.pin) {
                        take = std::min(take, rq.pin - rq.prefill_pos);
                    }
                    const int img_base = static_cast<int>(merged_img_embeds.size()) / c.hidden;
                    if (!rq.img_embeds.empty()) {
                        merged_img_embeds.insert(merged_img_embeds.end(), rq.img_embeds.begin(), rq.img_embeds.end());
                    }
                    for (int k = 0; k < take; ++k) {
                        const int p_i = rq.prefill_pos + k;
                        const bool is_last = (p_i == rq.prompt_len - 1);
                        int img_idx = (rq.prompt_img_idx[p_i] >= 0) ? (img_base + rq.prompt_img_idx[p_i]) : -1;
                        batch.push(s, p_i, rq.prompt_ids[p_i], is_last, img_idx);
                        if (is_last) logit_slots.push_back(s);
                    }
                    prefill_fed[s] = take;
                } else {
                    int per_slot = std::max(1, token_budget / static_cast<int>(pf_slots.size()));
                    if (min_slot_chunk > 0 && per_slot < min_slot_chunk) {
                        // A burst of prompts: serve only as many slots as the budget fills with at least min_slot_chunk tokens each, oldest request
                        // first (the others wait for a later step), instead of a few tokens for every slot.
                        const int n_take = std::max(1, token_budget / min_slot_chunk);
                        if (static_cast<int>(pf_slots.size()) > n_take) {
                            std::stable_sort(pf_slots.begin(), pf_slots.end(), [&](int a, int b) { return reqs[a].t_start < reqs[b].t_start; });
                            pf_slots.resize(n_take);
                        }
                        per_slot = std::max(1, token_budget / static_cast<int>(pf_slots.size()));
                    }
                    for (int s : pf_slots) {
                        auto& rq = reqs[s];
                        const int rem = rq.prompt_len - rq.prefill_pos;
                        int take = std::min(rem, per_slot);
                        // #6627: Pause 1 token before prompt_len so we save the exact prompt-end checkpoint at prompt_len - 1!
                        if (rq.ckpt_pending && (!backend.prefers_async_prompt_ckpt() || rq.ckpt_at != rq.prompt_len - 1) && rq.prefill_pos < rq.ckpt_at && rq.prefill_pos + take > rq.ckpt_at) {
                            take = rq.ckpt_at - rq.prefill_pos;
                        }
                        if (rq.shared_pending && rq.prefill_pos < rq.pin) {
                            take = std::min(take, rq.pin - rq.prefill_pos);
                        }
                        const int img_base = static_cast<int>(merged_img_embeds.size()) / c.hidden;
                        if (!rq.img_embeds.empty()) {
                            merged_img_embeds.insert(merged_img_embeds.end(), rq.img_embeds.begin(), rq.img_embeds.end());
                        }
                        for (int k = 0; k < take; ++k) {
                            const int p_i = rq.prefill_pos + k;
                            const bool is_last = (p_i == rq.prompt_len - 1);
                            int img_idx = (rq.prompt_img_idx[p_i] >= 0) ? (img_base + rq.prompt_img_idx[p_i]) : -1;
                            batch.push(s, p_i, rq.prompt_ids[p_i], is_last, img_idx);
                            if (is_last) logit_slots.push_back(s);
                        }
                        prefill_fed[s] = take;
                    }
                }
            }
        }
        if (!merged_img_embeds.empty()) batch.img_embeds = merged_img_embeds.data();

        const int n_want = batch.count_logits();
        // Candidate rows (the 128 best logits of each wanted row, exact) instead of the full 200058-float rows, when the backend can and
        // no wanted slot needs its whole row (a penalty changes logits anywhere in it).  Many slots: 64 rows are 51 MB per step otherwise.
        bool use_cand = cand_ok && n_want > 0 && backend.supports_candidates();
        for (int wi = 0; use_cand && wi < n_want; ++wi) if (reqs[logit_slots[wi]].s.penalties()) use_cand = false;
        // A backend whose candidate rows come from an approximate screen (HIP R9700 FAST) must take the exact full-vocabulary rows when any wanted row samples.
        batch.sampled_rows = false;
        for (int wi = 0; wi < n_want; ++wi) if (!reqs[logit_slots[wi]].s.greedy()) { batch.sampled_rows = true; break; }
        std::string ferr;
        CandRows cand;
        bool fwd_ok = true;
        if (use_cand) {
            fwd_ok = backend.forward_batch_cand(batch, cand, ferr);
            if (!fwd_ok && cand.rows == 0) {   // nothing ran (no room for the candidate scratch): this and every later step takes the full-row path
                cand_ok = false;
                use_cand = false;
                fwd_ok = true;
            }
        }
        if (!use_cand) {
            logits_buf.resize(static_cast<size_t>(std::max(1, n_want)) * V);
            fwd_ok = backend.forward_batch(batch, n_want > 0 ? logits_buf.data() : nullptr, nullptr, ferr);
        }
        if (!fwd_ok) {
            // The global K/V could not grow (no room in the card, none to spill to): the engine is fine. End the requests whose positions
            // reach past what the K/V holds (reason "length": the context this card can serve), keep every other request, and go on (#6905).
            if (backend.last_failure_is_kv_growth()) {
                const int cap = backend.kv_capacity_tokens();
                bool ended = false;
                for (int i = 0; i < batch.n_tokens; ++i) {
                    const int s = batch.slot_ids[i];
                    if (batch.pos[i] >= cap && s >= 0 && s < P && reqs[s].active) {
                        std::fprintf(stderr, "[ink-serve] slot %d ended at %d tokens: %s\n", s, batch.pos[i], ferr.c_str());
                        finish_req(reqs[s], "length");
                        ended = true;
                    }
                }
                if (ended) continue;
            }
            proto("ERR fatal GPU error: %s", ferr.c_str());
            return 1;
        }
        const double step_ms = (now_s() - t_step0) * 1000.0;

        // Update prefill progress & emit PP lines (+ save prompt-end checkpoint at prompt_len - 1 for #6627!)
        for (int s = 0; s < P; ++s) {
            if (prefill_fed[s] > 0) {
                auto& rq = reqs[s];
                for (int k = 0; k < prefill_fed[s]; ++k) rq.cached_prefix.push_back(rq.prompt_ids[rq.prefill_pos + k]);
                rq.prefill_pos += prefill_fed[s];
                rq.cur_pos = rq.prefill_pos;
                rq.prompt_ms += step_ms;
                if (rq.shared_pending && rq.prefill_pos == rq.pin) {
                    rq.shared_pending = false;
                    rq.shared_prefix.clear();
                    if (backend.save_shared_checkpoint(rq.slot, rq.pin)) {
                        rq.shared_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + rq.pin);
                    }
                }
                if (rq.ckpt_pending && (rq.prefill_pos == rq.ckpt_at || (backend.prefers_async_prompt_ckpt() && rq.ckpt_at == rq.prompt_len - 1 && rq.prefill_pos == rq.prompt_len))) {
                    rq.ckpt_pending = false;
                    const int ckpt_pos = rq.ckpt_at;   // the prompt end - 1, or the tail-role checkpoint (#7241)
                    const double admit_c0 = now_s();
                    if (backend.save_prompt_checkpoint(rq.slot, ckpt_pos)) {
                        rq.prompt_ckpt_prefix.assign(rq.prompt_ids.begin(), rq.prompt_ids.begin() + ckpt_pos);
                        rq.ckpt_pics = rq.prompt_pics;      // pics_match() looks only at the pictures that start inside the checkpoint prefix
                    }
                    admit_ckpt_ms += (now_s() - admit_c0) * 1000.0;
                }
                if (rq.is_solo || !rq.admitted) {
                    const double ppts = step_ms > 0.0 ? (prefill_fed[s] * 1000.0 / step_ms) : 0.0;
                    proto("PP %d %d %.1f %.1f", rq.prefill_pos, rq.prompt_len, rq.prompt_ms, ppts);
                }
            }
        }

        struct SampleProf {
            bool on; double t0, fwd_ms; int rows;
            ~SampleProf() {
                if (!on || rows == 0) return;
                static double s_fwd = 0, s_smp = 0; static long s_n = 0, s_rows = 0;
                s_fwd += fwd_ms; s_smp += (now_s() - t0) * 1000.0; ++s_n; s_rows += rows;
                if (s_n % 64 == 0) fprintf(stderr, "[ink_serve PROF] %ld steps, %.1f logit rows avg: forward_batch %.2f ms, sampling+protocol %.2f ms per step\n",
                                           s_n, (double)s_rows / s_n, s_fwd / s_n, s_smp / s_n);
            }
        } smp_prof{[] { const char* e = std::getenv("STRATA_INK_PROF"); return e != nullptr && (e[0] == '1' || e[0] == '2'); }(), now_s(), step_ms, n_want};

        // Sample next token for every slot that produced logits in this batch!
        for (int wi = 0; wi < n_want; ++wi) {
            const int s = logit_slots[wi];
            auto& rq = reqs[s];
            float* lg = use_cand ? nullptr : logits_buf.data() + static_cast<size_t>(wi) * V;
            if (use_cand ? cand.finite[static_cast<size_t>(wi)] == 0 : !finite_logits(lg, V)) {
                // Purge poisoned KV/ShortConv state so subsequent retries start clean (#879)!
                rq.cached_prefix.clear();
                rq.prompt_ckpt_prefix.clear();
                rq.shared_prefix.clear();
                backend.reset_slot(rq.slot);
                finish_req(rq, "nonfinite");
                continue;
            }
            const bool just_finished_prefill = (prefill_fed[s] > 0);
            if (!just_finished_prefill) {
                rq.cached_prefix.push_back(rq.next_tok);
                ++rq.cur_pos;
            }
            if (rq.max_new == 0) {
                finish_req(rq, "length");
                continue;
            }
            int32_t tok = use_cand
                ? sample_candidates(cand.val.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates,
                                    cand.idx.data() + static_cast<size_t>(wi) * InkBackend::kInkCandidates, V, rq.s, rq.rng)
                : sample_logits(lg, V, rq.s, rq.hist, rq.rng);
            rq.hist.push_back(tok);
            rq.gen_ids.push_back(tok);
            rq.next_tok = tok;
            ++rq.generated;

            const bool stop = is_stop_tok(tok);
            const bool hit_len = (rq.generated >= rq.max_new) || (rq.cur_pos + 1 >= eff_max_ctx);
            // #10691: the hold covers reasoning only; once the model writes its end token (ID), clear hold_budget.
            if (rq.s.hold_budget > 0 && tok == rq.s.hold_token_id) rq.s.hold_budget = 0;
            const bool hit_hold = (rq.s.hold_budget > 0 && rq.generated >= rq.s.hold_budget && tok != rq.s.hold_token_id);
            const bool hit_loop = check_repeat(rq);

            if (rq.is_solo) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                proto("T %d", tok);
                if (stop) finish_req(rq, "stop");
                else if (hit_hold) finish_req(rq, "hold");
                else if (hit_len) finish_req(rq, "length");
                else if (hit_loop) finish_req(rq, "repeat");
            } else if (rq.is_ext_gen) {
                if (just_finished_prefill) rq.decode_t0 = now_s();
                proto("T %s %d", rq.req_id.c_str(), tok);
                if (stop) finish_req(rq, "stop");
                else if (hit_loop) finish_req(rq, "repeat");
                else if (hit_len) finish_req(rq, "length");
            } else {
                // Native Strata BGEN slot protocol: first token goes on control lines (T + DONE + BADM <slot> <cont>),
                // subsequent tokens stream asynchronously on slot lines (BT <slot> <id> ... BDONE <slot> ...)
                if (!rq.admitted) {
                    rq.decode_t0 = now_s();
                    const bool cont = !(stop || hit_len || hit_hold || hit_loop);
                    if (!rq.slot_read) proto("T %d", tok);
                    const char* fin = stop ? "stop" : hit_hold ? "hold" : hit_len ? "length" : hit_loop ? "repeat" : "admit";
                    proto("DONE %d %d %.1f 0.0 %s 0 0 %d", rq.slot_read ? 0 : 1, rq.prompt_len, rq.prompt_ms, fin, rq.reused_tokens);
                    proto("BADM %d %d", rq.slot, cont ? 1 : 0);
                    if (rq.slot_read) proto("BT %d %d", rq.slot, tok);
                    rq.admitted = true;
                    if (!cont) {
                        if (rq.slot_read) proto("BDONE %d %d %s 0.0 read=%.1f", rq.slot, rq.generated, fin, rq.prompt_ms);
                        rq.active = false;
                    }
                } else {
                    if (just_finished_prefill) rq.decode_t0 = now_s();
                    proto("BT %d %d", rq.slot, tok);
                    if (stop) finish_req(rq, "stop");
                    else if (hit_hold) finish_req(rq, "hold");
                    else if (hit_len) finish_req(rq, "length");
                    else if (hit_loop) finish_req(rq, "repeat");
                }
            }
        }
        if (admit_prof) {
            int n_pf_now = 0, n_pf_fed = 0, tok_fed = 0;
            for (int s = 0; s < P; ++s) { if (prefill_fed[s] > 0) { ++n_pf_fed; tok_fed += prefill_fed[s]; } if (reqs[s].active && reqs[s].prefill_pos < reqs[s].prompt_len) ++n_pf_now; }
            const double t_now = now_s();
            std::fprintf(stderr, "[ADMIT] step %ld active %d prefilling %d fed_slots %d fed_tokens %d batch %d want %d fwd %.1f ms ckpt %.1f ms host_before %.1f ms host_after %.1f ms gap %.1f ms\n",
                         ++admit_step, n_active, n_pf_now, n_pf_fed, tok_fed, batch.n_tokens, n_want, step_ms, admit_ckpt_ms,
                         (t_step0 - admit_t_loop0) * 1000.0, (t_now - t_step0) * 1000.0 - step_ms - admit_ckpt_ms, (admit_t_loop0 - admit_t_end_prev) * 1000.0);
            admit_t_end_prev = t_now;
        }
        if (spec_adapt && use_dspark && n_active == 1 && n_want == 1 && prefill_fed[sole_slot] == 0) {
            // one plain decode step: its whole cost, forward + host sampling + output
            const double ms = (now_s() - t_step0) * 1000.0;
            auto& rg = reqs[sole_slot];
            if (rg.gov_calib_left > 0) {
                --rg.gov_calib_left;
                if (rg.gov_calib_left < 3) gov_t_plain = (gov_t_plain <= 0.0) ? ms : std::min(gov_t_plain, ms);  // the first step may capture the graph
            } else {
                if (rg.gov_plain_left > 0) --rg.gov_plain_left;
                gov_t_plain = (gov_t_plain <= 0.0) ? ms : 0.9 * gov_t_plain + 0.1 * ms;
            }
        }
    }
    // 0.2.25 item 1: the engine is stopping (QUIT or the client closed): every slot's conversation that is not running goes to the conversation cache, so the first turn after the restart reads
    // it back instead of the prompt. (A hard kill leaves nothing new: the files written at a park stay.)
    // At most one cap's worth is written in this pass: with many slots the later files would only evict the earlier ones (a 128K conversation is about 2.4 GB).
    if (disk_on) {
        bg_disk.drain();
        const uint64_t w0 = conv_disk.written_bytes();
        for (int s = 0; s < P && conv_disk.written_bytes() - w0 < conv_disk.cap(); ++s) {
            if (!reqs[s].active) park_current(reqs[s]);          // with a RAM park cache this parks it; without one it writes the file
        }
        bg_disk.drain();
        // what the RAM park cache holds goes to files now (most recently used first)
        std::vector<size_t> order(parked.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return parked[a].used > parked[b].used; });
        for (size_t i : order) {
            if (conv_disk.written_bytes() - w0 >= conv_disk.cap()) break;
            if (parked[i].st) disk_write(parked[i].prefix, parked[i].pics, *parked[i].st, -1, "engine stopping");
        }
        bg_disk.shutdown();
    }
    return 0;
}

}  // namespace ink2
