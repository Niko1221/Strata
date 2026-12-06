// src/q4lite/q4_mtp.hpp - the MTP drafter of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata: ONE hybrid full-attention layer) and greedy speculative decoding on top of Q4Engine.
//
// The chain (owner's qwen4_engine.py mtp_forward / 02b_cotrain_mtp.py forward_mtp_step), for a pair (R = the 4 residual streams of the target AFTER layer 39 at position p,
// token t = the token at position p + 1), all weights plain (BF16 widened to fp32, NOT in the FWHT-128 domain; only the routed experts follow Ling's FWHT-128 convention):
//   en  = RMSNorm(embed[t]; 1 + pre_fc_norm_embedding)                   (2048)
//   e2  = fc_embedding @ en                                              (2048)
//   hn  = RMSNorm over the FLAT 8192 of R (1 + pre_fc_norm_hidden)       (one group, not 4)
//   h2  = fc_hidden @ hn_c for each of the 4 streams c                   (4 x 2048)
//   Rm  = h2 + e2 (broadcast over the 4 streams)
//   Rm += attention(attn_hc read(Rm))   (own KV cache, rope position p; the target's QSA layer without MTP-specific changes)
//   Rm += MoE(mlp_hc read(Rm))          (own router / 256 experts (7,3) x208 + (3,3) x48 / shared expert)
//   logits = lm_head(final hyper_connection_mixer(Rm))                    -> the token at p + 2 (lm_head and embedding are the target's)
// Step 2 feeds (Rm, the drafted token, p + 1) in again.
#pragma once

#include "q4_draft.hpp"
#include "q4_engine.hpp"
#include "strata/q4lite/q4_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <random>
#include <memory>
#include <string>
#include <vector>

namespace strata::q4lite {

struct SpecStats {
    int K = 0;
    long rounds = 0;
    long emitted = 0;                 // tokens produced (including the first one)
    long accepted[8] = {0, 0, 0, 0, 0, 0, 0, 0};  // accepted[j]: rounds in which draft j + 1 was accepted (all earlier ones too)
    long tried[8] = {0, 0, 0, 0, 0, 0, 0, 0};     // tried[j]: rounds in which draft j + 1 was compared (all earlier ones accepted)
    double verify_ms = 0, mtp_ms = 0, total_ms = 0, launch_ms = 0;   // graph mode: GPU time of the window + commit graphs (incl. the PLE gather idle), of the drafter graphs, host time of spec_launch
    // host draft sources (--lookup, LookupCfg): windows whose drafts did not come from the MTP chain
    long tokens = 0;                  // tokens kept over all rounds (accepted drafts + the target's own token of each round)
    long width_sum = 0;               // sum of the verify window widths N
    long ext_rounds = 0, ext_drafted = 0, ext_accepted = 0;   // rounds with an external window, its draft tokens, those accepted ("forced" tokens)
    long src_rounds[4] = {0, 0, 0, 0}, src_drafted[4] = {0, 0, 0, 0}, src_accepted[4] = {0, 0, 0, 0};   // per source: 0 = MTP chain, 1 = suffix lookup, 2 = numeric progression, 3 = grammar
};

class Q4Mtp {
public:
    Q4Mtp();
    ~Q4Mtp();
    Q4Mtp(const Q4Mtp&) = delete;
    Q4Mtp& operator=(const Q4Mtp&) = delete;

    // reads MTP.strata (BF16 trunk widened to fp32, the 256 routed experts as one block) onto the current device
    bool load(const Q4File& f, int device, std::string& err);
    // scratch for up to eo.max_tokens rows, the KV cache of eo.max_ctx positions; uses the target's embedding and lm_head and its stream
    bool init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err);
    void destroy();
    void reset();                       // empty KV cache (the next call starts at position 0)

    // n rows of (R, token): d_R [n][hc*D] device (target streams after the last layer, or the previous step's last_stream()); toks[i] = the token at position
    // pos0 + i + 1; row i sits at position pos0 + i.  Writes the KV of those positions.  When next_tok != nullptr the head runs on the LAST row and *next_tok is
    // its greedy token (blocking).  The streams of the rows stay available in last_streams() until the next call.
    bool step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err);
    const float* streams() const;       // device [n][hc*D] of the last call (the drafter's own residual streams)
    const float* last_stream() const;   // the last row of streams(): the input of the next draft step

    // ---- graph-based speculative cycle (K drafts per round).  After prefill: spec_prime(pn = the first position of the next window, d1 = the first draft from the last
    // prefill step) chains the other drafts.  Each round, after Q4Engine::spec_launch(window of K + 1): spec_enqueue_wait runs (graphs) the refresh window with the true
    // residuals of the kept rows (device `keep`), the draft steps 2..K, and does the ONE host sync of the round: rep[0] = keep, rep[1 + i] = the target's token of window
    // row i, rep[5 + j] = draft j + 1 of the next window.
    bool spec_init(int K, std::string& err);
    bool spec_prime(int pn, int d1, int* drafts, std::string& err);
    bool spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err);
    void set_graphs(bool on);
    bool load_screen(const Q4File& target, std::string& err);   // draft over the 65536 token ids of the target file's Section 2 screen head (S4_K)
    bool set_tail(int T, std::string& err);   // --mtp-tail T (0..8, 0 = off): windows wider than T refresh only the last T kept rows in the drafter (one pass of T rows)
    void set_head_rows(int n);          // draft over the first n token ids only (0 = all): cheaper lm_head, the target still verifies every token

    uint64_t bytes() const;             // device bytes held (weights, experts, scratch, KV)
    std::string report() const;
    bool profile = false;               // --profile: sync between the sections of step() and keep per-section times
    std::string profile_report(bool reset = true);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// Greedy speculative decoding (K drafts per round, 1 <= K <= 3).  The result is the token sequence plain greedy decoding gives (up to the numerics of a batched
// verify window).  prompt: ids, P >= 1.  eng and mtp are initialised and empty (eng.reset(), mtp.reset() are called here).
// graphs: the graph-based cycle (needs the mixers' window graphs for K + 1 tokens), else the eager one (forward_spec / spec_commit / Q4Mtp::step)
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs = true);


// Speculative SAMPLING (also greedy with penalties): the same cycle with the greedy drafts as point-mass proposals and the acceptance decided on the host from the window logits:
// draft d of row j is kept with probability p_j(d), p_j = the filtered / penalised distribution of the serve's sampler; a rejection draws from p_j without d, a fully accepted window
// draws a bonus token from the last row.  The output distribution equals plain sampling from p (lossless); temperature <= 0 and no penalties gives the greedy ids.
struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
    // Thinking-temp / answer-temp split (env STRATA_Q4_THINK_TEMP > 0 turns it on; off by default).  Only for sampled requests (temperature > 0): greedy requests never
    // change.  Inside <think>...</think> the sampler uses think_temp, after </think> answer_temp (STRATA_Q4_ANSWER_TEMP; <= 0: the request's temperature).  The state is
    // the last <think> / </think> id of the sequence so far (prompt + output), also per row of a verify window: a </think> accepted mid-window switches the rows after it.
    // Tag ids: STRATA_Q4_THINK_OPEN_ID / STRATA_Q4_THINK_CLOSE_ID (default 248068 / 248069, the Qwen4 tokenizer).
    float think_temp = 0.0f, answer_temp = 0.0f;
    int think_open = -1, think_close = -1;
    void set_think_from_env() {
        auto env_f = [](const char* n, float d) { const char* e = std::getenv(n); return e && e[0] ? static_cast<float>(std::atof(e)) : d; };
        auto env_i = [](const char* n, int d) { const char* e = std::getenv(n); return e && e[0] ? std::atoi(e) : d; };
        think_temp = env_f("STRATA_Q4_THINK_TEMP", 0.0f);
        answer_temp = env_f("STRATA_Q4_ANSWER_TEMP", 0.0f);
        think_open = env_i("STRATA_Q4_THINK_OPEN_ID", 248068);
        think_close = env_i("STRATA_Q4_THINK_CLOSE_ID", 248069);
    }
    bool think_split() const { return think_temp > 0.0f && temperature > 0.0f && think_open >= 0 && think_close >= 0; }
    float temp_for(bool in_think) const { return in_think ? think_temp : (answer_temp > 0.0f ? answer_temp : temperature); }
    void think_update(int t, bool& in_think) const {
        if (t == think_open) in_think = true;
        else if (t == think_close) in_think = false;
    }
    bool think_state(const int* ids, int n) const {   // the last tag decides (none: not thinking)
        for (int i = n - 1; i >= 0; --i) {
            if (ids[i] == think_close) return false;
            if (ids[i] == think_open) return true;
        }
        return false;
    }
};
bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err);


// The cycle as an object (CLI loops and --serve).  One per engine + drafter.  The caller prefills with Q4Engine::forward chunk by chunk and calls chunk() after each non-last chunk
// (next_tok = the first token of the next chunk) and start() after the last one's forward, once the first token is known; the drafter's rows need the engine's streams of that
// forward, so nothing else may run on the engine in between.  decode() then runs rounds: seq = the history INCLUDING the pending token (emitted, counted in `made`, not yet fed);
// every produced token goes to seq, to `made` (up to `limit`) and to emit(); emit returning false ends the call (Stopped).  NeedPlain: there is no room for a window (or no window
// graphs): the caller feeds seq.back() through Q4Engine::forward and goes on one token at a time.
class SpecDecoder {
public:
    enum class DecodeEnd { Done, Stopped, Cancel, NeedPlain };
    SpecDecoder(Q4Engine& e, Q4Mtp& m, int K);
    bool force_host = false;               // the host-accept cycle even for greedy requests (tests)
    void reset();                          // the engine was reset: the drafter starts empty
    void resume_at(int start);             // a request resumes at position `start` of the resident state: keeps the drafter when it covers exactly that, else resets it
    bool chunk(const int* ids, int n, int done, int next_tok, std::string& err);
    bool start(const int* ids, int n, int done, int first_tok, std::string& err);
    bool decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err);
    int drafter_pos() const { return mtp_pos_; }
    // host draft sources (q4_draft.hpp): off unless set (`--lookup`, `--num-draft`).  capacity: history tokens the suffix index holds (max context + slack)
    void set_lookup(const LookupCfg& cfg, size_t capacity);
    const LookupCfg& lookup() const { return lk_; }
    // runs every window size 2..lookup().max_t once (eager, capture, launch) on the empty engine so that no request pays for graph capture; leaves engine and drafter empty
    bool warm(std::string& err);
private:
    Q4Engine& eng_;
    Q4Mtp& mtp_;
    int K_;
    int dr_[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dconf_[8] = {1, 1, 1, 1, 1, 1, 1, 1};   // the draft head's top-1 probability of each draft of the next window
    int mtp_pos_ = 0;
    LookupCfg lk_;
    std::unique_ptr<HostDrafter> hd_;
};

}  // namespace strata::q4lite
