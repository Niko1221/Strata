// ncx_spec2.inc - nc-fastmtp lane: lossless speculative decoding with several draft sources and a cost-based policy.
// Included by ncx_main.cu after ncx_dmtp.inc (inside the anonymous namespace).
//
// A verify window is [y_cur, d_1 .. d_k] run through the trunk as ONE forward of k+1 rows. Because every decode kernel is row-invariant
// (a row's bits do not depend on the other rows, see `ncx ident`), the target's greedy token after each row is exactly what a plain
// step would have produced, so accepting the longest matching prefix plus the first mismatching target token (the "bonus") gives the
// plain greedy output, whatever the drafts were. The drafts only decide how many tokens one window commits.
//
// Draft sources (the first that pays for its cost wins, see Spec2::choose):
//   PRED   the client's expected output (Mistral "predicted outputs"): a cursor into the predicted tokens that follows the generated
//          text and re-aligns itself by n-gram match after an edit, so unchanged regions after a change still match
//   LOOK   prompt/history lookup: the continuation of the most recent earlier occurrence of the last tokens (code, JSON, quotes, tool calls)
//   MTP    the DMTP-5 block (needs --dmtp5): chain of up to 5 drafts, costs ~1 ms, accepted ~25% of the time on free text
// The window size follows measured times: expected tokens / (window cost + draft cost) against a plain step.


// Milestone 4: compact verify-input buffers + single-launch 2D-grid gdp_commit descriptors (zero ssm_hist, saves ~142-217 MiB VRAM!)
static int g_serve_spec = 0;  // `ncx serve`: speculative decode of greedy requests (--spec 0|1, default auto)
static void gdp_hist_setup(Engine& e) {
    Engine::Mtp& m = e.mtp;
    if (m.d_gdp_commit) return;
    std::vector<ncx::GdpCommitDesc> cdesc;
    for (auto& L2 : e.L) {
        if (L2.mixer != 1) continue;
        Gdp& g = L2.gdp;
        if (!g.ver_fused) g.ver_fused = e.dalloc<bf16>((size_t)HIST_SLOTS * (size_t)e.gdp_fused(), &e.bytes_state);
        cdesc.push_back({g.ver_fused, g.q_conv, g.k_conv, g.v_conv, g.conv_w, g.A_log, g.dt_bias, g.ssm});
    }
    m.n_gdp_commit = (int)cdesc.size();
    m.d_gdp_commit = e.dalloc<ncx::GdpCommitDesc>(cdesc.size());
    CK(cudaMemcpy(m.d_gdp_commit, cdesc.data(), cdesc.size() * sizeof(ncx::GdpCommitDesc), cudaMemcpyHostToDevice));
    if (!e.d_amax_id) { e.d_amax_id = e.dalloc<int32_t>(64); e.d_amax_val = e.dalloc<float>(64); }
}

// Milestone 4: Cleanroom dual-table stateful cursor SuffixDrafter.
// Separates immutable prompt index (indexed once in reset()) from growing generated-token index (O(1) incremental sync),
// stores bounded multi-position candidate slots per 3-gram to find longest suffix match up to 64 tokens, and maintains
// a live stateful cursor that tracks contiguous matches across verify cycles with zero re-hashing.
struct SuffixDrafter {
    static constexpr int MAX_SLOTS = 4;
    static constexpr int LONG_ORDER = 8;
    struct PosList {
        int pos[MAX_SLOTS];
        uint8_t count = 0;
        uint8_t head = 0;
        void push(int p) {
            pos[head] = p;
            head = (uint8_t)((head + 1) & (MAX_SLOTS - 1));
            if (count < MAX_SLOTS) ++count;
        }
    };
    int n = 3;
    std::unordered_map<uint64_t, PosList> prompt_idx;
    std::unordered_map<uint64_t, PosList> gen_idx;
    std::unordered_map<uint64_t, PosList> prompt_long_idx;
    std::unordered_map<uint64_t, PosList> gen_long_idx;
    size_t prompt_len = 0;
    size_t gen_done = 0;
    // Live stateful cursor: cur_pos is the next predicted token index in H (valid when cur_pos >= 0)
    int cur_pos = -1;
    int cur_len = 0;
    bool cur_in_prompt = false;

    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    static uint64_t key_n(const int* p, int order) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < order; ++i) h = mix(h ^ (uint32_t)p[i]) + (uint64_t)i;
        return h;
    }
    uint64_t key(const int* p) const { return key_n(p, n); }
    void reset(const std::vector<int>& prompt, int look_min) {
        n = std::max(2, look_min);
        prompt_idx.clear();
        gen_idx.clear();
        prompt_long_idx.clear();
        gen_long_idx.clear();
        prompt_len = prompt.size();
        gen_done = prompt_len;
        cur_pos = -1;
        cur_len = 0;
        cur_in_prompt = false;
        if (prompt_len >= (size_t)n) {
            prompt_idx.reserve(prompt_len);
            for (size_t i = (size_t)(n - 1); i < prompt_len; ++i) {
                prompt_idx[key_n(prompt.data() + i + 1 - (size_t)n, n)].push((int)i);
                if (i + 1 >= (size_t)LONG_ORDER) {
                    prompt_long_idx[key_n(prompt.data() + i + 1 - (size_t)LONG_ORDER, LONG_ORDER)].push((int)i);
                }
            }
        }
    }
    void sync_gen(const std::vector<int>& h, size_t upto) {
        for (; gen_done <= upto && gen_done < h.size(); ++gen_done) {
            if ((int)gen_done + 1 >= n) gen_idx[key_n(h.data() + gen_done + 1 - (size_t)n, n)].push((int)gen_done);
            if ((int)gen_done + 1 >= LONG_ORDER) gen_long_idx[key_n(h.data() + gen_done + 1 - (size_t)LONG_ORDER, LONG_ORDER)].push((int)gen_done);
        }
    }
    // Advance stateful cursor on each committed token (O(1), zero hashing while riding a match!)
    void note_committed(const std::vector<int>& h, int tok) {
        if (cur_pos >= 0 && cur_pos + 1 < (int)h.size() && h[(size_t)cur_pos] == tok) {
            ++cur_pos;
            cur_len = std::min(64, cur_len + 1);
            return;
        }
        cur_pos = -1;
        cur_len = 0;
    }
    // Returns end-position in H of the best suffix match (draft starts at end + 1), and sets match_len.
    int find(const std::vector<int>& h, int& match_len) {
        match_len = 0;
        if ((int)h.size() < n) return -1;
        // Fast path: live stateful cursor still valid and has remaining continuation tokens
        if (cur_pos >= 1 && cur_pos < (int)h.size() - 1 && cur_len >= n) {
            const int end = cur_pos - 1;
            if (h[(size_t)end] == h.back()) {
                match_len = cur_len;
                return end;
            }
            cur_pos = -1;
            cur_len = 0;
        }
        int best_end = -1;
        int best_len = 0;
        auto scan = [&](const std::unordered_map<uint64_t, PosList>& tbl, uint64_t k) {
            auto it = tbl.find(k);
            if (it == tbl.end()) return;
            const PosList& pl = it->second;
            for (int c = 0; c < (int)pl.count; ++c) {
                const int end = pl.pos[c];
                if (end < 0 || end + 1 >= (int)h.size()) continue;
                int L = 0;
                while (L < 64 && end - L >= 0 && (int)h.size() - 1 - L >= 0 &&
                       h[(size_t)(end - L)] == h[h.size() - 1 - (size_t)L]) ++L;
                if (L < n) continue;
                if (L > best_len || (L == best_len && end > best_end)) {
                    best_len = L;
                    best_end = end;
                }
            }
        };
        if ((int)h.size() >= LONG_ORDER) {
            const uint64_t lk = key_n(h.data() + h.size() - (size_t)LONG_ORDER, LONG_ORDER);
            scan(gen_long_idx, lk);
            scan(prompt_long_idx, lk);
        }
        const uint64_t k = key_n(h.data() + h.size() - (size_t)n, n);
        scan(gen_idx, k);
        scan(prompt_idx, k);
        if (best_end >= 0) {
            cur_pos = best_end + 1;
            cur_len = best_len;
            cur_in_prompt = ((size_t)best_end < prompt_len);
            match_len = best_len;
        }
        return best_end;
    }
    // Extend a hypothetical token sequence (e.g. a confident MTP chain) when its tail re-enters history.
    int propose_after(const std::vector<int>& h, const int* extra, int extra_n, int max_k, int* out, int& match_len) const {
        match_len = 0;
        const int base_n = (int)h.size();
        const int tot = base_n + extra_n;
        if (tot < n + 1 || max_k <= 0) return 0;
        const int cur = tot - 1;
        auto at = [&](int idx) -> int { return idx < base_n ? h[(size_t)idx] : extra[idx - base_n]; };
        int tail[LONG_ORDER];
        int best_end = -1, best_len = 0;
        auto check_pos = [&](int end) {
            if (end < 0 || end >= cur) return;
            int L = 0;
            while (L < 64 && end - L >= 0 && cur - L >= 0 && at(end - L) == at(cur - L)) ++L;
            if (L < n) return;
            if (L > best_len || (L == best_len && end > best_end)) { best_len = L; best_end = end; }
        };
        auto scan = [&](const std::unordered_map<uint64_t, PosList>& tbl, uint64_t k) {
            auto it = tbl.find(k);
            if (it == tbl.end()) return;
            const PosList& pl = it->second;
            for (int c = 0; c < (int)pl.count; ++c) check_pos(pl.pos[c]);
        };
        if (tot >= LONG_ORDER) {
            for (int i = 0; i < LONG_ORDER; ++i) tail[i] = at(tot - LONG_ORDER + i);
            const uint64_t lk = key_n(tail, LONG_ORDER);
            scan(gen_long_idx, lk);
            scan(prompt_long_idx, lk);
        }
        for (int i = 0; i < n; ++i) tail[i] = at(tot - n + i);
        const uint64_t k = key_n(tail, n);
        scan(gen_idx, k);
        scan(prompt_idx, k);
        if (best_end < 0 || best_len < n) return 0;
        match_len = best_len;
        int out_k = 0;
        for (int q = best_end + 1; q <= cur && out_k < max_k; ++q) out[out_k++] = at(q);
        return out_k;
    }
};

struct Spec2Cfg {
    bool use_pred = true, use_look = true, use_mtp = true;
    int max_t = 8;               // largest MTP verify window (rows)
    int wide_max_t = 32;         // E9: wide lossless verify window (rows) for PRED/LOOK suffix-copy up to 32 (NCX_SPEC_WIDE_T)
    int look_min = 3;            // shortest history match worth a draft
    double margin = 0.03;        // a draft must beat a plain step by this much
    double rho0 = 0.29;          // prior: one more window row costs this fraction of a plain step (measured: Compact on a 5090)
    int mtp_probe_every = 24;    // while MTP loses, try it again this often
    double mtp_gate = 1.0;       // an MTP cycle is tried every cycle while its measured rate ratio vs plain is >= this (0 = always); NCX_SPEC_MTPGATE
    double mtp_margin = 0.015;   // MTP draft must beat a plain step by this much; NCX_SPEC_MTPMARGIN
};

struct Spec2 {
    static constexpr int MAX_T = 32;
    Engine& e;
    Spec2Cfg cfg;
    // history (prompt + committed tokens, the newest one is y_cur = not yet fed)
    std::vector<int> H;
    size_t gen_start = 0;
    // prediction
    std::vector<int> P;
    std::unordered_map<uint64_t, std::vector<int>> pidx;
    int pcur = -1, plast = 0, prun = 0;  // cursor, last valid cursor, tokens matched since the cursor was set
    SuffixDrafter look;
    // measured costs (ms): verify window of t rows (forward + argmax + rollback), by t
    double cw[MAX_T + 1] = {0};
    int cn[MAX_T + 1] = {0};
    char seen[MAX_T + 1] = {0};
    int64_t last[MAX_T + 1] = {0}, tick = 0;
    double mtp_draft_ms = 0.25;
    double mtp_step_ms = 0.20;
    // acceptance estimates: per source and bin = (accepted + prior*n0) / (drafted + n0)
    static constexpr int P_BINS = 8;
    struct Bin { double acc = 0, dr = 0; };
    Bin pb[3], lb[4], mp[2][P_BINS];  // mp[0=depth0, 1=chained][prob_bin 0..7]: fine-grained confidence calibration
    int last_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int last_mtp_len = 0;
    double mtp_rate_ratio = 1.0;  // EMA of (MTP cycle tokens per ms) / (plain tokens per ms)
    int since_mtp = 0;
    // DFlash2 (src=3): per-depth survival EMAs (P[the first k drafts were all accepted]), the
    // measured block-draft cost, and the probe cadences that keep the gate and the deep EMAs honest.
    double df2_surv[16] = {};
    double df2_draft_ms = 4.0;
    int df2_gate_probe = 0;
    int df2_deep_probe = 0;
    struct Stats {
        uint64_t cycles = 0, emitted = 0;
        uint64_t used[4] = {0, 0, 0, 0}, drafted[4] = {0, 0, 0, 0}, accepted[4] = {0, 0, 0, 0};
        uint64_t plain = 0, look_try = 0, look_found = 0, look_minlen = 0, look_Lsum = 0;
        uint64_t wide_cycles = 0;
        int wide_max_t_used = 0;
        double t_draft = 0, t_verify = 0;
    } st;

    explicit Spec2(Engine& eng) : e(eng) {
        cfg.mtp_gate = e.acfg.spec_gate;  // per-class policy (ncx_arch.hpp); the env overrides below win
        cfg.rho0 = e.acfg.spec_rho0;
        cfg.max_t = e.acfg.spec_max_t;
        if (e.df2) {
            cfg.max_t = std::max(cfg.max_t, e.df2->max_drafts() + 1);
            // The 16-row tlwu draft can propose 15 tokens, but wide verify
            // windows (>8 rows) are net-slower on this RDNA3 target.  Keep the
            // full depth available via NCX_SPEC_MAXT=16 while defaulting to a
            // profitable 8-row window on gfx1100.
            if (!std::getenv("NCX_SPEC_MAXT") && e.arch.cls == ncx::ArchClass::RDNA3 &&
                e.df2->max_drafts() > 7)
                cfg.max_t = 8;
        }
        // DGX Spark GB10 (sm_121a): T=16 wide verify diverges from T=1/T=8 parity and is net-slower (T16=118ms vs T8=61ms).
        // Clamp default wide_max_t to cfg.max_t (8) on GB10 while preserving T=32 on desktop sm_120 (RTX 5090).
        cfg.wide_max_t = (e.arch.cls == ncx::ArchClass::GB10) ? cfg.max_t : std::min(MAX_T, HIST_SLOTS);
        if (const char* v = std::getenv("NCX_SPEC_WIDE_T")) {
            cfg.wide_max_t = std::max(cfg.max_t, std::min(MAX_T, std::atoi(v)));
        }
        if (const char* v = std::getenv("NCX_SPEC_MTPGATE")) cfg.mtp_gate = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_MTPMARGIN")) cfg.mtp_margin = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_PROBE")) cfg.mtp_probe_every = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("NCX_SPEC_MARGIN")) cfg.margin = std::atof(v);
        double df2_prior = 0.6;  // prior per-depth acceptance, re-learned by the survival EMAs
        for (int k = 1; k < 16; ++k) { df2_surv[k] = df2_prior; df2_prior *= 0.6; }
    }

    // Effective E9 wide-verify window cap for PRED/LOOK on this engine state (0-ULP bit-exact).
    int effective_wide_t() const {
        int w = std::max(cfg.max_t, cfg.wide_max_t);
        if ((!e.tier.full && !e.tier.direct_pin) || e.peer != nullptr) w = cfg.max_t;
        if (e.arch.cls == ncx::ArchClass::GB10 && !std::getenv("NCX_SPEC_WIDE_T")) w = cfg.max_t;
        w = std::min({w, MAX_T, HIST_SLOTS, e.Tmax, std::max(1, e.max_ctx - e.pos - 1)});
        return std::max(1, w);
    }

    static uint64_t pkey(const int* p) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 3; ++i) h = SuffixDrafter::mix(h ^ (uint32_t)p[i]) + (uint64_t)i;
        return h;
    }
    void set_prediction(const std::vector<int>& pred) {
        P.clear();
        P.reserve(pred.size());
        for (int tok : pred) {
            if (tok >= 0 && tok < VOCAB) P.push_back(tok);
        }
        pidx.clear();
        for (size_t i = 2; i < P.size(); ++i) pidx[pkey(P.data() + i - 2)].push_back((int)i);
    }
    // a request: the prompt tokens (for the history lookup) and the first committed token y0 (the argmax after the prompt)
    void begin(const std::vector<int>& prompt, int y0) {
        H = prompt;
        H.push_back(y0);
        gen_start = prompt.size();
        look.reset(prompt, cfg.look_min);
        pcur = P.empty() ? -1 : 0;
        plast = 0;
        prun = 0;
        if (pcur == 0) note_token(y0, true);
        st = Stats();
    }
    // the cursor follows the committed tokens; first==true is the request's first token
    void note_token(int t, bool first) {
        (void)first;
        if (P.empty()) return;
        if (pcur >= 0 && pcur < (int)P.size() && P[(size_t)pcur] == t) { ++pcur; ++prun; plast = pcur; return; }
        pcur = -1;
        prun = 0;
    }
    void realign() {  // after a mismatch: find the last three generated tokens in the prediction, nearest to the old position
        if (P.empty() || pcur >= 0) return;
        const size_t g = H.size() - gen_start;
        if (g < 3) return;
        auto it = pidx.find(pkey(H.data() + H.size() - 3));
        if (it == pidx.end()) return;
        int best = -1, best_len = 0;
        long long best_d = 1LL << 40;  // 64-bit on every OS (a 32-bit long, as on Windows, made the 1L << 40 shift undefined)
        for (int end : it->second) {
            int len = 0;
            while (len < 48 && end - len >= 0 && (int)H.size() - 1 - len >= (int)gen_start && P[(size_t)(end - len)] == H[H.size() - 1 - (size_t)len]) ++len;
            if (len < 3) continue;
            const long long d = std::llabs((long long)(end + 1) - (long long)plast);
            if (len > best_len || (len == best_len && d < best_d)) { best = end; best_len = len; best_d = d; }
        }
        if (best >= 0) { pcur = best + 1; plast = pcur; prun = best_len; }
    }

    static double bin_q(const Bin& b, double prior, double n0 = 6.0) { return (b.acc + prior * n0) / (b.dr + n0); }
    int pred_bin() const { return prun < 3 ? 0 : (prun < 10 ? 1 : 2); }
    static int prob_bin(float p) {
        static const float edges[P_BINS - 1] = {0.25f, 0.45f, 0.65f, 0.78f, 0.88f, 0.94f, 0.975f};
        int b = 0;
        while (b < P_BINS - 1 && p >= edges[b]) ++b;
        return b;
    }
    static double mp_prior(int d, int b) {
        static const double pr[2][P_BINS] = {
            {0.16, 0.36, 0.56, 0.72, 0.84, 0.91, 0.96, 0.985},  // depth 0 (trunk hidden)
            {0.12, 0.32, 0.52, 0.68, 0.80, 0.89, 0.94, 0.975},  // depth >= 1 (chained MTP hidden)
        };
        return pr[d == 0 ? 0 : 1][std::max(0, std::min(P_BINS - 1, b))];
    }
    double mp_q(int d, int b) const {
        const int dg = (d == 0) ? 0 : 1;
        return bin_q(mp[dg][b], mp_prior(dg, b), 8.0);
    }
    double best_chain_q() const {
        double hi = 0.0;
        for (int b = 0; b < P_BINS; ++b) hi = std::max(hi, mp_q(1, b));
        return hi;
    }
    static int look_bin(int L) { return L < 5 ? 0 : (L < 8 ? 1 : (L < 14 ? 2 : 3)); }
    static double look_prior(int b) {
        static const double pr[4] = {0.42, 0.72, 0.88, 0.95};
        return pr[std::max(0, std::min(3, b))];
    }
    bool fresh(int t) const { return t >= 1 && t <= MAX_T && cn[t] >= 2 && (tick - last[t]) < 96; }

    // cost of a verify window of t rows (ms): piecewise linear interpolation/extrapolation from adjacent fresh measurements
    double cost(int t) const {
        t = std::max(1, std::min(MAX_T, t));
        if (fresh(t)) return cw[t];
        int lo = 0, hi = 0, below = 0;
        for (int u = 1; u <= MAX_T; ++u) {
            if (u == t || !fresh(u)) continue;
            if (u < t) { below = lo; lo = u; }
            else if (hi == 0) hi = u;
        }
        if (lo > 0 && hi > 0) return cw[lo] + (cw[hi] - cw[lo]) * (double)(t - lo) / (double)(hi - lo);
        if (lo > 0 && below > 0) {
            const double slope = std::max(cw[1] * 0.04, (cw[lo] - cw[below]) / (double)(lo - below));
            return cw[lo] + slope * (double)(t - lo);
        }
        const double c1 = cn[1] >= 1 ? cw[1] : 7.5;
        if (lo > 0) return cw[lo] + c1 * cfg.rho0 * (double)(t - lo);
        if (hi > 0) return std::max(c1 * 0.5, cw[hi] - c1 * cfg.rho0 * (double)(hi - t));
        return c1 * (1.0 + cfg.rho0 * (t - 1));
    }
    void measured(int t, double ms) {
        t = std::max(1, std::min(MAX_T, t));
        if (seen[t] < (t == 1 ? 2 : 1)) { ++seen[t]; return; }  // the first window of a size (two for plain steps) runs cold: not a measurement
        const double alpha = (cn[t] == 0) ? 1.0 : ((tick - last[t] >= 96) ? 0.5 : 0.2);
        cw[t] = (1.0 - alpha) * cw[t] + alpha * ms;
        ++cn[t];
        last[t] = tick;
    }
    // E9: when acceptance is strong and wide windows are unmeasured, probe T=16 / T=24 / T=32 so best_k uses real silicon cost.
    int maybe_probe_wide(int k, int avail, int wcap, double q) const {
        if (wcap <= cfg.max_t || k <= 0 || avail <= k) return k;
        if (k >= cfg.max_t - 1 && avail >= 15 && wcap >= 16 && !fresh(16) && q >= 0.92) return 15;
        if (k >= 14 && avail >= 23 && wcap >= 24 && !fresh(24) && q >= 0.94) return 23;
        if (k >= 22 && avail >= 31 && wcap >= 32 && !fresh(32) && q >= 0.96) return 31;
        return k;
    }
    // best k for a chain with per-token acceptance q: expected tokens per ms
    static double best_k(const Spec2& s, double q, int avail, double extra_ms, int kmax, int& k_out) {
        double best = 0, E = 1.0, run = 1.0;
        k_out = 0;
        for (int k = 1; k <= std::min(avail, kmax); ++k) {
            run *= q;
            E += run;
            const double r = E / (s.cost(k + 1) + extra_ms);
            if (r > best) { best = r; k_out = k; }
        }
        return best;
    }
    // DFlash2 (src=3): the same rate search over the per-depth survival EMAs instead of a
    // single-q geometric run (the mask-conditioned block depths decay faster than geometric).
    double df2_best_k(int kmax, int budget, double extra_ms, int& k_out) const {
        const int km = std::max(0, std::min(kmax, budget - 1));
        double best = 0, E = 1.0;
        k_out = 0;
        for (int k = 1; k <= km && k < 16; ++k) {
            E += df2_surv[k];
            const double r = E / (cost(k + 1) + extra_ms);
            if (r > best) { best = r; k_out = k; }
        }
        return best;
    }

    struct Cand { int src = -1; std::vector<int> toks; int bin = 0; int match_len = 0; double rate = 0; };

    Cand cand_pred(double plain_rate) {
        Cand c;
        if (!cfg.use_pred || P.empty()) return c;
        if (pcur < 0) realign();
        if (pcur < 0 || pcur >= (int)P.size()) return c;
        const int wcap = effective_wide_t();
        const int avail = std::min(wcap - 1, (int)P.size() - pcur);
        const int b = pred_bin();
        const double q = bin_q(pb[b], b == 0 ? 0.6 : (b == 1 ? 0.85 : 0.95));
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, wcap - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
            k = maybe_probe_wide(k, avail, wcap, q);
            c.src = 0; c.bin = b; c.rate = r;
            c.toks.assign(P.begin() + pcur, P.begin() + pcur + k);
        }
        return c;
    }
    Cand cand_look(double plain_rate) {
        Cand c;
        if (!cfg.use_look) return c;
        look.sync_gen(H, H.size() >= 2 ? H.size() - 2 : 0);
        ++st.look_try;
        int L = 0;
        const int end = look.find(H, L);
        if (end < 0 || end + 1 >= (int)H.size()) return c;
        ++st.look_found;
        if (L < cfg.look_min) return c;
        ++st.look_minlen;
        st.look_Lsum += (uint64_t)L;
        const int wcap = effective_wide_t();
        const int avail = std::min(wcap - 1, (int)H.size() - 1 - end);
        const int b = look_bin(L);
        const double q = bin_q(lb[b], look_prior(b), 4.0);
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, wcap - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
            k = maybe_probe_wide(k, avail, wcap, q);
            c.src = 1; c.bin = b; c.match_len = L; c.rate = r;
            c.toks.assign(H.begin() + end + 1, H.begin() + end + 1 + k);
        }
        return c;
    }
};

// ---- the MTP chain (Fast Partial-MTP graph-captured depth 1..3) and its K/V-only catch-up ----
// K/V-only MTP cells for N (token, trunk hidden) pairs: split W_e+W_h -> u0 -> attn_norm -> wk, wv -> INT8 KV ring.
// When save_last_anchor=true, caches the last row's (u0, x_attn) into (u0_anchor, x_attn_anchor) so Pass 1 reuses it directly.
static void mtp_kv_only(Engine& e, const int* tok, const bf16* hidden, int N, bool save_last_anchor = false) {
    Engine::Mtp& m = e.mtp;
    Layer& l = m.l;
    Dsa& d = l.dsa;
    const int cap = std::max(1, m.scratch_rows);
    for (int off = 0; off < N; off += cap) {
        const int n = std::min(cap, N - off);
        e.embed_rows(tok + off, n);
        nc_rmsnorm_bf16(e.d_emb, m.norm_e, m.pe, n, H, EPS, e.st);
        nc_rmsnorm_bf16(hidden + (size_t)off * H, m.norm_h, m.ph, n, H, EPS, e.st);
        e.qlin(m.lin_e, m.pe, n, m.u0_e);
        e.qlin(m.lin_h, m.ph, n, m.u0);
        nc_add_bf16(m.u0, m.u0_e, m.u0, (int64_t)n * H, e.st);
        nc_rmsnorm_bf16(m.u0, l.attn_norm, e.d_normed, n, H, EPS, e.st);
        e.bf16_linear(e.d_normed, d.wk, e.d_dsa_k, n, ATT_HD, H);
        e.bf16_linear(e.d_normed, d.wv, e.d_dsa_v, n, ATT_HD, H);
        ncx::launch_mtp_kv_ring_append(e.d_dsa_k, e.d_dsa_v, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32,
                                       nullptr, m.mpos, n, m.W_mtp, e.st);
        m.mpos += n;
        m.mpos_lo = std::max(m.mpos_lo, m.mpos - m.W_mtp);
        m.ring_max_written = std::max(m.ring_max_written, m.mpos);
        if (save_last_anchor && (off + n == N)) {
            CK(cudaMemcpyAsync(m.u0_anchor, m.u0 + (size_t)(n - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            CK(cudaMemcpyAsync(m.x_attn_anchor, e.d_normed + (size_t)(n - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            m.anchor_ready = true;
        }
    }
    if (!save_last_anchor) m.anchor_ready = false;
}

// Tail-only batched prefill catch-up for chunk [o, o + T) of a prompt of length Pn.
// Skips prompt cells below max(0, (Pn - 1) - W_mtp) completely, and batches (h_prev + fin[0..T-2]) into mtp_kv_only(..., T).
// fin: the chunk's final hidden rows (e.d_final_h; e.d_fin for a chunk that went through a pipelined layer split).
static void mtp_prefill_chunk(Engine& e, const int* prompt, int o, int T, int Pn, bool& have_prev, const bf16* fin) {
    Engine::Mtp& m = e.mtp;
    const int first_cell = std::max(0, (Pn - 1) - m.W_mtp);
    const int c_beg = have_prev ? (o - 1) : o;
    const int c_end = o + T - 1;
    const int run_beg = std::max(c_beg, first_cell);
    const int run_end = std::min(c_end, Pn - 1);
    if (run_beg < run_end) {
        if (m.mpos < run_beg) {
            m.mpos = run_beg;
            m.mpos_lo = std::max(m.mpos_lo, run_beg);
        }
        if (have_prev && run_beg == o - 1) {
            // Batched catch-up: combine h_prev (cell o-1) + fin[0..N-2] (cells o..run_end-1) into one batched slice
            const int N = run_end - run_beg;  // == T when run_end == o + T - 1
            const int c0 = std::min(N, m.scratch_rows);
            CK(cudaMemcpyAsync(m.u1, m.h_prev, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            if (c0 > 1) CK(cudaMemcpyAsync(m.u1 + H, fin, (size_t)(c0 - 1) * H * 2, cudaMemcpyDeviceToDevice, e.st));
            mtp_kv_only(e, prompt + o, m.u1, c0);
            if (N > c0) mtp_kv_only(e, prompt + o + c0, fin + (size_t)(c0 - 1) * H, N - c0);
        } else {
            mtp_kv_only(e, prompt + run_beg + 1, fin + (size_t)(run_beg - o) * H, run_end - run_beg);
        }
    } else if (c_end > m.mpos) {
        m.mpos = c_end;
        m.mpos_lo = std::max(m.mpos_lo, c_end);
    }
    if (o + T - 1 >= first_cell - 1 || o + T == Pn) {
        CK(cudaMemcpyAsync(m.h_prev, fin + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
        have_prev = true;
    }
}

// Chained autoregressive Fast Partial-MTP drafting (depth 1..7) using CUDA Graphs, anchor reuse, and adaptive miss/cost gating.
// Commits Pass 1 cell (mpos advances by 1 if !anchor_ready); Depth 2..7 write tentative ring slots at mpos..mpos+5 without advancing mpos.
static void mtp_chain(Spec2& S, int y_cur, int rem, std::vector<int>& chain, std::vector<float>& probs) {
    Engine& e = S.e;
    Engine::Mtp& m = e.mtp;
    const int EOS = 2;
    chain.clear();
    probs.clear();

    const double t_chain0 = now_s();
    ncx::MtpProxyResult pr1;
    if (m.anchor_ready) {
        pr1 = e.mtp_draft_step(nullptr, m.mpos - 1, 1);
        m.anchor_ready = false;
    } else {
        const int p0 = m.mpos;
        pr1 = e.mtp_draft_step(&y_cur, p0, 0);
        m.mpos = p0 + 1;
    }
    chain.push_back(pr1.tok);
    probs.push_back(pr1.prob);

    const int max_d = std::max(1, std::min({e.acfg.mtp_max_depth, S.cfg.max_t - 1, rem - 1, 7}));
    const int b0 = Spec2::prob_bin(pr1.prob);
    double run_cur = S.mp_q(0, b0);
    double E_cur = 1.0 + run_cur;
    const double q_hi = S.best_chain_q();

    for (int d = 1; d < max_d; ++d) {
        if (chain.back() == EOS || probs.back() < m.dcut) break;
        // Exact renewal-reward gate: include already-spent draft time in both denominators so we don't
        // under-draft when marginal verify + step cost is small relative to total cycle time.
        const double spent_ms = 1e3 * (now_s() - t_chain0);
        const double r_cur = E_cur / (S.cost(d + 1) + spent_ms);
        const double r_next = (E_cur + run_cur * q_hi) / (S.cost(d + 2) + spent_ms + S.mtp_step_ms);
        const bool probe_sz = !S.fresh(d + 2) && (run_cur >= 0.45);
        if (r_next <= r_cur && !probe_sz) break;
        const double ts = now_s();
        const int prev_tok = chain.back();
        const ncx::MtpProxyResult pr = e.mtp_draft_step(&prev_tok, m.mpos + (d - 1), d + 1);
        const double step_dt = 1e3 * (now_s() - ts);
        if (step_dt < 10.0) S.mtp_step_ms = 0.8 * S.mtp_step_ms + 0.2 * step_dt;  // ignore one-time graph-capture spikes
        chain.push_back(pr.tok);
        probs.push_back(pr.prob);
        const int bd = Spec2::prob_bin(pr.prob);
        run_cur *= S.mp_q(d, bd);
        E_cur += run_cur;
    }
}

// One cycle: y_cur (committed, not yet fed) -> emitted tokens (>= 1; the last one is the new y_cur). Returns false when nothing could be done.
// `budget` = how many tokens may still be emitted. stop = an EOS was emitted.
static int spec2_cycle(Spec2& S, int y_cur, int budget, std::vector<int>& emitted, bool& stop,
                       const std::function<int(int)>& sampler = nullptr,
                       const std::function<void(int)>& prepare_sampler = nullptr) {
    Engine& e = S.e;
    Engine::Mtp& m = e.mtp;
    const int EOS = 2;
    emitted.clear();
    stop = false;
    const bool df2_mode = e.df2 && e.df2_enabled;
    const bool have_mtp = m.loaded && S.cfg.use_mtp && !df2_mode;
    const double c1 = S.cn[1] ? S.cw[1] : 7.5;
    const double plain_rate = 1.0 / c1;
    ++S.st.cycles;
    ++S.tick;
    const double td0 = now_s();
    Spec2::Cand c_pred, c_look;
    const bool calibrating = S.cn[1] < 4 && S.st.cycles <= 8;  // the first cycles run plain: they measure the cost of a step
    const bool can_draft = !calibrating && budget > 1 && S.cfg.max_t > 1;
    if (!df2_mode && can_draft) c_pred = S.cand_pred(plain_rate);
    if (!df2_mode && can_draft && c_pred.src < 0) c_look = S.cand_look(plain_rate);
    std::vector<int> chain;
    int src = -1, bin = 0;
    S.last_mtp_len = 0;
    bool mtp_cell_done = false;
    // Only bypass MTP launch for lookup when lookup has a strong, multi-token match (or MTP is unavailable);
    // otherwise evaluate MTP and pick whichever source delivers higher expected tokens/ms.
    const bool look_strong = (c_look.src >= 0) &&
                             (!have_mtp || (c_look.match_len >= 6 && (int)c_look.toks.size() >= 3 && c_look.rate >= plain_rate * 1.45)
                                        || (c_look.match_len >= 8 && (int)c_look.toks.size() >= 4));
    if (df2_mode && can_draft) {
        const int max_k = std::min({e.df2->max_drafts(), budget - 1, S.cfg.max_t - 1});
        // The block draft is not free: gate it on the projected rate like MTP (a plain step is
        // the alternative) and re-probe on the same cadence while the gate stays closed.
        int proj_k = 0;
        const double proj = max_k > 0 ? S.df2_best_k(max_k, budget, S.df2_draft_ms, proj_k) : 0.0;
        if (max_k > 0 && (proj >= plain_rate || ++S.df2_gate_probe >= S.cfg.mtp_probe_every)) {
            S.df2_gate_probe = 0;
            // The deep probe is decided before the draft so the (vocab-wide) head, top-k and
            // selector only cover the rows the window picker can reach; probe cycles run full.
            const bool probe_due = S.df2_deep_probe >= 16;
            if (probe_due) S.df2_deep_probe = 0;
            const int head_rows = probe_due ? max_k : std::max(1, std::min(proj_k + 1, max_k));
            int32_t drafts[15] = {};
            float probs[15] = {};
            std::string err;
            const double td = now_s();
            if (!e.df2->draft_block_only(e.pos, y_cur, drafts, probs, err, head_rows)) {
                std::fprintf(stderr, "ncx df2: draft failed: %s\n", err.c_str());
                std::exit(2);
            }
            const double ddt = 1e3 * (now_s() - td);
            if (ddt < 15.0) S.df2_draft_ms = 0.8 * S.df2_draft_ms + 0.2 * ddt;  // ignore one-time spikes, like mtp_draft_ms
            for (int i = 0; i < max_k; ++i) {
                if (drafts[i] < 0 || drafts[i] >= VOCAB || !std::isfinite(probs[i]) || probs[i] <= 0) break;
                chain.push_back(drafts[i]);
                if (drafts[i] == EOS) break;
            }
            if (chain.empty()) {
                std::fprintf(stderr, "ncx df2: draft produced no valid candidates\n");
                std::exit(2);
            }
            // The draft is spent: verify the window the measured survival EMAs justify instead
            // of always paying for the full chain.  k = 0 (the anchor row alone) stands when
            // even the first draft's survival cannot cover a two-row window.
            int k_pick = 0;
            if (probe_due) {
                k_pick = (int)chain.size();  // the periodic full-chain verify keeps the deep survival EMAs honest
            } else {
                double r_pick = 1.0 / S.cost(1);
                int k_win = 0;
                const double r_win = S.df2_best_k((int)chain.size(), budget, 0.0, k_win);
                if (r_win > r_pick) k_pick = k_win;
            }
            chain.resize((size_t)k_pick);
            src = 3;
        }
    } else if (c_pred.src >= 0) {
        chain = c_pred.toks;
        src = c_pred.src;
        bin = c_pred.bin;
    } else if (look_strong) {
        chain = c_look.toks;
        src = c_look.src;
        bin = c_look.bin;
    } else if (have_mtp && can_draft) {
        ++S.since_mtp;
        if (S.mtp_rate_ratio >= S.cfg.mtp_gate || S.since_mtp >= S.cfg.mtp_probe_every) {
            S.since_mtp = 0;
            std::vector<int> ch;
            std::vector<float> pr;
            const double t0 = now_s();
            mtp_chain(S, y_cur, budget, ch, pr);
            const double dt = 1e3 * (now_s() - t0);
            if (dt < 15.0) S.mtp_draft_ms = 0.8 * S.mtp_draft_ms + 0.2 * dt;  // ignore one-time graph-capture spikes
            mtp_cell_done = true;
            const int mtp_len = (int)ch.size();
            // Free suffix tail extension: if the MTP chain is confident and re-enters prompt/history text,
            // extend it up to max_t - 1 with SuffixDrafter tokens at zero GPU draft cost!
            if (S.cfg.use_look && mtp_len >= 2 && mtp_len < std::min(S.cfg.max_t - 1, budget - 1) && ch.back() != EOS) {
                double joint = 1.0;
                for (int i = 0; i < mtp_len; ++i) joint *= S.mp_q(i, Spec2::prob_bin(pr[(size_t)i]));
                if (joint >= 0.45) {
                    int ext[8];
                    int ext_L = 0;
                    const int room = std::min(S.cfg.max_t - 1, budget - 1) - mtp_len;
                    const int ext_n = S.look.propose_after(S.H, ch.data(), mtp_len, room, ext, ext_L);
                    if (ext_n > 0 && ext_L >= 5) {
                        const float q_ext = (float)Spec2::bin_q(S.lb[Spec2::look_bin(ext_L)], Spec2::look_prior(Spec2::look_bin(ext_L)), 4.0);
                        for (int j = 0; j < ext_n; ++j) {
                            ch.push_back(ext[j]);
                            pr.push_back(q_ext);
                        }
                    }
                }
            }
            // Pick k_best maximizing total cycle rate E / (cost(k + 1) + dt) including already-spent draft time dt.
            const double plain_with_dt = 1.0 / (c1 + dt);
            double E = 1.0, run = 1.0, best = 0;
            int k_best = 0;
            for (int k = 1; k <= (int)ch.size() && k <= S.cfg.max_t - 1; ++k) {
                const int idx = k - 1;
                double qk = 0.0;
                if (idx < mtp_len) {
                    const int b = Spec2::prob_bin(pr[(size_t)idx]);
                    S.last_b[idx] = b;
                    qk = S.mp_q(idx, b);
                } else {
                    qk = (double)pr[(size_t)idx];
                }
                run *= qk;
                E += run;
                const double r = E / (S.cost(k + 1) + dt);
                if (r > best) { best = r; k_best = k; }
            }
            // Probe unmeasured window size k_best + 1 if joint survival is strong so T5/T6/T7 get measured
            if (k_best > 0 && k_best < (int)ch.size() && k_best < S.cfg.max_t - 1 && !S.fresh(k_best + 2)) {
                double jprob = 1.0;
                for (int i = 0; i <= k_best; ++i) {
                    jprob *= (i < mtp_len) ? S.mp_q(i, S.last_b[i]) : (double)pr[(size_t)i];
                }
                if (jprob >= 0.55) ++k_best;
            }
            if (c_look.src >= 0 && c_look.rate > best && c_look.rate > plain_rate * (1.0 + S.cfg.margin)) {
                chain = c_look.toks;
                src = c_look.src;
                bin = c_look.bin;
            } else if (k_best > 0 && best > plain_with_dt) {
                chain.assign(ch.begin(), ch.begin() + k_best);
                src = 2;
                S.last_mtp_len = std::min(k_best, mtp_len);
            } else {
                const double ratio = c1 / (c1 + dt);
                S.mtp_rate_ratio = 0.9 * S.mtp_rate_ratio + 0.1 * ratio;
            }
        }
    } else if (c_look.src >= 0) {
        chain = c_look.toks;
        src = c_look.src;
        bin = c_look.bin;
    }
    if (have_mtp && !mtp_cell_done) {  // keep the MTP cache in step even when no MTP draft is made this cycle (K/V only)
        if (m.anchor_ready) {
            m.anchor_ready = false;  // anchor KV for (y_cur, h_prev) was already appended in the previous batched catch-up!
        } else {
            mtp_kv_only(e, &y_cur, m.h_prev, 1, false);
        }
    }
    S.st.t_draft += now_s() - td0;
    if ((int)chain.size() > budget - 1) chain.resize((size_t)std::max(0, budget - 1));  // no draft past the last token we may emit
    const int K = (int)chain.size();
    if (K + 1 > 8) {
        ++S.st.wide_cycles;
        if (K + 1 > S.st.wide_max_t_used) S.st.wide_max_t_used = K + 1;
    }
    // verify window [y_cur, chain...]
    const double tv0 = now_s();
    const int pos0 = e.pos;
    std::vector<int> vt((size_t)K + 1);
    vt[0] = y_cur;
    for (int i = 0; i < K; ++i) vt[(size_t)i + 1] = chain[(size_t)i];
    int am[Spec2::MAX_T];
    int n_acc = 0;
    if (K == 0) {
        // Same deferral as the K > 0 window: the explicit committed-row ingest below covers this
        // cycle, so every spec2 forward runs with ingestion deferred (and the same fast paths).
        const bool saved_ing = e.df2_ingest_forward;
        e.df2_ingest_forward = false;
        e.forward(vt.data(), 1);
        e.df2_ingest_forward = saved_ing;
        if (sampler) {
            e.logits(0, 1);
            if (prepare_sampler) prepare_sampler(1);
            am[0] = sampler(0);
        } else {
            e.logits_argmax(0, 1, am);
        }
    } else {
        const bool saved_df2_ingest = e.df2_ingest_forward;
        e.df2_ingest_forward = false;
        e.record_hist = true;
        e.forward(vt.data(), K + 1);
        e.record_hist = false;
        e.df2_ingest_forward = saved_df2_ingest;
        if (sampler) {
            const int lchunk = std::max(1, std::min(e.logit_rows, 8));
            bool matched = true;
            // Target Direct Sample Match: evaluate one target sample per verified row in sequence and stop at the
            // first mismatch or EOS so RNG consumption and emitted tokens match plain decode identically.
            // E9: chunk into <= 8-row slices so wide windows (K+1 > 8) need 0 extra d_logits VRAM and skip unused tail rows on mismatch.
            for (int r0 = 0; r0 <= K && matched; r0 += lchunk) {
                const int mrows = std::min(lchunk, (K + 1) - r0);
                e.logits(r0, mrows);
                if (prepare_sampler) prepare_sampler(mrows);
                for (int i = 0; i < mrows; ++i) {
                    const int r = r0 + i;
                    am[r] = sampler(i);
                    if (r < K && am[r] == chain[(size_t)r] && chain[(size_t)r] != EOS) {
                        ++n_acc;
                    } else {
                        matched = false;
                        break;
                    }
                }
            }
        } else {
            e.logits_argmax(0, K + 1, am);
            while (n_acc < K && am[n_acc] == chain[(size_t)n_acc]) ++n_acc;
            // an accepted draft that is an EOS ends the answer there; and no more than the budget may be committed: roll the state back to that row, so the engine state
            // (position, recurrent state) is exactly what a plain run has at the end (the EOS is never fed). The bonus is am[n_acc] == that draft.
            for (int j = 0; j < n_acc; ++j) if (chain[(size_t)j] == EOS) { n_acc = j; break; }
        }
    }
    n_acc = ncx::df2::host::clamp_accepted_drafts(n_acc, K, budget);
    const int commit_rows = ncx::df2::host::committed_rows(n_acc);  // y_cur + accepted drafts; never the bonus
    if (K > 0) ncx::launch_gdp_commit(m.d_gdp_commit, m.n_gdp_commit, commit_rows, e.gdp_heads(), -1e30f, e.st);
    if (K > 0 && e.nxt) e.split_commit(commit_rows, pos0 + commit_rows);
    if (K > 0 && e.tp_peer) e.tp_commit(commit_rows, pos0 + commit_rows);
    e.pos = pos0 + commit_rows;  // roll back rejected rows and the unfed bonus
    if (df2_mode) {
        // Calibration/plain cycles (K == 0) still commit y_cur to the target,
        // so the drafter's tap ring must advance by commit_rows too.
        std::string df2_err;
        if (!ncx_df2_ingest_forward(e, pos0, commit_rows, df2_err)) {
            std::fprintf(stderr, "ncx df2: committed-row ingestion failed: %s\n", df2_err.c_str());
            std::exit(2);
        }
    }
    const double ms = 1e3 * (now_s() - tv0);
    S.st.t_verify += now_s() - tv0;
    S.measured(K + 1, ms);
    // emit: accepted drafts, then the bonus
    for (int j = 0; j < n_acc && !stop; ++j) {
        if ((int)emitted.size() >= budget) { stop = true; break; }
        emitted.push_back(chain[(size_t)j]);
        if (chain[(size_t)j] == EOS) stop = true;
    }
    if (!stop && (int)emitted.size() < budget) {
        emitted.push_back(am[n_acc]);
        if (am[n_acc] == EOS) stop = true;
    }
    // accounting + estimates
    S.st.emitted += emitted.size();
    if (K == 0) ++S.st.plain;
    else {
        ++S.st.used[src];
        S.st.drafted[src] += (uint64_t)K;
        S.st.accepted[src] += (uint64_t)n_acc;
        // per-token acceptance bins (decay old counts a little so the estimates follow the text)
        auto upd = [&](Spec2::Bin& b) { b.acc = 0.98 * b.acc + n_acc; b.dr = 0.98 * b.dr + std::min(K, n_acc + 1); };
        if (src == 0) upd(S.pb[bin]);
        else if (src == 1) upd(S.lb[bin]);
        else if (src == 2) {
            for (int k = 0; k < S.last_mtp_len; ++k) {
                if (k > n_acc) break;
                Spec2::Bin& b = S.mp[k == 0 ? 0 : 1][S.last_b[k]];
                b.acc = 0.98 * b.acc + (k < n_acc ? 1 : 0);
                b.dr = 0.98 * b.dr + 1;
            }
            // MTP cycle rate against plain (draft time included)
            const double cyc_ms = ms + S.mtp_draft_ms;
            const double ratio = ((double)emitted.size() / cyc_ms) / plain_rate;
            S.mtp_rate_ratio = 0.9 * S.mtp_rate_ratio + 0.1 * ratio;
        } else if (src == 3) {
            // DFlash2 uses the source counters above, not the MTP calibration bins; the
            // per-depth survival EMAs feed the window choice, the head-row budget and the draft gate.
            for (int k = 1; k <= K && k < 16; ++k)
                S.df2_surv[k] = 0.97 * S.df2_surv[k] + (n_acc >= k ? 1.0 : 0.0);
            ++S.df2_deep_probe;  // the probe clock: one tick per drafted cycle
        }
    }
    // the next position: history, cursors, SuffixDrafter + MTP dynamic context arena + catch-up
    for (int t : emitted) { S.H.push_back(t); S.note_token(t, false); S.look.note_committed(S.H, t); }
    if (have_mtp && !emitted.empty()) e.mtp_note_tokens(emitted.data(), (int)emitted.size());
    if (S.pcur < 0) S.realign();
    // feed back: the trunk consumed y_cur + n_acc drafts; the hidden of the last consumed row is the next h_prev.
    // When n_acc > 0 and decoding continues, batch [chain[0..n_acc-1], bonus] into ONE mtp_kv_only call with save_last_anchor=true
    // so Pass 1 of the next cycle reuses (u0_anchor, x_attn_anchor) via g_reuse with zero redundant W_e/W_h/wk/wv work!
    if (have_mtp) {
        CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)n_acc * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
        if (n_acc > 0 && !stop && (int)emitted.size() < budget) {
            int kt[Spec2::MAX_T];
            for (int j = 0; j < n_acc; ++j) kt[j] = chain[(size_t)j];
            kt[n_acc] = am[n_acc];
            mtp_kv_only(e, kt, e.d_final_h, n_acc + 1, /*save_last_anchor=*/true);
        } else {
            if (n_acc > 0) mtp_kv_only(e, chain.data(), e.d_final_h, n_acc, /*save_last_anchor=*/false);
            m.anchor_ready = false;
        }
    }
    return (int)emitted.size();
}
