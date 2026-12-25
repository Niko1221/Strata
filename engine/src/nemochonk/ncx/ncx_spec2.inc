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
        if (!g.ver_fused) g.ver_fused = e.dalloc<bf16>((size_t)HIST_SLOTS * GDP_FUSED, &e.bytes_state);
        cdesc.push_back({g.ver_fused, g.q_conv, g.k_conv, g.v_conv, g.conv_w, g.A_log, g.dt_bias, g.ssm});
    }
    m.n_gdp_commit = (int)cdesc.size();
    m.d_gdp_commit = e.dalloc<ncx::GdpCommitDesc>(cdesc.size());
    CK(cudaMemcpy(m.d_gdp_commit, cdesc.data(), cdesc.size() * sizeof(ncx::GdpCommitDesc), cudaMemcpyHostToDevice));
    if (!e.d_amax_id) { e.d_amax_id = e.dalloc<int32_t>(8); e.d_amax_val = e.dalloc<float>(8); }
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
    int max_t = 8;               // largest verify window (rows)
    int look_min = 3;            // shortest history match worth a draft
    double margin = 0.03;        // a draft must beat a plain step by this much
    double rho0 = 0.29;          // prior: one more window row costs this fraction of a plain step (measured: Compact on a 5090)
    int mtp_probe_every = 24;    // while MTP loses, try it again this often
    double mtp_gate = 1.0;       // an MTP cycle is tried every cycle while its measured rate ratio vs plain is >= this (0 = always); NCX_SPEC_MTPGATE
    double mtp_margin = 0.015;   // MTP draft must beat a plain step by this much; NCX_SPEC_MTPMARGIN
};

struct Spec2 {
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
    double cw[9] = {0};
    int cn[9] = {0};
    char seen[9] = {0};
    int64_t last[9] = {0}, tick = 0;
    double mtp_draft_ms = 0.25;
    double mtp_step_ms = 0.20;
    // acceptance estimates: per source and bin = (accepted + prior*n0) / (drafted + n0)
    static constexpr int P_BINS = 8;
    struct Bin { double acc = 0, dr = 0; };
    Bin pb[3], lb[4], mp[2][P_BINS];  // mp[0=depth0, 1=chained][prob_bin 0..7]: fine-grained confidence calibration
    int last_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int last_mtp_len = 0;
    int last_top4[8][4] = {};
    float last_top4p[8][4] = {};
    uint64_t diag_dr[8] = {}, diag_acc[8] = {}, diag_top2[8] = {}, diag_top4[8] = {}, diag_oov[8] = {};
    double mtp_rate_ratio = 1.0;  // EMA of (MTP cycle tokens per ms) / (plain tokens per ms)
    int since_mtp = 0;
    struct Stats {
        uint64_t cycles = 0, emitted = 0;
        uint64_t used[3] = {0, 0, 0}, drafted[3] = {0, 0, 0}, accepted[3] = {0, 0, 0};
        uint64_t plain = 0, look_try = 0, look_found = 0, look_minlen = 0, look_Lsum = 0;
        double t_draft = 0, t_verify = 0;
    } st;

    explicit Spec2(Engine& eng) : e(eng) {
        cfg.mtp_gate = e.acfg.spec_gate;  // per-class policy (ncx_arch.hpp); the env overrides below win
        cfg.rho0 = e.acfg.spec_rho0;
        cfg.max_t = e.acfg.spec_max_t;
        if (const char* v = std::getenv("NCX_SPEC_MTPGATE")) cfg.mtp_gate = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_MTPMARGIN")) cfg.mtp_margin = std::atof(v);
        if (const char* v = std::getenv("NCX_SPEC_PROBE")) cfg.mtp_probe_every = std::max(1, std::atoi(v));
        if (const char* v = std::getenv("NCX_SPEC_MARGIN")) cfg.margin = std::atof(v);
    }

    static uint64_t pkey(const int* p) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 3; ++i) h = SuffixDrafter::mix(h ^ (uint32_t)p[i]) + (uint64_t)i;
        return h;
    }
    void set_prediction(const std::vector<int>& pred) {
        P = pred;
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
    bool fresh(int t) const { return t >= 1 && t <= 8 && cn[t] >= 2 && (tick - last[t]) < 96; }

    // cost of a verify window of t rows (ms): piecewise linear interpolation/extrapolation from adjacent fresh measurements
    double cost(int t) const {
        t = std::max(1, std::min(8, t));
        if (fresh(t)) return cw[t];
        int lo = 0, hi = 0, below = 0;
        for (int u = 1; u <= 8; ++u) {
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
        t = std::max(1, std::min(8, t));
        if (seen[t] < (t == 1 ? 2 : 1)) { ++seen[t]; return; }  // the first window of a size (two for plain steps) runs cold: not a measurement
        const double alpha = (cn[t] == 0) ? 1.0 : ((tick - last[t] >= 96) ? 0.5 : 0.2);
        cw[t] = (1.0 - alpha) * cw[t] + alpha * ms;
        ++cn[t];
        last[t] = tick;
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

    struct Cand { int src = -1; std::vector<int> toks; int bin = 0; int match_len = 0; double rate = 0; };

    Cand cand_pred(double plain_rate) {
        Cand c;
        if (!cfg.use_pred || P.empty()) return c;
        if (pcur < 0) realign();
        if (pcur < 0 || pcur >= (int)P.size()) return c;
        const int avail = std::min(cfg.max_t - 1, (int)P.size() - pcur);
        const int b = pred_bin();
        const double q = bin_q(pb[b], b == 0 ? 0.6 : (b == 1 ? 0.85 : 0.95));
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, cfg.max_t - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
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
        const int avail = std::min(cfg.max_t - 1, (int)H.size() - 1 - end);
        const int b = look_bin(L);
        const double q = bin_q(lb[b], look_prior(b), 4.0);
        int k = 0;
        const double r = best_k(*this, q, avail, 0.0, cfg.max_t - 1, k);
        if (k > 0 && r > plain_rate * (1.0 + cfg.margin)) {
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
// Skips prompt cells below max(0, (Pn - 1) - W_mtp) completely, and batches (h_prev + d_final_h[0..T-2]) into mtp_kv_only(..., T).
static void mtp_prefill_chunk(Engine& e, const int* prompt, int o, int T, int Pn, bool& have_prev) {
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
            // Batched catch-up: combine h_prev (cell o-1) + d_final_h[0..N-2] (cells o..run_end-1) into one batched slice
            const int N = run_end - run_beg;  // == T when run_end == o + T - 1
            const int c0 = std::min(N, m.scratch_rows);
            CK(cudaMemcpyAsync(m.u1, m.h_prev, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            if (c0 > 1) CK(cudaMemcpyAsync(m.u1 + H, e.d_final_h, (size_t)(c0 - 1) * H * 2, cudaMemcpyDeviceToDevice, e.st));
            mtp_kv_only(e, prompt + o, m.u1, c0);
            if (N > c0) mtp_kv_only(e, prompt + o + c0, e.d_final_h + (size_t)(c0 - 1) * H, N - c0);
        } else {
            mtp_kv_only(e, prompt + run_beg + 1, e.d_final_h + (size_t)(run_beg - o) * H, run_end - run_beg);
        }
    } else if (c_end > m.mpos) {
        m.mpos = c_end;
        m.mpos_lo = std::max(m.mpos_lo, c_end);
    }
    if (o + T - 1 >= first_cell - 1 || o + T == Pn) {
        CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)(T - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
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
    for (int j = 0; j < 4; ++j) { S.last_top4[0][j] = pr1.top_tok[j]; S.last_top4p[0][j] = pr1.top_prob[j]; }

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
        if (d < 8) for (int j = 0; j < 4; ++j) { S.last_top4[d][j] = pr.top_tok[j]; S.last_top4p[d][j] = pr.top_prob[j]; }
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
    const bool have_mtp = m.loaded && S.cfg.use_mtp;
    const double c1 = S.cn[1] ? S.cw[1] : 7.5;
    const double plain_rate = 1.0 / c1;
    ++S.st.cycles;
    ++S.tick;
    const double td0 = now_s();
    Spec2::Cand c_pred, c_look;
    const bool calibrating = S.cn[1] < 4 && S.st.cycles <= 8;  // the first cycles run plain: they measure the cost of a step
    const bool can_draft = !calibrating && budget > 1 && S.cfg.max_t > 1;
    if (can_draft) c_pred = S.cand_pred(plain_rate);
    if (can_draft && c_pred.src < 0) c_look = S.cand_look(plain_rate);
    std::vector<int> chain;
    int src = -1, bin = 0;
    S.last_mtp_len = 0;
    bool mtp_cell_done = false;
    // Only bypass MTP launch for lookup when lookup has a strong, multi-token match (or MTP is unavailable);
    // otherwise evaluate MTP and pick whichever source delivers higher expected tokens/ms.
    const bool look_strong = (c_look.src >= 0) &&
                             (!have_mtp || (c_look.match_len >= 6 && (int)c_look.toks.size() >= 3 && c_look.rate >= plain_rate * 1.45)
                                        || (c_look.match_len >= 8 && (int)c_look.toks.size() >= 4));
    if (c_pred.src >= 0) {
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
                if (joint >= 0.30) {
                    int ext[8];
                    int ext_L = 0;
                    const int room = std::min(S.cfg.max_t - 1, budget - 1) - mtp_len;
                    const int ext_n = S.look.propose_after(S.H, ch.data(), mtp_len, room, ext, ext_L);
                    if (ext_n > 0 && ext_L >= 4) {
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
    const int K_prim = (int)chain.size();
    // Optional lossless speculative tree verification (NCX_SPEC_TREE=1): append free top-2/top-3 d0 siblings from MtpProxyResult!
    static const int tree_mode = std::getenv("NCX_SPEC_TREE") ? std::atoi(std::getenv("NCX_SPEC_TREE")) : 0;
    const bool use_tree = (tree_mode > 0) && (src == 2) && (sampler == nullptr) && (K_prim > 0) && (e.pos + 8 <= DSA_TOPK) && !e.sm120_kv_planar && !e.kv_stream_on;
    std::vector<int> vt;
    vt.push_back(y_cur);
    for (int i = 0; i < K_prim; ++i) vt.push_back(chain[(size_t)i]);
    uint64_t tree_parent_v = 0, tree_anc_v = 0;
    int sib_par[8] = {};
    int n_sibs = 0;
    if (use_tree) {
        // Exact renewal-reward gate for free d0 (parent=0) and d1 (parent=1) siblings from MtpProxyResult!
        double E_tree = 1.0, run_t = 1.0;
        for (int k = 0; k < K_prim; ++k) {
            run_t *= S.mp_q(k, S.last_b[k]);
            E_tree += run_t;
        }
        const double p_d0 = S.mp_q(0, S.last_b[0]);
        struct SibCand { int par; int tok; double gain; };
        SibCand scands[6];
        int nsc = 0;
        for (int s = 1; s <= 3; ++s) {
            const int stok = S.last_top4[0][s];
            const float sp = S.last_top4p[0][s];
            if (stok >= 0 && stok != EOS && stok != chain[0] && sp >= 0.08f) scands[nsc++] = {0, stok, (double)sp};
        }
        if (K_prim >= 2 && S.last_mtp_len >= 2) {
            for (int s = 1; s <= 2; ++s) {
                const int stok = S.last_top4[1][s];
                const float sp = S.last_top4p[1][s];
                const double g1 = p_d0 * (double)sp;
                if (stok >= 0 && stok != EOS && stok != chain[1] && g1 >= 0.08) scands[nsc++] = {1, stok, g1};
            }
        }
        std::sort(scands, scands + nsc, [](const SibCand& a, const SibCand& b) { return a.gain > b.gain; });
        const double d_ms = S.mtp_draft_ms;
        const int max_sibs = std::min(tree_mode, std::min(3, S.cfg.max_t - (K_prim + 1)));
        for (int i = 0; i < nsc && n_sibs < max_sibs; ++i) {
            bool dup = false;
            for (int u = 0; u < n_sibs; ++u) if (sib_par[u] == scands[i].par && vt[(size_t)(K_prim + 1 + u)] == scands[i].tok) dup = true;
            if (dup) continue;
            const int T_cur = (int)vt.size();
            const double r_cur = E_tree / (S.cost(T_cur) + d_ms);
            const double r_add = (E_tree + scands[i].gain) / (S.cost(T_cur + 1) + d_ms);
            if (r_add <= r_cur) break;
            E_tree += scands[i].gain;
            sib_par[n_sibs] = scands[i].par;
            vt.push_back(scands[i].tok);
            ++n_sibs;
        }
        if (n_sibs > 0) {
            const int T_tot = (int)vt.size();
            tree_parent_v = 0xFFull;
            tree_anc_v = 0x01ull;
            uint8_t anc_arr[8] = {0x01u};
            for (int t = 1; t < T_tot; ++t) {
                const int par = (t <= K_prim) ? (t - 1) : sib_par[t - (K_prim + 1)];
                tree_parent_v |= ((uint64_t)(uint8_t)par << (8 * t));
                anc_arr[t] = (uint8_t)(anc_arr[par] | (1u << t));
                tree_anc_v |= ((uint64_t)anc_arr[t] << (8 * t));
            }
        }
    }
    const int T_win = (int)vt.size();
    const int K = T_win - 1;
    // verify window [y_cur, chain..., sibs...]
    const double tv0 = now_s();
    const int pos0 = e.pos;
    int am[8];
    int path[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    int n_acc = 0;
    int bonus_tok = 0;
    bool sib_hit = false;
    std::vector<int> acc_toks;
    if (K == 0) {
        e.forward(vt.data(), 1);
        e.logits(0, 1);
        if (sampler) {
            if (prepare_sampler) prepare_sampler(1);
            am[0] = sampler(0);
        } else {
            am[0] = e.argmax_row0();
        }
        bonus_tok = am[0];
    } else {
        e.record_hist = true;
        e.tree_parent = tree_parent_v;
        e.tree_anc = tree_anc_v;
        e.forward(vt.data(), T_win);
        e.tree_parent = 0;
        e.tree_anc = 0;
        e.record_hist = false;
        e.logits(0, T_win);
        if (sampler) {
            // P20: batch-filter all K+1 verify rows on GPU in ONE pass + ONE sync (zero RNG change), then sample sequentially.
            if (prepare_sampler) prepare_sampler(T_win);
            for (int r = 0; r <= K_prim; ++r) {
                am[r] = sampler(r);
                if (r < K_prim && am[r] == chain[(size_t)r] && chain[(size_t)r] != EOS) {
                    ++n_acc;
                    acc_toks.push_back(chain[(size_t)r]);
                } else {
                    bonus_tok = am[r];
                    break;
                }
            }
        } else {
            e.argmax_rows(T_win, am);
            if (am[0] == vt[1]) {
                while (n_acc < K_prim && am[n_acc] == vt[(size_t)n_acc + 1]) {
                    if (vt[(size_t)n_acc + 1] == EOS) break;
                    path[n_acc + 1] = n_acc + 1;
                    acc_toks.push_back(vt[(size_t)n_acc + 1]);
                    ++n_acc;
                }
                bonus_tok = am[n_acc];
                // If primary matched d0 (n_acc == 1) and missed d1, check if any parent=1 sibling matched am[1]!
                if (n_acc == 1 && n_sibs > 0) {
                    for (int b = K_prim + 1; b < T_win; ++b) {
                        if (sib_par[b - (K_prim + 1)] == 1 && am[1] == vt[(size_t)b]) {
                            if (vt[(size_t)b] != EOS) {
                                path[2] = b;
                                acc_toks.push_back(vt[(size_t)b]);
                                n_acc = 2;
                                bonus_tok = am[b];
                                sib_hit = true;
                            }
                            break;
                        }
                    }
                }
            } else {
                bonus_tok = am[0];
                for (int b = K_prim + 1; b < T_win; ++b) {
                    if (sib_par[b - (K_prim + 1)] == 0 && am[0] == vt[(size_t)b]) {
                        if (vt[(size_t)b] != EOS) {
                            path[1] = b;
                            acc_toks.push_back(vt[(size_t)b]);
                            n_acc = 1;
                            bonus_tok = am[b];
                            sib_hit = true;
                        }
                        break;
                    }
                }
            }
        }
    }
    if (n_acc > budget - 1) {
        n_acc = std::max(0, budget - 1);
        acc_toks.resize((size_t)n_acc);
    }
    if (K > 0) {
        uint64_t path_pack = 0;
        if (sib_hit) {
            for (int j = 0; j <= n_acc; ++j) path_pack |= ((uint64_t)(uint8_t)path[j] << (8 * j));
        }
        ncx::launch_gdp_commit(m.d_gdp_commit, m.n_gdp_commit, n_acc + 1, GDP_HEADS, -1e30f, e.st, path_pack);
        if (sib_hit) e.compact_tree_kv(path, n_acc + 1, pos0);
    }
    e.pos = pos0 + n_acc + 1;  // the window advanced pos by T_win: back to "after y_cur + the accepted drafts"
    const double ms = 1e3 * (now_s() - tv0);
    S.st.t_verify += now_s() - tv0;
    S.measured(T_win, ms);
    // emit: accepted drafts, then the bonus
    for (int j = 0; j < n_acc && !stop; ++j) {
        if ((int)emitted.size() >= budget) { stop = true; break; }
        emitted.push_back(acc_toks[(size_t)j]);
        if (acc_toks[(size_t)j] == EOS) stop = true;
    }
    if (!stop && (int)emitted.size() < budget) {
        emitted.push_back(bonus_tok);
        if (bonus_tok == EOS) stop = true;
    }
    // accounting + estimates
    S.st.emitted += emitted.size();
    if (K == 0) ++S.st.plain;
    else {
        ++S.st.used[src];
        S.st.drafted[src] += (uint64_t)K;
        S.st.accepted[src] += (uint64_t)n_acc;
        // per-token acceptance bins (decay old counts a little so the estimates follow the text)
        auto upd = [&](Spec2::Bin& b) { b.acc = 0.98 * b.acc + n_acc; b.dr = 0.98 * b.dr + std::min(K_prim, n_acc + 1); };
        if (src == 0) upd(S.pb[bin]);
        else if (src == 1) upd(S.lb[bin]);
        else {
            const int prim_acc = (sib_hit && path[1] != 1) ? 0 : ((sib_hit && n_acc >= 2 && path[2] != 2) ? 1 : n_acc);
            for (int k = 0; k < S.last_mtp_len; ++k) {
                if (k > prim_acc) break;
                Spec2::Bin& b = S.mp[k == 0 ? 0 : 1][S.last_b[k]];
                b.acc = 0.98 * b.acc + (k < prim_acc ? 1 : 0);
                b.dr = 0.98 * b.dr + 1;
                ++S.diag_dr[k];
                if (k < prim_acc) {
                    ++S.diag_acc[k]; ++S.diag_top2[k]; ++S.diag_top4[k];
                } else {
                    const int tgt = am[k];
                    if (tgt == S.last_top4[k][1]) { ++S.diag_top2[k]; ++S.diag_top4[k]; }
                    else if (tgt == S.last_top4[k][2] || tgt == S.last_top4[k][3]) { ++S.diag_top4[k]; }
                    if (tgt >= 0 && tgt < (int)e.mtp.in_sub.size() && e.mtp.in_sub[(size_t)tgt] == 0) ++S.diag_oov[k];
                }
            }
            // MTP cycle rate against plain (draft time included)
            const double cyc_ms = ms + S.mtp_draft_ms;
            const double ratio = ((double)emitted.size() / cyc_ms) / plain_rate;
            S.mtp_rate_ratio = 0.9 * S.mtp_rate_ratio + 0.1 * ratio;
        }
    }
    // the next position: history, cursors, SuffixDrafter + MTP dynamic context arena + catch-up
    for (int t : emitted) { S.H.push_back(t); S.note_token(t, false); S.look.note_committed(S.H, t); }
    if (have_mtp && !emitted.empty()) e.mtp_note_tokens(emitted.data(), (int)emitted.size());
    if (S.pcur < 0) S.realign();
    // feed back: the trunk consumed y_cur + n_acc drafts; the hidden of the last consumed row is the next h_prev.
    if (have_mtp) {
        CK(cudaMemcpyAsync(m.h_prev, e.d_final_h + (size_t)n_acc * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
        if (n_acc > 0 && !stop && (int)emitted.size() < budget) {
            int kt[8];
            for (int j = 0; j < n_acc; ++j) kt[j] = acc_toks[(size_t)j];
            kt[n_acc] = bonus_tok;
            mtp_kv_only(e, kt, e.d_final_h, n_acc + 1, /*save_last_anchor=*/true);
        } else {
            if (n_acc > 0) mtp_kv_only(e, acc_toks.data(), e.d_final_h, n_acc, /*save_last_anchor=*/false);
            m.anchor_ready = false;
        }
    }
    return (int)emitted.size();
}
