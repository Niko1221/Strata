#include "ncx_prefill_clamp.hpp"

// Continuous text serving. The queue reader publishes cancellation and yield
// sequence numbers. This thread owns all GPU work and all slot transitions.

struct NcxBatchAdmitReq {
    int slot = 0;
    std::vector<int> ids;
    int limit = 0;
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    std::mt19937_64 rng;
    strata::core::SlotHold hold;
};

struct NcxBatch {
    struct Slot {
        bool active = false, parked = false, reading = false, cache = false;
        uint64_t admission = 0;
        std::vector<int> prefix;  // exactly the tokens already forwarded
        NcxCkpt turn;             // GDP state just before an empty thinking suffix
        int last = -1, emitted = 0, limit = 0;
        float temperature = 0.f, top_p = 1.f, min_p = 0.f;
        int top_k = 0;
        std::mt19937_64 rng;
        strata::core::SlotHold hold;
        double start = 0;
    };
    Engine& e;
    std::vector<float>& scratch;
    std::atomic<uint64_t>* cancelled;
    std::atomic<uint64_t>* yield_for;
    NcxBatchSampler sampler;
    Slot slots[NCX_MAX_SLOTS];
    int running = 0;
    int borrow_limit = -1;  // automatic unless the caller set NCX_PP_CHUNK
    int decode_steps = 1;

    NcxBatch(Engine& eng, std::vector<float>& row, std::atomic<uint64_t>* stop, std::atomic<uint64_t>* pause)
        : e(eng), scratch(row), cancelled(stop), yield_for(pause) {
        if (e.batch_slots > 1) e.reclaim_idle = [this](int owner) {
            // step() can run inside another slot's prefill. Neither that
            // slot nor a yielded read has an active decoder yet.
            for (int j = 0; j < e.batch_slots; ++j) {
                const Slot& s = slots[j];
                if (j == owner || s.active || s.reading || s.parked || s.prefix.empty()) continue;
                discard(j, false);  // give this space to KV before restoring the hot pool
                std::printf("BEVICT %d\n", j);
                std::fflush(stdout);
                return true;
            }
            return false;
        };
    }

    ~NcxBatch() { e.reclaim_idle = {}; }

    // Time budget for letting live decoders run between long-prefill rounds.
    // Unset keeps the historical single-step (or 32 ms NCX_BATCH_BURST) slice.
    double long_decode_budget_ms() const {
        const char* v = std::getenv("NCX_LONG_DECODE_MS");
        const double ms = v ? std::atof(v) : 0.0;
        return ms > 0.0 ? ms : (decode_steps > 1 ? 32.0 : 0.0);
    }

    void discard(int i, bool restore = true) {
        slots[i].prefix.clear();
        slots[i].turn = {};
        slots[i].parked = false;
        slots[i].reading = false;
        e.trim_slot(i, 0, restore);
    }

    int pick(Slot& s, int r) {
        if (s.temperature <= 0.f) return e.argmax_row0(r);
        return ncx_sample_gpu_ptr(e, e.d_logits + (size_t)r * VOCAB, scratch,
                                  s.temperature, s.top_p, s.min_p, s.top_k, s.rng);
    }

    const char* emit(int i, int token) {
        Slot& s = slots[i];
        if (s.emitted == 0) std::printf("T %d\n", token);
        else std::printf("BT %d %d\n", i, token);
        s.last = token;
        ++s.emitted;
        strata::core::slot_hold_emitted(s.hold, token);
        if (token == 2) return "stop";
        if (strata::core::slot_hold_reached(s.hold, s.emitted, s.limit)) return "hold";
        if (s.emitted >= s.limit || s.prefix.size() + 1 >= (size_t)e.max_ctx) return "length";
        return nullptr;
    }

    void finish(int i, const char* reason) {
        Slot& s = slots[i];
        s.active = false;
        --running;
        if (!s.cache || std::strcmp(reason, "cancel") == 0 || std::strcmp(reason, "context_memory") == 0)
            discard(i);
        std::printf("BDONE %d %d %s %.2f\n", i, s.emitted, reason, (now_s() - s.start) * 1000.);
    }

    // Compact active slots into projection rows. No dummy tokens, even
    // when a middle slot is released and immediately filled again.
    void step() {
        int ids[NCX_MAX_SLOTS], n = 0;
        for (int i = 0; i < e.batch_slots; ++i) {
            Slot& s = slots[i];
            if (!s.active) continue;
            if (cancelled[i].load() >= s.admission) { finish(i, "cancel"); continue; }
            const int pos = (int)s.prefix.size();
            if (!e.ensure_kv_for(pos + 1, i)) { finish(i, "context_memory"); continue; }
            e.row_slot[n] = i;
            e.row_pos[n] = pos;
            ids[n++] = s.last;
        }
        if (n) {
            const int saved = e.pos;
            e.pos = 0;  // the real KV positions are row_pos, not a sequence of n consecutive tokens
            e.batch_decode = true;
            e.forward(ids, n);
            e.batch_decode = false;
            e.pos = saved;
            e.logits(0, n);
            const Slot& first = slots[e.row_slot[0]];
            bool greedy = first.temperature <= 0.f;
            bool sampled = !greedy && n > 1;
            for (int r = 1; r < n; ++r) {
                const Slot& s = slots[e.row_slot[r]];
                greedy &= s.temperature <= 0.f;
                sampled &= s.temperature == first.temperature && s.top_p == first.top_p &&
                           s.min_p == first.min_p && s.top_k == first.top_k;
            }
            int tokens[NCX_MAX_SLOTS];
            if (greedy) e.argmax_rows(n, tokens);
            if (sampled) sampler.prepare(e, n, first.temperature, first.top_p, first.min_p, first.top_k);
            for (int r = 0; r < n; ++r) {
                const int i = e.row_slot[r];
                Slot& s = slots[i];
                s.prefix.push_back(ids[r]);
                if (cancelled[i].load() >= s.admission) { finish(i, "cancel"); continue; }
                const int token = greedy ? tokens[r] : sampled
                    ? sampler.sample_row(e, r, scratch, s.temperature, s.top_p, s.min_p, s.top_k, s.rng)
                    : pick(s, r);
                if (const char* why = emit(i, token)) finish(i, why);
            }
        }
        std::fflush(stdout);
    }

    void admit(int i, uint64_t seq, const std::atomic<uint64_t>& stop, const std::vector<int>& ids,
               int limit, float temp, float top_p, float min_p, int top_k, const std::mt19937_64& rng,
               strata::core::SlotHold hold, bool cache) {
        Slot& s = slots[i];
        const double start = now_s();
        const int n = (int)ids.size();
        auto stopped = [&]() { return stop.load() >= seq || cancelled[i].load() >= seq; };
        s.reading = true;
        s.cache = cache;
        int reused = !stopped() && (cache || s.parked) && s.prefix.size() < ids.size() &&
                     std::equal(s.prefix.begin(), s.prefix.end(), ids.begin()) ? (int)s.prefix.size() : 0;
        // History drops the empty [THINK][/THINK]. KV before that point
        // still belongs to this slot, but its recurrent state needs rewinding.
        const auto& turn = s.turn.toks;
        if (!reused && cache && !stopped() && !turn.empty() && turn.size() < ids.size() &&
            std::equal(turn.begin(), turn.end(), ids.begin())) {
            ncx_ckpt_restore(e, s.turn, false, i);
            reused = (int)turn.size();
        }
        const int pre_tail = cache ? ncx::prefill_thinking_boundary(ids.data(), n, reused) : -1;
        const int quantum = std::min(ncx::BATCH_PREFILL_ROWS, e.Tmax);
        // Match GEN's main read up to and including the checkpoint. Its
        // thinking suffix is a separate forward. Longer reads keep the
        // interactive bound, including after BYIELD.
        const int main_rows = (pre_tail > reused ? pre_tail : n) - reused;
        const int to_checkpoint = ncx::SERVE_CHECKPOINT_ROWS - reused % ncx::SERVE_CHECKPOINT_ROWS;
        const bool one_window = !s.parked && main_rows <= std::min(e.pp_max, to_checkpoint);
        const int automatic = one_window ? main_rows : quantum;
        const int window_cap = std::max(quantum, borrow_limit < 0 ? automatic : borrow_limit);
        s.parked = false;
        if (!reused && !stopped()) {
            s.prefix.clear();
            s.turn = {};
            e.trim_slot(i, std::min(n, quantum));
            e.clear_slot(i);
        }
        if (reused) {
            std::printf("RESUME %d\n", reused);
            std::fflush(stdout);  // the first forward can outlast the server's yield timer
        }
        s.admission = seq;
        s.limit = limit;
        s.emitted = 0;
        s.temperature = std::isfinite(temp) ? temp : 0.f;
        s.top_p = top_p;
        s.min_p = min_p;
        s.top_k = top_k;
        s.hold = hold;
        s.rng = rng;
        e.prefill_slot = i;
        e.pos = reused;
        uint64_t hits = 0, misses = 0;
        int first_tok = -1;
        bool have_first = false;
        while (e.pos < n && !stopped()) {
            // Borrow scratch for one GEN window, never its multi-window super-batch.
            // Check KV first so exhaustion rejects this request before pp_begin.
            const int window = ncx::next_serve_prefill_chunk(e.pos, n, pre_tail, window_cap, quantum, false, 0, window_cap);
            if (!e.ensure_kv_for(e.pos + window, i)) {
                e.prefill_slot = 0;
                discard(i);
                std::printf("ERR context_memory\n");
                std::fflush(stdout);
                return;
            }
            // Long solo BGEN: batch consecutive 512-row chunks of this slot into one
            // layer-major super-batch round instead of running 512 rows at a time.
            // Keep the interactive/decode boundary and short prompts unchanged.
            if (!one_window && window <= quantum && (n - e.pos) > 2048) {
                std::vector<Engine::SuperChunk> rchunks;
                struct PendingChunk { int cur, len; };
                std::vector<PendingChunk> pcs;
                const int solo_round_rows = [&]() {
                    if (running <= 0) return ncx::SERVE_CHECKPOINT_ROWS;
                    const char* v = std::getenv("NCX_LONG_ROUND_ROWS");
                    const int cap = v ? std::atoi(v) : 0;
                    return cap > 0 ? std::max(quantum, std::min(ncx::SERVE_CHECKPOINT_ROWS, cap))
                                   : ncx::SERVE_CHECKPOINT_ROWS;
                }();
                int cur = e.pos, off = 0, max_chunk = 0;
                while (cur < n) {
                    const int Tc = ncx::next_serve_prefill_chunk(cur, n, pre_tail, quantum, quantum, false, 0, quantum);
                    if (Tc <= 0 || off + Tc > solo_round_rows) break;
                    pcs.push_back({cur, Tc});
                    off += Tc;
                    cur += Tc;
                    max_chunk = std::max(max_chunk, Tc);
                    if (pre_tail > 0 && cur == pre_tail) break;
                }
                if (pcs.size() >= 2 && e.ensure_kv_for(e.pos + off, i)) {
                    const int ppc = e.pp_begin(off, quantum, /*allow_super=*/true, quantum, /*multi_slot=*/true);
                    if (e.pp_on && e.pp_lm_on && e.pp_super_T >= off && e.pp_T >= max_chunk && ppc > 0) {
                        for (const auto& p : pcs) {
                            Engine::SuperChunk ch;
                            ch.off = p.cur - e.pos;
                            ch.len = p.len;
                            ch.slot = i;
                            ch.pos = p.cur;
                            ch.own_pos = true;
                            ch.want_logits = (p.cur + p.len == n && limit > 0);
                            ch.ids = ids.data() + p.cur;
                            rchunks.push_back(ch);
                        }
                        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
                        const bool ok = e.prefill_super_chunks(nullptr, rchunks, false, nullptr, nullptr);
                        if (ok) {
                            e.pos += off;
                            hits += e.tier.hits - h0;
                            misses += e.tier.misses - m0;
                            if (e.pos == pre_tail && !stopped()) {
                                s.turn.toks.assign(ids.begin(), ids.begin() + e.pos);
                                ncx_ckpt_save(e, s.turn, i);
                            }
                            if (e.pos == n && limit > 0 && !stopped()) {
                                first_tok = pick(s, 0);
                                have_first = true;
                            }
                        }
                        if (e.pp_on) e.pp_end();
                        if (ok) {
                            std::printf("PP %d %d %.2f %.2f\n", e.pos, n, (now_s() - start) * 1000.,
                                        (e.pos - reused) / std::max(1.e-9, now_s() - start));
                            std::fflush(stdout);
                            if (e.pos < n) {
                                if (running && !stopped()) {
                                    const double budget_ms = long_decode_budget_ms();
                                    const double deadline = budget_ms > 0 ? now_s() + budget_ms * 1e-3 : 0;
                                    step();
                                    for (int j = 1; j < decode_steps && running && !stopped() &&
                                         yield_for[i].load() != seq && now_s() < deadline; ++j)
                                        step();
                                }
                                if (yield_for[i].load() == seq && !stopped()) {
                                    s.parked = true;
                                    std::printf("YIELDED %d %d\n", i, e.pos);
                                    break;
                                }
                            }
                            continue;
                        }
                    } else if (e.pp_on) {
                        e.pp_end();
                    }
                }
            }
            const int chunk = window > quantum ? e.pp_begin(window, quantum) : window;
            // Exclude any other slots decoded between chunks.
            const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
            e.forward(ids.data() + e.pos, chunk);
            hits += e.tier.hits - h0;
            misses += e.tier.misses - m0;
            if (e.pos == pre_tail && !stopped()) {
                s.turn.toks.assign(ids.begin(), ids.begin() + e.pos);
                ncx_ckpt_save(e, s.turn, i);
            }
            std::printf("PP %d %d %.2f %.2f\n", e.pos, n, (now_s() - start) * 1000.,
                        (e.pos - reused) / std::max(1.e-9, now_s() - start));
            std::fflush(stdout);
            if (e.pos == n && limit) e.logits(chunk - 1, 1);
            if (e.pp_on) e.pp_end();  // restore the decode workspace before stepping another slot or yielding
            if (e.pos < n) {
                // Give every live decoder one turn. Extra steps share a soft 32 ms
                // budget and must not delay an incoming yield or cancellation.
                if (running && !stopped()) {
                    const double budget_ms = long_decode_budget_ms();
                    const double deadline = budget_ms > 0 ? now_s() + budget_ms * 1e-3 : 0;
                    step();
                    for (int j = 1; j < decode_steps && running && !stopped() &&
                         yield_for[i].load() != seq && now_s() < deadline; ++j)
                        step();
                }
                if (yield_for[i].load() == seq && !stopped()) {
                    s.parked = true;
                    std::printf("YIELDED %d %d\n", i, e.pos);
                    break;
                }
            }
        }
        e.prefill_slot = 0;
        s.prefix.assign(ids.begin(), ids.begin() + e.pos);
        const char* why = "length";
        const bool aborted = stopped();
        if (aborted) why = "stopped";
        else if (s.parked) why = "yield";
        else if (limit) why = emit(i, have_first ? first_tok : pick(s, 0));
        s.active = why == nullptr;
        s.reading = false;
        if (s.active) ++running;
        else if (aborted || (!s.parked && !cache)) discard(i);
        s.start = now_s();
        std::printf("DONE %d %d %.2f 0.00 %s 0 0 %d %llu %llu\nBADM %d %d turn=%zu\n", s.emitted, n,
                    (s.start - start) * 1000., why ? why : "continue", reused, (unsigned long long)hits, (unsigned long long)(hits + misses),
                    i, (int)s.active, s.turn.toks.size());
        std::fflush(stdout);
    }

    // Long-prompt batch scheduler: fair round-robin chunks across prompts in
    // 4096-row layer-major super-batch rounds. Never emits protocol lines until
    // every request has a terminal admission result; returns false only if
    // nothing was emitted and callers can fall back to sequential admit().
    bool admit_long(std::vector<NcxBatchAdmitReq>& reqs, const std::atomic<uint64_t>& stop,
                    const std::vector<uint64_t>& seqs) {
        const bool prof_pp = std::getenv("NCX_PROF_PP") && std::atoi(std::getenv("NCX_PROF_PP")) != 0;
        const bool dbg = std::getenv("NCX_LONG_DEBUG") && std::atoi(std::getenv("NCX_LONG_DEBUG")) != 0;
        // Interactive long-batch fairness: when other slots are actively decoding,
        // cap each layer-major prefill round (and rotate the starting request) so those
        // slots get a decode step between rounds instead of waiting a full 4096-row round.
        const int round_cap_env = []() {
            const char* v = std::getenv("NCX_LONG_ROUND_ROWS");
            return v ? std::max(0, std::atoi(v)) : 0;
        }();
        int rr_cursor = 0;
        const double t_enter = now_s();
        const int nreq = (int)reqs.size();
        const int quantum = std::min(ncx::BATCH_PREFILL_ROWS, e.Tmax);
        struct ReqState {
            int n = 0, pos = 0;
            bool stopped = false, yielded = false, finished = false;
            int first_tok = -1;
            bool have_first = false;
            double done_s = 0;
        };
        std::vector<ReqState> rs((size_t)nreq);
        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            const int n = (int)q.ids.size();
            rs[(size_t)r].n = n;
            Slot& s = slots[q.slot];
            e.prefill_slot = q.slot;
            s.parked = false;
            s.prefix.clear();
            s.turn = {};
            s.last = -1;
            s.emitted = 0;
            s.active = false;
            s.reading = false;
            s.admission = seqs[(size_t)r];
            s.limit = q.limit;
            s.temperature = std::isfinite(q.temperature) ? q.temperature : 0.f;
            s.top_p = q.top_p;
            s.min_p = q.min_p;
            s.top_k = q.top_k;
            s.rng = q.rng;
            s.hold = q.hold;
            e.trim_slot(q.slot, std::min(n, 512));
            e.clear_slot(q.slot);
            if (!e.ensure_kv_for(n, q.slot)) {
                e.prefill_slot = 0;
                for (int k = 0; k < nreq; ++k) discard(reqs[(size_t)k].slot);
                return false;
            }
        }
        e.prefill_slot = 0;
        const double t_prep = now_s();
        bool any_round = false;
        while (true) {
            bool pending = false;
            for (int r = 0; r < nreq; ++r) {
                ReqState& st = rs[(size_t)r];
                if (st.finished) continue;
                const int slot = reqs[(size_t)r].slot;
                const uint64_t seq = seqs[(size_t)r];
                if (stop.load() >= seq || cancelled[slot].load() >= seq) {
                    st.stopped = true; st.finished = true; st.done_s = now_s(); continue;
                }
                if (yield_for[slot].load() == seq) {
                    st.yielded = true; st.finished = true; st.done_s = now_s(); continue;
                }
                if (st.pos >= st.n) {
                    st.finished = true; st.done_s = now_s(); continue;
                }
                pending = true;
            }
            if (!pending) break;

            std::vector<Engine::SuperChunk> chunks;
            std::vector<int> chunk_req;
            std::vector<int> round_logit_reqs;
            std::vector<int> nextpos((size_t)nreq);
            for (int r = 0; r < nreq; ++r) nextpos[(size_t)r] = rs[(size_t)r].pos;
            int round_tot = 0, max_chunk = 0, logit_rows_round = 0;
            const int round_rows = (running > 0 && round_cap_env > 0)
                ? std::max(quantum, std::min(ncx::SERVE_CHECKPOINT_ROWS, round_cap_env))
                : ncx::SERVE_CHECKPOINT_ROWS;
            auto add_one = [&](int r) -> bool {
                ReqState& st = rs[(size_t)r];
                if (st.finished) return false;
                const int pos = nextpos[(size_t)r], n = st.n;
                if (pos >= n) return false;
                const int Tc = ncx::next_serve_prefill_chunk(pos, n, -1, quantum, quantum, false, 0, quantum);
                if (Tc <= 0 || round_tot + Tc > round_rows) return false;
                const auto& q = reqs[(size_t)r];
                const bool want = (pos + Tc == n && q.limit > 0);
                if (want && logit_rows_round >= e.logit_rows) return false;
                Engine::SuperChunk ch;
                ch.off = round_tot;
                ch.len = Tc;
                ch.slot = q.slot;
                ch.pos = pos;
                ch.own_pos = true;
                ch.want_logits = want;
                ch.ids = q.ids.data() + pos;
                chunks.push_back(ch);
                chunk_req.push_back(r);
                if (want) { round_logit_reqs.push_back(r); ++logit_rows_round; }
                round_tot += Tc;
                nextpos[(size_t)r] = pos + Tc;
                max_chunk = std::max(max_chunk, Tc);
                return true;
            };
            while (round_tot < round_rows) {
                bool added = false;
                for (int k = 0; k < nreq && round_tot < round_rows; ++k) {
                    const int r = (rr_cursor + k) % nreq;
                    const int pos = nextpos[(size_t)r];
                    if (!rs[(size_t)r].finished && pos < rs[(size_t)r].n && add_one(r)) added = true;
                }
                if (!added) break;
            }
            if (!chunks.empty()) rr_cursor = (rr_cursor + 1) % nreq;
            if (chunks.empty()) break;

            const double t_round = now_s();
            const int ppc = e.pp_begin(round_tot, e.Tmax, /*allow_super=*/true, quantum, /*multi_slot=*/true);
            if (!(e.pp_on && e.pp_lm_on && e.pp_super_T >= round_tot && e.pp_T >= max_chunk && ppc > 0)) {
                if (e.pp_on) e.pp_end();
                e.prefill_slot = 0;
                for (int r = 0; r < nreq; ++r) discard(reqs[(size_t)r].slot);
                return false;
            }
            const bool ok = e.prefill_super_chunks(nullptr, chunks, false, nullptr, nullptr);
            if (!ok) {
                e.pp_end();
                e.prefill_slot = 0;
                for (int r = 0; r < nreq; ++r) discard(reqs[(size_t)r].slot);
                return false;
            }
            for (size_t row = 0; row < round_logit_reqs.size(); ++row) {
                const int r = round_logit_reqs[row];
                const int slot = reqs[(size_t)r].slot;
                const uint64_t seq = seqs[(size_t)r];
                if (stop.load() >= seq || cancelled[slot].load() >= seq) continue;
                rs[(size_t)r].first_tok = pick(slots[slot], (int)row);
                rs[(size_t)r].have_first = true;
            }
            for (int r = 0; r < nreq; ++r) {
                if (rs[(size_t)r].finished) continue;
                rs[(size_t)r].pos = nextpos[(size_t)r];
            }
            e.pp_end();
            const double t_round_done = now_s();
            for (int r = 0; r < nreq; ++r) {
                ReqState& st = rs[(size_t)r];
                if (!st.finished && st.pos >= st.n) {
                    st.finished = true;
                    st.done_s = t_round_done;
                }
            }
            any_round = true;
            if (dbg) std::fprintf(stderr, "[long-batch] round chunks=%zu rows=%d max=%d done_round_ms=%.1f prep_ms=%.1f\n",
                                  chunks.size(), round_tot, max_chunk, 1e3 * (t_round_done - t_round), 1e3 * (t_prep - t_enter));
            bool more = false;
            for (int r = 0; r < nreq; ++r) if (!rs[(size_t)r].finished) more = true;
            if (more && running > 0) {
                const double budget_ms = long_decode_budget_ms();
                const double deadline = budget_ms > 0 ? now_s() + budget_ms * 1e-3 : 0;
                step();
                for (int j = 1; j < decode_steps && running && now_s() < deadline; ++j) step();
            }
        }

        const double t_final = now_s();
        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            Slot& s = slots[q.slot];
            const int n = (int)q.ids.size();
            const uint64_t seq = seqs[(size_t)r];
            const double done_s = rs[(size_t)r].done_s > 0 ? rs[(size_t)r].done_s : t_final;
            const double elapsed_s = std::max(1.e-9, done_s - t_enter);
            const bool aborted = rs[(size_t)r].stopped || stop.load() >= seq || cancelled[q.slot].load() >= seq;
            const bool yielded = !aborted && (rs[(size_t)r].yielded || yield_for[q.slot].load() == seq);
            const int processed = std::min(rs[(size_t)r].pos, n);
            s.prefix.assign(q.ids.begin(), q.ids.begin() + processed);
            const char* why = "length";
            if (aborted) {
                why = "stopped";
                discard(q.slot);
            } else if (yielded) {
                why = "yield";
                s.parked = true;
            } else if (q.limit > 0 && rs[(size_t)r].have_first) {
                why = emit(q.slot, rs[(size_t)r].first_tok);
            }
            s.active = (why == nullptr);
            if (s.active) ++running;
            s.start = now_s();
            std::printf("PP 0 %d %.2f %.2f\nDONE %d %d %.2f 0.00 %s 0 0 %d 0 0\nBADM %d %d\n",
                        n, elapsed_s * 1000.0, processed / elapsed_s,
                        s.emitted, n, elapsed_s * 1000.0, why ? why : "continue",
                        q.slot, q.slot, (int)s.active);
        }
        std::fflush(stdout);
        if (prof_pp) std::fprintf(stderr, "[pp-prof] long-batch reqs=%d prep=%.3fms total=%.3fms rounds=%d\n",
                                  nreq, 1e3 * (t_prep - t_enter), 1e3 * (now_s() - t_enter), (int)any_round);
        return true;
    }

    // Fast path: prefill several independent prompts together in one super-batch.
    // Returns false only if nothing was committed; callers fall back to admit() sequentially.
    bool admit_batch(std::vector<NcxBatchAdmitReq>& reqs, const std::atomic<uint64_t>& stop,
                     const std::vector<uint64_t>& seqs) {
        const bool prof_pp = std::getenv("NCX_PROF_PP") && std::atoi(std::getenv("NCX_PROF_PP")) != 0;
        const double prof_enter = now_s();
        const int nreq = (int)reqs.size();
        if (nreq < 2 || nreq > e.batch_slots || reqs.size() != seqs.size()) return false;
        int total = 0, max_len = 0, nlogit = 0;
        bool seen[NCX_MAX_SLOTS] = {};
        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            const int n = (int)q.ids.size();
            if (q.slot < 0 || q.slot >= e.batch_slots || seen[q.slot]) return false;
            if (slots[q.slot].active) return false;
            if (n <= 0 || n > e.max_ctx) return false;
            seen[q.slot] = true;
            total += n;
            max_len = std::max(max_len, n);
            if (q.limit > 0) ++nlogit;
        }
        if (nlogit > e.logit_rows) return false;
        if (total < 2048) return false;
        if (total > 4096 || max_len > 512) return admit_long(reqs, stop, seqs);

        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            const int n = (int)q.ids.size();
            Slot& s = slots[q.slot];
            e.prefill_slot = q.slot;
            s.parked = false;
            s.prefix.clear();
            s.last = -1;
            s.emitted = 0;
            s.admission = seqs[(size_t)r];
            s.limit = q.limit;
            s.temperature = std::isfinite(q.temperature) ? q.temperature : 0.f;
            s.top_p = q.top_p;
            s.min_p = q.min_p;
            s.top_k = q.top_k;
            s.rng = q.rng;
            s.hold = q.hold;
            e.trim_slot(q.slot, std::min(n, 512));
            e.clear_slot(q.slot);
            if (!e.ensure_kv_for(n, q.slot)) {
                e.prefill_slot = 0;
                for (int k = 0; k < nreq; ++k) discard(reqs[(size_t)k].slot);
                return false;
            }
        }
        e.prefill_slot = 0;
        const double prof_before_ppbegin = now_s();
        const int ppc = e.pp_begin(total, e.Tmax, /*allow_super=*/true, 512, /*multi_slot=*/true);
        const double prof_after_ppbegin = now_s();
        if (!(e.pp_on && e.pp_lm_on && e.pp_super_T >= total && e.pp_T >= max_len && ppc > 0)) {
            if (e.pp_on) e.pp_end();
            return false;
        }
        const double t0 = now_s();
        std::vector<Engine::SuperChunk> chunks((size_t)nreq);
        int off = 0;
        for (int r = 0; r < nreq; ++r) {
            Engine::SuperChunk& ch = chunks[(size_t)r];
            ch.off = off;
            ch.len = (int)reqs[(size_t)r].ids.size();
            ch.slot = reqs[(size_t)r].slot;
            ch.pos = 0;
            ch.own_pos = true;
            ch.want_logits = reqs[(size_t)r].limit > 0;
            ch.ids = reqs[(size_t)r].ids.data();
            off += ch.len;
        }
        const bool ok = e.prefill_super_chunks(nullptr, chunks, false, nullptr, nullptr);
        const double prof_after_prefill = now_s();
        e.prefill_slot = 0;
        if (!ok) {
            e.pp_end();
            for (int r = 0; r < nreq; ++r) discard(reqs[(size_t)r].slot);
            return false;
        }
        std::vector<int> first((size_t)nreq, -1);
        int row = 0;
        bool all_greedy = true;
        for (int r = 0; r < nreq; ++r) if (reqs[(size_t)r].limit > 0 && slots[reqs[(size_t)r].slot].temperature > 0.f) all_greedy = false;
        int greedy_tokens[NCX_MAX_SLOTS] = {};
        if (all_greedy && (int64_t)nlogit > 0) e.argmax_rows(nlogit, greedy_tokens);
        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            if (q.limit <= 0) continue;
            if (stop.load() < seqs[(size_t)r] && cancelled[q.slot].load() < seqs[(size_t)r])
                first[(size_t)r] = all_greedy ? greedy_tokens[row] : pick(slots[q.slot], row);
            ++row;
        }
        const double prof_after_pick = now_s();
        const double prefill_s = std::max(1.e-9, prof_after_pick - t0);
        const double t_before_ppend = prof_after_pick;
        e.pp_end();
        const double t_after_ppend = now_s();
        for (int r = 0; r < nreq; ++r) {
            const auto& q = reqs[(size_t)r];
            Slot& s = slots[q.slot];
            const int n = (int)q.ids.size();
            std::printf("PP 0 %d %.2f %.2f\n", n, prefill_s * 1000.0, n / prefill_s);
            s.prefix.assign(q.ids.begin(), q.ids.end());
            const char* why = "length";
            if (stop.load() >= seqs[(size_t)r] || cancelled[q.slot].load() >= seqs[(size_t)r]) {
                discard(q.slot); why = "stopped";
            } else if (q.limit > 0) {
                why = emit(q.slot, first[(size_t)r]);
            }
            s.active = (why == nullptr);
            if (s.active) ++running;
            s.start = now_s();
            std::printf("DONE %d %d %.2f 0.00 %s 0 0 %d 0 0\nBADM %d %d\n", s.emitted, n,
                        prefill_s * 1000.0, why ? why : "continue", q.slot, q.slot, (int)s.active);
        }
        std::fflush(stdout);
        const double prof_done = now_s();
        if (prof_pp) std::fprintf(stderr, "[pp-prof] batch total=%.3fms prep_ensure=%.3fms pp_begin=%.3fms prefill_kernels=%.3fms pick=%.3fms pp_end=%.3fms emit_print=%.3fms\n",
            1e3*(prof_done-prof_enter), 1e3*(prof_before_ppbegin-prof_enter), 1e3*(prof_after_ppbegin-prof_before_ppbegin),
            1e3*(prof_after_prefill-t0), 1e3*(prof_after_pick-prof_after_prefill), 1e3*(t_after_ppend-t_before_ppend), 1e3*(prof_done-t_after_ppend));
        return true;
    }
};
