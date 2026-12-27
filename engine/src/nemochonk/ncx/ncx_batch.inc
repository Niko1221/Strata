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
                    const double deadline = decode_steps > 1 ? now_s() + 0.032 : 0;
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
        else if (limit) why = emit(i, pick(s, 0));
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
            if (n <= 0 || n > 512 || n > e.max_ctx) return false;
            seen[q.slot] = true;
            total += n;
            max_len = std::max(max_len, n);
            if (q.limit > 0) ++nlogit;
        }
        if (total < 2048 || total > 4096) return false;
        if (nlogit > e.logit_rows) return false;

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
