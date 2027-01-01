#include "ncx_prefill_clamp.hpp"

// Continuous text serving. The queue reader publishes cancellation and yield
// sequence numbers. This thread owns all GPU work and all slot transitions.
struct NcxBatch {
    struct ConvMatch {
        uint64_t id = 0;
        int reused = 0;
    };
    struct Slot {
        bool active = false, parked = false, reading = false, cache = false;
        uint64_t admission = 0, last_used = 0;
        int prompt_len = 0;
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
    std::function<ConvMatch(const std::vector<int>&)> conv_find;
    std::function<void(int, const std::vector<int>&, const NcxCkpt&, int, uint64_t)> conv_park;
    std::function<int(int, uint64_t, int)> conv_restore;
    NcxBatchSampler sampler;
    Slot slots[NCX_MAX_SLOTS];
    int running = 0;
    uint64_t lru_clock = 0;
    int borrow_limit = -1;  // automatic unless the caller set NCX_PP_CHUNK
    int decode_steps = 1;

    NcxBatch(Engine& eng, std::vector<float>& row, std::atomic<uint64_t>* stop, std::atomic<uint64_t>* pause)
        : e(eng), scratch(row), cancelled(stop), yield_for(pause) {
        if (e.batch_slots > 1) e.reclaim_idle = [this](int owner) {
            // step() can run inside another slot's prefill. Neither that
            // slot nor a yielded read has an active decoder yet.
            int victim = -1;
            for (int j = 0; j < e.batch_slots; ++j) {
                const Slot& s = slots[j];
                if (j == owner || s.active || s.reading || s.parked || s.prefix.empty()) continue;
                if (victim < 0 || s.last_used < slots[victim].last_used) victim = j;
            }
            if (victim < 0) return false;
            park_slot(victim, 0);
            discard(victim, false);  // give this space to KV before restoring the hot pool
            std::printf("BEVICT %d\n", victim);
            std::fflush(stdout);
            return true;
        };
    }

    ~NcxBatch() { e.reclaim_idle = {}; }

    void park_slot(int i, uint64_t protect_id = 0) {
        const Slot& s = slots[i];
        if (conv_park && s.cache && !s.active && !s.parked && !s.prefix.empty())
            conv_park(i, s.prefix, s.turn, s.prompt_len, protect_id);
    }

    void discard(int i, bool restore = true) {
        slots[i].prefix.clear();
        slots[i].turn = {};
        slots[i].parked = false;
        slots[i].reading = false;
        slots[i].prompt_len = 0;
        slots[i].last_used = 0;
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
        s.last_used = ++lru_clock;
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
        const bool was_parked = s.parked;
        const bool prev_cache = s.cache;
        s.reading = true;
        s.last_used = ++lru_clock;
        s.cache = cache;
        const int prefix_match = !stopped() && (cache || was_parked) && s.prefix.size() < ids.size() &&
                                 std::equal(s.prefix.begin(), s.prefix.end(), ids.begin()) ? (int)s.prefix.size() : 0;
        // History drops the empty [THINK][/THINK]. KV before that point
        // still belongs to this slot, but its recurrent state needs rewinding.
        const auto& turn = s.turn.toks;
        const int turn_match = !prefix_match && cache && !stopped() && !turn.empty() && turn.size() < ids.size() &&
                               std::equal(turn.begin(), turn.end(), ids.begin()) ? (int)turn.size() : 0;
        const int local_reused = prefix_match ? prefix_match : turn_match;
        const ConvMatch ram = (!stopped() && cache && !was_parked && conv_find && conv_restore)
                                  ? conv_find(ids) : ConvMatch{};
        const bool want_ram = (ram.id != 0 && ram.reused > local_reused);
        const int quantum = std::min(ncx::BATCH_PREFILL_ROWS, e.Tmax);
        int reused = 0;
        s.parked = false;
        if (want_ram) {
            if (prev_cache && !was_parked && !s.prefix.empty() && conv_park)
                conv_park(i, s.prefix, s.turn, s.prompt_len, ram.id);
            s.prefix.clear();
            s.turn = {};
            s.prompt_len = 0;
            e.trim_slot(i, ram.reused, false);
            const int rc = conv_restore(i, ram.id, ram.reused);
            if (rc < 0) {
                discard(i);
                std::printf("ERR context_memory\n");
                std::fflush(stdout);
                return;
            }
            if (rc > 0) {
                reused = ram.reused;
                s.prefix.assign(ids.begin(), ids.begin() + reused);
            } else {
                e.trim_slot(i, std::min(n, quantum));
                e.clear_slot(i);
            }
        } else if (prefix_match > 0) {
            reused = prefix_match;
        } else if (turn_match > 0) {
            ncx_ckpt_restore(e, s.turn, false, i);
            reused = turn_match;
        } else if (!stopped()) {
            if (prev_cache && !was_parked && !s.prefix.empty() && conv_park)
                conv_park(i, s.prefix, s.turn, s.prompt_len, 0);
            s.prefix.clear();
            s.turn = {};
            s.prompt_len = 0;
            e.trim_slot(i, std::min(n, quantum));
            e.clear_slot(i);
        }
        const int pre_tail = cache ? ncx::prefill_thinking_boundary(ids.data(), n, reused) : -1;
        // Match GEN's main read up to and including the checkpoint. Its
        // thinking suffix is a separate forward. Solo long reads borrow up
        // to one checkpoint window when no other slot is decoding.
        const int main_rows = (pre_tail > reused ? pre_tail : n) - reused;
        const int to_checkpoint = ncx::SERVE_CHECKPOINT_ROWS - reused % ncx::SERVE_CHECKPOINT_ROWS;
        const bool one_window = !was_parked && main_rows <= std::min(e.pp_max, to_checkpoint);
        const int solo_cap = std::min(e.pp_max, ncx::SERVE_CHECKPOINT_ROWS);
        const int concurrent_cap = one_window ? main_rows : quantum;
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
        static const bool batch_super_on = std::getenv("NCX_BATCH_SUPER") && std::atoi(std::getenv("NCX_BATCH_SUPER")) != 0;
        static const int super_cap_max = std::getenv("NCX_BATCH_SUPER_MAX") ? std::max(4096, std::atoi(std::getenv("NCX_BATCH_SUPER_MAX"))) : 16384;
        while (e.pos < n && !stopped()) {
            // Check KV first so exhaustion rejects this request before pp_begin.
            const int automatic = running ? concurrent_cap : solo_cap;
            const int window_cap = std::max(quantum, borrow_limit < 0 ? automatic : borrow_limit);
            const int main_end = (pre_tail > e.pos) ? pre_tail : n;
            const int rem_main = main_end - e.pos;
            // Opt-in layer-major super-batch prefill amortizes PCIe expert uploads across S=2..4 chunks.
            if (batch_super_on && window_cap >= 4096 && rem_main > 4096) {
                const int super_req = std::min(rem_main, super_cap_max);
                if (!e.ensure_kv_for(e.pos + super_req, i)) {
                    e.prefill_slot = 0;
                    discard(i);
                    std::printf("ERR context_memory\n");
                    std::fflush(stdout);
                    return;
                }
                (void)e.pp_begin(super_req, quantum, /*allow_super=*/true);
                if (e.pp_on && e.pp_lm_on && e.pp_super_T > e.pp_T) {
                    const int round_limit = std::min(e.pp_super_T, super_req);
                    std::vector<Engine::SuperChunk> rchunks;
                    int cur = e.pos;
                    int round_tot = 0;
                    while (cur < main_end && round_tot < round_limit) {
                        const int left = std::min(main_end - cur, round_limit - round_tot);
                        const int Tc = std::min(e.pp_T, left);
                        if (Tc <= 0) break;
                        rchunks.push_back(Engine::SuperChunk{round_tot, Tc, false});
                        round_tot += Tc;
                        cur += Tc;
                    }
                    if (rchunks.size() >= 2) {
                        const int old_pos = e.pos;
                        const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
                        auto layer_cb = [&](int, int) -> bool { return !stopped(); };
                        const bool want_logits = (old_pos + round_tot == n) && (limit > 0);
                        const bool ok = e.prefill_super_chunks(ids.data() + old_pos, rchunks, want_logits, nullptr, layer_cb);
                        hits += e.tier.hits - h0;
                        misses += e.tier.misses - m0;
                        if (!ok) {
                            e.pp_end();
                            break;
                        }
                        if (e.pos == pre_tail && !stopped()) {
                            s.turn.toks.assign(ids.begin(), ids.begin() + e.pos);
                            ncx_ckpt_save(e, s.turn, i);
                        }
                        std::printf("PP %d %d %.2f %.2f\n", e.pos, n, (now_s() - start) * 1000.,
                                    (e.pos - reused) / std::max(1.e-9, now_s() - start));
                        std::fflush(stdout);
                        e.pp_end();
                        if (e.pos < n) {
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
                        continue;
                    }
                }
                if (e.pp_on) e.pp_end();
            }
            const int window = ncx::next_serve_prefill_chunk(e.pos, n, pre_tail, window_cap, quantum, false, 0, window_cap, /*cap_at_checkpoint=*/true);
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
        if (!stopped() && !s.parked && e.pos == n)
            s.prompt_len = (pre_tail > 0 ? pre_tail : n);
        const char* why = "length";
        const bool aborted = stopped();
        if (aborted) why = "stopped";
        else if (s.parked) why = "yield";
        else if (limit) why = emit(i, pick(s, 0));
        s.active = why == nullptr;
        s.reading = false;
        s.last_used = ++lru_clock;
        if (s.active) ++running;
        else if (aborted || (!s.parked && !cache)) discard(i);
        s.start = now_s();
        std::printf("DONE %d %d %.2f 0.00 %s 0 0 %d %llu %llu\nBADM %d %d turn=%zu\n", s.emitted, n,
                    (s.start - start) * 1000., why ? why : "continue", reused, (unsigned long long)hits, (unsigned long long)(hits + misses),
                    i, (int)s.active, s.turn.toks.size());
        std::fflush(stdout);
    }
};
