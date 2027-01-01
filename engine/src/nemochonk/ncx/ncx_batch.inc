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
        std::vector<int> hist;    // prefix + emitted tokens (including last) for SuffixDrafter
        NcxCkpt turn;             // GDP state just before an empty thinking suffix
        SuffixDrafter look;
        bool mtp_ready = false;   // true when mtp slot ring + h_prev are synced to prefix.size()-1
        int last = -1, emitted = 0, limit = 0;
        float temperature = 0.f, top_p = 1.f, min_p = 0.f;
        int top_k = 0;
        std::mt19937_64 rng;
        strata::core::SlotHold hold;
        double start = 0;
        uint64_t spec_cycles = 0, spec_drafted = 0, spec_accepted = 0, spec_emitted = 0, spec_rows = 0;
        double t_draft = 0, t_fwd = 0, t_log = 0, t_post = 0;
        uint64_t m_hits0 = 0, m_miss0 = 0;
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
        slots[i].hist.clear();
        slots[i].turn = {};
        slots[i].parked = false;
        slots[i].reading = false;
        slots[i].mtp_ready = false;
        slots[i].prompt_len = 0;
        slots[i].last_used = 0;
        if (e.mtp.loaded) {
            e.mtp.select_slot(i);
            e.mtp.reset_ring(0);
        }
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
        if (s.spec_cycles > 0 && std::getenv("NCX_BATCH_STATS")) {
            const double ms = (now_s() - s.start) * 1000.;
            const double c = (double)s.spec_cycles;
            const uint64_t dh = e.tier.hits - s.m_hits0, dm = e.tier.misses - s.m_miss0;
            std::fprintf(stderr, "[ncx] BMTP slot=%d cyc=%llu rows=%.2f dr=%llu acc=%llu em=%llu (%.2f tok/cyc, %.1f tok/s) ms/cyc[dr=%.2f fwd=%.2f log=%.2f post=%.2f] miss/cyc=%.1f hit=%.1f%%\n",
                         i, (unsigned long long)s.spec_cycles, (double)s.spec_rows / c,
                         (unsigned long long)s.spec_drafted, (unsigned long long)s.spec_accepted, (unsigned long long)s.spec_emitted,
                         (double)s.spec_emitted / c, s.emitted / std::max(1e-6, ms / 1000.),
                         1e3 * s.t_draft / c, 1e3 * s.t_fwd / c, 1e3 * s.t_log / c, 1e3 * s.t_post / c,
                         (double)dm / c, 100.0 * (double)dh / std::max(1.0, (double)(dh + dm)));
        }
        if (!s.cache || std::strcmp(reason, "cancel") == 0 || std::strcmp(reason, "context_memory") == 0)
            discard(i);
        std::printf("BDONE %d %d %s %.2f\n", i, s.emitted, reason, (now_s() - s.start) * 1000.);
    }

    void step_plain(const int* act, int n) {
        int ids[NCX_MAX_SLOTS];
        for (int k = 0; k < n; ++k) {
            const int i = act[k];
            Slot& s = slots[i];
            e.row_slot[k] = i;
            e.row_pos[k] = (int)s.prefix.size();
            ids[k] = s.last;
        }
        const int saved = e.pos;
        e.pos = 0;
        e.batch_decode = true;
        e.forward(ids, n);
        e.batch_decode = false;
        e.pos = saved;
        e.logits(0, n);
        const Slot& first = slots[act[0]];
        bool greedy = first.temperature <= 0.f;
        bool sampled = !greedy && n > 1;
        for (int r = 1; r < n; ++r) {
            const Slot& s = slots[act[r]];
            greedy &= s.temperature <= 0.f;
            sampled &= s.temperature == first.temperature && s.top_p == first.top_p &&
                       s.min_p == first.min_p && s.top_k == first.top_k;
        }
        int tokens[NCX_MAX_SLOTS];
        if (greedy) e.argmax_rows(n, tokens);
        if (sampled) sampler.prepare(e, n, first.temperature, first.top_p, first.min_p, first.top_k);
        for (int r = 0; r < n; ++r) {
            const int i = act[r];
            Slot& s = slots[i];
            s.prefix.push_back(ids[r]);
            if (cancelled[i].load() >= s.admission) { finish(i, "cancel"); continue; }
            const int token = greedy ? tokens[r] : sampled
                ? sampler.sample_row(e, r, scratch, s.temperature, s.top_p, s.min_p, s.top_k, s.rng)
                : pick(s, r);
            s.hist.push_back(token);
            s.look.note_committed(s.hist, token);
            if (e.mtp.loaded && g_serve_spec) e.mtp_note_tokens(&token, 1);
            const char* why = emit(i, token);
            if (e.mtp.loaded && g_serve_spec) {
                e.mtp.select_slot(i);
                if (!s.mtp_ready) e.mtp.reset_ring((int)s.prefix.size() - 1);
                CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h + (size_t)r * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
                s.mtp_ready = true;
                e.mtp.anchor_ready = false;
            }
            if (why) finish(i, why);
        }
    }

    // Compact active slots into projection rows. When multi-slot DMTP-5 is enabled,
    // each slot drafts speculatively and all slots verify in one batched forward pass (T <= 8).
    void step() {
        int act[NCX_MAX_SLOTS], n = 0;
        for (int i = 0; i < e.batch_slots; ++i) {
            Slot& s = slots[i];
            if (!s.active) continue;
            if (cancelled[i].load() >= s.admission) { finish(i, "cancel"); continue; }
            const int pos = (int)s.prefix.size();
            if (!e.ensure_kv_for(pos + 1, i)) { finish(i, "context_memory"); continue; }
            act[n++] = i;
        }
        if (!n) { std::fflush(stdout); return; }

        if (!e.mtp.loaded || !g_serve_spec) {
            step_plain(act, n);
            std::fflush(stdout);
            return;
        }

        static const float batch_dcut1 = std::getenv("NCX_BATCH_DCUT1") ? (float)std::atof(std::getenv("NCX_BATCH_DCUT1")) : 0.35f;
        static const float batch_dcut2 = std::getenv("NCX_BATCH_DCUT2") ? (float)std::atof(std::getenv("NCX_BATCH_DCUT2")) : 0.60f;
        static const float batch_first_cut1 = std::getenv("NCX_BATCH_FIRST_CUT1") ? (float)std::atof(std::getenv("NCX_BATCH_FIRST_CUT1")) : 0.20f;
        static const float batch_first_cut2 = std::getenv("NCX_BATCH_FIRST_CUT2") ? (float)std::atof(std::getenv("NCX_BATCH_FIRST_CUT2")) : 0.60f;
        static const int batch_max_k1 = std::getenv("NCX_BATCH_MAX_K1") ? std::max(0, std::min(7, std::atoi(std::getenv("NCX_BATCH_MAX_K1")))) : 3;
        static const int batch_max_k2 = std::getenv("NCX_BATCH_MAX_K2") ? std::max(0, std::min(7, std::atoi(std::getenv("NCX_BATCH_MAX_K2")))) : 1;
        static const bool batch_use_look = !std::getenv("NCX_BATCH_NO_LOOK") || std::atoi(std::getenv("NCX_BATCH_NO_LOOK")) == 0;
        const float cur_dcut = (n == 1) ? batch_dcut1 : batch_dcut2;
        const float cur_first_cut = (n == 1) ? batch_first_cut1 : batch_first_cut2;
        const int max_total_rows = std::min({8, e.logit_rows, HIST_SLOTS, e.Tmax});
        const int EOS = 2;
        const double ts_dr0 = now_s();

        std::vector<int> drafts[NCX_MAX_SLOTS];
        bool mtp_cell_done[NCX_MAX_SLOTS] = {};
        bool was_mtp_ready[NCX_MAX_SLOTS] = {};
        int total_rows = 0;

        for (int k = 0; k < n; ++k) {
            const int slot = act[k];
            Slot& s = slots[slot];
            was_mtp_ready[k] = s.mtp_ready;
            const int pos = (int)s.prefix.size();
            const int rem_toks = std::min(s.limit - s.emitted, e.max_ctx - 1 - pos);
            const int rem_rows = max_total_rows - total_rows;
            const int reserve_others = n - 1 - k;
            const int fair_cap = (n == 1) ? batch_max_k1 : batch_max_k2;
            int k_cap = std::min({fair_cap, std::max(0, rem_rows - 1 - reserve_others), std::max(0, rem_toks - 1)});
            if (k_cap > 0 && !e.ensure_kv_for(pos + 1 + k_cap, slot)) k_cap = 0;

            const bool allow_spec = (s.temperature <= 0.f || e.acfg.spec_sampled);
            if (!allow_spec) k_cap = 0;

            bool used_look = false;
            if (batch_use_look && k_cap >= 2 && s.hist.size() >= 6) {
                int look_L = 0;
                const int look_end = s.look.find(s.hist, look_L);
                const int avail = (look_end >= 0) ? (int)s.hist.size() - 1 - look_end : 0;
                if (look_end >= 0 && look_L >= 4 && avail >= 2) {
                    const int take = std::min(k_cap, avail);
                    for (int j = 0; j < take; ++j) {
                        const int tok = s.hist[(size_t)(look_end + 1 + j)];
                        drafts[k].push_back(tok);
                        if (tok == EOS) break;
                    }
                    used_look = !drafts[k].empty();
                }
            }

            if (!used_look && s.mtp_ready && k_cap >= 1) {
                e.mtp.select_slot(slot);
                ncx::MtpProxyResult pr0;
                if (e.mtp.anchor_ready) {
                    pr0 = e.mtp_draft_step(nullptr, e.mtp.mpos - 1, 1);
                    e.mtp.anchor_ready = false;
                } else {
                    const int p0 = e.mtp.mpos;
                    pr0 = e.mtp_draft_step(&s.last, p0, 0);
                    e.mtp.mpos = p0 + 1;
                }
                mtp_cell_done[k] = true;
                if (pr0.prob >= cur_first_cut) {
                    drafts[k].push_back(pr0.tok);
                    float last_prob = pr0.prob;
                    for (int d = 1; d < k_cap; ++d) {
                        if (drafts[k].back() == EOS || last_prob < cur_dcut) break;
                        const int prev_tok = drafts[k].back();
                        const ncx::MtpProxyResult pr = e.mtp_draft_step(&prev_tok, e.mtp.mpos + (d - 1), d + 1);
                        drafts[k].push_back(pr.tok);
                        last_prob = pr.prob;
                    }
                    if (batch_use_look && (int)drafts[k].size() >= 2 && (int)drafts[k].size() < k_cap &&
                        drafts[k].back() != EOS && last_prob >= cur_dcut) {
                        int ext[8], ext_L = 0;
                        const int room = k_cap - (int)drafts[k].size();
                        const int ext_n = s.look.propose_after(s.hist, drafts[k].data(), (int)drafts[k].size(), room, ext, ext_L);
                        if (ext_n > 0 && ext_L >= 5) {
                            for (int j = 0; j < ext_n; ++j) {
                                drafts[k].push_back(ext[j]);
                                if (ext[j] == EOS) break;
                            }
                        }
                    }
                }
            }

            if (s.mtp_ready && !mtp_cell_done[k]) {
                e.mtp.select_slot(slot);
                if (e.mtp.anchor_ready) e.mtp.anchor_ready = false;
                else mtp_kv_only(e, &s.last, e.mtp.h_prev, 1, false);
            }
            total_rows += 1 + (int)drafts[k].size();
        }

        if (total_rows == n) {
            step_plain(act, n);
            std::fflush(stdout);
            return;
        }

        int ids[16];
        int row_cursor = 0;
        for (int k = 0; k < n; ++k) {
            const int slot = act[k];
            const Slot& s = slots[slot];
            const int seg_n = 1 + (int)drafts[k].size();
            e.seg_slot[k] = slot;
            e.seg_pos[k] = (int)s.prefix.size();
            e.seg_row0[k] = row_cursor;
            e.seg_len[k] = seg_n;
            ids[row_cursor] = s.last;
            for (int j = 0; j < (int)drafts[k].size(); ++j) ids[row_cursor + 1 + j] = drafts[k][j];
            row_cursor += seg_n;
        }
        const double ts_fwd0 = now_s();
        const int T = row_cursor;
        const int saved = e.pos;
        e.pos = 0;
        e.batch_verify = true;
        e.batch_nsegs = n;
        e.forward(ids, T);
        e.batch_verify = false;
        e.pos = saved;
        const double ts_log0 = now_s();
        e.logits(0, T);

        const Slot& first = slots[act[0]];
        bool all_greedy = first.temperature <= 0.f;
        bool all_sampled = !all_greedy;
        for (int k = 1; k < n; ++k) {
            const Slot& s = slots[act[k]];
            all_greedy &= s.temperature <= 0.f;
            all_sampled &= s.temperature == first.temperature && s.top_p == first.top_p &&
                           s.min_p == first.min_p && s.top_k == first.top_k;
        }
        int am[16];
        if (all_greedy) e.argmax_rows(T, am);
        else if (all_sampled) sampler.prepare(e, T, first.temperature, first.top_p, first.min_p, first.top_k);
        const double ts_post0 = now_s();

        for (int k = 0; k < n; ++k) {
            const int slot = act[k];
            Slot& s = slots[slot];
            const int r0 = e.seg_row0[k];
            const int K = (int)drafts[k].size();
            const int old_last = s.last;
            const int rem_toks = std::min(s.limit - s.emitted, e.max_ctx - 1 - (int)s.prefix.size());

            // Lossless Target Direct Sample Match: evaluate target rows in order so RNG consumption
            // and emitted tokens match plain decode identically.
            int n_acc = 0;
            int bonus = -1;
            strata::core::SlotHold sim_hold = s.hold;
            int sim_emitted = s.emitted;
            for (int j = 0; j <= K; ++j) {
                const int r = r0 + j;
                const int t_j = all_greedy ? am[r]
                    : all_sampled ? sampler.sample_row(e, r, scratch, s.temperature, s.top_p, s.min_p, s.top_k, s.rng)
                    : pick(s, r);
                if (j < K && t_j == drafts[k][j] && drafts[k][j] != EOS && (n_acc + 1) < rem_toks) {
                    strata::core::slot_hold_emitted(sim_hold, drafts[k][j]);
                    ++sim_emitted;
                    if (strata::core::slot_hold_reached(sim_hold, sim_emitted, s.limit)) {
                        bonus = t_j;
                        break;
                    }
                    ++n_acc;
                } else {
                    bonus = t_j;
                    break;
                }
            }

            ncx::launch_gdp_commit(e.mtp.gdp_commit_for(slot, r0), e.mtp.n_gdp_commit, n_acc + 1, e.gdp_heads(), -1e30f, e.st);
            s.prefix.push_back(old_last);
            for (int j = 0; j < n_acc; ++j) s.prefix.push_back(drafts[k][j]);

            ++s.spec_cycles;
            s.spec_rows += (uint64_t)T;
            s.spec_drafted += (uint64_t)K;
            s.spec_accepted += (uint64_t)n_acc;
            s.spec_emitted += (uint64_t)(n_acc + 1);
            s.t_draft += (ts_fwd0 - ts_dr0);
            s.t_fwd += (ts_log0 - ts_fwd0);
            s.t_log += (ts_post0 - ts_log0);

            if (cancelled[slot].load() >= s.admission) {
                finish(slot, "cancel");
                continue;
            }

            const char* why = nullptr;
            int newly_emitted[16];
            int n_em = 0;
            for (int j = 0; j < n_acc && !why; ++j) {
                const int tok = drafts[k][j];
                newly_emitted[n_em++] = tok;
                s.hist.push_back(tok);
                s.look.note_committed(s.hist, tok);
                why = emit(slot, tok);
            }
            if (!why) {
                newly_emitted[n_em++] = bonus;
                s.hist.push_back(bonus);
                s.look.note_committed(s.hist, bonus);
                why = emit(slot, bonus);
            }
            if (n_em > 0) e.mtp_note_tokens(newly_emitted, n_em);

            e.mtp.select_slot(slot);
            if (!was_mtp_ready[k]) e.mtp.reset_ring((int)s.prefix.size() - 1);
            CK(cudaMemcpyAsync(e.mtp.h_prev, e.d_final_h + (size_t)(r0 + n_acc) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, e.st));
            s.mtp_ready = true;
            if (!why && n_acc > 0) {
                int kt[16];
                for (int j = 0; j < n_acc; ++j) kt[j] = drafts[k][j];
                kt[n_acc] = bonus;
                mtp_kv_only(e, kt, e.d_final_h + (size_t)r0 * H, n_acc + 1, /*save_last_anchor=*/true);
            } else {
                if (n_acc > 0) mtp_kv_only(e, drafts[k].data(), e.d_final_h + (size_t)r0 * H, n_acc, /*save_last_anchor=*/false);
                e.mtp.anchor_ready = false;
            }
            s.t_post += (now_s() - ts_post0);
            if (why) finish(slot, why);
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
        if (e.mtp.loaded) e.mtp.select_slot(i);
        if (want_ram) {
            if (prev_cache && !was_parked && !s.prefix.empty() && conv_park)
                conv_park(i, s.prefix, s.turn, s.prompt_len, ram.id);
            s.prefix.clear();
            s.hist.clear();
            s.turn = {};
            s.prompt_len = 0;
            s.mtp_ready = false;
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
            if (e.mtp.loaded) e.mtp.reset_ring(reused);
        } else if (prefix_match > 0) {
            reused = prefix_match;
            if (e.mtp.loaded && (!s.mtp_ready || e.mtp.mpos != reused - 1)) {
                s.mtp_ready = false;
                e.mtp.reset_ring(reused);
            }
        } else if (turn_match > 0) {
            ncx_ckpt_restore(e, s.turn, false, i);
            reused = turn_match;
            s.mtp_ready = false;
            if (e.mtp.loaded) e.mtp.reset_ring(reused);
        } else if (!stopped()) {
            if (prev_cache && !was_parked && !s.prefix.empty() && conv_park)
                conv_park(i, s.prefix, s.turn, s.prompt_len, 0);
            s.prefix.clear();
            s.hist.clear();
            s.turn = {};
            s.prompt_len = 0;
            s.mtp_ready = false;
            if (e.mtp.loaded) e.mtp.reset_ring(0);
            e.trim_slot(i, std::min(n, quantum));
            e.clear_slot(i);
        }
        if (e.mtp.loaded && g_serve_spec && n > reused)
            e.mtp_note_tokens(ids.data() + reused, n - reused);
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
        s.spec_cycles = 0; s.spec_drafted = 0; s.spec_accepted = 0; s.spec_emitted = 0; s.spec_rows = 0;
        s.t_draft = 0; s.t_fwd = 0; s.t_log = 0; s.t_post = 0;
        s.m_hits0 = e.tier.hits; s.m_miss0 = e.tier.misses;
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
            const int automatic = running ? concurrent_cap : solo_cap;
            const int window_cap = std::max(quantum, borrow_limit < 0 ? automatic : borrow_limit);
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
            const int old_pos = e.pos;
            const uint64_t h0 = e.tier.hits, m0 = e.tier.misses;
            e.forward(ids.data() + e.pos, chunk);
            hits += e.tier.hits - h0;
            misses += e.tier.misses - m0;
            if (e.mtp.loaded && g_serve_spec && !stopped()) {
                e.mtp.select_slot(i);
                mtp_prefill_chunk(e, ids.data(), old_pos, chunk, n, s.mtp_ready, e.d_final_h);
            }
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
        else if (limit) {
            const int t0 = pick(s, 0);
            s.hist = s.prefix;
            s.look.reset(s.hist, 3);
            s.hist.push_back(t0);
            s.look.note_committed(s.hist, t0);
            if (e.mtp.loaded && g_serve_spec) e.mtp_note_tokens(&t0, 1);
            why = emit(i, t0);
        }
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
