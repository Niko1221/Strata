// Included from prefill.cpp in the Q4S host route implementation.
inline bool is_q4s_layer(const kernels::cpu::ExpertLayout& lay, int64_t l) {
    return lay.native && size_t(l) < lay.fmt.size() && lay.fmt[size_t(l)].gu_type == core::kNativeTypeQ4s;
}

// A prediction is only a source of weight pointers. The original router,
// cache loan and CPU selection still decide exactly which experts to run.
struct Q4sPrefetch {
    static constexpr int max_experts = q4s_prompt::experts;
    static constexpr int ahead_limit = 44;
    static constexpr int pack_only = 32;
    static constexpr int wide_limit = 24;
    static constexpr int max_merge = 4;
    static constexpr size_t join_budget = 40 * q4s_prompt::MiB;
    using Scores = std::array<uint8_t, max_experts>;

    Scores* recent = nullptr;
    std::array<const uint8_t*, max_experts> weight{}, packed{};
    std::array<int, max_experts> wait_for{};
    std::optional<sycl::event> last, prefix;
    std::vector<sycl::event> demand;
    std::array<bool, max_experts> initial{};
    std::unique_ptr<StagerDone> pending;
    std::vector<std::pair<int, int>> speculative;
    bool short_chunk = false, wide = false;
    int layer = -1;
    int staged = 0;

    template<class M, class Layout>
    void start(M& m, const Layout& lay, int l, int64_t tokens, bool stream_all) {
        layer = l;
        auto& state = m.q4s_stage;
        short_chunk = state.enabled && state.slots.active() && tokens >= 512 && tokens <= 2048;
        wide = state.enabled && tokens >= 3072 && tokens <= 4096 && m.T == 4096;
        const bool legacy = !state.enabled && m.q4s_tail && tokens >= 512 && tokens <= 2048;
        if ((!short_chunk && !wide && !legacy) || l < 0 || l >= m.g->n_layers || stream_all || !lay.sk || !is_q4s_layer(lay, l) ||
            m.pp || m.f16_io || !m.cache || !m.host_res || !m.src || !m.stager ||
            !m.cs->is_in_order() || !m.copy || !m.copy->is_in_order() ||
            !strata::is_copy_engine_queue(m.copy) || strata::direct_l0_copy_active() ||
            !qwen4_bmg::partial_q4s()) {
            short_chunk = wide = false;
            return;
        }
        if (m.q4s_recent.size() != size_t(m.g->n_layers)) m.q4s_recent.resize(m.g->n_layers);
        recent = &m.q4s_recent[size_t(l)];
        if (wide && state.stage_read) {
            // The next layer can reuse the staging slots only after the
            // last consumer on the compute queue, even for a wrong guess.
            m.copy->ext_oneapi_submit_barrier({*state.stage_read});
            state.stage_read.reset();
        }
        if (wide || short_chunk) state.next(l, *m.copy);
        const size_t base = size_t(l) * max_experts;
        const size_t pitch = wide ? size_t(MAXBLOB()) : m.q4s_pitch;
        std::array<int, max_experts> ids;
        int count = 0;
        for (int e = 0; e < max_experts; ++e) {
            if (m.host_res[base + e] >= 0 || (!m.q4s_saved.empty() && m.q4s_saved[base + e] >= 0)) {
                if (short_chunk) state.slots.release(l, e);
                continue;
            }
            if (!(*recent)[e] || size_t(lay.blob_bytes(l, e)) > pitch) continue;
            if (short_chunk) {
                if (auto* slot = state.slots.find(l, e)) {
                    weight[e] = slot;
                    initial[e] = true;
                    continue;
                }
            }
            ids[count++] = e;
        }
        const int limit = wide ? std::min(stage_slots(), wide_limit) :
                          tokens <= 768 ? 24 : short_chunk ? ahead_limit : int(q4s_lookahead);
        int n = std::min({count, limit, m.stager->kRing});
        if (!n) return;
        const int extra = short_chunk ? pack_only : 0;
        std::partial_sort(ids.begin(), ids.begin() + std::min(count, n + extra), ids.begin() + count, [&](int a, int b) {
            return (*recent)[a] != (*recent)[b] ? (*recent)[a] > (*recent)[b] : a < b;
        });
        std::array<uint8_t*, max_experts> targets{};
        q4s_prompt::Region bank;
        if (short_chunk) bank = state.slots.bank(l);
        for (int j = 0; j < n; ++j) {
            const int e = ids[j];
            if (wide) {
                targets[j] = m.stage_dev[j];
                m.pp_tracker.note_stg_slot(j);
                ++staged;
            } else if (short_chunk) {
                const size_t size = lay.blob_bytes(l, e);
                // The most popular experts frequently move into the decode
                // cache. Keep the secondary cache for the next ranks.
                if (j >= 8) targets[j] = state.slots.reserve(l, e, size);
                if (!targets[j]) targets[j] = bank.take((size + 255) & ~size_t(255));
                if (!targets[j]) { n = j; break; }
            } else {
                targets[j] = m.q4s_tail + ((l % 2) * q4s_lookahead + j) * pitch;
            }
        }
        if (!n) return;
        std::vector<Stager::Job> jobs;
        jobs.reserve(n + extra);
        for (int j = 0; j < std::min({count, n + extra, m.stager->kRing}); ++j) {
            const int e = ids[j];
            const size_t bytes = lay.blob_bytes(l, e);
            uint8_t* target = state.enabled ? state.reserve(bytes) : nullptr;
            if (j >= n) {
                if (!target) break;
                speculative.emplace_back(j, e);
            }
            jobs.push_back({nullptr, bytes, m.src, l, e, nullptr, target, state.enabled});
        }
        m.stager->start(std::move(jobs));
        StagerDone finish{m.stager.get()};
        size_t sent = 0;
        for (int j = 0; j < n;) {
            const auto* src = m.stager->wait(j);
            size_t bytes = m.stager->jobs[j].bytes;
            int end = j + 1;
            while (short_chunk && end < n && end < j + max_merge && m.stager->jobs[j].target) {
                const auto& next = m.stager->jobs[end];
                if (next.target != src + bytes || targets[end] != targets[j] + bytes) break;
                m.stager->wait(end++);
                bytes += next.bytes;
            }
            last = m.copy->memcpy(targets[j], src, bytes);
            sent += bytes;
            if (short_chunk && sent <= join_budget) prefix = last;
            for (; j < end; ++j) {
                weight[ids[j]] = targets[j];
                initial[ids[j]] = short_chunk && sent <= join_budget;
                m.stager->issued_one(j, m.copy);
            }
        }
        if (!speculative.empty()) {
            // These jobs use a different part of the pinned bank. Do not
            // delay the compute queue to finish an unused speculation.
            pending = std::make_unique<StagerDone>();
            pending->st = finish.st;
            finish.st = nullptr;
        }
        static std::once_flag active;
        std::call_once(active, [] { std::fputs("strata prefill: Q4S prompt prefetch active\n", stderr); });
    }

    template<class M, class Layout>
    void finalize(M& m, const Layout& lay, int l, const std::vector<int32_t>& experts, const std::vector<int32_t>& counts) {
        // Finish cancels unclaimed work and waits for claimed jobs before
        // the stager can be reused. Consume only completed host panels.
        if (pending) {
            pending.reset();
            for (auto [job, e] : speculative)
                if (m.stager->ready[job].load(std::memory_order_acquire)) packed[e] = m.stager->jobs[job].target;
        }
        if (!recent) return;
        size_t need = 0;
        for (auto& score : *recent) score >>= 1;
        for (int e : experts) {
            (*recent)[e] += 16 + std::min(32, counts[e]);
            if (short_chunk && (m.q4s_saved.empty() || m.q4s_saved[size_t(l) * max_experts + e] < 0))
                need += size_t(lay.blob_bytes(l, e));
        }
        if (short_chunk) m.q4s_stage.slots.observe(l, need);
    }
};

// Plan only actual GPU experts. An average below four entries would
// switch the native kernel's arithmetic, so preserve those batch cuts.
struct Q4sBatches {
    using Experts = std::vector<int32_t>;
    static constexpr size_t wide_batch = 40;
    static constexpr size_t min_rows = 4;
    std::array<uint8_t*, q4s_prompt::experts> target{};
    Experts prefix;
    int issued = 0;
    bool complete = false, reorder = false;

    template<class M, class Layout, class Retained>
    bool plan(M& m, const Layout& lay, Q4sPrefetch& ahead, Retained retained, int l, int64_t tokens,
              const Experts& resident, Experts& streamed, size_t& batch) {
        if ((!ahead.short_chunk && !ahead.wide) || !m.gemm.scratch() || m.gemm.scratch_elems() <= 0 ||
            !m.GU || !m.q4s_act || m.fused_bufs) return false;
        size_t largest = 0;
        auto valid = [&](const Experts& exps, size_t step) {
            for (size_t i = 0; i < exps.size(); i += step) {
                const size_t end = std::min(i + step, exps.size());
                size_t rows = 0;
                for (size_t j = i; j < end; ++j) rows += m.cnt[exps[j]];
                if (rows < (end - i) * min_rows) return false;
                largest = std::max(largest, rows);
            }
            return true;
        };
        const bool can_group = valid(streamed, batch) && valid(resident, q4s_prompt::experts);
        if (ahead.wide && (!can_group || !valid(streamed, wide_batch))) return false;

        // The gate/up and activation buffers are sized for all routes,
        // but each launch consumes only the beginning of those buffers.
        // Keep the prefix covering the largest batch (rounded up).
        size_t at = 0;
        auto place = [&](q4s_prompt::Region slab) {
            for (; at < streamed.size(); ++at) {
                const int e = streamed[at];
                if (retained(e)) continue;
                target[e] = slab.take((size_t(lay.blob_bytes(l, e)) + 255) & ~size_t(255));
                if (!target[e]) break;
            }
        };
        place({reinterpret_cast<uint8_t*>(m.gemm.scratch()), size_t(m.gemm.scratch_elems()) * sizeof(uint16_t)});
        if (ahead.wide) {
            const size_t routes = size_t(tokens) * K, capacity = size_t(m.T) * K;
            if (largest > routes || routes > capacity) return false;
            place(q4s_prompt::batch_tail(m.GU, capacity, kFF2, routes, largest));
            place(q4s_prompt::batch_tail(m.q4s_act, capacity, kFF, routes, largest));
            for (int j = ahead.staged; j < stage_slots() && at != streamed.size(); ++j) {
                m.pp_tracker.note_stg_slot(j);
                place({m.stage_dev[j], size_t(MAXBLOB())});
            }
            if (at != streamed.size()) return false;
            batch = wide_batch;
            complete = true;
            return true;
        }
        complete = at == streamed.size();
        reorder = complete && can_group;
        if (reorder) {
            Experts rest;
            for (int e : streamed)
                (retained(e) && (ahead.initial[e] || !ahead.weight[e]) ? prefix : rest).push_back(e);
            if (!prefix.empty() && valid(rest, q4s_prompt::experts)) {
                // The same density check also covers the expanded first call.
                size_t rows = 0;
                for (int e : resident) rows += m.cnt[e];
                for (int e : prefix) rows += m.cnt[e];
                if (rows >= (resident.size() + prefix.size()) * min_rows) streamed.swap(rest);
                else prefix.clear();
            } else prefix.clear();
        }
        return can_group;
    }

    template<class M, class Layout>
    void upload(M& m, const Layout& lay, int l, Q4sPrefetch& ahead, Experts& streamed, size_t& batch) {
        // Join only adjacent spans, in issue order. A late CPU panel can
        // already be in the pinned bank and has no stager job number.
        Experts pending;
        for (int e : streamed) if (target[e]) pending.push_back(e);
        for (size_t i = 0; i < pending.size();) {
            const int e = pending[i];
            int first = issued;
            const auto* host = ahead.packed[e] ? ahead.packed[e] : m.stager->wait(issued++);
            auto* device = target[e];
            size_t bytes = lay.blob_bytes(l, e);
            const int serial = int(ahead.demand.size()) + 1;
            ahead.wait_for[e] = serial;
            ahead.weight[e] = device;
            size_t next = i + 1;
            while (!ahead.packed[e] && next < pending.size() && next < i + Q4sPrefetch::max_merge) {
                const int g = pending[next];
                if (ahead.packed[g] || target[g] != device + bytes) break;
                const auto& job = m.stager->jobs[issued];
                if (!m.stager->jobs[first].target || job.target != host + bytes) break;
                m.stager->wait(issued++);
                bytes += job.bytes;
                ahead.wait_for[g] = serial;
                ahead.weight[g] = target[g];
                ++next;
            }
            ahead.demand.push_back(m.copy->memcpy(device, host, bytes));
            while (first < issued) m.stager->issued_one(first++, m.copy);
            i = next;
        }
        if (!reorder || streamed.size() < 2) return;
        // The first batch leaves a short tail. Run its experts together
        // after the last required DMA to avoid two underfilled launches.
        batch = streamed.size();
    }
};
