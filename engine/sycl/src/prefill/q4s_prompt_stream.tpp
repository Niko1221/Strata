// Included from prefill.cpp in the Q4S host route implementation.
inline bool is_q4s_layer(const kernels::cpu::ExpertLayout& lay, int64_t l) {
    return lay.native && size_t(l) < lay.fmt.size() && lay.fmt[size_t(l)].gu_type == core::kNativeTypeQ4s;
}

// A prediction is only a source of weight pointers. The original router,
// cache loan and CPU selection still decide exactly which experts to run.
struct Q4sPrefetch {
    static constexpr int max_experts = q4s_prompt::experts;
    static constexpr int wide_limit = 24;
    static constexpr int max_merge = 4;
    using Scores = std::array<uint8_t, max_experts>;

    Scores* recent = nullptr;
    std::array<const uint8_t*, max_experts> weight{};
    std::array<int, max_experts> wait_for{};
    std::optional<sycl::event> last;
    std::vector<sycl::event> demand;
    bool wide = false;
    int staged = 0;

    template<class M, class Layout>
    void start(M& m, const Layout& lay, int l, int64_t tokens, bool stream_all) {
        auto& state = m.q4s_stage;
        wide = state.enabled && tokens >= 3072 && tokens <= 4096 && m.T == 4096;
        if (!wide || l < 0 || l >= m.g->n_layers || stream_all || !lay.sk || !is_q4s_layer(lay, l) ||
            m.pp || m.f16_io || !m.cache || !m.host_res || !m.src || !m.stager ||
            !m.cs->is_in_order() || !m.copy || !m.copy->is_in_order() ||
            !strata::is_copy_engine_queue(m.copy) || strata::direct_l0_copy_active() ||
            !qwen4_bmg::partial_q4s()) {
            wide = false;
            return;
        }
        if (m.q4s_recent.size() != size_t(m.g->n_layers)) m.q4s_recent.resize(m.g->n_layers);
        recent = &m.q4s_recent[size_t(l)];
        if (state.stage_read) {
            // The next layer can reuse the staging slots only after the
            // last consumer on the compute queue, even for a wrong guess.
            m.copy->ext_oneapi_submit_barrier({*state.stage_read});
            state.stage_read.reset();
        }
        state.next(l, *m.copy);
        const size_t base = size_t(l) * max_experts;
        const size_t pitch = size_t(MAXBLOB());
        std::array<int, max_experts> ids;
        int count = 0;
        for (int e = 0; e < max_experts; ++e) {
            if (m.host_res[base + e] >= 0 || (!m.q4s_saved.empty() && m.q4s_saved[base + e] >= 0)) {
                continue;
            }
            if (!(*recent)[e] || size_t(lay.blob_bytes(l, e)) > pitch) continue;
            ids[count++] = e;
        }
        const int limit = std::min(stage_slots(), wide_limit);
        int n = std::min({count, limit, m.stager->kRing});
        if (!n) return;
        std::partial_sort(ids.begin(), ids.begin() + n, ids.begin() + count, [&](int a, int b) {
            return (*recent)[a] != (*recent)[b] ? (*recent)[a] > (*recent)[b] : a < b;
        });
        std::array<uint8_t*, max_experts> targets{};
        for (int j = 0; j < n; ++j) {
            targets[j] = m.stage_dev[j];
            m.pp_tracker.note_stg_slot(j);
        }
        staged = n;
        std::vector<Stager::Job> jobs;
        jobs.reserve(n);
        for (int j = 0; j < n; ++j) {
            const int e = ids[j];
            const size_t bytes = lay.blob_bytes(l, e);
            uint8_t* target = state.reserve(bytes);
            jobs.push_back({nullptr, bytes, m.src, l, e, nullptr, target, true});
        }
        m.stager->start(std::move(jobs));
        StagerDone finish{m.stager.get()};
        for (int j = 0; j < n; ++j) {
            const auto* src = m.stager->wait(j);
            last = m.copy->memcpy(targets[j], src, m.stager->jobs[j].bytes);
            weight[ids[j]] = targets[j];
            m.stager->issued_one(j, m.copy);
        }
        static std::once_flag active;
        std::call_once(active, [] { std::fputs("strata prefill: Q4S prompt prefetch active\n", stderr); });
    }

    void finalize(const std::vector<int32_t>& experts, const std::vector<int32_t>& counts) {
        if (!recent) return;
        for (auto& score : *recent) score >>= 1;
        for (int e : experts) {
            (*recent)[e] += 16 + std::min(32, counts[e]);
        }
    }
};

// Plan only actual GPU experts. An average below four entries would
// switch the native kernel's arithmetic, so preserve those batch cuts.
struct Q4sBatches {
    using Experts = std::vector<int32_t>;
    static constexpr size_t wide_batch = 40;
    static constexpr size_t min_rows = 4;
    std::array<uint8_t*, q4s_prompt::experts> target{};
    int issued = 0;

    template<class M, class Layout, class Retained>
    bool plan(M& m, const Layout& lay, Q4sPrefetch& ahead, Retained retained, int l, int64_t tokens,
              const Experts& resident, Experts& streamed, size_t& batch) {
        if (!ahead.wide || !m.gemm.scratch() || m.gemm.scratch_elems() <= 0 ||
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
        if (!can_group || !valid(streamed, wide_batch)) return false;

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
        return true;
    }

    template<class M, class Layout>
    void upload(M& m, const Layout& lay, int l, Q4sPrefetch& ahead, const Experts& streamed) {
        // Join only adjacent spans, in issue order.
        Experts pending;
        for (int e : streamed) if (target[e]) pending.push_back(e);
        for (size_t i = 0; i < pending.size();) {
            const int e = pending[i];
            int first = issued;
            const auto* host = m.stager->wait(issued++);
            auto* device = target[e];
            size_t bytes = lay.blob_bytes(l, e);
            const int serial = int(ahead.demand.size()) + 1;
            ahead.wait_for[e] = serial;
            ahead.weight[e] = device;
            size_t next = i + 1;
            while (next < pending.size() && next < i + Q4sPrefetch::max_merge) {
                const int g = pending[next];
                if (target[g] != device + bytes) break;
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
    }
};
