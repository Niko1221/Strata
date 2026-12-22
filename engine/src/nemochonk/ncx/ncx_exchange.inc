// NCX_EXCHANGE=1: card <-> RAM exchange of the routed experts, for a card and RAM tiers that together hold the experts only without duplicates.
// The RAM tiers (pinned, then ordinary pageable) start with the experts that are not on the card. The pool overwrites the least recently used slot on a miss
// (pick_victim). Without a RAM copy, the expert that leaves must be read from the pack file again later. Here the slots that are about to be overwritten are
// copied back to RAM AHEAD of their eviction, on a stream of their own, into
//   a. the RAM place of an expert that is on the card and not about to leave it (its copy is redundant), else
//   b. the RAM place of the least fetched expert that is not on the card, if it is fetched less than the one that leaves (it then lives only in the file).
// The file keeps every expert: a save that was not issued in time only costs a file read. Lists are built once per step, so a place or a slot touched by a
// copy of the current step is never reused in that step. Decode only: a prefill waits for every save first (pp_begin).

void Engine::xch_init(size_t total_experts) {
    Tier& t = tier;
    Xch& x = xch;
    if (!std::getenv("NCX_EXCHANGE") || std::atoi(std::getenv("NCX_EXCHANGE")) == 0) return;
    const char* why = t.direct_pin ? "direct-mapped pinned RAM is on"
                      : pool_elastic ? "the expert pool is elastic"
                      : (t.pin_bytes == 0 && t.pageable_bytes == 0) ? "no RAM tier" : nullptr;
    if (why) { std::fprintf(stderr, "[ncx] exchange off: %s\n", why); return; }
    if (t.pageable_off.empty()) t.pageable_off.assign(total_experts, -1);
    for (size_t g = 0; g < total_experts; ++g) x.sizes.push_back(pack.experts[g].bytes);
    std::sort(x.sizes.begin(), x.sizes.end());
    x.sizes.erase(std::unique(x.sizes.begin(), x.sizes.end()), x.sizes.end());
    if (x.sizes.size() > 64) { std::fprintf(stderr, "[ncx] exchange off: %zu different slab sizes\n", x.sizes.size()); return; }
    const size_t nc = x.sizes.size();
    x.place_of.assign(total_experts, -1);
    for (size_t g = 0; g < total_experts; ++g) {
        const bool pin = t.pin_off[g] >= 0;
        if (!pin && t.pageable_off[g] < 0) continue;
        x.place_of[g] = (int)x.places.size();
        x.places.push_back({(int)g, !pin, xch_cls(pack.experts[g].bytes), pin ? t.pin_off[g] : t.pageable_off[g], 0});
    }
    x.slot_cls.resize((size_t)t.nhot);
    for (int s = 0; s < t.nhot; ++s) x.slot_cls[(size_t)s] = xch_cls(t.slot_cap[(size_t)s]);
    x.slot_seq.assign((size_t)t.nslots, 0);
    x.exp_seq.assign(total_experts, 0);
    x.tail_tok.assign((size_t)t.nhot, 0);
    x.miss_avg.assign(nc, 2.f);
    x.miss_now.assign(nc, 0);
    x.dup[0].resize(nc); x.dup[1].resize(nc); x.cold.resize(nc);
    x.score.resize(total_experts);
    for (size_t i = 0; i < total_experts; ++i) x.score[i] = pack.experts[i].p_hit * 2560.0f;
    CK(cudaStreamCreateWithFlags(&x.stx, cudaStreamNonBlocking));
    for (int i = 0; i < Xch::NX; ++i) CK(cudaEventCreateWithFlags(&x.ev[i], cudaEventDisableTiming));
    CK(cudaMallocHost(&x.stage, (size_t)Xch::NX * t.slot_bytes));
    int dev = 0;
    CK(cudaGetDevice(&dev));
    x.worker = std::thread([this, dev]() {  // saves that end in the pageable tier: staging buffer -> place
        CK(cudaSetDevice(dev));
        for (;;) {
            Xch::Job j;
            {
                std::unique_lock<std::mutex> lk(xch.mu);
                xch.cv.wait(lk, [&] { return xch.quit || !xch.jobs.empty(); });
                if (xch.jobs.empty()) return;
                j = xch.jobs.front();
                xch.jobs.pop_front();
            }
            CK(cudaEventSynchronize(xch.ev[j.idx]));
            std::memcpy(tier.h_pageable.data() + j.off, xch.stage + (size_t)j.idx * tier.slot_bytes, j.bytes);
            xch.done[j.idx].store(true, std::memory_order_release);
        }
    });
    x.on = true;
    size_t only_file = 0, twice = 0;
    for (size_t g = 0; g < total_experts; ++g) { only_file += x.place_of[g] < 0 && t.res[g] < 0; twice += x.place_of[g] >= 0 && t.res[g] >= 0; }
    std::fprintf(stderr, "[ncx] exchange on: pinned RAM %.2f GiB, pageable RAM %.2f GiB, %d slots on the card, %zu slab sizes; %zu of %zu experts only in the file, %zu both on the card and in RAM\n",
                 t.pin_bytes / 1073741824.0, t.pageable_bytes / 1073741824.0, t.nhot, nc, only_file, total_experts, twice);
}

// a copy to the card is about to read expert g from its RAM place and to overwrite `slot`
void Engine::xch_fetch(int g, int slot, cudaStream_t cs) {
    Xch& x = xch;
    if (slot < tier.nhot) {
        ++x.miss_now[(size_t)x.slot_cls[(size_t)slot]];
        if (x.slot_seq[(size_t)slot]) { xch_after(x.slot_seq[(size_t)slot], cs); x.slot_seq[(size_t)slot] = 0; }
    }
    if (const int p = x.place_of[(size_t)g]; p >= 0) {
        x.places[(size_t)p].read_tok = x.tok;
        if (x.exp_seq[(size_t)g]) {
            if (x.places[(size_t)p].warm) xch_host_wait(x.exp_seq[(size_t)g]);
            else xch_after(x.exp_seq[(size_t)g], cs);
            x.exp_seq[(size_t)g] = 0;
        }
    }
    x.score[(size_t)g] += 1.f;
    if (++x.n_fetch >= 20000) { for (float& v : x.score) v *= 0.5f; x.n_fetch = 0; }  // about 256 generated tokens
}

// the CPU is about to compute expert g from its RAM place: the bytes must be there, and the place is not reused in this step (every CPU job ends with its layer)
void Engine::xch_cpu(int g) {
    Xch& x = xch;
    const int p = x.place_of[(size_t)g];
    if (p >= 0) {
        x.places[(size_t)p].read_tok = x.tok;
        if (x.exp_seq[(size_t)g]) { xch_host_wait(x.exp_seq[(size_t)g]); x.exp_seq[(size_t)g] = 0; }
    }
    x.score[(size_t)g] += 1.f;
}

int Engine::xch_cls(uint32_t bytes) const { return (int)(std::lower_bound(xch.sizes.begin(), xch.sizes.end(), bytes) - xch.sizes.begin()); }

// a copy that reads or overwrites what save `seq` works on runs after it
void Engine::xch_after(uint64_t seq, cudaStream_t cs) {
    Xch& x = xch;
    if (seq == 0 || seq + Xch::NX <= x.seq) return;  // its ring entry was reused: complete
    CK(cudaStreamWaitEvent(cs, x.ev[seq % Xch::NX], 0));
}
void Engine::xch_host_wait(uint64_t seq) {  // the bytes of save `seq` are in their place
    Xch& x = xch;
    if (seq == 0 || seq + Xch::NX <= x.seq) return;
    const int i = (int)(seq % Xch::NX);
    if (x.to_warm[i]) while (!x.done[i].load(std::memory_order_acquire)) std::this_thread::yield();
    else CK(cudaEventSynchronize(x.ev[i]));
}
void Engine::xch_drain() {  // every save has landed (before a prefill reads the RAM tiers from other threads)
    Xch& x = xch;
    if (!x.on) return;
    CK(cudaStreamSynchronize(x.stx));
    for (uint64_t s = x.seq > Xch::NX ? x.seq - Xch::NX + 1 : 1; s <= x.seq; ++s) xch_host_wait(s);
}

// start of a decode step, once the host has the router ids of the first MoE layer: every copy of the previous step has run
void Engine::xch_begin() {
    Xch& x = xch;
    Tier& t = tier;
    if (x.after_prefill) { CK(cudaStreamSynchronize(stc)); x.after_prefill = false; std::fill(x.miss_now.begin(), x.miss_now.end(), 0); }  // the slots a prefill borrowed were just restored: not misses
    ++x.tok;
    const size_t nc = x.sizes.size();
    for (size_t c = 0; c < nc; ++c) { x.miss_avg[c] = 0.9f * x.miss_avg[c] + 0.1f * (float)x.miss_now[c]; x.miss_now[c] = 0; x.dup[0][c].clear(); x.dup[1][c].clear(); }
    // the tail: the slots the next ~3 steps overwrite, per slot size, in the order of pick_victim (age weighted by the layer), or of pick_victim_heat when
    // the CPU serves the misses and the background promotions choose the victims
    const bool by_heat = cpool != nullptr && async_promo;
    static thread_local std::vector<std::vector<std::pair<double, int>>> by;
    by.resize(nc);
    for (auto& v : by) v.clear();
    for (int s = 0; s < t.nhot; ++s) {
        const int g = t.slot_g[(size_t)s];
        if (g < 0) continue;
        const double age = by_heat ? -(double)t.heat[(size_t)g] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)g].bytes) - 1e-18 * (double)t.last[(size_t)s]
                                   : (double)(t.clock > t.last[(size_t)s] ? t.clock - t.last[(size_t)s] : 0) * (double)layer_slot_inv_weight(g / NEXP);
        by[(size_t)x.slot_cls[(size_t)s]].push_back({-age, s});
    }
    x.todo.clear();
    x.todo_next = 0;
    for (size_t c = 0; c < nc; ++c) {
        auto& v = by[c];
        if (v.empty()) continue;
        const size_t w = std::min(v.size(), std::max<size_t>(1, std::min(v.size() / 2, (size_t)std::max(8.f, 3.f * x.miss_avg[c]))));
        std::partial_sort(v.begin(), v.begin() + (long)w, v.end());
        for (size_t i = 0; i < w; ++i) {
            const int s = v[i].second, g = t.slot_g[(size_t)s];
            x.tail_tok[(size_t)s] = x.tok;
            if (x.place_of[(size_t)g] < 0) x.todo.push_back({(float)i / (float)w, s, g, t.last[(size_t)s]});
        }
        for (size_t i = w; i < v.size(); ++i) {
            const int s = v[i].second, p = x.place_of[(size_t)t.slot_g[(size_t)s]];
            if (p >= 0) x.dup[x.places[(size_t)p].warm][(size_t)x.places[(size_t)p].cls].push_back({t.last[(size_t)s], p});
        }
    }
    for (int k = 0; k < 2; ++k) for (auto& d : x.dup[k]) std::sort(d.begin(), d.end());  // most recently used last: taken first
    std::sort(x.todo.begin(), x.todo.end(), [](const Xch::Todo& a, const Xch::Todo& b) { return a.rank < b.rank; });
    if (x.tok % 16 == 1) {  // the least fetched places, coldest last
        for (auto& v : x.cold) v.clear();
        for (size_t p = 0; p < x.places.size(); ++p) {
            const Xch::Place& q = x.places[p];
            if (q.owner >= 0 && t.res[(size_t)q.owner] < 0) x.cold[(size_t)q.cls].push_back({x.score[(size_t)q.owner], (int)p});
        }
        for (auto& v : x.cold) {
            const size_t n = std::min<size_t>(v.size(), 1024);
            std::partial_sort(v.begin(), v.begin() + (long)n, v.end());
            v.resize(n);
            std::reverse(v.begin(), v.end());
        }
    }
    const size_t layers = h_tab_meta.size() / (size_t)NEXP;
    x.per_layer = (x.todo.size() + layers - 1) / std::max<size_t>(1, layers);
}

int Engine::xch_place(int g) {  // a RAM place for expert g, or -1
    Xch& x = xch;
    Tier& t = tier;
    const uint32_t need = pack.experts[(size_t)g].bytes;
    const size_t nc = x.sizes.size(), c0 = (size_t)xch_cls(need);
    for (size_t c = c0; c < nc; ++c)
        for (int k = 0; k < 2; ++k) {
            auto& d = x.dup[k][c];
            while (!d.empty()) {
                const int p = d.back().second;
                d.pop_back();
                const Xch::Place& q = x.places[(size_t)p];
                const int s = q.owner >= 0 ? t.res[(size_t)q.owner] : -1;
                if (s >= 0 && s < t.nhot && q.read_tok < x.tok && x.tail_tok[(size_t)s] != x.tok) return p;
            }
        }
    for (size_t c = c0; c < nc; ++c) {
        auto& v = x.cold[c];
        while (!v.empty()) {
            const int p = v.back().second;
            const Xch::Place& q = x.places[(size_t)p];
            if (q.owner < 0 || t.res[(size_t)q.owner] >= 0 || q.read_tok >= x.tok) { v.pop_back(); continue; }
            if (x.score[(size_t)q.owner] >= x.score[(size_t)g]) break;
            v.pop_back();
            return p;
        }
    }
    return -1;
}

// after the misses of a layer have been issued: save a share of the tail
void Engine::xch_step() {
    Xch& x = xch;
    Tier& t = tier;
    for (size_t n = 0; n < x.per_layer && x.todo_next < x.todo.size();) {
        const Xch::Todo d = x.todo[x.todo_next++];
        if (t.slot_g[(size_t)d.slot] != d.g || t.last[(size_t)d.slot] != d.last || x.place_of[(size_t)d.g] >= 0) continue;  // used again or already gone
        const int p = xch_place(d.g);
        if (p < 0) continue;
        ++n;
        Xch::Place& q = x.places[(size_t)p];
        const uint32_t bytes = pack.experts[(size_t)d.g].bytes;
        const uint64_t seq = x.seq + 1;
        const int i = (int)(seq % Xch::NX);
        if (seq > Xch::NX) {  // the entry of save seq-NX is reused
            if (x.to_warm[i]) while (!x.done[i].load(std::memory_order_acquire)) std::this_thread::yield();
            else CK(cudaEventSynchronize(x.ev[i]));
        }
        x.seq = seq;
        // the place changes hands
        const int o = q.owner;
        if (o >= 0) { x.place_of[(size_t)o] = -1; (q.warm ? t.pageable_off : t.pin_off)[(size_t)o] = -1; }
        q.owner = d.g;
        x.place_of[(size_t)d.g] = p;
        (q.warm ? t.pageable_off : t.pin_off)[(size_t)d.g] = q.off;
        x.to_warm[i] = q.warm;
        x.done[i].store(!q.warm, std::memory_order_relaxed);
        uint8_t* dst = q.warm ? x.stage + (size_t)i * t.slot_bytes : t.h_pin + q.off;
        CK(cudaMemcpyAsync(dst, t.d_pool + t.slot_off[(size_t)d.slot], bytes, cudaMemcpyDeviceToHost, x.stx));
        CK(cudaEventRecord(x.ev[i], x.stx));
        x.slot_seq[(size_t)d.slot] = seq;
        x.exp_seq[(size_t)d.g] = seq;
        ++x.n_saved;
        if (q.warm) {
            { std::lock_guard<std::mutex> lk(x.mu); x.jobs.push_back({i, q.off, bytes}); }
            x.cv.notify_one();
        }
    }
}

// NCX_EXCHANGE_CHECK=1: at the end of a request every slab in RAM and on the card is compared with the file
void Engine::xch_check() {
    Xch& x = xch;
    Tier& t = tier;
    if (!x.on) return;
    static const bool want = std::getenv("NCX_EXCHANGE_CHECK") && std::atoi(std::getenv("NCX_EXCHANGE_CHECK")) != 0;
    if (!want) return;
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    xch_drain();
    std::atomic<size_t> bad_ram{0}, n_ram{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 8; ++k)
        th.emplace_back([&, k]() {
            std::vector<uint8_t> f(t.slot_bytes);
            for (size_t p = (size_t)k; p < x.places.size(); p += 8) {
                const Xch::Place& q = x.places[p];
                if (q.owner < 0) continue;
                const ncx::Expert& e = pack.experts[(size_t)q.owner];
                const bool idx_ok = x.place_of[(size_t)q.owner] == (int)p && (q.warm ? t.pageable_off : t.pin_off)[(size_t)q.owner] == q.off && (q.warm ? t.pin_off : t.pageable_off)[(size_t)q.owner] < 0;
                if (!pack.pread_expert(e, f.data()) || !idx_ok || std::memcmp(f.data(), (q.warm ? t.h_pageable.data() : t.h_pin) + q.off, e.bytes) != 0) ++bad_ram;
                ++n_ram;
            }
        });
    for (auto& a : th) a.join();
    size_t bad_card = 0, n_card = 0;
    std::vector<uint8_t> f(t.slot_bytes), c(t.slot_bytes);
    for (int s = 0; s < t.nhot; ++s) {
        const int g = t.slot_g[(size_t)s];
        if (g < 0) continue;
        const ncx::Expert& e = pack.experts[(size_t)g];
        CK(cudaMemcpy(c.data(), t.d_pool + t.slot_off[(size_t)s], e.bytes, cudaMemcpyDeviceToHost));
        if (t.res[(size_t)g] != s || !pack.pread_expert(e, f.data()) || std::memcmp(f.data(), c.data(), e.bytes) != 0) ++bad_card;
        ++n_card;
    }
    std::fprintf(stderr, "[ncx] exchange check: RAM %zu slabs, %zu wrong; card %zu slabs, %zu wrong (%llu saves so far)\n", n_ram.load(), bad_ram.load(), n_card, bad_card, (unsigned long long)x.n_saved);
}
