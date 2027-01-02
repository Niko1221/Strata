// Included inside ExpertSlices: one owner of the existing expert cache metadata.
// The T1 worker is drained before a window is submitted, and vice versa.
// Supports Plan 3 R3 (micro-wave overlapped staging+H2D), R4 (unpinned-first CPU routing),
// S2-SSD/S3 (RAM-first + SSD-as-landed CPU compute & VRAM->RAM put-back),
// T3 (2-deep CPU job ring queue + dual-group staggered verify with 0.6-3.0x runtime guard),
// and X1 (grouped CUDA1 peer launch + graceful CPU fallback).
struct WindowLayer {
    WindowMailbox* host=nullptr;
    WindowMailbox* host_b=nullptr;     ///< Plan 3 T3: group B mailbox
    WindowExperts device;
    cpu::NativeFmt cpu_fmt{};
    uint64_t base[3]={}; std::size_t stride[3]={};
    int block=-1, pool=-1;
    std::atomic<uint32_t> served{0};
    std::atomic<uint32_t> served_b{0}; ///< Plan 3 T3: group B served epoch
    int32_t last_ids[kWindowEntries]={};
    int last_tokens=0;
    ~WindowLayer() {
        if(device.index_b)cudaFree(device.index_b);
        if(device.index)cudaFree(device.index);
        if(host_b)cudaFreeHost(host_b);
        if(host)cudaFreeHost(host);
    }
};
struct WindowCpu {
    // Plan 3 T3: 2-deep CPU job ring queue with dual mapped host buffers so Group B (or the next layer)
    // can enqueue while Group A is computing, never colliding or hitting "queue busy".
    struct JobSlot {
        WindowLayer* layer=nullptr;
        WindowMailbox* mb=nullptr;
        float* host_buf=nullptr;
        uint32_t epoch=0;
        int tokens=0, count=0;
        int stage_width=kWindowStage;
        int group_id=0;
        bool ssd_jobs=false;
        int expert_ids[kWindowEntries]={};
        CpuExperts::WindowJob jobs[kWindowEntries];
    };
    std::thread thread;
    std::mutex mutex;
    std::condition_variable cv;
    JobSlot queue[2];
    int q_head=0, q_tail=0, q_count=0;
    struct Balance { int limit=0,samples=0,late=0; } balance[kWindowTokens+1];
    // Balance measured CPU and GPU branch times when assigning cache misses.
    strata::hy4_flash::PcieModel cost{};
    std::atomic<double> cpu_ms{0.0};         ///< CPU compute ms (excluding SSD wait per Plan 3 S3)
    unsigned long long fits=0, solves=0;
    double cpu_total=0, pcie_total=0;        ///< the two branches' host-side durations, reported
    double cpu_stall=0, pcie_stall=0;        ///< and what the GPU actually waited out, which drives the fit
    double ssd_wait_total_ms=0;
    float* host[2]={nullptr, nullptr};
    float* device[2]={nullptr, nullptr};
    size_t input_elements=0;
    unsigned long long experts=0, entries=0, mixed_windows=0;
    std::atomic<bool> late{false};
    bool peer_mode=false;
    ~WindowCpu() {
        for (int g = 0; g < 2; ++g) if (host[g]) cudaFreeHost(host[g]);
    }
};
struct Hy4FlashWindowExecutor {
    std::vector<std::unique_ptr<WindowLayer>> layers;
    Buf scratch;
    std::unique_ptr<WindowCpu> cpu;
    uint8_t* staging=nullptr;  // bounded host copy when file-page registration is unavailable
    std::thread worker;
    std::atomic<bool> stop{false}, active{false};
    std::atomic<bool> started{false};
    std::atomic<uint32_t> failed{0};
    int device=0, tokens=0;
    int stagger_mid=0;        ///< Plan 3 T3: active stagger split for current window (0 = single group)
    double ema_ram_ms=0.0;    ///< Plan 3 T3 runtime guard telemetry
    double ema_gpu_ms=0.0;
    uint64_t stagger_samples=0;
    bool defer_heat=false;
    bool pending_heat=false;
    double cycles_per_ms=0;   ///< the device clock, for the mailbox's stall counters
    unsigned long long* d_fast_hits=nullptr; ///< Rewrite #4 device counter of all-hit mailbox skips
    unsigned long long* d_tier0_hits=nullptr; ///< C10 device counter of zero-doorbell partial-hit Tier-0 layers
    unsigned long long windows=0, entries=0, unique=0, transfers=0, bytes=0, fast_groups=0;
    ~Hy4FlashWindowExecutor() {
        if(worker.joinable())std::terminate();
        if(staging)cudaFreeHost(staging);
        if(d_fast_hits)cudaFree(d_fast_hits);
        if(d_tier0_hits)cudaFree(d_tier0_hits);
    }
} window_exec;

void window_fail(const char* why) {
    if(!window_exec.failed.exchange(1))std::fprintf(stderr,"HY4_FLASH_WINDOW_ERROR %s\n",why);
    for(auto& a:window_exec.layers)if(a){
        if(a->host)flag_store(&a->host->error,1);
        if(a->host_b)flag_store(&a->host_b->error,1);
    }
}
bool drain_window() {
    if(!window_exec.worker.joinable())return true;
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    for(;;) {
        if(window_exec.failed.load())return false;
        bool pending=window_exec.active.load();
        for(auto& a:window_exec.layers)if(a) {
            if(flag_load(&a->host->request)!=a->served.load())pending=true;
            if(a->host_b && flag_load(&a->host_b->request)!=a->served_b.load())pending=true;
        }
        if(!pending)return true;
        if(std::chrono::steady_clock::now()>until){window_fail("drain timeout");return false;}
        std::this_thread::yield();
    }
}
bool wait_window_layer(int il,uint32_t epoch,uint32_t epoch_b=0) {
    const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    auto& a=*window_exec.layers[il];
    const bool wait_b = (window_exec.stagger_mid > 0 && a.host_b != nullptr && epoch_b > 0);
    while(a.served.load()<epoch || (wait_b && a.served_b.load()<epoch_b)) {
        if(window_exec.failed.load())return false;
        if(std::chrono::steady_clock::now()>until){window_fail("request completion timeout");return false;}
        std::this_thread::yield();
    }
    return !window_exec.failed.load();
}
void stop_window() {
    if(!window_exec.worker.joinable() && !(window_exec.cpu && window_exec.cpu->thread.joinable()))return;
    if(!drain_window())window_fail("shutdown after failed window");
    t1_pause();
    window_exec.stop.store(true);
    for(auto& a:window_exec.layers)if(a){
        if(a->host)flag_store(&a->host->error,1);
        if(a->host_b)flag_store(&a->host_b->error,1);
    }
    if (auto* c=window_exec.cpu.get()) {
        // Pair the stop predicate with the enqueue mutex to avoid a lost wakeup.
        { std::lock_guard<std::mutex> lock(c->mutex); c->cv.notify_all(); }
        if(c->thread.joinable())c->thread.join();
    }
    if(window_exec.worker.joinable())window_exec.worker.join();
    if(const auto* c=window_exec.cpu.get()) {
        std::fprintf(stderr,"HY4_FLASH_WINDOW_CPU_STATS layers=%llu unique_experts=%llu entries=%llu result_bytes=%llu ssd_wait_ms=%.1f\n",
                     c->mixed_windows,c->experts,c->entries,c->entries*c->input_elements/kWindowTokens*sizeof(float),c->ssd_wait_total_ms);
        std::fprintf(stderr,"HY4_FLASH_WINDOW_SPLIT fits=%llu solves=%llu ready=%d cpu_ms=%.1f pcie_ms=%.1f "
                     "cpu_stall_ms=%.1f pcie_stall_ms=%.1f fit a=%.4f c=%.4f d=%.4f g0=%.4f g=%.4f\n",
                     c->fits,c->solves,(int)c->cost.ready(),c->cpu_total,c->pcie_total,
                     c->cpu_stall,c->pcie_stall,c->cost.a,c->cost.c,c->cost.d,c->cost.g0,c->cost.g);
    }
    cudaStreamSynchronize(copy);strata::hy4_flash::own::device_sync();
    std::fprintf(stderr,"HY4_FLASH_WINDOW_STATS layers=%llu fast_hits=%llu entries=%llu unique=%llu transfers=%llu h2d_bytes=%llu stagger_mid=%d\n",
        window_exec.windows,window_exec.fast_groups,window_exec.entries,window_exec.unique,window_exec.transfers,window_exec.bytes,window_exec.stagger_mid);
}
void window_cpu_loop() {
    struct ScopedWinCpuPin {
        cpu::ThreadAffinity prev;
        explicit ScopedWinCpuPin(int core) : prev(core >= 0 ? cpu::pin_current_thread(core) : cpu::ThreadAffinity{}) {}
        ~ScopedWinCpuPin() { cpu::restore_thread_affinity(prev); }
    } pin_guard(cpu::service_thread_core(4));
    auto& c=*window_exec.cpu;
    try {
        for (;;) {
            WindowCpu::JobSlot slot;
            {
                std::unique_lock<std::mutex> lock(c.mutex);
                c.cv.wait(lock,[&]{return c.q_count>0 || window_exec.stop.load();});
                if(window_exec.stop.load() && c.q_count==0)return;
                slot=c.queue[c.q_head];
                c.q_head=(c.q_head+1)&1;
                --c.q_count;
                c.cv.notify_all();
            }
            WindowLayer* layer=slot.layer;
            WindowMailbox& m=*slot.mb;
            const uint32_t epoch=slot.epoch;
            const int tokens=slot.tokens, count=slot.count;
            float* host_buf=slot.host_buf;
            float* out_host=host_buf+c.input_elements;

            const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(30);
            while(flag_load(&m.cpu_input_ready)!=epoch) {
                if(window_exec.stop.load() || window_exec.failed.load())return;
                if(std::chrono::steady_clock::now()>until){window_fail("CPU window input timeout");return;}
                std::this_thread::yield();
            }
            std::string error;
            // The wait above is the GPU's time, not this branch's: the clock starts at the compute.
            const auto started=std::chrono::steady_clock::now();
            uint64_t ssd_wait_us = 0;

            if (c.peer_mode && !peer_failed.load(std::memory_order_acquire)) {
                bool peer_ok = true;
                const int dim = (int)(c.input_elements / kWindowTokens);
                const int n_ff = (int)layer->cpu_fmt.n_ff;
                const int gu_type = layer->cpu_fmt.gu_type;
                const int up_type = layer->cpu_fmt.effective_up_type();
                const int d_type = layer->cpu_fmt.d_type;
                const float clamp = layer->cpu_fmt.swiglu_clamp;
                // Plan 3 X1: single grouped launch on CUDA1 when uniform peer pools are ready!
                if (peer.grouped_ready && layer->pool >= 0 && layer->pool < peer.n_peer_pools &&
                    !peer_slot.empty()) {
                    int32_t g_slots[kWindowEntries];
                    int g_tok[kWindowEntries];
                    int g_entries[kWindowEntries];
                    int ng = 0;
                    for (int ji = 0; ji < count; ++ji) {
                        const auto& job = slot.jobs[ji];
                        const std::size_t key = (std::size_t)layer->block * n_expert + slot.expert_ids[ji];
                        const int32_t ps = (key < peer_slot.size()) ? peer_slot[key] : -1;
                        if (ps < 0) { peer_ok = false; break; }
                        for (int r = 0; r < job.count && ng < kWindowEntries; ++r) {
                            g_slots[ng] = ps;
                            g_entries[ng] = job.entries[r];
                            g_tok[ng] = job.entries[r] / kWindowTopK;
                            ++ng;
                        }
                    }
                    if (peer_ok && ng > 0) {
                        if (peer.h_ed_bytes >= (std::size_t)ng * (std::size_t)dim * sizeof(float) &&
                            peer.run_grouped(layer->pool, gu_type, up_type, d_type, dim, n_ff, clamp,
                                             g_slots, ng, host_buf, tokens, g_tok, peer.h_ed)) {
                            for (int g = 0; g < ng; ++g) {
                                std::memcpy(out_host + (std::size_t)g_entries[g] * dim,
                                            peer.h_ed + (std::size_t)g * dim,
                                            (std::size_t)dim * sizeof(float));
                            }
                            peer_compute_experts.fetch_add((uint64_t)ng, std::memory_order_relaxed);
                        } else {
                            peer_ok = false;
                        }
                    }
                } else {
                    // Legacy pointer-per-expert fallback on CUDA1
                    own::DeviceGuard guard(peer.id);
                    const std::size_t q8_row = own::act_size(dim, 1);
                    if (cudaMemcpyAsync(peer.d_out, host_buf, (std::size_t)tokens * dim * sizeof(float),
                                        cudaMemcpyHostToDevice, peer.st) != cudaSuccess) {
                        peer_ok = false;
                    } else {
                        own::quantize_act(peer.d_out, peer.d_x_q8, dim, tokens, peer.st);
                        uint64_t n_eval = 0;
                        for (int ji = 0; ji < count && peer_ok; ++ji) {
                            const auto& job = slot.jobs[ji];
                            const uint8_t* w_gate = job.plane[0];
                            const uint8_t* w_up = job.plane[1];
                            const uint8_t* w_down = job.plane[2];
                            for (int r = 0; r < job.count; ++r) {
                                const int entry = job.entries[r];
                                const int t = entry / kWindowTopK;
                                const void* x_q8_t = static_cast<const char*>(peer.d_x_q8) + (std::size_t)t * q8_row;
                                own::mmvq(gu_type, w_gate, x_q8_t, peer.d_gate, dim, n_ff, 1, peer.st);
                                own::mmvq(up_type, w_up, x_q8_t, peer.d_up, dim, n_ff, 1, peer.st);
                                if (clamp > 0.0f)
                                    own::swiglu_clamp_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, clamp, peer.st);
                                else
                                    own::swiglu_quantize_act(peer.d_gate, peer.d_up, peer.d_ff_q8, n_ff, 1, peer.st);
                                own::mmvq(d_type, w_down, peer.d_ff_q8, peer.d_out, n_ff, dim, 1, peer.st);
                                if (cudaMemcpyAsync(out_host + (std::size_t)entry * dim, peer.d_out,
                                                    (std::size_t)dim * sizeof(float), cudaMemcpyDeviceToHost, peer.st) != cudaSuccess) {
                                    peer_ok = false; break;
                                }
                                ++n_eval;
                            }
                        }
                        if (peer_ok && cudaStreamSynchronize(peer.st) != cudaSuccess) peer_ok = false;
                        if (peer_ok) peer_compute_experts.fetch_add(n_eval, std::memory_order_relaxed);
                    }
                }
                if (!peer_ok) {
                    // Plan 3 X1: graceful fallback to CPU on peer failure instead of aborting generation!
                    if (!peer_failed.exchange(true, std::memory_order_acq_rel))
                        std::fprintf(stderr, "HY4_FLASH_PEER_WARN window peer failed; falling back to CPU\n");
                    if (!cpu_experts) {
                        const int hw = std::max(4, (int)std::thread::hardware_concurrency() / 2);
                        cpu_experts = std::make_unique<CpuExperts>(hw);
                    }
                    for (int ji = 0; ji < count; ++ji) {
                        const int eid = slot.expert_ids[ji];
                        for (int p = 0; p < 3; ++p)
                            slot.jobs[ji].plane[p] = static_cast<const uint8_t*>(gg->at(layer->base[p] + uint64_t(eid) * layer->stride[p], layer->stride[p]));
                    }
                    if (!cpu_experts->compute_window(layer->cpu_fmt, slot.jobs, count, tokens, host_buf, out_host, error)) {
                        window_fail(error.c_str()); return;
                    }
                }
            } else if (slot.ssd_jobs && ssd_store && ssd_store->active()) {
                // Plan 3 S3: RAM-first compute while SSD reads land asynchronously in DirectIoQueue!
                SsdExpertStore::LayerHandle lh;
                ssd_store->begin_layer(layer->block, slot.expert_ids, count, lh);
                CpuExperts::WindowJob ram_jobs[kWindowEntries];
                int n_ram = 0;
                int pending_ssd = 0;
                for (int i = 0; i < count; ++i) {
                    if (lh.ready_now[i]) {
                        auto j = slot.jobs[i];
                        for (int p = 0; p < 3; ++p) j.plane[p] = ssd_store->plane_ptr(lh, i, p);
                        ram_jobs[n_ram++] = j;
                    } else if (lh.slots[i] >= 0) {
                        ++pending_ssd;
                    } else {
                        ssd_store->release_layer(lh);
                        window_fail("SSD store slot exhaustion in window_cpu_loop");
                        return;
                    }
                }
                if (n_ram > 0) {
                    if (!cpu_experts->compute_window(layer->cpu_fmt, ram_jobs, n_ram, tokens, host_buf, out_host, error)) {
                        ssd_store->release_layer(lh);
                        window_fail(error.c_str()); return;
                    }
                }
                while (pending_ssd > 0) {
                    int ready_idx[kWindowEntries];
                    const int got = ssd_store->wait_next_ready(lh, ready_idx, kWindowEntries, &ssd_wait_us);
                    if (got <= 0) {
                        ssd_store->release_layer(lh);
                        window_fail("SSD direct-IO read error in window_cpu_loop");
                        return;
                    }
                    CpuExperts::WindowJob landed[kWindowEntries];
                    for (int k = 0; k < got; ++k) {
                        const int idx = ready_idx[k];
                        auto j = slot.jobs[idx];
                        for (int p = 0; p < 3; ++p) j.plane[p] = ssd_store->plane_ptr(lh, idx, p);
                        landed[k] = j;
                    }
                    pending_ssd -= got;
                    if (!cpu_experts->compute_window(layer->cpu_fmt, landed, got, tokens, host_buf, out_host, error)) {
                        ssd_store->release_layer(lh);
                        window_fail(error.c_str()); return;
                    }
                }
                ssd_store->release_layer(lh);
            } else if(!cpu_experts->compute_window(layer->cpu_fmt,slot.jobs,count,tokens,host_buf,out_host,error)) {
                window_fail(error.c_str()); return;
            }
            const double wall_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            const double ssd_ms = double(ssd_wait_us) * 1e-3;
            c.ssd_wait_total_ms += ssd_ms;
            // Plan 3 S3: exclude SSD I/O wait from CPU compute time so the split solver never mistakes NVMe wait for slow CPU.
            c.cpu_ms.store(std::max(0.0, wall_ms - ssd_ms), std::memory_order_relaxed);
            const int phases=(tokens*kWindowTopK+slot.stage_width-1)/slot.stage_width;
            c.late.store(flag_load(&m.consumed[phases-1])==epoch, std::memory_order_relaxed);
            flag_store(&m.cpu_ready,epoch);
        }
    } catch(const std::exception& e){window_fail(e.what());}
}

// Plan on distinct experts before assigning GPU victims. Each CPU expert stays in its
// existing RAM slot until the GPU has consumed every output belonging to this layer.
int plan_window_cpu(WindowLayer& a,WindowMailbox& m,int tokens,const int* distinct,int nd,const int* owner,
                    CpuExperts::WindowJob* out_jobs,int* out_expert_ids,bool& out_ssd_jobs) {
    auto& c=*window_exec.cpu;
    out_ssd_jobs = false;
    if (c.peer_mode && !peer_failed.load(std::memory_order_acquire)) {
        for (int t = 0; t < tokens; ++t) m.cpu_mask[t] = 0;
        if (!peer.ready() || (peer_ptr.empty() && peer_slot.empty())) return 0;
        static const int promote_hits = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_PROMOTE_HITS");
            return v ? std::atoi(v) : 4;
        }();
        static const int max_promote_tok = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_PEER_MAX_PROMOTE_PER_TOK");
            return v ? std::max(0, std::atoi(v)) : 2;
        }();
        if (peer_hit_count.size() < slot_of.size()) peer_hit_count.resize(slot_of.size(), 0);
        int total_miss = 0;
        for (int j = 0; j < nd; ++j) if (m.index[0][distinct[j]] < 0) ++total_miss;
        const int peer_cap = std::max(1, total_miss / 2);
        int n = 0;
        int promoted_here = 0;
        for (int j = 0; j < nd && n < peer_cap; ++j) {
            const int i = distinct[j];
            if (m.index[0][i] >= 0) continue;
            const int id = m.ids[i];
            const std::size_t key = (std::size_t)a.block * n_expert + id;
            const bool has_peer = (key < peer_slot.size() && peer_slot[key] >= 0) ||
                                  (key < peer_ptr.size() && peer_ptr[key] != nullptr);
            if (!has_peer) continue;
            if (promote_hits > 0 && promoted_here < max_promote_tok * std::max(1, tokens)) {
                if (peer_hit_count[key] < 65535u) ++peer_hit_count[key];
                if (peer_hit_count[key] >= (uint16_t)promote_hits) {
                    peer_hit_count[key] = 0;
                    ++peer_promotions;
                    ++promoted_here;
                    // Plan 3 X1 strict 1-owner eviction: release peer slot on promotion to CUDA0.
                    if (key < peer_slot.size() && peer_slot[key] >= 0) {
                        peer.release_pool_slot(a.pool, peer_slot[key]);
                        peer_slot[key] = -1;
                    }
                    if (key < peer_ptr.size()) peer_ptr[key] = nullptr;
                    continue;
                }
            }
            auto& job = out_jobs[n];
            job.count = 0;
            for (int r = i; r < tokens * kWindowTopK; ++r) {
                if (owner[r] == i) {
                    if (job.count == tokens) throw std::runtime_error("duplicate expert in window row");
                    job.entries[job.count++] = r;
                }
            }
            out_expert_ids[n] = id;
            if (key < peer_ptr.size() && peer_ptr[key] != nullptr) {
                const uint8_t* base = peer_ptr[key];
                job.plane[0] = base;
                job.plane[1] = base + a.stride[0];
                job.plane[2] = base + a.stride[0] + a.stride[1];
            } else {
                job.plane[0] = job.plane[1] = job.plane[2] = nullptr;
            }
            for (int r = 0; r < job.count; ++r) {
                const int entry = job.entries[r], t = entry / kWindowTopK;
                m.cpu_mask[t] |= 1u << (entry % kWindowTopK);
            }
            c.entries += job.count;
            ++n;
        }
        c.experts += n;
        if (n) ++c.mixed_windows;
        return n;
    }
    const auto& q=pools[a.pool];
    const int free=std::max(0,q.permanent_alloc()-q.next_free);
    int missing=0,misses_per_row[kWindowTokens]={},room[kWindowTokens]={};
    for(int j=0;j<nd;++j)if(m.index[0][distinct[j]]<0)++missing;
    for(int i=0;i<tokens*kWindowTopK;++i)if(m.index[0][i]<0)++misses_per_row[i/kWindowTopK];
    auto& balance=c.balance[tokens];
    if(!balance.limit)balance.limit=std::min(cpu_max,std::max(1,kWindowTopK-int(kWindowTopK*cpu_gpu_frac)));
    static const bool balance_on=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_BALANCE");
        return e==nullptr || std::atoi(e)!=0;
    }();
    const bool modeled=balance_on && cpu_split==CpuSplit::Auto && c.cost.ready();
    int layer_room=INT_MAX;
    if(modeled)layer_room=std::max(0,missing-c.cost.pick(missing,0));
    for(int t=0;t<tokens;++t) {
        room[t]=cpu_max;
        if(cpu_split==CpuSplit::Ratio)room[t]=std::min(cpu_max,misses_per_row[t]-int(misses_per_row[t]*cpu_gpu_frac));
        if(cpu_split==CpuSplit::Auto)room[t]=modeled?cpu_max:balance.limit;
        m.cpu_mask[t]=0;
    }
    const int allowed=cpu_cache_first?std::max(0,missing-free):missing;
    const bool use_ssd = ssd_active && ssd_store && ssd_store->active();
    // Plan 3 R4: when host RAM is partially page-locked, route unpinned misses to CPU first
    // (CPU reads pageable RAM at full DDR speed while GPU DMA doubles throughput on pinned experts).
    static const bool prefer_unpinned_env = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_CPU_PREFER_UNPINNED");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const bool prefer_unpinned = !use_ssd && prefer_unpinned_env && has_partial_host_pin(gg);
    uint8_t taken[kWindowEntries] = {};
    // Route COLDEST misses to CPU (no VRAM promotion) and reserve HOTTEST misses for GPU PCIe + VRAM admission.
    int cpu_order[kWindowEntries];
    for (int oi = 0; oi < nd; ++oi) cpu_order[oi] = nd - 1 - oi;
    if (hot_cache && nd > 1) {
        std::stable_sort(cpu_order, cpu_order + nd, [&](int a_idx, int b_idx) {
            const int ea = m.ids[distinct[a_idx]];
            const int eb = m.ids[distinct[b_idx]];
            return heat.score((std::size_t)a.block * (std::size_t)n_expert + (std::size_t)ea) <
                   heat.score((std::size_t)a.block * (std::size_t)n_expert + (std::size_t)eb);
        });
    }
    int n=0;
    const int n_passes = prefer_unpinned ? 2 : 1;
    for (int pass = 0; pass < n_passes && n < allowed && layer_room > 0; ++pass) {
        for(int oi=0; oi<nd && n<allowed && layer_room>0; ++oi) {
            const int j = cpu_order[oi];
            if(taken[j])continue;
            const int i=distinct[j];
            if(m.index[0][i]>=0)continue;
            const int id=m.ids[i];
            if(prefer_unpinned && pass == 0 && is_expert_pinned_host(gg, a.block, id, a.base[0], a.stride[0]))
                continue;
            auto& job=out_jobs[n];
            job.count=0;
            bool fits=true;
            for(int r=i;r<tokens*kWindowTopK;++r)if(owner[r]==i) {
                if(room[r/kWindowTopK]==0){fits=false;break;}
                if(job.count==tokens)throw std::runtime_error("duplicate expert in window row");
                job.entries[job.count++]=r;
            }
            if(!fits)continue;
            taken[j]=1;
            out_expert_ids[n]=id;
            if (use_ssd) {
                job.plane[0]=job.plane[1]=job.plane[2]=nullptr;
                out_ssd_jobs = true;
            } else {
                const int key=a.block*n_expert+id;
                for(int p=0;p<3;++p) {
                    job.plane[p]=exclusive?ram_plane(key,p):static_cast<const uint8_t*>(gg->at(a.base[p]+uint64_t(id)*a.stride[p],a.stride[p]));
                    if(!job.plane[p])throw std::runtime_error("missing CPU window expert plane");
                }
            }
            for(int r=0;r<job.count;++r) {
                const int entry=job.entries[r],t=entry/kWindowTopK;
                m.cpu_mask[t]|=1u<<(entry%kWindowTopK);
                --room[t];
            }
            c.entries+=job.count;
            ++n;
            --layer_room;
        }
    }
    c.experts+=n;
    if(n)++c.mixed_windows;
    return n;
}

/// Queue next-layer (+2 lookahead, fallback +1) hottest non-resident experts into T1 background landing slots.
/// Skips issuing new background DMA on heavy-miss layers (`miss_jobs >= 6`) so PCIe demand misses never contend.
void t1_schedule_from_window(int finished_block, int miss_jobs) {
    if (!t1.enabled || t1.paused.load(std::memory_order_acquire) || !hot_cache || window_exec.layers.empty()) return;
    const std::size_t n = window_exec.layers.size();
    int first_blk = -1;
    for (std::size_t i = 0; i < n; ++i) {
        if (window_exec.layers[i]) { first_blk = window_exec.layers[i]->block; break; }
    }
    if (finished_block == first_blk) {
        t1.cooldown.advance_round();
        t1.round_submitted = 0;
    }
    if (miss_jobs >= 4 || t1.round_submitted >= SupplyPlanner::kMaxPerRound) return;
    // Pick a layer 2 hops ahead so bg_stream DMA finishes before GPU arrives; fall back to 1 hop ahead.
    int targets[2] = {-1, -1};
    int found = 0;
    for (std::size_t step = 1; step <= n && found < 2; ++step) {
        const std::size_t idx = ((std::size_t) finished_block + step) % n;
        if (window_exec.layers[idx]) targets[found++] = window_exec.layers[idx]->block;
    }
    const int next_blk = (found >= 2) ? targets[1] : targets[0];
    if (next_blk < 0) return;
    const std::size_t base_k = (std::size_t) next_blk * (std::size_t) n_expert;
    int best_e[2] = {-1, -1};
    float best_s[2] = {0.0f, 0.0f};
    for (int e = 0; e < n_expert; ++e) {
        const std::size_t key = base_k + (std::size_t) e;
        if (slot_of[key] >= 0) continue;
        const float sc = heat.score_f(key);
        if (sc <= best_s[1]) continue;
        if (sc > best_s[0]) {
            best_s[1] = best_s[0]; best_e[1] = best_e[0];
            best_s[0] = sc; best_e[0] = e;
        } else {
            best_s[1] = sc; best_e[1] = e;
        }
    }
    for (int j = 0; j < 2; ++j)
        if (best_e[j] >= 0 && best_s[j] >= 0.50f) t1.want((int32_t)(base_k + (std::size_t) best_e[j]));
    t1_tick();
}

bool serve_window_group(WindowLayer& a, WindowMailbox& m, std::atomic<uint32_t>& served_ref,
                        int group_id, int grp_tokens, int stage_width, int stage_slot_off) {
    const uint32_t epoch = flag_load(&m.request);
    if (epoch == served_ref.load()) return false;
    window_exec.active.store(true);
    if (group_id == 0) t1_join(false);
    const auto branch_t0 = std::chrono::steady_clock::now();
    double pcie_ms = 0, ssd_wait_ms = 0;
    static const bool trace = std::getenv("HY4_FLASH_WINDOW_TRACE") != nullptr;
    if (trace) std::fprintf(stderr, "WINDOW request layer=%d grp=%d epoch=%u\n", a.block, group_id, epoch);
    if (epoch != served_ref.load() + 1 || !epoch) { window_fail("invalid epoch"); return true; }
    static const int abort_layer = [] { const char* e = std::getenv("HY4_FLASH_WINDOW_ABORT_LAYER"); return e ? std::atoi(e) : -1; }();
    if (a.block == abort_layer) { window_fail("injected supply abort"); return true; }

    const int count = grp_tokens * kWindowTopK;
    const int phases = (count + stage_width - 1) / stage_width;
    auto& q = pools[a.pool];
    const int permanent_alloc = q.permanent_alloc();
    const int usable = q.usable_slots();

    // Rewrite #4 (`device_hits_plan`): GPU already verified all routed experts hit in Region 0
    // `[0, permanent_alloc)` and populated `dev_index` directly without blocking on host!
    const bool fast_all_hit = (group_id == 0 && window_exec.stagger_mid == 0 &&
                               flag_load(&m.fast_epoch) == epoch);
    if (fast_all_hit) {
        if (++group_mark == 0) { std::fill(claimed.begin(), claimed.end(), 0); group_mark = 1; }
        int ids[kWindowEntries], nd = 0;
        for (int i = 0; i < count; ++i) {
            const int id = m.ids[i];
            if (id < 0 || id >= n_expert) { window_fail("fast-hit invalid expert ID"); return true; }
            ids[i] = id;
            if (i < kWindowEntries) a.last_ids[i] = id;
            bool dup = false;
            for (int j = 0; j < i; ++j) if (ids[j] == id) { dup = true; break; }
            if (!dup) ++nd;
            const int key = a.block * n_expert + id;
            const int slot = slot_of[key];
            if (hot_cache && !window_exec.defer_heat && (window_exec.tokens == 1 || i < kWindowTopK))
                heat.observe(key);
            if (slot < 0 || slot >= permanent_alloc || key_of[q.g0 + slot] != key) {
                window_fail("fast-hit owner snapshot mismatch");
                return true;
            }
            claimed[q.g0 + slot] = group_mark;
            used[q.g0 + slot] = 1;
            ++hits;
        }
        a.last_tokens = window_exec.tokens;
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (flag_load(&m.done) != epoch) {
            if (window_exec.stop.load() || window_exec.failed.load()) return true;
            if (std::chrono::steady_clock::now() > until) { window_fail("fast-hit completion timeout"); return true; }
            std::this_thread::yield();
        }
        if (auto* cpu = window_exec.cpu.get(); cpu && cpu_split == CpuSplit::Auto) {
            // Keep PcieModel anchored with zero-miss (0, 0) observations so OLS does not over-assign CPU!
            cpu->cost.on = true;
            cpu->cost.sample(0, 0, 0.0, 0.0);
            if (++cpu->fits % 64 == 0) { cpu->cost.solve(); ++cpu->solves; }
        }
        ++window_exec.fast_groups;
        g_v3_dev_hits_skip.fetch_add(1, std::memory_order_relaxed);
        ++window_exec.windows;
        window_exec.entries += (unsigned long long) count;
        window_exec.unique += (unsigned long long) nd;
        served_ref.store(epoch);
        t1_schedule_from_window(a.block, 0);
        window_exec.active.store(false);
        return true;
    }

    // C10 Zero-Doorbell Partial-Hit Tier-0 Dispatch: GPU already launched ph=0 for all Region-0
    // permanent hits `[0, permanent_alloc)` without waiting for plan_ready! Any rare T1 landing-zone
    // hit `[permanent_alloc, usable)` is placed into `m.index[1]` so it executes cleanly in ph=1 with 0 H2D.
    const bool tier0_dev = (group_id == 0 && window_exec.stagger_mid == 0 &&
                            flag_load(&m.tier0_dev_epoch) == epoch);
    if (tier0_dev) strata::hy4_flash::own::overlapped_moe_v2_record_tier0_layer(1);
    bool has_landing_hit = false;

    int ids[kWindowEntries], owner[kWindowEntries], distinct[kWindowEntries], nd = 0;
    for (int ph = 0; ph <= kWindowBatches; ++ph) std::fill_n(m.index[ph], kWindowEntries, -1);
    // Keep Group A's claimed slots protected while Group B chooses victims in the same layer.
    if (group_id == 0) {
        if (++group_mark == 0) { std::fill(claimed.begin(), claimed.end(), 0); group_mark = 1; }
    }
    const int id_save_off = (group_id == 1) ? (window_exec.stagger_mid * kWindowTopK) : 0;
    for (int i = 0; i < count; ++i) {
        const int id = m.ids[i];
        if (id < 0 || id >= n_expert) { window_fail("invalid expert ID"); return true; }
        ids[i] = id;
        if (id_save_off + i < kWindowEntries) a.last_ids[id_save_off + i] = id;
        owner[i] = i;
        for (int j = 0; j < i; ++j) if (ids[j] == id) { owner[i] = owner[j]; break; }
        const int key = a.block * n_expert + id, slot = slot_of[key];
        if (hot_cache && !window_exec.defer_heat && (window_exec.tokens == 1 || (group_id == 0 && i < kWindowTopK)))
            heat.observe(key);
        if (owner[i] == i) distinct[nd++] = i;
        if (slot >= 0) {
            if (slot >= usable || key_of[q.g0 + slot] != key) { window_fail("hit owner mismatch"); return true; }
            claimed[q.g0 + slot] = group_mark;
            used[q.g0 + slot] = 1;
            if (!tier0_dev || slot < permanent_alloc) {
                m.index[0][i] = slot;
            } else {
                // Rare T1 landing-zone hit while GPU ran Region-0 ph=0: defer to ph=1 (0 H2D copy, 0 double-exec!).
                m.index[1][i] = slot;
                has_landing_hit = true;
            }
            ++hits;
        } else {
            ++misses;
        }
    }
    if (group_id == 0 || window_exec.stagger_mid == 0) a.last_tokens = window_exec.tokens;

    auto* cpu = window_exec.cpu.get();
    CpuExperts::WindowJob planned_jobs[kWindowEntries];
    int planned_eids[kWindowEntries] = {};
    bool planned_ssd = false;
    const int cpu_count = cpu ? plan_window_cpu(a, m, grp_tokens, distinct, nd, owner, planned_jobs, planned_eids, planned_ssd) : 0;
    if (cpu_count && planned_ssd && ssd_store && ssd_store->active()) {
        // Start the SSD misses for this layer as soon as the plan exists, instead of waiting for the
        // CPU worker to reach the job: the reads of consecutive queued layers now overlap in flight.
        for (int k = 0; k < cpu_count; ++k) ssd_store->prefetch_expert(a.block, planned_eids[k]);
    }
    if (cpu_count) {
        std::unique_lock<std::mutex> lock(cpu->mutex);
        cpu->cv.wait(lock, [&] { return cpu->q_count < 2 || window_exec.stop.load(); });
        if (window_exec.stop.load()) return true;
        auto& dst = cpu->queue[cpu->q_tail];
        dst.layer = &a;
        dst.mb = &m;
        dst.host_buf = cpu->host[group_id & 1];
        dst.epoch = epoch;
        dst.tokens = grp_tokens;
        dst.count = cpu_count;
        dst.stage_width = stage_width;
        dst.group_id = group_id;
        dst.ssd_jobs = planned_ssd;
        for (int k = 0; k < cpu_count; ++k) {
            dst.jobs[k] = planned_jobs[k];
            dst.expert_ids[k] = planned_eids[k];
        }
        cpu->q_tail = (cpu->q_tail + 1) & 1;
        ++cpu->q_count;
        cpu->cv.notify_one();
    }

    std::vector<Miss> jobs;
    jobs.reserve(nd);
    uint64_t dirty_blocks = 0;
    bool dirty_all = false;
    auto mark_dirty = [&](int k_idx) {
        if (n_expert > 0) {
            const int blk = k_idx / n_expert;
            if (blk >= 0 && blk < 64) dirty_blocks |= (1ULL << blk);
            else dirty_all = true;
        }
    };
    for (int j = 0; j < nd; ++j) {
        const int i = distinct[j];
        if (m.index[0][i] >= 0 || m.index[1][i] >= 0) continue;
        if (cpu_count && (m.cpu_mask[i / kWindowTopK] & (1u << (i % kWindowTopK)))) continue;
        const int key = a.block * n_expert + ids[i];
        int slot = -1;
        if (q.next_free < permanent_alloc) slot = q.next_free++;
        else if (hot_cache) {
            slot = heat.victim(key, q.g0, permanent_alloc, q.hot_hand, key_of, claimed, group_mark);
            if (slot < 0) ++hot_rejected; else ++hot_admitted;
        }
        int old = -1;
        if (slot >= 0) {
            old = key_of[q.g0 + slot];
            if (old >= 0) { slot_of[old] = -1; ++evictions; mark_dirty(old); }
            slot_of[key] = slot;
            key_of[q.g0 + slot] = key;
            claimed[q.g0 + slot] = group_mark;
            used[q.g0 + slot] = 1;
            mark_dirty(key);
        } else {
            slot = usable + stage_slot_off + (int)(jobs.size() % (std::size_t)stage_width);
        }
        const int ph = 1 + (int)jobs.size() / stage_width;
        for (int r = i; r < count; ++r) if (owner[r] == i) m.index[ph][r] = slot;
        jobs.push_back({ids[i], slot, 0, old});
    }
    if (dirty_all) async_map_dirty = true;
    else if (dirty_blocks) async_dirty_mask |= dirty_blocks;
    flag_store(&m.plan_ready, epoch);
    pcie_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - branch_t0).count();
    if (trace) std::fprintf(stderr, "WINDOW plan layer=%d grp=%d jobs=%zu\n", a.block, group_id, jobs.size());

    static const bool skip_idle_miss = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_SKIP_IDLE_MISS");
        return !e || std::atoi(e) != 0;
    }();
    static const bool win_wave_pipe = [] {
        if (const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_PARALLEL_PIPELINE"))
            return std::atoi(e) != 0;
        return true; // Stage W3 (16A): default ON on both Windows and Linux for unpinned overlapped staging+H2D
    }();

    for (int ph = 0; ph < phases; ++ph) {
        const int first = ph * stage_width, end = std::min((ph + 1) * stage_width, (int)jobs.size());
        if (skip_idle_miss && first >= end && !(ph == 0 && has_landing_hit)) {
            flag_store(&m.ready[ph], epoch);
            if (trace) std::fprintf(stderr, "WINDOW ready layer=%d grp=%d phase=%d (idle-skip)\n", a.block, group_id, ph);
            continue;
        }
        if (ph && first < end) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (flag_load(&m.consumed[ph - 1]) != epoch) {
                if (window_exec.stop.load() || window_exec.failed.load()) return true;
                if (std::chrono::steady_clock::now() > until) { window_fail("staging consumer timeout"); return true; }
                std::this_thread::yield();
            }
        }
        const auto copy_t0 = std::chrono::steady_clock::now();
        {
            OffloadNvtx range("hy4-flash.window_h2d");
            if (first < end) {
                const int cnt = end - first;
                if (exclusive) {
                    const std::vector<Miss> batch(jobs.begin() + first, jobs.begin() + end);
                    if (!transfer_exclusive(a.block, a.stride, batch)) { window_fail("expert exchange"); return true; }
                    // M9: Refresh device map when either full dirty flag OR per-block async_dirty_mask is set!
                    if (async_device_plan && (async_map_dirty || async_dirty_mask) && end == (int) jobs.size()) {
                        if (!upload_device_map()) { window_fail("window device map upload"); return true; }
                    }
                } else if (ssd_active && ssd_store && ssd_store->active()) {
                    // Plan 3 S2-SSD: stage GPU misses from Direct-IO SSD store + put-back evicted VRAM experts.
                    int eids[kWindowStage];
                    for (int i = 0; i < cnt; ++i) eids[i] = jobs[first + i].expert;
                    SsdExpertStore::LayerHandle lh;
                    ssd_store->begin_layer(a.block, eids, cnt, lh);
                    auto stage = [&](int i, int r) {
                        size_t offset = (size_t)(stage_slot_off + i) * q.slot_bytes;
                        for (int k = 0; k < r; ++k) offset += q.stride_r[k];
                        return window_exec.staging + offset;
                    };
                    for (int i = 0; i < cnt; ++i) {
                        if (jobs[first + i].outgoing_key >= 0) {
                            ssd_stage_evict(jobs[first + i].outgoing_key, a.pool, jobs[first + i].slot);
                        }
                        const auto ssd_t0 = std::chrono::steady_clock::now();
                        if (!ssd_store->wait_item(lh, i)) {
                            ssd_store->release_layer(lh);
                            window_fail("SSD direct-IO read failed in window_loop");
                            return true;
                        }
                        ssd_wait_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - ssd_t0).count();
                        for (int r = 0; r < 3; ++r) {
                            const uint8_t* src = ssd_store->plane_ptr(lh, i, r);
                            void* dma_src = window_exec.staging ? stage(i, r) : const_cast<uint8_t*>(src);
                            if (window_exec.staging) std::memcpy(dma_src, src, a.stride[r]);
                            char* dst = static_cast<char*>(tier.p) + q.plane[r] + (size_t)jobs[first + i].slot * q.stride_r[r];
                            if (cudaMemcpyAsync(dst, dma_src, a.stride[r], cudaMemcpyHostToDevice, copy) != cudaSuccess) {
                                ssd_store->release_layer(lh);
                                window_fail("SSD window expert DMA");
                                return true;
                            }
                        }
                    }
                    if (async_device_plan && (async_map_dirty || async_dirty_mask) && end == (int) jobs.size() && !enqueue_device_map()) {
                        ssd_store->release_layer(lh);
                        window_fail("SSD window device map upload");
                        return true;
                    }
                    if (cudaStreamSynchronize(copy) != cudaSuccess) {
                        ssd_store->release_layer(lh);
                        window_fail("SSD window DMA completion");
                        return true;
                    }
                    ssd_store->release_layer(lh);
                    n_fetch += cnt;
                    h2d_bytes += (unsigned long long)cnt * (a.stride[0] + a.stride[1] + a.stride[2]);
                } else {
                    auto source = [&](int j, int r) {
                        return gg->at(a.base[r] + uint64_t(jobs[j].expert) * a.stride[r], a.stride[r]);
                    };
                    auto stage = [&](int j, int r) {
                        size_t offset = (size_t)(stage_slot_off + (j - first)) * q.slot_bytes;
                        for (int k = 0; k < r; ++k) offset += q.stride_r[k];
                        return window_exec.staging + offset;
                    };
                    bool any_unpinned = false;
                    const void* srcs[kWindowStage][3];
                    bool pinned[kWindowStage][3];
                    for (int i = 0; i < cnt; ++i) for (int r = 0; r < 3; ++r) {
                        const void* s = source(first + i, r);
                        srcs[i][r] = s;
                        if (!s) { window_fail("expert staging"); return true; }
                        const bool p = gg->is_pinned_ptr(s, a.stride[r]);
                        pinned[i][r] = p;
                        if (!p) any_unpinned = true;
                    }
                    // 1. Submit all pinned zero-copy planes immediately so PCIe DMA overlaps with CPU staging.
                    for (int i = 0; i < cnt; ++i) for (int r = 0; r < 3; ++r) if (pinned[i][r]) {
                        char* dst = static_cast<char*>(tier.p) + q.plane[r] + (size_t)jobs[first + i].slot * q.stride_r[r];
                        if (gg->copy_expert_async(dst, srcs[i][r], a.stride[r], copy) != cudaSuccess) {
                            window_fail("expert DMA"); return true;
                        }
                    }
                    // 2. Stage unpinned planes into page-locked RAM and DMA them.
                    // Plan 3 R3: micro-wave pipeline (4 experts/wave) overlaps host memcpy with PCIe DMA!
                    if (any_unpinned) {
                        if (window_exec.staging && win_wave_pipe && cnt > 4) {
                            constexpr int kWave = 4;
                            for (int w0 = 0; w0 < cnt; w0 += kWave) {
                                const int w1 = std::min(cnt, w0 + kWave);
                                pool->run(w1 - w0, [&](int k) {
                                    const int i = w0 + k;
                                    for (int r = 0; r < 3; ++r) if (!pinned[i][r])
                                        std::memcpy(stage(first + i, r), srcs[i][r], a.stride[r]);
                                });
                                for (int i = w0; i < w1; ++i) for (int r = 0; r < 3; ++r) if (!pinned[i][r]) {
                                    char* dst = static_cast<char*>(tier.p) + q.plane[r] + (size_t)jobs[first + i].slot * q.stride_r[r];
                                    if (gg->copy_expert_async(dst, stage(first + i, r), a.stride[r], copy) != cudaSuccess) {
                                        window_fail("expert DMA"); return true;
                                    }
                                }
                            }
                        } else {
                            if (window_exec.staging) {
                                pool->run(cnt, [&](int i) {
                                    for (int r = 0; r < 3; ++r) if (!pinned[i][r])
                                        std::memcpy(stage(first + i, r), srcs[i][r], a.stride[r]);
                                });
                            }
                            for (int i = 0; i < cnt; ++i) for (int r = 0; r < 3; ++r) if (!pinned[i][r]) {
                                const void* src = window_exec.staging ? stage(first + i, r) : srcs[i][r];
                                char* dst = static_cast<char*>(tier.p) + q.plane[r] + (size_t)jobs[first + i].slot * q.stride_r[r];
                                if (gg->copy_expert_async(dst, src, a.stride[r], copy) != cudaSuccess) {
                                    window_fail("expert DMA"); return true;
                                }
                            }
                        }
                    }
                    if (async_device_plan && (async_map_dirty || async_dirty_mask) && end == (int) jobs.size() && !enqueue_device_map()) {
                        window_fail("window device map upload"); return true;
                    }
                    if (cudaStreamSynchronize(copy) != cudaSuccess) { window_fail("DMA completion"); return true; }
                    n_fetch += cnt;
                    h2d_bytes += (unsigned long long)cnt * (a.stride[0] + a.stride[1] + a.stride[2]);
                }
                window_exec.transfers += (unsigned long long)cnt;
                window_exec.bytes += (unsigned long long)cnt * (a.stride[0] + a.stride[1] + a.stride[2]);
            }
        }
        pcie_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - copy_t0).count();
        flag_store(&m.ready[ph], epoch);
        if (trace) std::fprintf(stderr, "WINDOW ready layer=%d grp=%d phase=%d\n", a.block, group_id, ph);
    }

    // In T3 staggered dual-group mode, don't block Group A waiting on m.done before serving Group B!
    // Wait for m.done only when unstaggered (or after Group B completes in staggered mode).
    if (window_exec.stagger_mid == 0 || group_id == 1) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (flag_load(&m.done) != epoch) {
            if (window_exec.stop.load() || window_exec.failed.load()) return true;
            if (std::chrono::steady_clock::now() > until) { window_fail("layer completion timeout"); return true; }
            std::this_thread::yield();
        }
        if (group_id == 1) {
            const uint32_t req_a = flag_load(&a.host->request);
            while (flag_load(&a.host->done) != req_a) {
                if (window_exec.stop.load() || window_exec.failed.load()) return true;
                if (std::chrono::steady_clock::now() > until) { window_fail("group A completion timeout"); return true; }
                std::this_thread::yield();
            }
        }
    }
    if (cpu_count && (window_exec.stagger_mid == 0 || group_id == 1)) {
        if (flag_load(&m.cpu_ready) != epoch) { window_fail("CPU window epoch mismatch"); return true; }
        const double cms = cpu->cpu_ms.load(std::memory_order_relaxed);
        cpu->cpu_total += cms;
        if (cpu_split == CpuSplit::Auto) {
            auto& b = cpu->balance[grp_tokens];
            b.late += cpu->late.load(std::memory_order_relaxed);
            if (++b.samples == 64) {
                if (b.late > 48) b.limit = std::max(1, b.limit - 1);
                if (b.late < 16) b.limit = std::min(cpu_max, b.limit + 1);
                b.samples = b.late = 0;
            }
        }
    }
    if (cpu && cpu_split == CpuSplit::Auto && (window_exec.stagger_mid == 0 || group_id == 1)) {
        const double k = window_exec.cycles_per_ms > 0 ? window_exec.cycles_per_ms : 1.0;
        const double pcie_stall = double(m.stall[0]) / k, cpu_stall = double(m.stall[1]) / k;
        // D7: Sample TRUE symmetric measured CPU & PCIe working times (excluding SSD wait!) normalized by
        // actual expert bytes (2.0 MiB nominal) while keeping (cpu_count, jobs.size()) in the exact
        // expert-count units PcieModel::pick() queries!
        const double cpu_work_ms = cpu_count > 0 ? cpu->cpu_ms.load(std::memory_order_relaxed) : 0.0;
        const double pcie_work_ms = std::max(0.0, pcie_ms - ssd_wait_ms);
        const double exp_bytes = static_cast<double>(a.stride[0] + a.stride[1] + a.stride[2]);
        const double byte_scale = exp_bytes > 0.0 ? std::clamp(exp_bytes / double(2u << 20), 0.25, 4.0) : 1.0;
        cpu->cost.on = true;
        if (!planned_ssd && ssd_wait_ms <= 0.05) {
            cpu->cost.sample(cpu_count, (int)jobs.size(), cpu_work_ms / byte_scale, pcie_work_ms / byte_scale);
        }
        cpu->pcie_total += pcie_work_ms;
        cpu->cpu_stall += cpu_stall;
        cpu->pcie_stall += pcie_stall;
        if (++cpu->fits % 64 == 0) { cpu->cost.solve(); ++cpu->solves; }
        // Plan 3 T3 runtime guard telemetry: compare RAM/CPU branch ms against GPU compute ms.
        const double ram_ms = std::max(pcie_work_ms, cpu_work_ms);
        const double layer_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - branch_t0).count();
        const double gpu_ms = std::max(0.05, layer_wall - std::max(pcie_stall, cpu_stall));
        if (window_exec.stagger_samples == 0) {
            window_exec.ema_ram_ms = ram_ms;
            window_exec.ema_gpu_ms = gpu_ms;
        } else {
            window_exec.ema_ram_ms = 0.92 * window_exec.ema_ram_ms + 0.08 * ram_ms;
            window_exec.ema_gpu_ms = 0.92 * window_exec.ema_gpu_ms + 0.08 * gpu_ms;
        }
        ++window_exec.stagger_samples;
    }
    ++window_exec.windows;
    window_exec.entries += (unsigned long long)count;
    window_exec.unique += (unsigned long long)nd;
    served_ref.store(epoch);
    if (window_exec.stagger_mid == 0 || group_id == 1) {
        t1_schedule_from_window(a.block, (int) jobs.size());
        window_exec.active.store(false);
    }
    return true;
}

void window_loop() {
    struct ScopedWinPin {
        cpu::ThreadAffinity prev;
        explicit ScopedWinPin(int core) : prev(core >= 0 ? cpu::pin_current_thread(core) : cpu::ThreadAffinity{}) {}
        ~ScopedWinPin() { cpu::restore_thread_affinity(prev); }
    } pin_guard(cpu::service_thread_core(3));
    if(cudaSetDevice(window_exec.device)!=cudaSuccess){window_fail("worker device");window_exec.started.store(true);return;}
    window_exec.started.store(true);
    std::size_t cursor=0;
    unsigned spins=0;
    auto last_work = std::chrono::steady_clock::now();
    static const unsigned spin_cap=[] {
        const char* e=std::getenv("STRATA_HY4_FLASH_WINDOW_SPIN");
        const int v=e?std::atoi(e):4096;
        return v<0?0u:(unsigned)v;
    }();
    try {
    while(!window_exec.stop.load()) {
        bool found=false;
        const std::size_t n=window_exec.layers.size();
        for(std::size_t t=0;t<n;++t) {
            auto& ptr=window_exec.layers[(cursor+t)%n];
            if(!ptr)continue;
            auto& a=*ptr;
            const int mid = window_exec.stagger_mid;
            if (mid > 0 && mid < window_exec.tokens && a.host_b != nullptr) {
                bool did_a = serve_window_group(a, *a.host, a.served, 0, mid, kWindowStage / 2, 0);
                if (window_exec.failed.load()) return;
                bool did_b = serve_window_group(a, *a.host_b, a.served_b, 1, window_exec.tokens - mid, kWindowStage / 2, kWindowStage / 2);
                if (window_exec.failed.load()) return;
                if (did_a || did_b) { found = true; if (did_b) cursor = (cursor + t + 1) % n; }
            } else {
                if (serve_window_group(a, *a.host, a.served, 0, window_exec.tokens, kWindowStage, 0)) {
                    if (window_exec.failed.load()) return;
                    found = true;
                    cursor = (cursor + t + 1) % n;
                }
            }
        }
        if(window_exec.failed.load())return;
        if(found){
            spins=0;
            last_work = std::chrono::steady_clock::now();
        } else if(spins<spin_cap){
            ++spins;
#if defined(_MSC_VER)
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        } else {
            spins=0;
            // D13: Sleep idle helper thread after 20 ms without work instead of burning 100% CPU.
            if (std::chrono::steady_clock::now() - last_work >= std::chrono::milliseconds(20)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } else {
                std::this_thread::yield();
            }
        }
    }
    }catch(const std::exception& e){window_fail(e.what());}
}

void observe_window_heat(int accepted_rows) {
    if (!hot_cache || !window_exec.pending_heat) return;
    if (!drain_window()) { window_exec.pending_heat = false; return; }
    window_exec.pending_heat = false;
    const int rows = std::clamp(accepted_rows, 0, window_exec.tokens);
    if (rows <= 0) return;
    heat.advance_tokens((uint64_t) rows);
    // M5: Advance SSD store heat clock once per committed verify round (not 41x per layer!).
    if (ssd_active && ssd_store && ssd_store->active()) ssd_store->advance_token((uint64_t) rows);
    const int entries = rows * kWindowTopK;
    for (auto& ptr : window_exec.layers) {
        if (!ptr || ptr->last_tokens < rows) continue;
        const int base_key = ptr->block * n_expert;
        for (int i = 0; i < entries; ++i) {
            const int id = ptr->last_ids[i];
            if (id >= 0 && id < n_expert) heat.observe((std::size_t) (base_key + id));
        }
    }
}

int resolve_stagger_mid(int tokens) const {
    if (tokens < 2) return 0;
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_STAGGER_VERIFY");
        if (!e || e[0] == '\0') return 0;               // opt-in OFF by default (proven faster OOTB on fast PCIe)
        if (std::strcmp(e, "auto") == 0) return 2;      // Plan 3 T3 runtime 0.6-3.0x ratio guard
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    if (mode == 0) return 0;
    // Complete eager warmup (first 41 layers) single-group before engaging staggered dual-group verify.
    if (window_exec.stagger_samples < 41) return 0;
    if (mode == 1) return tokens / 2;
    // Plan 3 T3 auto: stagger ONLY when RAM/GPU ratio is in [0.6, 3.0].
    if (window_exec.ema_gpu_ms > 0.05) {
        const double ratio = window_exec.ema_ram_ms / window_exec.ema_gpu_ms;
        if (ratio >= 0.6 && ratio <= 3.0) return tokens / 2;
    }
    return 0;
}

bool prepare_window(Gguf& file,int tokens,int expert_dim,int expert_ff,float clamp,bool defer_heat=false) {
    if(!drain_async()||!drain_window())return false;
    window_exec.pending_heat=false;
    window_exec.defer_heat=defer_heat;
    for(int pi=0;pi<n_pools;++pi)if(pools[pi].overflow<kWindowStage)return false;
    if(window_exec.layers.empty()) {
        gg=&file;
        if(!ensure_copy())return false;
        if(cudaStreamSynchronize(copy)!=cudaSuccess)return false;
        cudaStreamDestroy(copy);
        if(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess)return false;
        if(!exclusive && !window_exec.staging) {
            if(!pool || cudaHostAlloc((void**)&window_exec.staging,kWindowStage*slot_bytes,strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault))!=cudaSuccess)
                return false;
        }
        if (!configure_cpu_experts()) return false;
        // Rewrite #4 (`device_hits_plan`) + `#520` (`--route-prior`): allocate device-side resident slot table.
        if (!async_device_slots) {
            const char* dp = std::getenv("STRATA_HY4_FLASH_WINDOW_DEVICE_PLAN");
            if (dp == nullptr || std::atoi(dp) != 0) {
                async_map_count = slot_of.size();
                if (async_map_count > 0 &&
                    cudaMalloc((void**)&async_device_slots, async_map_count * sizeof(int32_t)) == cudaSuccess &&
                    cudaHostAlloc((void**)&async_map_pinned, async_map_count * sizeof(int32_t),
                                  strata::hy4_flash::own::host_alloc_flags(cudaHostAllocDefault)) == cudaSuccess) {
                    async_device_plan = true;
                    async_map_dirty = true;
                } else {
                    cudaGetLastError();
                }
            }
        }
        if (!window_exec.d_fast_hits && cudaMalloc((void**)&window_exec.d_fast_hits, sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(window_exec.d_fast_hits, 0, sizeof(unsigned long long));
        } else {
            cudaGetLastError();
        }
        if (!window_exec.d_tier0_hits && cudaMalloc((void**)&window_exec.d_tier0_hits, sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(window_exec.d_tier0_hits, 0, sizeof(unsigned long long));
        } else {
            cudaGetLastError();
        }
        // ARCH-12: initialize zero-stall background T1_PLANNER for DFly2.1 window decode too!
        if (!exclusive && !pools_full && !t1.enabled) (void) t1.init(pools, n_pools);
        const bool use_window_peer = peer.ready() && !cpu_max;
        std::unique_ptr<WindowCpu> cpu;
        if (cpu_max || use_window_peer) {
            cpu=std::make_unique<WindowCpu>();
            auto& c=*cpu;
            c.peer_mode = use_window_peer;
            c.input_elements=size_t(kWindowTokens)*expert_dim;
            for (int g = 0; g < 2; ++g) {
                if(cudaHostAlloc((void**)&c.host[g],c.input_elements*(1+kWindowTopK)*sizeof(float),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess ||
                   cudaHostGetDevicePointer((void**)&c.device[g],c.host[g],0)!=cudaSuccess)return false;
            }
            std::fprintf(stderr,"HY4_FLASH_WINDOW_%s enabled cap_per_token=%d queue_depth=2\n",
                         use_window_peer ? "PEER" : "CPU", use_window_peer ? kWindowTopK : cpu_max);
        }
        std::vector<std::unique_ptr<WindowLayer>> layers(pool_of.size());
        const std::size_t bytes=(std::size_t)kWindowEntries*(expert_dim*4+2*expert_ff*4+
            own::act_size(expert_dim,1)+own::act_size(expert_ff,1))+1024;
        window_exec.scratch=Buf(bytes);if(!window_exec.scratch.p)return false;
        for(std::size_t il=0;il<pool_of.size();++il)if(pool_of[il]>=0) {
            auto a=std::make_unique<WindowLayer>();a->block=(int)il;a->pool=pool_of[il];
            const char* roles[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
            for(int r=0;r<3;++r){const auto* ti=file.info(blk(il)+roles[r]);if(!ti)return false;
                a->base[r]=file.data_start()+ti->offset;a->stride[r]=hy4_tensor_payload_bytes(*ti)/n_expert;}
            if(auto* c=cpu.get()) {
                const auto* gate=file.info(blk(il)+roles[0]);
                const auto* up=file.info(blk(il)+roles[1]);
                const auto* down=file.info(blk(il)+roles[2]);
                std::string why;
                if(!CpuExperts::make_format(gate->type,up->type,down->type,expert_dim,expert_ff,clamp,a->cpu_fmt,why,
                                            cpu_gpu_quant))return false;
                a->device.cpu_input=c->device[0];
                a->device.cpu_parts=c->device[0]+c->input_elements;
                a->device.cpu_input_b=c->device[1];
                a->device.cpu_parts_b=c->device[1]+c->input_elements;
            }
            if(cudaHostAlloc((void**)&a->host,sizeof(WindowMailbox),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess)return false;
            std::memset(a->host,0,sizeof(WindowMailbox));
            if(cudaHostAlloc((void**)&a->host_b,sizeof(WindowMailbox),strata::hy4_flash::own::host_alloc_flags(cudaHostAllocMapped))!=cudaSuccess)return false;
            std::memset(a->host_b,0,sizeof(WindowMailbox));
            if(cudaHostGetDevicePointer((void**)&a->device.mailbox,a->host,0)!=cudaSuccess ||
               cudaHostGetDevicePointer((void**)&a->device.mailbox_b,a->host_b,0)!=cudaSuccess ||
               cudaMalloc((void**)&a->device.index,sizeof(a->host->index))!=cudaSuccess ||
               cudaMalloc((void**)&a->device.index_b,sizeof(a->host_b->index))!=cudaSuccess)return false;
            auto& q=pools[a->pool];
            a->device.gate=static_cast<char*>(tier.p)+q.plane[0];a->device.gate_stride=q.stride_r[0];
            a->device.up=static_cast<char*>(tier.p)+q.plane[1];a->device.up_stride=q.stride_r[1];
            a->device.down=static_cast<char*>(tier.p)+q.plane[2];a->device.down_stride=q.stride_r[2];
            a->device.scratch=window_exec.scratch.p;
            if (async_device_plan && async_device_slots != nullptr) {
                const std::size_t start = il * (std::size_t) n_expert;
                if (start + (std::size_t) n_expert <= async_map_count) {
                    a->device.device_slot_of = async_device_slots + start;
                    a->device.n_expert = n_expert;
                    a->device.permanent_slots = q.permanent_alloc();
                    a->device.fast_counter = window_exec.d_fast_hits;
                    a->device.tier0_counter = window_exec.d_tier0_hits;
                }
            }
            layers[il]=std::move(a);
        }
        window_exec.device=strata::hy4_flash::own::engine_device();
        int khz=0;
        if(cudaDeviceGetAttribute(&khz,cudaDevAttrClockRate,window_exec.device)==cudaSuccess&&khz>0)
            window_exec.cycles_per_ms=khz;
        window_exec.layers=std::move(layers);
        window_exec.cpu=std::move(cpu);
        if (use_window_peer && peer_ptr.size() < slot_of.size() && peer_slot.size() < slot_of.size()) {
            prefill_peer_arena_from_window();
        }
        std::fprintf(stderr,"HY4_FLASH_WINDOW_SUPPLY initialized scratch_bytes=%zu staging=existing-overflow source=%s\n",bytes,
            ssd_active ? "direct-io-ssd-store" :
            (exclusive?"gpu-ram":(file.expert_pin_ready()?"hybrid-pinned-mmap":(window_exec.staging?"staged-mmap":"pinned-mmap"))));
    }
    window_exec.tokens=tokens;
    window_exec.stagger_mid=resolve_stagger_mid(tokens);
    t1_resume();
    if (async_device_plan && (async_map_dirty || async_dirty_mask)) {
        if (!upload_device_map()) return false;
    }
    for(auto& a:window_exec.layers)if(a) {
        a->device.tokens=tokens;
        a->device.stagger_mid=window_exec.stagger_mid;
        if (async_device_plan && async_device_slots != nullptr && a->pool >= 0 && a->pool < n_pools) {
            a->device.device_slot_of = async_device_slots + (std::size_t) a->block * (std::size_t) n_expert;
            a->device.n_expert = n_expert;
            a->device.permanent_slots = pools[a->pool].permanent_alloc();
            a->device.fast_counter = window_exec.d_fast_hits;
            a->device.tier0_counter = window_exec.d_tier0_hits;
        }
    }
    if(!window_exec.worker.joinable()) {
        if(window_exec.cpu)window_exec.cpu->thread=std::thread([this]{window_cpu_loop();});
        window_exec.worker=std::thread([this]{window_loop();});
        while(!window_exec.started.load())std::this_thread::yield();
    }
    return !window_exec.failed.load();
}
