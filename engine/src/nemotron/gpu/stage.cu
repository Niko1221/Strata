// gpu: expert slot LFU and the pinned-RAM expert cache staging
//
// Two tiers feed the VRAM expert slots (d_slots): a pinned-RAM cache of whole expert blobs keyed by
// (layer, expert) (h_cache, sized by STRATA_NEMO_HCACHE_MB) and the mmap-ed pack file behind it.  A missed
// expert whose blob is already in the cache goes VRAM-ward with one H2D DMA (no host memcpy); otherwise the
// copy workers stage it from the pack into the cache and the same DMA follows.  A repeated miss of an expert
// evicted from VRAM is therefore served from RAM, not from the pack again.  Both tiers rank their evictions
// by the global request count (heat): the VRAM slots converge to the hottest experts seen so far and the
// pinned cache keeps the next hottest ones.

#include "internal.hpp"
#include "stats_log.hpp"

namespace strata::nemotron {

/// Picks the slot for (il, ex) and books it in the LFU rank; a hit leaves the slot in place and sets
/// *fresh=false.  A miss evicts the resident expert with the lowest global request count (ties: oldest LRU
/// stamp).  A hit also frees the now-redundant pinned copy of the expert when its buffer is idle.
int GpuForward::Impl::slot_reserve(uint64_t il, int ex, bool* fresh) {
    const int key = (int)il * (int)g->n_expert + ex;
    ++heat[(size_t)key];
    auto it = slot_map.find(key);
    if (it != slot_map.end()) {
        ++hits;
        slot_stamp[(size_t)it->second] = ++tick;
        slot_epochs[(size_t)it->second] = slot_epoch;
        *fresh = false;
        BlockStatsLog::log_reserve(key, true);  // S4 step 1: hit event for the indexer's offline training
        return it->second;
    }
    ++misses;
    if (n_slots <= 0) throw std::runtime_error("nemotron gpu: no expert slots (VRAM budget too small)");
    int s;
    if (n_loaded < n_slots) {
        s = (int)n_loaded++;
    } else {
        // step 3 (STRATA_NEMO_LIVE=1): rank the evict by policy heat instead of the global count; fall back to
        // the count when no resident expert is colder than the candidate (gpolicy.victim returns -1).
        int victim = live_on ? gpolicy.victim(slot_key, n_loaded, key) : -1;
        if (victim >= 0) {
            s = slot_map[victim];
            slot_map.erase(victim);
        } else {
            // LFU: the resident expert with the lowest global request count (ties: oldest LRU stamp); a slot
            // used in this layer's epoch is never a victim while an older one exists.  The saved slot is the
            // queue position in g_slot/the hit list, so the kernels of this layer keep reading what they expect.
            int bs = -1;
            uint32_t bh = UINT32_MAX;
            uint64_t bt = UINT64_MAX;
            for (int64_t i = 0; i < n_loaded; ++i) {
                if (slot_epochs[(size_t)i] == slot_epoch) continue;
                const uint32_t h = heat[(size_t)slot_key[(size_t)i]];
                if (h < bh || (h == bh && slot_stamp[(size_t)i] < bt)) {
                    bs = (int)i;
                    bh = h;
                    bt = slot_stamp[(size_t)i];
                }
            }
            if (bs < 0) {   // every slot belongs to this epoch (n_slots below the layer's width): plain LFU
                for (int64_t i = 0; i < n_loaded; ++i) {
                    const uint32_t h = heat[(size_t)slot_key[(size_t)i]];
                    if (h < bh || (h == bh && slot_stamp[(size_t)i] < bt)) {
                        bs = (int)i;
                        bh = h;
                        bt = slot_stamp[(size_t)i];
                    }
                }
            }
            s = bs;
            slot_map.erase(slot_key[(size_t)s]);
        }
    }
    slot_key[(size_t)s] = key;
    slot_map[key] = s;
    slot_stamp[(size_t)s] = ++tick;
    slot_epochs[(size_t)s] = slot_epoch;
    *fresh = true;
    BlockStatsLog::log_reserve(key, false);  // S4 step 1: miss event (the slot had to be loaded)
    return s;
}

/// Takes the pinned-RAM cache buffer of the (layer, expert) key: a hit only refreshes its LRU stamp; a miss
/// takes a free buffer, or evicts the buffer whose expert has the lowest global request count (ties: oldest
/// LRU stamp) and whose last H2D DMA completed.  Only the buffers in hc_pending are probed with
/// cudaEventQuery, so a miss stays plain-array work; when every buffer has an upload in flight the coldest
/// one is waited for.
int GpuForward::Impl::hc_acquire(int key, bool* hit) {
    *hit = false;
    if (hc_n <= 0) return -1;
    auto it = hc_map.find(key);
    if (it != hc_map.end()) {
        const int c = it->second;
        hc_stamp[(size_t)c] = ++hc_tick;
        hc_busy[(size_t)c] = 1;
        *hit = true;
        ++hc_hits;
        return c;
    }
    ++hc_misses;
    int c = -1;
    for (int64_t i = 0; i < hc_n; ++i) {
        if (hc_key[(size_t)i] < 0) { c = (int)i; break; }
    }
    if (c < 0) {
        for (size_t pi = 0; pi < hc_pending.size();) {   // completed uploads leave the pending list
            const int b = hc_pending[pi];
            if (cudaEventQuery(hc_ev[(size_t)b]) == cudaSuccess) {
                hc_used[(size_t)b] = 0;
                hc_pending[pi] = hc_pending.back();
                hc_pending.pop_back();
            } else {
                ++pi;
            }
        }
        uint32_t bh = UINT32_MAX;
        uint64_t bt = UINT64_MAX;
        for (int64_t i = 0; i < hc_n; ++i) {
            if (hc_used[(size_t)i] || hc_busy[(size_t)i]) continue;   // upload in flight, or handed out and not issued yet
            const uint32_t h = heat[(size_t)hc_key[(size_t)i]];
            if (h < bh || (h == bh && hc_stamp[(size_t)i] < bt)) {
                bh = h;
                bt = hc_stamp[(size_t)i];
                c = (int)i;
            }
        }
        if (c < 0) {   // every buffer has an upload in flight: take the coldest and wait for its DMA
            uint32_t oh = UINT32_MAX;
            uint64_t ot = UINT64_MAX;
            for (int64_t i = 0; i < hc_n; ++i) {
                if (hc_busy[(size_t)i]) continue;   // issued to a job, its DMA is not recorded yet: cannot be waited for
                const uint32_t h = heat[(size_t)hc_key[(size_t)i]];
                if (h < oh || (h == oh && hc_stamp[(size_t)i] < ot)) {
                    oh = h;
                    ot = hc_stamp[(size_t)i];
                    c = (int)i;
                }
            }
            if (c < 0) throw std::runtime_error("nemotron gpu: expert cache has no evictable buffer");
            cu(cudaEventSynchronize(hc_ev[(size_t)c]), "hc ev sync");
            hc_used[(size_t)c] = 0;
        }
        hc_map.erase(hc_key[(size_t)c]);
    }
    hc_key[(size_t)c] = key;
    hc_stamp[(size_t)c] = ++hc_tick;
    hc_map[key] = c;
    hc_busy[(size_t)c] = 1;
    return c;
}

/// Hands the expert blob to the staging: a cache hit returns a direct job (no copy workers, the H2D reads the
/// cache buffer as is); a miss splits the pack-file blob into four segments for the copy workers, written into
/// the expert's pinned cache buffer.  Returns the job id.
int64_t GpuForward::Impl::slot_publish(uint64_t il, int ex, int s) {
    (void)s;
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t ff = (int64_t)g->expert_ff;
    const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
    if ((int64_t)up_row * ff + (int64_t)dn_row * e != slot_bytes)
        throw std::runtime_error("nemotron gpu: expert slot size mismatch in layer " + std::to_string(il));
    const int key = (int)il * (int)g->n_expert + ex;
    bool hit = false;
    const int hcs = hc_acquire(key, &hit);
    if (hcs < 0) throw std::runtime_error("nemotron gpu: the pinned expert cache has no buffer");
    uint8_t* dst = h_cache + (size_t)hcs * (size_t)slot_bytes;
    StageJob& jb = stage_jobs[(size_t)(job_pub % kStageJobs)];
    jb.ring = hcs;
    jb.direct = hit;
    if (!hit) {
        const uint8_t* up = f->tensor_data(*lw.ffn_up_exps) + (size_t)ex * (size_t)ff * up_row;
        const uint8_t* dn = f->tensor_data(*lw.ffn_down_exps) + (size_t)ex * (size_t)e * dn_row;
        const size_t up_bytes = (size_t)ff * up_row;
        const size_t dn_bytes = (size_t)e * dn_row;
        // the host copy is the bottleneck (5.35 MiB per expert): up and down are each split across half the
        // workers, so every worker copies one contiguous segment
        constexpr int kHalf = kCopyWorkers / 2;
        for (int h = 0; h < kHalf; ++h) {
            const size_t u0 = up_bytes * (size_t)h / kHalf, u1 = up_bytes * (size_t)(h + 1) / kHalf;
            jb.dst[h] = dst + u0;                          jb.src[h] = up + u0;   jb.sz[h] = u1 - u0;
            const size_t d0 = dn_bytes * (size_t)h / kHalf, d1 = dn_bytes * (size_t)(h + 1) / kHalf;
            jb.dst[kHalf + h] = dst + up_bytes + d0;       jb.src[kHalf + h] = dn + d0;   jb.sz[kHalf + h] = d1 - d0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(copy_mu);
        job_armed[(size_t)(job_pub % kStageJobs)] = 0;   // ring-slot reuse: this job starts unarmed (STAGE-V2)
        ++job_pub;
    }
    if (!hit) copy_cv.notify_all();
    if (sp) slot_host_ms += tm.total();
    return job_pub - 1;
}

/// Waits for the four staging segments of the job (a direct job needs none), then uploads the slot from the
/// pinned cache buffer and makes the compute stream wait for it.
void GpuForward::Impl::slot_finish(int s, int64_t job) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const StageJob& jb = stage_jobs[(size_t)(job % kStageJobs)];
    if (!jb.direct) {
        std::unique_lock<std::mutex> lk(copy_mu);
        copy_cv.wait(lk, [&] {
            for (int w = 0; w < kCopyWorkers; ++w)
                if (job_cur[w] <= job) return false;
            return true;
        });
    }
    if (sp) copy_wait_ms += tm.stop();
    const int hcs = jb.ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    if (sp) stream_wait_ms += tm.stop();
    cu(cudaMemcpyAsync(dst, h_cache + (size_t)hcs * (size_t)slot_bytes, (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy),
       "slot h2d");
    cu(cudaEventRecord(hc_ev[(size_t)hcs], st_copy), "hc ev");   // the buffer is free for reuse once this DMA is done
    hc_used[(size_t)hcs] = 1;
    hc_busy[(size_t)hcs] = 0;
    hc_pending.push_back(hcs);
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
    if (sp) { stream_wait_ms += tm.stop(); slot_host_ms += tm.total(); }
}

/// STAGE-V2: enqueues the slot upload when all four workers already passed this job (a direct job always is);
/// returns false without enqueueing while the workers lag, then the caller falls back to the blocking slot_finish.
bool GpuForward::Impl::slot_arm(int s, int64_t job) {
    const size_t j = (size_t)(job % kStageJobs);
    if (job_armed[j]) return true;   // already enqueued: commit only needs the stream-side wait
    const StageJob& jb = stage_jobs[j];
    if (!jb.direct) {
        std::lock_guard<std::mutex> lk(copy_mu);
        for (int w = 0; w < kCopyWorkers; ++w)
            if (job_cur[w] <= job) return false;
    }
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const int hcs = jb.ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    cu(cudaMemcpyAsync(dst, h_cache + (size_t)hcs * (size_t)slot_bytes, (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy),
       "slot h2d");
    cu(cudaEventRecord(hc_ev[(size_t)hcs], st_copy), "hc ev");
    hc_used[(size_t)hcs] = 1;
    hc_busy[(size_t)hcs] = 0;
    hc_pending.push_back(hcs);
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    job_armed[j] = 1;
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    return true;
}

/// STAGE-V2: makes the compute stream wait for the slot upload without blocking the host - the upload is armed
/// now when the workers allow it, otherwise the old blocking slot_finish runs unchanged.
void GpuForward::Impl::slot_commit(int s, int64_t job) {
    if (slot_arm(s, job)) {
        const bool sp = stage_prof_on();
        SpanTimer tm(sp);
        cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
        if (sp) stream_wait_ms += tm.stop();
        return;
    }
    slot_finish(s, job);
}

int GpuForward::Impl::expert_slot(uint64_t il, int ex) {
    bool fresh = false;
    const int s = slot_reserve(il, ex, &fresh);
    if (!fresh) return s;
    slot_finish(s, slot_publish(il, ex, s));
    return s;
}
}  // namespace strata::nemotron
