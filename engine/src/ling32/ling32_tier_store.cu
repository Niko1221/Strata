// src/ling32/ling32_tier_store.cu - see ling32_tier_store.hpp
#include "ling32_tier_store.hpp"

#include "strata/core/dma_batch.hpp"
#include "strata/platform/direct_file.hpp"
#include "ling32_cpu_expert.hpp"
#include "ling32_trace.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <cmath>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(STRATA_USE_SYCL)
#include <unordered_map>
#endif

namespace strata::ling32 {

namespace {
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
constexpr uint64_t kPiece = 32ull << 20;   // start-up read size
[[noreturn]] void fatal(const std::string& m) {
    std::fprintf(stderr, "strata-ling32 tier store: FATAL: %s\n", m.c_str());
    std::fflush(stderr);
    std::abort();
}
}  // namespace

#if defined(STRATA_USE_SYCL)
// Intel GPUs (Level Zero): one allocation is limited (4 GiB on Alchemist, for malloc_device AND malloc_host: measured on the A750) and the big blocks of this store (the hot prefix on the card, the warm prefix
// in pinned RAM) are many GiB.  Under SYCL they are LISTS of allocations cut at slab ends; ChunkPtr keeps the `base + offset` spelling of the shared code: `host + rel` is the address of byte rel of the
// logical block.  A slab never straddles two chunks (the cuts are slab ends); a long range (a piece read, the MTP block) is split by the caller (read pieces per chunk, ChunkPtr::write).
struct ChunkSet {
    std::vector<uint64_t> start, size;
    std::vector<uint8_t*> base;
    uint64_t total = 0;
    size_t find(uint64_t rel) const {   // the chunk that holds byte rel (the last one for rel == total)
        size_t i = 0;
        while (i + 1 < base.size() && rel >= start[i] + size[i]) ++i;
        return i;
    }
};
struct ChunkPtr {
    const ChunkSet* cs = nullptr;
    explicit ChunkPtr(const ChunkSet* c = nullptr) : cs(c) {}
    explicit operator bool() const { return cs && !cs->base.empty(); }
    template <class T>
    uint8_t* operator+(T rel_) const {
        const uint64_t rel = static_cast<uint64_t>(rel_);
        const size_t i = cs->find(rel);
        return cs->base[i] + (rel - cs->start[i]);
    }
    void write(uint64_t rel, const uint8_t* src, uint64_t n) const {   // memcpy into the logical block, split at the chunk borders
        while (n) {
            const size_t i = cs->find(rel);
            const uint64_t room = cs->start[i] + cs->size[i] - rel, k = std::min(room, n);
            std::memcpy(cs->base[i] + (rel - cs->start[i]), src, static_cast<size_t>(k));
            rel += k; src += k; n -= k;
        }
    }
};

// O_DIRECT reads into Level Zero host memory (sycl::malloc_host / aligned_alloc_host) fail with EFAULT (measured on the A750: the driver maps these blocks in a way get_user_pages cannot pin; ordinary
// posix_memalign memory reads fine).  A read whose destination is USM memory therefore lands in an ordinary 4 KiB-aligned bounce buffer first and is copied into the destination by the thread that collects the
// completion; any other destination is read directly.  The API is DirectFile's (the store only uses open / close / submit / wait / wake).
struct SyDirectFile {
    platform::DirectFile in;
    struct Pend { uint64_t tag = 0; void* dst = nullptr; uint8_t* buf = nullptr; size_t cap = 0; };
    struct Job { Pend p; uint32_t bytes = 0; bool ok = false; };
    struct Done { uint64_t tag = 0; uint32_t bytes = 0; bool ok = false; };
    std::mutex mu;
    std::unordered_map<uint64_t, Pend> pend;
    std::vector<std::pair<uint8_t*, size_t>> freel;   // pooled bounce buffers (<= 16 MiB each)
    uint64_t next_id = 1;
    bool bounce_all = false;                           // STRATA_SY_DIO_DIRECT=1: try the direct read into USM memory (Windows NO_BUFFERING may accept it)
    // The bounce -> destination copies run on a small pool of threads (STRATA_SY_COPY_THREADS, default 4; 0: on the thread that collects the completions, the old behaviour): a single thread
    // copying 4 MiB per read caps the whole store at one core's memcpy rate (~4-8 GB/s, a third of what the drive reads) and delays everything else that thread does.  A completion is handed to the
    // caller only after its copy has finished; the finishing copy thread wakes the caller's wait.
    std::mutex cmu;
    std::condition_variable ccv;
    std::deque<Job> jobs;
    std::vector<Done> done;
    std::vector<std::thread> pool;
    bool cstop = false;
    std::atomic<uint64_t> st_copies{0}, st_bytes{0}, st_ns{0};   // STRATA_SY_COPY_STATS=1: printed when the file is closed
    bool stats = false;

    SyDirectFile() {
        const char* e = std::getenv("STRATA_SY_DIO_DIRECT");
        bounce_all = !(e && e[0] == '1');
        const char* t = std::getenv("STRATA_SY_COPY_THREADS");
        const int nt = t ? std::atoi(t) : 4;
        const char* s = std::getenv("STRATA_SY_COPY_STATS");
        stats = s && s[0] == '1';
        for (int i = 0; i < nt && i < 32; ++i) pool.emplace_back([this] { copy_main(); });
    }
    ~SyDirectFile() { close(); }
    bool open(const std::string& path, std::string& err) { return in.open(path, err); }
    void close() {
        {
            std::lock_guard<std::mutex> g(cmu);
            cstop = true;
        }
        ccv.notify_all();
        for (auto& t : pool)
            if (t.joinable()) t.join();
        pool.clear();
        if (stats && st_copies.load()) std::fprintf(stderr, "tier store: bounce copies %llu, %.2f GiB, %.3f s of copy time (summed over the copy threads)\n", static_cast<unsigned long long>(st_copies.load()),
                                                    static_cast<double>(st_bytes.load()) / 1073741824.0, static_cast<double>(st_ns.load()) * 1e-9);
        st_copies = 0;
        in.close();
        std::lock_guard<std::mutex> g(mu);
        for (auto& f : freel) platform::DirectFile::free_aligned(f.first);
        freel.clear();
    }
    void wake() { in.wake(); }
    uint8_t* acquire(size_t len, size_t& cap) {
        {
            std::lock_guard<std::mutex> g(mu);
            size_t best = freel.size();
            for (size_t i = 0; i < freel.size(); ++i)
                if (freel[i].second >= len && freel[i].second <= 2 * len && (best == freel.size() || freel[i].second < freel[best].second)) best = i;
            if (best < freel.size()) { uint8_t* p = freel[best].first; cap = freel[best].second; freel.erase(freel.begin() + static_cast<long>(best)); return p; }
        }
        cap = (len + 4095) / 4096 * 4096;
        return static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(cap));
    }
    void release(uint8_t* p, size_t cap) {
        std::lock_guard<std::mutex> g(mu);
        if (cap <= (16u << 20) && freel.size() < 64) freel.emplace_back(p, cap);
        else platform::DirectFile::free_aligned(p);
    }
    void do_copy(const Job& j) {
        if (j.ok && j.bytes) {
            const auto t0 = std::chrono::steady_clock::now();
            std::memcpy(j.p.dst, j.p.buf, j.bytes);
            if (stats) {
                st_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                st_bytes += j.bytes;
                ++st_copies;
            }
        }
        release(j.p.buf, j.p.cap);
    }
    void copy_main() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(cmu);
                ccv.wait(lk, [this] { return cstop || !jobs.empty(); });
                if (jobs.empty()) return;   // stopping
                j = std::move(jobs.front());
                jobs.pop_front();
            }
            do_copy(j);
            {
                std::lock_guard<std::mutex> lk(cmu);
                done.push_back(Done{j.p.tag, j.bytes, j.ok});
            }
            in.wake();   // the thread blocked in wait() collects it
        }
    }
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
        const bool bounce = bounce_all && strata::sy::is_usm(buffer);
        Pend p;
        p.tag = tag;
        p.dst = buffer;
        if (bounce) {
            p.buf = acquire(length, p.cap);
            if (!p.buf) { err = "tier store: no memory for an O_DIRECT bounce buffer"; return false; }
        }
        uint64_t id;
        {
            std::lock_guard<std::mutex> g(mu);
            id = next_id++;
            pend.emplace(id, p);
        }
        if (!in.submit(offset, bounce ? static_cast<void*>(p.buf) : buffer, length, id, err)) {
            std::lock_guard<std::mutex> g(mu);
            pend.erase(id);
            if (bounce) { platform::DirectFile::free_aligned(p.buf); }
            return false;
        }
        return true;
    }
    int wait(platform::Completion* out, int max, int timeout_ms) {
        // finished copies first (they never wait for the drive)
        int m = 0;
        {
            std::lock_guard<std::mutex> g(cmu);
            while (m < max && !done.empty()) {
                out[m].tag = done.front().tag;
                out[m].bytes = done.front().bytes;
                out[m].ok = done.front().ok;
                done.erase(done.begin());
                ++m;
            }
        }
        if (m == max) return m;
        // a copy that finishes between the check above and the blocking wait below wakes it (in.wake() queues a completion), so no timeout is lost
        platform::Completion tmp[64];
        const int room = max - m < 64 ? max - m : 64;
        const int n = in.wait(tmp, room, m > 0 ? 0 : timeout_ms);
        for (int i = 0; i < n; ++i) {
            if (tmp[i].tag == platform::DirectFile::WAKE_TAG) {
                out[m++] = tmp[i];
                continue;
            }
            Pend p;
            {
                std::lock_guard<std::mutex> g(mu);
                auto it = pend.find(tmp[i].tag);
                if (it == pend.end()) continue;
                p = it->second;
                pend.erase(it);
            }
            if (!p.buf) {   // read straight into its destination
                out[m] = tmp[i];
                out[m].tag = p.tag;
                ++m;
            } else if (pool.empty()) {   // STRATA_SY_COPY_THREADS=0: copy here
                Job j{p, tmp[i].bytes, tmp[i].ok};
                do_copy(j);
                out[m] = tmp[i];
                out[m].tag = p.tag;
                ++m;
            } else {
                {
                    std::lock_guard<std::mutex> g(cmu);
                    jobs.push_back(Job{p, tmp[i].bytes, tmp[i].ok});
                }
                ccv.notify_one();
            }
        }
        return m;
    }
};
#endif

struct ExpertStore::Impl {
    const Ling32File& f;
    const GpuModel& m;
    TierPlan plan;
    StoreOptions so;
    int E = 0, first_k = 0, top_k = 8, n_gi = 0;
    uint64_t sec4_off = 0, vp = 0, rp = 0, slot_bytes = 0;
    std::vector<ExpertDesc> ed_own;   // the model's expert table, followed by the MTP layer's 512 experts when the store serves them (GpuModel::mtp_pool)
    const std::vector<ExpertDesc>& ed;
    int n_gi_all = 0;                 // n_gi + E with the MTP experts, else n_gi
    uint64_t rp_file = 0, mtp_host_bytes = 0;   // rp = rp_file (read from the file) + the sidecar's Section 4 copied behind it
    bool mtp_in = false;

    // memory
#if defined(STRATA_USE_SYCL)
    ChunkSet vram_cs, host_cs;       // the hot prefix on the card / the warm prefix in pinned RAM, each as a list of allocations (see ChunkPtr)
    ChunkPtr vram{&vram_cs};
    ChunkPtr host{&host_cs};         // warm prefix, pinned (or one ordinary-pages block when the system refused the pinned allocations)
    bool host_fallback = false;      // `host` is the single ordinary-pages block of host_region
#else
    uint8_t* vram = nullptr;
    uint8_t* host = nullptr;         // warm prefix, pinned
#endif
    bool host_registered = false;    // Windows HIP: VirtualAlloc + cudaHostRegister instead of cudaHostAlloc
    bool host_pageable = false;      // cudaHostAlloc was refused: `host` is ordinary pages, its front host_pinned_bytes registered with cudaHostRegister (see host_region)
    uint64_t host_pinned_bytes = 0;
    bool ring_pageable = false;      // the same for the SSD ring
    uint64_t ring_pinned_bytes = 0;
    size_t host_bytes = 0;
    static constexpr int kDynChunk = 64;                    // small dynamic slots are allocated in chunks of this many: the lazy latent KV gives whole tail chunks back (release_bytes)
    std::vector<uint8_t*> dyn_chunks;                       // dyn[0, n_small): chunk c holds slots [c * kDynChunk, ...), nullptr once released
    int dyn_dead = 0;                                       // slots of released chunks (state 4: never picked, never filled)
#if defined(STRATA_USE_SYCL)
    ChunkSet dynbig_cs;              // the big size class as a list of allocations (the per-allocation limit of Alchemist cards)
    ChunkPtr dynb_big{&dynbig_cs};   // the big size class (max_slab slots), after the small ones in the dyn[] index space
#else
    uint8_t* dynb_big = nullptr;     // the big size class (max_slab slots), after the small ones in the dyn[] index space
#endif
    int n_small = 0;                 // dyn[0, n_small): slots of slot_small bytes; dyn[n_small, size): slots of slot_bytes (n_small == dyn.size(): one size)
    uint64_t slot_small = 0;
    uint8_t* ringb = nullptr;        // pinned
    uint8_t* ringb_dev = nullptr;    // the device-visible address of the ring (equal to ringb where the host pointer is valid on the device; the in-place reads of kind 3 use it)
#if defined(STRATA_USE_SYCL)
    ChunkPtr host_dev{&host_cs};     // pinned (malloc_host) memory has the same address on the device
#else
    uint8_t* host_dev = nullptr;     // the same for the warm prefix (a registered VirtualAlloc range on Windows: the device address may differ from the host one)
#endif
    const uint8_t** d_tab = nullptr; // device table [n_gi]
    std::vector<const uint8_t**> h_tab;   // pinned, one [E] window per pass
    int* h_ridx = nullptr;           // pinned
    cudaStream_t pf = nullptr;
    uint64_t gpu_alloc = 0, pinned_alloc = 0;
#if defined(STRATA_USE_SYCL)
    SyDirectFile df;
#else
    platform::DirectFile df;
#endif

    // state (mu)
    std::mutex mu;
    std::condition_variable cv;
    struct Dyn {
        int gi = -1;
        uint8_t state = 0;           // 0 empty, 1 loading (copy not enqueued yet), 2 loaded (copy enqueued; ev recorded when pf)
        bool pf = false, used = false, ev_valid = false;
        uint64_t tag = 0;
        int pass_used = 0, fwd = -1, layer = -1;
        int hint_fwd = -1, hint_layer = -1;   // a lookahead prediction says this resident expert is wanted by layer hint_layer of forward hint_fwd: keep it
        cudaEvent_t ev = nullptr;
    };
    struct Ring {
        int gi = -1;
        uint8_t state = 0;           // 0 free, 1 reading, 2 filled, 3 copying out (ev)
        bool promote = false, ev_valid = false;
        int pend = 0;                // pieces of the read still outstanding (a slab read can be split into parallel pieces: STRATA_L32_SPLIT)
        double t_sub = 0;            // when the read was submitted (statistics)
        uint64_t tag = 0;
        int pass_used = 0, fwd = -1, layer = -1;
        cudaEvent_t ev = nullptr;
    };
    std::vector<Dyn> dyn;
    std::vector<Ring> ring;
    std::vector<int> dyn_of, ring_of;
    uint64_t step = 0;
    int cur_layer = -1, fwd_id = 0, cur_tokens = 0;
    TierStats S;

    // the current layer
    struct Item {
        int eid = 0, gi = 0, count = 0, kind = 0;  // kind: 0 vram, 1 dyn hit, 2 zc host, 3 zc ring, 4 stage
        uint64_t off = 0, bytes = 0;
        const uint8_t* ptr = nullptr;
        int dslot = -1, rslot = -1, group = 0;
        bool src_host = false;
        const uint8_t* hptr = nullptr;   // host address of the slab in the RAM tier (its slot)
        cudaEvent_t wait_ev = nullptr;
    };
    // ---- CPU co-execution of cold misses (decode layers; bit-identical arithmetic, ling32_cpu_expert.hpp)
    int cpu_max = 0, cpu_cap = 0, cpu_nthreads = 0, ncpu = 0, Dm = 0, Im = 0;
    struct CpuItem { int item = -1, pair = 0, gi = 0; const uint8_t* src = nullptr; };
    CpuItem cpu_it[16];
    uint8_t* cpu_stub = nullptr;            // device: cpu_max stub slabs (the S_xd of the CPU's experts; the rest zero) the kernels read for those pairs
    float *h_ah = nullptr, *xT_ah = nullptr, *h_gu = nullptr, *h_actp = nullptr, *xT_act = nullptr, *h_ye = nullptr;   // pinned / host buffers (cpu_max rows each)
    cudaStream_t cpu_stream = nullptr;
    const float* cd_ah = nullptr;
    float *cd_gu = nullptr, *cd_actp = nullptr, *cd_ye = nullptr;
    struct Pool {
        std::vector<std::thread> th;
        std::mutex m;
        std::condition_variable cv, cvd;
        std::deque<std::function<void()>> q;
        int pending = 0;
        bool stop = false;
        void start(int n) {
            for (int i = 0; i < n; ++i)
                th.emplace_back([this] {
                    for (;;) {
                        std::function<void()> f;
                        {
                            std::unique_lock<std::mutex> lk(m);
                            cv.wait(lk, [&] { return stop || !q.empty(); });
                            if (stop && q.empty()) return;
                            f = std::move(q.front());
                            q.pop_front();
                        }
                        f();
                        std::lock_guard<std::mutex> lk(m);
                        if (--pending == 0) cvd.notify_all();
                    }
                });
        }
        void submit(std::function<void()> f) {
            { std::lock_guard<std::mutex> lk(m); q.push_back(std::move(f)); ++pending; }
            cv.notify_one();
        }
        void wait() { std::unique_lock<std::mutex> lk(m); cvd.wait(lk, [&] { return pending == 0; }); }
        ~Pool() {
            { std::lock_guard<std::mutex> lk(m); stop = true; }
            cv.notify_all();
            for (auto& t : th) t.join();
        }
    } pool;
    // ---- --turbo-ssd (opt-in, approximate)
    bool turbo_cap = false, turbo_on = false;
    int Dm_all = 0;                         // hidden size (the ye row length)
    float turbo_thr = 0.90f;
    float* h_rwt = nullptr;                 // pinned: the layer router weights read back
    float* d_rw_route = nullptr;            // device (engine): router weights [N * top_k], rewritten when experts are skipped
    float* d_ye_route = nullptr;            // device (engine): ye pair rows, cleared for skipped pairs
    FILE* trace = nullptr;                  // STRATA_L32_ROUTE_TRACE=FILE (measurement only)
    bool fake_floor = false;               // STRATA_L32_TIER_FAKE=1: timing floor (see prepare)
    std::vector<int> fake_eid;
    std::vector<Item> items;
    std::vector<std::vector<int>> groups;   // stage items per group (item indices)
    int n_pass = 1, cur_il = 0, cur_np = 0;
    std::vector<int> cnt;                   // per expert id
    std::vector<int> item_of_eid;

    // prefetch
    struct Req { int fwd, il, k, n; std::vector<int> ranked; bool full = false; int evict_below = 0; };   // full: a layer-major span hint (layer_hint): every non-resident expert of layer il
    bool spin_sync = false;                          // STRATA_L32_TIER_SPIN=1: the per-layer wait spins
    bool early_route = false;                        // STRATA_L32_ROUTE_EARLY=1: route_begin() enqueues the routing copy + event before the shared expert (decode layers, single stream)
    bool route_pre = false;                          // a route_begin() copy of layer route_pre_il is in flight
    int route_pre_il = -1;
    cudaEvent_t route_ev = nullptr;
    int pf_lead = 2;                                // prefetch is issued when the compute is at most this many layers before the target layer (0: as soon as the prediction arrives)
    int pf_k = 0;                                   // which predictor drives prefetching and hints (0: the mode own: B k = 2, C k = 4); 1 / 2 / 4 for the measurements
    int n_moe = 0, pf_scan = 8, hint_rank = 0;   // prefetch: rank cut-off of the predicted list, how many predicted ranks protect a resident expert from eviction
    uint64_t inflight_cap = 8ull << 20;                   // prefetch: at most this many bytes of prefetch copies unfinished (0: no limit)
    int pf_ssd_cap = 0;                                   // prefetch: at most this many SSD prefetch reads unfinished (0: no limit)   STRATA_L32_PF_SSD_INFLIGHT
#if defined(STRATA_USE_HIP)
    int pf_verify = 0;                                    // HIP: not measured yet (L32-HIP)
#else
    int pf_verify = 4;                                    // CUDA: 4 experts per layer (RTX 5090, MTP K = 1 / adaptive: 116.8 -> 121.4 tok/s; 8 and 12 give the same)
#endif
    // pf_verify: experts per layer prefetched for a speculative verify batch (2..16 tokens, from the union of the rows); 0: none   STRATA_L32_PF_VERIFY
    std::atomic<bool> gated{false};                     // the prefetch worker waits for the compute to come within `pf_lead` layers of queued requests
    bool pf_cov = false;                                  // STRATA_L32_PF_COV=1: coverage statistics of history and of the predicted unions (also makes small batches compute predictions)
    std::vector<std::vector<int>> pred_u, hist_items;     // per MoE layer: the ranked union of the predicted lists of the last batch, the experts of the previous forward
    std::vector<int> pred_u_fwd;
    // ---- the adaptive warm (RAM) tier: the RAM tier is a set of slots of the exact size of the slabs; an SSD-resident expert that is used often is copied from the ring into a spare slot of its size class and the least used
    // resident of that class is demoted (its slot quarantined for a while: the GPU may still read it).  Exact by construction: the same bytes, only the location changes.   STRATA_L32_ADAPT=1
    struct RamSlot { uint64_t host_off = 0; uint32_t bytes = 0; int gi = -1; };
    std::vector<RamSlot> rslots;
    std::vector<int> ram_slot_of;                          // gi -> slot (-1: not in the RAM tier)
    std::map<uint32_t, std::vector<int>> cls_all, cls_spare;   // slab size -> slots (resident or not), spare slots
    std::vector<std::pair<int, long long>> quarantine;     // (slot, the step after which it is a spare again)
    bool adapt_on = false;
    double ad_decay = 0.99, ad_margin = 0.5, ad_min = 2.0;
    int ad_qmax = 16, ad_spare = 8, ad_quar = 24;
    std::vector<float> uc;                                 // decayed use counts per expert
    std::vector<long long> ut;
    struct Promo { int gi, rs, tries; };
    std::deque<Promo> promo_q;
    std::vector<float> ad_c0, ad_c1;                       // decayed use counts per expert (statistics of the adaptive-tier ceiling)
    std::vector<long long> ad_t, ad_h0, ad_h1;
    double ad_thr[2] = {1e30, 1e30};
    long long ad_thr_at = -1000000, ad_cap = 0;
    int io_split = 1;                                     // pieces per SSD slab read (STRATA_L32_SPLIT)
    bool pf_ssdonly = false;                              // decode prefetch only for SSD-resident experts (the RAM tier and the card are left to the demand path)   STRATA_L32_PF_SSDONLY=1
    bool pf_nossd = false, pf_nopromote = false;         // experiments: no SSD prefetch at all (STRATA_L32_PF_NOSSD=1) / SSD prefetch reads stay in the ring, no copy to a slot (STRATA_L32_PF_NOPROMOTE=1)
    bool pf_ssd_idle = false;                            // prefetch: no SSD prefetch while a demand read is unfinished               STRATA_L32_PF_SSD_IDLE=1
    std::vector<int> pred_buf, pred_fwd;           // the last decode prediction per (predictor, layer): ranked ids, forward id
    std::vector<double> pred_t;
    std::mutex qmu;
    std::deque<Req> queue;
    std::thread worker;
    std::atomic<bool> stop{false};

    Impl(const Ling32File& ff, const GpuModel& mm) : f(ff), m(mm), ed_own(mm.experts), ed(ed_own) {}

    // ------------------------------------------------------------------ setup
    bool init(const TierPlan& pl, const StoreOptions& o, std::string& err) {
        plan = pl;
        so = o;
        const Cfg& c = f.cfg();
        E = c.n_exp;
        first_k = c.first_k_dense;
        top_k = c.top_k;
        n_gi = c.n_moe() * E;
        n_moe = c.n_moe();
        pred_buf.assign(static_cast<size_t>(3) * n_moe * 32, -1);
        pred_fwd.assign(static_cast<size_t>(3) * n_moe, -1);
        pred_t.assign(static_cast<size_t>(3) * n_moe, 0.0);
        sec4_off = f.section_offset(4);
        vp = plan.vram_prefix_bytes;
        rp_file = plan.ram_prefix_bytes;
        rp = rp_file;
        slot_bytes = plan.slot_bytes;
        if (static_cast<int>(ed.size()) != n_gi) { err = "tier store: the model's expert table has the wrong size"; return false; }
        n_gi_all = n_gi;
        if (m.mtp.loaded && m.mtp.h_sec4 && static_cast<int>(m.mtp.h_desc.size()) == E) {   // the MTP layer is table layer n_moe: gi = n_gi + eid, its slabs sit behind the warm prefix in the pinned block
            mtp_in = true;
            mtp_host_bytes = m.mtp.sec4_bytes;
            rp = rp_file + mtp_host_bytes;
            for (int e = 0; e < E; ++e) {
                ExpertDesc d = m.mtp.h_desc[static_cast<size_t>(e)];
                d.off += vp + rp_file;
                ed_own.push_back(d);
            }
            n_gi_all = n_gi + E;
        }
        if (!cu(cudaSetDevice(so.device), "cudaSetDevice", err)) return false;
#if !defined(STRATA_USE_HIP)   // HIP reports unifiedAddressing = 0 on Windows although pinned host pointers work in kernels (probed on gfx1151)
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, so.device) == cudaSuccess && !prop.unifiedAddressing) { err = "tier store: the device has no unified addressing (zero-copy reads need it)"; return false; }
#endif
        const double t0 = now_s();
        if (!df.open(f.path(), err)) return false;
        if (!cu(cudaStreamCreateWithFlags(&pf, cudaStreamNonBlocking), "stream", err)) return false;
        // memory
        l32::trace("tier store: start; cudaMalloc hot prefix %.2f GiB", vp / 1073741824.0);
#if defined(STRATA_USE_SYCL)
        if (vp) {
            std::vector<uint64_t> vcuts;   // slab ends inside the hot prefix
            for (size_t g = 0; g < static_cast<size_t>(n_gi); ++g) if (ed[g].off + ed[g].body_bytes <= vp) vcuts.push_back(ed[g].off + ed[g].body_bytes);
            std::sort(vcuts.begin(), vcuts.end());
            vcuts.erase(std::unique(vcuts.begin(), vcuts.end()), vcuts.end());
            if (!alloc_chunks(vram_cs, vp, vcuts, false, "the hot prefix on the card", err)) return false;
        }
#else
        if (vp && !cu(cudaMalloc(reinterpret_cast<void**>(&vram), vp), "cudaMalloc (hot prefix)", err)) return false;
#endif
        l32::trace("tier store: hot prefix allocated");
        gpu_alloc += vp;
        if (plan.dyn_slots > 0) {
            l32::trace("tier store: cudaMalloc dynamic slots (%d slots)", plan.dyn_slots);
            const int nbig = plan.dyn_big > 0 && plan.dyn_big < plan.dyn_slots && plan.slot_small > 0 ? plan.dyn_big : 0;
            n_small = plan.dyn_slots - nbig;
            slot_small = nbig ? plan.slot_small : slot_bytes;
            for (int s0 = 0; s0 < n_small; s0 += kDynChunk) {
                const size_t cb = static_cast<size_t>(std::min(kDynChunk, n_small - s0)) * slot_small;
                uint8_t* cp = nullptr;
                if (!cu(cudaMalloc(reinterpret_cast<void**>(&cp), cb), "cudaMalloc (dynamic slots)", err)) return false;
                dyn_chunks.push_back(cp);
                gpu_alloc += cb;
            }
            if (nbig) {
#if defined(STRATA_USE_SYCL)
                std::vector<uint64_t> sc;
                for (int k = 1; k <= nbig; ++k) sc.push_back(static_cast<uint64_t>(k) * slot_bytes);
                if (!alloc_chunks(dynbig_cs, static_cast<uint64_t>(nbig) * slot_bytes, sc, false, "the big dynamic slots", err)) return false;
#else
                if (!cu(cudaMalloc(reinterpret_cast<void**>(&dynb_big), static_cast<size_t>(nbig) * slot_bytes), "cudaMalloc (big dynamic slots)", err)) return false;
#endif
                gpu_alloc += static_cast<uint64_t>(nbig) * slot_bytes;
            }
            l32::trace("tier store: dynamic slots allocated (%.2f GiB on the card in all)", gpu_alloc / 1073741824.0);
            dyn.assign(static_cast<size_t>(plan.dyn_slots), Dyn{});
            for (auto& d : dyn) if (!cu(cudaEventCreateWithFlags(&d.ev, cudaEventDisableTiming), "event", err)) return false;
        }
        if (!cu(cudaMalloc(reinterpret_cast<void**>(&d_tab), static_cast<size_t>(n_gi_all) * sizeof(void*)), "cudaMalloc (slab table)", err)) return false;
        cudaMemset(d_tab, 0, static_cast<size_t>(n_gi_all) * sizeof(void*));
        gpu_alloc += static_cast<uint64_t>(n_gi_all) * sizeof(void*);
        Dm_all = c.D;
        if (so.turbo) {   // --turbo-ssd: pinned read-back of the router weights
            turbo_cap = turbo_on = true;
            turbo_thr = so.turbo_threshold;
            if (!cu(cudaHostAlloc(reinterpret_cast<void**>(&h_rwt), static_cast<size_t>(so.max_tokens) * top_k * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc (turbo)", err)) return false;
            if (!so.quiet) std::printf("tier store: --turbo-ssd is ON: SSD-resident experts of decode layers are skipped once %.0f %% of the routing mass is covered (NOT exact)\n", 100.0 * turbo_thr);
        }
        if (so.cpu_coexec > 0) {   // CPU co-execution: stub slabs on the card, host buffers, the worker pool
            cpu_max = cpu_cap = std::min(so.cpu_coexec, 16);
            Dm = c.D;
            Im = c.I_moe;
            cpu_nthreads = so.cpu_threads > 0 ? so.cpu_threads : std::max(2u, std::thread::hardware_concurrency() / 2);
            if (!cu(cudaMalloc(reinterpret_cast<void**>(&cpu_stub), static_cast<size_t>(cpu_max) * slot_bytes), "cudaMalloc (CPU stubs)", err)) return false;
            cudaMemset(cpu_stub, 0, static_cast<size_t>(cpu_max) * slot_bytes);
            gpu_alloc += static_cast<uint64_t>(cpu_max) * slot_bytes;
            auto hostf = [&](float*& p, size_t n) { return cu(cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(float), cudaHostAllocPortable), "cudaHostAlloc (CPU buffers)", err); };
            if (!hostf(h_ah, static_cast<size_t>(Dm)) || !hostf(xT_ah, static_cast<size_t>(Dm)) || !hostf(h_gu, static_cast<size_t>(cpu_max) * 2 * Im) || !hostf(h_actp, static_cast<size_t>(cpu_max) * Im) ||
                !hostf(xT_act, static_cast<size_t>(cpu_max) * Im) || !hostf(h_ye, static_cast<size_t>(cpu_max) * Dm))
                return false;
            if (!cu(cudaStreamCreateWithFlags(&cpu_stream, cudaStreamNonBlocking), "stream", err)) return false;
            pool.start(cpu_nthreads);
            if (!so.quiet) std::printf("tier store: CPU co-execution of up to %d cold experts per decode layer on %d threads\n", cpu_max, cpu_nthreads);
        }
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        // Windows iGPU: hipHostMalloc memory draws from the same ~63 GiB per-process cap as device memory; ordinary pages registered with the driver do not (and the GPU reads them at the
        // same speed), so the warm prefix is VirtualAlloc'ed and registered as one range.  The slabs are always staged by DMA from this CPU address (miss_stage), never read in place.
        if (rp) {
            constexpr uint64_t kGiBw = 1ull << 30;
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof ms;
            const bool have_ms = GlobalMemoryStatusEx(&ms) != 0;
            const uint64_t ring_need = static_cast<uint64_t>(std::max(0, plan.ring_slots)) * slot_bytes;
            if (!so.quiet) std::printf("tier store: Windows RAM %.1f GiB free of %.1f GiB; warm prefix %.2f GiB, ring %.2f GiB\n", have_ms ? ms.ullAvailPhys / double(kGiBw) : -1.0, have_ms ? ms.ullTotalPhys / double(kGiBw) : -1.0, rp / double(kGiBw), ring_need / double(kGiBw));
            if (have_ms && ms.ullAvailPhys < rp + ring_need + 8 * kGiBw) {   // the owner rule: 8 GiB of Windows RAM stay free; fail fast instead of paging the box to death
                err = "tier store: not enough free Windows RAM for the warm prefix (" + std::to_string(ms.ullAvailPhys / kGiBw) + " GiB free, " + std::to_string((rp + ring_need) / kGiBw) + " GiB needed plus the 8 GiB floor)";
                return false;
            }
            const double tw0 = now_s();
            l32::trace("tier store: VirtualAlloc warm prefix %.2f GiB", rp / 1073741824.0);
            host = static_cast<uint8_t*>(VirtualAlloc(nullptr, rp, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!host) { err = "tier store: VirtualAlloc failed for the warm prefix"; return false; }
            host_registered = true;
            l32::trace("tier store: cudaHostRegister warm prefix %.2f GiB", rp / 1073741824.0);
            // ONE registration of the whole range: a DMA copy of a slab that straddles two separate registrations fails with "invalid argument"
            if (!cu(cudaHostRegister(host, rp, cudaHostRegisterPortable), "cudaHostRegister (warm prefix in RAM)", err)) return false;
            l32::trace("tier store: warm prefix registered");
            {   // the address the GPU uses for this range (kind 2: slabs read in place)
                void* dp = nullptr;
                host_dev = cudaHostGetDevicePointer(&dp, host, 0) == cudaSuccess && dp ? static_cast<uint8_t*>(dp) : host;
                cudaGetLastError();
                if (!so.quiet) std::printf("tier store: warm prefix device address %s the host address\n", host_dev == host ? "equals" : "differs from");
            }
            if (!so.quiet) std::printf("tier store: warm prefix allocated and registered in %.2f s\n", now_s() - tw0);
        }
#elif defined(STRATA_USE_SYCL)
        if (rp) {
            const std::vector<uint64_t> cuts = warm_cuts();
            const bool force_fail = [] { const char* e = std::getenv("STRATA_L32_PIN_FAIL"); return e && e[0] == '1'; }();   // test hook, as in host_region
            std::string perr;
            if (force_fail || !alloc_chunks(host_cs, rp, cuts, true, "the warm prefix in RAM", perr)) {
                // the system gives no (or not enough) pinned memory: one block of ordinary pages; copies from it are staged by the driver (slower, correct), nothing is read in place
                for (uint8_t* b : host_cs.base) cudaFreeHost(b);
                host_cs = ChunkSet{};
                std::printf("tier store: pinned chunks for the warm prefix refused (%s); ordinary pages instead\n", force_fail ? "STRATA_L32_PIN_FAIL" : perr.c_str());
                uint8_t* p = host_region(rp, "the warm prefix in RAM", &cuts, 0, host_pinned_bytes, host_pageable, err);
                if (!p) return false;
                host_cs.base.push_back(p);
                host_cs.start.push_back(0);
                host_cs.size.push_back(rp);
                host_cs.total = rp;
                host_fallback = true;
            }
        }
#else
        if (rp) {
            const std::vector<uint64_t> cuts = warm_cuts();
            host = host_region(rp, "the warm prefix in RAM", &cuts, 0, host_pinned_bytes, host_pageable, err);
            if (!host) return false;
        }
#endif
        host_bytes = rp;
        pinned_alloc += host_pageable ? host_pinned_bytes : rp;
        if (plan.ring_slots > 0) {
            ringb = host_region(static_cast<uint64_t>(plan.ring_slots) * slot_bytes, "the SSD ring", nullptr, slot_bytes, ring_pinned_bytes, ring_pageable, err);
            if (!ringb) return false;
            pinned_alloc += ring_pageable ? ring_pinned_bytes : static_cast<uint64_t>(plan.ring_slots) * slot_bytes;
            {
                void* dp = nullptr;
                ringb_dev = cudaHostGetDevicePointer(&dp, ringb, 0) == cudaSuccess && dp ? static_cast<uint8_t*>(dp) : ringb;
                cudaGetLastError();
            }
            ring.assign(static_cast<size_t>(plan.ring_slots), Ring{});
            for (auto& r : ring) if (!cu(cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming), "event", err)) return false;
        }
        dyn_of.assign(static_cast<size_t>(n_gi_all), -1);
        ring_of.assign(static_cast<size_t>(n_gi_all), -1);
        cnt.assign(static_cast<size_t>(E), 0);
        item_of_eid.assign(static_cast<size_t>(E), -1);
        const size_t max_pairs = static_cast<size_t>(so.max_tokens) * top_k;
        if (!cu(cudaHostAlloc(reinterpret_cast<void**>(&h_ridx), max_pairs * sizeof(int), cudaHostAllocPortable), "cudaHostAlloc", err)) return false;
        // window tables per pass: grown on demand
        if (!so.quiet) std::printf("tier store: filling the hot prefix on the card (%.2f GiB)\n", vp / 1073741824.0);
        if (vp && !fill_vram(err)) return false;
        if (!so.quiet) std::printf("tier store: hot prefix filled; reading the warm prefix (%.2f GiB)\n", rp_file / 1073741824.0);
        if (rp_file && !fill_host(err)) return false;
#if defined(STRATA_USE_SYCL)
        if (mtp_in) host.write(rp_file, m.mtp.h_sec4, mtp_host_bytes);
#else
        if (mtp_in) std::memcpy(host + rp_file, m.mtp.h_sec4, static_cast<size_t>(mtp_host_bytes));
#endif
        adapt_on = so.zero_copy && so.adaptive_default && rp > 0;   // default: on where the RAM tier is read in place (the Windows iGPU); STRATA_L32_ADAPT=0 / 1 overrides
        if (const char* e = std::getenv("STRATA_L32_ADAPT")) adapt_on = e[0] == '1' && rp > 0;
        if (const char* e = std::getenv("STRATA_L32_AD_DECAY")) ad_decay = std::max(0.5, std::min(0.9999, std::atof(e)));
        if (const char* e = std::getenv("STRATA_L32_AD_MARGIN")) ad_margin = std::max(0.0, std::atof(e));
        if (const char* e = std::getenv("STRATA_L32_AD_MIN")) ad_min = std::max(0.0, std::atof(e));
        if (const char* e = std::getenv("STRATA_L32_AD_Q")) ad_qmax = std::max(1, std::min(std::atoi(e), 256));
        if (const char* e = std::getenv("STRATA_L32_AD_SPARE")) ad_spare = std::max(1, std::min(std::atoi(e), 64));
        if (const char* e = std::getenv("STRATA_L32_AD_QUAR")) ad_quar = std::max(2, std::min(std::atoi(e), 4000));
        init_ram_slots();
        if (!dyn.empty() && rp) {
            const char* pl = std::getenv("STRATA_L32_PRELOAD");   // =1 forces, =0 forbids; otherwise the plan's pool mode decides
            if (pl && pl[0] ? pl[0] == '1' : plan.pool_mode) preload_pool();
        }
        S.load_s = now_s() - t0;
        if (so.verify && !verify(err)) return false;
        if (const char* sp = std::getenv("STRATA_L32_TIER_SPIN")) if (sp[0] == '1') spin_sync = true;
        if (const char* re = std::getenv("STRATA_L32_ROUTE_EARLY")) early_route = re[0] == '1';
        if (const char* e = std::getenv("STRATA_L32_PF_LEAD")) pf_lead = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("STRATA_L32_SPAN_HINT")) span_hint_off = std::atoi(e) == 0;
        if (const char* e = std::getenv("STRATA_L32_PF_SCAN")) pf_scan = std::max(1, std::min(std::atoi(e), 32));
        if (const char* e = std::getenv("STRATA_L32_PF_SSD_INFLIGHT")) pf_ssd_cap = std::max(0, std::atoi(e));
        if (const char* e = std::getenv("STRATA_L32_PF_SSD_IDLE")) pf_ssd_idle = e[0] == '1';
        if (const char* e = std::getenv("STRATA_L32_PF_VERIFY")) pf_verify = std::max(0, std::min(std::atoi(e), 64));
        if (const char* e = std::getenv("STRATA_L32_PF_NOSSD")) pf_nossd = e[0] == '1';
        if (const char* e = std::getenv("STRATA_L32_PF_SSDONLY")) pf_ssdonly = e[0] == '1';
        if (const char* e = std::getenv("STRATA_L32_SPLIT")) io_split = std::max(1, std::min(std::atoi(e), 8));
        if (const char* e = std::getenv("STRATA_L32_PF_COV")) pf_cov = e[0] == '1';
        if (const char* e = std::getenv("STRATA_L32_PF_K")) { const int k = std::atoi(e); if (k == 0 || k == 1 || k == 2 || k == 4) pf_k = k; }   // which predictor drives the prefetch in a genjobs run (0: the mode's own; 2 / 4: the loaded lookahead lists; measurement)
        if (const char* e = std::getenv("STRATA_L32_PF_NOPROMOTE")) pf_nopromote = e[0] == '1';
        cudaEventCreateWithFlags(&route_ev, cudaEventDisableTiming);
        if (const char* ck = std::getenv("STRATA_L32_TIER_CHECK")) if (ck[0] == '1') load_mirror();
        if (const char* fk = std::getenv("STRATA_L32_TIER_FAKE")) if (fk[0] == '1' && vp > 0) {
            fake_floor = true;
            fake_eid.assign(static_cast<size_t>(c.n_moe()), 0);
            for (int l = 0; l < c.n_moe(); ++l)
                for (int e = 0; e < E; ++e)
                    if (ed[static_cast<size_t>(l * E + e)].off + ed[static_cast<size_t>(l * E + e)].body_bytes <= vp) { fake_eid[static_cast<size_t>(l)] = e; break; }
            std::printf("tier store: STRATA_L32_TIER_FAKE on: every expert is read from a slab on the card (timing floor, wrong answers)\n");
        }
        if (const char* tr = std::getenv("STRATA_L32_ROUTE_TRACE")) if (tr[0]) {   // measurement only: the true routing of every single-token (decode) layer -> FILE (int16 records), FILE.meta (the rank and size of every expert)
            trace = std::fopen(tr, "wb");
            if (trace) {
                const std::string mp = std::string(tr) + ".meta";
                if (FILE* mf = std::fopen(mp.c_str(), "wb")) {
                    const int32_t hd[4] = {c.n_moe(), E, first_k, static_cast<int32_t>(vp / 1024)};
                    std::fwrite(hd, sizeof hd, 1, mf);
                    for (int l = 0; l < c.n_moe(); ++l) {
                        std::vector<int> ord(static_cast<size_t>(E));
                        for (int e = 0; e < E; ++e) ord[static_cast<size_t>(e)] = e;
                        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ed[static_cast<size_t>(l * E + a)].off < ed[static_cast<size_t>(l * E + b)].off; });
                        std::vector<int32_t> rk(static_cast<size_t>(E)), by(static_cast<size_t>(E));
                        for (int r = 0; r < E; ++r) rk[static_cast<size_t>(ord[static_cast<size_t>(r)])] = r;
                        for (int e = 0; e < E; ++e) by[static_cast<size_t>(e)] = static_cast<int32_t>(ed[static_cast<size_t>(l * E + e)].body_bytes);
                        std::fwrite(rk.data(), 4, rk.size(), mf);
                        std::fwrite(by.data(), 4, by.size(), mf);
                    }
                    std::fclose(mf);
                }
                std::printf("tier store: STRATA_L32_ROUTE_TRACE on: %s\n", tr);
            }
        }
        worker = std::thread([this] { worker_main(); });
        return true;
    }

    // STRATA_L32_PRELOAD=1: the dynamic slots start filled with the best-ranked experts that are not on the card (copied from the warm prefix in RAM, lowest value in the lowest slot index, so the
    // LRU victim scan evicts them first): the pool is then an LRU cache that starts warm instead of empty (with --force-vram-ranks 0 it replaces the static hot prefix)
    void preload_pool() {
        const int n_moe_l = n_gi / E;
        std::vector<std::vector<int>> order(static_cast<size_t>(n_moe_l), std::vector<int>(static_cast<size_t>(E)));
        for (int l = 0; l < n_moe_l; ++l) {
            for (int e = 0; e < E; ++e) order[static_cast<size_t>(l)][static_cast<size_t>(e)] = e;
            std::sort(order[static_cast<size_t>(l)].begin(), order[static_cast<size_t>(l)].end(), [&](int a, int b) { return ed[static_cast<size_t>(l * E + a)].off < ed[static_cast<size_t>(l * E + b)].off; });
        }
        const size_t n_big_slots = dyn.size() - static_cast<size_t>(n_small);
        std::vector<int> pick, pick_big;   // gi in decreasing value: the small size class, the big one
        for (int r = 0; r < E && (pick.size() < static_cast<size_t>(n_small) || pick_big.size() < n_big_slots); ++r)
            for (int l = 0; l < n_moe_l; ++l) {
                const int gi = l * E + order[static_cast<size_t>(l)][static_cast<size_t>(r)];
                const ExpertDesc& d = ed[static_cast<size_t>(gi)];
                if (!in_warm(gi)) continue;
                if (is_big(d.body_bytes)) { if (pick_big.size() < n_big_slots) pick_big.push_back(gi); }
                else if (pick.size() < static_cast<size_t>(n_small)) pick.push_back(gi);
            }
        auto put = [&](size_t s, int gi) {
            const ExpertDesc& d = ed[static_cast<size_t>(gi)];
            cudaMemcpyAsync(dyn_ptr(static_cast<int>(s)), host + (d.off - vp), d.body_bytes, cudaMemcpyHostToDevice, pf);
            Dyn& dd = dyn[s];
            dd.gi = gi; dd.state = 2; dd.pf = false; dd.used = true; dd.ev_valid = false; dd.tag = 0;
            dyn_of[static_cast<size_t>(gi)] = static_cast<int>(s);
        };
        for (size_t q = pick.size(), s = 0; q-- > 0; ++s) put(s, pick[q]);
        for (size_t q = pick_big.size(), s = static_cast<size_t>(n_small); q-- > 0; ++s) put(s, pick_big[q]);
        pick.insert(pick.end(), pick_big.begin(), pick_big.end());
        cudaStreamSynchronize(pf);
        std::printf("tier store: STRATA_L32_PRELOAD: %zu of %zu dynamic slots start filled with the best-ranked experts\n", pick.size(), dyn.size());
    }

    // the O_DIRECT pump of the start-up reads: handle completions (tag = piece index)
    struct Pump {
        std::vector<char> done;
        size_t finished = 0;
    };

#if defined(STRATA_USE_SYCL)
    // `bytes` as a list of allocations (device memory, or pinned host memory), each cut at one of `cuts` (sorted slab ends; host chunks also at a multiple of 4096, the O_DIRECT / NO_BUFFERING alignment of the
    // reads that fill them).  The first chunk size is the device's per-allocation limit (minus a margin) or STRATA_SY_CHUNK_MIB; a refused allocation halves the target down to 64 MiB.  On failure every chunk
    // allocated so far is freed and `cs` is empty.
    bool alloc_chunks(ChunkSet& cs, uint64_t bytes, const std::vector<uint64_t>& cuts, bool pinned_host, const char* what, std::string& err) {
        constexpr uint64_t MiB = 1ull << 20, kMin = 64 * MiB;
        uint64_t target = bytes;
        if (const char* e = std::getenv("STRATA_SY_CHUNK_MIB")) target = std::max<uint64_t>(kMin, static_cast<uint64_t>(std::atoll(e)) * MiB);
        else {
            const uint64_t mx = strata::sy::dev_state().dev.get_info<sycl::info::device::max_mem_alloc_size>();
            if (mx > 256 * MiB) target = std::min(target, mx - 128 * MiB);
        }
        cs = ChunkSet{};
        uint64_t pos = 0;
        std::string why;
        while (pos < bytes) {
            const uint64_t want = std::min(target, bytes - pos);
            uint64_t end = pos + want;
            if (end < bytes) {   // the largest allowed cut at or below pos + want
                auto it = std::upper_bound(cuts.begin(), cuts.end(), end);
                end = 0;
                while (it != cuts.begin()) {
                    --it;
                    if (*it <= pos) break;
                    if (!pinned_host || *it % 4096 == 0) { end = *it; break; }
                }
                if (end <= pos) { why = "no slab boundary inside a chunk of " + std::to_string(want / MiB) + " MiB"; break; }
            }
            void* p = nullptr;
            const cudaError_t e = pinned_host ? cudaHostAlloc(&p, static_cast<size_t>(end - pos), cudaHostAllocPortable) : cudaMalloc(&p, static_cast<size_t>(end - pos));
            if (e != cudaSuccess || !p) {
                (void)cudaGetLastError();
                if (target <= kMin) { why = std::string(cudaGetErrorString(e)) + " at chunk " + std::to_string(cs.base.size()) + " (" + std::to_string((end - pos) / MiB) + " MiB)"; break; }
                target = std::max(kMin, target / 2);
                continue;
            }
            cs.base.push_back(static_cast<uint8_t*>(p));
            cs.start.push_back(pos);
            cs.size.push_back(end - pos);
            pos = end;
        }
        if (pos < bytes) {
            for (uint8_t* b : cs.base) { if (pinned_host) cudaFreeHost(b); else cudaFree(b); }
            cs = ChunkSet{};
            err = std::string("tier store: ") + what + " (" + std::to_string(bytes / MiB) + " MiB): " + why;
            return false;
        }
        cs.total = bytes;
        if (!so.quiet && cs.base.size() > 1) std::printf("tier store: %s: %zu allocations (%.2f GiB, largest %.2f GiB; per-allocation limit)\n", what, cs.base.size(), bytes / 1073741824.0, *std::max_element(cs.size.begin(), cs.size.end()) / 1073741824.0);
        return true;
    }
    // H2D copy of [off, off + len) of the hot prefix, split at the chunk borders
    cudaError_t copy_to_vram(uint64_t off, const uint8_t* src, uint64_t len, cudaStream_t s) {
        while (len) {
            const size_t i = vram_cs.find(off);
            const uint64_t k = std::min(len, vram_cs.start[i] + vram_cs.size[i] - off);
            const cudaError_t e = cudaMemcpyAsync(vram_cs.base[i] + (off - vram_cs.start[i]), src, static_cast<size_t>(k), cudaMemcpyHostToDevice, s);
            if (e != cudaSuccess) return e;
            off += k; src += k; len -= k;
        }
        return cudaSuccess;
    }
#endif

    bool fill_vram(std::string& err) {
        const uint64_t P = (vp + kPiece - 1) / kPiece;
        const int nbuf = 4;
        uint8_t* buf[nbuf] = {};
        cudaEvent_t ev[nbuf] = {};
        cudaStream_t ls = nullptr;
        bool ok = cu(cudaStreamCreateWithFlags(&ls, cudaStreamNonBlocking), "stream", err);
        for (int b = 0; ok && b < nbuf; ++b)
            ok = cu(cudaHostAlloc(reinterpret_cast<void**>(&buf[b]), kPiece, cudaHostAllocPortable), "cudaHostAlloc (staging)", err) && cu(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming), "event", err);
        std::vector<char> done(P, 0);
        uint64_t finished = 0;
        platform::Completion cs[16];
        auto pump = [&](int timeout) -> bool {
            const int n = df.wait(cs, 16, timeout);
            for (int i = 0; i < n; ++i) {
                if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                const uint64_t p = cs[i].tag;
                const uint64_t len = std::min<uint64_t>(kPiece, vp - p * kPiece);
                if (!cs[i].ok || cs[i].bytes != len) { err = "tier store: a read of the hot prefix failed"; return false; }
                const int b = static_cast<int>(p % nbuf);
#if defined(STRATA_USE_SYCL)
                if (!cu(copy_to_vram(p * kPiece, buf[b], len, ls), "H2D (hot prefix)", err)) return false;
#else
                if (!cu(cudaMemcpyAsync(vram + p * kPiece, buf[b], len, cudaMemcpyHostToDevice, ls), "H2D (hot prefix)", err)) return false;
#endif
                cudaEventRecord(ev[b], ls);
                done[p] = 1;
                ++finished;
            }
            return true;
        };
        for (uint64_t p = 0; ok && p < P; ++p) {
            const int b = static_cast<int>(p % nbuf);
            if (p >= static_cast<uint64_t>(nbuf)) {
                while (ok && !done[p - nbuf]) ok = pump(1000);
                if (ok) cudaEventSynchronize(ev[b]);
            }
            if (!ok) break;
            const uint64_t len = std::min<uint64_t>(kPiece, vp - p * kPiece);
            ok = df.submit(sec4_off + p * kPiece, buf[b], static_cast<uint32_t>(len), p, err);
        }
        while (ok && finished < P) ok = pump(1000);
        if (ok) ok = cu(cudaStreamSynchronize(ls), "sync (hot prefix)", err);
        for (int b = 0; b < nbuf; ++b) { if (buf[b]) cudaFreeHost(buf[b]); if (ev[b]) cudaEventDestroy(ev[b]); }
        if (ls) cudaStreamDestroy(ls);
        return ok;
    }

#if defined(STRATA_USE_SYCL)
    bool fill_host(std::string& err) {   // the same pump over reads that never cross a chunk border (every chunk starts on a 4096 multiple)
        struct Pc { uint64_t rel, len; };
        std::vector<Pc> pcs;
        for (size_t c = 0; c < host_cs.base.size(); ++c) {
            const uint64_t c0 = host_cs.start[c], c1 = std::min(c0 + host_cs.size[c], rp_file);
            for (uint64_t r = c0; r < c1; r += kPiece) pcs.push_back({r, std::min<uint64_t>(kPiece, c1 - r)});
        }
        const uint64_t P = pcs.size();
        std::vector<char> done(P, 0);
        uint64_t finished = 0, next = 0;
        const uint64_t qd = 32;
        platform::Completion cs[32];
        double last_progress = now_s();
        while (finished < P) {
            while (next < P && next - finished < qd) {
                if (!df.submit(sec4_off + vp + pcs[next].rel, host + pcs[next].rel, static_cast<uint32_t>(pcs[next].len), next, err)) return false;
                ++next;
            }
            const int n = df.wait(cs, 32, 1000);
            for (int i = 0; i < n; ++i) {
                if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                const uint64_t p = cs[i].tag;
                if (!cs[i].ok || cs[i].bytes != pcs[p].len) { err = "tier store: a read of the warm prefix failed"; return false; }
                ++finished;
                last_progress = now_s();
                if (!so.quiet && finished % 128 == 0) std::printf("tier store: warm prefix read %.1f of %.1f GiB\n", finished * double(kPiece) / 1073741824.0, rp / 1073741824.0);
            }
            if (now_s() - last_progress > 300) { err = "tier store: the warm-prefix read stalled"; return false; }
        }
        return true;
    }
#else
    bool fill_host(std::string& err) {
        const uint64_t P = (rp_file + kPiece - 1) / kPiece;
        std::vector<char> done(P, 0);
        uint64_t finished = 0, next = 0;
        const uint64_t qd = 32;
        platform::Completion cs[32];
        double last_progress = now_s();
        while (finished < P) {
            while (next < P && next - finished < qd) {
                const uint64_t len = std::min<uint64_t>(kPiece, rp_file - next * kPiece);
                if (!df.submit(sec4_off + vp + next * kPiece, host + next * kPiece, static_cast<uint32_t>(len), next, err)) return false;
                ++next;
            }
            const int n = df.wait(cs, 32, 1000);
            for (int i = 0; i < n; ++i) {
                if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                const uint64_t p = cs[i].tag, len = std::min<uint64_t>(kPiece, rp_file - p * kPiece);
                if (!cs[i].ok || cs[i].bytes != len) { err = "tier store: a read of the warm prefix failed"; return false; }
                ++finished;
                last_progress = now_s();
                if (!so.quiet && finished % 128 == 0) std::printf("tier store: warm prefix read %.1f of %.1f GiB\n", finished * double(kPiece) / 1073741824.0, rp / 1073741824.0);
            }
            if (now_s() - last_progress > 300) { err = "tier store: the warm-prefix read stalled"; return false; }
        }
        return true;
    }
#endif

    // a few slabs of the card / RAM tiers against the file
    bool verify(std::string& err) {
        uint8_t* tmp = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(slot_bytes));
        std::vector<uint8_t> dev(slot_bytes);
        bool ok = true;
        int checked = 0;
        platform::Completion cs[2];
        for (int k = 0; ok && k < 24; ++k) {
            const int gi = static_cast<int>((static_cast<int64_t>(n_gi) * k) / 24 + (k * 7) % 11);
            const uint64_t off = ed[static_cast<size_t>(gi)].off, bytes = ed[static_cast<size_t>(gi)].body_bytes;
            const bool in_v = off + bytes <= vp, in_h = !in_v && in_warm(gi);
            if (!in_v && !in_h) continue;
            if (!df.submit(sec4_off + off, tmp, static_cast<uint32_t>(bytes), 7, err)) { ok = false; break; }
            int n = 0;
            while (n == 0) { n = df.wait(cs, 1, 10000); if (n == 1 && cs[0].tag == platform::DirectFile::WAKE_TAG) n = 0; }
            if (!cs[0].ok) { err = "tier store: verify read failed"; ok = false; break; }
            if (in_v) cudaMemcpy(dev.data(), vram + off, bytes, cudaMemcpyDeviceToHost);
            const uint8_t* got = in_v ? dev.data() : host + (off - vp);
            if (std::memcmp(got, tmp, bytes) != 0) { err = "tier store: slab " + std::to_string(gi) + " differs from the file after the fill (" + (in_v ? "card" : "RAM") + ")"; ok = false; }
            ++checked;
        }
        platform::DirectFile::free_aligned(tmp);
        if (ok && !so.quiet) std::printf("tier store: verified %d slabs of the card / RAM tiers against the file\n", checked);
        return ok;
    }

    // Is the slab of table entry gi in the RAM tier (the warm prefix region of the pinned block)?  The model's slabs (gi < n_gi) lie in [vp, vp + rp_file) of the file; the MTP sidecar's (gi >= n_gi)
    // were appended with their offsets shifted to vp + rp_file and lie in [vp + rp_file, vp + rp).  The two ranges overlap in the offset space, so one range test for both took a MODEL slab on the SSD whose file offset
    // fell behind the warm prefix for a RAM-resident one (tier C with the sidecar loaded: "slab N differs from the file after the fill (RAM)", or wrong expert data at run time).
    bool in_warm(int gi) const {
        const ExpertDesc& d = ed[static_cast<size_t>(gi)];
        return d.off >= vp && d.off + d.body_bytes <= vp + (gi >= n_gi ? rp : rp_file);
    }

    // Slab ends (relative to the start of the warm prefix) of every expert whose slab lies in it, sorted: the border between the pinned and the ordinary part of a partly pinned prefix is put
    // on one of them, so that no copy straddles it.
    std::vector<uint64_t> warm_cuts() const {
        std::vector<uint64_t> v;
        for (size_t g = 0; g < ed.size(); ++g)
            if (in_warm(static_cast<int>(g))) v.push_back(ed[g].off + ed[g].body_bytes - vp);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    }

    // A big host region (the warm prefix, the SSD ring): pinned memory (cudaHostAlloc) when the system gives it.  Windows page-locks only part of the RAM for the GPU (the driver stops at about half of it, and the
    // commit limit is RAM + page file): above that cudaHostAlloc fails with "out of memory" (measured: 34 GiB on a 63 GB PC).  Then the region is ordinary pages (VirtualAlloc / aligned malloc) and the largest
    // front part the system accepts is registered with cudaHostRegister, as ONE range cut at `cuts` (slab ends) or a multiple of `unit`, so that no copy straddles the border; the rest stays unpinned (copies from it
    // are staged by the driver: slower, still correct).  One log line says what happened.  Returns null only when even ordinary pages cannot be had.
    uint8_t* host_region(uint64_t bytes, const char* what, const std::vector<uint64_t>* cuts, uint64_t unit, uint64_t& pinned, bool& pageable, std::string& err) {
        constexpr uint64_t kGiBh = 1ull << 30;
        // test hooks (fixtures are far below the real limits): STRATA_L32_PIN_FAIL=1 refuses the cudaHostAlloc, STRATA_L32_PIN_LIMIT_MIB=N refuses every registration above N MiB
        const bool force_fail = [] { const char* e = std::getenv("STRATA_L32_PIN_FAIL"); return e && e[0] == '1'; }();
        const uint64_t limit_mib = [] { const char* e = std::getenv("STRATA_L32_PIN_LIMIT_MIB"); return e ? static_cast<uint64_t>(std::max(0, std::atoi(e))) : 0ull; }();
        const uint64_t min_pin = (force_fail || limit_mib) ? (1ull << 20) : kGiBh;
        void* p = nullptr;
        l32::trace("tier store: cudaHostAlloc %.2f GiB for %s", bytes / double(kGiBh), what);
        const cudaError_t e = force_fail ? cudaErrorMemoryAllocation : cudaHostAlloc(&p, static_cast<size_t>(bytes), cudaHostAllocPortable);
        l32::trace("tier store: cudaHostAlloc for %s %s", what, e == cudaSuccess ? "succeeded" : "refused");
        if (e == cudaSuccess) { pinned = bytes; pageable = false; return static_cast<uint8_t*>(p); }
        (void)cudaGetLastError();
        const std::string why = cudaGetErrorString(e);
#if defined(_WIN32)
        p = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        if (posix_memalign(&p, 1u << 21, static_cast<size_t>(bytes)) != 0) p = nullptr;
#endif
        if (!p) {
            err = std::string("tier store: not enough memory for ") + what + " (" + std::to_string(bytes / kGiBh) + " GiB): the pinned allocation was refused (" + why + ") and ordinary pages are not available either";
            return nullptr;
        }
        pageable = true;
        pinned = 0;
        uint64_t cand = bytes;
        for (int tries = 0; tries < 24 && cand >= min_pin; ++tries) {
            uint64_t c = cand;
            if (cuts) {
                const auto it = std::upper_bound(cuts->begin(), cuts->end(), c);
                c = it == cuts->begin() ? 0 : *(it - 1);
            } else if (unit) {
                c = c / unit * unit;
            }
            if (c < min_pin) break;
            const bool refused = limit_mib && c > (limit_mib << 20);
            l32::trace("tier store: cudaHostRegister %.2f GiB of %s (try %d)", c / double(kGiBh), what, tries + 1);
            if (!refused && cudaHostRegister(p, static_cast<size_t>(c), cudaHostRegisterPortable) == cudaSuccess) { pinned = c; l32::trace("tier store: registered"); break; }
            (void)cudaGetLastError();
            cand = c - std::max<uint64_t>(c / 8, min_pin / 4);
        }
        std::printf("tier store: the system refused %.2f GiB of pinned memory for %s (%s); ordinary pages instead, %.2f GiB of the front pinned by registration, %.2f GiB unpinned (copies from the unpinned part are staged by the driver: slower, still correct)\n",
                    bytes / double(kGiBh), what, why.c_str(), pinned / double(kGiBh), (bytes - pinned) / double(kGiBh));
        if (so.zero_copy) {
            so.zero_copy = false;   // slabs are never read in place from a region that is not fully pinned
            std::printf("tier store: reads in place are off (the %s is not fully pinned)\n", what);
        }
        return static_cast<uint8_t*>(p);
    }

    static void free_host_region(uint8_t* p, bool pageable, uint64_t pinned) {
        if (!p) return;
        if (!pageable) { cudaFreeHost(p); return; }
        if (pinned) cudaHostUnregister(p);
#if defined(_WIN32)
        VirtualFree(p, 0, MEM_RELEASE);
#else
        std::free(p);
#endif
    }

    ~Impl() {
        if (trace) { std::fclose(trace); trace = nullptr; }
        if (!mirror.empty()) std::printf("tier store: STRATA_L32_TIER_CHECK compared %llu slab reads, %llu wrong\n", static_cast<unsigned long long>(check_n), static_cast<unsigned long long>(check_fail));
        stop = true;
        df.wake();
        if (worker.joinable()) worker.join();
        cudaDeviceSynchronize();
        if (pf) cudaStreamDestroy(pf);
        for (auto& d : dyn) if (d.ev) cudaEventDestroy(d.ev);
        for (auto& r : ring) if (r.ev) cudaEventDestroy(r.ev);
        if (h_rwt) cudaFreeHost(h_rwt);
        if (cpu_stub) cudaFree(cpu_stub);
        for (float* p : {h_ah, xT_ah, h_gu, h_actp, xT_act, h_ye}) if (p) cudaFreeHost(p);
        if (cpu_stream) cudaStreamDestroy(cpu_stream);
#if defined(STRATA_USE_SYCL)
        for (uint8_t* b : vram_cs.base) cudaFree(b);
#else
        if (vram) cudaFree(vram);
#endif
        for (uint8_t* cp : dyn_chunks) if (cp) cudaFree(cp);
#if defined(STRATA_USE_SYCL)
        for (uint8_t* b : dynbig_cs.base) cudaFree(b);
#else
        if (dynb_big) cudaFree(dynb_big);
#endif
        if (d_tab) cudaFree(d_tab);
#if defined(STRATA_USE_HIP) && defined(_WIN32)
        if (host) {
            cudaHostUnregister(host);
            VirtualFree(host, 0, MEM_RELEASE);
        }
#elif defined(STRATA_USE_SYCL)
        for (uint8_t* b : host_cs.base) { if (host_fallback) free_host_region(b, host_pageable, host_pinned_bytes); else cudaFreeHost(b); }
#else
        free_host_region(host, host_pageable, host_pinned_bytes);
#endif
        free_host_region(ringb, ring_pageable, ring_pinned_bytes);
        if (h_ridx) cudaFreeHost(h_ridx);
        for (auto* t : h_tab) cudaFreeHost(t);
        df.close();
    }

    // ------------------------------------------------------------------ slots (mu held)
    uint8_t* dyn_ptr(int s) const { return s < n_small ? dyn_chunks[static_cast<size_t>(s / kDynChunk)] + static_cast<size_t>(s % kDynChunk) * slot_small : dynb_big + static_cast<size_t>(s - n_small) * slot_bytes; }
    bool is_big(uint64_t bytes) const { return n_small < static_cast<int>(dyn.size()) && bytes > slot_small; }
    uint8_t* ring_ptr(int s) const { return ringb + static_cast<size_t>(s) * slot_bytes; }
    uint8_t* ring_dptr(int s) const { return (ringb_dev ? ringb_dev : ringb) + static_cast<size_t>(s) * slot_bytes; }

    // lazy latent KV (the engine grows its cache and the card has no room): give whole tail chunks of small dynamic slots back, at least NEED bytes if there are that many to give (always keeping 32 slots).
    // Called between forwards (the engine's stream is idle); the prefetch worker allocates slots under mu, and never picks a released slot (state 4).
    size_t release_bytes(size_t need) {
        if (dyn_chunks.empty()) return 0;
        std::unique_lock<std::mutex> lk(mu);
        for (int tries = 0; tries < 5000; ++tries) {   // a slot being filled by the prefetch worker is ready within microseconds
            bool filling = false;
            for (const Dyn& d : dyn) if (d.state == 1) { filling = true; break; }
            if (!filling) break;
            cv.wait_for(lk, std::chrono::milliseconds(1));
        }
        cudaStreamSynchronize(pf);   // prefetch copies in flight
        size_t freed = 0;
        for (int ci = static_cast<int>(dyn_chunks.size()) - 1; ci >= 0 && freed < need; --ci) {
            if (!dyn_chunks[static_cast<size_t>(ci)]) continue;
            const int s0 = ci * kDynChunk, s1 = std::min(n_small, s0 + kDynChunk);
            if (n_small - dyn_dead - (s1 - s0) < 32) break;
            bool busy = false;
            for (int sl = s0; sl < s1; ++sl) if (dyn[static_cast<size_t>(sl)].state == 1) busy = true;
            if (busy) break;
            for (int sl = s0; sl < s1; ++sl) {
                Dyn& d = dyn[static_cast<size_t>(sl)];
                if (d.state == 2 && d.gi >= 0) dyn_of[static_cast<size_t>(d.gi)] = -1;
                cudaEvent_t keep = d.ev;
                d = Dyn{};
                d.ev = keep;
                d.state = 4;
            }
            const size_t cb = static_cast<size_t>(s1 - s0) * slot_small;
            cudaFree(dyn_chunks[static_cast<size_t>(ci)]);
            dyn_chunks[static_cast<size_t>(ci)] = nullptr;
            dyn_dead += s1 - s0;
            gpu_alloc -= cb;
            freed += cb;
        }
        if (freed) std::printf("tier store: lazy KV gave %d dynamic slots (%.0f MiB) back, %d of %d small slots left\n", static_cast<int>(freed / slot_small), freed / 1048576.0, n_small - dyn_dead, n_small);
        return freed;
    }

    // scratch regrow (the engine freed the activation scratch of a prompt): take chunks of small dynamic slots that release_bytes freed back, lowest chunk first, as long as the card keeps `reserve` bytes free
    // and at most MAX_BYTES.  The new slots start empty (state 0: the prefetch and the demand copies fill them).  Called between forwards, like release_bytes.
    size_t grow_bytes(size_t max_bytes) {
        if (dyn_dead == 0 || slot_small == 0 || dyn_chunks.empty()) return 0;
        static const size_t reserve = [] { const char* e = std::getenv("STRATA_L32_REGROW_RESERVE_MB"); return static_cast<size_t>(e && e[0] ? std::atoi(e) : 192) * 1048576ull; }();
        std::unique_lock<std::mutex> lk(mu);
        size_t taken = 0;
        int slots = 0;
        for (int ci = 0; ci < static_cast<int>(dyn_chunks.size()) && taken < max_bytes; ++ci) {
            if (dyn_chunks[static_cast<size_t>(ci)]) continue;
            const int s0 = ci * kDynChunk, s1 = std::min(n_small, s0 + kDynChunk);
            const size_t cb = static_cast<size_t>(s1 - s0) * slot_small;
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < cb + reserve) { (void)cudaGetLastError(); break; }
            uint8_t* cp = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&cp), cb) != cudaSuccess) { (void)cudaGetLastError(); break; }
            dyn_chunks[static_cast<size_t>(ci)] = cp;
            for (int sl = s0; sl < s1; ++sl) dyn[static_cast<size_t>(sl)].state = 0;
            dyn_dead -= s1 - s0;
            gpu_alloc += cb;
            taken += cb;
            slots += s1 - s0;
        }
        if (taken) std::printf("tier store: scratch regrow took %d dynamic slots (%.0f MiB) back, %d of %d small slots live\n", slots, taken / 1048576.0, n_small - dyn_dead, n_small);
        return taken;
    }

    // A dynamic slot to fill.  demand: may take slots of the current layer's earlier passes and slots a prefetch filled for later layers; prefetch: only slots whose last user finished.
    int alloc_dyn(bool demand, int pass, cudaEvent_t* old_ev = nullptr, uint64_t need = 0, int evict_below = 1 << 30) {
        int best = -1;
        double best_score = 1e300;
        const bool big = is_big(need);
        const int s_lo = big ? n_small : 0, s_hi = big ? static_cast<int>(dyn.size()) : n_small;
        for (int s = s_lo; s < s_hi; ++s) {
            const Dyn& d = dyn[static_cast<size_t>(s)];
            if (d.state == 1 || d.state == 4) continue;   // loading / released (lazy KV)
            double score;
            if (d.state == 0) score = -1;
            else {
                if (d.layer >= evict_below) continue;   // a span hint only takes slots of layers that have finished (the running layer's experts stay for its later sub-chunks)
                const bool future = (d.pf && !d.used && d.fwd == fwd_id && d.layer > cur_layer) || (d.hint_fwd == fwd_id && d.hint_layer > cur_layer);
                const bool free_now = d.tag < step || (demand && d.tag == step && d.pass_used < pass);
                if (!free_now) continue;
                if (future && !demand) continue;
                score = future ? 1e12 + static_cast<double>(d.tag) : static_cast<double>(d.tag);
            }
            if (score < best_score) { best_score = score; best = s; }
        }
        if (best < 0) return -1;
        Dyn& d = dyn[static_cast<size_t>(best)];
        if (d.state == 2) {
            dyn_of[static_cast<size_t>(d.gi)] = -1;
            if (d.pf && !d.used) ++S.pf_evicted_unused;
            // a prefetch copy into this slot may still be in flight on the prefetch stream: the caller's stream must wait for it before it writes
            if (old_ev && d.ev_valid && cudaEventQuery(d.ev) != cudaSuccess) *old_ev = d.ev;
        }
        cudaEvent_t keep = d.ev;
        d = Dyn{};
        d.ev = keep;
        return best;
    }

    int alloc_ring(bool demand, int pass) {
        int best = -1;
        double best_score = 1e300;
        for (int s = 0; s < static_cast<int>(ring.size()); ++s) {
            Ring& r = ring[static_cast<size_t>(s)];
            if (r.state == 1) continue;
            if (r.state == 3 && r.ev_valid && cudaEventQuery(r.ev) == cudaSuccess) r.state = 2;   // the copy out finished: a plain filled slot
            double score;
            if (r.state == 0) score = -1;
            else if (r.state == 3) continue;
            else {
                const bool future = r.promote && r.fwd == fwd_id && r.layer > cur_layer && r.tag < step;   // read in for a later layer, not used yet
                const bool free_now = r.tag < step || (demand && r.tag == step && r.pass_used < pass);
                if (!free_now) continue;
                if (future && !demand) continue;
                score = future ? 1e12 + static_cast<double>(r.tag) : static_cast<double>(r.tag);
            }
            if (score < best_score) { best_score = score; best = s; }
        }
        if (best < 0) return -1;
        Ring& r = ring[static_cast<size_t>(best)];
        if (r.gi >= 0 && ring_of[static_cast<size_t>(r.gi)] == best) ring_of[static_cast<size_t>(r.gi)] = -1;
        cudaEvent_t keep = r.ev;
        r = Ring{};
        r.ev = keep;
        return best;
    }

    std::string ring_summary() const {
        int c[4] = {0, 0, 0, 0}, cur = 0, hold = 0;
        for (const Ring& r : ring) { ++c[r.state & 3]; if (r.tag == step) ++cur; if (r.state == 1 && r.promote) ++hold; }
        return "ring " + std::to_string(ring.size()) + " slots: free " + std::to_string(c[0]) + ", reading " + std::to_string(c[1]) + " (prefetch " + std::to_string(hold) + "), filled " + std::to_string(c[2]) + ", copying " + std::to_string(c[3]) + ", used this step " + std::to_string(cur);
    }
    bool submit_read(int rs, int gi, bool prefetch, std::string& err) {
        const uint64_t off = ed[static_cast<size_t>(gi)].off, bytes = ed[static_cast<size_t>(gi)].body_bytes;
        ++S.ssd_reads;
        ring[static_cast<size_t>(rs)].t_sub = now_s();
        (prefetch ? S.b_ssd_prefetch : S.b_ssd_demand) += bytes;
        if (!prefetch) { const int lyr = ring[static_cast<size_t>(rs)].layer; if (lyr >= 0 && lyr < 64) ++S.ssd_layer_dem[lyr]; }
        int pieces = io_split > 1 ? io_split : 1;
        uint64_t chunk = bytes;
        if (pieces > 1) {   // parallel pieces: one 4-5 MB read has a 7 ms latency on the Strix SSD (queue depth 1); several in flight finish earlier
            chunk = ((bytes + static_cast<uint64_t>(pieces) - 1) / static_cast<uint64_t>(pieces) + 4095) & ~4095ull;
            pieces = static_cast<int>((bytes + chunk - 1) / chunk);
        }
        ring[static_cast<size_t>(rs)].pend = pieces;
        for (int p = 0; p < pieces; ++p) {
            const uint64_t po = static_cast<uint64_t>(p) * chunk, pl = std::min<uint64_t>(chunk, bytes - po);
            if (!df.submit(sec4_off + off + po, ring_ptr(rs) + po, static_cast<uint32_t>(pl), static_cast<uint64_t>(rs), err)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------ the adaptive warm tier
    void init_ram_slots() {   // after the warm prefix is read: one slot per expert of the static RAM tier (its own place), 2 spare slots per size class when adapting
        ram_slot_of.assign(static_cast<size_t>(n_gi_all), -1);
        rslots.clear();
        cls_all.clear();
        cls_spare.clear();
        if (rp == 0) return;
        for (int g = 0; g < n_gi_all; ++g) {
            const ExpertDesc& d = ed[static_cast<size_t>(g)];
            if (!in_warm(g)) continue;
            RamSlot s;
            s.host_off = d.off - vp;
            s.bytes = static_cast<uint32_t>(d.body_bytes);
            s.gi = g;
            ram_slot_of[static_cast<size_t>(g)] = static_cast<int>(rslots.size());
            cls_all[s.bytes].push_back(static_cast<int>(rslots.size()));
            rslots.push_back(s);
        }
        if (!adapt_on) return;
        for (auto& kv : cls_all) {   // spares: the two slots of the class that are last in the file (the coldest ranks)
            std::vector<int>& v = kv.second;
            if (v.size() < 8) continue;
            for (int k = 0; k < ad_spare; ++k) {
                const int sid = v[v.size() - 1 - static_cast<size_t>(k)];
                ram_slot_of[static_cast<size_t>(rslots[static_cast<size_t>(sid)].gi)] = -1;
                rslots[static_cast<size_t>(sid)].gi = -1;
                cls_spare[kv.first].push_back(sid);
            }
        }
        uc.assign(static_cast<size_t>(n_gi_all), 0.f);
        ut.assign(static_cast<size_t>(n_gi_all), 0);
        if (!so.quiet) {
            size_t nsp = 0;
            for (auto& kv : cls_spare) nsp += kv.second.size();
            std::printf("tier store: adaptive warm tier on: %zu slots in %zu size classes (%zu spare), decay %.3f, margin %.2f, admit at score >= %.1f\n", rslots.size(), cls_all.size(), nsp, ad_decay, ad_margin, ad_min);
        }
    }
    double use_score(int gi, long long now) const {
        const size_t g = static_cast<size_t>(gi);
        const long long dt = now - ut[g];
        return dt <= 0 ? uc[g] : (dt > 8000 ? 0.0 : static_cast<double>(uc[g]) * std::pow(ad_decay, static_cast<double>(dt)));
    }
    void ad_touch(int gi, long long now) {   // (under mu) one more use of the expert
        const size_t g = static_cast<size_t>(gi);
        uc[g] = static_cast<float>(use_score(gi, now) + 1.0);
        ut[g] = now;
    }
    void maybe_promote(int gi, int rs) {   // (under mu) an SSD-resident expert that is in the ring: queue it for the RAM tier if it is used often enough
        if (!adapt_on || rp == 0 || cur_tokens > 1) return;   // single-token decode only: with MTP verify batches the copies cost more than they save (Strix ABAB -10 %)
        if (promo_q.size() >= static_cast<size_t>(ad_qmax)) { ++S.ad_qfull; return; }
        if (use_score(gi, static_cast<long long>(S.tokens)) < ad_min) return;
        const uint32_t cls = static_cast<uint32_t>(ed[static_cast<size_t>(gi)].body_bytes);
        if (!cls_all.count(cls)) return;
        for (const Promo& p : promo_q) if (p.gi == gi) return;
        promo_q.push_back(Promo{gi, rs, 0});
        df.wake();
    }
    bool process_promo() {   // worker thread: one promotion; true if anything was done
        const size_t ssz = 0;
        (void)ssz;
        Promo p{-1, -1, 0};
        int spare = -1, victim = -1;
        uint32_t bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            for (size_t q = 0; q < quarantine.size();) {
                if (quarantine[q].second < static_cast<long long>(step)) {
                    cls_spare[rslots[static_cast<size_t>(quarantine[q].first)].bytes].push_back(quarantine[q].first);
                    quarantine[q] = quarantine.back();
                    quarantine.pop_back();
                } else ++q;
            }
            if (promo_q.empty()) return false;
            p = promo_q.front();
            promo_q.pop_front();
            Ring& r = ring[static_cast<size_t>(p.rs)];
            if (r.gi == p.gi && r.state == 1 && p.tries < 60) { ++p.tries; promo_q.push_back(p); return false; }   // the read is still in flight: look again when it has completed
            if (r.gi != p.gi || r.state != 2 || ram_slot_of[static_cast<size_t>(p.gi)] >= 0) { ++S.ad_dropped; ++S.ad_drop_ring; return true; }
            bytes = static_cast<uint32_t>(ed[static_cast<size_t>(p.gi)].body_bytes);
            auto sp = cls_spare.find(bytes);
            if (sp == cls_spare.end() || sp->second.empty()) { ++S.ad_dropped; ++S.ad_drop_spare; return true; }
            const long long now = static_cast<long long>(S.tokens);
            const double cand = use_score(p.gi, now);
            double best = 1e300;
            for (int sid : cls_all[bytes]) {
                const int g = rslots[static_cast<size_t>(sid)].gi;
                if (g < 0) continue;
                const double sc = use_score(g, now);
                if (sc < best) { best = sc; victim = sid; }
            }
            if (victim < 0 || cand <= best + ad_margin) { ++S.ad_dropped; ++S.ad_drop_score; return true; }
            spare = sp->second.back();
            sp->second.pop_back();
            r.state = 3;       // the ring slot stays put until the copy is done
            r.ev_valid = false;
        }
        std::memcpy(host + rslots[static_cast<size_t>(spare)].host_off, ring_ptr(p.rs), bytes);
        {
            std::lock_guard<std::mutex> lk(mu);
            ring[static_cast<size_t>(p.rs)].state = 2;
            rslots[static_cast<size_t>(spare)].gi = p.gi;
            ram_slot_of[static_cast<size_t>(p.gi)] = spare;
            const int vg = rslots[static_cast<size_t>(victim)].gi;
            ram_slot_of[static_cast<size_t>(vg)] = -1;
            rslots[static_cast<size_t>(victim)].gi = -1;
            quarantine.emplace_back(victim, static_cast<long long>(step) + ad_quar);   // the GPU or a DMA may still read the demoted slab: the slot is reused after 80 layer steps
            ++S.ad_promos;
            S.ad_promo_bytes += bytes;
        }
        cv.notify_all();
        return true;
    }

    // ------------------------------------------------------------------ the compute thread
    void route_begin(int il, int n_tokens, const int* d_ridx, int top_k_, void* stream_v) {
        route_pre = false;
        if (!early_route || n_tokens > 16) return;
        cudaStream_t st = static_cast<cudaStream_t>(stream_v);
        cudaMemcpyAsync(h_ridx, d_ridx, static_cast<size_t>(n_tokens * top_k_) * sizeof(int), cudaMemcpyDeviceToHost, st);
        cudaEventRecord(route_ev, st);
        route_pre = true;
        route_pre_il = il;
    }
    const uint8_t* const* prepare(int il, int n_tokens, const int* d_ridx, int top_k_, void* stream_v) {
        cudaStream_t st = static_cast<cudaStream_t>(stream_v);
        const int np = n_tokens * top_k_;
        const double t0 = now_s();
        const bool pre = route_pre && route_pre_il == il;   // route_begin() has already enqueued the routing copy and its event for this layer
        route_pre = false;
        if (!pre) cudaMemcpyAsync(h_ridx, d_ridx, static_cast<size_t>(np) * sizeof(int), cudaMemcpyDeviceToHost, st);
        const bool mtl = il >= first_k + n_moe;   // the MTP layer (served from the pool): none of the trunk-only measurement / opt-in paths applies
        const bool turbo_here = turbo_on && n_tokens == 1 && d_rw_route && d_ye_route && !mtl;
        if (turbo_here) cudaMemcpyAsync(h_rwt, d_rw_route, static_cast<size_t>(np) * sizeof(float), cudaMemcpyDeviceToHost, st);
        if (pre && !turbo_here) {   // the copy is behind the router only: the host wakes while the shared expert is still running on the card
            if (spin_sync) { while (cudaEventQuery(route_ev) == cudaErrorNotReady) { } }
            else cudaEventSynchronize(route_ev);
        } else if (spin_sync) {   // spin on an event instead of cudaStreamSynchronize: no thread wake-up latency per layer (40 syncs per token)
            cudaEventRecord(route_ev, st);
            while (cudaEventQuery(route_ev) == cudaErrorNotReady) { }
        } else {
            cudaStreamSynchronize(st);
        }
        const double t1 = now_s();
        S.sync_s += t1 - t0;
        std::unique_lock<std::mutex> lk(mu);
        ++step;
        cur_layer = il;
        if (gated.load(std::memory_order_acquire)) df.wake();   // the prefetch worker holds lead-gated requests: the layer advanced
        cur_il = il;
        cur_np = np;
        ++S.layers;
        S.pairs += static_cast<uint64_t>(np);
        // distinct experts
        items.clear();
        for (int p = 0; p < np; ++p) {
            const int e = h_ridx[p];
            if (cnt[static_cast<size_t>(e)]++ == 0) { items.emplace_back(); items.back().eid = e; }
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.eid < b.eid; });
        for (size_t i = 0; i < items.size(); ++i) {
            item_of_eid[static_cast<size_t>(items[i].eid)] = static_cast<int>(i);
            items[i].count = cnt[static_cast<size_t>(items[i].eid)];
            cnt[static_cast<size_t>(items[i].eid)] = 0;
        }
        S.uniq += items.size();
        if (trace && n_tokens == 1 && !mtl) {   // [fwd, layer index, n, 8 expert ids] as int16
            int16_t rec[11];
            rec[0] = static_cast<int16_t>(fwd_id & 0x7fff); rec[1] = static_cast<int16_t>(il - first_k); rec[2] = static_cast<int16_t>(items.size());
            for (int q = 0; q < 8; ++q) rec[3 + q] = q < static_cast<int>(items.size()) ? static_cast<int16_t>(items[static_cast<size_t>(q)].eid) : static_cast<int16_t>(-1);
            std::fwrite(rec, sizeof rec, 1, trace);
        }
        if (pf_cov && n_moe > 0) {   // ceiling of an adaptive warm tier (see TierStats::ad_*): a usage-counted set of the same size as the static RAM tier against the static one
            const size_t ngi = static_cast<size_t>(n_moe) * static_cast<size_t>(E);
            if (ad_c0.size() != ngi) {
                ad_c0.assign(ngi, 0.f); ad_c1.assign(ngi, 0.f); ad_t.assign(ngi, 0); ad_h0.assign(ngi, -1000000); ad_h1.assign(ngi, -1000000);
                ad_cap = 0;
                for (size_t g = 0; g < ngi; ++g) if (in_warm(static_cast<int>(g))) ++ad_cap;
                ad_thr[0] = ad_thr[1] = 1e30; ad_thr_at = -1000000;
            }
            const long long now_t = static_cast<long long>(S.tokens);
            auto dec = [&](size_t g, int w) -> double {
                const double d = w == 0 ? 0.99 : 0.998;
                return static_cast<double>(w == 0 ? ad_c0[g] : ad_c1[g]) * std::pow(d, static_cast<double>(now_t - ad_t[g]));
            };
            if (now_t - ad_thr_at >= 64 && ad_cap > 0) {   // threshold: the ad_cap-th largest decayed count among the experts outside the card prefix
                for (int w = 0; w < 2; ++w) {
                    std::vector<float> v;
                    v.reserve(ngi);
                    for (size_t g = 0; g < ngi; ++g) if (ed[g].off + ed[g].body_bytes > vp) v.push_back(static_cast<float>(dec(g, w)));
                    if (v.size() > static_cast<size_t>(ad_cap)) {
                        std::nth_element(v.begin(), v.begin() + static_cast<long>(ad_cap), v.end(), std::greater<float>());
                        ad_thr[w] = static_cast<double>(v[static_cast<size_t>(ad_cap)]);
                    } else ad_thr[w] = 0.0;
                }
                ad_thr_at = now_t;
            }
            const size_t abase = static_cast<size_t>(il - first_k) * static_cast<size_t>(E);
            static const long long kN[3] = {64, 256, 1024};
            for (const Item& it : items) {
                const size_t g = abase + static_cast<size_t>(it.eid);
                const bool noncard = ed[g].off + ed[g].body_bytes > vp;
                if (noncard && ad_thr_at > 0) {
                    const bool in_ram = in_warm(static_cast<int>(g));
                    ++S.ad_uses;
                    if (in_ram) ++S.ad_static_ram;
                    for (int w = 0; w < 2; ++w) if (dec(g, w) >= ad_thr[w] && ad_thr[w] > 0) ++S.ad_adapt[w];
                    if (!in_ram) {
                        ++S.ad_ssd_uses;
                        for (int q = 0; q < 3; ++q) if (now_t - ad_h1[g] <= kN[q]) ++S.ad_ssd_rep[q];
                    }
                }
                ad_c0[g] = static_cast<float>(dec(g, 0) + 1.0); ad_c1[g] = static_cast<float>(dec(g, 1) + 1.0); ad_t[g] = now_t;
                ad_h1[g] = ad_h0[g]; ad_h0[g] = now_t;
            }
        }
        if (pf_cov && n_tokens <= 16 && n_moe > 0) {   // coverage of the experts outside the card prefix by the previous forward of this layer and by the predicted union
            if (pred_u.empty()) { pred_u.resize(static_cast<size_t>(n_moe)); pred_u_fwd.assign(static_cast<size_t>(n_moe), -1); hist_items.resize(static_cast<size_t>(n_moe)); }
            const size_t li = static_cast<size_t>(il - first_k);
            const int b = n_tokens == 1 ? 0 : n_tokens <= 3 ? 1 : 2;
            const int cbase2 = static_cast<int>(li) * E;
            const bool have_pred = pred_u_fwd[li] == fwd_id;
            const std::vector<int>& pu = pred_u[li];
            const std::vector<int>& hi = hist_items[li];
            static const int kW[4] = {8, 16, 24, 32};
            ++S.pc_n[b];
            for (const Item& it : items) {
                const ExpertDesc& d2 = ed[static_cast<size_t>(cbase2 + it.eid)];
                if (d2.off + d2.body_bytes <= vp) continue;   // on the card prefix: not interesting
                ++S.pc_true[b];
                const bool in_hist = std::find(hi.begin(), hi.end(), it.eid) != hi.end();
                if (in_hist) ++S.pc_hist[b];
                bool in16 = false;
                if (have_pred)
                    for (int wi = 0; wi < 4; ++wi) {
                        const size_t w = std::min<size_t>(pu.size(), static_cast<size_t>(kW[wi]));
                        const bool found = std::find(pu.begin(), pu.begin() + w, it.eid) != pu.begin() + w;
                        if (found) ++S.pc_pred[b][wi];
                        if (wi == 1) in16 = found;
                    }
                if (in_hist || in16) ++S.pc_both[b];
            }
            hist_items[li].clear();
            for (const Item& it : items) hist_items[li].push_back(it.eid);
        }
        if (n_tokens == 1 && !mtl) {   // how well the predictions that had arrived in time covered the true top-8 (all experts, and the ones not on the card)
            const double tnow = now_s();
            const int cbase = (il - first_k) * E;
            int nr = 0;
            for (const Item& it : items) if (!(ed[static_cast<size_t>(cbase + it.eid)].off + ed[static_cast<size_t>(cbase + it.eid)].body_bytes <= vp)) ++nr;
            for (int ki = 0; ki < 3; ++ki) {
                const size_t pi = static_cast<size_t>(ki) * n_moe + static_cast<size_t>(il - first_k);
                if (pred_fwd[pi] != fwd_id) continue;
                const int* pl = &pred_buf[pi * 32];
                ++S.cov_n[ki];
                S.cov_true[ki] += items.size();
                S.cov_nr_true[ki] += static_cast<uint64_t>(nr);
                S.lead_ms[ki] += (tnow - pred_t[pi]) * 1000.0;
                ++S.lead_n[ki];
                for (int wi = 0; wi < 5; ++wi) {
                    const int w = TierStats::kCovW[wi];
                    for (const Item& it : items) {
                        bool found = false;
                        for (int r = 0; r < w && !found; ++r) found = pl[r] == it.eid;
                        if (!found) continue;
                        S.cov_hit[ki][wi] += 1.0;
                        if (!(ed[static_cast<size_t>(cbase + it.eid)].off + ed[static_cast<size_t>(cbase + it.eid)].body_bytes <= vp)) S.cov_nr_hit[ki][wi] += 1.0;
                    }
                }
            }
        }
        std::vector<int> stage;
        const int base = (il - first_k) * E;
        for (size_t i = 0; i < items.size(); ++i) {
            Item& it = items[i];
            it.gi = base + it.eid;
            it.off = ed[static_cast<size_t>(it.gi)].off;
            it.bytes = ed[static_cast<size_t>(it.gi)].body_bytes;
            if (it.off + it.bytes <= vp) { it.kind = 0; it.ptr = vram + it.off; ++S.hit_vram; S.b_vram_prefix += it.bytes; continue; }
            if (fake_floor && !mtl) {   // STRATA_L32_TIER_FAKE=1 (timing only, the answers are garbage): every expert is read from rank 0's slab of its layer on the card: the compute floor without any transfer
                it.kind = 0; it.ptr = vram + ed[static_cast<size_t>(base + fake_eid[static_cast<size_t>(il - first_k)])].off; ++S.hit_vram; continue;
            }
            int ds = dyn_of[static_cast<size_t>(it.gi)];
            // the prefetch copy is being enqueued (a few microseconds).  The wait drops the lock, and the prefetcher may then evict the slot before we mark it used:
            // look the mapping up again after every wake-up.
            while (ds >= 0 && dyn[static_cast<size_t>(ds)].state == 1) {
                cv.wait(lk);
                ds = dyn_of[static_cast<size_t>(it.gi)];
            }
            if (ds >= 0) {
                Dyn& d = dyn[static_cast<size_t>(ds)];
                it.kind = 1;
                it.ptr = dyn_ptr(ds);
                it.dslot = ds;
                if (d.pf && !d.used) {
                    ++S.hit_dyn_pf;
                    if (d.ev_valid && cudaEventQuery(d.ev) != cudaSuccess) { ++S.hit_dyn_late; it.wait_ev = d.ev; }
                    else if (d.ev_valid) it.wait_ev = nullptr;
                } else {
                    ++S.hit_dyn_reuse;
                    if (d.ev_valid && cudaEventQuery(d.ev) != cudaSuccess) it.wait_ev = d.ev;
                }
                d.used = true;
                d.tag = step;
                d.pass_used = 0;
                continue;
            }
            const int rsl_i = (rp > 0 && !ram_slot_of.empty()) ? ram_slot_of[static_cast<size_t>(it.gi)] : -1;
            const bool in_host = rsl_i >= 0;
            if (in_host) it.hptr = host + rslots[static_cast<size_t>(rsl_i)].host_off;
            const bool stage_it = it.count >= 2 || !so.zero_copy;
            if (in_host) {
                it.src_host = true;
                if (!stage_it) { it.kind = 2; it.ptr = (host_dev ? host_dev : host) + rslots[static_cast<size_t>(rsl_i)].host_off; ++S.miss_zc_host; S.b_zc += it.bytes; }
                else { it.kind = 4; stage.push_back(static_cast<int>(i)); }
                continue;
            }
            // SSD: through the ring
            int rs = ring_of[static_cast<size_t>(it.gi)];
            if (rs >= 0) {
                ++S.ring_hit;
                Ring& r = ring[static_cast<size_t>(rs)];
                r.tag = step;
                r.pass_used = 0;
                it.rslot = rs;
            }
            if (!stage_it) {
                if (rs < 0) {
                    rs = alloc_ring(true, 0);
                    if (rs >= 0) {
                        Ring& r = ring[static_cast<size_t>(rs)];
                        r.gi = it.gi; r.state = 1; r.tag = step; r.pass_used = 0; r.fwd = fwd_id; r.layer = il;
                        ring_of[static_cast<size_t>(it.gi)] = rs;
                        it.rslot = rs;
                        std::string e2;
                        if (!submit_read(rs, it.gi, false, e2)) fatal(e2);
                    }
                }
                if (rs >= 0) { it.kind = 3; it.ptr = ring_dptr(rs); it.rslot = rs; ++S.miss_zc_ssd; S.b_zc += it.bytes; continue; }
            }
            it.kind = 4;
            stage.push_back(static_cast<int>(i));
        }
        if (adapt_on && cur_tokens <= 1) {   // usage counts of the experts outside the card prefix; SSD-resident ones that are in the ring become candidates for the RAM tier
            for (const Item& it : items) if (it.off + it.bytes > vp) ad_touch(it.gi, static_cast<long long>(S.tokens));
            for (const Item& it : items) if (!it.src_host && it.kind >= 3 && it.rslot >= 0) maybe_promote(it.gi, it.rslot);
        }
        // --turbo-ssd (opt-in, NOT exact; decode layers only): the experts whose slab is on the SSD and not yet read are skipped once the routing mass of the others reaches the threshold; the
        // missing ones are fetched exactly as usual, highest weight first, until it does.  The weights of the executed experts are scaled so that their sum stays the layer's total, the skipped
        // pairs get weight 0 and a cleared ye row.
        if (turbo_here) {
            double tot = 0;
            for (int p = 0; p < np; ++p) tot += h_rwt[p];
            std::vector<int> missing;   // stage entries whose slab is not in RAM / on the card and not already read
            double covered = 0;
            std::vector<double> mass(items.size(), 0.0);
            for (size_t i = 0; i < items.size(); ++i)
                for (int p = 0; p < np; ++p) if (h_ridx[p] == items[i].eid) mass[i] += h_rwt[p];
            for (size_t i = 0; i < items.size(); ++i) {
                const Item& it = items[i];
                const bool ssd_cold = (it.kind == 3 || it.kind == 4) && !it.src_host && !(it.rslot >= 0 && ring[static_cast<size_t>(it.rslot)].state == 2);
                if (ssd_cold) missing.push_back(static_cast<int>(i)); else covered += mass[i];
            }
            if (!missing.empty() && tot > 0) {
                std::sort(missing.begin(), missing.end(), [&](int a, int b) { return mass[static_cast<size_t>(a)] > mass[static_cast<size_t>(b)]; });
                size_t keep = 0;   // fetched anyway: highest weight first until the covered mass reaches the threshold
                while (covered < static_cast<double>(turbo_thr) * tot && keep < missing.size()) covered += mass[static_cast<size_t>(missing[keep++])];
                if (keep < missing.size()) {
                    std::vector<char> skip(items.size(), 0);
                    for (size_t q = keep; q < missing.size(); ++q) skip[static_cast<size_t>(missing[q])] = 1;
                    const double scale = covered > 0 ? tot / covered : 1.0;
                    int nskip = 0;
                    for (int p = 0; p < np; ++p) {
                        int ii = -1;
                        for (size_t i = 0; i < items.size(); ++i) if (items[i].eid == h_ridx[p]) { ii = static_cast<int>(i); break; }
                        if (ii >= 0 && skip[static_cast<size_t>(ii)]) { h_rwt[p] = 0.0f; cudaMemsetAsync(d_ye_route + static_cast<size_t>(p) * Dm_all, 0, static_cast<size_t>(Dm_all) * sizeof(float), st); ++nskip; }
                        else h_rwt[p] = static_cast<float>(h_rwt[p] * scale);
                    }
                    cudaMemcpyAsync(d_rw_route, h_rwt, static_cast<size_t>(np) * sizeof(float), cudaMemcpyHostToDevice, st);
                    for (size_t i = 0; i < items.size(); ++i)
                        if (skip[i]) {
                            items[i].kind = 6;
                            items[i].ptr = nullptr;
                            ++S.turbo_skipped;
                        }
                    std::vector<int> keep_stage;
                    for (int si : stage) if (items[static_cast<size_t>(si)].kind == 4) keep_stage.push_back(si);
                    stage.swap(keep_stage);
                    ++S.turbo_layers;
                    S.turbo_mass_sum += covered / tot;
                    (void)nskip;
                }
            }
            ++S.turbo_decode_layers;
        }
        // CPU co-execution: of the misses of a single-token layer, up to cpu_max are computed on the CPU instead of being staged to the card (the ones in RAM first, then the SSD ones, which
        // wait for their read into the ring as before)
        ncpu = 0;
        if (cpu_max > 0 && n_tokens == 1 && !stage.empty() && !mtl) {
            for (int phase = 0; phase < 2; ++phase) {
                for (int si : stage) {
                    Item& it = items[static_cast<size_t>(si)];
                    if (it.kind != 4 || ncpu >= cpu_max || (phase == 0) != it.src_host) continue;
                    const uint8_t* src = nullptr;
                    if (it.src_host) {
                        src = it.hptr;
                    } else {
                        int rs = it.rslot;
                        if (rs < 0) {
                            rs = alloc_ring(true, 0);
                            if (rs < 0) continue;
                            Ring& r = ring[static_cast<size_t>(rs)];
                            r.gi = it.gi; r.state = 1; r.tag = step; r.pass_used = 0; r.fwd = fwd_id; r.layer = il;
                            ring_of[static_cast<size_t>(it.gi)] = rs;
                            it.rslot = rs;
                            std::string e2;
                            if (!submit_read(rs, it.gi, false, e2)) fatal(e2);
                        } else {
                            ring[static_cast<size_t>(rs)].tag = step;
                            ring[static_cast<size_t>(rs)].pass_used = 0;
                        }
                        src = ring_ptr(rs);
                    }
                    int pair = 0;
                    for (int s = 0; s < np; ++s) if (h_ridx[s] == it.eid) { pair = s; break; }
                    it.kind = 5;
                    it.ptr = cpu_stub + static_cast<size_t>(ncpu) * slot_bytes;
                    cpu_it[ncpu].item = si; cpu_it[ncpu].pair = pair; cpu_it[ncpu].gi = it.gi; cpu_it[ncpu].src = src;
                    ++ncpu;
                    ++S.cpu_experts;
                }
            }
            if (ncpu) {
                ++S.cpu_layers;
                std::vector<int> keep;
                for (int si : stage) if (items[static_cast<size_t>(si)].kind == 4) keep.push_back(si);
                stage.swap(keep);
            }
        }
        // stage groups: group 0 runs in pass 0 with the hits; the slots it may use are the free ones now
        groups.clear();
        int free0 = 0, free0b = 0, ringfree0 = 0;   // free slots of the small size class / of the big one
        for (int s = 0; s < static_cast<int>(dyn.size()); ++s) {
            const Dyn& d = dyn[static_cast<size_t>(s)];
            if (d.state == 0 || (d.state == 2 && d.tag < step)) { if (s < n_small) ++free0; else ++free0b; }
        }
        for (int s = 0; s < static_cast<int>(ring.size()); ++s) {
            const Ring& r = ring[static_cast<size_t>(s)];
            if (r.state == 0 || (r.state == 2 && r.tag < step) || r.state == 3) ++ringfree0;
        }
        const int cap_dyn_later = n_small - dyn_dead, cap_big_later = static_cast<int>(dyn.size()) - n_small;
        int cap_ring_later = static_cast<int>(ring.size());
        size_t at = 0;
        int held_ring = 0;
        for (int si : stage) if (!items[static_cast<size_t>(si)].src_host && items[static_cast<size_t>(si)].rslot >= 0) ++held_ring;
        int cap_d = free0, cap_b = free0b, cap_r = ringfree0;   // group 0: the free ring slots, which only the experts without a slot of their own consume; later groups: the whole ring, every SSD expert takes one
        for (int gidx = 0; at < stage.size(); ++gidx) {
            groups.emplace_back();
            while (at < stage.size()) {
                Item& it = items[static_cast<size_t>(stage[at])];
                const bool ssd = !it.src_host && (gidx > 0 || it.rslot < 0);
                const bool bigit = is_big(it.bytes);
                if ((bigit ? cap_b : cap_d) <= 0 || (ssd && cap_r <= 0)) break;
                if (bigit) --cap_b; else --cap_d;
                if (ssd) --cap_r;
                it.group = gidx;
                groups.back().push_back(stage[at]);
                ++at;
            }
            if (groups.back().empty()) {
                if (gidx == 0) { groups.pop_back(); cap_d = cap_dyn_later; cap_b = cap_big_later; cap_r = cap_ring_later; groups.emplace_back(); continue; }   // pass 0 has no free slot: its group is empty, later passes get them all
                fatal("the dynamic slots / ring are too small for one expert");
            }
            cap_d = cap_dyn_later;
            cap_b = cap_big_later;
            cap_r = cap_ring_later;
        }
        n_pass = std::max<int>(1, static_cast<int>(groups.size()));
        if (groups.empty()) groups.emplace_back();
        if (n_pass > 1) ++S.passes_extra;
        S.plan_s += now_s() - t1;
        lk.unlock();
        return build_pass(0, st);
    }

    int passes() { return n_pass; }
    bool serves_mtp() const { return mtp_in; }

    // ---- CPU co-execution hooks (see Ling32Engine::ExpertProvider)
    bool cpu_pending() { return ncpu > 0; }
    void cpu_submit_rows(const uint8_t* W, int code, int nsb, int rows, const float* xT, float* out) {
        for (int r0 = 0; r0 < rows; r0 += 64) {
            const int r1 = std::min(r0 + 64, rows);
            pool.submit([=] { sk_rows_exact(W, code, nsb, r0, r1, xT, out); });
        }
    }
    void cpu_begin(const float* d_ah, float* d_gu, float* d_actp, float* d_ye) {
        const double t0 = now_s();
        cd_ah = d_ah; cd_gu = d_gu; cd_actp = d_actp; cd_ye = d_ye;
        cudaMemcpyAsync(h_ah, d_ah, static_cast<size_t>(Dm) * sizeof(float), cudaMemcpyDeviceToHost, cpu_stream);
        cudaStreamSynchronize(cpu_stream);
        sk_transpose_x(h_ah, Dm, xT_ah);
        S.cpu_sync_s += now_s() - t0;
        for (int k = 0; k < ncpu; ++k) {
            const ExpertDesc& d = ed[static_cast<size_t>(cpu_it[k].gi)];
            cpu_submit_rows(cpu_it[k].src + static_cast<size_t>(2) * Im, d.gu_code, Dm / 256, 2 * Im, xT_ah, h_gu + static_cast<size_t>(k) * 2 * Im);
        }
    }
    void cpu_after_gu(cudaStream_t st) {
        const double t0 = now_s();
        pool.wait();
        S.cpu_wait_gu_s += now_s() - t0;
        for (int k = 0; k < ncpu; ++k)
            cudaMemcpyAsync(cd_gu + static_cast<size_t>(cpu_it[k].pair) * 2 * Im, h_gu + static_cast<size_t>(k) * 2 * Im, static_cast<size_t>(2) * Im * sizeof(float), cudaMemcpyHostToDevice, st);
    }
    void cpu_after_act(cudaStream_t st) {
        const double t0 = now_s();
        for (int k = 0; k < ncpu; ++k)
            cudaMemcpyAsync(h_actp + static_cast<size_t>(k) * Im, cd_actp + static_cast<size_t>(cpu_it[k].pair) * Im, static_cast<size_t>(Im) * sizeof(float), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        S.cpu_sync_s += now_s() - t0;
        for (int k = 0; k < ncpu; ++k) {
            sk_transpose_x(h_actp + static_cast<size_t>(k) * Im, Im, xT_act + static_cast<size_t>(k) * Im);
            const ExpertDesc& d = ed[static_cast<size_t>(cpu_it[k].gi)];
            cpu_submit_rows(cpu_it[k].src + d.dn_off, d.dn_code, Im / 256, Dm, xT_act + static_cast<size_t>(k) * Im, h_ye + static_cast<size_t>(k) * Dm);
        }
    }
    void cpu_before_combine(cudaStream_t st) {
        const double t0 = now_s();
        pool.wait();
        S.cpu_wait_dn_s += now_s() - t0;
        for (int k = 0; k < ncpu; ++k)
            cudaMemcpyAsync(cd_ye + static_cast<size_t>(cpu_it[k].pair) * Dm, h_ye + static_cast<size_t>(k) * Dm, static_cast<size_t>(Dm) * sizeof(float), cudaMemcpyHostToDevice, st);
    }

    const uint8_t* const* next_pass(int j, void* stream_v) { return build_pass(j, static_cast<cudaStream_t>(stream_v)); }

    // the table of pass j: allocates slots for its staged experts, waits for their reads, enqueues the copies on `st`
    const uint8_t* const* build_pass(int j, cudaStream_t st) {
        std::vector<int> mem;                // item indices of this pass
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<size_t> sizes;
        std::vector<int> wait_rings;
        std::vector<cudaEvent_t> waits;
        // A later pass may reuse the ring slots of an earlier one.  An SSD read into a slot is NOT ordered with the compute stream (it is a host-side DMA), so the kernels
        // and copies of the earlier passes must have finished before it starts.  (The dynamic slots are overwritten by stream-ordered copies and need no sync.)
        if (j > 0 && !ring.empty()) cudaStreamSynchronize(st);
        {
            std::unique_lock<std::mutex> lk(mu);
            if (j == 0)
                for (size_t i = 0; i < items.size(); ++i)
                    if (items[i].kind != 4) mem.push_back(static_cast<int>(i));
            // the ring slots this pass's staged experts already have (found there at classification) are claimed first, so this pass's own allocations cannot take them
            for (int ii : groups[static_cast<size_t>(j)]) {
                Item& it = items[static_cast<size_t>(ii)];
                if (it.rslot < 0) continue;
                Ring& r = ring[static_cast<size_t>(it.rslot)];
                if (r.gi != it.gi || r.state == 0) { it.rslot = -1; continue; }   // evicted by an earlier pass of this layer since: read it again
                r.tag = step;
                r.pass_used = j;
            }
            for (int ii : groups[static_cast<size_t>(j)]) {
                Item& it = items[static_cast<size_t>(ii)];
                cudaEvent_t old_ev = nullptr;
                int ds = alloc_dyn(true, j, &old_ev, it.bytes);
                for (int tries = 0; ds < 0 && tries < 10000; ++tries) {   // a slot is still being filled by a prefetch: it frees within microseconds
                    cv.wait_for(lk, std::chrono::milliseconds(1));
                    ds = alloc_dyn(true, j, &old_ev, it.bytes);
                }
                if (ds < 0) fatal("no dynamic slot for a staged expert: pass " + std::to_string(j) + " of " + std::to_string(n_pass) + ", group " + std::to_string(groups[static_cast<size_t>(j)].size()) + " items");
                if (old_ev) waits.push_back(old_ev);
                Dyn& d = dyn[static_cast<size_t>(ds)];
                d.gi = it.gi; d.state = 2; d.pf = false; d.used = true; d.ev_valid = false; d.tag = step; d.pass_used = j; d.fwd = fwd_id; d.layer = cur_il;
                dyn_of[static_cast<size_t>(it.gi)] = ds;
                it.dslot = ds;
                it.ptr = dyn_ptr(ds);
                if (it.src_host) {
                    ++S.miss_stage_host;
                    srcs.push_back(it.hptr);
                } else {
                    int rs = it.rslot;
                    if (rs < 0) {
                        rs = alloc_ring(true, j);
                        for (int tries = 0; rs < 0 && tries < 10000; ++tries) {
                            cv.wait_for(lk, std::chrono::milliseconds(1));
                            rs = alloc_ring(true, j);
                        }
                        if (rs < 0) fatal("no ring slot for a staged expert: " + ring_summary() + ", pass " + std::to_string(j) + " of " + std::to_string(n_pass) + ", group " + std::to_string(groups[static_cast<size_t>(j)].size()) + " items, layer " + std::to_string(cur_il) + ", step " + std::to_string(step));
                        Ring& r = ring[static_cast<size_t>(rs)];
                        r.gi = it.gi; r.state = 1; r.tag = step; r.pass_used = j; r.fwd = fwd_id; r.layer = cur_il;
                        ring_of[static_cast<size_t>(it.gi)] = rs;
                        std::string e2;
                        if (!submit_read(rs, it.gi, false, e2)) fatal(e2);
                        it.rslot = rs;
                        maybe_promote(it.gi, rs);
                    } else {
                        ring[static_cast<size_t>(rs)].tag = step;
                        ring[static_cast<size_t>(rs)].pass_used = j;
                    }
                    ++S.miss_stage_ssd;
                    wait_rings.push_back(it.rslot);
                    srcs.push_back(ring_ptr(it.rslot));
                }
                dsts.push_back(dyn_ptr(ds));
                sizes.push_back(it.bytes);
                S.b_h2d_demand += it.bytes;
                mem.push_back(ii);
            }
            for (int ii : mem) {
                Item& it = items[static_cast<size_t>(ii)];
                if ((it.kind == 3 || (it.kind == 5 && !it.src_host)) && it.rslot >= 0) wait_rings.push_back(it.rslot);
                if (it.kind == 1 && it.wait_ev) waits.push_back(it.wait_ev);
            }
            // wait for the reads this pass needs
            const double w0 = now_s();
            for (int rs : wait_rings) {
                while (ring[static_cast<size_t>(rs)].state == 1) cv.wait(lk);
            }
            if (!wait_rings.empty()) S.wait_ssd_s += now_s() - w0;
        }
        const double w1 = now_s();
        if (j == 0 && ncpu)   // the S_xd of the CPU's experts into their stub slabs (the kernels divide by it); the rest of a stub is zero
            for (int k = 0; k < ncpu; ++k) cudaMemcpyAsync(cpu_stub + static_cast<size_t>(k) * slot_bytes, cpu_it[k].src, static_cast<size_t>(2) * Im, cudaMemcpyHostToDevice, st);
        for (cudaEvent_t ev : waits) cudaStreamWaitEvent(st, ev, 0);
        S.wait_event_s += now_s() - w1;
        if (!dsts.empty()) {
            const cudaError_t e = core::copy_blobs(dsts.data(), srcs.data(), sizes.data(), dsts.size(), st, core::dma_batch_mode());
            if (e != cudaSuccess) fatal(std::string("staging copy: ") + cudaGetErrorString(e));
        }
        // the window table of this pass
        while (static_cast<int>(h_tab.size()) <= j) {
            const uint8_t** t = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&t), static_cast<size_t>(E) * sizeof(void*), cudaHostAllocPortable) != cudaSuccess) fatal("cudaHostAlloc (pass table)");
            h_tab.push_back(t);
        }
        const uint8_t** t = h_tab[static_cast<size_t>(j)];
        std::memset(t, 0, static_cast<size_t>(E) * sizeof(void*));
        for (int ii : mem) {
            const Item& it = items[static_cast<size_t>(ii)];
            t[it.eid] = it.ptr;
        }
        const int base = (cur_il - first_k) * E;
        cudaMemcpyAsync(d_tab + base, t, static_cast<size_t>(E) * sizeof(void*), cudaMemcpyHostToDevice, st);
        if (!mirror.empty()) check_pass(j, mem, st);
        return d_tab;
    }

    // STRATA_L32_TIER_CHECK=1 (small files only): after the pass's copies, every slab it will read is compared with the file's bytes
    std::vector<uint8_t> mirror;
    uint64_t check_fail = 0, check_n = 0;
    void check_pass(int j, const std::vector<int>& mem, cudaStream_t st) {
        cudaStreamSynchronize(st);
        std::vector<uint8_t> dev;
        for (int ii : mem) {
            const Item& it = items[static_cast<size_t>(ii)];
            dev.resize(it.bytes);
            cudaMemcpy(dev.data(), it.ptr, it.bytes, cudaMemcpyDefault);
            ++check_n;
            if (std::memcmp(dev.data(), mirror.data() + it.off, it.bytes) != 0) {
                ++check_fail;
                int dslot = dyn_of[static_cast<size_t>(it.gi)];
                const Dyn* sd = it.dslot >= 0 ? &dyn[static_cast<size_t>(it.dslot)] : nullptr;
                std::fprintf(stderr, "TIER CHECK FAIL: layer %d pass %d expert %d gi %d kind %d bytes %llu step %llu | item slot %d now: gi %d state %d pf %d used %d ev_valid %d tag %llu | dyn_of %d\n", cur_il, j, it.eid,
                             it.gi, it.kind, static_cast<unsigned long long>(it.bytes), static_cast<unsigned long long>(step), it.dslot, sd ? sd->gi : -9, sd ? sd->state : -9, sd ? sd->pf : -9,
                             sd ? sd->used : -9, sd ? sd->ev_valid : -9, sd ? static_cast<unsigned long long>(sd->tag) : 0ull, dslot);
            }
        }
    }
    void load_mirror() {
        const uint64_t n = f.section_bytes(4);
        if (n > (256ull << 20)) return;
        mirror.resize(n);
        std::string e2;
        if (!f.reader().read_at(sec4_off, mirror.data(), n, e2)) mirror.clear();
        else std::printf("tier store: STRATA_L32_TIER_CHECK on (%llu B mirror)\n", static_cast<unsigned long long>(n));
    }

    void begin_forward(int n) {
        std::lock_guard<std::mutex> lk(mu);
        ++fwd_id;
        cur_layer = -1;
        cur_tokens = n;
        ++S.forwards;
        S.tokens += static_cast<uint64_t>(n);
    }
    void end_forward() {
        std::lock_guard<std::mutex> lk(mu);
        cur_layer = 1 << 20;   // nothing is left to prefetch for this forward
    }

    // ------------------------------------------------------------------ the prefetcher
    bool wants(int n) const {   // are the predictions of an n-token forward used?  decode (also the hints and the coverage counters), large batches, and small ones only with PF_VERIFY
        return n <= 1 || n >= so.prefill_min_batch || ((pf_verify > 0 || pf_cov) && n <= 16);
    }
    void on_prediction(int il, int k, const int* ranked, int n, int top_n) {
        Req r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r.fwd = fwd_id;
            ++S.pf_requests;
            if (n == 1) {   // remembered for the coverage counters (k = 2, 4, 1)
                const int ki = k == 2 ? 0 : k == 4 ? 1 : 2;
                const size_t pi = static_cast<size_t>(ki) * n_moe + static_cast<size_t>(il - first_k);
                for (int q = 0; q < std::min(top_n, 32); ++q) pred_buf[pi * 32 + static_cast<size_t>(q)] = ranked[q];
                pred_fwd[pi] = fwd_id;
                pred_t[pi] = now_s();
            }
            if (k != (pf_k ? pf_k : plan.lookahead_k)) return;     // the other predictors are only measured
            if (pf_cov && n <= 16 && il >= first_k && n_moe > 0) {   // the ranked union of this batch's lists, for the coverage statistics
                if (pred_u.empty()) { pred_u.resize(static_cast<size_t>(n_moe)); pred_u_fwd.assign(static_cast<size_t>(n_moe), -1); hist_items.resize(static_cast<size_t>(n_moe)); }
                const size_t li = static_cast<size_t>(il - first_k);
                pred_u[li] = rank_union(ranked, n, top_n, UnionRank::ByCount, E);
                pred_u_fwd[li] = fwd_id;
            }
            if (n == 1 && hint_rank > 0) {   // residency-only lookahead: the predicted experts that are in a slot are kept there until their layer has run
                const int base = (il - first_k) * E;
                for (int q = 0; q < std::min(hint_rank, top_n); ++q) {
                    const int e = ranked[q];
                    if (e < 0 || e >= E) continue;
                    const int ds = dyn_of[static_cast<size_t>(base + e)];
                    if (ds >= 0) { dyn[static_cast<size_t>(ds)].hint_fwd = fwd_id; dyn[static_cast<size_t>(ds)].hint_layer = il; ++S.hint_marked; }
                }
            }
            if (n == 1 && plan.prefetch_width <= 0) return;   // decode prefetch off
            if (n > 1 && n < so.prefill_min_batch && !(pf_verify > 0 && n <= 16)) return;     // too small a batch for a union prefetch to pay
        }
        r.il = il;
        r.k = k;
        r.n = n;
        if (n == 1) r.ranked.assign(ranked, ranked + top_n);   // the worker issues the first `prefetch_width` that are not already on the card
        else {
            const std::vector<int> u = rank_union(ranked, n, top_n, UnionRank::ByCount, E);
            r.ranked.assign(u.begin(), u.begin() + std::min<size_t>(u.size(), static_cast<size_t>(so.prefill_budget)));
        }
        {
            std::lock_guard<std::mutex> ql(qmu);
            queue.push_back(std::move(r));
            while (queue.size() > 24) queue.pop_front();
        }
        df.wake();
    }

    void worker_main() {
        cudaSetDevice(so.device);
        platform::Completion cs[16];
        while (!stop) {
            bool had = false;
            // completions of the SSD reads
            const int n = df.wait(cs, 16, 0);
            for (int i = 0; i < n; ++i) {
                if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                on_read_done(static_cast<int>(cs[i].tag), cs[i].ok);
                had = true;
            }
            Req r;
            bool have = false, waiting = false;
            int cl = 0, fw = 0, lead = 0;
            {
                std::lock_guard<std::mutex> lk(mu);
                cl = cur_layer; fw = fwd_id; lead = pf_lead;
            }
            {
                std::lock_guard<std::mutex> ql(qmu);
                if (!queue.empty()) {
                    // nearest layer of the newest forward first; with a lead, only requests whose layer is at most `lead` layers ahead of the compute (the others wait)
                    int bi = -1;
                    for (size_t q = 0; q < queue.size(); ++q) {
                        if (lead > 0 && queue[q].fwd == fw && queue[q].il - cl > lead) { waiting = true; continue; }
                        if (bi < 0 || queue[q].fwd > queue[static_cast<size_t>(bi)].fwd || (queue[q].fwd == queue[static_cast<size_t>(bi)].fwd && queue[q].il < queue[static_cast<size_t>(bi)].il)) bi = static_cast<int>(q);
                    }
                    if (bi >= 0) {
                        r = std::move(queue[static_cast<size_t>(bi)]);
                        queue.erase(queue.begin() + bi);
                        have = true;
                    }
                }
            }
            if (have) {
                const double h0 = now_s();
                handle(r);
                const double h1 = now_s();
                { std::lock_guard<std::mutex> lk(mu); S.handle_s += h1 - h0; ++S.handle_n; }
                had = true;
            }
            if (adapt_on && !had && process_promo()) had = true;   // the adaptive warm tier: one copy ring -> RAM slot per round, in the idle time of the worker
            if (!had && waiting) {
                // lead-gated requests are queued: wait on the completion port (demand reads finishing are seen at once; a sleep here delayed them by a timer tick, a few ms on Windows)
                // and be woken by the compute thread when the layer advances
                gated.store(true, std::memory_order_release);
                const int n3 = df.wait(cs, 16, 2);
                for (int i = 0; i < n3; ++i) {
                    if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                    on_read_done(static_cast<int>(cs[i].tag), cs[i].ok);
                }
                continue;
            }
            gated.store(false, std::memory_order_relaxed);
            if (!had) {
                const int n2 = df.wait(cs, 16, 20);
                for (int i = 0; i < n2; ++i) {
                    if (cs[i].tag == platform::DirectFile::WAKE_TAG) continue;
                    on_read_done(static_cast<int>(cs[i].tag), cs[i].ok);
                }
            }
        }
    }

    // L32-PREFILL: the next layer of a layer-major span.  A span of >= 128 tokens routes to nearly every expert of a layer, so every non-resident one is wanted: issue the RAM -> slot copies in expert
    // order into slots of finished layers only, as one batch on the prefetch stream (the demand copies of the running layer later sub-chunks are few; they share the link
    // link is idle, so the batch is one copy list on the prefetch stream).  SSD-resident experts are read into the ring (their promotion to a slot is the usual path).
    void handle_full(const Req& r) {
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<size_t> sizes;
        std::vector<int> slots;
        std::vector<std::pair<int, int>> reads;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (r.fwd != fwd_id || r.il <= cur_layer) { ++S.pf_stale; return; }
            const int base = (r.il - first_k) * E;
            int rd_dem = 0;
            for (const Ring& rg : ring) if (rg.state == 1 && !rg.promote) ++rd_dem;
            for (int e = 0; e < E; ++e) {
                const int gi = base + e;
                const uint64_t off = ed[static_cast<size_t>(gi)].off, bytes = ed[static_cast<size_t>(gi)].body_bytes;
                if (off + bytes <= vp) { ++S.pf_skipped_resident; continue; }
                if (dyn_of[static_cast<size_t>(gi)] >= 0) { ++S.pf_skipped_resident; continue; }
                const bool in_host = in_warm(gi);
                if (in_host) {
                    const int ds = alloc_dyn(false, 0, nullptr, bytes, r.evict_below);
                    if (ds < 0) { ++S.pf_no_slot; break; }
                    Dyn& d = dyn[static_cast<size_t>(ds)];
                    d.gi = gi; d.state = 1; d.pf = true; d.used = false; d.ev_valid = false; d.tag = 0; d.pass_used = 0; d.fwd = r.fwd; d.layer = r.il;
                    dyn_of[static_cast<size_t>(gi)] = ds;
                    dsts.push_back(dyn_ptr(ds));
                    srcs.push_back(host + (off - vp));
                    sizes.push_back(bytes);
                    slots.push_back(ds);
                    S.b_h2d_prefetch += bytes;
                    ++S.pf_issued_h2d;
                } else {
                    if (ring_of[static_cast<size_t>(gi)] >= 0) { ++S.pf_skipped_resident; continue; }
                    if (ring.empty() || pf_nossd || rd_dem > 0) continue;
                    if (static_cast<int>(reads.size()) >= static_cast<int>(ring.size()) / 2) continue;
                    const int rs = alloc_ring(false, 0);
                    if (rs < 0) { ++S.pf_no_slot; continue; }
                    Ring& rg = ring[static_cast<size_t>(rs)];
                    rg.gi = gi; rg.state = 1; rg.promote = true; rg.tag = 0; rg.pass_used = 0; rg.fwd = r.fwd; rg.layer = r.il; rg.ev_valid = false;
                    ring_of[static_cast<size_t>(gi)] = rs;
                    reads.emplace_back(rs, gi);
                    ++S.pf_issued_ssd;
                }
            }
        }
        if (!dsts.empty()) {
            const cudaError_t e = core::copy_blobs(dsts.data(), srcs.data(), sizes.data(), dsts.size(), pf, core::dma_batch_mode());
            if (e != cudaSuccess) fatal(std::string("span prefetch copy: ") + cudaGetErrorString(e));
            for (int s : slots) cudaEventRecord(dyn[static_cast<size_t>(s)].ev, pf);
            {
                std::lock_guard<std::mutex> lk(mu);
                for (int s : slots) { dyn[static_cast<size_t>(s)].ev_valid = true; dyn[static_cast<size_t>(s)].state = 2; }
            }
            cv.notify_all();
        }
        for (const auto& rd : reads) {
            std::string e2;
            std::lock_guard<std::mutex> lk(mu);
            if (!submit_read(rd.first, rd.second, true, e2)) fatal(e2);
        }
    }

    // the engine's hook (forward_span): layer `il` is the next layer of the span that will run
    void layer_hint(int il, int n_tokens, bool prev_done) {
        if (il < first_k || il - first_k >= n_moe || n_tokens < so.prefill_min_batch || span_hint_off) return;
        Req r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r.fwd = fwd_id;
            ++S.pf_requests;
        }
        r.il = il; r.k = 0; r.n = n_tokens; r.full = true;
        r.evict_below = prev_done ? il : il - 1;   // slots of layers below this one are dead for the span (the running layer il - 1 keeps its experts for its later sub-chunks)
        {
            std::lock_guard<std::mutex> ql(qmu);
            queue.push_back(std::move(r));
            while (queue.size() > 24) queue.pop_front();
        }
        df.wake();
    }
    bool span_hint_off = false;   // STRATA_L32_SPAN_HINT=0

    void handle(const Req& r) {
        if (r.full) { handle_full(r); return; }
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<size_t> sizes;
        std::vector<int> slots;
        std::vector<std::pair<int, int>> reads;   // ring slot, gi
        {
            std::lock_guard<std::mutex> lk(mu);
            if (r.fwd != fwd_id || r.il <= cur_layer) { ++S.pf_stale; return; }
            const int base = (r.il - first_k) * E;
            const bool decodeish = r.n == 1 || r.n < so.prefill_min_batch;   // a decode token or a speculative verify batch (small): decode-style limits
            const int limit = r.n == 1 ? plan.prefetch_width : (decodeish ? pf_verify : so.prefill_budget);
            int issued = 0;
            uint64_t inflight = 0;   // bytes of prefetch copies that have not finished: demand copies must not queue behind a long prefetch queue
            if (inflight_cap)
                for (const Dyn& d : dyn)
                    if (d.state == 2 && d.pf && !d.used && d.ev_valid && cudaEventQuery(d.ev) != cudaSuccess) inflight += ed[static_cast<size_t>(d.gi)].body_bytes;
            int rd_pf = 0, rd_dem = 0;   // SSD reads not finished: prefetch ones, demand ones (a demand read queues behind everything issued before it)
            if (decodeish && (pf_ssd_cap || pf_ssd_idle))
                for (const Ring& rg : ring) if (rg.state == 1) { if (rg.promote) ++rd_pf; else ++rd_dem; }
            const size_t scan_n = r.n == 1 ? std::min<size_t>(r.ranked.size(), static_cast<size_t>(std::max(1, pf_scan))) : r.ranked.size();   // the rank cut-off is the confidence gate
            for (size_t qi = 0; qi < scan_n; ++qi) {
                const int e = r.ranked[qi];
                if (e < 0 || e >= E) continue;
                if (issued >= limit) break;
                if (inflight_cap && inflight + ed[static_cast<size_t>(base + e)].body_bytes > inflight_cap && decodeish) { ++S.pf_inflight_skips; break; }
                const int gi = base + e;
                const uint64_t off = ed[static_cast<size_t>(gi)].off, bytes = ed[static_cast<size_t>(gi)].body_bytes;
                if (off + bytes <= vp) { ++S.pf_skipped_resident; continue; }
                if (dyn_of[static_cast<size_t>(gi)] >= 0) { ++S.pf_skipped_resident; continue; }
                const int rsl_h = (rp > 0 && !ram_slot_of.empty()) ? ram_slot_of[static_cast<size_t>(gi)] : -1;
                const bool in_host = rsl_h >= 0;
                if (in_host && pf_ssdonly && r.n == 1) continue;   // the RAM tier is cheap to stage on demand: spend the prefetch budget on the SSD part
                if (in_host) {
                    const int ds = alloc_dyn(false, 0, nullptr, bytes);
                    if (ds < 0) { ++S.pf_no_slot; break; }
                    Dyn& d = dyn[static_cast<size_t>(ds)];
                    d.gi = gi; d.state = 1; d.pf = true; d.used = false; d.ev_valid = false; d.tag = 0; d.pass_used = 0; d.fwd = r.fwd; d.layer = r.il;
                    dyn_of[static_cast<size_t>(gi)] = ds;
                    dsts.push_back(dyn_ptr(ds));
                    srcs.push_back(host + rslots[static_cast<size_t>(rsl_h)].host_off);
                    sizes.push_back(bytes);
                    slots.push_back(ds);
                    S.b_h2d_prefetch += bytes;
                    ++S.pf_issued_h2d;
                    ++issued;
                    inflight += bytes;
                } else {
                    if (ring_of[static_cast<size_t>(gi)] >= 0) { ++S.pf_skipped_resident; continue; }
                    if (ring.empty() || pf_nossd) continue;
                    if (decodeish && ((pf_ssd_cap && rd_pf >= pf_ssd_cap) || (pf_ssd_idle && rd_dem > 0))) { ++S.pf_inflight_skips; break; }
                    const int rs = alloc_ring(false, 0);
                    if (rs < 0) { ++S.pf_no_slot; break; }
                    Ring& rg = ring[static_cast<size_t>(rs)];
                    rg.gi = gi; rg.state = 1; rg.promote = true; rg.tag = 0; rg.pass_used = 0; rg.fwd = r.fwd; rg.layer = r.il; rg.ev_valid = false;
                    ring_of[static_cast<size_t>(gi)] = rs;
                    reads.emplace_back(rs, gi);
                    ++S.pf_issued_ssd;
                    ++rd_pf;
                    ++issued;
                }
            }
        }
        if (!dsts.empty()) {
            const cudaError_t e = core::copy_blobs(dsts.data(), srcs.data(), sizes.data(), dsts.size(), pf, core::dma_batch_mode());
            if (e != cudaSuccess) fatal(std::string("prefetch copy: ") + cudaGetErrorString(e));
            for (int s : slots) cudaEventRecord(dyn[static_cast<size_t>(s)].ev, pf);
            {
                std::lock_guard<std::mutex> lk(mu);
                for (int s : slots) { dyn[static_cast<size_t>(s)].ev_valid = true; dyn[static_cast<size_t>(s)].state = 2; }
            }
            cv.notify_all();
        }
        for (const auto& rd : reads) {
            std::string e2;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!submit_read(rd.first, rd.second, true, e2)) fatal(e2);
            }
        }
    }

    void on_read_done(int rs, bool ok) {
        if (!ok) fatal("an O_DIRECT read of a slab failed");
        int ds = -1;
        const uint8_t* src = nullptr;
        uint64_t bytes = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            Ring& r = ring[static_cast<size_t>(rs)];
            if (r.pend > 1) { --r.pend; return; }   // the other pieces of this slab are still in flight
            r.pend = 0;
            r.state = 2;
            if (r.promote) { S.rd_lat_pf_s += now_s() - r.t_sub; ++S.rd_n_pf; } else { S.rd_lat_dem_s += now_s() - r.t_sub; ++S.rd_n_dem; }
            if (r.promote && !pf_nopromote && r.fwd == fwd_id && r.layer > cur_layer && dyn_of[static_cast<size_t>(r.gi)] < 0) {
                ds = alloc_dyn(false, 0, nullptr, ed[static_cast<size_t>(r.gi)].body_bytes);
                if (ds >= 0) {
                    Dyn& d = dyn[static_cast<size_t>(ds)];
                    d.gi = r.gi; d.state = 1; d.pf = true; d.used = false; d.ev_valid = false; d.tag = 0; d.pass_used = 0; d.fwd = r.fwd; d.layer = r.layer;
                    dyn_of[static_cast<size_t>(r.gi)] = ds;
                    r.state = 3;
                    src = ring_ptr(rs);
                    bytes = ed[static_cast<size_t>(r.gi)].body_bytes;
                    S.b_h2d_prefetch += bytes;
                    ++S.pf_promoted;
                }
            }
        }
        if (ds >= 0) {
            cudaMemcpyAsync(dyn_ptr(ds), src, bytes, cudaMemcpyHostToDevice, pf);
            cudaEventRecord(dyn[static_cast<size_t>(ds)].ev, pf);
            cudaEventRecord(ring[static_cast<size_t>(rs)].ev, pf);
            std::lock_guard<std::mutex> lk(mu);
            dyn[static_cast<size_t>(ds)].ev_valid = true;
            dyn[static_cast<size_t>(ds)].state = 2;
            ring[static_cast<size_t>(rs)].ev_valid = true;
        }
        cv.notify_all();
    }

    TierStats snapshot() {
        std::lock_guard<std::mutex> lk(mu);
        return S;
    }
    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu);
        const double ls = S.load_s;
        S = TierStats{};
        S.load_s = ls;
    }
};

// ------------------------------------------------------------------------------------------------ public wrappers
std::unique_ptr<ExpertStore> ExpertStore::create(const Ling32File& file, const GpuModel& model, const TierPlan& plan, const RankTable& ranks, const StoreOptions& opt, std::string& err) {
    (void)ranks;
    std::unique_ptr<ExpertStore> s(new ExpertStore());
    s->p_ = new Impl(file, model);
    if (!s->p_->init(plan, opt, err)) return nullptr;
    return s;
}
ExpertStore::~ExpertStore() { delete p_; }
void ExpertStore::route_begin(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) { p_->route_begin(il, n_tokens, d_ridx, top_k, stream); }
const uint8_t* const* ExpertStore::prepare(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) { return p_->prepare(il, n_tokens, d_ridx, top_k, stream); }
int ExpertStore::passes() { return p_->passes(); }
bool ExpertStore::serves_mtp() { return p_->serves_mtp(); }
size_t ExpertStore::release_bytes(size_t need) { return p_->release_bytes(need); }
size_t ExpertStore::grow_bytes(size_t max_bytes) { return p_->grow_bytes(max_bytes); }
bool ExpertStore::cpu_pending() { return p_->cpu_pending(); }
void ExpertStore::cpu_begin(int, int, const float* d_ah, float* d_gu, float* d_actp, float* d_ye, void*) { p_->cpu_begin(d_ah, d_gu, d_actp, d_ye); }
void ExpertStore::cpu_after_gu(void* stream) { p_->cpu_after_gu(static_cast<cudaStream_t>(stream)); }
void ExpertStore::cpu_after_act(void* stream) { p_->cpu_after_act(static_cast<cudaStream_t>(stream)); }
void ExpertStore::cpu_before_combine(void* stream) { p_->cpu_before_combine(static_cast<cudaStream_t>(stream)); }
void ExpertStore::set_turbo(bool on) { std::lock_guard<std::mutex> lk(p_->mu); p_->turbo_on = on && p_->turbo_cap; }
void ExpertStore::set_route_buffers(float* d_rw, float* d_ye) { p_->d_rw_route = d_rw; p_->d_ye_route = d_ye; }
void ExpertStore::set_cpu(int n) { std::lock_guard<std::mutex> lk(p_->mu); p_->cpu_max = std::max(0, std::min(n, p_->cpu_cap)); }
const uint8_t* const* ExpertStore::next_pass(int j, void* stream) { return p_->next_pass(j, stream); }
void ExpertStore::layer_hint(int il, int n, bool prev_done) { p_->layer_hint(il, n, prev_done); }
void ExpertStore::set_span_hint(bool on) { std::lock_guard<std::mutex> lk(p_->mu); p_->span_hint_off = !on; }
void ExpertStore::begin_forward(int n) { p_->begin_forward(n); }
void ExpertStore::end_forward() { p_->end_forward(); }
void ExpertStore::on_prediction(int il, int k, const int* ranked, int n, int top_n) { p_->on_prediction(il, k, ranked, n, top_n); }
bool ExpertStore::wants_prediction(int n) const { return p_->wants(n); }
TierStats ExpertStore::stats() const { return p_->snapshot(); }
void ExpertStore::reset_stats() { p_->reset_stats(); }
void ExpertStore::set_prefetch_width(int w) { std::lock_guard<std::mutex> lk(p_->mu); p_->plan.prefetch_width = std::max(0, w); }
void ExpertStore::set_pf_k(int k) { std::lock_guard<std::mutex> lk(p_->mu); p_->pf_k = k; }
void ExpertStore::set_policy(int scan, int hint_rank, int inflight_mb, int lead) { std::lock_guard<std::mutex> lk(p_->mu); if (scan >= 0) p_->pf_scan = std::max(1, std::min(scan, 32)); if (hint_rank >= 0) p_->hint_rank = std::min(hint_rank, 32); if (inflight_mb >= 0) p_->inflight_cap = static_cast<uint64_t>(inflight_mb) << 20; if (lead >= 0) p_->pf_lead = std::min(lead, 41); }
void ExpertStore::set_miss_stage(bool stage) { std::lock_guard<std::mutex> lk(p_->mu); p_->so.zero_copy = !stage; }
uint64_t ExpertStore::gpu_bytes() const { return p_->gpu_alloc; }
uint64_t ExpertStore::pinned_bytes() const { return p_->pinned_alloc; }

std::string ExpertStore::report() const {
    const TierStats s = p_->snapshot();
    char b[2600];
    const double u = std::max<double>(1.0, static_cast<double>(s.uniq));
    const double tk = std::max<double>(1.0, static_cast<double>(s.tokens));
    const double MB = 1048576.0;
    std::snprintf(b, sizeof b,
                  "tier store: %llu forwards, %llu tokens, %llu layers, %.2f distinct experts per layer\n"
                  "  found at use: card prefix %.1f%%, prefetched slot %.1f%% (late %.1f%%), reused slot %.1f%%, misses: read in place %.1f%% (RAM) + %.1f%% (SSD), staged %.1f%% (RAM) + %.1f%% (SSD); ring hits %llu; extra passes %llu\n"
                  "  per token: H2D prefetch %.1f MB, H2D demand %.1f MB, read in place %.1f MB, SSD prefetch %.1f MB, SSD demand %.1f MB (%.1f MB/token of slab bytes touched on the card prefix)\n"
                  "  prefetch: %llu requests (%llu stale), %llu H2D + %llu SSD reads issued, %llu skipped (resident), %llu no slot, %llu evicted unused, %llu promoted ring->slot\n"
                  "  compute thread: sync %.2f s, plan %.2f s, waited on SSD %.2f s, on events %.2f s; start-up fill %.1f s",
                  static_cast<unsigned long long>(s.forwards), static_cast<unsigned long long>(s.tokens), static_cast<unsigned long long>(s.layers), s.uniq / std::max<double>(1.0, static_cast<double>(s.layers)),
                  100.0 * s.hit_vram / u, 100.0 * s.hit_dyn_pf / u, 100.0 * s.hit_dyn_late / u, 100.0 * s.hit_dyn_reuse / u, 100.0 * s.miss_zc_host / u, 100.0 * s.miss_zc_ssd / u,
                  100.0 * s.miss_stage_host / u, 100.0 * s.miss_stage_ssd / u, static_cast<unsigned long long>(s.ring_hit), static_cast<unsigned long long>(s.passes_extra),
                  s.b_h2d_prefetch / MB / tk, s.b_h2d_demand / MB / tk, s.b_zc / MB / tk, s.b_ssd_prefetch / MB / tk, s.b_ssd_demand / MB / tk, s.b_vram_prefix / MB / tk,
                  static_cast<unsigned long long>(s.pf_requests), static_cast<unsigned long long>(s.pf_stale), static_cast<unsigned long long>(s.pf_issued_h2d), static_cast<unsigned long long>(s.pf_issued_ssd),
                  static_cast<unsigned long long>(s.pf_skipped_resident), static_cast<unsigned long long>(s.pf_no_slot), static_cast<unsigned long long>(s.pf_evicted_unused), static_cast<unsigned long long>(s.pf_promoted),
                  s.sync_s, s.plan_s, s.wait_ssd_s, s.wait_event_s, s.load_s);
    std::string out(b);
    static const char* kn[3] = {"k=2", "k=4", "k=1"};
    for (int ki = 0; ki < 3; ++ki) {
        if (!s.cov_n[ki] || !s.cov_true[ki]) continue;
        char c2[700];
        int len = std::snprintf(c2, sizeof c2, "\n  decode coverage of the true top-8 by the %s list (%llu layers, lead %.2f ms): recall of all true experts at top 4/8/10/16/24 =", kn[ki], static_cast<unsigned long long>(s.cov_n[ki]),
                                s.lead_ms[ki] / std::max<uint64_t>(1, s.lead_n[ki]));
        for (int wi = 0; wi < 5; ++wi) len += std::snprintf(c2 + len, sizeof c2 - static_cast<size_t>(len), " %.1f%%", 100.0 * s.cov_hit[ki][wi] / static_cast<double>(s.cov_true[ki]));
        if (s.cov_nr_true[ki]) {
            len += std::snprintf(c2 + len, sizeof c2 - static_cast<size_t>(len), "; of the %.1f%% of true experts not in the card prefix =", 100.0 * s.cov_nr_true[ki] / static_cast<double>(s.cov_true[ki]));
            for (int wi = 0; wi < 5; ++wi) len += std::snprintf(c2 + len, sizeof c2 - static_cast<size_t>(len), " %.1f%%", 100.0 * s.cov_nr_hit[ki][wi] / static_cast<double>(s.cov_nr_true[ki]));
        }
        out += c2;
    }
    if (s.turbo_decode_layers) {
        char c5[300];
        std::snprintf(c5, sizeof c5, "\n  --turbo-ssd: %llu SSD experts skipped in %llu of %llu decode layers (%.2f per token); executed routing mass in the layers with a skip: mean %.3f",
                      static_cast<unsigned long long>(s.turbo_skipped), static_cast<unsigned long long>(s.turbo_layers), static_cast<unsigned long long>(s.turbo_decode_layers), s.turbo_skipped / tk,
                      s.turbo_layers ? s.turbo_mass_sum / static_cast<double>(s.turbo_layers) : 0.0);
        out += c5;
    }
    if (s.cpu_experts) {
        char c4[260];
        std::snprintf(c4, sizeof c4, "\n  CPU co-execution: %llu experts in %llu layers (%.2f per layer); compute thread waited %.2f s for the CPU gu, %.2f s for the CPU dn, %.2f s on read-backs",
                      static_cast<unsigned long long>(s.cpu_experts), static_cast<unsigned long long>(s.cpu_layers), s.cpu_experts / std::max<double>(1.0, static_cast<double>(s.cpu_layers)), s.cpu_wait_gu_s, s.cpu_wait_dn_s, s.cpu_sync_s);
        out += c4;
    }
    {
        uint64_t tot = 0;
        for (int l = 0; l < 64; ++l) tot += s.ssd_layer_dem[l];
        if (tot > 0) {   // demand SSD reads per layer, in groups of 6 layers (the first MoE layers come first)
            std::string c7 = "\n  demand SSD reads by layer group (6 layers each, from layer 0):";
            for (int g = 0; g < 11; ++g) {
                uint64_t gs = 0;
                for (int l = g * 6; l < std::min(64, g * 6 + 6); ++l) gs += s.ssd_layer_dem[l];
                char b7[40];
                std::snprintf(b7, sizeof b7, " %.0f%%", 100.0 * gs / static_cast<double>(tot));
                c7 += b7;
            }
            out += c7;
        }
    }
    if (s.ad_promos || s.ad_dropped) {
        char c9[320];
        std::snprintf(c9, sizeof c9, "\n  adaptive warm tier: %llu promotions into the RAM tier (%.1f MB per token), %llu candidates dropped (ring slot gone %llu, no spare slot %llu, not hotter than the victim %llu), %llu not queued (queue full)",
                      static_cast<unsigned long long>(s.ad_promos), s.ad_promo_bytes / 1048576.0 / std::max<double>(1.0, static_cast<double>(s.tokens)), static_cast<unsigned long long>(s.ad_dropped),
                      static_cast<unsigned long long>(s.ad_drop_ring), static_cast<unsigned long long>(s.ad_drop_spare), static_cast<unsigned long long>(s.ad_drop_score), static_cast<unsigned long long>(s.ad_qfull));
        out += c9;
    }
    if (s.ad_uses > 0) {
        char c8[620];
        const double u = static_cast<double>(s.ad_uses), su = std::max<double>(1.0, static_cast<double>(s.ad_ssd_uses));
        std::snprintf(c8, sizeof c8, "\n  adaptive warm tier ceiling (%llu non-card uses): static RAM tier holds %.1f %%; a usage-counted tier of the same size would hold %.1f %% (decay 0.99) / %.1f %% (0.998), i.e. SSD share %.1f %% static -> %.1f %% / %.1f %%;"
                      " of the static SSD uses, %.1f / %.1f / %.1f %% were used twice before within 64 / 256 / 1024 tokens",
                      static_cast<unsigned long long>(s.ad_uses), 100.0 * s.ad_static_ram / u, 100.0 * s.ad_adapt[0] / u, 100.0 * s.ad_adapt[1] / u, 100.0 - 100.0 * s.ad_static_ram / u, 100.0 - 100.0 * s.ad_adapt[0] / u,
                      100.0 - 100.0 * s.ad_adapt[1] / u, 100.0 * s.ad_ssd_rep[0] / su, 100.0 * s.ad_ssd_rep[1] / su, 100.0 * s.ad_ssd_rep[2] / su);
        out += c8;
    }
    for (int b = 0; b < 3; ++b)
        if (s.pc_n[b]) {
            static const char* bn[3] = {"1 token", "2-3 tokens", "4-16 tokens"};
            const double t = std::max<double>(1.0, static_cast<double>(s.pc_true[b]));
            char c6[420];
            std::snprintf(c6, sizeof c6, "\n  coverage of the non-card experts, batches of %s (%llu layers, %.2f non-card experts per layer): previous forward of the layer %.1f %%, predicted union top 8/16/24/32 = %.1f / %.1f / %.1f / %.1f %%, history or top 16 = %.1f %%",
                          bn[b], static_cast<unsigned long long>(s.pc_n[b]), s.pc_true[b] / std::max<double>(1.0, static_cast<double>(s.pc_n[b])), 100.0 * s.pc_hist[b] / t,
                          100.0 * s.pc_pred[b][0] / t, 100.0 * s.pc_pred[b][1] / t, 100.0 * s.pc_pred[b][2] / t, 100.0 * s.pc_pred[b][3] / t, 100.0 * s.pc_both[b] / t);
            out += c6;
        }
    if (s.rd_n_dem || s.rd_n_pf) {
        char c5[300];
        std::snprintf(c5, sizeof c5, "\n  SSD read latency seen by the worker: demand %.2f ms (%llu reads), prefetch %.2f ms (%llu reads); prefetch handler %.3f s in %llu calls",
                      1000.0 * s.rd_lat_dem_s / std::max<double>(1.0, static_cast<double>(s.rd_n_dem)), static_cast<unsigned long long>(s.rd_n_dem),
                      1000.0 * s.rd_lat_pf_s / std::max<double>(1.0, static_cast<double>(s.rd_n_pf)), static_cast<unsigned long long>(s.rd_n_pf), s.handle_s, static_cast<unsigned long long>(s.handle_n));
        out += c5;
    }
    if (s.hint_marked || s.pf_inflight_skips) {
        char c3[200];
        std::snprintf(c3, sizeof c3, "\n  residency hints placed %llu, prefetches skipped by the in-flight cap %llu", static_cast<unsigned long long>(s.hint_marked), static_cast<unsigned long long>(s.pf_inflight_skips));
        out += c3;
    }
    return out;
}

}  // namespace strata::ling32
