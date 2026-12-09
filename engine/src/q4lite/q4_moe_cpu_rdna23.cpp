// src/q4lite/q4_moe_cpu_rdna23.cpp - the STRATA_RDNA23 hybrid MoE worker pool (bit-exact against the scalar CPU expert of q4_moe_cpu.cpp).
//
// Compiled for the baseline ISA: the pool, its threads, the CPU check, the tables and the self-test run on any x86-64 (and are reached by every
// q4lite build), so none of them may sit in a wide-ISA file (#795).  The AVX-512 kernels are q4_moe_cpu_rdna23_avx512.cpp's, the only file built
// with AVX-512 flags (q4lite/CMakeLists.txt, Q4LITE_RDNA23_AVX512), and are called only after rdna23_avx512_supported().
#include "q4_moe_cpu_rdna23.hpp"
#include "q4_moe_cpu_rdna23_kern.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#if defined(Q4LITE_HAVE_RDNA23_AVX512) && (defined(__x86_64__) || defined(_M_X64)) && (!defined(_MSC_VER) || defined(__clang__))
#include <immintrin.h>   // _mm_pause only (SSE2)
#if defined(_MSC_VER)
#include <intrin.h>      // __cpuidex, _xgetbv (rdna23_avx512_supported on clang-cl / icx)
#endif
#define Q4_RDNA23_USE_AVX512 1
#else
#define Q4_RDNA23_USE_AVX512 0
#endif

namespace strata::q4lite::cpu {

namespace {

int detect_default_threads() {
    if (const char* e = std::getenv("STRATA_RDNA23_THREADS")) {
        const int v = std::atoi(e);
        if (v > 0) return std::min(v, 64);
    }
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 8;
#ifdef __linux__
    bool smt = false;
    if (FILE* f = std::fopen("/sys/devices/system/cpu/smt/active", "r")) {
        int c = std::fgetc(f);
        std::fclose(f);
        smt = (c == '1');
    }
    if (smt && hw >= 2) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#else
    if (hw >= 16) return static_cast<int>(std::min(16u, hw / 2));
    return static_cast<int>(std::min(16u, hw));
#endif
}

inline float div255_exact(uint32_t u) {
    const float uf = static_cast<float>(u);
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fmaf(-q, 255.0f, uf);
    return std::fmaf(r, rcp, q);
}

Rdna23Tables build_tables() {
    Rdna23Tables t{};
    for (uint32_t u = 0; u < 256; ++u) t.div255[u] = div255_exact(u);
    const uint8_t* tab = e8p_table();
    for (int i = 0; i < 256; ++i) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= static_cast<uint64_t>(tab[i * 8 + j]) << (8 * j);
        t.e8p_u64[i] = v;
    }
    for (int b = 0; b < 256; ++b) {
        uint64_t v = 0;
        if (b < 243) {
            int x = b;
            for (int j = 0; j < 5; ++j) {
                const uint8_t tr = static_cast<uint8_t>((x % 3) - 1);
                v |= static_cast<uint64_t>(tr) << (8 * j);
                x /= 3;
            }
        }
        t.s15_u64[b] = v;
    }
    return t;
}

const Rdna23Tables& tables() {
    static const Rdna23Tables t = build_tables();
    return t;
}

inline void cpu_pause() {
#if Q4_RDNA23_USE_AVX512
    _mm_pause();
#endif
}

#if Q4_RDNA23_USE_AVX512
// act_tmp[i] = swiglu(gate_i, up_i) / S_xd[i] in this file's baseline arithmetic (q4_moe_cpu.cpp's expert_act does the same), then the AVX-512
// FWHT-128 and the transposed layout the down rows read
void expert_act_avx512(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act_tmp, float* act_t) {
    for (int i = 0; i < I; ++i) {
        const uint16_t h = static_cast<uint16_t>(e.body[2 * i] | (e.body[2 * i + 1] << 8));
        act_tmp[i] = q4_swiglu(gu[i], gu[I + i], lim, post_silu ? 1 : 0) / half_to_float(h);
    }
    r23_avx512_fwht128_transpose(act_tmp, I, act_t);
}
#endif


struct MissedGroup {
    ExpertSlab slab{};
    int gu_chunks = 0;
    int dn_chunks = 0;
    int n_pairs = 0;
    int pair_base = 0;   // index into pair_list[0..n_missed_pairs-1]
    uint16_t pairs[16]{};
    uint16_t tok_ids[16]{};
};

struct Align64FloatBuf {
    std::vector<float> raw;
    float* aligned = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap && aligned) return;
        raw.resize(n + 16);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        p = (p + 63ull) & ~63ull;
        aligned = reinterpret_cast<float*>(p);
        cap = n;
    }
};

}  // namespace

bool rdna23_avx512_supported() {
#if Q4_RDNA23_USE_AVX512
    static const bool ok = []() -> bool {
#if defined(__SYCL_DEVICE_ONLY__)   // engine/sycl compiles this host-only file with -fsycl: the SPIR-V pass has no x86 CPU builtins
        return false;
#elif defined(_MSC_VER)
        // clang-cl / icx on Windows: no compiler-rt cpu-model runtime there (__cpu_model, __cpu_indicator_init are unresolved
        // at link), so read cpuid as the engine's own dispatch does (expert_layout.cpp): AVX-512 F / DQ / BW / VL / VNNI and
        // the OS saving the opmask / ZMM state.
        int r[4];
        __cpuidex(r, 0, 0);
        if (r[0] < 7) return false;
        __cpuidex(r, 1, 0);
        if (!(((unsigned) r[2] >> 27) & 1u)) return false;   // OSXSAVE
        if ((_xgetbv(0) & 0xE6) != 0xE6) return false;
        __cpuidex(r, 7, 0);
        const unsigned ebx = (unsigned) r[1], ecx = (unsigned) r[2];
        return ((ebx >> 16) & 1u) && ((ebx >> 17) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vnni");
#else
        return false;
#endif
    }();
    return ok;
#else
    return false;
#endif
}

struct Rdna23CpuMoePool::Impl {
    static constexpr int kRowChunk = 64;

    int n_threads = 1;
    int max_tokens = 16, top_k = 8, D = 2048, I = 512;
    const uint8_t* e8p = nullptr;
    const Rdna23Tables& tab = tables();

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};   // read by the workers' spin loop without the mutex

    alignas(64) std::atomic<uint64_t> job_epoch{0};
    alignas(64) std::atomic<int> workers_parked{0};
    alignas(64) std::atomic<int> next_gu_task{0};
    alignas(64) std::atomic<int> next_act_task{0};
    alignas(64) std::atomic<int> next_dn_task{0};
    alignas(64) std::atomic<int> phase_done[3]{};

    // Per-layer scratch
    Align64FloatBuf xr_t;
    Align64FloatBuf gu_buf;
    Align64FloatBuf act_t;
    std::vector<MissedGroup> groups;
    std::vector<int> pair_to_group;
    std::vector<int> pair_to_local;
    std::vector<int> tok_to_xslot;

    struct ActiveJob {
        int N = 0, top_k = 0, D = 0, I = 0;
        int n_groups = 0, n_missed_pairs = 0;
        int total_gu_tasks = 0, total_dn_tasks = 0;
        float lim = 0.0f;
        bool post_silu = false;
        float* ye_out = nullptr;
    } job;

    void worker_exec(int tid, uint64_t epoch) {
        (void)tid;
#if Q4_RDNA23_USE_AVX512
        const int D_cur = job.D, I_cur = job.I;
        const int nsb_d = D_cur >> 8, nsb_i = I_cur >> 8;
        const int gu_rows = 2 * I_cur;
        const int n_groups = job.n_groups;
        const int n_pairs = job.n_missed_pairs;
        const int total_gu = job.total_gu_tasks;
        const int total_dn = job.total_dn_tasks;

        // Phase A: gu
        for (;;) {
            const int t = next_gu_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_gu) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].gu_chunks) {
                rem -= groups[gidx].gu_chunks;
                ++gidx;
            }
            const MissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(gu_rows, r0 + kRowChunk);
            const float* xpt[16];
            for (int k = 0; k < g.n_pairs; ++k) xpt[k] = xr_t.aligned + static_cast<size_t>(tok_to_xslot[g.tok_ids[k]]) * D_cur;
            float* gu_dst = gu_buf.aligned + static_cast<size_t>(g.pair_base) * gu_rows;
            r23_avx512_dot_rows(g.slab.gu_code, g.slab.body + 2 * I_cur, r0, r1, nsb_d, xpt, g.n_pairs, tab, e8p, gu_dst, gu_rows, 0);
        }
        if (n_threads > 1) {
            phase_done[0].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[0].load(std::memory_order_acquire) < n_threads) cpu_pause();
        }

        // Phase B: act
        alignas(64) float act_tmp[2048];
        for (;;) {
            const int p_local = next_act_task.fetch_add(1, std::memory_order_relaxed);
            if (p_local >= n_pairs) break;
            const int gidx = pair_to_group[p_local];
            const MissedGroup& g = groups[gidx];
            const float* gu_src = gu_buf.aligned + static_cast<size_t>(p_local) * gu_rows;
            float* act_dst = act_t.aligned + static_cast<size_t>(p_local) * I_cur;
            expert_act_avx512(g.slab, I_cur, gu_src, job.lim, job.post_silu, act_tmp, act_dst);
        }
        if (n_threads > 1) {
            phase_done[1].fetch_add(1, std::memory_order_acq_rel);
            while (phase_done[1].load(std::memory_order_acquire) < n_threads) cpu_pause();
        }

        // Phase C: dn
        for (;;) {
            const int t = next_dn_task.fetch_add(1, std::memory_order_relaxed);
            if (t >= total_dn) break;
            int rem = t, gidx = 0;
            while (gidx < n_groups && rem >= groups[gidx].dn_chunks) {
                rem -= groups[gidx].dn_chunks;
                ++gidx;
            }
            const MissedGroup& g = groups[gidx];
            const int r0 = rem * kRowChunk;
            const int r1 = std::min(D_cur, r0 + kRowChunk);
            const float* apt[16];
            for (int k = 0; k < g.n_pairs; ++k) apt[k] = act_t.aligned + static_cast<size_t>(g.pair_base + k) * I_cur;
            // Write into contiguous temporary buffer? No, write directly to ye_out[g.pairs[k] * D + r] via a tiny adapter or scratch,
            // wait: r23_avx512_dot_rows expects stride out_stride between consecutive k. Notice g.pairs[k] can be non-contiguous in ye_out!
            // So compute into a small stack buffer [16 * 64] = 4 KiB per chunk, then scatter to ye_out!
            alignas(64) float chunk_ye[16 * kRowChunk];
            r23_avx512_dot_rows(g.slab.dn_code, g.slab.body + g.slab.dn_off, r0, r1, nsb_i, apt, g.n_pairs, tab, e8p, chunk_ye, kRowChunk, r0);
            for (int k = 0; k < g.n_pairs; ++k) {
                std::memcpy(job.ye_out + static_cast<size_t>(g.pairs[k]) * D_cur + r0, chunk_ye + static_cast<size_t>(k) * kRowChunk,
                            static_cast<size_t>(r1 - r0) * sizeof(float));
            }
        }
        if (n_threads > 1) {
            phase_done[2].fetch_add(1, std::memory_order_acq_rel);
            if (tid != 0) {
                // Worker returns immediately to spin/wait loop; main thread waits on phase_done[2].
            }
        }
#endif
        (void)epoch;
    }

    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Spin briefly (~200 us) before parking
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t cur = job_epoch.load(std::memory_order_acquire);
            while (cur == seen) {
                if (stop) return;
                for (int i = 0; i < 64; ++i) cpu_pause();
                cur = job_epoch.load(std::memory_order_acquire);
                if (cur != seen) break;
                if (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count() >= 200) {
                    workers_parked.fetch_add(1, std::memory_order_seq_cst);
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || job_epoch.load(std::memory_order_acquire) != seen; });
                    lk.unlock();
                    workers_parked.fetch_sub(1, std::memory_order_relaxed);
                    if (stop) return;
                    cur = job_epoch.load(std::memory_order_acquire);
                    break;
                }
            }
            seen = cur;
            worker_exec(tid, seen);
        }
    }
};

Rdna23CpuMoePool::Rdna23CpuMoePool() : p_(new Impl) {}
Rdna23CpuMoePool::~Rdna23CpuMoePool() { destroy(); delete p_; p_ = nullptr; }

bool Rdna23CpuMoePool::init(int max_tokens, int top_k, int D, int I, const uint8_t* e8p) {
    destroy();
    if (!rdna23_avx512_supported()) return false;
    Impl& S = *p_;
    S.max_tokens = std::max(16, max_tokens);
    S.top_k = std::max(8, top_k);
    S.D = D;
    S.I = I;
    S.e8p = e8p;
    S.n_threads = detect_default_threads();
    n_threads_ = S.n_threads;

    const size_t max_pairs = static_cast<size_t>(S.max_tokens) * S.top_k;
    S.xr_t.ensure(static_cast<size_t>(S.max_tokens) * D);
    S.gu_buf.ensure(max_pairs * 2 * I);
    S.act_t.ensure(max_pairs * I);
    S.groups.reserve(max_pairs);
    S.pair_to_group.reserve(max_pairs);
    S.pair_to_local.reserve(max_pairs);
    S.tok_to_xslot.resize(S.max_tokens);

    S.stop = false;
    S.job_epoch.store(0, std::memory_order_relaxed);
    S.workers_parked.store(0, std::memory_order_relaxed);
    for (int tid = 1; tid < S.n_threads; ++tid) {
        S.workers.emplace_back([this, tid] { p_->worker_loop(tid); });
    }
    return true;
}

void Rdna23CpuMoePool::destroy() {
    if (!p_) return;
    Impl& S = *p_;
    if (!S.workers.empty()) {
        {
            std::lock_guard<std::mutex> lk(S.mu);
            S.stop = true;
            S.job_epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        S.cv.notify_all();
        for (auto& th : S.workers) if (th.joinable()) th.join();
        S.workers.clear();
    }
    S.stop = false;
    n_threads_ = 0;
}

int Rdna23CpuMoePool::run_layer(const ExpertSlab* host_slabs, int n_exp, const int* ridx, int N, int top_k, int D, int I,
                                const float* xr, float* ye_out, int* missed_pairs_out, const uint8_t* expert_mask,
                                float lim, bool post_silu) {
#if !Q4_RDNA23_USE_AVX512
    (void)host_slabs; (void)n_exp; (void)ridx; (void)N; (void)top_k; (void)D; (void)I;
    (void)xr; (void)ye_out; (void)missed_pairs_out; (void)expert_mask; (void)lim; (void)post_silu;
    return 0;
#else
    Impl& S = *p_;
    if (S.n_threads <= 0 || N <= 0) return 0;

    // Group missed pairs by expert id
    const int P = N * top_k;
    int exp_to_group[1024];
    const int ecap = std::min(n_exp, 1024);
    for (int i = 0; i < ecap; ++i) exp_to_group[i] = -1;

    S.groups.clear();
    int n_missed = 0;
    int tok_used[64] = {};
    for (int p = 0; p < P; ++p) {
        const int e = ridx[p];
        if (e < 0 || e >= n_exp) continue;
        if (expert_mask && !expert_mask[e]) continue;
        const ExpertSlab& sl = host_slabs[e];
        if (!sl.body) continue;

        int gidx = (e < 1024) ? exp_to_group[e] : -1;
        if (gidx >= 0 && S.groups[gidx].n_pairs >= 16) gidx = -1;
        if (gidx < 0) {
            for (size_t k = 0; k < S.groups.size(); ++k) {
                if (S.groups[k].slab.body == sl.body && S.groups[k].n_pairs < 16) { gidx = static_cast<int>(k); break; }
            }
        }
        if (gidx < 0) {
            gidx = static_cast<int>(S.groups.size());
            if (e < 1024) exp_to_group[e] = gidx;
            MissedGroup mg;
            mg.slab = sl;
            mg.gu_chunks = (2 * I + Impl::kRowChunk - 1) / Impl::kRowChunk;
            mg.dn_chunks = (D + Impl::kRowChunk - 1) / Impl::kRowChunk;
            mg.n_pairs = 0;
            S.groups.push_back(mg);
        }
        MissedGroup& mg = S.groups[gidx];
        const int tok = p / top_k;
        mg.pairs[mg.n_pairs] = static_cast<uint16_t>(p);
        mg.tok_ids[mg.n_pairs] = static_cast<uint16_t>(tok);
        ++mg.n_pairs;
        if (tok < 64) tok_used[tok] = 1;
        if (missed_pairs_out) missed_pairs_out[n_missed] = p;
        ++n_missed;
    }
    if (n_missed == 0) return 0;

    // Ensure scratch sizes
    S.xr_t.ensure(static_cast<size_t>(N) * D);
    S.gu_buf.ensure(static_cast<size_t>(n_missed) * 2 * I);
    S.act_t.ensure(static_cast<size_t>(n_missed) * I);
    if (static_cast<int>(S.tok_to_xslot.size()) < N) S.tok_to_xslot.resize(N);

    // Pre-transpose active tokens' xr once
    int xslot = 0;
    for (int t = 0; t < N; ++t) {
        if (t < 64 && !tok_used[t]) continue;
        S.tok_to_xslot[t] = xslot;
        r23_avx512_transpose_vec(xr + static_cast<size_t>(t) * D, D, S.xr_t.aligned + static_cast<size_t>(xslot) * D);
        ++xslot;
    }

    // Assign pair_base and lookup tables
    S.pair_to_group.resize(n_missed);
    S.pair_to_local.resize(n_missed);
    int pbase = 0, total_gu = 0, total_dn = 0;
    for (size_t g = 0; g < S.groups.size(); ++g) {
        S.groups[g].pair_base = pbase;
        total_gu += S.groups[g].gu_chunks;
        total_dn += S.groups[g].dn_chunks;
        for (int k = 0; k < S.groups[g].n_pairs; ++k) {
            S.pair_to_group[pbase + k] = static_cast<int>(g);
            S.pair_to_local[pbase + k] = k;
        }
        pbase += S.groups[g].n_pairs;
    }

    S.job.N = N;
    S.job.top_k = top_k;
    S.job.D = D;
    S.job.I = I;
    S.job.n_groups = static_cast<int>(S.groups.size());
    S.job.n_missed_pairs = n_missed;
    S.job.total_gu_tasks = total_gu;
    S.job.total_dn_tasks = total_dn;
    S.job.lim = lim;
    S.job.post_silu = post_silu;
    S.job.ye_out = ye_out;

    S.next_gu_task.store(0, std::memory_order_relaxed);
    S.next_act_task.store(0, std::memory_order_relaxed);
    S.next_dn_task.store(0, std::memory_order_relaxed);
    S.phase_done[0].store(0, std::memory_order_relaxed);
    S.phase_done[1].store(0, std::memory_order_relaxed);
    S.phase_done[2].store(0, std::memory_order_relaxed);

    const uint64_t next_ep = S.job_epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (S.n_threads > 1 && S.workers_parked.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(S.mu);
        S.cv.notify_all();
    }

    S.worker_exec(0, next_ep);

    if (S.n_threads > 1) {
        while (S.phase_done[2].load(std::memory_order_acquire) < S.n_threads) cpu_pause();
    }
    return n_missed;
#endif
}

bool rdna23_cpu_moe_selftest(std::string& report) {
    if (!rdna23_avx512_supported()) {
        report = "rdna23_cpu_moe_selftest: SKIP (AVX-512F/BW/VL/DQ/VNNI not supported on this CPU/build)";
        return true;
    }
#if Q4_RDNA23_USE_AVX512
    const int D = 2048, I = 512, top_k = 8, n_exp = 8, N = 7;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.5f, 1.5f);

    const int codes[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<std::vector<uint8_t>> slab_bufs(n_exp);
    std::vector<ExpertSlab> slabs(n_exp);

    for (int e = 0; e < n_exp; ++e) {
        const int gc = codes[e];
        const int dc = codes[(e + 3) & 7];
        const size_t sx = static_cast<size_t>(I) * 2;
        const size_t gu_b = static_cast<size_t>(2 * I) * (D / 256) * sb_bytes(gc);
        const size_t dn_b = static_cast<size_t>(D) * (I / 256) * sb_bytes(dc);
        const size_t dn_off = (sx + gu_b + 255) & ~size_t(255);
        slab_bufs[e].resize(dn_off + dn_b);
        for (size_t i = 0; i < slab_bufs[e].size(); ++i) slab_bufs[e][i] = static_cast<uint8_t>(byte_dist(rng));
        // Valid fp16 scales (avoid NaN/Inf/0 in S_xd and superblock D)
        for (int i = 0; i < I; ++i) {
            const uint16_t h = 0x3800u + static_cast<uint16_t>((i * 17 + e * 31) & 0x07FFu);
            slab_bufs[e][2 * i] = static_cast<uint8_t>(h & 0xFFu);
            slab_bufs[e][2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        auto fix_d = [&](size_t off, int rows, int cols, int code) {
            const int sbb = sb_bytes(code);
            const int nsb = cols / 256;
            for (int r = 0; r < rows; ++r) {
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = slab_bufs[e].data() + off + (static_cast<size_t>(r) * nsb + sb) * sbb;
                    const uint16_t h = 0x3400u + static_cast<uint16_t>((r + sb * 7 + e * 13) & 0x03FFu);
                    blk[0] = static_cast<uint8_t>(h & 0xFFu);
                    blk[1] = static_cast<uint8_t>(h >> 8);
                    if (code == 1) {
                        for (int k = 0; k < 52; ++k) blk[6 + k] = static_cast<uint8_t>(byte_dist(rng) % 243);
                    }
                }
            }
        };
        fix_d(sx, 2 * I, D, gc);
        fix_d(dn_off, D, I, dc);
        slabs[e] = ExpertSlab{slab_bufs[e].data(), gc, dc, static_cast<uint32_t>(dn_off)};
    }

    // Check div255 exact parity for all 256 values
    for (uint32_t u = 0; u < 256; ++u) {
        const float a = div255_exact(u);
        const float b = static_cast<float>(u) / 255.0f;
        uint32_t ua, ub;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) {
            report = "rdna23_cpu_moe_selftest: FAIL div255 mismatch at u=" + std::to_string(u);
            return false;
        }
    }

    std::vector<float> xr(static_cast<size_t>(N) * D);
    for (float& v : xr) v = f_dist(rng);

    std::vector<int> ridx(static_cast<size_t>(N) * top_k);
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < top_k; ++k) ridx[t * top_k + k] = (t + k) % n_exp;
    }

    std::vector<float> ye_ref(static_cast<size_t>(N) * top_k * D, 0.0f);
    std::vector<float> ye_avx(static_cast<size_t>(N) * top_k * D, 0.0f);
    for (int p = 0; p < N * top_k; ++p) {
        const int t = p / top_k;
        expert_forward(slabs[ridx[p]], D, I, xr.data() + static_cast<size_t>(t) * D, 0.0f, false, false,
                       ye_ref.data() + static_cast<size_t>(p) * D, nullptr);
    }

    Rdna23CpuMoePool pool;
    if (!pool.init(N, top_k, D, I, nullptr)) {
        report = "rdna23_cpu_moe_selftest: FAIL pool init";
        return false;
    }
    std::vector<int> missed(N * top_k);
    const int n_missed = pool.run_layer(slabs.data(), n_exp, ridx.data(), N, top_k, D, I, xr.data(), ye_avx.data(), missed.data());
    pool.destroy();

    if (n_missed != N * top_k) {
        report = "rdna23_cpu_moe_selftest: FAIL missed count mismatch";
        return false;
    }

    uint64_t diff_bits = 0;
    size_t first_bad = 0;
    uint32_t bad_ref = 0, bad_avx = 0;
    for (size_t i = 0; i < ye_ref.size(); ++i) {
        uint32_t u0 = 0, u1 = 0;
        std::memcpy(&u0, &ye_ref[i], 4);
        std::memcpy(&u1, &ye_avx[i], 4);
        if (u0 != u1) {
            if (diff_bits == 0) { first_bad = i; bad_ref = u0; bad_avx = u1; }
            ++diff_bits;
        }
    }
    if (diff_bits != 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "rdna23_cpu_moe_selftest: FAIL %llu bitwise mismatches (first at %zu: ref=0x%08x avx=0x%08x)",
                      static_cast<unsigned long long>(diff_bits), first_bad, bad_ref, bad_avx);
        report = buf;
        return false;
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "rdna23_cpu_moe_selftest: PASS AVX-512 pool == scalar CPU expert, bit for bit, codes 1..8 (%zu floats, %d threads; the GPU is not part of this test)",
                  ye_ref.size(), detect_default_threads());
    report = buf;
    return true;
#else
    report = "rdna23_cpu_moe_selftest: SKIP";
    return true;
#endif
}

}  // namespace strata::q4lite::cpu
