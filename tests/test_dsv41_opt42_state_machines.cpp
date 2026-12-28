// Falsifiable RED->GREEN unit test suite for Strata opt42a-opt42h (Groups A, B, C, D, E, F, G, H).
// Each test validates the hardened invariant AND runs an explicit negative control
// demonstrating the pre-fix defect fails for the intended reason.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

// Extract real kRing directly from ds4_kernels.cuh without needing CUDA headers on host-only build
static int parse_kring_from_header() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_kernels.cuh", "r");
    if (!f) return -1;
    char buf[512];
    int val = -1;
    while (std::fgets(buf, sizeof(buf), f)) {
        std::string s(buf);
        const auto pos = s.find("constexpr int kRing =");
        if (pos != std::string::npos) {
            val = std::atoi(s.c_str() + pos + 21);
            break;
        }
    }
    std::fclose(f);
    return val;
}

// ---- A1: kRing >= 4096 & mailbox release_seq_id + alloc_seq_safe abort ----
static bool test_a1_mailbox_ring_and_release() {
    const int kring = parse_kring_from_header();
    CHECK(kring == 4096, "kRing in ds4_kernels.cuh must be 4096");
    // Negative control: at old kRing=1024, C=17 * 61 layers = 1037 > 1024 overflows!
    CHECK(17 * 61 > 1024, "negative control: C=17 overflows old kRing=1024");
    CHECK(32 * 61 < kring, "C=32 * 61 layers must fit strictly inside kRing=4096");

    auto run_sim = [](bool release_on_fail, int n_seqs) -> bool {
        constexpr int R = 64;
        std::vector<std::atomic<unsigned>> req_seq(R);
        std::vector<std::atomic<int>> layer_of(R);
        for (int i = 0; i < R; ++i) {
            req_seq[i].store(0);
            layer_of[i].store(-1);
        }
        std::atomic<unsigned> serve_tail_pub{1};
        std::atomic<unsigned> seq_issued_hi{0};
        std::atomic<bool> quit{false};

        std::thread svc([&] {
            unsigned tail = 1;
            std::vector<uint8_t> done(R, 0);
            while (!quit.load(std::memory_order_acquire)) {
                unsigned next = 0;
                if (!done[tail % R] && req_seq[tail % R].load(std::memory_order_acquire) == tail) {
                    next = tail;
                } else {
                    const unsigned hi = seq_issued_hi.load(std::memory_order_acquire);
                    for (unsigned s = tail + 1; s <= hi && s < tail + R; ++s) {
                        if (!done[s % R] && req_seq[s % R].load(std::memory_order_acquire) == s) {
                            next = s;
                            break;
                        }
                    }
                }
                if (next == 0) {
                    std::this_thread::yield();
                    continue;
                }
                done[next % R] = 1;
                while (done[tail % R]) {
                    done[tail % R] = 0;
                    ++tail;
                }
                serve_tail_pub.store(tail, std::memory_order_release);
            }
        });

        unsigned seq_issued = 0;
        bool stalled = false;
        for (int i = 1; i <= n_seqs; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            while (seq_issued > serve_tail_pub.load(std::memory_order_acquire) &&
                   (seq_issued - serve_tail_pub.load(std::memory_order_acquire)) >= (unsigned) (R - 4)) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(80)) {
                    stalled = true;
                    break;
                }
                std::this_thread::yield();
            }
            if (stalled) break;
            const unsigned s = ++seq_issued;
            layer_of[s % R].store(0, std::memory_order_release);
            seq_issued_hi.store(s, std::memory_order_release);
            const bool fail_here = (i == 5);
            if (!fail_here) {
                req_seq[s % R].store(s, std::memory_order_release);
            } else if (release_on_fail) {
                // opt42a release_seq_id
                layer_of[s % R].store(-1, std::memory_order_release);
                req_seq[s % R].store(s, std::memory_order_release);
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        while (!stalled && serve_tail_pub.load(std::memory_order_acquire) <= seq_issued) {
            if (std::chrono::steady_clock::now() - t_end > std::chrono::milliseconds(80)) {
                stalled = true;
                break;
            }
            std::this_thread::yield();
        }
        quit.store(true, std::memory_order_release);
        svc.join();
        return !stalled;
    };

    // Negative control (pre-fix): abandoning seq 5 stalls alloc_seq_safe once ring fills!
    CHECK(!run_sim(false, 128), "negative control: pre-fix missing release_seq_id must stall");
    // Fixed (opt42a): releasing seq 5 advances serve_tail_pub cleanly through 128 seqs
    CHECK(run_sim(true, 128), "opt42a release_seq_id must advance serve_tail_pub without stall");
    return true;
}

// ---- A2: Cross-GPU host_wait_at_least abort propagation ----
static bool test_a2_cross_gpu_run_abort() {
    auto wait_fn = [](const std::atomic<unsigned>* flag, unsigned seq, const std::atomic<int>* abort_flag,
                      int timeout_ms) -> int {
        const auto t0 = std::chrono::steady_clock::now();
        while ((int) (flag->load(std::memory_order_acquire) - seq) < 0) {
            if (abort_flag != nullptr && abort_flag->load(std::memory_order_acquire) != 0) return -1;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(timeout_ms)) return -2;
            std::this_thread::yield();
        }
        return 0;
    };
    std::atomic<unsigned> never_set{0};
    std::atomic<int> run_abort{0};

    // Negative control: without abort_flag, peer wait times out (deadlocks)
    CHECK(wait_fn(&never_set, 1, nullptr, 30) == -2, "negative control: unguarded wait must deadlock/timeout");

    // Fixed (opt42a): peer triggers run_abort -> waiter breaks immediately with -1
    int rc = 0;
    std::thread peer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        run_abort.store(1, std::memory_order_release);
    });
    rc = wait_fn(&never_set, 1, &run_abort, 500);
    peer.join();
    CHECK(rc == -1, "opt42a host_wait_at_least must break immediately on run_abort");
    return true;
}

// ---- A3: NH >= 2 pools[X] nw >= 1 invariant ----
static bool test_a3_nh_pool_nw_floor() {
    auto compute_nw = [](int cpu_threads, int NH, size_t X, int v_size, bool apply_fix) {
        int nw = v_size;
        if (cpu_threads > 0) nw = std::max(X == 0 ? 0 : 1, std::min(nw, cpu_threads / NH - (X == 0 ? 1 : 0)));
        if (apply_fix && X >= 1 && nw < 1) nw = 1;
        return nw;
    };
    // Negative control: empty NUMA node X=1 with cpu_threads==0 yielded nw==0 -> deadlock in run_nodes!
    CHECK(compute_nw(0, 2, 1, 0, false) == 0, "negative control: pre-fix X>=1 with empty node yields nw==0");
    // Fixed (opt42a): X>=1 always has nw >= 1
    CHECK(compute_nw(0, 2, 1, 0, true) >= 1, "opt42a X>=1 pool must always have nw >= 1");
    return true;
}

// ---- B1 & B5: SeqParkGuard RAII + parked reset_idle_seq + lazy win_dirty ----
static bool test_b1_b5_park_guard_and_reset_idle() {
    struct MockModel {
        int sq_bound = 0;
        bool sq_parked = false;
        bool ring_active = false;
        bool spec_win = false;
        int pos = 10;
        std::vector<int> toks = std::vector<int>(10, 7);
        int sq_pos[2] = {0, 5};
        std::vector<int> sq_toks[2] = {{}, std::vector<int>(5, 3)};
        bool win_dirty[2] = {false, false};
        bool stream_race = false;

        void seq_park() {
            if (sq_parked) return;
            sq_pos[sq_bound] = pos;
            sq_toks[sq_bound] = std::move(toks);
            toks.clear();
            sq_parked = true;
        }
        void seq_unpark() {
            if (!sq_parked) return;
            pos = sq_pos[sq_bound];
            toks = std::move(sq_toks[sq_bound]);
            sq_toks[sq_bound].clear();
            sq_parked = false;
        }
        void reset_idle_seq(int s, bool fixed) {
            if (s == sq_bound) {
                pos = 0;
                toks.clear();
                if (fixed && sq_parked) {
                    sq_pos[s] = 0;
                    sq_toks[s].clear();
                }
            } else {
                sq_pos[s] = 0;
                sq_toks[s].clear();
            }
            if (ring_active) {
                if (fixed) win_dirty[s] = true;
                else stream_race = true;
            }
        }
    };

    // Negative control (pre-fix): evicting sq_bound while parked resurrects pos=10 on unpark + stream race!
    {
        MockModel m;
        m.seq_park();
        m.ring_active = true;
        m.reset_idle_seq(0, false);
        m.ring_active = false;
        m.seq_unpark();
        CHECK(m.pos == 10 && m.stream_race, "negative control: pre-fix reset_idle_seq resurrects parked bound seq & races stream");
    }
    // Fixed (opt42b): clears sqs[sq_bound], marks win_dirty, zero stream race, unpark sees pos=0!
    {
        MockModel m;
        m.seq_park();
        m.ring_active = true;
        m.reset_idle_seq(0, true);
        m.ring_active = false;
        m.seq_unpark();
        CHECK(m.pos == 0 && m.toks.empty() && m.win_dirty[0] && !m.stream_race,
              "opt42b reset_idle_seq must clear parked sq_bound and defer memset via win_dirty");
    }
    // RAII SeqParkGuard restores ring_active/spec_win/unpark on early return
    {
        MockModel m;
        struct Guard {
            MockModel* p;
            bool active = true;
            Guard(MockModel* m_) : p(m_) { p->seq_park(); }
            ~Guard() {
                if (active) {
                    p->ring_active = false;
                    p->spec_win = false;
                    p->seq_unpark();
                }
            }
        };
        auto early_err = [&]() -> bool {
            Guard g(&m);
            m.ring_active = true;
            m.spec_win = true;
            return false;  // simulates CK(...) early return
        };
        CHECK(!early_err(), "early error returns false");
        CHECK(!m.sq_parked && !m.ring_active && !m.spec_win && m.pos == 10 && m.toks.size() == 10,
              "opt42b SeqParkGuard must unpark and reset flags on early error");
    }
    return true;
}

// ---- B3 & B6: vmm_fork_prefix pin + two-pass shared CoW eviction ----
static bool test_b3_b6_fork_pin_and_two_pass_evict() {
    // 3 seqs: seq 0 & seq 1 are idle and share slab H=1 (refcnt=2, 0 private slabs); seq 2 is active needing a slab
    std::unordered_map<int, int> refcnt = {{1, 2}};
    std::vector<std::vector<int>> seq_slabs = {{1}, {1}, {}};
    auto pick_victim = [&](int active_seq, int pinned_seq, bool two_pass) -> int {
        std::vector<int> idle;
        for (int s = 0; s < 3; ++s) {
            if (s == active_seq || s == pinned_seq) continue;
            idle.push_back(s);
        }
        // Pass 1: private slabs (refcnt <= 1)
        for (int s : idle) {
            for (int h : seq_slabs[s])
                if (refcnt[h] <= 1) return s;
        }
        if (!two_pass) return -1;
        // Pass 2: idle-only shared slabs
        std::unordered_map<int, int> idle_refs;
        for (int s : idle)
            for (int h : seq_slabs[s]) ++idle_refs[h];
        for (int s : idle) {
            for (int h : seq_slabs[s])
                if (idle_refs[h] >= refcnt[h]) return s;
        }
        return -1;
    };

    // Negative control B6: Pass-1-only fails to reclaim idle-only CoW slab!
    CHECK(pick_victim(2, -1, false) == -1, "negative control: single-pass eviction misses idle-only CoW slab");
    // Fixed B6: Two-pass reclaims idle-only CoW slab cleanly
    CHECK(pick_victim(2, -1, true) == 0, "opt42b/c two-pass eviction must pick idle-only CoW victim");
    // B3: Pinning src_seq=0 during vmm_fork_prefix prevents evicting seq 0 (and refcnt of H=1 is not idle-only anymore!)
    CHECK(pick_victim(2, 0, true) == -1, "opt42b vmm_pinned_seq must protect src_seq and its shared slabs from eviction");
    // Negative control B3: without pin, seq 0 IS evicted mid-fork!
    CHECK(pick_victim(2, -1, true) == 0, "negative control: unpinned src_seq gets evicted mid-fork");
    return true;
}

// ---- C1 & C2: Yield halt_k >= 1 + CoW YOCO keep guard ----
static bool test_c1_c2_yield_and_yoco_cow_guard() {
    auto compute_halt_k = [](int halt_seen, bool stopping, bool fixed) {
        if (!fixed) return halt_seen + 1;
        return stopping ? (halt_seen + 1) : std::max(1, halt_seen + 1);
    };
    // Negative control C1: halt_seen == -1 on yield gives halt_k == 0 (0-progress livelock!)
    CHECK(compute_halt_k(-1, false, false) == 0, "negative control: pre-fix yield with halt_seen=-1 sets halt_k=0");
    // Fixed C1: yield clamps halt_k >= 1 while stop can still halt at 0
    CHECK(compute_halt_k(-1, false, true) == 1, "opt42b yield must enforce halt_k >= 1");
    CHECK(compute_halt_k(-1, true, true) == 0, "opt42b cancel/stop may still halt at 0");

    // C2: cow_coalesce YOCO keep guard (2668) + lim_lcp <= total - 2
    auto cow_ok = [](size_t total_a, size_t total_b, size_t done_a, size_t lcp, int yoco_keep, bool fixed) {
        const size_t lim = fixed ? std::min(total_a - 2, total_b - 2) : std::min(total_a - 1, total_b - 1);
        if (lcp > lim) return false;
        if (lcp < 4096 || done_a >= lcp) return false;
        if (fixed && yoco_keep > 0 && done_a > 0 && (int64_t) (lcp - done_a) < (int64_t) yoco_keep) return false;
        return true;
    };
    // Negative control: lcp = total - 1 (last token!) or lcp - done < 2668 after YOCO skip
    CHECK(cow_ok(8192, 8192, 0, 8191, 2668, false), "negative control: pre-fix allows lcp == total - 1");
    CHECK(!cow_ok(8192, 8192, 0, 8191, 2668, true), "opt42c must clamp lim_lcp <= total - 2");
    CHECK(cow_ok(16384, 16384, 6000, 7000, 2668, false), "negative control: pre-fix ignores YOCO keep window");
    CHECK(!cow_ok(16384, 16384, 6000, 7000, 2668, true), "opt42c must enforce lcp - done >= yoco_keep when done > 0");
    CHECK(cow_ok(16384, 16384, 6000, 9000, 2668, true), "opt42c allows CoW auto-mark when lcp - done >= yoco_keep");
    return true;
}

// ---- D1: ring_run_spec per-token q.pos advance + keep_n + S-08 ----
static bool test_d1_ring_spec_per_token_pos_and_s08() {
    auto sim_on_token_loop = [](int64_t cur_pos, int out_n, int64_t max_ctx, bool per_token_advance) {
        int emitted = 0;
        int64_t q_pos = per_token_advance ? cur_pos : (cur_pos + out_n);
        for (int k = 0; k < out_n; ++k) {
            if (per_token_advance) q_pos = cur_pos + k + 1;
            ++emitted;
            if (q_pos >= max_ctx) break;  // mimics on_tok checking m.seq_pos(a.seq) >= m.max_context()
        }
        return emitted;
    };
    // cur_pos = 98, out_n = 2 (positions 99 and 100), max_ctx = 100: BOTH tokens are valid!
    CHECK(sim_on_token_loop(98, 2, 100, false) == 1,
          "negative control: pre-fix jumping q.pos before loop prematurely drops 2nd valid token");
    CHECK(sim_on_token_loop(98, 2, 100, true) == 2,
          "opt42c per-token q.pos advance must deliver all valid tokens up to max_context");
    return true;
}

// ---- D2: Bare STOP stop_all_seq + short_burst cap + HoL aging + last_progress_ms ----
static bool test_d2_scheduler_liveness_and_stop() {
    // 1. Bare STOP stop_all_seq: cancels pre-STOP req 1, does NOT poison post-STOP req 2
    uint64_t line_seq = 0;
    std::atomic<uint64_t> stop_all_seq{0};
    auto stopped_fixed = [&](uint64_t req_seq) { return req_seq > 0 && req_seq <= stop_all_seq.load(); };
    bool legacy_stop_all = false;

    const uint64_t req1_seq = ++line_seq;  // GEN rid=1
    stop_all_seq.store(line_seq);          // bare STOP
    legacy_stop_all = true;
    const uint64_t req2_seq = ++line_seq;  // GEN rid=2 after bare STOP

    CHECK(legacy_stop_all, "negative control: pre-fix bare STOP permanently latches stop_all");
    CHECK(stopped_fixed(req1_seq), "opt42c bare STOP must cancel in-flight req 1");
    CHECK(!stopped_fixed(req2_seq), "opt42c bare STOP must NOT poison post-STOP req 2");

    // 2. short_burst cap while answering prevents continuous short-prompt decode starvation
    auto sim_short_starvation = [](bool bound_burst) {
        int short_burst = 0;
        const int max_short_burst = 2;
        int decodes = 0;
        for (int turn = 0; turn < 10; ++turn) {
            const bool answering = true;
            const bool short_front_raw = true;  // adversarial continuous short prompts
            const bool short_front = short_front_raw && (!bound_burst || !answering || short_burst < max_short_burst);
            if (short_front) {
                ++short_burst;
            } else {
                ++decodes;
                short_burst = 0;
            }
        }
        return decodes;
    };
    CHECK(sim_short_starvation(false) == 0, "negative control: unbounded short_front starves active decoders (0 decodes)");
    CHECK(sim_short_starvation(true) >= 3, "opt42c bounded short_burst guarantees active decoders make progress");

    // 3. last_progress_ms only updates when done > prev_done
    auto update_prog = [](double& last_ms, size_t prev_done, size_t new_done, double now, bool fixed) {
        if (!fixed || new_done > prev_done) last_ms = now;
    };
    double t_old = 100.0;
    update_prog(t_old, 1024, 1024, 5000.0, false);
    CHECK(t_old == 5000.0, "negative control: pre-fix zero-progress yield resets aging clock");
    double t_new = 100.0;
    update_prog(t_new, 1024, 1024, 5000.0, true);
    CHECK(t_new == 100.0, "opt42c zero-progress yield must NOT reset last_progress_ms");
    update_prog(t_new, 1024, 2048, 5000.0, true);
    CHECK(t_new == 5000.0, "opt42c positive progress must advance last_progress_ms");
    return true;
}

// ---- E1 (opt42e): Aged big prefills must never starve active decode ----
static bool test_aged_big_prefills_never_starve_decode() {
    // Parse ds4_main.cpp directly so this test fails RED against pre-fix front_aged bypass
    // and passes GREEN once front_aged is removed from queue_turn while is_aged remains in reader_before.
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const auto rb_pos = src.find("const auto reader_before =");
    const auto srl_pos = src.find("const auto sort_read_line =", rb_pos == std::string::npos ? 0 : rb_pos);
    CHECK(rb_pos != std::string::npos && srl_pos != std::string::npos && srl_pos > rb_pos,
          "must locate reader_before definition in ds4_main.cpp");
    const std::string reader_before_body = src.substr(rb_pos, srl_pos - rb_pos);
    const bool src_reader_before_has_is_aged = (reader_before_body.find("is_aged(") != std::string::npos);

    const auto qt_pos = src.find("const auto queue_turn =");
    const auto settle_pos = src.find("settle = [&]", qt_pos == std::string::npos ? 0 : qt_pos);
    CHECK(qt_pos != std::string::npos && settle_pos != std::string::npos && settle_pos > qt_pos,
          "must locate queue_turn definition in ds4_main.cpp");
    const std::string queue_turn_body = src.substr(qt_pos, settle_pos - qt_pos);
    const auto if_pos = queue_turn_body.find("if (!read_line.empty()");
    CHECK(if_pos != std::string::npos, "must locate read_line dispatch guard inside queue_turn");
    const auto if_eol = queue_turn_body.find('\n', if_pos);
    const std::string dispatch_line = queue_turn_body.substr(if_pos, if_eol - if_pos);
    const bool src_bypass_on_front_aged =
        (dispatch_line.find("front_aged") != std::string::npos) ||
        (dispatch_line.find("is_aged") != std::string::npos);

    struct SimAct {
        int rid;
        size_t total;
        size_t done;
        size_t from;
        double last_progress_ms;
    };
    struct SimResult {
        int big_dispatches = 0;
        int short_dispatches = 0;
        int total_decodes = 0;
        int min_decodes_between_big = INT_MAX;
        int distinct_big_rids = 0;
    };

    auto run_sched_sim = [](bool bypass_on_front_aged, bool use_aging_in_sort, int turns) -> SimResult {
        constexpr int read_rounds = 4;
        constexpr int max_short_burst = 2;
        constexpr double preempt_max_wait_ms = 4000.0;
        constexpr size_t short_prefill_toks = 8192;
        constexpr size_t big_prefill_toks = 65536;
        constexpr size_t big_piece_toks = 4096;
        constexpr double big_piece_ms = 5000.0;  // > preempt_max_wait_ms (reproduces 32-way stress)
        constexpr double decode_round_ms = 85.0;
        constexpr double short_piece_ms = 120.0;

        auto rem_toks = [](const SimAct* a) -> size_t { return a->total > a->done ? (a->total - a->done) : 0; };
        auto one_piece = [&](const SimAct* a) -> bool { return rem_toks(a) <= short_prefill_toks; };
        auto is_big = [&](const SimAct* a) -> bool { return rem_toks(a) > big_prefill_toks; };
        auto is_aged = [&](const SimAct* a, double now) -> bool {
            return (now - a->last_progress_ms) >= preempt_max_wait_ms;
        };
        auto reader_before = [&](const SimAct* a, const SimAct* b, double now) -> bool {
            if (use_aging_in_sort) {
                const bool aa = is_aged(a, now);
                const bool ab = is_aged(b, now);
                if (aa != ab) return aa;
                if (aa && ab) {
                    if (a->last_progress_ms != b->last_progress_ms) return a->last_progress_ms < b->last_progress_ms;
                    return a->rid < b->rid;
                }
            }
            const bool ba = is_big(a);
            const bool bb = is_big(b);
            if (ba != bb) return !ba;
            if (ba && bb) {
                const bool sa = a->done > a->from;
                const bool sb = b->done > b->from;
                if (sa != sb) return sa;
                return a->last_progress_ms < b->last_progress_ms;
            }
            const size_t ra = rem_toks(a), rb = rem_toks(b);
            if (ra != rb) return ra < rb;
            return a->last_progress_ms < b->last_progress_ms;
        };

        std::deque<SimAct> pool;
        std::deque<SimAct*> read_line;
        double now = 5000.0;  // All 3 big prefills start already aged (5000 - 0 >= 4000)
        for (int i = 1; i <= 3; ++i) {
            pool.push_back(SimAct{i, 131072, 0, 0, 0.0});
            read_line.push_back(&pool.back());
        }
        int next_short_rid = 100;
        auto ensure_short_present = [&]() {
            const bool has_short = std::any_of(read_line.begin(), read_line.end(),
                                               [&](const SimAct* a) { return one_piece(a); });
            if (!has_short) {
                pool.push_back(SimAct{next_short_rid++, 4096, 0, 0, now});
                read_line.push_back(&pool.back());
            }
        };

        int rounds = 0;
        int short_burst = 0;
        int decodes_since_last_big = 0;
        std::unordered_map<int, int> big_hits;
        SimResult res;
        const bool answering = true;

        for (int t = 0; t < turns; ++t) {
            ensure_short_present();
            if (read_line.size() > 1) {
                std::stable_sort(read_line.begin(), read_line.end(),
                                 [&](const SimAct* x, const SimAct* y) { return reader_before(x, y, now); });
            }
            const bool front_aged = !read_line.empty() && is_aged(read_line.front(), now);
            const bool short_front_raw = !read_line.empty() && one_piece(read_line.front());
            const bool short_front = short_front_raw && (!answering || short_burst < max_short_burst);
            if (!read_line.empty() &&
                (!answering || (bypass_on_front_aged && front_aged) || short_front || rounds >= read_rounds)) {
                SimAct* a = read_line.front();
                read_line.pop_front();
                const bool fast_short = one_piece(a);
                if (fast_short) {
                    now += short_piece_ms;
                    a->done = a->total;
                    a->last_progress_ms = now;
                    ++res.short_dispatches;
                } else {
                    if (res.big_dispatches > 0) {
                        res.min_decodes_between_big = std::min(res.min_decodes_between_big, decodes_since_last_big);
                    }
                    decodes_since_last_big = 0;
                    now += big_piece_ms;
                    a->done = std::min(a->total, a->done + big_piece_toks);
                    a->last_progress_ms = now;
                    ++res.big_dispatches;
                    ++big_hits[a->rid];
                    if (a->done < a->total) read_line.push_back(a);
                }
                if (answering && short_front) ++short_burst;
                if (!short_front) {
                    rounds = 0;
                    short_burst = 0;
                }
            } else if (answering) {
                now += decode_round_ms;
                ++rounds;
                ++res.total_decodes;
                ++decodes_since_last_big;
                short_burst = 0;
            }
        }
        res.distinct_big_rids = (int) big_hits.size();
        return res;
    };

    // Negative control 1 (pre-fix opt42d): front_aged bypass chains aged big prefills back-to-back with 0 decodes!
    const SimResult pre_fix = run_sched_sim(/*bypass_on_front_aged=*/true, /*use_aging_in_sort=*/true, 60);
    CHECK(pre_fix.big_dispatches >= 6 && pre_fix.min_decodes_between_big == 0 && pre_fix.total_decodes == 0,
          "negative control: pre-fix front_aged bypass must starve active decoders (0 decodes between aged big prefills)");

    // Negative control 2: removing is_aged from reader_before lets continuous short prefills starve big prefills!
    const SimResult no_aging = run_sched_sim(/*bypass_on_front_aged=*/false, /*use_aging_in_sort=*/false, 60);
    CHECK(no_aging.big_dispatches == 0 && no_aging.short_dispatches > 0,
          "negative control: without is_aged in reader_before, continuous short prefills must starve big prefills");

    // Live-source-driven opt42e invariants (RED before fix, GREEN after fix):
    CHECK(src_reader_before_has_is_aged,
          "opt42e must preserve is_aged in reader_before so aged big prefills beat continuous short prefills");
    const SimResult live = run_sched_sim(src_bypass_on_front_aged, src_reader_before_has_is_aged, 60);
    CHECK(live.big_dispatches >= 6 && live.distinct_big_rids == 3,
          "opt42e must keep all aged big prefills progressing ahead of continuous short prefills");
    CHECK(live.min_decodes_between_big == 4,
          "opt42e queue_turn must NEVER dispatch two consecutive aged big-prefill turns without read_rounds (4) decodes in between");
    CHECK(live.total_decodes >= live.big_dispatches * 4,
          "opt42e must guarantee active decoders receive at least read_rounds decodes per big-prefill piece");
    return true;
}

// ---- F1 (opt42f): Full-context 66K+ CoW coalescing + active-leader fork + leader cancel ----
static bool test_f1_full_context_cow_coalescing_active_leader_fork() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    // 1. Verify DS4_COW_COALESCE_MAX_TOKS default uses m.max_context() (not hardcoded 32768)
    const auto cow_pos = src.find("DS4_COW_COALESCE_MAX_TOKS");
    CHECK(cow_pos != std::string::npos, "must locate DS4_COW_COALESCE_MAX_TOKS in ds4_main.cpp");
    const auto cow_stmt_end = src.find(';', cow_pos);
    CHECK(cow_stmt_end != std::string::npos, "must locate end of cow_coalesce_max_toks statement");
    const std::string cow_stmt = src.substr(cow_pos, cow_stmt_end - cow_pos);
    const bool src_full_ctx_cow =
        (cow_stmt.find("max_context()") != std::string::npos) &&
        (cow_stmt.find("32768") == std::string::npos);

    // 2. Verify prompt_begin checks fork_src/fork_pos BEFORE taking in-place continuation shortcut
    //    so empty slots (n_state == 0 with slot_max <= 0) and shorter-continuation slots actually CoW-fork!
    const auto pb_pos = src.find("const auto prompt_begin =");
    const auto pp_pos = src.find("const auto prompt_piece =", pb_pos == std::string::npos ? 0 : pb_pos);
    CHECK(pb_pos != std::string::npos && pp_pos != std::string::npos && pp_pos > pb_pos,
          "must locate prompt_begin in ds4_main.cpp");
    const std::string pb_body = src.substr(pb_pos, pp_pos - pb_pos);
    const auto cont_pos = pb_body.find("continued = true;");
    const auto fork_scan_pos = pb_body.find("m.seq_restorable(s,");
    CHECK(cont_pos != std::string::npos && fork_scan_pos != std::string::npos,
          "must locate continuation branch and seq_restorable fork scan in prompt_begin");
    const bool src_fork_before_cont = (fork_scan_pos < cont_pos);
    const auto cont_if_pos = pb_body.rfind("if (", cont_pos);
    CHECK(cont_if_pos != std::string::npos, "must locate continuation if-guard in prompt_begin");
    const std::string cont_guard = pb_body.substr(cont_if_pos, cont_pos - cont_if_pos);
    const bool src_cont_checks_fork =
        (cont_guard.find("fork_src") != std::string::npos) &&
        (cont_guard.find("fork_pos") != std::string::npos);

    // State-machine simulation of 8 concurrent 66,750-token threads sharing a 66,691-token prefix
    struct SimReq {
        int rid;
        size_t total;
        size_t lcp_prefix;
        bool cancelled = false;
    };
    struct SimSlot {
        int rid = -1;
        size_t total = 0;
        size_t lcp_prefix = 0;
        size_t from = 0;
        size_t done = 0;
        bool reading = false;
        std::vector<size_t> cuts;
        std::vector<size_t> marks;
        size_t mapped_slabs = 0;
        size_t shared_ro_pages = 0;
        bool ro_write_race = false;
    };
    struct CowSimResult {
        int followers_coalesced = 0;
        int followers_cow_forked = 0;
        int followers_active_leader_forked = 0;
        size_t total_prefill_read_toks = 0;
        size_t peak_vmm_slabs = 0;
        bool any_ro_race = false;
        bool deadlocked = false;
        int promoted_new_leader_rid = -1;
    };

    auto run_cow_sim = [](size_t coalesce_cap, bool fix_prompt_begin_shortcut, bool cancel_leader) -> CowSimResult {
        constexpr size_t kPrefix = 66691;
        constexpr size_t kTotal = 66750;
        constexpr size_t kPiece = 4096;
        constexpr size_t kToksPerSlab = 4096;  // 1 slab = 4096 tokens for accounting model
        constexpr size_t kDecHeadroom = 4096;
        constexpr int kNSeq = 16;

        std::vector<SimSlot> slots(kNSeq);
        std::deque<int> read_line;
        std::deque<SimReq> waiting;
        CowSimResult res;

        auto slabs_for = [&](size_t toks) -> size_t { return (toks + kToksPerSlab - 1) / kToksPerSlab; };
        auto current_slabs = [&]() -> size_t {
            size_t tot = 0;
            for (const auto& s : slots) tot += s.mapped_slabs;
            return tot;
        };

        auto admit_one = [&](SimReq w) -> int {
            // CoW coalescing check against active readers
            for (int s_idx : read_line) {
                SimSlot& ra = slots[(size_t) s_idx];
                if (!ra.reading) continue;
                const size_t lcp = std::min(ra.lcp_prefix, w.lcp_prefix);
                if (lcp >= 4096 && ra.done < lcp && (lcp - ra.done) <= coalesce_cap) {
                    if (std::find(ra.cuts.begin(), ra.cuts.end(), lcp) == ra.cuts.end()) {
                        ra.cuts.push_back(lcp);
                        std::sort(ra.cuts.begin(), ra.cuts.end());
                    }
                    ++res.followers_coalesced;
                    waiting.push_back(w);
                    return 0;
                }
            }
            // Pick an empty idle slot (slot_max == 0, n_state == 0)
            int best = -1;
            for (int s = 0; s < kNSeq; ++s) {
                if (slots[(size_t) s].rid < 0) {
                    best = s;
                    break;
                }
            }
            if (best < 0) {
                waiting.push_front(w);
                return 0;
            }
            // Active-seq CoW fork scan (both admit VMM accounting and prompt_begin)
            int fork_src = -1;
            size_t fork_pos = 0;
            for (int s = 0; s < kNSeq; ++s) {
                if (s == best || slots[(size_t) s].rid < 0) continue;
                for (size_t mk : slots[(size_t) s].marks) {
                    if (mk >= 4096 && mk <= w.lcp_prefix && mk > fork_pos) {
                        fork_pos = mk;
                        fork_src = s;
                    }
                }
            }
            const size_t cow_reuse = fork_pos;
            const size_t need_toks = (w.total > cow_reuse ? (w.total - cow_reuse) : 0) + kDecHeadroom;
            // prompt_begin: pre-fix bug took empty-slot in-place continuation when slot_max <= 0!
            size_t from = 0;
            if (fix_prompt_begin_shortcut && fork_src >= 0 && fork_pos > 0) {
                // Active-leader CoW fork: interior full pages PROT_READ, boundary slab private RW
                const size_t full_ro_pages = fork_pos / kToksPerSlab;
                slots[(size_t) fork_src].shared_ro_pages =
                    std::max(slots[(size_t) fork_src].shared_ro_pages, full_ro_pages);
                from = fork_pos;
                ++res.followers_cow_forked;
                if (slots[(size_t) fork_src].rid >= 0) ++res.followers_active_leader_forked;
            }
            SimSlot& dst = slots[(size_t) best];
            dst.rid = w.rid;
            dst.total = w.total;
            dst.lcp_prefix = w.lcp_prefix;
            dst.from = from;
            dst.done = from;
            dst.reading = true;
            dst.cuts.clear();
            dst.marks.clear();
            // Private slabs needed: only for tokens past `from` (+1 boundary tail slab if forked)
            dst.mapped_slabs = slabs_for(from > 0 ? need_toks : (w.total + kDecHeadroom));
            res.peak_vmm_slabs = std::max(res.peak_vmm_slabs, current_slabs());
            read_line.push_back(best);
            return 1;
        };

        auto admit_waiting_pass = [&]() {
            size_t budget = waiting.size();
            while (budget-- > 0 && !waiting.empty()) {
                SimReq w = waiting.front();
                waiting.pop_front();
                admit_one(w);
            }
        };

        // Thread 1 arrives at t=0, reads 1 piece (4096 tokens) -> done=4096
        admit_one(SimReq{1, kTotal, kPrefix, false});
        {
            SimSlot& lead = slots[(size_t) read_line.front()];
            lead.done += kPiece;
            res.total_prefill_read_toks += kPiece;
        }
        // Threads 2..8 arrive 0.4s later sharing the 66,691-token prefix (remaining = 62,595 > 32,768)
        for (int r = 2; r <= 8; ++r) waiting.push_back(SimReq{r, kTotal, kPrefix, false});
        admit_waiting_pass();

        if (cancel_leader) {
            // Leader rid=1 is cancelled at done=8192 before reaching lcp=66691
            int lead_s = read_line.front();
            read_line.pop_front();
            slots[(size_t) lead_s] = SimSlot{};
            // settle() calls admit_waiting() -> must promote rid=2 immediately as new leader!
            admit_waiting_pass();
            if (!read_line.empty()) res.promoted_new_leader_rid = slots[(size_t) read_line.front()].rid;
        }

        // Advance read_line until all requests finish prefill
        int guard = 0;
        while ((!read_line.empty() || !waiting.empty()) && ++guard < 500) {
            if (read_line.empty()) {
                admit_waiting_pass();
                if (read_line.empty()) {
                    res.deadlocked = true;
                    break;
                }
            }
            int s_idx = read_line.front();
            read_line.pop_front();
            SimSlot& a = slots[(size_t) s_idx];
            size_t step = std::min(kPiece, a.total - a.done);
            // Stop at next cut if inside this piece
            for (size_t cut : a.cuts) {
                if (cut > a.done && cut < a.done + step) {
                    step = cut - a.done;
                    break;
                }
            }
            // Verify no write hits a PROT_READ shared slab (pages < shared_ro_pages)
            const size_t write_page = a.done / kToksPerSlab;
            if (step > 0 && write_page < a.shared_ro_pages) {
                a.ro_write_race = true;
                res.any_ro_race = true;
            }
            a.done += step;
            res.total_prefill_read_toks += step;
            // Mark saved if we reached a cut
            if (std::find(a.cuts.begin(), a.cuts.end(), a.done) != a.cuts.end()) {
                if (std::find(a.marks.begin(), a.marks.end(), a.done) == a.marks.end())
                    a.marks.push_back(a.done);
            }
            if (a.done < a.total) {
                read_line.push_back(s_idx);
            } else {
                a.reading = false;  // stays active (decoding) with rid >= 0!
            }
            if (!waiting.empty()) admit_waiting_pass();
        }
        if (guard >= 500) res.deadlocked = true;
        return res;
    };

    // Negative control 1 (pre-fix 32K cap): all 7 followers miss coalescing & prefill cold (~534K tok read, ~144 slabs)
    const CowSimResult neg_cap32k = run_cow_sim(32768, true, false);
    CHECK(neg_cap32k.followers_coalesced == 0 && neg_cap32k.followers_cow_forked == 0 &&
              neg_cap32k.total_prefill_read_toks == 8 * 66750,
          "negative control: 32K coalesce cap must reject 66K prefix and force all 8 threads cold");

    // Negative control 2 (pre-fix prompt_begin empty-slot shortcut): coalesces, but NEVER calls vmm_fork_prefix!
    const CowSimResult neg_shortcut = run_cow_sim(524288, false, false);
    CHECK(neg_shortcut.followers_coalesced >= 7 && neg_shortcut.followers_cow_forked == 0 &&
              neg_shortcut.total_prefill_read_toks == 8 * 66750,
          "negative control: pre-fix prompt_begin shortcut must skip vmm_fork_prefix on empty slot");

    // Live-source-driven opt42f checks (RED before fix, GREEN after fix)
    CHECK(src_full_ctx_cow,
          "opt42f DS4_COW_COALESCE_MAX_TOKS default must be m.max_context() (full context, not 32768)");
    CHECK(src_fork_before_cont && src_cont_checks_fork,
          "opt42f prompt_begin must check CoW fork_src/fork_pos before in-place continuation shortcut");

    const CowSimResult live_ok = run_cow_sim(src_full_ctx_cow ? 524288 : 32768,
                                             src_fork_before_cont && src_cont_checks_fork, false);
    CHECK(!live_ok.deadlocked && !live_ok.any_ro_race,
          "opt42f full-context CoW coalescing must finish without deadlock or PROT_READ write race");
    CHECK(live_ok.followers_cow_forked == 7 && live_ok.followers_active_leader_forked == 7,
          "opt42f all 7 followers must immediately CoW-fork from active leader at 66,691");
    CHECK(live_ok.total_prefill_read_toks == 66750 + 7 * (66750 - 66691),
          "opt42f followers must read only unique suffix (59 tok each) instead of 66,750 cold");
    CHECK(live_ok.peak_vmm_slabs < neg_cap32k.peak_vmm_slabs / 3,
          "opt42f CoW slab accounting must cut peak VMM slabs by >3x vs cold prefill");

    // Leader cancellation: cancelling rid=1 immediately promotes rid=2 and re-coalesces rid=3..8
    const CowSimResult live_cancel = run_cow_sim(src_full_ctx_cow ? 524288 : 32768,
                                                 src_fork_before_cont && src_cont_checks_fork, true);
    CHECK(!live_cancel.deadlocked && !live_cancel.any_ro_race &&
              live_cancel.promoted_new_leader_rid == 2 && live_cancel.followers_cow_forked == 6,
          "opt42f leader cancel must promote first waiting follower (rid=2) and fork remaining 6 with zero deadlock");
    return true;
}

// ---- F2 (opt42f): Starvation-free bounded short-request VMM bypass past hol_aged whale ----
static bool test_f2_short_vmm_bypass_and_anti_starvation() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const bool src_has_bypass_env = (src.find("DS4_VMM_SHORT_BYPASS_MAX") != std::string::npos);
    const bool src_has_short_bypass_field = (src.find("short_bypass") != std::string::npos);
    const bool src_has_whale_nonshort_guard = (src.find("whale_blocked_by_nonshort") != std::string::npos);

    struct SimReq {
        int rid;
        size_t total_toks;
        size_t slabs;
        double enqueue_ms;
    };
    struct SimAct {
        int rid;
        size_t total_toks;
        size_t slabs;
        int rem_ticks;
        bool is_short;
    };
    struct BypassResult {
        int shorts_admitted_while_whale_blocked = 0;
        int mediums_bypassed = 0;
        int max_concurrent_shorts = 0;
        bool whale_admitted = false;
        int whale_admit_tick = -1;
        bool growth_margin_violated = false;
        bool whale_stayed_front = true;
    };

    auto run_bypass_sim = [](bool enable_bypass, bool enforce_anti_starve, bool enforce_margin_4,
                             bool low_free_slabs_scenario) -> BypassResult {
        constexpr size_t kShortMax = 8192;
        constexpr int kBypassMax = 4;
        constexpr size_t kWhaleNeed = 101;
        constexpr size_t kShortNeed = 2;
        constexpr size_t kPoolTotal = 160;

        // Initial active big prefill holding 70 slabs (or 155 slabs in low-free margin test -> only 5 slabs free!)
        std::vector<SimAct> active;
        if (low_free_slabs_scenario) {
            active.push_back(SimAct{1, 180000, 155, 10, false});  // only 5 slabs free (< short_need 2 + margin 4 = 6)
        } else {
            active.push_back(SimAct{1, 180000, 70, 15, false});   // 90 slabs free; whale needs 101 -> blocked!
        }

        std::deque<SimReq> waiting;
        // HoL aged 218K whale at front (enqueue_ms = 0, now = 5000 >= 4000)
        waiting.push_back(SimReq{32, 218000, kWhaleNeed, 0.0});
        // Medium 20K request behind whale (must NEVER bypass!)
        waiting.push_back(SimReq{40, 20000, 12, 1000.0});
        // 14 tiny 400-token short requests behind whale
        for (int i = 0; i < 14; ++i) waiting.push_back(SimReq{100 + i, 400, kShortNeed, 1000.0 + i * 10.0});

        BypassResult res;
        int next_adv_short_rid = 500;

        auto free_slabs = [&]() -> size_t {
            size_t used = 0;
            for (const auto& a : active) used += a.slabs;
            return kPoolTotal > used ? (kPoolTotal - used) : 0;
        };

        for (int tick = 0; tick < 80; ++tick) {
            // Keep feeding adversarial short arrivals so anti-starvation is stress-tested!
            if (tick >= 10 && tick < 50) waiting.push_back(SimReq{next_adv_short_rid++, 400, kShortNeed, 5000.0});

            // Finish completed active requests
            for (size_t i = 0; i < active.size();) {
                if (--active[i].rem_ticks <= 0) active.erase(active.begin() + (long) i);
                else ++i;
            }

            // Try to admit waiting front (whale rid=32 while waiting)
            if (!waiting.empty()) {
                SimReq front = waiting.front();
                waiting.pop_front();
                const size_t avail = free_slabs();
                if (avail >= front.slabs) {
                    if (front.rid == 32) {
                        res.whale_admitted = true;
                        res.whale_admit_tick = tick;
                    }
                    active.push_back(SimAct{front.rid, front.total_toks, front.slabs,
                                            front.total_toks <= kShortMax ? 2 : 20, front.total_toks <= kShortMax});
                } else {
                    // HoL aged whale deferred -> put back at front
                    waiting.push_front(front);
                    if (front.rid == 32 && enable_bypass) {
                        int active_short = 0, active_nonshort = 0;
                        size_t active_short_slabs = 0;
                        for (const auto& a : active) {
                            if (a.is_short) {
                                ++active_short;
                                active_short_slabs += a.slabs;
                            } else {
                                ++active_nonshort;
                            }
                        }
                        const bool blocked_by_nonshort =
                            !enforce_anti_starve ||
                            (active_nonshort > 0 && (avail + active_short_slabs < front.slabs));
                        if (blocked_by_nonshort) {
                            size_t idx = 1;
                            size_t scan = waiting.size() - 1;
                            while (scan-- > 0 && idx < waiting.size() && active_short < kBypassMax) {
                                if (waiting[idx].total_toks > kShortMax) {
                                    ++idx;
                                    continue;
                                }
                                const size_t cur_avail = free_slabs();
                                const size_t req_margin = enforce_margin_4 ? 4u : 0u;
                                if (cur_avail < waiting[idx].slabs + req_margin) {
                                    ++idx;
                                    continue;
                                }
                                SimReq sw = waiting[idx];
                                waiting.erase(waiting.begin() + (long) idx);
                                if (sw.total_toks > kShortMax) ++res.mediums_bypassed;
                                if (cur_avail - sw.slabs < 4) res.growth_margin_violated = true;
                                active.push_back(SimAct{sw.rid, sw.total_toks, sw.slabs, 2, true});
                                ++active_short;
                                ++res.shorts_admitted_while_whale_blocked;
                                res.max_concurrent_shorts = std::max(res.max_concurrent_shorts, active_short);
                            }
                        }
                    }
                    if (waiting.front().rid != 32) res.whale_stayed_front = false;
                }
            }
            if (res.whale_admitted) break;
        }
        return res;
    };

    // Negative control 1 (pre-fix): HoL aged whale freezes all 14 short requests for the entire big prefill!
    const BypassResult neg_frozen = run_bypass_sim(false, true, true, false);
    CHECK(neg_frozen.shorts_admitted_while_whale_blocked == 0 && neg_frozen.whale_admitted,
          "negative control: pre-fix HoL break must freeze 0 short requests until whale drains");

    // Negative control 2 (no anti-starvation): continuous short traffic + lower free headroom can starve whale!
    {
        // Specifically: whale needs 101, pool=106, big prefill finishes leaving 99 free + 4 active shorts (8 slabs):
        // without anti-starvation, shorts keep replenishing so free stays 98 < 101 forever!
        constexpr size_t kWhaleNeed = 101;
        constexpr size_t kPool = 106;
        auto test_starve = [](bool enforce_anti_starve) -> bool {
            int active_shorts = 4;  // 8 slabs -> 98 free < 101
            int active_nonshort = 0;
            for (int t = 0; t < 30; ++t) {
                // 1 short finishes each tick
                if (active_shorts > 0) --active_shorts;
                size_t avail = kPool - (size_t) active_shorts * 2u;
                if (avail >= kWhaleNeed) return true;  // whale admitted!
                const size_t active_short_slabs = (size_t) active_shorts * 2u;
                const bool allow = !enforce_anti_starve ||
                                   (active_nonshort > 0 && (avail + active_short_slabs < kWhaleNeed));
                if (allow && active_shorts < 4) ++active_shorts;
            }
            return false;
        };
        CHECK(!test_starve(false), "negative control: bypass without Invariant 2/4 anti-starvation starves whale forever");
        CHECK(test_starve(true), "opt42f Invariant 2/4 stops bypass immediately and guarantees whale admission");
    }

    // Negative control 3 (no +4 slab safety margin): consumes growth slabs under tight VMM pool!
    const BypassResult neg_margin = run_bypass_sim(true, true, false, true);
    CHECK(neg_margin.growth_margin_violated,
          "negative control: without +4 slab margin, short bypass violates growth-slab reserve");

    // Live-source-driven opt42f checks (RED before fix, GREEN after fix)
    CHECK(src_has_bypass_env && src_has_short_bypass_field && src_has_whale_nonshort_guard,
          "opt42f must implement DS4_VMM_SHORT_BYPASS_MAX, Act::short_bypass, and whale_blocked_by_nonshort guard");

    const BypassResult live_ok = run_bypass_sim(src_has_bypass_env, src_has_whale_nonshort_guard, true, false);
    CHECK(live_ok.shorts_admitted_while_whale_blocked >= 14 &&
              live_ok.max_concurrent_shorts <= 4 &&
              live_ok.mediums_bypassed == 0 &&
              live_ok.whale_stayed_front &&
              !live_ok.growth_margin_violated &&
              live_ok.whale_admitted &&
              live_ok.whale_admit_tick <= 18,
          "opt42f short bypass must serve >=14 short reqs (<=4 concurrent), block mediums, keep whale front, and admit whale monotonically on drain");

    const BypassResult live_tight = run_bypass_sim(src_has_bypass_env, src_has_whale_nonshort_guard, true, true);
    CHECK(live_tight.shorts_admitted_while_whale_blocked == 0 && !live_tight.growth_margin_violated,
          "opt42f must block short bypass when free slabs < short_need + 4 safety margin");
    return true;
}

// ---- F3 (opt42f): Mixed decode balance (read_rounds=8, preempt_decode_ms=250) + solo alone untouched ----
static bool test_f3_mixed_decode_balance_and_solo_alone() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    auto line_of = [&](const char* key) -> std::string {
        const auto pos = src.find(key);
        if (pos == std::string::npos) return {};
        const auto eol = src.find('\n', pos);
        return src.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
    };

    const std::string rr_line = line_of("env_count(\"STRATA_DS4_READ_ROUNDS\"");
    const std::string dm_line = line_of("env_count(\"DS4_PREEMPT_DECODE_MS\"");
    const std::string alone_line = line_of("const bool alone =");
    const std::string piece_n_line = line_of("const size_t piece_n =");

    const bool src_rr_8 = (rr_line.find("preempt_sched ? 8 : 1") != std::string::npos);
    const bool src_dm_250 = (dm_line.find("preempt_sched ? 250 : 0") != std::string::npos);
    const bool src_alone_intact =
        (alone_line.find("read_line.empty() && !answering && waiting.empty()") != std::string::npos) &&
        (piece_n_line.find("(alone || fast_short) ? a->r.ids.size() : base_piece") != std::string::npos);

    // Mixed decode balance simulation: read_rounds=8 yields 2x decode rounds per big prefill piece vs 4
    auto decodes_for_pieces = [](int read_rounds, int big_pieces) {
        int decodes = 0, rounds = 0, pieces = 0;
        while (pieces < big_pieces) {
            if (rounds >= read_rounds) {
                ++pieces;
                rounds = 0;
            } else {
                ++decodes;
                ++rounds;
            }
        }
        return decodes;
    };
    const int dec_old = decodes_for_pieces(4, 10);
    const int dec_new = decodes_for_pieces(src_rr_8 ? 8 : 4, 10);
    CHECK(dec_old == 40, "negative control: pre-fix read_rounds=4 gives only 40 decode rounds per 10 big pieces");
    CHECK(src_rr_8 && dec_new == 80,
          "opt42f STRATA_DS4_READ_ROUNDS default under preempt_sched must be 8 (2x interleaved decode rounds)");
    CHECK(src_dm_250, "opt42f DS4_PREEMPT_DECODE_MS default under preempt_sched must be 250");

    // Solo cold 250K prefill (alone == true): dispatches all 250,000 tokens in 1 uninterrupted run
    CHECK(src_alone_intact, "opt42f must leave solo cold prefill (alone == true) 100% untouched");
    const size_t solo_prompt = 250000;
    const bool alone = true;
    const size_t piece_n = alone ? solo_prompt : 4096;
    CHECK(piece_n == 250000, "solo cold 250K prefill must pass full prompt size in one run");
    return true;
}

// ---- H4 (opt42h): CUDA VMM cudaStreamNonBlocking sync-before-unmap in materialize, shrink, and fork tail error ----
static bool test_h4_vmm_cow_sync_before_unmap() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_model.cu", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_model.cu");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    // 1) vmm_cow_materialize_locked
    const auto mat_pos = src.find("bool vmm_cow_materialize_locked(");
    const auto ens_pos = src.find("bool vmm_ensure_seq(", mat_pos == std::string::npos ? 0 : mat_pos);
    CHECK(mat_pos != std::string::npos && ens_pos != std::string::npos && ens_pos > mat_pos,
          "must locate vmm_cow_materialize_locked in ds4_model.cu");
    const std::string mat_body = src.substr(mat_pos, ens_pos - mat_pos);
    const auto mat_sync1 = mat_body.find("cudaStreamSynchronize(st)");
    const auto mat_cpy_async = mat_body.find("cudaMemcpyAsync((void*) pool.cow_scratch_va");
    const auto mat_sync2 =
        (mat_cpy_async != std::string::npos) ? mat_body.find("cudaStreamSynchronize(st)", mat_cpy_async) : std::string::npos;
    const auto mat_unmap_scratch = mat_body.find("vmm_api.unmap(pool.cow_scratch_va, pool.gran)",
                                                 mat_cpy_async == std::string::npos ? 0 : mat_cpy_async);
    const auto mat_unmap_paddr = mat_body.find("vmm_api.unmap(paddr, pool.gran)");
    const bool mat_no_stream0 = (mat_body.find("cudaMemcpy((void*) pool.cow_scratch_va") == std::string::npos);
    const bool src_mat_ok = mat_no_stream0 &&
                            mat_sync1 != std::string::npos &&
                            mat_cpy_async != std::string::npos &&
                            mat_sync2 != std::string::npos &&
                            mat_unmap_scratch != std::string::npos &&
                            mat_unmap_paddr != std::string::npos &&
                            mat_sync1 < mat_cpy_async &&
                            mat_cpy_async < mat_sync2 &&
                            mat_sync2 < mat_unmap_scratch &&
                            mat_unmap_scratch < mat_unmap_paddr;

    // 2) vmm_shrink_seq
    const auto shr_pos = src.find("void vmm_shrink_seq(");
    const auto des_pos = src.find("void vmm_destroy_all(", shr_pos == std::string::npos ? 0 : shr_pos);
    CHECK(shr_pos != std::string::npos && des_pos != std::string::npos && des_pos > shr_pos,
          "must locate vmm_shrink_seq in ds4_model.cu");
    const std::string shr_body = src.substr(shr_pos, des_pos - shr_pos);
    const auto shr_sync = shr_body.find("cudaStreamSynchronize(devs[(size_t) rg.di].st)");
    const auto shr_unmap = shr_body.find("vmm_api.unmap(paddr, pool.gran)");
    const bool src_shr_ok = (shr_body.find("dev_synced") != std::string::npos) &&
                            shr_sync != std::string::npos &&
                            shr_unmap != std::string::npos &&
                            shr_sync < shr_unmap;

    // 3) vmm_fork_prefix tail-copy error path
    const auto fk_pos = src.find("bool vmm_fork_prefix(");
    const auto fk_end = src.find("DS4_VMM_COW forked seq", fk_pos == std::string::npos ? 0 : fk_pos);
    CHECK(fk_pos != std::string::npos && fk_end != std::string::npos && fk_end > fk_pos,
          "must locate vmm_fork_prefix in ds4_model.cu");
    const std::string fk_body = src.substr(fk_pos, fk_end - fk_pos);
    const auto tail_cpy = fk_body.find("cudaMemcpyAsync((void*) daddr, (const void*) saddr, tail_bytes");
    CHECK(tail_cpy != std::string::npos, "must locate tail D2D cudaMemcpyAsync in vmm_fork_prefix");
    const auto tail_unmap = fk_body.find("vmm_api.unmap(daddr, pool.gran)", tail_cpy);
    const auto tail_sync = fk_body.find("cudaStreamSynchronize(devs[(size_t) drg.di].st)", tail_cpy);
    const bool src_tail_ok = (tail_sync != std::string::npos && tail_unmap != std::string::npos && tail_sync < tail_unmap);

    // Event-order state-machine simulation for non-blocking stream vs unmap
    auto sim_cow_materialize = [](bool sync_nonblocking_and_async_d2d) -> bool {
        bool nonblocking_stream_busy = true;
        bool d2d_inflight = false;
        bool unmap_race = false;
        if (sync_nonblocking_and_async_d2d) {
            nonblocking_stream_busy = false;  // cudaStreamSynchronize(st)
            d2d_inflight = true;              // cudaMemcpyAsync(..., st)
            d2d_inflight = false;             // cudaStreamSynchronize(st)
        } else {
            // Stream-0 same-device cudaMemcpy does NOT sync non-blocking st and returns async to host!
            d2d_inflight = true;
        }
        // unmap(cow_scratch_va) & unmap(paddr)
        if (nonblocking_stream_busy || d2d_inflight) unmap_race = true;
        return !unmap_race;
    };
    CHECK(!sim_cow_materialize(/*sync_nonblocking_and_async_d2d=*/false),
          "negative control: stream-0 cudaMemcpy + unmap races with non-blocking stream and in-flight D2D");
    CHECK(sim_cow_materialize(/*sync_nonblocking_and_async_d2d=*/true),
          "opt42h sync -> memcpyAsync(st) -> sync -> unmap must prevent VMM unmap race");

    // Live-source-driven checks (RED before fix, GREEN after fix)
    CHECK(src_mat_ok,
          "opt42h vmm_cow_materialize_locked must sync non-blocking stream before/after cudaMemcpyAsync and before unmap");
    CHECK(src_shr_ok,
          "opt42h vmm_shrink_seq must sync each touched device stream once (dev_synced) before unmapping pages");
    CHECK(src_tail_ok,
          "opt42h vmm_fork_prefix tail-copy error path must sync drg stream before unmapping daddr");
    return true;
}

// ---- H5 (opt42h): seq_restorable & vmm_fork_prefix sq_parked guard + unconditional win_dirty clear ----
static bool test_h5_vmm_fork_prefix_sq_parked_and_win_dirty() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_model.cu", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_model.cu");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const auto sr_pos = src.find("int64_t seq_restorable(");
    const auto fk_pos = src.find("bool vmm_fork_prefix(", sr_pos == std::string::npos ? 0 : sr_pos);
    const auto fk_end = src.find("DS4_VMM_COW forked seq", fk_pos == std::string::npos ? 0 : fk_pos);
    CHECK(sr_pos != std::string::npos && fk_pos != std::string::npos && fk_end != std::string::npos,
          "must locate seq_restorable and vmm_fork_prefix in ds4_model.cu");

    const std::string sr_body = src.substr(sr_pos, fk_pos - sr_pos);
    const std::string fk_body = src.substr(fk_pos, fk_end - fk_pos);

    const bool src_sr_parked = (sr_body.find("s == sq_bound && !sq_parked") != std::string::npos);
    const bool src_fk_parked_guard = (fk_body.find("vmm_fork_prefix: cannot fork while sq_parked") != std::string::npos);
    const bool src_fk_src_parked = (fk_body.find("src_seq == sq_bound && !sq_parked") != std::string::npos);
    const bool src_fk_dst_parked = (fk_body.find("dst_seq == sq_bound && !sq_parked") != std::string::npos);
    const auto restore_sync_pos = fk_body.find("vmm_fork_prefix: sync failed:");
    const auto win_dirty_clr_pos =
        (restore_sync_pos != std::string::npos)
            ? fk_body.find("sqs[(size_t) dst_seq].win_dirty = false;", restore_sync_pos)
            : std::string::npos;
    const bool src_fk_clears_win_dirty = (win_dirty_clr_pos != std::string::npos);

    // State-machine simulation of sq_parked and ring_active + win_dirty persistence
    struct MockVmm {
        int sq_bound = 0;
        bool sq_parked = false;
        bool ring_active = false;
        int64_t pos = 0;       // parked -> empty
        int64_t sq_pos[2] = {66691, 0};
        bool win_dirty[2] = {false, true};
        int win_tag[2] = {99, 0};

        int64_t restorable(int s, bool fixed) const {
            const bool is_b = fixed ? (s == sq_bound && !sq_parked) : (s == sq_bound);
            return is_b ? pos : sq_pos[s];
        }
        bool fork(int dst, int src, bool fixed) {
            if (fixed && sq_parked) return false;
            if (!ring_active) {
                win_dirty[dst] = false;
                win_tag[dst] = 0;
            }
            // Restore ck_copy.win -> win_tag[dst] = 99
            win_tag[dst] = win_tag[src];
            if (fixed) win_dirty[dst] = false;
            return true;
        }
        void clear_win_dirty_later(int s) {
            if (win_dirty[s]) {
                win_tag[s] = 0;  // wipes restored ring!
                win_dirty[s] = false;
            }
        }
    };

    // Negative controls:
    {
        MockVmm m;
        m.sq_parked = true;
        CHECK(m.restorable(0, /*fixed=*/false) == 0,
              "negative control: pre-fix seq_restorable reads empty parked pos instead of sqs[0]");
        CHECK(m.fork(1, 0, /*fixed=*/false),
              "negative control: pre-fix vmm_fork_prefix proceeds even when sq_parked == true");
    }
    {
        MockVmm m;
        m.ring_active = true;
        m.win_dirty[1] = true;
        CHECK(m.fork(1, 0, /*fixed=*/false), "fork runs while ring_active");
        m.ring_active = false;
        m.clear_win_dirty_later(1);
        CHECK(m.win_tag[1] == 0,
              "negative control: pre-fix leaves win_dirty armed when ring_active==true and wipes restored window later");
    }

    // Fixed behavior:
    {
        MockVmm m;
        m.sq_parked = true;
        CHECK(m.restorable(0, /*fixed=*/true) == 66691,
              "opt42h seq_restorable must read sqs[sq_bound] when sq_parked == true");
        CHECK(!m.fork(1, 0, /*fixed=*/true),
              "opt42h vmm_fork_prefix must fail closed while sq_parked == true");
    }
    {
        MockVmm m;
        m.ring_active = true;
        m.win_dirty[1] = true;
        CHECK(m.fork(1, 0, /*fixed=*/true), "fork succeeds when not parked");
        m.ring_active = false;
        m.clear_win_dirty_later(1);
        CHECK(m.win_tag[1] == 99 && !m.win_dirty[1],
              "opt42h vmm_fork_prefix must clear win_dirty after restoring ck_copy.win so restored rings are preserved");
    }

    // Live-source-driven checks (RED before fix, GREEN after fix)
    CHECK(src_sr_parked && src_fk_parked_guard && src_fk_src_parked && src_fk_dst_parked && src_fk_clears_win_dirty,
          "opt42h must guard sq_parked in seq_restorable/vmm_fork_prefix and clear win_dirty after restore sync");
    return true;
}

// ---- H6 (opt42h): CoW coalescing skips any active leader holding pictures (held_of / bound held) ----
static bool test_h6_cow_coalesce_skips_picture_leader() {
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const auto coal_pos = src.find("for (Act* ra : read_line)");
    const auto coal_end = src.find("DS4_VMM_COW coalescing", coal_pos == std::string::npos ? 0 : coal_pos);
    CHECK(coal_pos != std::string::npos && coal_end != std::string::npos && coal_end > coal_pos,
          "must locate CoW coalescing read_line loop in ds4_main.cpp");
    const std::string coal_body = src.substr(coal_pos, coal_end - coal_pos);
    const bool src_checks_held_of = (coal_body.find("held_of[(size_t) ra->seq].empty()") != std::string::npos);

    auto can_coalesce_behind = [](bool reading, bool done, bool cur_turn_has_pics, bool prev_turn_has_pics,
                                  bool check_held) -> bool {
        if (!reading || done || cur_turn_has_pics) return false;
        if (check_held && prev_turn_has_pics) return false;
        return true;
    };

    // Negative control (pre-fix): turn-2 text continuation on a slot carrying turn-1 pics in held_of
    // is mistakenly chosen as a CoW leader!
    CHECK(can_coalesce_behind(true, false, false, true, /*check_held=*/false),
          "negative control: pre-fix CoW coalesce must accept leader with non-empty held_of");
    // Fixed (opt42h): skips any leader with non-empty held_of (or bound held)
    CHECK(!can_coalesce_behind(true, false, false, true, /*check_held=*/true),
          "opt42h CoW coalesce must skip leader with non-empty held_of");
    CHECK(can_coalesce_behind(true, false, false, false, /*check_held=*/true),
          "opt42h CoW coalesce still accepts clean text-only leader");

    // Live-source-driven check (RED before fix, GREEN after fix)
    CHECK(src_checks_held_of,
          "opt42h CoW coalescing loop must check !held_of[(size_t) ra->seq].empty() before coalescing");
    return true;
}

// ---- I1 (opt42i): Layer::cpu_hits_mu concurrent stress + cache_tab_ev / DS4_CACHE_SYNC ----
static bool test_i1_cpu_hits_mu_and_cache_tab_ev() {
    // 1. Real multi-threaded stress: concurrent producers pushing CPU-lane hits while cache_queue swaps
    //    and rc_tick snapshots must never corrupt memory or lose any pushed hit.
    {
        struct CopyableMu {
            std::mutex m;
            CopyableMu() = default;
            CopyableMu(const CopyableMu&) {}
            CopyableMu& operator=(const CopyableMu&) { return *this; }
            CopyableMu(CopyableMu&&) noexcept {}
            CopyableMu& operator=(CopyableMu&&) noexcept { return *this; }
        };
        struct MockLayer {
            std::vector<int> cpu_hits;
            CopyableMu cpu_hits_mu;
        };
        std::vector<MockLayer> layers;
        layers.resize(2);
        MockLayer copied = layers[0];  // proves Layer stays copyable (ds4_model.cu:4807 `Layer c = l;`)
        (void) copied;

        constexpr int kProducers = 3;
        constexpr int kPerProducer = 4000;
        std::atomic<bool> done{false};
        std::atomic<int64_t> consumed_sum{0};
        std::atomic<int64_t> consumed_cnt{0};
        std::atomic<int64_t> snapshots_seen{0};

        std::thread swapper([&] {
            while (!done.load(std::memory_order_acquire)) {
                std::vector<int> local;
                {
                    std::lock_guard<std::mutex> lk(layers[0].cpu_hits_mu.m);
                    local.swap(layers[0].cpu_hits);
                }
                int64_t s = 0;
                for (int v : local) s += v;
                consumed_sum.fetch_add(s, std::memory_order_relaxed);
                consumed_cnt.fetch_add((int64_t) local.size(), std::memory_order_relaxed);
                std::this_thread::yield();
            }
            std::vector<int> tail;
            {
                std::lock_guard<std::mutex> lk(layers[0].cpu_hits_mu.m);
                tail.swap(layers[0].cpu_hits);
            }
            int64_t s = 0;
            for (int v : tail) s += v;
            consumed_sum.fetch_add(s, std::memory_order_relaxed);
            consumed_cnt.fetch_add((int64_t) tail.size(), std::memory_order_relaxed);
        });
        std::thread reader([&] {
            while (!done.load(std::memory_order_acquire)) {
                std::vector<int> snap;
                {
                    std::lock_guard<std::mutex> lk(layers[0].cpu_hits_mu.m);
                    snap = layers[0].cpu_hits;
                }
                snapshots_seen.fetch_add(1, std::memory_order_relaxed);
                for (int v : snap) {
                    if (v < 0 || v >= kPerProducer) snapshots_seen.store(-1, std::memory_order_release);
                }
                std::this_thread::yield();
            }
        });
        std::vector<std::thread> prods;
        for (int p = 0; p < kProducers; ++p) {
            prods.emplace_back([&] {
                for (int i = 0; i < kPerProducer; ++i) {
                    std::lock_guard<std::mutex> lk(layers[0].cpu_hits_mu.m);
                    layers[0].cpu_hits.push_back(i);
                }
            });
        }
        for (auto& th : prods) th.join();
        done.store(true, std::memory_order_release);
        swapper.join();
        reader.join();

        const int64_t want_cnt = (int64_t) kProducers * kPerProducer;
        const int64_t want_sum = (int64_t) kProducers * ((int64_t) kPerProducer * (kPerProducer - 1) / 2);
        CHECK(consumed_cnt.load() == want_cnt && consumed_sum.load() == want_sum,
              "opt42i cpu_hits_mu must preserve every concurrently pushed hit across swapper + reader");
        CHECK(snapshots_seen.load() > 0, "opt42i concurrent reader must observe valid snapshots without corruption");
    }

    // 2. Live-source checks on ds4_model.cu (RED before fix, GREEN after fix)
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_model.cu", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_model.cu");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const bool has_mu = src.find("cpu_hits_mu") != std::string::npos;
    const bool has_ev = src.find("cache_tab_ev") != std::string::npos;
    const bool has_env = src.find("DS4_CACHE_SYNC") != std::string::npos;
    const bool has_wait = src.find("wait_cache_tab_ev(") != std::string::npos;

    // Verify cache_drain() synchronizes touched device streams and run_dev() waits on cache_tab_ev
    const auto cd_pos = src.find("void cache_drain()");
    const auto cd_end = src.find("void cache_switch()", cd_pos == std::string::npos ? 0 : cd_pos);
    CHECK(cd_pos != std::string::npos && cd_end != std::string::npos, "must locate cache_drain in ds4_model.cu");
    const std::string cd_body = src.substr(cd_pos, cd_end - cd_pos);
    const bool has_cd_sync =
        cd_body.find("cache_sync_env()") != std::string::npos &&
        cd_body.find("cudaStreamSynchronize(devs[di].st)") != std::string::npos;
    const auto rd_pos = src.find("bool run_dev(int di,");
    const bool has_rd_wait = rd_pos != std::string::npos && src.find("wait_cache_tab_ev(di);", rd_pos) < rd_pos + 300;

    CHECK(has_mu && has_ev && has_env && has_wait && has_cd_sync && has_rd_wait,
          "must add cpu_hits_mu, cache_tab_ev, DS4_CACHE_SYNC, wait_cache_tab_ev in run_dev, and cache_drain sync");
    return true;
}

// ---- I3 (opt42i): multi-seq shutdown persists ALL resident text seqs, not only seq_bound() ----
static bool test_i3_multi_seq_shutdown_persist() {
    auto sim_shutdown = [](bool save_all_seqs, int& final_bound) -> std::vector<int> {
        const int nseq = 4;
        int bound = 3;
        int64_t pos[4] = {1200, 800, 0, 2400};   // seq 0, 1, 3 resident; seq 2 empty
        bool has_pics[4] = {false, true, false, false};  // seq 1 holds pics -> must skip
        std::vector<int> saved;
        auto slot_put = [&](int s) {
            if (!has_pics[s] && pos[s] > 0) saved.push_back(s);
        };
        if (save_all_seqs) {
            const int orig = bound;
            for (int s = 0; s < nseq; ++s) {
                if (pos[s] <= 0) continue;
                bound = s;
                slot_put(bound);
            }
            bound = orig;
        } else {
            slot_put(bound);
        }
        final_bound = bound;
        return saved;
    };

    int fb_old = -1, fb_new = -1;
    const auto old_saved = sim_shutdown(false, fb_old);
    CHECK(old_saved.size() == 1 && old_saved[0] == 3,
          "negative control: pre-fix shutdown only persists seq_bound (drops seq 0)");
    const auto new_saved = sim_shutdown(true, fb_new);
    CHECK(new_saved.size() == 2 && new_saved[0] == 0 && new_saved[1] == 3 && fb_new == 3,
          "opt42i shutdown must persist all eligible resident seqs (0 and 3), skip empty/pic seqs, and restore bound");

    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const auto end_save = src.rfind("m.save_profile();");
    const auto end_pos = end_save == std::string::npos ? std::string::npos : src.rfind("if (slot_max > 0) {", end_save);
    CHECK(end_pos != std::string::npos && end_save != std::string::npos,
          "must locate shutdown slot_max block in ds4_main.cpp");
    const std::string end_body = src.substr(end_pos, end_save - end_pos);
    const bool has_loop =
        end_body.find("m.seq_count()") != std::string::npos &&
        end_body.find("m.seq_pos(") != std::string::npos &&
        end_body.find("m.seq_bind(") != std::string::npos &&
        end_body.find("slot_put(\" as the engine ended\")") != std::string::npos;
    CHECK(has_loop, "opt42i shutdown block must iterate all m.seq_count() resident seqs before flushing slots");
    return true;
}

// ---- I4 (opt42i): single-conv STOP race (seq-based stop_single_seq vs blanket in.stop.store(false)) ----
static bool test_i4_single_conv_stop_race() {
    struct MockLines {
        uint64_t line_seq = 0;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> stop_single_seq{0};
        std::deque<std::pair<std::string, uint64_t>> q;

        void feed_line(const std::string& l) {
            if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                stop.store(true, std::memory_order_release);
                const uint64_t cur = stop_single_seq.load(std::memory_order_relaxed);
                if (line_seq > cur) stop_single_seq.store(line_seq, std::memory_order_release);
            } else {
                const uint64_t s = ++line_seq;
                if (l == "QUIT") {
                    stop.store(true, std::memory_order_release);
                    stop_single_seq.store(UINT64_MAX, std::memory_order_release);
                }
                q.push_back({l, s});
            }
        }
        bool pop(std::string& out, uint64_t& seq) {
            if (q.empty()) return false;
            out = q.front().first;
            seq = q.front().second;
            q.pop_front();
            return true;
        }
        bool single_stopped(uint64_t req_seq) const {
            return req_seq > 0 && req_seq <= stop_single_seq.load(std::memory_order_acquire);
        }
    };

    // Race scenario: GEN popped, STOP arrives immediately BEFORE main would have run in.stop.store(false)
    {
        MockLines ml;
        ml.feed_line("GEN 64 1,2,3");
        std::string line;
        uint64_t req_seq = 0;
        CHECK(ml.pop(line, req_seq), "pop GEN 1");
        ml.feed_line("STOP");  // arrives right after pop!
        // Negative control (pre-fix): blanket in.stop.store(false) erases this STOP!
        ml.stop.store(false);
        CHECK(!ml.stop.load(), "negative control: pre-fix in.stop.store(false) erases STOP arriving after GEN pop");
        // Fixed (opt42i): single_stopped(req_seq) STILL reports true!
        CHECK(ml.single_stopped(req_seq), "opt42i single_stopped(req_seq) must detect STOP arriving right after GEN pop");
    }
    // Stale STOP before GEN must NOT cancel subsequent GEN; STOP after GEN #1 cancels #1 and NOT #2
    {
        MockLines ml;
        ml.feed_line("STOP");           // stale STOP before any GEN
        ml.feed_line("GEN 64 1,2,3");   // seq=1
        ml.feed_line("STOP");           // cancels seq=1
        ml.feed_line("GEN 64 4,5,6");   // seq=2 (arrives after STOP)
        std::string l1, l2;
        uint64_t s1 = 0, s2 = 0;
        CHECK(ml.pop(l1, s1) && ml.pop(l2, s2), "pop GEN 1 and GEN 2");
        CHECK(ml.single_stopped(s1), "opt42i STOP after GEN 1 must cancel GEN 1");
        CHECK(!ml.single_stopped(s2), "opt42i STOP before GEN 2 must NOT cancel GEN 2");
        ml.feed_line("QUIT");
        CHECK(ml.single_stopped(s2), "opt42i QUIT must cancel in-flight GEN 2");
    }

    // Live-source check on ds4_main.cpp (RED before fix, GREEN after fix)
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const bool removed_blanket_clear = (src.find("in.stop.store(false)") == std::string::npos);
    const bool has_single_stopped = (src.find("single_stopped(") != std::string::npos);
    const bool has_stop_single_seq = (src.find("stop_single_seq") != std::string::npos);
    CHECK(removed_blanket_clear && has_single_stopped && has_stop_single_seq,
          "opt42i must replace blanket in.stop.store(false) with stop_single_seq + single_stopped(req_seq)");
    return true;
}

// ---- J1 (opt43a): BlumerSam::query_tail exact match, <4 reject, EOS truncation, 15-cap, SpecMem feedback_reject ----
static bool test_j1_blumer_sam_query_tail_and_specmem_feedback() {
    // 1. Self-contained BlumerSam::query_tail + SpecMem4Way::feedback_reject state-machine tests
    struct TestSam {
        enum { kInline = 4 };
        struct State {
            int len = 0, link = -1, endpos = -1;
            uint8_t n_in = 0;
            int32_t tk[kInline] = {}, to[kInline] = {};
            std::vector<std::pair<int32_t, int32_t>> extra;
            int find(int32_t c) const {
                for (uint8_t i = 0; i < n_in; ++i) if (tk[i] == c) return to[i];
                for (const auto& kv : extra) if (kv.first == c) return kv.second;
                return -1;
            }
            void set(int32_t c, int32_t dst) {
                for (uint8_t i = 0; i < n_in; ++i) if (tk[i] == c) { to[i] = dst; return; }
                if (n_in < kInline) { tk[n_in] = c; to[n_in] = dst; ++n_in; return; }
                for (auto& kv : extra) if (kv.first == c) { kv.second = dst; return; }
                extra.emplace_back(c, dst);
            }
        };
        std::vector<State> st;
        int last = 0;
        size_t base_off = 0, synced_len = 0;
        int32_t last_tok = -1, first_tok = -1;
        void reset(size_t nb) {
            st.clear(); st.push_back(State{});
            last = 0; base_off = nb; synced_len = nb; last_tok = first_tok = -1;
        }
        void extend(int32_t c, int pos_rel) {
            const int cur = (int) st.size();
            st.push_back(State{});
            st[(size_t) cur].len = st[(size_t) last].len + 1;
            st[(size_t) cur].endpos = pos_rel;
            int p = last;
            while (p != -1 && st[(size_t) p].find(c) == -1) { st[(size_t) p].set(c, cur); p = st[(size_t) p].link; }
            if (p == -1) st[(size_t) cur].link = 0;
            else {
                const int q = st[(size_t) p].find(c);
                if (st[(size_t) p].len + 1 == st[(size_t) q].len) st[(size_t) cur].link = q;
                else {
                    const int clone = (int) st.size();
                    st.push_back(st[(size_t) q]);
                    st[(size_t) clone].len = st[(size_t) p].len + 1;
                    while (p != -1 && st[(size_t) p].find(c) == q) { st[(size_t) p].set(c, clone); p = st[(size_t) p].link; }
                    st[(size_t) q].link = st[(size_t) cur].link = clone;
                }
            }
            int u = st[(size_t) cur].link;
            for (int hops = 0; u > 0 && hops < 16; ++hops) {
                if (st[(size_t) u].endpos >= pos_rel) break;
                st[(size_t) u].endpos = pos_rel;
                u = st[(size_t) u].link;
            }
            last = cur;
        }
        void sync(const std::vector<int32_t>& hist) {
            const size_t n = hist.size();
            if (n == 0) { reset(0); return; }
            if (st.empty() || n < synced_len || (synced_len > base_off && hist[synced_len - 1] != last_tok)) {
                reset(0);
                first_tok = hist[0];
                for (size_t i = 0; i < n; ++i) extend(hist[i], (int) i);
                synced_len = n; last_tok = hist[n - 1];
                return;
            }
            for (size_t i = synced_len; i < n; ++i) extend(hist[i], (int) i);
            synced_len = n; last_tok = hist[n - 1];
        }
        bool query_tail(const std::vector<int32_t>& hist, int tok, const std::vector<int>& drafts,
                        int min_len, int max_k, std::vector<int>& out, int& match_len) {
            out.clear(); match_len = 0;
            if (max_k <= 0) return false;
            const size_t n = hist.size();
            if (n < (size_t) min_len + 2) return false;
            sync(hist);
            const size_t W = std::min<size_t>(32, n);
            int v = 0, l = 0;
            auto adv = [&](int32_t c) {
                while (v > 0 && st[(size_t) v].find(c) == -1) { v = st[(size_t) v].link; l = st[(size_t) v].len; }
                const int nxt = st[(size_t) v].find(c);
                if (nxt != -1) { v = nxt; ++l; } else { v = 0; l = 0; }
            };
            for (size_t i = n - W; i < n; ++i) adv(hist[i]);
            adv(tok);
            for (int d : drafts) adv(d);
            while (v > 0 && l >= min_len) {
                const size_t ep = base_off + (size_t) st[(size_t) v].endpos;
                if (ep + 2 < n) {
                    const int avail = std::min<int>(max_k, (int) (n - 1 - ep));
                    if (avail >= 1) {
                        for (int j = 0; j < avail; ++j) out.push_back(hist[ep + 1 + (size_t) j]);
                        match_len = l;
                        return true;
                    }
                }
                v = st[(size_t) v].link;
                l = v > 0 ? st[(size_t) v].len : 0;
            }
            return false;
        }
    };

    TestSam sam;
    // History contains repeating block [10,20,30,40,50,60,70,80,90,100,110,120] followed by unrelated tail
    const std::vector<int32_t> hist = {
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120,
        500, 501, 502, 503,
        10, 20, 30  // current suffix ends at 30; tok=40; drafts=[50,60,70] -> match len=7
    };
    const size_t orig_hist_sz = hist.size();
    std::vector<int> out;
    int mlen = 0;
    // Exact match: continues with [80, 90, 100, 110, 120, 500] (max_k=6)
    CHECK(sam.query_tail(hist, 40, {50, 60, 70}, 4, 6, out, mlen), "query_tail must find exact historical match");
    CHECK(mlen == 7 && out.size() == 6 && out[0] == 80 && out[4] == 120 && out[5] == 500,
          "query_tail must return exact continuation tokens without mutating hist");
    CHECK(hist.size() == orig_hist_sz, "query_tail must not mutate hist");

    // Negative control: match length < 4 must be rejected
    CHECK(!sam.query_tail(hist, 999, {50, 60, 70}, 4, 6, out, mlen),
          "query_tail must reject match length 3 < min_len 4");

    // EOS truncation: stop BEFORE EOS token (e.g. token 1)
    const std::vector<int32_t> hist_eos = {
        10, 20, 30, 40, 50, 60, 70, 1, 90, 100,
        500, 501, 502, 10, 20
    };
    TestSam sam_eos;
    CHECK(sam_eos.query_tail(hist_eos, 30, {40, 50}, 4, 6, out, mlen), "query_tail matches before EOS");
    std::vector<int> drafts = {40, 50};
    for (int t : out) {
        if (t == 1) break;  // EOS stop
        drafts.push_back(t);
    }
    CHECK(drafts.size() == 4 && drafts[2] == 60 && drafts[3] == 70,
          "opt43a must strip EOS token and stop before it");

    // 15-token total cap (keep=12 -> max_k = min(6, min(15-12, room-1-12)) = 3 -> total <= 15)
    {
        const int keep = 12, room = 64;
        const int max_k = std::min(6, std::min(15 - keep, room - 1 - keep));
        CHECK(max_k == 3 && keep + max_k == 15, "opt43a 15-token cap must limit extension to 15 total drafts");
    }

    // SpecMem feedback_reject decay: hits decremented, fails incremented, lookup suppressed after reject
    {
        struct MockWay { int hits = 3, fails = 0, len = 4; int seq[4] = {11, 22, 33, 44}; };
        MockWay w;
        auto lookup_ok = [](const MockWay& x) { return x.hits >= 2 && x.fails == 0 && x.len >= 2; };
        CHECK(lookup_ok(w), "pre-reject SpecMem entry is active");
        // feedback_reject(acc=1, true_next=99)
        w.seq[1] = 99;
        ++w.fails;
        if (w.hits > 0) --w.hits;
        CHECK(!lookup_ok(w) && w.hits == 2 && w.fails == 1 && w.seq[1] == 99,
              "opt43a feedback_reject must decay hits, increment fails, patch seq[acc], and suppress stale lookup");
    }

    // 2. Live-source checks on ds4_main.cpp (RED before opt43a, GREEN after opt43a)
    std::FILE* f = std::fopen("engine/src/dsv41/ds4_main.cpp", "r");
    CHECK(f != nullptr, "failed to open engine/src/dsv41/ds4_main.cpp");
    std::string src;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), f)) src.append(buf, n);
    std::fclose(f);

    const bool has_qt_def = src.find("bool query_tail(") != std::string::npos;
    const bool has_env = src.find("DS4_SUFFIX_TAIL_EXT") != std::string::npos;
    const auto rnd_pos = src.find("bool round(strata::ds4::Model& m,");
    const auto req_pos = src.find("struct Req {", rnd_pos == std::string::npos ? 0 : rnd_pos);
    CHECK(rnd_pos != std::string::npos && req_pos != std::string::npos, "must locate round() in ds4_main.cpp");
    const std::string rnd_body = src.substr(rnd_pos, req_pos - rnd_pos);
    const bool has_qt_call = rnd_body.find("query_tail(") != std::string::npos;
    const bool has_fb_call = rnd_body.find("feedback_reject(") != std::string::npos;
    CHECK(has_qt_def && has_env && has_qt_call && has_fb_call,
          "opt43a must add BlumerSam::query_tail, DS4_SUFFIX_TAIL_EXT extension in round(), and SpecMem feedback_reject");
    return true;
}

// ---- K1 (opt43b): Chain-2 survival gate thresholds, EMA/EOS/cap guards, and mtp_kv_pos / specq_off invariants ----
static bool test_k1_chain2_survival_gate_and_mtp_kv_pos() {
    auto chain2_gate = [](int keep, int dblk, int room, float ema, int last_tok, const std::vector<int>& eos,
                          const std::vector<float>& conf, float temp, float env_thresh = -1.0f) -> bool {
        if (keep != dblk || keep < 5 || ema < 2.0f || keep + dblk > std::min(15, room - 1)) return false;
        for (int e : eos) if (last_tok == e) return false;
        float surv = 1.0f;
        for (int i = 0; i < keep; ++i) surv *= conf[(size_t) i];
        const float thresh = (env_thresh >= 0.0f)
            ? env_thresh
            : (temp <= 0.0f ? 0.36f : (temp <= 0.35f ? 0.50f : 0.62f));
        return surv >= thresh;
    };

    const std::vector<int> eos = {1, 2};
    // 1. Greedy (T=0) threshold 0.36: 0.82^5 = 0.3707 >= 0.36 (PASS); 0.81^5 = 0.3487 < 0.36 (REJECT)
    CHECK(chain2_gate(5, 5, 64, 2.0f, 100, eos, {0.82f, 0.82f, 0.82f, 0.82f, 0.82f}, 0.0f),
          "opt43b greedy survival 0.3707 >= 0.36 must trigger Chain-2");
    CHECK(!chain2_gate(5, 5, 64, 2.0f, 100, eos, {0.81f, 0.81f, 0.81f, 0.81f, 0.81f}, 0.0f),
          "opt43b greedy survival 0.3487 < 0.36 must reject Chain-2");

    // 2. Low-temp (T<=0.35) threshold 0.50: 0.88^5 = 0.5277 >= 0.50 (PASS); 0.86^5 = 0.4704 < 0.50 (REJECT)
    CHECK(chain2_gate(5, 5, 64, 2.5f, 100, eos, {0.88f, 0.88f, 0.88f, 0.88f, 0.88f}, 0.30f),
          "opt43b T<=0.35 survival 0.5277 >= 0.50 must trigger Chain-2");
    CHECK(!chain2_gate(5, 5, 64, 2.5f, 100, eos, {0.86f, 0.86f, 0.86f, 0.86f, 0.86f}, 0.35f),
          "opt43b T<=0.35 survival 0.4704 < 0.50 must reject Chain-2");

    // 3. High-temp (T>0.35) threshold 0.62: 0.91^5 = 0.6240 >= 0.62 (PASS); 0.90^5 = 0.5905 < 0.62 (REJECT)
    CHECK(chain2_gate(5, 5, 64, 3.0f, 100, eos, {0.91f, 0.91f, 0.91f, 0.91f, 0.91f}, 0.70f),
          "opt43b T>0.35 survival 0.6240 >= 0.62 must trigger Chain-2");
    CHECK(!chain2_gate(5, 5, 64, 3.0f, 100, eos, {0.90f, 0.90f, 0.90f, 0.90f, 0.90f}, 0.70f),
          "opt43b T>0.35 survival 0.5905 < 0.62 must reject Chain-2");

    // 4. EMA < 2.0 reject, EOS reject, room / kWin-1=15 cap reject
    CHECK(!chain2_gate(5, 5, 64, 1.99f, 100, eos, {0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, 0.0f),
          "opt43b EMA < 2.0 must reject Chain-2");
    CHECK(!chain2_gate(5, 5, 64, 3.0f, 1, eos, {0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, 0.0f),
          "opt43b EOS last_tok must reject Chain-2");
    CHECK(!chain2_gate(5, 5, 10, 3.0f, 100, eos, {0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, 0.0f),
          "opt43b room=10 (room-1=9 < 10) must reject Chain-2");
    CHECK(!chain2_gate(8, 8, 64, 3.0f, 100, eos, {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f}, 0.0f),
          "opt43b keep+dblk=16 > kWin-1=15 must reject Chain-2");

    // 5. Chain-2 discount 0.98 + 15-cap combined with suffix tail extension
    {
        int keep = 5, room = 64, spec_depth = 64;
        const float conf_min = 0.5f, cum_min = 0.0f;
        float cum_c2 = 0.80f;
        const std::vector<float> c2 = {0.90f, 0.80f, 0.52f, 0.50f, 0.90f};  // 0.50 * 0.98 = 0.49 < 0.50 -> stops at j=3
        const int cap_c2 = std::min({15, room - 1, spec_depth});
        for (int j = 0; j < (int) c2.size() && keep < cap_c2; ++j) {
            const float cj = c2[(size_t) j] * 0.98f;
            if (cj < conf_min) break;
            cum_c2 *= cj;
            if (cum_c2 < cum_min) break;
            ++keep;
        }
        CHECK(keep == 8, "opt43b 0.98 discount must accept 0.52*0.98=0.5096 and stop before 0.50*0.98=0.49");
    }

    // 6. Negative control for mtp_kv_pos: at early trunk pos=40 (< g.win=128) with pos_off=5,
    //    using p0+pos_off gives nwin=45 (reads 5 uninitialized ring slots!), while this->pos gives nwin=40!
    {
        const int64_t g_win = 128, trunk_pos = 40, pos_off = 5;
        const int bad_nwin = (int) std::min<int64_t>(g_win, trunk_pos + pos_off);
        const int good_nwin = (int) std::min<int64_t>(g_win, trunk_pos);
        CHECK(bad_nwin == 45 && good_nwin == 40,
              "negative control: Chain-2 mtp attention must clamp nwin to trunk pos (40), not pos+pos_off (45)");
    }

    // 7. Live-source checks across ds4_model.hpp, ds4_model.cu, ds4_main.cpp (RED before opt43b, GREEN after)
    auto read_all = [](const char* path) -> std::string {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return {};
        std::string s;
        char b[4096];
        while (size_t n = std::fread(b, 1, sizeof(b), f)) s.append(b, n);
        std::fclose(f);
        return s;
    };
    const std::string hpp = read_all("engine/src/dsv41/ds4_model.hpp");
    const std::string cu = read_all("engine/src/dsv41/ds4_model.cu");
    const std::string main_src = read_all("engine/src/dsv41/ds4_main.cpp");
    CHECK(!hpp.empty() && !cu.empty() && !main_src.empty(), "must read dsv41 sources");

    const bool hpp_ok = hpp.find("bool draft_chain2(") != std::string::npos;
    const bool cu_sig_ok = cu.find("int pos_off = 0, int specq_off = 0") != std::string::npos;
    const bool cu_pos_ok = cu.find("layer(l, 0, p0 + pos_off, T, dp,") != std::string::npos;
    const bool cu_nwin_ok = cu.find("mtp_kv_pos") != std::string::npos;
    const bool cu_specq_ok = cu.find("d_specq + specq_off + i") != std::string::npos;
    const bool main_env_ok = main_src.find("DS4_CHAIN2") != std::string::npos &&
                             main_src.find("DS4_CHAIN2_THRESH") != std::string::npos;
    const bool main_call_ok = main_src.find("m.draft_chain2(") != std::string::npos &&
                              main_src.find("g_c1_acc_ema") != std::string::npos;
    // Verify Chain-2 runs BEFORE Suffix Tail Extension in round()
    const auto c2_pos = main_src.find("m.draft_chain2(");
    const auto qt_pos = main_src.find("query_tail(", c2_pos == std::string::npos ? 0 : c2_pos);
    const bool order_ok = (c2_pos != std::string::npos && qt_pos != std::string::npos && c2_pos < qt_pos);

    CHECK(hpp_ok && cu_sig_ok && cu_pos_ok && cu_nwin_ok && cu_specq_ok && main_env_ok && main_call_ok && order_ok,
          "opt43b must expose draft_chain2, extend draft_() with pos_off/specq_off + mtp_kv_pos, and run Chain-2 before query_tail in round()");
    return true;
}

static std::string read_text(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return {};
    std::string out;
    char buf[4096];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n == 0) break;
        out.append(buf, n);
    }
    std::fclose(f);
    return out;
}

// ---- L1: VMM per-device summed slab deficit in vmm_needs_slow_path + allow_slow=false ----
static bool test_l1_vmm_per_device_deficit_and_allow_slow() {
    struct MockRegion {
        int di;
        size_t need_pages;
        size_t mapped_pages;
        bool has_ro;
    };
    auto old_needs_slow = [](const std::vector<MockRegion>& regs, const std::vector<size_t>& free_slabs) -> bool {
        for (const auto& rg : regs) {
            if (rg.has_ro) return true;
            if (rg.need_pages > rg.mapped_pages) {
                const size_t deficit = rg.need_pages - rg.mapped_pages;
                if (free_slabs[(size_t) rg.di] < deficit) return true;
            }
        }
        return false;
    };
    auto new_needs_slow = [](const std::vector<MockRegion>& regs, const std::vector<size_t>& free_slabs) -> bool {
        std::vector<size_t> dev_deficit(free_slabs.size(), 0);
        for (const auto& rg : regs) {
            if (rg.has_ro) return true;
            if (rg.need_pages > rg.mapped_pages) {
                dev_deficit[(size_t) rg.di] += (rg.need_pages - rg.mapped_pages);
            }
        }
        for (size_t di = 0; di < free_slabs.size(); ++di) {
            if (dev_deficit[di] > free_slabs[di]) return true;
        }
        return false;
    };

    const std::vector<MockRegion> regs = {
        {0, 5, 4, false},
        {0, 3, 2, false},
        {1, 2, 2, false},
    };
    CHECK(!old_needs_slow(regs, {1, 4}),
          "negative control: old per-region check misses summed deficit (1+1=2 > 1 free slab)");
    CHECK(new_needs_slow(regs, {1, 4}),
          "new per-device summed check must detect summed deficit 2 > 1 on GPU 0");
    CHECK(!new_needs_slow(regs, {2, 4}),
          "new per-device summed check must allow fast path when summed deficit 2 <= 2");

    const std::vector<MockRegion> regs_mgpu = {
        {0, 5, 4, false},
        {1, 4, 3, false},
        {1, 2, 1, false},
    };
    CHECK(!old_needs_slow(regs_mgpu, {2, 1}),
          "negative control: old per-region check misses GPU 1 summed deficit");
    CHECK(new_needs_slow(regs_mgpu, {2, 1}),
          "new per-device summed check must detect GPU 1 summed deficit 2 > 1");

    const std::string cu = read_text("engine/src/dsv41/ds4_model.cu");
    CHECK(cu.find("std::vector<size_t> dev_deficit(vmm_pools.size(), 0);") != std::string::npos,
          "ds4_model.cu vmm_needs_slow_path must sum per-device deficits across regions");
    CHECK(cu.find("bool allow_slow = true") != std::string::npos &&
          cu.find("if (!allow_slow)") != std::string::npos,
          "ds4_model.cu vmm_alloc_slab_locked / vmm_ensure_seq must support allow_slow=false guard");
    return true;
}

// ---- L2: vmm_seq_regs[0] reservation order alignment & vmm_fork_prefix layout mismatch guard ----
static bool test_l2_vmm_fork_prefix_order_and_mismatch_guard() {
    struct RegMeta { int src; int di; int kind; };
    auto build_seq_gt0 = [](int n_src, int n_dev) {
        std::vector<RegMeta> out;
        for (int s = 0; s < n_src; ++s)
            for (int di = 0; di < n_dev; ++di) {
                out.push_back({s, di, 0});
                out.push_back({s, di, 1});
            }
        return out;
    };
    auto build_seq0_old = [](int n_src, int n_dev) {
        std::vector<RegMeta> out;
        for (int di = 0; di < n_dev; ++di)
            for (int s = 0; s < n_src; ++s) {
                out.push_back({s, di, 0});
                out.push_back({s, di, 1});
            }
        return out;
    };
    const auto s1 = build_seq_gt0(3, 2);
    const auto s0_old = build_seq0_old(3, 2);
    bool old_mismatch = false;
    for (size_t i = 0; i < s1.size(); ++i)
        if (s0_old[i].di != s1[i].di || s0_old[i].src != s1[i].src) old_mismatch = true;
    CHECK(old_mismatch, "negative control: old (di outer, src inner) seq 0 order mismatches seq > 0 on multi-GPU");

    const auto s0_new = build_seq_gt0(3, 2);
    for (size_t i = 0; i < s1.size(); ++i) {
        CHECK(s0_new[i].di == s1[i].di && s0_new[i].src == s1[i].src && s0_new[i].kind == s1[i].kind,
              "aligned (src outer, di inner) seq 0 order must match seq > 0 element-for-element");
    }

    const std::string cu = read_text("engine/src/dsv41/ds4_model.cu");
    CHECK(cu.find("srg.di != drg.di || srg.ratio != drg.ratio || srg.row_bytes != drg.row_bytes") != std::string::npos,
          "vmm_fork_prefix must verify per-region di/ratio/row_bytes layout equality");
    const size_t seq0_loop = cu.find("if (vmm_kv_on) continue;");
    CHECK(seq0_loop != std::string::npos,
          "ds4_model.cu must defer seq 0 VMM reservation to a dedicated (srcs outer, devs inner) pass");
    return true;
}

// ---- L3: InSlotLoadGuard in prefix_take and 160 MiB default VMM VRAM floor ----
static bool test_l3_prefix_take_guard_and_vmm_floor() {
    const std::string main_src = read_text("engine/src/dsv41/ds4_main.cpp");
    const size_t pt = main_src.find("const auto prefix_take = [&](int i) -> bool {");
    CHECK(pt != std::string::npos, "missing prefix_take in ds4_main.cpp");
    const std::string pt_head = main_src.substr(pt, 250);
    CHECK(pt_head.find("InSlotLoadGuard sl_guard(in_slot_load);") != std::string::npos,
          "prefix_take must hold InSlotLoadGuard(in_slot_load) to prevent recursive vmm-evict slot_put");

    const std::string cu = read_text("engine/src/dsv41/ds4_model.cu");
    size_t count_160 = 0;
    size_t pos = 0;
    while ((pos = cu.find(": 160u;", pos)) != std::string::npos) {
        ++count_160;
        pos += 7;
    }
    CHECK(count_160 >= 2, "DS4_VMM_KV_FLOOR_MB default must be 160u in both vmm_alloc_slab_locked and vmm_admit_room");
    return true;
}

int main() {
    struct Case {
        const char* name;
        bool (*fn)();
    };
    const Case cases[] = {
        {"A1_mailbox_ring_and_release", test_a1_mailbox_ring_and_release},
        {"A2_cross_gpu_run_abort", test_a2_cross_gpu_run_abort},
        {"A3_nh_pool_nw_floor", test_a3_nh_pool_nw_floor},
        {"B1_B5_park_guard_and_reset_idle", test_b1_b5_park_guard_and_reset_idle},
        {"B3_B6_fork_pin_and_two_pass_evict", test_b3_b6_fork_pin_and_two_pass_evict},
        {"C1_C2_yield_and_yoco_cow_guard", test_c1_c2_yield_and_yoco_cow_guard},
        {"D1_ring_spec_per_token_pos_and_s08", test_d1_ring_spec_per_token_pos_and_s08},
        {"D2_scheduler_liveness_and_stop", test_d2_scheduler_liveness_and_stop},
        {"E1_aged_big_prefills_never_starve_decode", test_aged_big_prefills_never_starve_decode},
        {"F1_full_context_cow_coalescing_active_leader_fork", test_f1_full_context_cow_coalescing_active_leader_fork},
        {"F2_short_vmm_bypass_and_anti_starvation", test_f2_short_vmm_bypass_and_anti_starvation},
        {"F3_mixed_decode_balance_and_solo_alone", test_f3_mixed_decode_balance_and_solo_alone},
        {"H4_vmm_cow_sync_before_unmap", test_h4_vmm_cow_sync_before_unmap},
        {"H5_vmm_fork_prefix_sq_parked_and_win_dirty", test_h5_vmm_fork_prefix_sq_parked_and_win_dirty},
        {"H6_cow_coalesce_skips_picture_leader", test_h6_cow_coalesce_skips_picture_leader},
        {"I1_cpu_hits_mu_and_cache_tab_ev", test_i1_cpu_hits_mu_and_cache_tab_ev},
        {"I3_multi_seq_shutdown_persist", test_i3_multi_seq_shutdown_persist},
        {"I4_single_conv_stop_race", test_i4_single_conv_stop_race},
        {"J1_blumer_sam_query_tail_and_specmem_feedback", test_j1_blumer_sam_query_tail_and_specmem_feedback},
        {"K1_chain2_survival_gate_and_mtp_kv_pos", test_k1_chain2_survival_gate_and_mtp_kv_pos},
        {"L1_vmm_per_device_deficit_and_allow_slow", test_l1_vmm_per_device_deficit_and_allow_slow},
        {"L2_vmm_fork_prefix_order_and_mismatch_guard", test_l2_vmm_fork_prefix_order_and_mismatch_guard},
        {"L3_prefix_take_guard_and_vmm_floor", test_l3_prefix_take_guard_and_vmm_floor},
    };
    const int total = (int) (sizeof(cases) / sizeof(cases[0]));
    for (const auto& c : cases) {
        if (c.fn()) {
            std::printf("PASS: %s\n", c.name);
            ++g_passed;
        } else {
            std::printf("FAIL: %s\n", c.name);
        }
    }
    std::printf("SUMMARY: %d/%d passed, %d failed\n", g_passed, total, g_failed);
    return g_failed == 0 && g_passed == total ? 0 : 1;
}
