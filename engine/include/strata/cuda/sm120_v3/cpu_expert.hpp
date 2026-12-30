#pragma once
// cpu_expert.hpp — a fixed gang of CPU threads that computes missing experts where their weights already lie.
//
// Whoever wants experts computed (a GPU kernel, or a test on the host) writes a Mail into a ring in memory that both sides see, the header last.
// The threads spin on that header, compute sum over the asked experts of gate * W2 act(W1 x) for every token, write it to the Reply of the
// same ring slot and put the sequence number behind it. No lock, no system call and no hand-over between threads lies on that path.
//
//   cpu::ExpertEngine engine;
//   engine.start(shape, weights, layers, experts, ring, cfg);     // weights[layer * experts + e]: where the matrices of an expert are
//   engine.wake();                                                // before a step: the threads sleep after cfg.spin_us without work
//
// Work is split into chunks; every thread owns a range of them and helps others only if they lag behind. A phase ends when all chunks
// are done, not when all threads have come, so a thread that the operating system took away delays the result by one chunk at most.

#include "cpu_rows.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <time.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::cpu {

constexpr int kMaxMissing = 128;  // experts per mail: as many as a layer can have picks (tokens * top_k), all of them different and missing

struct ExpertShape {
    Fmt f1 = Fmt::kIQ2XXS, f2 = Fmt::kIQ3XXS;
    int k1 = 0;       // width of x
    int hidden = 0;   // width of the hidden layer: rows of gate and of up, columns of down
    int n2 = 0;       // rows of down
    Activation act = Activation::kSwiGLU;
    float limit = std::numeric_limits<float>::quiet_NaN();  // has to be set, start() refuses the default. Which model needs what: offload::Model::act_limit
    const Codebook* book1 = nullptr;  // of f1 and f2; may be null for Q4_K
    const Codebook* book2 = nullptr;
    int max_tokens = 1;               // M of the largest step, at most kMaxRowsX; a mail says how many tokens it has
    // The part of the hidden layer that the CPU computes, in multiples of 256; 0: all of it. A block of 256 hidden values with its rows of gate and up
    // and its columns of down adds to the output independently of the others, so somebody else can do the rest and add both sums.
    int cpu_hidden = 0;
    bool wide = false;                // activations of both matrices with 16 bits instead of 8
    int part() const { return cpu_hidden > 0 ? cpu_hidden : hidden; }
};
// up is null for kReLU2. If gate and up are stacked in one matrix, up = gate + hidden * row_bytes(f1, k1).
struct ExpertWeights { const std::uint8_t *gate, *up, *down; };

struct Ask {
    std::int32_t expert;
    std::uint32_t tokens;          // bit m: token m wants it
    float gate[kMaxRowsX];
};
struct alignas(64) MailHead {
    volatile std::uint64_t header;  // sequence number << 32 | number of experts; written last
    std::int32_t layer, tokens;
    std::int32_t pad[12];
};
// One slot of the ring: MailHead, Ask[kMaxMissing], scale[M][k1 / 32], off[M][k1 / 32], q[M][k1]. off = scale * sum of the 32 integers.
// q: signed bytes, or with ExpertShape::wide int16 in split order (see split64() in cpu_rows.hpp).
// One reply: float out[M][n2], then a line whose first word is the sequence number.
struct RingLayout {
    std::size_t ask, scale, off, q, mail_bytes;
    std::size_t flag, reply_bytes;
};
inline RingLayout ring_layout(const ExpertShape& s) {
    const auto up = [](std::size_t v) { return (v + 63) & ~static_cast<std::size_t>(63); };
    const std::size_t M = static_cast<std::size_t>(s.max_tokens), k = static_cast<std::size_t>(s.k1);
    RingLayout l{};
    l.ask = sizeof(MailHead);
    l.scale = up(l.ask + sizeof(Ask) * kMaxMissing);
    l.off = up(l.scale + M * (k / 32) * 4);
    l.q = up(l.off + M * (k / 32) * 4);
    l.mail_bytes = up(l.q + M * k * (s.wide ? 2 : 1));
    l.flag = up(M * static_cast<std::size_t>(s.n2) * 4);
    l.reply_bytes = l.flag + 64;
    return l;
}
struct Ring {
    std::uint8_t *mail = nullptr, *reply = nullptr;  // slots * mail_bytes and slots * reply_bytes, 64-byte aligned, all zero at the start
    int slots = 0;                                   // a power of two
};

// ============================================================================
// Machine
// ============================================================================
struct Cpu { int id, core, socket, node; };

inline int read_int(const std::string& path, int otherwise) {
    int v = otherwise;
    if (FILE* f = std::fopen(path.c_str(), "r")) {
        if (std::fscanf(f, "%d", &v) != 1) v = otherwise;
        std::fclose(f);
    }
    return v;
}

// New threads inherit the affinity of the thread that starts them. While this object lives, the calling thread may run on every processor of the process
// except `busy` (the cores of an ExpertEngine) and their SMT siblings, so a helper thread started now does not end up on a core that somebody else keeps busy.
class LooseAffinity {
  public:
    explicit LooseAffinity(const std::vector<int>& busy) {
#if defined(__linux__)
        ok_ = pthread_getaffinity_np(pthread_self(), sizeof old_, &old_) == 0;
        cpu_set_t all;
        CPU_ZERO(&all);
        for (int i = 0; i < CPU_SETSIZE; ++i) CPU_SET(i, &all);  // the kernel cuts this down to what the container allows
        for (int c : busy) {
            if (c < 0) continue;
            CPU_CLR(c, &all);
            // "1,7" or "0-1": every number in the line is a processor of the same core, and cores have two of them on x86
            if (FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list").c_str(), "r")) {
                for (int s; std::fscanf(f, "%d%*c", &s) == 1;)
                    if (s >= 0 && s < CPU_SETSIZE) CPU_CLR(s, &all);
                std::fclose(f);
            }
        }
        // If nothing is left (the engine has every core), the thread keeps the affinity it has.
        if (ok_) ok_ = pthread_setaffinity_np(pthread_self(), sizeof all, &all) == 0;
#else
        (void)busy;
#endif
    }
    ~LooseAffinity() {
#if defined(__linux__)
        if (ok_) pthread_setaffinity_np(pthread_self(), sizeof old_, &old_);
#endif
    }
    LooseAffinity(const LooseAffinity&) = delete;
    LooseAffinity& operator=(const LooseAffinity&) = delete;

  private:
#if defined(__linux__)
    cpu_set_t old_;
#endif
    bool ok_ = false;
};

// The logical processors this process may use, one per physical core, also if the calling thread is pinned. Off Linux: numbered through, without knowledge
// of cores.
inline std::vector<Cpu> physical_cores() {
    std::vector<Cpu> out;
    const LooseAffinity loose({});  // sched_getaffinity() answers for the calling thread, not for the process
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &set)) continue;
            const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(i);
            Cpu c = {i, read_int(dir + "/topology/core_id", i), read_int(dir + "/topology/physical_package_id", 0), 0};
            for (int n = 0; n < 16; ++n) {
                if (FILE* f = std::fopen((dir + "/node" + std::to_string(n) + "/cpulist").c_str(), "r")) {
                    c.node = n;
                    std::fclose(f);
                    break;
                }
            }
            bool twin = false;
            for (const Cpu& o : out) twin = twin || (o.core == c.core && o.socket == c.socket);
            if (!twin) out.push_back(c);
        }
    }
#endif
    if (out.empty())
        for (int i = 0; i < static_cast<int>(std::thread::hardware_concurrency()); ++i) out.push_back({i, i, 0, 0});
    return out;
}
// Processors' worth of time that a container may use, or 0 if there is no limit. Spinning threads beyond it get stopped for milliseconds.
inline double cpu_quota() {
    double quota = 0, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {
        if (std::fscanf(f, "%lf %lf", &quota, &period) != 2) quota = 0;
        std::fclose(f);
    } else {
        quota = read_int("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", 0);
        period = read_int("/sys/fs/cgroup/cpu/cpu.cfs_period_us", 0);
    }
    return quota > 0 && period > 0 ? quota / period : 0.0;
}
// Sleeps for a few microseconds instead of spinning. Off Linux the shortest sleep can take 15 ms, so there it spins.
inline void nap(int us) {
#if defined(__linux__)
    static thread_local const bool sharp = prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL) == 0;  // else the kernel adds up to 50 us
    (void)sharp;
    const timespec t = {0, 1000L * us};
    nanosleep(&t, nullptr);
#else
    const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < end) _mm_pause();
#endif
}
inline void pin_this_thread(int cpu) {
    if (cpu < 0) return;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#elif defined(_WIN32)
    if (cpu < 64) SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << cpu);
#endif
}

struct EngineConfig {
    std::vector<int> cpus;      // one thread per entry, pinned to it; -1: not pinned
    int cluster = 8;            // neighbouring threads that share a counter
    int rows2 = 16;             // rows of W2 per chunk
    double spin_us = 20000;     // threads sleep after this time without work. A core that has been idle can be slow for a while: with the governor
                                // "powersave" a Core Ultra 5 245K ran at a sixth of its speed for 20 to 40 ms, a Ryzen 5 5600X needed 2 to 5 ms
    Isa isa = Isa::kNone;       // kNone: the best that the processor has
};
// Threads for one memory node: the physical cores there, less `spare`, at most `most`, and inside the container's quota. spare: what else runs all the time beside the
// gang: the doorbell thread spins (1), exchange and launching thread sleep most of the time (together less than 1, if the latter waits with cudaEventBlockingSync or
// something like it). If all of them together need more than the quota, the kernel stops the WHOLE container again and again: with a quota of 6.7 processors and seven
// spinning threads a decoder on real weights lost a third of its speed, and was faster with two threads in the gang than with four.
inline EngineConfig default_engine_config(int node = 0, int most = 32, int spare = 2) {
    EngineConfig c;
    std::vector<Cpu> all = physical_cores(), here;
    for (const Cpu& x : all)
        if (x.node == node) here.push_back(x);
    if (here.empty()) here = all;
    int n = static_cast<int>(here.size()) - spare;
    const double quota = cpu_quota();
    if (quota > 0) n = std::min(n, static_cast<int>(quota) - spare);
    n = std::max(1, std::min(n, most));
    for (int i = 0; i < n; ++i) c.cpus.push_back(here[static_cast<std::size_t>(i) + (here.size() > static_cast<std::size_t>(n) ? 1 : 0)].id);
    return c;
}

// ============================================================================
// Engine
// ============================================================================
class ExpertEngine {
  public:
    ExpertEngine() = default;
    ExpertEngine(const ExpertEngine&) = delete;
    ExpertEngine& operator=(const ExpertEngine&) = delete;
    ~ExpertEngine() { stop(); }

    // weights[layers * experts] is read, not copied. Returns false if the shape or the processor does not fit.
    bool start(const ExpertShape& s, const ExpertWeights* weights, int layers, int experts, const Ring& ring, const EngineConfig& cfg) {
        return start(std::vector<ExpertShape>(static_cast<std::size_t>(std::max(layers, 0)), s), weights, experts, ring, cfg);
    }
    // One shape per layer: formats, codebooks and the CPU's part may differ from layer to layer; k1, n2, max_tokens, wide and the activation may not.
    // Layers with cpu_hidden < 0 are never asked for.
    bool start(const std::vector<ExpertShape>& shapes, const ExpertWeights* weights, int experts, const Ring& ring, const EngineConfig& cfg) {
        const int layers = static_cast<int>(shapes.size());
        int part = 0, ref = -1;
        for (int l = 0; l < layers; ++l) {
            const ExpertShape& v = shapes[static_cast<std::size_t>(l)];
            if (v.cpu_hidden < 0) continue;
            if (ref < 0) ref = l;
            const ExpertShape& r = shapes[static_cast<std::size_t>(ref)];
            if (!(v.limit > 0.0f) || v.hidden % 256 || v.part() % 256 || v.part() > v.hidden || (v.f1 != Fmt::kQ4K && !v.book1) || (v.f2 != Fmt::kQ4K && !v.book2) || v.k1 != r.k1 || v.n2 != r.n2 || v.max_tokens != r.max_tokens || v.wide != r.wide ||
                v.act != r.act || (v.act == Activation::kSwiGLU) != (weights[static_cast<std::size_t>(l) * experts].up != nullptr))
                return false;
            part = std::max(part, v.part());
        }
        if (ref < 0) return false;
        const ExpertShape s = shapes[static_cast<std::size_t>(ref)];
        isa_ = cfg.isa == Isa::kNone ? best_isa() : cfg.isa;
        if (running_ || isa_ == Isa::kNone || cfg.cpus.empty() || s.k1 % 256 || s.n2 % cfg.rows2 || cfg.rows2 % 2 || cfg.rows2 > kMaxRows2 || s.max_tokens < 1 || s.max_tokens > kMaxRowsX ||
            ring.slots < 2 || (ring.slots & (ring.slots - 1))) {
            return false;
        }
        shapes_ = shapes;
        shape_ = s;
        most_ = part;
        weights_ = weights;
        layers_ = layers;
        experts_ = experts;
        ring_ = ring;
        cfg_ = cfg;
        lay_ = ring_layout(s);
        threads_ = static_cast<int>(cfg.cpus.size());
        clusters_ = (threads_ + cfg.cluster - 1) / cfg.cluster;
        claim_ = std::vector<Line>(static_cast<std::size_t>(threads_));
        done_ = std::vector<Line>(static_cast<std::size_t>(clusters_));
        const std::size_t cells = static_cast<std::size_t>(kMaxMissing) * s.max_tokens;
        hq_.assign(cells * most_ * (s.wide ? 2 : 1) + 64, 0);
        hs_.assign(cells * (most_ / 32) + 16, 0.0f);
        ho_ = hs_;
        halt_ = false;
        running_ = true;
        ready_ = 0;
        for (int t = 0; t < threads_; ++t) pool_.emplace_back([this, t] { serve(t); });
        // Not before every thread runs on its own core.
        while (ready_.load() < threads_) std::this_thread::sleep_for(std::chrono::microseconds(50));
        return true;
    }
    void stop() {
        if (!running_) return;
        halt_ = true;
        wake();
        for (std::thread& t : pool_) t.join();
        pool_.clear();
        running_ = false;
    }
    void wake() {
        {
            std::lock_guard<std::mutex> hold(lock_);
            ++calls_;
        }
        bell_.notify_all();
    }
    int threads() const { return threads_; }
    Isa isa() const { return isa_; }
    // For tests: the quantised hidden layer of the last answer (8 bits), expert e of the mail, its slot-th token.
    const std::int8_t* hidden_q(int e, int slot) const { return hidden_rows() + (static_cast<std::size_t>(e) * shape_.max_tokens + slot) * shape_.part(); }
    const float* hidden_scale(int e, int slot) const { return &hs_[(static_cast<std::size_t>(e) * shape_.max_tokens + slot) * (shape_.part() / 32)]; }

  private:
    static constexpr int kMaxRows2 = 64;
    struct alignas(64) Line { std::atomic<std::uint64_t> v{0}; Line() = default; Line(const Line&) {} };

    std::int8_t* hidden_rows() const { return reinterpret_cast<std::int8_t*>((reinterpret_cast<std::uintptr_t>(hq_.data()) + 63) & ~static_cast<std::uintptr_t>(63)); }
    const std::uint8_t* mail(std::uint32_t seq) const { return ring_.mail + (seq & (ring_.slots - 1)) * lay_.mail_bytes; }
    std::uint8_t* reply(std::uint32_t seq) const { return ring_.reply + (seq & (ring_.slots - 1)) * lay_.reply_bytes; }

    // A counter word is phase << 16 | value. Phases only grow; a word of an older phase counts as untouched.
    // Next chunk out of thread v's range, -1 if it has none left, -2 if the phase is over.
    int claim(int v, std::uint64_t phase, int chunks) {
        const int begin = static_cast<int>(static_cast<std::int64_t>(chunks) * v / threads_), end = static_cast<int>(static_cast<std::int64_t>(chunks) * (v + 1) / threads_);
        std::atomic<std::uint64_t>& word = claim_[static_cast<std::size_t>(v)].v;
        std::uint64_t old = word.load(std::memory_order_acquire);
        for (;;) {
            if ((old >> 16) > phase) return -2;
            const int i = (old >> 16) == phase ? static_cast<int>(old & 0xFFFF) : begin;
            if (i >= end) return -1;
            if (word.compare_exchange_weak(old, phase << 16 | static_cast<std::uint64_t>(i + 1), std::memory_order_acq_rel)) return i;
        }
    }
    void add_done(int t, std::uint64_t phase, int n) {
        std::atomic<std::uint64_t>& word = done_[static_cast<std::size_t>(t / cfg_.cluster)].v;
        std::uint64_t old = word.load(std::memory_order_relaxed);
        // A thread that comes late, when its phase is long over, must not put an old number over a newer one: the others would wait for that one forever.
        while ((old >> 16) <= phase && !word.compare_exchange_weak(old, ((old >> 16) == phase ? old : phase << 16) + static_cast<std::uint64_t>(n), std::memory_order_acq_rel)) {}
    }
    bool complete(std::uint64_t phase, int chunks) const {
        int n = 0;
        for (const Line& l : done_) {
            const std::uint64_t v = l.v.load(std::memory_order_acquire);
            if ((v >> 16) > phase) return true;
            if ((v >> 16) == phase) n += static_cast<int>(v & 0xFFFF);
        }
        return n == chunks;
    }
    // Returns true if this thread did the last chunk.
    template <class F>
    bool run_phase(int t, std::uint64_t phase, int chunks, const F& f) {
        int mine = 0, i;
        while ((i = claim(t, phase, chunks)) >= 0) {
            f(i);
            ++mine;
        }
        if (i == -2) return false;
        if (mine) add_done(t, phase, mine);
        if (complete(phase, chunks)) return mine > 0;
        for (;;) {
            const std::uint64_t since = __rdtsc();
            do {
                _mm_pause();
                if (complete(phase, chunks)) return false;
            } while (__rdtsc() - since < 6000);  // about 2 us: longer than a chunk, so somebody is late
            if (halt_.load(std::memory_order_relaxed)) return false;
            for (int k = 1; k < threads_; ++k) {
                const int v = (t + k) % threads_;
                while ((i = claim(v, phase, chunks)) >= 0) {
                    f(i);
                    add_done(t, phase, 1);
                    if (complete(phase, chunks)) return true;
                }
                if (i == -2) return false;
            }
        }
    }

    void answer(int t, std::uint32_t seq, int count) {
        const std::uint8_t* m = mail(seq);
        const MailHead* head = reinterpret_cast<const MailHead*>(m);
        const Ask* ask = reinterpret_cast<const Ask*>(m + lay_.ask);
        const int M = head->tokens, layer = head->layer;
        if (layer < 0 || layer >= layers_ || M < 1 || M > shape_.max_tokens || count < 1 || count > kMaxMissing) return;  // a mail that is being overwritten: this thread comes far too late
        const ExpertShape& mine = shapes_[static_cast<std::size_t>(layer)];
        const int hidden = mine.part(), k1 = shape_.k1, n2 = shape_.n2;
        const Codebook none{};
        const Codebook &book1 = mine.book1 ? *mine.book1 : none, &book2 = mine.book2 ? *mine.book2 : none;
        const std::size_t rb1 = row_bytes(mine.f1, k1), rb2 = row_bytes(mine.f2, mine.hidden);
        const ExpertWeights* weights = weights_ + static_cast<std::size_t>(layer) * experts_;
        struct Todo {
            ExpertWeights w;
            int n;
            int token[kMaxRowsX];
        } todo[kMaxMissing];
        for (int e = 0; e < count; ++e) {
            todo[e].w = weights[ask[e].expert];
            todo[e].n = 0;
            for (int j = 0; j < M; ++j)
                if (ask[e].tokens >> j & 1u) todo[e].token[todo[e].n++] = j;
        }
        const auto cell = [&](int e, int slot) { return static_cast<std::size_t>(e) * shape_.max_tokens + slot; };
        std::int8_t* hq = hidden_rows();
        std::int16_t* hw = reinterpret_cast<std::int16_t*>(hq);  // the same memory, if wide

        // Phase 1: 32 rows of gate and the same 32 of up, activation and one block of Q8_1 for every token that wants the expert.
        const int units = hidden / 32;
        run_phase(t, 2ULL * seq, count * units, [&](int i) {
            const int e = i / units, j = i % units, n = todo[e].n;
            ActRows x = {};
            alignas(64) float g[kMaxRowsX][32], u[kMaxRowsX][32];
            float *gp[kMaxRowsX], *up[kMaxRowsX];
            for (int s = 0; s < n; ++s) {
                const std::size_t row = static_cast<std::size_t>(todo[e].token[s]);
                if (shape_.wide) x.w[s] = reinterpret_cast<const std::int16_t*>(m + lay_.q) + row * k1;
                else x.q[s] = reinterpret_cast<const std::int8_t*>(m + lay_.q) + row * k1;
                x.scale[s] = reinterpret_cast<const float*>(m + lay_.scale) + row * (k1 / 32);
                x.off[s] = reinterpret_cast<const float*>(m + lay_.off) + row * (k1 / 32);
                gp[s] = g[s];
                up[s] = u[s];
            }
            rows(isa_, mine.f1, todo[e].w.gate + 32 * j * rb1, 32, k1, x, n, book1, gp);
            if (todo[e].w.up) rows(isa_, mine.f1, todo[e].w.up + 32 * j * rb1, 32, k1, x, n, book1, up);
            for (int s = 0; s < n; ++s) {
                const std::size_t c = cell(e, s);
                activate32(shape_.act, shape_.limit, g[s], u[s], hq + c * hidden + 32 * j, &hs_[c * units + j], &ho_[c * units + j], shape_.wide ? hw + c * hidden + 64 * (j / 2) : nullptr, j % 2 == 0);
            }
        });

        if (halt_.load(std::memory_order_relaxed)) return;  // the phase may have been left early: no answer

        // Phase 2: a few rows of down for all experts, summed with their gates.
        std::uint8_t* r = reply(seq);
        const int step = cfg_.rows2;
        const bool last = run_phase(t, 2ULL * seq + 1, n2 / step, [&](int i) {
            alignas(64) float y[kMaxRowsX][kMaxRows2], sum[kMaxRowsX][kMaxRows2];
            float* yp[kMaxRowsX];
            for (int s = 0; s < kMaxRowsX; ++s) yp[s] = y[s];
            std::memset(sum, 0, sizeof sum);
            for (int e = 0; e < count; ++e) {
                ActRows x = {};
                for (int s = 0; s < todo[e].n; ++s) {
                    const std::size_t c = cell(e, s);
                    if (shape_.wide) x.w[s] = hw + c * hidden;
                    else x.q[s] = hq + c * hidden;
                    x.scale[s] = &hs_[c * units];
                    x.off[s] = &ho_[c * units];
                }
                rows(isa_, mine.f2, todo[e].w.down + static_cast<std::size_t>(i) * step * rb2, step, hidden, x, todo[e].n, book2, yp, rb2);
                for (int s = 0; s < todo[e].n; ++s) {
                    const float w = ask[e].gate[todo[e].token[s]];
                    float* to = sum[todo[e].token[s]];
                    for (int n = 0; n < step; ++n) to[n] += w * y[s][n];
                }
            }
            for (int j = 0; j < M; ++j) std::memcpy(reinterpret_cast<float*>(r) + static_cast<std::size_t>(j) * n2 + static_cast<std::size_t>(i) * step, sum[j], static_cast<std::size_t>(step) * 4);
        });

        if (halt_.load(std::memory_order_relaxed)) return;
        // The thread that did the last chunk rings. If it was taken away right now, somebody else does it after a moment.
        std::atomic<std::uint32_t>* flag = reinterpret_cast<std::atomic<std::uint32_t>*>(r + lay_.flag);
        const std::uint64_t since = __rdtsc();
        while (!last && static_cast<std::int32_t>(flag->load(std::memory_order_acquire) - seq) < 0 && __rdtsc() - since < 3000) _mm_pause();
        std::uint32_t old = flag->load(std::memory_order_relaxed);
        while (static_cast<std::int32_t>(old - seq) < 0 && !flag->compare_exchange_weak(old, seq, std::memory_order_acq_rel)) {}
    }

    void serve(int t) {
        using Clock = std::chrono::steady_clock;
        pin_this_thread(cfg_.cpus[static_cast<std::size_t>(t)]);
        std::this_thread::yield();
        ++ready_;
        std::uint32_t next = 1;
        std::uint64_t heard = 0;
        Clock::time_point busy = Clock::now();
        for (;;) {
            const volatile std::uint64_t* header = &reinterpret_cast<const MailHead*>(mail(next))->header;
            std::uint64_t h = *header;
            for (int spins = 0; static_cast<std::uint32_t>(h >> 32) != next; h = *header) {
                // A thread that was away for longer than the ring finds a newer number there and goes on from it.
                const std::uint32_t seen = static_cast<std::uint32_t>(h >> 32);
                if (seen != 0 && static_cast<std::int32_t>(seen - next) > 0) {
                    next = seen;
                    break;
                }
                _mm_pause();
                if (++spins < 256) continue;
                spins = 0;
                if (halt_.load(std::memory_order_relaxed)) return;
                if (std::chrono::duration<double, std::micro>(Clock::now() - busy).count() < cfg_.spin_us) continue;
                std::unique_lock<std::mutex> hold(lock_);
                bell_.wait_for(hold, std::chrono::milliseconds(2), [&] { return calls_ != heard || halt_.load(); });
                if (calls_ != heard) busy = Clock::now();
                heard = calls_;
            }
            if (static_cast<std::uint32_t>(h >> 32) != next) continue;
            std::atomic_thread_fence(std::memory_order_acquire);
            answer(t, next, static_cast<int>(h & 0xFFFFFFFFu));
            ++next;
            busy = Clock::now();
        }
    }

    std::vector<ExpertShape> shapes_;  // [layers]
    ExpertShape shape_;                // of the first layer with a CPU part: everything that is the same in all layers
    int most_ = 0;                     // hidden values of the largest CPU part
    const ExpertWeights* weights_ = nullptr;
    int layers_ = 0, experts_ = 0, threads_ = 0, clusters_ = 0;
    Ring ring_;
    RingLayout lay_{};
    EngineConfig cfg_;
    Isa isa_ = Isa::kNone;
    std::vector<Line> claim_, done_;
    std::vector<std::int8_t> hq_;
    std::vector<float> hs_, ho_;
    std::vector<std::thread> pool_;
    std::mutex lock_;
    std::condition_variable bell_;
    std::uint64_t calls_ = 0;
    std::atomic<bool> halt_{false};
    std::atomic<int> ready_{0};
    bool running_ = false;
};

}  // namespace strata::cpu
