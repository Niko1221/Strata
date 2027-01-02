// ncsy_serve.cpp - see ncsy_serve.hpp
#include "ncsy_serve.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <random>
#include <unordered_set>

// ncx_vision_img.cpp (linked via ncsy_vision_cpu): image file -> normalised [3,H,W] float for the Pixtral encoder.
bool ncx_load_image_rgb(const std::string& path, int target_h, int target_w, std::vector<float>& chw,
                        int* out_h = nullptr, int* out_w = nullptr, int max_side = 1540);

namespace ncsy {

namespace {

uint64_t ncsy_random_seed() {
    static std::atomic<uint64_t> counter{0};
    uint64_t x = 0;
    try {
        std::random_device rd;
        x = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    const uint64_t t = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed) + 1;
    x ^= t ^ (seq * 0x9e3779b97f4a7c15ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

struct Ckpt {
    std::vector<int> toks;      // tokens covered by the state (size == past)
    std::vector<float> blob;    // per GDP layer: ssm state, conv tails
    bool has_mtp = false;       // true when MTP h_prev + 8K INT8 KV ring snapshot is valid at toks.size()
    int mtp_mpos = 0, mtp_mpos_lo = 0;
    std::vector<float> mtp_h_prev;
    std::vector<int8_t> mtp_kc, mtp_vc;
    std::vector<float> mtp_ks, mtp_vs;
    uint64_t used = 0;
};

constexpr size_t kSsm = 24 * 64 * 128, kPrev = 3 * 16896;

// Image files arrive as percent-encoded paths (image=<path> in the GEN line); the wrapper writes uploads to files.
static std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == (char)37 && i + 2 < s.size() && std::isxdigit((unsigned char)s[i + 1]) && std::isxdigit((unsigned char)s[i + 2])) {
            o.push_back((char)std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else o.push_back(s[i]);
    }
    return o;
}

void ckpt_save(Engine& e, Ckpt& c, bool save_mtp) {
    const size_t n = e.gdp_S.size();
    c.blob.resize(n * (kSsm + kPrev));
    for (size_t i = 0; i < n; ++i) {
        float* b = c.blob.data() + i * (kSsm + kPrev);
        e.q.memcpy(b, e.gdp_S[i], kSsm * 4);
        e.q.memcpy(b + kSsm, e.gdp_prev[i], kPrev * 4);
    }
    c.has_mtp = save_mtp && e.mtp.loaded;
    if (c.has_mtp) {
        c.mtp_mpos = e.mtp.mpos;
        c.mtp_mpos_lo = e.mtp.mpos_lo;
        const size_t W = static_cast<size_t>(e.mtp.W_mtp);
        c.mtp_h_prev.resize(static_cast<size_t>(e.D));
        c.mtp_kc.resize(W * 256);
        c.mtp_vc.resize(W * 256);
        c.mtp_ks.resize(W);
        c.mtp_vs.resize(W);
        e.q.memcpy(c.mtp_h_prev.data(), e.mtp.h_prev, static_cast<size_t>(e.D) * 4);
        e.q.memcpy(c.mtp_kc.data(), e.mtp.kc_i8, W * 256);
        e.q.memcpy(c.mtp_vc.data(), e.mtp.vc_i8, W * 256);
        e.q.memcpy(c.mtp_ks.data(), e.mtp.ks_f32, W * 4);
        e.q.memcpy(c.mtp_vs.data(), e.mtp.vs_f32, W * 4);
    }
    e.q.wait();
}

void ckpt_restore(Engine& e, const Ckpt& c) {
    e.complete_active_promos();
    e.qc.wait();
    const size_t n = e.gdp_S.size();
    for (size_t i = 0; i < n; ++i) {
        const float* b = c.blob.data() + i * (kSsm + kPrev);
        e.q.memcpy(e.gdp_S[i], b, kSsm * 4);
        e.q.memcpy(e.gdp_prev[i], b + kSsm, kPrev * 4);
    }
    if (c.has_mtp && e.mtp.loaded) {
        const size_t W = static_cast<size_t>(e.mtp.W_mtp);
        e.mtp.mpos = c.mtp_mpos;
        e.mtp.mpos_lo = c.mtp_mpos_lo;
        e.q.memcpy(e.mtp.h_prev, c.mtp_h_prev.data(), static_cast<size_t>(e.D) * 4);
        e.q.memcpy(e.mtp.kc_i8, c.mtp_kc.data(), W * 256);
        e.q.memcpy(e.mtp.vc_i8, c.mtp_vc.data(), W * 256);
        e.q.memcpy(e.mtp.ks_f32, c.mtp_ks.data(), W * 4);
        e.q.memcpy(e.mtp.vs_f32, c.mtp_vs.data(), W * 4);
    }
    e.q.wait();
    e.past = static_cast<int>(c.toks.size());
    if (e.kv_stream_on) e.kv_stream_rewind(e.past);
    if (!e.slots.empty()) e.slots[static_cast<size_t>(e.bound_slot)].past = e.past;
}

void ckpt_save_slot(Engine& e, int s, Ckpt& c) {
    const auto& st = e.slots[static_cast<size_t>(s)];
    const size_t n = st.gdp_S.size();
    c.blob.resize(n * (kSsm + kPrev));
    for (size_t i = 0; i < n; ++i) {
        float* b = c.blob.data() + i * (kSsm + kPrev);
        e.q.memcpy(b, st.gdp_S[i], kSsm * 4);
        e.q.memcpy(b + kSsm, st.gdp_prev[i], kPrev * 4);
    }
    c.has_mtp = false;
    e.q.wait();
}

void ckpt_restore_slot(Engine& e, int s, const Ckpt& c) {
    auto& st = e.slots[static_cast<size_t>(s)];
    const size_t n = st.gdp_S.size();
    for (size_t i = 0; i < n; ++i) {
        const float* b = c.blob.data() + i * (kSsm + kPrev);
        e.q.memcpy(st.gdp_S[i], b, kSsm * 4);
        e.q.memcpy(st.gdp_prev[i], b + kSsm, kPrev * 4);
    }
    e.q.wait();
    st.past = static_cast<int>(c.toks.size());
    if (s == e.bound_slot) e.past = st.past;
}

// Opt-in 2-stage micro-batch pipelined prefill for dual-GPU SYCL (NCSY_PIPE_PP=1).
// Default is OFF to preserve the existing serial path until validated by ABBA measurements.
bool pipe_pp_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("NCSY_PIPE_PP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// Wall-clock ms budget per pipelined prefill slice when DECODE slots are parked (NCSY_PIPE_SLICE_MS, default 4000; 0 = unlimited).
double pipe_slice_ms() {
    static const double ms = []() {
        const char* v = std::getenv("NCSY_PIPE_SLICE_MS");
        if (!v) return 4000.0;
        return std::max(0.0, std::atof(v));
    }();
    return ms;
}

// Solo-decode DMTP-5 in --parallel > 1 mode (default ON when DMTP-5 drafter is loaded; NCSY_SOLO_MTP=0 opts out).
// Uses DMTP-5 whenever exactly 1 slot is decoding (B == 1) and seamlessly falls back to batched decode for B >= 2.
bool solo_mtp_enabled() {
    static const bool on = []() {
        const char* v = std::getenv("NCSY_SOLO_MTP");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

int choose_pipe_chunk(int rem, int max_ch) {
    static const int env_ch = []() {
        const char* v = std::getenv("NCSY_PIPE_CHUNK");
        return v ? std::atoi(v) : 0;
    }();
    if (env_ch > 0) return std::max(64, std::min(env_ch, max_ch));
    if (rem >= 8192) return std::min(max_ch, 2048);
    if (rem >= 4096) return std::min(max_ch, 1024);
    if (rem >= 1536) return std::min(max_ch, 512);
    return std::min(max_ch, 256);
}

// Double-buffered pinned USM host staging for GPU0 -> GPU1 activation handoff (falls back to pageable vector).
struct PinnedStageBuf {
    sycl::queue* owner_q = nullptr;
    size_t elems = 0;
    float* p[2] = {nullptr, nullptr};
    std::vector<float> fb[2];

    void init(sycl::queue& q, size_t n_elems, int n_slots = 2) {
        release();
        owner_q = &q;
        elems = n_elems;
        for (int i = 0; i < n_slots && i < 2; ++i) {
            try {
                p[i] = sycl::malloc_host<float>(n_elems, q);
            } catch (...) {
                p[i] = nullptr;
            }
            if (!p[i]) fb[i].resize(n_elems);
        }
    }
    void release() {
        for (int i = 0; i < 2; ++i) {
            if (p[i] && owner_q) {
                try { sycl::free(p[i], *owner_q); } catch (...) {}
            }
            p[i] = nullptr;
            fb[i].clear();
        }
        owner_q = nullptr;
        elems = 0;
    }
    ~PinnedStageBuf() { release(); }
    float* data(int slot = 0) { return p[slot] ? p[slot] : fb[slot].data(); }
};

// Runs causal prefill chunks [done..n) across GPU0 (producer / main thread) and GPU1 (consumer / worker thread)
// overlapped via a 2-slot pinned ring buffer. Both GPUs finish in lockstep at the exact same token count.
void prefill_dual_pipelined(
    Engine& e0,
    Engine& e1,
    PinnedStageBuf& stage,
    const std::vector<int32_t>& ids,
    int n,
    int done_start,
    int& next_cp,
    bool prefix_cache,
    const std::function<bool()>& should_stop,
    const std::function<std::unique_ptr<Ckpt>(int done_after)>& on_ckpt0,
    const std::function<void(int chunk_start, int chunk_len, bool last, std::unique_ptr<Ckpt> ck0)>& on_chunk_done) {
    struct PipeItem {
        bool ready = false;
        int start = 0;
        int len = 0;
        bool last = false;
        std::unique_ptr<Ckpt> ck0;
    };
    PipeItem ring[2];
    std::mutex mu;
    std::condition_variable cv;
    bool prod_done = false;
    bool cons_failed = false;
    std::exception_ptr cons_err;

    std::thread worker([&]() {
        try {
            int slot = 0;
            for (;;) {
                int start = 0, len = 0;
                bool last = false;
                std::unique_ptr<Ckpt> ck0;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return ring[slot].ready || prod_done; });
                    if (!ring[slot].ready && prod_done) break;
                    start = ring[slot].start;
                    len = ring[slot].len;
                    last = ring[slot].last;
                    ck0 = std::move(ring[slot].ck0);
                }
                e1.forward_stage1(stage.data(slot), len, nullptr, last ? 1 : 0, last);
                if (len <= 8 || last) e1.sync();
                on_chunk_done(start, len, last, std::move(ck0));
                {
                    std::lock_guard<std::mutex> lk(mu);
                    ring[slot].ready = false;
                }
                cv.notify_all();
                slot ^= 1;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            cons_err = std::current_exception();
            cons_failed = true;
            cv.notify_all();
        }
    });

    const int max_ch = std::min(e0.CH, e1.CH);
    const int micro_ch = choose_pipe_chunk(n - done_start, max_ch);
    int cur_done = done_start;
    int slot = 0;
    std::exception_ptr prod_err;
    try {
        while (cur_done < n) {
            if (should_stop && should_stop()) break;
            int c = std::min(micro_ch, n - cur_done);
            if (prefix_cache) {
                const int to4k = next_cp - cur_done;
                if (to4k > 0 && to4k < c) c = to4k;
            }
            const bool last = (cur_done + c == n);
            const bool want_cp = prefix_cache && !last && (cur_done + c >= next_cp);
            if (want_cp) next_cp = ((cur_done + c) / 4096 + 1) * 4096;

            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !ring[slot].ready || cons_failed; });
                if (cons_failed) break;
            }
            e0.forward_stage0(ids.data() + cur_done, c, stage.data(slot));
            std::unique_ptr<Ckpt> ck0;
            if (want_cp && on_ckpt0) ck0 = on_ckpt0(cur_done + c);
            {
                std::lock_guard<std::mutex> lk(mu);
                ring[slot].start = cur_done;
                ring[slot].len = c;
                ring[slot].last = last;
                ring[slot].ck0 = std::move(ck0);
                ring[slot].ready = true;
            }
            cv.notify_all();
            cur_done += c;
            slot ^= 1;
        }
    } catch (...) {
        prod_err = std::current_exception();
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        prod_done = true;
    }
    cv.notify_all();
    worker.join();
    if (prod_err) std::rethrow_exception(prod_err);
    if (cons_err) std::rethrow_exception(cons_err);
}

size_t lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    const size_t n = std::min(std::min(a.size(), b.size()), lim);
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// host fallback sampler over one full logits row (temperature, top_k, top_p, min_p), deterministic lower-id-first tie breaking
int sample_cpu(const float* lg, int V, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    auto safe_lg = [&](int i) {
        const float v = lg[static_cast<size_t>(i)];
        return std::isfinite(v) ? v : -3.4e38f;
    };
    std::vector<int> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[static_cast<size_t>(i)] = i;
    const int n_sort = std::min(V, NC);
    std::partial_sort(idx.begin(), idx.begin() + n_sort, idx.end(), [&](int a, int b) {
        const float va = safe_lg(a), vb = safe_lg(b);
        return va > vb || (va == vb && a < b);
    });
    int n = n_sort;
    if (top_k > 0) n = std::min(n, top_k);
    double p[512];
    const double mx = safe_lg(idx[0]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = std::exp((safe_lg(idx[static_cast<size_t>(i)]) - mx) / temp);
        sum += p[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    for (int i = 0; i < n; ++i) p[i] /= sum;
    int keep = n;
    if (min_p > 0.f) { for (int i = 0; i < n; ++i) if (p[i] < static_cast<double>(min_p) * p[0]) { keep = i; break; } }
    if (keep < 1) keep = 1;
    if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += p[i]; if (c >= static_cast<double>(top_p)) { keep = i + 1; break; } } }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    const double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    double c = 0.0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (r <= c) return idx[static_cast<size_t>(i)]; }
    return idx[0];
}

// host sampler over GPU-filtered candidates (deterministic lower-id-first tie breaking)
int sample_cands(LogitCand* cands, int cnt, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    const int n_sort = std::min(cnt, (top_k > 0 ? std::min(NC, top_k) : NC));
    auto cmp = [](const LogitCand& a, const LogitCand& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    if (cnt > n_sort) std::partial_sort(cands, cands + n_sort, cands + cnt, cmp);
    else std::sort(cands, cands + cnt, cmp);
    const int n = n_sort;
    double p[512];
    const double mx = cands[0].val;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        p[i] = std::exp((cands[i].val - mx) / temp);
        sum += p[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cands[0].id;
    for (int i = 0; i < n; ++i) p[i] /= sum;
    int keep = n;
    if (min_p > 0.f) { for (int i = 0; i < n; ++i) if (p[i] < static_cast<double>(min_p) * p[0]) { keep = i; break; } }
    if (keep < 1) keep = 1;
    if (top_p < 1.0f) { double c = 0.0; for (int i = 0; i < keep; ++i) { c += p[i]; if (c >= static_cast<double>(top_p)) { keep = i + 1; break; } } }
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return cands[0].id;
    const double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    double c = 0.0;
    for (int i = 0; i < keep; ++i) { c += p[i]; if (r <= c) return cands[i].id; }
    return cands[0].id;
}

struct GpuSampler {
    bool gpu_on = true;
    bool ok = false;
    int V = 0;
    float* d_part_max = nullptr;
    float* d_max = nullptr;
    uint32_t* d_hist = nullptr;
    float* d_cut = nullptr;
    SamplePack* d_pack = nullptr;
    LogitCand* d_ovf = nullptr;
    SamplePack* h_pack = nullptr;   // pinned
    LogitCand* h_ovf = nullptr;     // pinned [kSampleMaxCand]
    float* h_row = nullptr;         // pinned [V] fallback staging buffer

    void init(Engine& e) {
        V = e.V;
        gpu_on = !std::getenv("NCSY_GPU_SAMPLE") || std::atoi(std::getenv("NCSY_GPU_SAMPLE")) != 0;
        try {
            h_row = static_cast<float*>(sycl::malloc_host(static_cast<size_t>(V) * sizeof(float), e.q));
            if (gpu_on) {
                d_part_max = sycl::malloc_device<float>(static_cast<size_t>(kSampleMaxRows) * 32u, e.q);
                d_max = sycl::malloc_device<float>(kSampleMaxRows, e.q);
                d_hist = sycl::malloc_device<uint32_t>(static_cast<size_t>(kSampleMaxRows) * 256u, e.q);
                d_cut = sycl::malloc_device<float>(kSampleMaxRows, e.q);
                d_pack = sycl::malloc_device<SamplePack>(1, e.q);
                d_ovf = sycl::malloc_device<LogitCand>(static_cast<size_t>(kSampleMaxRows) * kSampleMaxCand, e.q);
                h_pack = static_cast<SamplePack*>(sycl::malloc_host(sizeof(SamplePack), e.q));
                h_ovf = static_cast<LogitCand*>(sycl::malloc_host(static_cast<size_t>(kSampleMaxCand) * sizeof(LogitCand), e.q));
                ok = d_part_max && d_max && d_hist && d_cut && d_pack && d_ovf && h_pack && h_ovf;
            }
        } catch (...) {
            ok = false;
        }
    }

    static float filter_offset(float temp, float top_p, float min_p) {
        const float minp_off = (min_p > 0.f) ? (temp * std::log(min_p) - 1e-4f) : -1e30f;
        return (top_p >= 1.0f && min_p > 0.f)
            ? minp_off
            : (min_p > 0.f ? std::min(minp_off, -16.0f * temp) : -16.0f * temp);
    }

    // Prepare GPU-filtered candidates for `rows` rows [0..rows-1] of e.logits in one batch + one sync.
    bool prepare_batch(Engine& e, int rows, float temp, float top_p, float min_p, int top_k) {
        if (!gpu_on || !ok || rows <= 0 || rows > kSampleMaxRows) return false;
        const float offset = filter_offset(temp, top_p, min_p);
        filter_logits_rows(e.q, e.logits, V, rows, offset, top_k, d_part_max, d_max, d_hist, d_cut, d_pack, d_ovf);
        // Copy cnt[0..7] + head[0..rows-1][0..63] in ONE tiny D2H memcpy + ONE wait!
        const size_t copy_bytes = offsetof(SamplePack, head) + static_cast<size_t>(rows) * sizeof(LogitCand) * kSampleHeadCand;
        e.q.memcpy(h_pack, d_pack, copy_bytes).wait();
        return true;
    }

    // Sample row `r` after prepare_batch(), falling back losslessly to pinned CPU row on overflow.
    int sample_prepared_row(Engine& e, int r, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        const int cnt = h_pack->cnt[r];
        if (cnt > 0 && cnt <= kSampleHeadCand) {
            return sample_cands(h_pack->head[r], cnt, temp, top_p, min_p, top_k, rng);
        }
        if (cnt > kSampleHeadCand && cnt <= kSampleMaxCand) {
            std::memcpy(h_ovf, h_pack->head[r], static_cast<size_t>(kSampleHeadCand) * sizeof(LogitCand));
            const int rem = cnt - kSampleHeadCand;
            e.q.memcpy(h_ovf + kSampleHeadCand, d_ovf + static_cast<size_t>(r) * kSampleMaxCand + kSampleHeadCand,
                       static_cast<size_t>(rem) * sizeof(LogitCand)).wait();
            return sample_cands(h_ovf, cnt, temp, top_p, min_p, top_k, rng);
        }
        return sample_row_cpu(e, r, temp, top_p, min_p, top_k, rng);
    }

    int sample_row_cpu(Engine& e, int r, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        if (h_row) {
            e.q.memcpy(h_row, e.logits + static_cast<size_t>(r) * V, static_cast<size_t>(V) * sizeof(float)).wait();
            return sample_cpu(h_row, V, temp, top_p, min_p, top_k, rng);
        }
        std::vector<float> tmp(static_cast<size_t>(V));
        e.q.memcpy(tmp.data(), e.logits + static_cast<size_t>(r) * V, static_cast<size_t>(V) * sizeof(float)).wait();
        return sample_cpu(tmp.data(), V, temp, top_p, min_p, top_k, rng);
    }

    int sample_one(Engine& e, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        if (prepare_batch(e, 1, temp, top_p, min_p, top_k)) {
            return sample_prepared_row(e, 0, temp, top_p, min_p, top_k, rng);
        }
        return sample_row_cpu(e, 0, temp, top_p, min_p, top_k, rng);
    }

    int sample_one_at(Engine& e, int row, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
        if (gpu_on && ok && row >= 0) {
            const float offset = filter_offset(temp, top_p, min_p);
            filter_logits_rows(e.q, e.logits + static_cast<size_t>(row) * V, V, 1, offset, top_k,
                               d_part_max, d_max, d_hist, d_cut, d_pack, d_ovf);
            const size_t copy_bytes = offsetof(SamplePack, head) + sizeof(LogitCand) * kSampleHeadCand;
            e.q.memcpy(h_pack, d_pack, copy_bytes).wait();
            const int cnt = h_pack->cnt[0];
            if (cnt > 0 && cnt <= kSampleHeadCand) {
                return sample_cands(h_pack->head[0], cnt, temp, top_p, min_p, top_k, rng);
            }
            if (cnt > kSampleHeadCand && cnt <= kSampleMaxCand) {
                std::memcpy(h_ovf, h_pack->head[0], static_cast<size_t>(kSampleHeadCand) * sizeof(LogitCand));
                const int rem = cnt - kSampleHeadCand;
                e.q.memcpy(h_ovf + kSampleHeadCand, d_ovf + kSampleHeadCand,
                           static_cast<size_t>(rem) * sizeof(LogitCand)).wait();
                return sample_cands(h_ovf, cnt, temp, top_p, min_p, top_k, rng);
            }
        }
        return sample_row_cpu(e, row, temp, top_p, min_p, top_k, rng);
    }
};

struct Queue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> cmds;
    bool eof = false;
    // STOP cancels the GEN it follows: stop_for = number of GEN lines queued when the STOP arrived (a later GEN has a higher number and is not cancelled)
    std::atomic<uint64_t> stop_for{0};
};

}  // namespace

int run_serve(Engine& e, const ServeOpts& so) {
    // the reader thread is detached (it can sit in getline after QUIT), so the queue lives as long as the longer of the two
    const std::shared_ptr<Queue> qp = std::make_shared<Queue>();
    Queue& q = *qp;
    std::thread rd([qp]() {
        Queue& q = *qp;
        uint64_t nq = 0;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") { q.stop_for.store(nq); continue; }
            if (ln.rfind("GEN ", 0) == 0) ++nq;
            { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
            q.cv.notify_one();
            if (ln == "QUIT" || ln == "EXIT") { q.stop_for.store(UINT64_MAX); break; }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    rd.detach();

    const int V = e.V;
    const int tmax = e.CH;
    const bool serve_mtp = e.mtp.loaded && e.o.spec;
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=%d prefix_cache=%d\n",
                V, tmax, e.n_resident, static_cast<int>(e.ents.size()), e.n_resident, static_cast<int>(e.ents.size()), static_cast<int>((e.ram_bytes + e.page_bytes) >> 20), serve_mtp ? 1 : 0, e.has_vision() ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e.o.max_ctx);
    std::fflush(stdout);

    std::vector<Ckpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    uint64_t clock = 0;
    e.reset();
    GpuSampler gsampler;
    gsampler.init(e);
    bool no_ckpt = false;  // per-request: image requests neither reuse nor save checkpoints (v1)
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size()) cks.erase(cks.begin() + static_cast<long>(i)); else ++i;
        }
    };
    auto add_ckpt = [&](bool save_mtp) {
        if (no_ckpt || !so.prefix_cache || e.past < 16) return;
        for (auto& c : cks) {
            if (c.toks.size() == static_cast<size_t>(e.past) && lcp(c.toks, live, c.toks.size()) == c.toks.size()) {
                if (save_mtp && !c.has_mtp) ckpt_save(e, c, true);
                c.used = ++clock;
                return;
            }
        }
        if (static_cast<int>(cks.size()) >= so.max_ckpts) {
            size_t v = 0;
            for (size_t i = 1; i < cks.size(); ++i) if (cks[i].used < cks[v].used) v = i;
            cks.erase(cks.begin() + static_cast<long>(v));
        }
        Ckpt c;
        c.toks.assign(live.begin(), live.begin() + e.past);
        ckpt_save(e, c, save_mtp);
        c.used = ++clock;
        cks.push_back(std::move(c));
    };

    uint64_t gen_seq = 0;
    try {
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(q.mu);
                q.cv.wait(lk, [&]() { return !q.cmds.empty() || q.eof; });
                if (q.cmds.empty()) break;
                line = q.cmds.front();
                q.cmds.pop_front();
            }
            if (line == "QUIT" || line == "EXIT") break;
            if (line.rfind("GEN ", 0) != 0) continue;
            const uint64_t gen_no = ++gen_seq;
            auto stop_req = [&]() { return q.stop_for.load() >= gen_no; };
            std::istringstream iss(line.substr(4));
            std::string mn;
            if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
            int max_new = std::max(0, std::atoi(mn.c_str()));
            float temp = 0.f, top_p = 1.f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 0;
            bool has_seed = false;
            bool prefill_only = false, has_img = false;
            std::vector<std::string> image_paths;
            std::string tok, csv;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq == std::string::npos) { csv = tok; continue; }
                const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                if (k == "temperature" || k == "temp") temp = static_cast<float>(std::atof(v.c_str()));
                else if (k == "top_p") top_p = static_cast<float>(std::atof(v.c_str()));
                else if (k == "min_p") min_p = static_cast<float>(std::atof(v.c_str()));
                else if (k == "top_k") top_k = std::atoi(v.c_str());
                else if (k == "seed" && !v.empty()) {
                    char* endp = nullptr;
                    const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                    if (endp != v.c_str() && *endp == '\0') { seed = static_cast<uint64_t>(uv); has_seed = true; }
                }
                else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
                else if (k == "image") { has_img = true; image_paths.push_back(pct_decode(v)); }
                // predict= (a draft source of the verify loop in the CUDA engine) is ignored: this engine does not draft
            }
            if (prefill_only) max_new = 0;
            std::vector<int> ids;
            {
                const char* p = csv.c_str();
                char* endp = nullptr;
                while (*p) {
                    const long v = std::strtol(p, &endp, 10);
                    if (endp == p) { ids.clear(); break; }
                    ids.push_back(static_cast<int>(v));
                    p = endp;
                    if (*p == ',') ++p;
                }
            }
            if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
            {
                bool bad = false;
                for (int t : ids) if (t < 0 || t >= V) { bad = true; break; }
                if (bad) { std::printf("ERR bad_token\n"); std::fflush(stdout); continue; }
            }
            std::vector<uint16_t> img_emb_storage;
            bool has_new_img = false;
            no_ckpt = false;
            e.img_rows = nullptr; e.img_total = 0; e.img_next = 0;
            if (has_img) {
                if (!e.vis) { std::printf("ERR images_not_enabled (start with --vision PACK)\n"); std::fflush(stdout); continue; }
                size_t total_new = 0;
                bool bad = false;
                for (const std::string& path : image_paths) {
                    std::vector<float> chw;
                    int ih = 0, iw = 0;
                    double vms[4];
                    std::string verr;
                    std::vector<uint16_t> emb;
                    try {
                        if (!ncx_load_image_rgb(path, 0, 0, chw, &ih, &iw) || !e.vis->encode(chw.data(), ih, iw, emb, vms, verr)) {
                            std::printf("ERR image_failed %s\n", verr.c_str());
                            bad = true;
                            break;
                        }
                    } catch (const std::exception& ex) {
                        std::printf("ERR image_failed %s\n", ex.what());
                        bad = true;
                        break;
                    }
                    total_new += emb.size() / static_cast<size_t>(e.D);
                    img_emb_storage.insert(img_emb_storage.end(), emb.begin(), emb.end());
                }
                if (bad) { std::fflush(stdout); continue; }
                size_t n_img_tok = 0;
                for (int t : ids) if (t == 10) ++n_img_tok;  // [IMG] placeholders (image_token_id 10)
                if (n_img_tok != total_new) {
                    std::printf("ERR image_token_count %zu placeholders vs %zu image tokens\n", n_img_tok, total_new);
                    std::fflush(stdout);
                    continue;
                }
                e.img_rows = img_emb_storage.data();
                e.img_total = total_new;
                e.img_next = 0;
                has_new_img = total_new > 0;
                no_ckpt = has_new_img;  // v1: image requests neither reuse nor save checkpoints
            }
            if (static_cast<int>(ids.size()) >= e.o.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
            std::mt19937_64 rng(has_seed ? seed : ncsy_random_seed());
            const long h0 = e.n_hit, m0 = e.n_miss;

            // ---- choose the checkpoint to resume from ----
            int reused = 0;
            const Ckpt* best = nullptr;
            if (so.prefix_cache && !has_new_img) {
                for (auto& c : cks) {
                    const size_t pc = c.toks.size();
                    if (pc >= ids.size()) continue;
                    if (lcp(c.toks, ids, pc) < pc) continue;
                    if (!best || pc > best->toks.size()) best = &c;
                }
            }
            const double t0 = now_s();
            if (best) {
                ckpt_restore(e, *best);
                reused = static_cast<int>(best->toks.size());
                const_cast<Ckpt*>(best)->used = ++clock;
                live.resize(static_cast<size_t>(reused));  // KV beyond the resume point is about to be overwritten
                prune();
                std::printf("RESUME %d\n", reused);
            } else {
                e.reset();
                live.clear();
                cks.clear();
            }
            live.insert(live.end(), ids.begin() + reused, ids.end());

            // ---- prefill ----
            const int n = static_cast<int>(ids.size());
            static const bool allow_spec_sampled = !std::getenv("NCSY_SPEC_SAMPLED") || std::atoi(std::getenv("NCSY_SPEC_SAMPLED")) != 0;
            const bool use_spec_req = serve_mtp && (temp <= 0.f || allow_spec_sampled) && !has_new_img;
            bool mtp_have_prev = false;
            if (use_spec_req) {
                e.mtp.reset_stats();
                if (best && best->has_mtp) {
                    mtp_have_prev = true;  // h_prev + 8K MTP KV ring restored seamlessly at `reused`!
                } else {
                    e.mtp.reset_ring(reused);
                }
            }
            const int first_cell = std::max(0, (n - 1) - e.mtp.W_mtp);
            float ro_a[3];
            if (use_spec_req) {
                for (int s = 0; s < 3; ++s) ro_a[s] = e.hc_read("wide_residual_readout.read_logit", s);
            }
            const bool pp_borrowed = e.pp_borrow_begin(n - reused);
            int o = reused;
            bool stopped = false;
            double last_pp = t0;
            while (o < n) {
                int T = std::min(e.CH, n - o);
                const int to4k = 4096 - (o % 4096);
                if (to4k < T) T = to4k;
                if (o + T == n) { e.prefill_chunk(ids.data() + o, T, true, 1); e.sync(); }  // last chunk computes logits of its last row
                else { e.prefill_chunk(ids.data() + o, T, false, 0); e.sync(); }
                if (use_spec_req && (o + T > first_cell || o + T == n)) {
                    wide_read_rms(e.q, e.cur, ro_a[0], ro_a[1], ro_a[2], reinterpret_cast<const float*>(e.T("norm.weight").dev), e.hfin_raw, T, e.D, 1e-5f);
                    mtp_prefill_tail(e, ids.data(), n, e.hfin_raw, o, T, mtp_have_prev);
                }
                o += T;
                if (o < n && o % 4096 == 0) { std::vector<int> save(live); live.resize(static_cast<size_t>(o)); add_ckpt(use_spec_req && mtp_have_prev); live = std::move(save); }
                const double nw = now_s();
                if (nw - last_pp > 0.25 || o == n) {
                    std::printf("PP %d %d %.2f %.2f\n", o, n, (nw - t0) * 1000.0, (o - reused) / std::max(1e-9, nw - t0));
                    std::fflush(stdout);
                    last_pp = nw;
                }
                if (stop_req()) { stopped = true; break; }
            }
            if (use_spec_req && !stopped) { mtp_begin_request(e, ids.data(), n); e.sync(); }
            if (pp_borrowed) e.pp_borrow_end();
            const double pp_ms = (now_s() - t0) * 1000.0;
            if (stopped) {
                live.resize(static_cast<size_t>(o));
                prune();
                std::printf("DONE 0 %d %.2f 0.00 stopped 0 0 %d 0 0\n", n, pp_ms, reused);
                std::fflush(stdout);
                continue;
            }
            add_ckpt(use_spec_req && mtp_have_prev);  // end of prompt
            e.fold_counters();
            const unsigned long long hits_pp = static_cast<unsigned long long>(e.n_hit - h0), look_pp = static_cast<unsigned long long>(e.n_hit - h0 + e.n_miss - m0);
            if (max_new == 0) {
                std::printf("DONE 0 %d %.2f 0.00 length 0 0 %d %llu %llu\n", n, pp_ms, reused, hits_pp, look_pp);
                std::fflush(stdout);
                continue;
            }

            // ---- decode ----
            const long c_h = e.n_hit, c_m = e.n_miss, c_p = e.n_promotions, c_c = e.n_cpu_jobs, c_s = e.n_staged;
            const uint64_t c_t = e.cache_tick;
            auto pick = [&]() -> int {
                if (temp <= 0.f) return e.next_token_greedy();
                return gsampler.sample_one(e, temp, top_p, min_p, top_k, rng);
            };
            int next = pick();
            int gen_cnt = 0;
            const char* finish = "length";
            const double tg0 = now_s();
            if (use_spec_req) {
                mtp_note_tokens(e, &next, 1);
                std::printf("T %d\n", next);
                std::fflush(stdout);
                ++gen_cnt;
                if (next == 2) finish = "stop";
                std::vector<int32_t> em;
                bool stop = (next == 2);
                // The first token already counts toward the remaining context.
                // Let mtp_spec_cycle shorten the last window to fit (#10605).
                const int limit = std::min(max_new, e.o.max_ctx - n);
                std::function<void(int)> prep_fn;
                std::function<int(int)> samp_fn;
                if (temp > 0.f) {
                    auto ok_flag = std::make_shared<bool>(false);
                    prep_fn = [&, ok_flag](int rows) {
                        *ok_flag = gsampler.prepare_batch(e, rows, temp, top_p, min_p, top_k);
                    };
                    samp_fn = [&, ok_flag](int r) -> int {
                        if (*ok_flag) return gsampler.sample_prepared_row(e, r, temp, top_p, min_p, top_k, rng);
                        return gsampler.sample_row_cpu(e, r, temp, top_p, min_p, top_k, rng);
                    };
                }
                while (!stop && gen_cnt < limit) {
                    if (stop_req()) { finish = "stopped"; break; }
                    const int budget = limit - gen_cnt;
                    mtp_spec_cycle(e, next, budget, em, stop, prep_fn, samp_fn);
                    for (int32_t tk : em) {
                        live.push_back(next);
                        std::printf("T %d\n", tk);
                        ++gen_cnt;
                        next = tk;
                    }
                    std::fflush(stdout);
                    if (stop) { finish = "stop"; break; }
                }
            } else {
                while (gen_cnt < max_new) {
                    if (stop_req()) { finish = "stopped"; break; }
                    std::printf("T %d\n", next);
                    std::fflush(stdout);
                    ++gen_cnt;
                    if (next == 2) { finish = "stop"; break; }
                    if (gen_cnt >= max_new || e.past + 1 >= e.o.max_ctx) { finish = "length"; break; }
                    e.forward(&next, 1, nullptr, 1);
                    live.push_back(next);
                    next = pick();
                }
            }
            const double tg_ms = (now_s() - tg0) * 1000.0;
            add_ckpt(use_spec_req);  // end of generation (covers the prompt and every token fed back)
            e.fold_counters();
            static const bool cache_stats = std::getenv("NCSY_CACHE_STATS") != nullptr;
            if (cache_stats) {
                const long dh = e.n_hit - c_h, dm = e.n_miss - c_m;
                const double np = static_cast<double>(std::max<uint64_t>(1, e.cache_tick - c_t));
                std::fprintf(stderr, "[ncsy] [cache] decode %d tokens in %.0f ms, %.0f passes (%.2f ms, %.2f tokens each): hit rate %.4f, per pass %.1f slabs copied, %.1f on the CPU, %.2f swapped\n",
                             gen_cnt, tg_ms, np, tg_ms / np, gen_cnt / np, dh + dm > 0 ? static_cast<double>(dh) / static_cast<double>(dh + dm) : 0.0,
                             (e.n_staged - c_s) / np, (e.n_cpu_jobs - c_c) / np, (e.n_promotions - c_p) / np);
            }
            std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d %llu %llu 0 0\n", gen_cnt, n, pp_ms, tg_ms, finish,
                        use_spec_req ? static_cast<unsigned long long>(e.mtp.accepted) : 0ull,
                        use_spec_req ? static_cast<unsigned long long>(e.mtp.drafted) : 0ull,
                        reused, static_cast<unsigned long long>(e.n_hit - h0),
                        static_cast<unsigned long long>(e.n_hit - h0 + e.n_miss - m0));
            std::fflush(stdout);
        }
    } catch (const std::exception& ex) {
        std::printf("ERR engine_failed %s\n", ex.what());
        std::fflush(stdout);
        std::fprintf(stderr, "[ncsy] serve: %s\n", ex.what());
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);  // the reader thread may sit in getline: leave without destructors
}


int run_serve_dual(Engine& e0, Engine& e1, const ServeOpts& so) {
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=2 blocks=%d vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=0 mtp=%d images=0 prefix_cache=%d\n",
                static_cast<int>(e0.lids.size()), e1.V, e0.CH, e0.n_resident + e1.n_resident, static_cast<int>(e0.ents.size()),
                e0.n_resident + e1.n_resident, static_cast<int>(e0.ents.size()), e1.mtp.loaded ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e0.o.max_ctx);
    std::fflush(stdout);
    struct DualCkpt { Ckpt c0, c1; uint64_t used = 0; };
    std::vector<DualCkpt> ckpts;
    std::vector<int> live;
    uint64_t tick = 0;
    auto prune = [&]() {
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const DualCkpt& d) {
            return d.c0.toks.size() > live.size() || lcp(d.c0.toks, live, d.c0.toks.size()) != d.c0.toks.size();
        }), ckpts.end());
    };
    auto add_ckpt = [&]() {
        if (!so.prefix_cache || live.empty()) return;
        for (auto& d : ckpts) if (d.c0.toks.size() == live.size()) { d.used = ++tick; return; }
        if (static_cast<int>(ckpts.size()) >= std::max(1, so.max_ckpts)) {
            auto it = std::min_element(ckpts.begin(), ckpts.end(), [](const DualCkpt& a, const DualCkpt& b) { return a.used < b.used; });
            ckpts.erase(it);
        }
        DualCkpt d;
        d.c0.toks = live;
        d.c1.toks = live;
        d.used = ++tick;
        ckpt_save(e0, d.c0, false);
        ckpt_save(e1, d.c1, false);
        ckpts.push_back(std::move(d));
    };
    const bool pipe_pp = pipe_pp_enabled();
    PinnedStageBuf h_stage;
    h_stage.init(e0.q, static_cast<size_t>(std::max(e0.CH, e1.CH)) * 3 * e0.D, pipe_pp ? 2 : 1);
    if (pipe_pp) {
        std::fprintf(stderr, "[ncsy] pipelined dual-GPU prefill enabled (NCSY_PIPE_PP=1, pinned=%d)\n", h_stage.p[0] ? 1 : 0);
        std::fflush(stderr);
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        std::istringstream ss(line.substr(4));
        int max_new = 0;
        ss >> max_new;
        std::string tok, ids_str;
        while (ss >> tok) ids_str = tok;
        std::vector<int32_t> ids;
        std::istringstream iss(ids_str);
        std::string item;
        while (std::getline(iss, item, ',')) if (!item.empty()) ids.push_back(std::atoi(item.c_str()));
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        const int n = static_cast<int>(ids.size());
        int reused = 0;
        if (so.prefix_cache && !ckpts.empty()) {
            int best = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < ckpts.size(); ++i) {
                const size_t L = ckpts[i].c0.toks.size();
                if (L < static_cast<size_t>(n) && lcp(ckpts[i].c0.toks, ids, L) == L && L > best_len) {
                    best = static_cast<int>(i);
                    best_len = L;
                }
            }
            if (best >= 0) {
                ckpts[static_cast<size_t>(best)].used = ++tick;
                ckpt_restore(e0, ckpts[static_cast<size_t>(best)].c0);
                ckpt_restore(e1, ckpts[static_cast<size_t>(best)].c1);
                live.assign(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(best_len));
                reused = static_cast<int>(best_len);
                std::printf("RESUME %d\n", reused);
                std::fflush(stdout);
            }
        }
        if (reused == 0) { e0.reset(); e1.reset(); live.clear(); ckpts.clear(); }
        prune();
        const double t0 = now_s();
        int done = reused;
        int next_cp = ((done / 4096) + 1) * 4096;
        if (pipe_pp && (n - done) > 256) {
            prefill_dual_pipelined(
                e0, e1, h_stage, ids, n, done, next_cp, so.prefix_cache,
                nullptr,
                [&](int done_after) {
                    auto ck = std::make_unique<Ckpt>();
                    ck->toks.assign(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(done_after));
                    ckpt_save(e0, *ck, false);
                    return ck;
                },
                [&](int chunk_start, int chunk_len, bool /*last*/, std::unique_ptr<Ckpt> ck0) {
                    live.insert(live.end(), ids.begin() + chunk_start, ids.begin() + chunk_start + chunk_len);
                    done = chunk_start + chunk_len;
                    if (ck0 && so.prefix_cache) {
                        bool exists = false;
                        for (auto& d : ckpts) if (d.c0.toks.size() == ck0->toks.size()) { d.used = ++tick; exists = true; break; }
                        if (!exists) {
                            if (static_cast<int>(ckpts.size()) >= std::max(1, so.max_ckpts)) {
                                auto it = std::min_element(ckpts.begin(), ckpts.end(), [](const DualCkpt& a, const DualCkpt& b) { return a.used < b.used; });
                                ckpts.erase(it);
                            }
                            DualCkpt d;
                            d.c0 = std::move(*ck0);
                            d.c1.toks = d.c0.toks;
                            d.used = ++tick;
                            ckpt_save(e1, d.c1, false);
                            ckpts.push_back(std::move(d));
                        }
                    }
                    const double ms = (now_s() - t0) * 1000.0;
                    std::printf("PP %d %d %.2f %.2f\n", done, n, ms, ms > 0 ? (done - reused) * 1000.0 / ms : 0.0);
                    std::fflush(stdout);
                });
        } else {
            while (done < n) {
                const int c = std::min(e0.CH, n - done);
                const bool last = (done + c == n);
                e0.forward_stage0(ids.data() + done, c, h_stage.data());
                e1.forward_stage1(h_stage.data(), c, nullptr, last ? 1 : 0, last);
                live.insert(live.end(), ids.begin() + done, ids.begin() + done + c);
                done += c;
                if (!last && done >= next_cp) { add_ckpt(); next_cp = ((done / 4096) + 1) * 4096; }
                const double ms = (now_s() - t0) * 1000.0;
                std::printf("PP %d %d %.2f %.2f\n", done, n, ms, ms > 0 ? (done - reused) * 1000.0 / ms : 0.0);
                std::fflush(stdout);
            }
        }
        add_ckpt();
        const double pp_ms = (now_s() - t0) * 1000.0;
        const double tg0 = now_s();
        int next = (max_new > 0) ? e1.next_token_greedy() : 2;
        int gen_cnt = 0;
        const char* finish = "length";
        if (e1.mtp.loaded) {
            mtp_begin_request(e1, ids.data(), n);
            e1.sync();
            mtp_note_tokens(e1, &next, 1);
            std::printf("T %d\n", next); std::fflush(stdout);
            ++gen_cnt;
            bool stop = (next == 2);
            if (stop) finish = "stop";
            std::vector<int32_t> em;
            const int limit = std::min(max_new, e0.o.max_ctx - n);
            while (!stop && gen_cnt < limit) {
                em.clear();
                mtp_spec_cycle(e1, next, limit - gen_cnt, em, stop, nullptr, nullptr, &e0, h_stage.data());
                for (int32_t tk : em) {
                    live.push_back(next);
                    std::printf("T %d\n", tk);
                    ++gen_cnt;
                    next = tk;
                }
                std::fflush(stdout);
                if (stop) { finish = "stop"; break; }
            }
        } else while (gen_cnt < max_new) {
            std::printf("T %d\n", next); std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e0.past + 1 >= e0.o.max_ctx) { finish = "length"; break; }
            e0.forward_stage0(&next, 1, h_stage.data());
            e1.forward_stage1(h_stage.data(), 1, nullptr, 1, true);
            live.push_back(next);
            next = e1.next_token_greedy();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d 0 0 0 0\n", gen_cnt, n, pp_ms, tg_ms, finish,
                    e1.mtp.loaded ? static_cast<unsigned long long>(e1.mtp.accepted) : 0ull,
                    e1.mtp.loaded ? static_cast<unsigned long long>(e1.mtp.drafted) : 0ull, reused);
        std::fflush(stdout);
    }
    return 0;
}

int run_serve_multi(Engine& e0, Engine* e1, const ServeOpts& so, int num_slots) {
    struct MultiQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        std::unordered_set<long long> stop_rids;
        bool stop_all = false;
        bool quit = false;
        bool eof = false;
    };
    const std::shared_ptr<MultiQueue> qp = std::make_shared<MultiQueue>();
    MultiQueue& mq = *qp;
    std::thread rd([qp]() {
        MultiQueue& q = *qp;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "QUIT" || ln == "EXIT") {
                { std::lock_guard<std::mutex> lk(q.mu); q.quit = true; }
                q.cv.notify_all();
                break;
            }
            if (ln == "STOP") {
                { std::lock_guard<std::mutex> lk(q.mu); q.stop_all = true; }
                q.cv.notify_all();
                continue;
            }
            if (ln.rfind("STOP ", 0) == 0) {
                char* endp = nullptr;
                const long long rid = std::strtoll(ln.c_str() + 5, &endp, 10);
                if (endp != ln.c_str() + 5) {
                    { std::lock_guard<std::mutex> lk(q.mu); q.stop_rids.insert(rid); }
                    q.cv.notify_all();
                }
                continue;
            }
            if (ln.rfind("GEN ", 0) == 0) {
                { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
                q.cv.notify_all();
            }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    rd.detach();

    Engine& e_out = e1 ? *e1 : e0;
    const int V = e_out.V;
    const int max_ctx = e0.o.max_ctx;
    const int n_gpus = e1 ? 2 : 1;
    const int vram_exps = e1 ? (e0.n_resident + e1->n_resident) : e0.n_resident;
    const int cache_mib = static_cast<int>(((e0.ram_bytes + e0.page_bytes) + (e1 ? (e1->ram_bytes + e1->page_bytes) : 0ull)) >> 20);
    const bool solo_mtp = solo_mtp_enabled() && e_out.mtp.loaded && e_out.mtp.rb_ready && (!e1 || e0.mtp.rb_ready);
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=0 prefix_cache=%d\n",
                n_gpus, static_cast<int>(e0.lids.size()), V, e0.CH, vram_exps, static_cast<int>(e0.ents.size()),
                vram_exps, static_cast<int>(e0.ents.size()), cache_mib, solo_mtp ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop multi=%d\n", max_ctx, num_slots);
    std::fflush(stdout);
    if (solo_mtp) {
        std::fprintf(stderr, "[ncsy] solo-decode DMTP-5 active in multi-slot serve (default ON; NCSY_SOLO_MTP=0 to disable)\n");
        std::fflush(stderr);
    }

    struct SlotCkpt {
        Ckpt c0, c1;
        uint64_t used = 0;
    };
    struct ServeSlot {
        enum State { IDLE, PREFILL, DECODE };
        int idx = 0;
        State state = IDLE;
        std::vector<int> live;
        std::vector<SlotCkpt> ckpts;
        uint64_t last_used = 0;
        uint64_t admitted_seq = 0;

        long long rid = -1;
        int max_new = 0;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        std::mt19937_64 rng;
        std::vector<int32_t> prompt_ids;
        int reused = 0;
        int pp_done = 0;
        int next_cp = 4096;
        double t_pp0 = 0.0, t_last_pp = 0.0, pp_ms = 0.0;
        double t_tg0 = 0.0;
        int gen_cnt = 0;
        int32_t next_tok = 0;
        uint64_t mtp_accepted = 0, mtp_drafted = 0;
    };

    std::vector<ServeSlot> slots(static_cast<size_t>(num_slots));
    for (int s = 0; s < num_slots; ++s) {
        slots[static_cast<size_t>(s)].idx = s;
        e0.reset_slot(s);
        if (e1) e1->reset_slot(s);
    }
    GpuSampler gsampler;
    gsampler.init(e_out);
    const bool pipe_pp = e1 != nullptr && pipe_pp_enabled();
    PinnedStageBuf h_stage;
    if (e1) {
        h_stage.init(e0.q, static_cast<size_t>(std::max(e0.CH, e1->CH)) * 3 * e0.D, pipe_pp ? 2 : 1);
        if (pipe_pp) {
            std::fprintf(stderr, "[ncsy] pipelined dual-GPU prefill enabled (NCSY_PIPE_PP=1, pinned=%d)\n", h_stage.p[0] ? 1 : 0);
            std::fflush(stderr);
        }
    }

    uint64_t tick = 0;
    uint64_t admit_seq = 0;
    int mtp_owner_slot = -1;
    std::vector<int32_t> mtp_em;
    const int ckpt_cap_per_slot = std::max(2, std::min(so.max_ckpts, 4));

    auto prune_slot = [&](ServeSlot& sl) {
        sl.ckpts.erase(std::remove_if(sl.ckpts.begin(), sl.ckpts.end(), [&](const SlotCkpt& d) {
            return d.c0.toks.size() > sl.live.size() || lcp(d.c0.toks, sl.live, d.c0.toks.size()) != d.c0.toks.size();
        }), sl.ckpts.end());
    };
    auto add_ckpt_slot = [&](ServeSlot& sl) {
        if (!so.prefix_cache || sl.live.size() < 16) return;
        const size_t cur_past = static_cast<size_t>(e0.slots[static_cast<size_t>(sl.idx)].past);
        if (cur_past < 16 || cur_past > sl.live.size()) return;
        for (auto& d : sl.ckpts) {
            if (d.c0.toks.size() == cur_past && lcp(d.c0.toks, sl.live, cur_past) == cur_past) {
                d.used = ++tick;
                return;
            }
        }
        if (static_cast<int>(sl.ckpts.size()) >= ckpt_cap_per_slot) {
            auto it = std::min_element(sl.ckpts.begin(), sl.ckpts.end(),
                                       [](const SlotCkpt& a, const SlotCkpt& b) { return a.used < b.used; });
            sl.ckpts.erase(it);
        }
        SlotCkpt d;
        d.c0.toks.assign(sl.live.begin(), sl.live.begin() + static_cast<ptrdiff_t>(cur_past));
        ckpt_save_slot(e0, sl.idx, d.c0);
        if (e1) {
            d.c1.toks = d.c0.toks;
            ckpt_save_slot(*e1, sl.idx, d.c1);
        }
        d.used = ++tick;
        sl.ckpts.push_back(std::move(d));
    };

    auto finish_slot = [&](ServeSlot& sl, const char* reason) {
        const double tg_ms = (sl.state == ServeSlot::DECODE) ? (now_s() - sl.t_tg0) * 1000.0 : 0.0;
        if (sl.state == ServeSlot::PREFILL) {
            sl.pp_ms = (now_s() - sl.t_pp0) * 1000.0;
            sl.live.resize(static_cast<size_t>(sl.pp_done));
            prune_slot(sl);
        } else if (sl.state == ServeSlot::DECODE) {
            add_ckpt_slot(sl);
        }
        std::printf("DONE %lld %d %d %.2f %.2f %s %llu %llu %d 0 0 0 0\n",
                    sl.rid, sl.gen_cnt, static_cast<int>(sl.prompt_ids.size()),
                    sl.pp_ms, tg_ms, reason,
                    static_cast<unsigned long long>(sl.mtp_accepted),
                    static_cast<unsigned long long>(sl.mtp_drafted), sl.reused);
        std::fflush(stdout);
        if (mtp_owner_slot == sl.idx) mtp_owner_slot = -1;
        sl.state = ServeSlot::IDLE;
        sl.rid = -1;
        sl.prompt_ids.clear();
        sl.mtp_accepted = 0;
        sl.mtp_drafted = 0;
        sl.last_used = ++tick;
    };

    auto any_active = [&]() -> bool {
        for (const auto& sl : slots) if (sl.state != ServeSlot::IDLE) return true;
        return false;
    };

    auto sample_row = [&](int row, ServeSlot& sl) -> int {
        if (sl.temp <= 0.f) {
            argmax_rows(e_out.q, e_out.logits + static_cast<size_t>(row) * V, V, e_out.am_d, 1);
            int32_t tok = 0;
            e_out.q.memcpy(&tok, e_out.am_d, sizeof(int32_t)).wait();
            return tok;
        }
        return gsampler.sample_one_at(e_out, row, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
    };

    try {
        for (;;) {
            std::deque<std::string> incoming;
            std::unordered_set<long long> stops;
            bool stop_all = false;
            bool quit = false;
            {
                std::unique_lock<std::mutex> lk(mq.mu);
                if (!any_active() && mq.cmds.empty() && !mq.quit && !mq.eof) {
                    mq.cv.wait(lk, [&]() { return !mq.cmds.empty() || !mq.stop_rids.empty() || mq.stop_all || mq.quit || mq.eof; });
                }
                if (mq.quit || (mq.eof && mq.cmds.empty() && !any_active())) {
                    quit = true;
                } else {
                    incoming.swap(mq.cmds);
                    stops.swap(mq.stop_rids);
                    stop_all = mq.stop_all;
                    mq.stop_all = false;
                }
            }
            if (quit) break;

            // 1. Apply STOP / STOP <rid> to active slots
            if (stop_all) {
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::IDLE) finish_slot(sl, "stopped");
                }
            } else if (!stops.empty()) {
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::IDLE && stops.erase(sl.rid)) {
                        finish_slot(sl, "stopped");
                    }
                }
            }

            // 2. Admit incoming GEN commands into IDLE slots
            for (const std::string& line : incoming) {
                std::istringstream iss(line.substr(4));
                std::string mn;
                if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
                int max_new = std::max(0, std::atoi(mn.c_str()));
                float temp = 0.f, top_p = 1.f, min_p = 0.005f;
                int top_k = 0;
                uint64_t seed = 0;
                bool has_seed = false, prefill_only = false, has_img = false;
                long long rid = -1;
                std::string tok, csv;
                while (iss >> tok) {
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) { csv = tok; continue; }
                    const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") temp = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "top_p") top_p = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "min_p") min_p = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "rid" && !v.empty()) {
                        char* endp = nullptr;
                        const long long rv = std::strtoll(v.c_str(), &endp, 10);
                        if (endp != v.c_str() && *endp == '\0') rid = rv;
                    }
                    else if (k == "seed" && !v.empty()) {
                        char* endp = nullptr;
                        const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                        if (endp != v.c_str() && *endp == '\0') { seed = static_cast<uint64_t>(uv); has_seed = true; }
                    }
                    else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
                    else if (k == "image") has_img = true;
                }
                if (prefill_only) max_new = 0;
                if (rid < 0) {
                    std::printf("ERR GEN needs rid=<id>\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int32_t> ids;
                {
                    const char* p = csv.c_str();
                    char* endp = nullptr;
                    while (*p) {
                        const long v = std::strtol(p, &endp, 10);
                        if (endp == p) { ids.clear(); break; }
                        ids.push_back(static_cast<int32_t>(v));
                        p = endp;
                        if (*p == ',') ++p;
                    }
                }
                auto emit_req_err = [&](const char* code) {
                    std::printf("ERR %lld %s\n", rid, code);
                    std::printf("DONE %lld 0 %d 0.00 0.00 cancel 0 0 0 0 0 0 0\n", rid, static_cast<int>(ids.size()));
                    std::fflush(stdout);
                };
                if (ids.empty()) { emit_req_err("empty_prompt"); continue; }
                bool bad = false;
                for (int t : ids) if (t < 0 || t >= V) { bad = true; break; }
                if (bad) { emit_req_err("bad_token"); continue; }
                if (has_img) { emit_req_err("images_not_enabled"); continue; }
                if (static_cast<int>(ids.size()) >= max_ctx) { emit_req_err("prompt_exceeds_ctx"); continue; }
                if (stops.erase(rid)) {
                    std::printf("DONE %lld 0 %d 0.00 0.00 stopped 0 0 0 0 0 0 0\n", rid, static_cast<int>(ids.size()));
                    std::fflush(stdout);
                    continue;
                }

                // Choose best IDLE slot: longest prefix cache match first, then LRU idle slot
                int pick_s = -1;
                size_t best_match = 0;
                int best_ckpt_idx = -1;
                uint64_t best_lru = UINT64_MAX;
                for (int s = 0; s < num_slots; ++s) {
                    const ServeSlot& sl = slots[static_cast<size_t>(s)];
                    if (sl.state != ServeSlot::IDLE) continue;
                    size_t match_len = 0;
                    int ck_idx = -1;
                    if (so.prefix_cache) {
                        for (size_t i = 0; i < sl.ckpts.size(); ++i) {
                            const size_t L = sl.ckpts[i].c0.toks.size();
                            if (L < ids.size() && lcp(sl.ckpts[i].c0.toks, ids, L) == L && L > match_len) {
                                match_len = L;
                                ck_idx = static_cast<int>(i);
                            }
                        }
                    }
                    if (pick_s < 0 || match_len > best_match || (match_len == best_match && sl.last_used < best_lru)) {
                        pick_s = s;
                        best_match = match_len;
                        best_ckpt_idx = ck_idx;
                        best_lru = sl.last_used;
                    }
                }
                if (pick_s < 0) {
                    emit_req_err("no free conversation");
                    continue;
                }

                ServeSlot& sl = slots[static_cast<size_t>(pick_s)];
                sl.rid = rid;
                sl.admitted_seq = ++admit_seq;
                sl.max_new = max_new;
                sl.temp = temp;
                sl.top_p = top_p;
                sl.min_p = min_p;
                sl.top_k = top_k;
                sl.rng.seed(has_seed ? seed : ncsy_random_seed());
                sl.prompt_ids = std::move(ids);
                sl.gen_cnt = 0;
                sl.mtp_accepted = 0;
                sl.mtp_drafted = 0;
                sl.pp_ms = 0.0;
                sl.t_pp0 = now_s();
                sl.t_last_pp = sl.t_pp0;

                if (best_ckpt_idx >= 0) {
                    SlotCkpt& ck = sl.ckpts[static_cast<size_t>(best_ckpt_idx)];
                    ck.used = ++tick;
                    ckpt_restore_slot(e0, sl.idx, ck.c0);
                    if (e1) ckpt_restore_slot(*e1, sl.idx, ck.c1);
                    sl.reused = static_cast<int>(best_match);
                    sl.live.resize(best_match);
                    prune_slot(sl);
                } else {
                    e0.reset_slot(sl.idx);
                    if (e1) e1->reset_slot(sl.idx);
                    sl.reused = 0;
                    sl.live.clear();
                    sl.ckpts.clear();
                }
                sl.pp_done = sl.reused;
                sl.next_cp = ((sl.pp_done / 4096) + 1) * 4096;
                sl.state = ServeSlot::PREFILL;
                std::printf("PP %lld %d %d 0.00 0.00 %d\n",
                            sl.rid, sl.pp_done, static_cast<int>(sl.prompt_ids.size()), sl.reused);
                std::fflush(stdout);
            }

            // 3. Advance prefill for the earliest-arriving (FIFO) PREFILL slot:
            //    - With NCSY_PIPE_PP=1 (dual-GPU): prefill has priority and runs pipelined across both GPUs.
            //      If DECODE slots are parked in VRAM and a prompt exceeds NCSY_PIPE_SLICE_MS (default 4s),
            //      yield briefly to a batched DECODE slice (up to 1s) so streaming clients never time out.
            //    - Default (NCSY_PIPE_PP=0): one chunk per tick interleaved with active DECODE slots.
            bool any_decode = false;
            for (const auto& s : slots) {
                if (s.state == ServeSlot::DECODE) { any_decode = true; break; }
            }
            int pick_pf = -1;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].state != ServeSlot::PREFILL) continue;
                if (pick_pf < 0 || slots[i].admitted_seq < slots[static_cast<size_t>(pick_pf)].admitted_seq) {
                    pick_pf = static_cast<int>(i);
                }
            }
            const double slice_ms = pipe_slice_ms();
            bool did_prefill = false;
            bool slice_expired = false;
            if (pick_pf >= 0) {
                ServeSlot& sl = slots[static_cast<size_t>(pick_pf)];
                did_prefill = true;
                const int n = static_cast<int>(sl.prompt_ids.size());
                bool last = false;
                double ms = 0.0;
                e0.bind_slot(sl.idx);
                if (e1) e1->bind_slot(sl.idx);

                if (e1 && pipe_pp && (n - sl.pp_done) > 256) {
                    const double burst_t0 = now_s();
                    int prod_chunks = 0;
                    prefill_dual_pipelined(
                        e0, *e1, h_stage, sl.prompt_ids, n, sl.pp_done, sl.next_cp, so.prefix_cache,
                        [&]() {
                            {
                                std::lock_guard<std::mutex> lk(mq.mu);
                                if (mq.quit || mq.stop_all || mq.stop_rids.count(sl.rid) != 0) return true;
                            }
                            if (any_decode && slice_ms > 0.0 && prod_chunks > 0 && (now_s() - burst_t0) * 1000.0 >= slice_ms) {
                                slice_expired = true;
                                return true;
                            }
                            ++prod_chunks;
                            return false;
                        },
                        [&](int done_after) {
                            auto ck = std::make_unique<Ckpt>();
                            ck->toks.assign(sl.prompt_ids.begin(), sl.prompt_ids.begin() + static_cast<ptrdiff_t>(done_after));
                            ckpt_save_slot(e0, sl.idx, *ck);
                            return ck;
                        },
                        [&](int chunk_start, int chunk_len, bool chunk_last, std::unique_ptr<Ckpt> ck0) {
                            sl.live.insert(sl.live.end(),
                                           sl.prompt_ids.begin() + chunk_start,
                                           sl.prompt_ids.begin() + chunk_start + chunk_len);
                            sl.pp_done = chunk_start + chunk_len;
                            if (ck0 && so.prefix_cache && ck0->toks.size() >= 16) {
                                const size_t cp_len = ck0->toks.size();
                                bool exists = false;
                                for (auto& d : sl.ckpts) {
                                    if (d.c0.toks.size() == cp_len && lcp(d.c0.toks, sl.live, cp_len) == cp_len) {
                                        d.used = ++tick;
                                        exists = true;
                                        break;
                                    }
                                }
                                if (!exists) {
                                    if (static_cast<int>(sl.ckpts.size()) >= ckpt_cap_per_slot) {
                                        auto it = std::min_element(sl.ckpts.begin(), sl.ckpts.end(),
                                                                   [](const SlotCkpt& a, const SlotCkpt& b) { return a.used < b.used; });
                                        sl.ckpts.erase(it);
                                    }
                                    SlotCkpt d;
                                    d.c0 = std::move(*ck0);
                                    d.c1.toks = d.c0.toks;
                                    ckpt_save_slot(*e1, sl.idx, d.c1);
                                    d.used = ++tick;
                                    sl.ckpts.push_back(std::move(d));
                                }
                            }
                            const double nw = now_s();
                            ms = (nw - sl.t_pp0) * 1000.0;
                            if (nw - sl.t_last_pp > 0.25 || chunk_last) {
                                std::printf("PP %lld %d %d %.2f %.2f %d\n",
                                            sl.rid, sl.pp_done, n, ms,
                                            (sl.pp_done - sl.reused) / std::max(1e-9, nw - sl.t_pp0), sl.reused);
                                std::fflush(stdout);
                                sl.t_last_pp = nw;
                            }
                        });
                    last = (sl.pp_done == n);
                    ms = (now_s() - sl.t_pp0) * 1000.0;
                } else {
                    int c = std::min(e0.CH, n - sl.pp_done);
                    if (so.prefix_cache) {
                        const int to4k = sl.next_cp - sl.pp_done;
                        if (to4k > 0 && to4k < c) c = to4k;
                    }
                    last = (sl.pp_done + c == n);
                    if (e1) {
                        e0.forward_stage0(sl.prompt_ids.data() + sl.pp_done, c, h_stage.data());
                        e1->forward_stage1(h_stage.data(), c, nullptr, last ? 1 : 0, last);
                        if (last) e1->sync();
                    } else {
                        e0.prefill_chunk(sl.prompt_ids.data() + sl.pp_done, c, last, last ? 1 : 0);
                        e0.sync();
                    }
                    sl.live.insert(sl.live.end(),
                                   sl.prompt_ids.begin() + sl.pp_done,
                                   sl.prompt_ids.begin() + sl.pp_done + c);
                    sl.pp_done += c;
                    if (!last && sl.pp_done >= sl.next_cp) {
                        add_ckpt_slot(sl);
                        sl.next_cp = ((sl.pp_done / 4096) + 1) * 4096;
                    }
                    const double nw = now_s();
                    ms = (nw - sl.t_pp0) * 1000.0;
                    if (nw - sl.t_last_pp > 0.25 || last) {
                        std::printf("PP %lld %d %d %.2f %.2f %d\n",
                                    sl.rid, sl.pp_done, n, ms,
                                    (sl.pp_done - sl.reused) / std::max(1e-9, nw - sl.t_pp0), sl.reused);
                        std::fflush(stdout);
                        sl.t_last_pp = nw;
                    }
                }
                if (last) {
                    sl.pp_ms = ms;
                    add_ckpt_slot(sl);
                    if (sl.max_new <= 0) {
                        std::printf("DONE %lld 0 %d %.2f 0.00 length 0 0 %d 0 0 0 0\n",
                                    sl.rid, n, sl.pp_ms, sl.reused);
                        std::fflush(stdout);
                        sl.state = ServeSlot::IDLE;
                        sl.rid = -1;
                        sl.prompt_ids.clear();
                        sl.last_used = ++tick;
                    } else {
                        sl.t_tg0 = now_s();
                        sl.next_tok = sample_row(0, sl);
                        std::printf("T %lld %d\n", sl.rid, sl.next_tok);
                        std::fflush(stdout);
                        sl.gen_cnt = 1;
                        if (sl.next_tok == 2) {
                            sl.state = ServeSlot::DECODE;
                            finish_slot(sl, "stop");
                        } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                            sl.state = ServeSlot::DECODE;
                            finish_slot(sl, "length");
                        } else {
                            sl.state = ServeSlot::DECODE;
                        }
                    }
                }
            }
            // With NCSY_PIPE_PP=1, loop back to handle STOP / admit newly arrived GENs / drain any remaining PREFILLs
            // before resuming batched DECODE — unless the PP time slice expired while DECODE slots are parked.
            if (pipe_pp && did_prefill && !slice_expired) continue;

            // 4. Batched decode step(s) for ALL active DECODE slots together!
            //    When yielding from a long prefill slice, give parked DECODE slots slice_ms / num_slots
            //    (equal slot-time fairness: 1 PP slot vs batched DECODE slots) so streaming clients stay alive
            //    and short parked decodes can finish and free their slots.
            const double dec_t0 = now_s();
            const double dec_budget_ms = slice_expired ? (slice_ms / static_cast<double>(std::max(1, num_slots))) : 0.0;
            for (;;) {
                int dec_slots[Engine::kMaxParallel];
                int32_t dec_toks[Engine::kMaxParallel];
                int B = 0;
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::DECODE) continue;
                    dec_slots[B] = sl.idx;
                    dec_toks[B] = sl.next_tok;
                    ++B;
                }
                if (B == 0) break;
                if (solo_mtp && B == 1 && !slice_expired) {
                    ServeSlot& sl = slots[static_cast<size_t>(dec_slots[0])];
                    e0.bind_slot(sl.idx);
                    if (e1) e1->bind_slot(sl.idx);
                    const int cur_past = e0.slots[static_cast<size_t>(sl.idx)].past;
                    const int budget = std::min(sl.max_new - sl.gen_cnt, max_ctx - cur_past - 1);
                    if (budget <= 0) {
                        finish_slot(sl, "length");
                        break;
                    }
                    if (mtp_owner_slot != sl.idx) {
                        e_out.mtp.reset_ring(0);
                        mtp_begin_request(e_out, sl.live.data(), static_cast<int>(sl.live.size()));
                        e_out.sync();
                        mtp_note_tokens(e_out, &sl.next_tok, 1);
                        e_out.mtp.cal_plain_left = std::max(e_out.mtp.cal_plain_left, 1);
                        mtp_owner_slot = sl.idx;
                    }
                    const uint64_t acc0 = e_out.mtp.accepted;
                    const uint64_t dr0 = e_out.mtp.drafted;
                    mtp_em.clear();
                    bool stop = false;
                    bool batch_ok = false;
                    std::function<void(int)> prep_fn;
                    std::function<int(int)> sample_fn;
                    if (sl.temp > 0.f) {
                        prep_fn = [&](int T) {
                            batch_ok = gsampler.prepare_batch(e_out, T, sl.temp, sl.top_p, sl.min_p, sl.top_k);
                        };
                        sample_fn = [&](int r) {
                            return batch_ok
                                ? gsampler.sample_prepared_row(e_out, r, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng)
                                : gsampler.sample_row_cpu(e_out, r, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
                        };
                    }
                    mtp_spec_cycle(e_out, sl.next_tok, budget, mtp_em, stop, prep_fn, sample_fn,
                                   e1 ? &e0 : nullptr, e1 ? h_stage.data() : nullptr);
                    sl.mtp_accepted += (e_out.mtp.accepted - acc0);
                    sl.mtp_drafted += (e_out.mtp.drafted - dr0);
                    for (int32_t tk : mtp_em) {
                        sl.live.push_back(sl.next_tok);
                        std::printf("T %lld %d\n", sl.rid, tk);
                        ++sl.gen_cnt;
                        sl.next_tok = tk;
                    }
                    std::fflush(stdout);
                    if (stop) {
                        finish_slot(sl, "stop");
                    } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                        finish_slot(sl, "length");
                    }
                    break;
                }
                mtp_owner_slot = -1;
                for (int b = 0; b < B; ++b) {
                    slots[static_cast<size_t>(dec_slots[b])].live.push_back(dec_toks[b]);
                }
                if (e1) {
                    e0.forward_stage0_multi(dec_slots, dec_toks, B, h_stage.data());
                    e1->forward_stage1_multi(dec_slots, h_stage.data(), B);
                } else {
                    e0.forward_multi(dec_slots, dec_toks, B);
                }
                bool any_greedy = false;
                for (int b = 0; b < B; ++b) {
                    if (slots[static_cast<size_t>(dec_slots[b])].temp <= 0.f) { any_greedy = true; break; }
                }
                int32_t greedy_ids[Engine::kMaxParallel] = {};
                if (any_greedy) {
                    argmax_rows(e_out.q, e_out.logits, V, e_out.am_d, B);
                    e_out.q.memcpy(greedy_ids, e_out.am_d, static_cast<size_t>(B) * sizeof(int32_t)).wait();
                }
                for (int b = 0; b < B; ++b) {
                    ServeSlot& sl = slots[static_cast<size_t>(dec_slots[b])];
                    sl.next_tok = (sl.temp <= 0.f)
                        ? greedy_ids[b]
                        : gsampler.sample_one_at(e_out, b, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
                    std::printf("T %lld %d\n", sl.rid, sl.next_tok);
                    ++sl.gen_cnt;
                    if (sl.next_tok == 2) {
                        finish_slot(sl, "stop");
                    } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                        finish_slot(sl, "length");
                    }
                }
                std::fflush(stdout);
                if (!slice_expired || (now_s() - dec_t0) * 1000.0 >= dec_budget_ms) break;
                bool has_ctrl = false;
                {
                    std::lock_guard<std::mutex> lk(mq.mu);
                    has_ctrl = mq.quit || mq.stop_all || !mq.stop_rids.empty();
                }
                if (has_ctrl) break;
            }
        }
    } catch (const std::exception& ex) {
        std::printf("ERR engine_failed %s\n", ex.what());
        std::fflush(stdout);
        std::fprintf(stderr, "[ncsy] serve-multi: %s\n", ex.what());
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
}

}  // namespace ncsy
