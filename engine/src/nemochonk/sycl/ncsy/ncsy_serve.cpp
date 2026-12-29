// ncsy_serve.cpp - see ncsy_serve.hpp
#include "ncsy_serve.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <iostream>
#include <memory>
#include <random>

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
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=1 blocks=44 vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=0 prefix_cache=%d kv_resident=%d kv_grow=%d\n",
                V, tmax, e.n_resident, static_cast<int>(e.ents.size()), e.n_resident, static_cast<int>(e.ents.size()), static_cast<int>((e.ram_bytes + e.page_bytes) >> 20), serve_mtp ? 1 : 0, so.prefix_cache ? 1 : 0, e.kv_stream_on ? e.kv_resident_cells : 0, e.kv_grow_on ? 1 : 0);
    std::printf("READY %d stop\n", e.o.max_ctx);
    std::fflush(stdout);

    std::vector<Ckpt> cks;
    std::vector<int> live;  // tokens whose KV occupies positions [0, live.size())
    uint64_t clock = 0;
    e.reset();
    GpuSampler gsampler;
    gsampler.init(e);
    auto prune = [&]() {
        for (size_t i = 0; i < cks.size();) {
            if (lcp(cks[i].toks, live, cks[i].toks.size()) < cks[i].toks.size()) cks.erase(cks.begin() + static_cast<long>(i)); else ++i;
        }
    };
    auto add_ckpt = [&](bool save_mtp) {
        if (!so.prefix_cache || e.past < 16) return;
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
                else if (k == "image") has_img = true;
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
            if (has_img) { std::printf("ERR images_not_enabled\n"); std::fflush(stdout); continue; }
            if (static_cast<int>(ids.size()) >= e.o.max_ctx) { std::printf("ERR prompt_exceeds_ctx\n"); std::fflush(stdout); continue; }
            std::mt19937_64 rng(has_seed ? seed : ncsy_random_seed());
            const long h0 = e.n_hit, m0 = e.n_miss;

            // ---- choose the checkpoint to resume from ----
            int reused = 0;
            const Ckpt* best = nullptr;
            if (so.prefix_cache) {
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
            if (!e.kv_ensure_capacity(n)) {
                e.reset();
                live.clear();
                cks.clear();
                std::printf("ERR kv_oom\n");
                std::fflush(stdout);
                continue;
            }
            static const bool allow_spec_sampled = !std::getenv("NCSY_SPEC_SAMPLED") || std::atoi(std::getenv("NCSY_SPEC_SAMPLED")) != 0;
            const bool use_spec_req = serve_mtp && (temp <= 0.f || allow_spec_sampled);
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
                    if (!e.kv_ensure_capacity(std::min(e.o.max_ctx, e.past + MtpState::HIST_SLOTS))) { finish = "length"; break; }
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
                    if (!e.kv_ensure_capacity(e.past + 1)) { finish = "length"; break; }
                    e.forward(&next, 1, nullptr, 1);
                    live.push_back(next);
                    next = pick();
                }
            }
            const double tg_ms = (now_s() - tg0) * 1000.0;
            add_ckpt(use_spec_req);  // end of generation (covers the prompt and every token fed back)
            e.fold_counters();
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
    e.xe2.print_dispatch_stats();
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
    std::vector<float> h_stage(static_cast<size_t>(std::max(e0.CH, e1.CH)) * 3 * e0.D);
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
        if (reused == 0) { e0.past = 0; e1.past = 0; live.clear(); }
        prune();
        const double t0 = now_s();
        int done = reused;
        int next_cp = ((done / 4096) + 1) * 4096;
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

}  // namespace ncsy
