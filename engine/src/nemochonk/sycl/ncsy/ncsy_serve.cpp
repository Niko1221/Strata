// ncsy_serve.cpp - see ncsy_serve.hpp
#include "ncsy_serve.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <memory>
#include <random>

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
}

size_t lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    const size_t n = std::min(std::min(a.size(), b.size()), lim);
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// host sampler over the top candidates of one logits row (temperature, top_k, top_p, min_p)
int sample(const std::vector<float>& lg, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int NC = 512;
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<int>(i);
    std::partial_sort(idx.begin(), idx.begin() + NC, idx.end(), [&](int a, int b) { return lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)]; });
    int n = NC;
    if (top_k > 0) n = std::min(n, top_k);
    std::vector<double> p(static_cast<size_t>(n));
    const double mx = lg[static_cast<size_t>(idx[0])];
    double sum = 0;
    for (int i = 0; i < n; ++i) { p[static_cast<size_t>(i)] = std::exp((lg[static_cast<size_t>(idx[static_cast<size_t>(i)])] - mx) / temp); sum += p[static_cast<size_t>(i)]; }
    for (auto& v : p) v /= sum;
    int keep = n;
    if (min_p > 0) { for (int i = 0; i < n; ++i) if (p[static_cast<size_t>(i)] < min_p * p[0]) { keep = i; break; } }
    if (top_p < 1.0f) { double c = 0; for (int i = 0; i < keep; ++i) { c += p[static_cast<size_t>(i)]; if (c >= top_p) { keep = i + 1; break; } } }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[static_cast<size_t>(i)];
    const double r = std::uniform_real_distribution<double>(0.0, tot)(rng);
    double c = 0;
    for (int i = 0; i < keep; ++i) { c += p[static_cast<size_t>(i)]; if (r <= c) return idx[static_cast<size_t>(i)]; }
    return idx[0];
}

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
    std::vector<float> row(static_cast<size_t>(V));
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
            const bool use_spec_req = serve_mtp && (temp <= 0.f) && !has_new_img;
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
                e.q.memcpy(row.data(), e.logits, static_cast<size_t>(V) * 4).wait();
                return sample(row, temp, top_p, min_p, top_k, rng);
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
                while (!stop && gen_cnt < limit) {
                    if (stop_req()) { finish = "stopped"; break; }
                    const int budget = limit - gen_cnt;
                    mtp_spec_cycle(e, next, budget, em, stop);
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

}  // namespace ncsy
