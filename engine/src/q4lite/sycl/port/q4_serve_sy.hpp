// src/q4lite/sycl/port/q4_serve_sy.hpp - `strata-q4-lite --serve` line protocol for the Intel SYCL .strata engine.
//
// Implements the full StrataEngine text-pipe protocol expected by terminal/serve/server.py:
//   INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=sycl ...
//   READY <max_ctx> stop
//   GEN <max_new> [key=value ...] id,id,...  |  STOP  |  QUIT
//   [IMG <i> <n_tok>]  [RESUME <n>]  PP <done> <total> <ms> <tok/s>  T <id>  [SPEC ...]  [SPEC2 ...]  STAT ...  DONE ...
//
// Supports Tier A (100% VRAM) & Tier B (hot VRAM + 128 MiB USM pinned host slabs), prefix session reuse (`RESUME`),
// Dual-Coda Loop Adapter (`loop_passes=1` per-request bypass), 27L Vision (`image=<pct-encoded>`),
// 1-Layer Co-Trained MTP (stock & Dec-7 ISTA-DASLab `MTP-20261207.strata`, 64K screen head, greedy & sampled),
// and Qwen4-DFlash2 (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`, greedy & sampled).
#pragma once

#include "q4_dflash2_sy.hpp"
#include "q4_engine.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace strata::q4lite {

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A", extra_info;
    int loop_passes = 0;
    int layers = 40, vocab = 248320, hcD = 8192;
    std::vector<int> eos = {248046, 248044};
    int vram_ranks = 0, host_ranks = 0;
    double h2d_mb_per_tok = 0.0;
    MtpEngine* mtp = nullptr;
    int spec_k = 2;
    Q4Dflash2* dflash2 = nullptr;
    int df2_k = 7;
    float draft_conf = 0.0f;
    Q4Vision* vision = nullptr;
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;
inline void proto(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    FILE* o = g_out ? g_out : stdout;
    fputs(buf, o);
    fputc('\n', o);
    fflush(o);
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                const bool quit = (line == "QUIT");
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_image = false;
    std::vector<std::string> images;
    int loop_passes = 0;
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

inline std::string pct_decode(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() &&
            std::isxdigit(static_cast<unsigned char>(s[i + 1])) &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {
            o += static_cast<char>(std::strtol(s.substr(i + 1, 2).c_str(), nullptr, 16));
            i += 2;
        } else {
            o += s[i];
        }
    }
    return o;
}

inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] <ids>";
        return false;
    }
    char* e = nullptr;
    const long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = static_cast<int>(mn);
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        const double d = std::atof(val.c_str());
        if (key == "image") { r.has_image = true; r.images.push_back(pct_decode(val)); }
        else if (key == "temperature") r.temperature = static_cast<float>(d);
        else if (key == "top_p") r.top_p = static_cast<float>(d);
        else if (key == "top_k") { const int tk = static_cast<int>(d); r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "min_p") r.min_p = static_cast<float>(d);
        else if (key == "seed") r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        else if (key == "penalty_repeat") r.pen_repeat = static_cast<float>(d);
        else if (key == "penalty_freq") r.pen_freq = static_cast<float>(d);
        else if (key == "penalty_present") r.pen_present = static_cast<float>(d);
        else if (key == "penalty_last_n") r.pen_last_n = static_cast<int>(d);
        else if (key == "pen_from") r.pen_from = static_cast<int>(d);
        else if (key == "loop_passes") r.loop_passes = static_cast<int>(d);
        else if (key == "loop_cd_omega" || key == "loop_cd_thinking") continue;
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        const long v = std::strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(static_cast<int>(v));
        p = static_cast<size_t>(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97) {
        if (!std::isfinite(lg[i])) return false;
    }
    return true;
}

inline void apply_penalties(float* lg, int V, const GenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng) {
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0.0;
    for (int i = 0; i < n; ++i) { pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0.0;
    if (q.top_p < 1.0f) {
        for (int i = 0; i < cut; ++i) {
            acc += pr[i] / z;
            if (acc >= q.top_p) { cut = i + 1; break; }
        }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double r = std::uniform_real_distribution<double>(0.0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0.0) return idx[i]; }
    return idx[cut - 1];
}

}  // namespace serve_detail

inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx, hcD = cfg.hcD;
    const bool vis_on = (cfg.vision && cfg.vision->loaded());
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=sycl model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d loop=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks,
          cfg.dflash2 ? "dflash2" : (cfg.mtp ? "mtp" : "off"),
          vis_on ? 1 : 0, cfg.loop_passes >= 2 ? 1 : 0,
          cfg.loop_passes >= 2 ? (" loop_passes=" + std::to_string(cfg.loop_passes)).c_str() : "",
          cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    float* d_prev_r39 = nullptr;
    if (cfg.mtp) {
        if (cudaMalloc(reinterpret_cast<void**>(&d_prev_r39), static_cast<size_t>(hcD) * sizeof(float)) != cudaSuccess) {
            proto("ERR mtp: failed to allocate d_prev_r39");
            return 1;
        }
    }
    struct PrevFree { float* p; ~PrevFree() { if (p) cudaFree(p); } } prev_free{d_prev_r39};

    LineInput in;
    in.start();
    std::string line, err;
    bool mm_dirty = false;
    bool res_bypass = false;
    bool mtp_sync_ok = false;
    std::vector<int> tok;
    int fed = 0;
    std::vector<float> lg;
    std::vector<int> cnt, top1_buf;
    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };

    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);

        const double t_pic0 = now_s();
        std::vector<Q4VisionSpan> vis_spans;
        std::vector<int32_t> mrope_tab;
        bool mm_req = false;
        const int img_tok = vis_on ? cfg.vision->cfg().image_token : 248056;
        if (q.has_image || std::find(q.ids.begin(), q.ids.end(), img_tok) != q.ids.end()) {
            if (!q.has_image) { proto("ERR image: 0 files for the image placeholders"); continue; }
            if (!vis_on) {
                proto("ERR image: this engine runs without its picture reader (start it with --vision Qwen4-35B-A3B-Vision.strata; pictures are off)");
                continue;
            }
            if (cfg.loop_passes >= 2 && q.loop_passes != 1) {
                proto("ERR image: pictures with the Loop are not supported yet (send loop_passes=1)");
                continue;
            }
            std::vector<int> exp_ids;
            int pos_delta = 0;
            double vis_ms = 0.0;
            std::string ierr;
            if (!cfg.vision->prepare_prompt(q.ids, q.images, max_ctx, exp_ids, vis_spans, mrope_tab, pos_delta, vis_ms, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            for (size_t si = 0; si < vis_spans.size(); ++si) proto("IMG %zu %d", si + 1, vis_spans[si].n_tokens);
            std::fprintf(stderr, "[vision] %zu picture(s), expanded to %zu prompt tokens in %.2f s\n",
                         vis_spans.size(), exp_ids.size(), vis_ms / 1000.0);
            q.ids = std::move(exp_ids);
            mm_req = true;
        }

        bool bypass = false;
        if (q.loop_passes != 0) {
            if (q.loop_passes == 1) bypass = cfg.loop_passes >= 2;
            else if (q.loop_passes != cfg.loop_passes) {
                proto("ERR loop_passes: 1 or %d (the loaded --loop), got %d", cfg.loop_passes >= 2 ? cfg.loop_passes : 1, q.loop_passes);
                continue;
            }
        }

        const int T0 = static_cast<int>(q.ids.size());
        if (T0 == 0) { proto("ERR empty prompt"); continue; }
        if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); continue; }
        bool bad_id = false;
        for (int t : q.ids) bad_id = bad_id || t < 0 || t >= V;
        if (bad_id) { proto("ERR token id out of range (vocab %d)", V); continue; }

        std::mt19937_64 rng(q.seed ? q.seed : std::random_device{}());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));

        if (mm_req) {
            if (!E.set_mrope_table(mrope_tab.data(), static_cast<int>(mrope_tab.size() / 3), err)) {
                proto("ERR image: %s", err.c_str());
                return 1;
            }
            mm_dirty = true;
            tok.clear();
            fed = 0;
        } else if (mm_dirty) {
            E.clear_mrope_table();
            mm_dirty = false;
            tok.clear();
            fed = 0;
        }

        int common = 0;
        {
            const int m = std::min<int>(static_cast<int>(tok.size()), T0);
            while (common < m && tok[static_cast<size_t>(common)] == q.ids[static_cast<size_t>(common)]) ++common;
        }
        int start = 0;
        if (!mm_req && fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;
        if (start > 0 && bypass != res_bypass) start = 0;
        if (start > 0 && cfg.mtp && (!mtp_sync_ok || cfg.mtp->pos() != start - 1)) start = 0;
        if (start > 0 && cfg.dflash2 && cfg.dflash2->pos() != start) start = 0;

        if (start == 0) {
            E.reset();
            if (cfg.mtp) { cfg.mtp->reset(); mtp_sync_ok = false; }
            if (cfg.dflash2) cfg.dflash2->reset(E.stream());
            fed = 0;
        }
        if (cfg.loop_passes >= 2) { E.set_loop_bypass(bypass); res_bypass = bypass; }
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        const double t0 = mm_req ? t_pic0 : now_s();
        const bool greedy_plain = (q.temperature <= 0.0f && !q.has_penalty());
        int first_greedy_tok = -1;
        int done = start;
        bool cancelled = false;
        lg.clear();

        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = (done + n >= T0);
            if (mm_req) {
                if (!E.forward_multimodal(q.ids.data() + done, n, vis_spans.data(), vis_spans.size(), done,
                                          last ? 1 : 0, last ? &lg : nullptr, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
            } else if (last && greedy_plain && n <= 16) {
                if (!E.forward_top1(q.ids.data() + done, n, top1_buf, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                first_greedy_tok = top1_buf.back();
            } else {
                if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
            }

            if (cfg.dflash2 && !mm_req && E.taps_dev()) {
                if (!cfg.dflash2->ingest_taps(E.taps_dev(), n, done, E.stream(), err)) {
                    proto("ERR dflash2: %s", err.c_str());
                    return 1;
                }
            }
            if (cfg.mtp && !mm_req) {
                if (done > 0) {
                    const int boundary_tok = q.ids[static_cast<size_t>(done)];
                    if (!cfg.mtp->prefill_kv(d_prev_r39, &boundary_tok, 1, err)) {
                        proto("ERR mtp: %s", err.c_str());
                        return 1;
                    }
                }
                if (n > 1) {
                    if (!cfg.mtp->prefill_kv(E.device_last_streams(), q.ids.data() + done + 1, n - 1, err)) {
                        proto("ERR mtp: %s", err.c_str());
                        return 1;
                    }
                }
                cudaMemcpy(d_prev_r39, E.device_last_streams() + static_cast<size_t>(n - 1) * hcD,
                           static_cast<size_t>(hcD) * sizeof(float), cudaMemcpyDeviceToDevice);
                mtp_sync_ok = true;
            } else if (cfg.mtp && mm_req) {
                mtp_sync_ok = false;
            }

            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load()) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            mtp_sync_ok = false;
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f",
                  (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        int made = 0;
        long spec_offered = 0, spec_accepted = 0;
        const char* finish = "length";
        const double t1 = now_s();

        if (limit > 0) {
            int first_tok = -1;
            if (greedy_plain && !mm_req && first_greedy_tok >= 0) {
                first_tok = first_greedy_tok;
            } else {
                if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) {
                    finish = "nonfinite";
                } else {
                    apply_penalties(lg.data(), V, q, tok, cnt);
                    first_tok = pick(lg.data(), V, q, rng);
                }
            }

            if (first_tok >= 0) {
                tok.push_back(first_tok);
                ++made;
                proto("T %d", first_tok);
                if (is_eos(first_tok)) finish = "stop";
                else if (in.stop.load()) finish = "cancel";
            }

            if (made < limit && std::strcmp(finish, "length") == 0) {
                MtpSampleParams sp;
                sp.temperature = q.temperature;
                sp.top_p = q.top_p;
                sp.min_p = q.min_p;
                sp.top_k = q.top_k;
                sp.pen_repeat = q.pen_repeat;
                sp.pen_freq = q.pen_freq;
                sp.pen_present = q.pen_present;
                sp.pen_last_n = q.pen_last_n;
                sp.pen_from = q.pen_from;

                if (cfg.dflash2 && !mm_req && cfg.df2_k > 0) {
                    Df2Stats dst{};
                    bool nonfin = false;
                    const bool ok = cfg.dflash2->generate_serve(
                        E, first_tok, limit - made, cfg.df2_k, cfg.draft_conf, sp, rng, tok,
                        [&](int t) {
                            ++made;
                            proto("T %d", t);
                            if (is_eos(t)) { finish = "stop"; return false; }
                            if (in.stop.load()) { finish = "cancel"; return false; }
                            return true;
                        },
                        [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; },
                        nonfin, dst, err);
                    if (!ok) { proto("ERR dflash2: %s", err.c_str()); return 1; }
                    if (nonfin) finish = "nonfinite";
                    spec_offered = dst.draft_proposed;
                    spec_accepted = dst.draft_accepted;
                    fed = E.pos();
                    if (dst.verify_cycles > 0) {
                        proto("SPEC rounds=%d tokens=%d width=%d forced=0 ext_rounds=0 ext_drafted=0 mtp_rounds=%d mtp_drafted=%d mtp_accepted=%d lk_rounds=0 lk_drafted=0 lk_accepted=0 num_rounds=0 num_drafted=0 num_accepted=0 verify_ms=%.1f",
                              dst.verify_cycles, made - 1, dst.verify_cycles + dst.draft_proposed,
                              dst.verify_cycles, dst.draft_proposed, dst.draft_accepted, dst.verify_ms);
                    }
                } else if (cfg.mtp && !mm_req && cfg.spec_k > 0) {
                    MtpStats mst{};
                    bool nonfin = false;
                    const bool ok = cfg.mtp->generate_serve(
                        E, first_tok, d_prev_r39, limit - made, cfg.spec_k, sp, rng, tok,
                        [&](int t) {
                            ++made;
                            proto("T %d", t);
                            if (is_eos(t)) { finish = "stop"; return false; }
                            if (in.stop.load()) { finish = "cancel"; return false; }
                            return true;
                        },
                        [&]() { if (in.stop.load()) { finish = "cancel"; return true; } return false; },
                        nonfin, mst, err);
                    if (!ok) { proto("ERR mtp: %s", err.c_str()); return 1; }
                    if (nonfin) finish = "nonfinite";
                    spec_offered = mst.draft_proposed;
                    spec_accepted = mst.draft_accepted;
                    fed = E.pos();
                    if (cfg.mtp->device_last_r39() && cfg.mtp->pos() == fed - 1) {
                        cudaMemcpy(d_prev_r39, cfg.mtp->device_last_r39(), static_cast<size_t>(hcD) * sizeof(float), cudaMemcpyDeviceToDevice);
                        mtp_sync_ok = true;
                    } else {
                        mtp_sync_ok = false;
                    }
                    if (mst.verify_cycles > 0) {
                        proto("SPEC rounds=%d tokens=%d width=%d forced=0 ext_rounds=0 ext_drafted=0 mtp_rounds=%d mtp_drafted=%d mtp_accepted=%d lk_rounds=0 lk_drafted=0 lk_accepted=0 num_rounds=0 num_drafted=0 num_accepted=0 verify_ms=%.1f",
                              mst.verify_cycles, made - 1, mst.verify_cycles + mst.draft_proposed,
                              mst.verify_cycles, mst.draft_proposed, mst.draft_accepted, mst.verify_ms);
                        std::string d;
                        for (int j = 0; j < 8 && mst.step_proposed[j] > 0; ++j) {
                            d += (j ? "," : "") + std::to_string(mst.step_accepted[j]) + "/" + std::to_string(mst.step_proposed[j]);
                        }
                        if (!d.empty()) proto("SPEC2 depth=%s", d.c_str());
                    }
                } else {
                    int cur = first_tok;
                    while (made < limit) {
                        const int pos_before = E.pos();
                        if (greedy_plain) {
                            if (!E.forward_top1(&cur, 1, top1_buf, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                            cur = top1_buf[0];
                        } else {
                            if (!E.forward(&cur, 1, 1, &lg, err)) { proto("ERR forward: %s", err.c_str()); return 1; }
                            if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                            apply_penalties(lg.data(), V, q, tok, cnt);
                            cur = pick(lg.data(), V, q, rng);
                        }
                        if (cfg.dflash2 && !mm_req && E.taps_dev()) {
                            if (!cfg.dflash2->ingest_taps(E.taps_dev(), 1, pos_before, E.stream(), err)) {
                                proto("ERR dflash2: %s", err.c_str());
                                return 1;
                            }
                        }
                        fed = E.pos();
                        tok.push_back(cur);
                        ++made;
                        proto("T %d", cur);
                        if (is_eos(cur)) { finish = "stop"; break; }
                        if (in.stop.load()) { finish = "cancel"; break; }
                    }
                    mtp_sync_ok = false;
                }
            }
        }

        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::strcmp(finish, "nonfinite") == 0) {
            tok.clear();
            fed = 0;
            E.reset();
            if (cfg.mtp) { cfg.mtp->reset(); mtp_sync_ok = false; }
            if (cfg.dflash2) cfg.dflash2->reset(E.stream());
        }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f",
              cfg.h2d_mb_per_tok,
              made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              (T0 - start) > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0",
              made, T0, prompt_ms, decode_ms, finish, spec_accepted, spec_offered, start);
    }
    return 0;
}

}  // namespace strata::q4lite
