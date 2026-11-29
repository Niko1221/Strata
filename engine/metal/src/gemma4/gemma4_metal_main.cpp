// metal/src/gemma4/gemma4_metal_main.cpp - CLI for the Gemma 4 26B-A4B-IT Metal engine.
//
// --native FILE --tokens CSV [--n N] [--max-context C] [--dump-logits FILE]
// [--stream] [--arena-gb G] [--expert-profile P] [--save-expert-profile P]
// --dump-logits writes the prompt's last-row FP32 sampling-input logits (262144)
// and works with --n 0.  Greedy --n generation prints the token ids.  Unknown
// flags print usage and exit 2 (the q36_metal_main.cpp convention).
#include "gemma4/gemma4_metal.h"

#include "mtl_rt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t)x);
        s = e;
    }
    return v;
}

int32_t argmax_logits(const float* lg, int64_t nv) {
    int32_t best = 0;
    float bv = lg[0];
    for (int64_t i = 1; i < nv; ++i) {
        if (lg[i] > bv) {
            bv = lg[i];
            best = (int32_t)i;
        }
    }
    return best;
}

// Serve loop for terminal/serve StrataEngine (the q36 protocol): READY, then one
// "GEN <max_new> [key=value ...] <id,id,...>" per request, "T <id>" per token, "DONE ..." last.
// A reader thread owns stdin: "STOP" sets a flag that the prefill and decode loops check (the
// request ends with finish=cancel); "QUIT" or EOF ends the loop after the request in flight.
// Greedy only: a sampled request or an unknown key gets "ERR", never a silent fallback.
int serve_loop(strata::metal_gemma4::Gemma4MetalEngine& eng, int ctx) {
    static const char* const kKeys[] = {"temperature", "top_p", "top_k", "min_p", "seed",
                                        "penalty_last_n", "penalty_repeat", "penalty_freq", "penalty_present"};
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        std::string l;
        while (std::getline(std::cin, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l == "QUIT") break;
            if (l == "STOP") {
                stop.store(true);
                continue;
            }
            std::lock_guard<std::mutex> lk(mu);
            lines.push_back(l);
            cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(mu);
        eof = true;
        cv.notify_one();
    });
    std::printf("READY %d stop\n", ctx);
    std::fflush(stdout);
    const int64_t nv = eng.n_vocab();
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return eof || !lines.empty(); });
            if (lines.empty()) break;
            line = std::move(lines.front());
            lines.pop_front();
        }
        if (line.empty()) continue;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            continue;
        }
        stop.store(false);   // a STOP names the request before this one, not this one
        const char* p = line.c_str() + 4;
        while (*p == ' ') ++p;
        char* e_max = nullptr;
        const long long max_new = std::strtoll(p, &e_max, 10);
        if (e_max == p || max_new < 1) {
            std::printf("ERR bad max_new\n");
            std::fflush(stdout);
            continue;
        }
        p = e_max;
        bool sampled = false;
        std::string bad_key;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st, (size_t)(p - st));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) {
                p = st;
                break;
            }
            const std::string key = tk.substr(0, eq);
            bool known = false;
            for (const char* k : kKeys) known = known || key == k;
            if (!known) {
                bad_key = key;
                continue;
            }
            const float v = std::strtof(tk.c_str() + eq + 1, nullptr);
            if (key == "temperature" && v > 0.f) sampled = true;
            if (key == "penalty_repeat" && v != 1.f) sampled = true;
            if ((key == "penalty_freq" || key == "penalty_present") && v != 0.f) sampled = true;
        }
        if (!bad_key.empty()) {
            std::printf("ERR unsupported request key %s (gemma4 serve takes temperature, top_p, top_k, min_p, seed, penalty_*)\n",
                        bad_key.c_str());
            std::fflush(stdout);
            continue;
        }
        if (sampled) {
            std::printf("ERR gemma4 serve is greedy only: set temperature=0 and no penalties\n");
            std::fflush(stdout);
            continue;
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (ids.empty()) {
            std::printf("ERR bad request: ids\n");
            std::fflush(stdout);
            continue;
        }
        bool bad = false;
        for (int32_t id : ids) bad = bad || id < 0 || (int64_t)id >= nv;
        if (bad) {
            std::printf("ERR token id outside vocabulary\n");
            std::fflush(stdout);
            continue;
        }
        if ((int64_t)ids.size() + max_new > ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds context (%d)\n",
                        ids.size(), max_new, ctx);
            std::fflush(stdout);
            continue;
        }
        std::string err;
        eng.reset();
        const auto t_pf0 = Clock::now();
        const float* logits = nullptr;
        size_t done = 0;
        bool failed = false;
        while (done < ids.size() && !stop.load()) {
            const size_t T = std::min<size_t>(32, ids.size() - done);
            const bool last = (done + T == ids.size());
            if (!eng.forward_chunk(ids.data() + done, (int)T, last, false, logits, err)) {
                std::printf("ERR prefill: %s\n", err.c_str());
                std::fflush(stdout);
                failed = true;
                break;
            }
            done += T;
        }
        if (failed) continue;
        const double prompt_ms = ms_since(t_pf0);
        const auto t_dec0 = Clock::now();
        int32_t nx = done == ids.size() ? argmax_logits(logits, nv) : 0;
        long long produced = 0;
        const char* finish = "length";
        if (done < ids.size()) {
            finish = "cancel";
        } else {
            for (;;) {
                ++produced;
                std::printf("T %d\n", nx);
                std::fflush(stdout);
                if (nx == 1 || nx == 106) {
                    finish = "stop";
                    break;
                }
                if (produced >= max_new) break;
                if (stop.load()) {
                    finish = "cancel";
                    break;
                }
                if (!eng.forward_chunk(&nx, 1, true, false, logits, err)) {
                    std::printf("ERR decode: %s\n", err.c_str());
                    std::fflush(stdout);
                    finish = "cancel";
                    break;
                }
                nx = argmax_logits(logits, nv);
            }
        }
        const double decode_ms = ms_since(t_dec0);
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 0 0 0 0 0 0.0 %zu 0\n",
                    produced, ids.size(), prompt_ms, decode_ms, finish, ids.size());
        std::fflush(stdout);
    }
    reader.join();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, tokens_csv, dump_logits, profile_path, save_profile_path;
    std::string teacher_csv;
    int n_gen = 16;
    int ctx = 8192;
    bool stream = false;
    double arena_gb = -1.0;
    bool cpu_ref = false;
    bool serve_mode = false;

    bool q_mm = false;
    int q_trace_layer = -1;
    std::string q_trace_prefix;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--model" || a == "--native") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--serve") serve_mode = true;
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--n" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "--teacher" && i + 1 < argc) teacher_csv = argv[++i];
        else if ((a == "--ctx" || a == "--max-context") && i + 1 < argc) ctx = std::atoi(argv[++i]);
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits = argv[++i];
        else if (a == "--stream") stream = true;
        else if (a == "--arena-gb" && i + 1 < argc) { arena_gb = std::atof(argv[++i]); stream = true; }
        else if (a == "--save-expert-profile" && i + 1 < argc) save_profile_path = argv[++i];
        else if ((a == "--expert-profile" || a == "--profile") && i + 1 < argc) profile_path = argv[++i];
        else if (a == "--cpu-ref") cpu_ref = true;
        else if (a == "--q-mm") q_mm = true;
        else if (a == "--q-trace-layer" && i + 1 < argc) q_trace_layer = std::atoi(argv[++i]);
        else if (a == "--q-trace-prefix" && i + 1 < argc) q_trace_prefix = argv[++i];
        else {
            std::fprintf(stderr,
                         "usage: strata-gemma4-metal --native <gguf> --tokens <id,id,...> [--n N | --teacher <id,id,...>] [--max-context C] [--dump-logits F] [--stream] [--arena-gb G] [--expert-profile P] [--save-expert-profile P] [--cpu-ref] [--q-mm] [--q-trace-layer L --q-trace-prefix P]\n");
            return 2;
        }
    }

    if (ctx < 1 || ctx > 262144) {
        std::fprintf(stderr, "strata-gemma4-metal: --max-context must be 1..262144\n");
        return 2;
    }
    if (n_gen < 0) {
        std::fprintf(stderr, "strata-gemma4-metal: --n must be >= 0\n");
        return 2;
    }
    if (q_mm && cpu_ref) {
        std::fprintf(stderr, "strata-gemma4-metal: --q-mm requires the Metal forward path\n");
        return 2;
    }
    if ((q_trace_layer >= 0) != !q_trace_prefix.empty() || q_trace_layer < -1) {
        std::fprintf(stderr, "strata-gemma4-metal: --q-trace-layer and --q-trace-prefix must be set together\n");
        return 2;
    }
    if (q_trace_layer >= 0 && (q_trace_layer > 29 || n_gen != 0 ||
                               cpu_ref || serve_mode || !teacher_csv.empty())) {
        std::fprintf(stderr, "strata-gemma4-metal: Q tracing requires layer 0..29, --n 0, and a non-serve Metal run\n");
        return 2;
    }
    if (serve_mode && q_mm) {
        std::fprintf(stderr, "strata-gemma4-metal: --q-mm is diagnostic-only and unavailable in --serve mode\n");
        return 2;
    }
    if (model_path.empty() || (!serve_mode && tokens_csv.empty())) {
        std::fprintf(stderr, "strata-gemma4-metal: --native and --tokens are required\n");
        return 2;
    }

    strata::metal_gemma4::Gemma4MetalEngine eng;
    strata::metal_gemma4::Options opt;
    opt.ctx = ctx;
    opt.stream = stream;
    opt.arena_gb = arena_gb;
    opt.cpu_ref = cpu_ref;
    opt.profile_path = profile_path;
    opt.q_trace_layer = q_trace_layer;
    opt.q_trace_prefix = q_trace_prefix;
    std::string err;
    const double t_load0 = mtl::now_s();
    if (!eng.open(model_path, opt, err)) {
        std::fprintf(stderr, "strata-gemma4-metal: %s\n", err.c_str());
        return 1;
    }
    if (serve_mode) return serve_loop(eng, ctx);
    const double t_load = mtl::now_s() - t_load0;

    std::vector<int32_t> prompt = parse_ids(tokens_csv.c_str());
    if (prompt.empty()) {
        std::fprintf(stderr, "strata-gemma4-metal: empty prompt tokens\n");
        return 2;
    }
    for (int32_t id : prompt) {
        if (id < 0 || (int64_t)id >= eng.n_vocab()) {
            std::fprintf(stderr, "strata-gemma4-metal: token id outside vocabulary\n");
            return 2;
        }
    }
    const std::vector<int32_t> teacher = parse_ids(teacher_csv.c_str());
    for (int32_t id : teacher) {
        if (id < 0 || (int64_t)id >= eng.n_vocab()) {
            std::fprintf(stderr, "strata-gemma4-metal: --teacher token id outside vocabulary\n");
            return 2;
        }
    }
    if (!teacher.empty()) n_gen = (int)teacher.size();

    std::ofstream dump;
    if (!dump_logits.empty()) dump.open(dump_logits, std::ios::binary);

    // Prefill in forward_chunk-sized pieces; only the last piece needs logits.
    const double t_pf0 = mtl::now_s();
    const float* logits = nullptr;
    size_t done = 0;
    while (done < prompt.size()) {
        const size_t group_start = (done / 512) * 512;
        const size_t group_size = std::min<size_t>(512, prompt.size() - group_start);
        const bool use_q_mm = q_mm && group_size > 8;
        const size_t T = std::min<size_t>(32, prompt.size() - done);
        const bool last = (done + T == prompt.size());
        if (!eng.forward_chunk(prompt.data() + done, (int)T, last, use_q_mm, logits, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: forward error: %s\n", err.c_str());
            return 1;
        }
        done += T;
    }
    const double t_pf = mtl::now_s() - t_pf0;
    if (dump) dump.write((const char*)logits, 4 * eng.n_vocab());

    std::vector<int32_t> gen;
    const double t_dec0 = mtl::now_s();
    int32_t next_tok = argmax_logits(logits, eng.n_vocab());
    for (int step = 0; step < n_gen; ++step) {
        // --teacher: feed the given token (no argmax, no EOS stop); otherwise feed the previous argmax.
        const int32_t in_tok = teacher.empty() ? next_tok : teacher[(size_t)step];
        gen.push_back(in_tok);
        if (!eng.forward_chunk(&in_tok, 1, true, false, logits, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: decode error: %s\n", err.c_str());
            return 1;
        }
        if (dump) dump.write((const char*)logits, 4 * eng.n_vocab());
        next_tok = argmax_logits(logits, eng.n_vocab());
    }
    const double t_dec = mtl::now_s() - t_dec0;

    std::printf("gen:");
    for (int32_t id : gen) std::printf(" %d", id);
    std::printf("\n");
    std::fprintf(stderr, "timing: load=%.2fs prefill=%zu tok in %.2fs (%.1f tok/s) decode=%d tok in %.2fs (%.1f tok/s)\n",
                 t_load, prompt.size(), t_pf, prompt.size() / std::max(t_pf, 1e-6),
                 n_gen, t_dec, n_gen / std::max(t_dec, 1e-6));
    const auto st = eng.stream_stats();
    if (st.streamed) {
        const double total_acc = (double)(st.hits + st.misses);
        const double hit_pct = total_acc > 0 ? 100.0 * (double)st.hits / total_acc : 0.0;
        std::fprintf(stderr,
                     "stream: dense=%.2f MiB arena=%.2f MiB contig=%s hits=%llu misses=%llu (hit=%.1f%%) pre_hits=%llu pre_issued=%llu reads=%llu read_mb=%.2f\n",
                     st.dense_bytes / (1024.0 * 1024.0), st.arena_bytes / (1024.0 * 1024.0),
                     st.using_contig ? "yes" : "no",
                     (unsigned long long)st.hits, (unsigned long long)st.misses, hit_pct,
                     (unsigned long long)st.pre_hits, (unsigned long long)st.pre_issued,
                     (unsigned long long)st.reads, st.bytes_read / (1024.0 * 1024.0));
    }
    if (!save_profile_path.empty()) {
        if (!eng.save_expert_profile(save_profile_path, err)) {
            std::fprintf(stderr, "strata-gemma4-metal: save_expert_profile: %s\n", err.c_str());
            return 1;
        }
    }
    return 0;
}
