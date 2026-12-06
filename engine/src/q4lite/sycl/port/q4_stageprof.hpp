// src/q4lite/sycl/port/q4_stageprof.hpp - STRATA_Q4_STAGE_PROF=1 (measurement only, off by default): after every stage of a prompt batch (N >= 64) the stream is synchronised and the host time since the
// last mark is added to that stage; the per-stage totals are printed at exit ("STAGEPROF").  The syncs cost some speed: read the shares, not the absolute rates.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

namespace strata::q4lite {

struct StageProf {
    bool on = false;
    std::map<std::string, double> ms;
    long forwards = 0, tokens = 0;
    std::chrono::steady_clock::time_point last;
    StageProf() { const char* e = std::getenv("STRATA_Q4_STAGE_PROF"); on = e && e[0] && e[0] != '0'; }
    ~StageProf() {
        if (!on || ms.empty()) return;
        double tot = 0;
        for (auto& kv : ms) tot += kv.second;
        std::printf("STAGEPROF %ld prompt batches, %ld tokens, %.1f ms in stages\n", forwards, tokens, tot);
        std::vector<std::pair<std::string, double>> v(ms.begin(), ms.end());
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.second > b.second; });
        for (auto& kv : v) std::printf("STAGEPROF %9.1f ms %5.1f %%  %s\n", kv.second, 100.0 * kv.second / (tot > 0 ? tot : 1), kv.first.c_str());
        std::fflush(stdout);
    }
};
inline StageProf& sprof() { static StageProf p; return p; }
inline void sp_mark(int N, cudaStream_t s, const char* name) {
    StageProf& p = sprof();
    if (!p.on || N < 64) return;
    cudaStreamSynchronize(s);
    const auto now = std::chrono::steady_clock::now();
    p.ms[name] += std::chrono::duration<double, std::milli>(now - p.last).count();
    p.last = now;
}
inline void sp_begin(int N, cudaStream_t s) {
    StageProf& p = sprof();
    if (!p.on || N < 64) return;
    cudaStreamSynchronize(s);
    p.last = std::chrono::steady_clock::now();
    ++p.forwards;
    p.tokens += N;
}

}  // namespace strata::q4lite
