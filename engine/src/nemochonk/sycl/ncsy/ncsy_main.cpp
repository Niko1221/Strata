// ncsy_main.cpp - driver of the Intel SYCL NemoChonk engine: greedy generation, logit dumps for golden/KL, speed rows.
//   ncsy --pack P.strata --idx P.idx --prompts prompts.txt --gen N [--dump out.bin] [--chunk 1024] [--ctx 32768] [--pool-gib X] [--prof]
//   ncsy --pack ... --bench-prefill 4096 [--bench-decode 64]
// prompts.txt: one prompt per line: "<name> <id> <id> ..."
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

using namespace ncsy;

static void topk64(const float* l, int V, int32_t* ids, float* vals, float* lse) {
    std::vector<int> ix(V);
    std::iota(ix.begin(), ix.end(), 0);
    std::partial_sort(ix.begin(), ix.begin() + 64, ix.end(), [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    float m = l[ix[0]];
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(l[i] - m));
    *lse = m + static_cast<float>(std::log(s));
    for (int i = 0; i < 64; ++i) { ids[i] = ix[i]; vals[i] = l[ix[i]]; }
}

int main(int argc, char** argv) {
    Opts o;
    std::string prompts, dump;
    int gen = 16, bench_prefill = 0, bench_decode = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--pack") o.pack = nx();
        else if (a == "--idx") o.idx = nx();
        else if (a == "--prompts") prompts = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--dump") dump = nx();
        else if (a == "--chunk") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--prof") o.prof = true;
        else if (a == "--bench-prefill") bench_prefill = std::atoi(nx().c_str());
        else if (a == "--bench-decode") bench_decode = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    try {
        Engine E;
        std::fprintf(stderr, "[ncsy] device %s\n", E.q.get_device().get_info<sycl::info::device::name>().c_str());
        E.load(o);
        const int V = E.V;
        std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
        if (!prompts.empty()) {
            std::ifstream f(prompts);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name;
                ss >> name;
                std::vector<int32_t> ids;
                int x;
                while (ss >> x) ids.push_back(x);
                if (ids.empty()) continue;
                E.reset();
                const double t0 = now_s();
                std::vector<float> lg;
                const int nlog = std::min<int>(64, static_cast<int>(ids.size()));
                E.forward(ids.data(), static_cast<int>(ids.size()), &lg, nlog);
                const double t1 = now_s();
                std::vector<int32_t> gens;
                // the prompt positions: top-64 per logged position
                if (df) {
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), nlog, static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    for (int r = 0; r < nlog; ++r) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(lg.data() + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                }
                int32_t nxt = E.next_token_greedy_from(lg.data() + static_cast<size_t>(nlog - 1) * V);
                gens.push_back(nxt);
                const double t2 = now_s();
                for (int g = 1; g < gen; ++g) {
                    std::vector<float> l1;
                    E.forward(&nxt, 1, &l1, 1);
                    if (df) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(l1.data(), V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                    nxt = E.next_token_greedy_from(l1.data());
                    gens.push_back(nxt);
                }
                const double t3 = now_s();
                std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                for (auto g : gens) std::printf(" %d", g);
                std::printf("  | prefill %.2fs (%.1f tok/s) decode %.1f tok/s (incl. host argmax)\n", t1 - t0, ids.size() / (t1 - t0), (gen > 1) ? (gen - 1) / (t3 - t2) : 0.0);
                std::fflush(stdout);
            }
        }
        if (df) std::fclose(df);
        if (bench_prefill > 0) {
            std::vector<int32_t> ids(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ids[i] = 1000 + (i * 7919) % 50000;
            E.reset();
            const double t0 = now_s();
            E.forward(ids.data(), bench_prefill, nullptr, 1);
            const double t1 = now_s();
            std::printf("BENCH prefill %d tokens: %.2fs = %.1f tok/s (expert hits %ld misses %ld)\n", bench_prefill, t1 - t0, bench_prefill / (t1 - t0), E.n_hit, E.n_miss);
            if (bench_decode > 0) {
                int32_t tok = ids.back();
                E.n_hit = E.n_miss = 0;
                const double d0 = now_s();
                for (int g = 0; g < bench_decode; ++g) {
                    E.forward(&tok, 1, nullptr, 1);
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                std::printf("BENCH decode %d tokens: %.2fs = %.2f tok/s (expert hits %ld misses %ld)\n", bench_decode, d1 - d0, bench_decode / (d1 - d0), E.n_hit, E.n_miss);
            }
        }
        if (o.prof) for (auto& kv : E.prof.t) std::printf("PROF %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]);
        std::printf("expert hits %ld misses %ld resident %d\n", E.n_hit, E.n_miss, E.n_resident);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncsy error: %s\n", e.what());
        return 1;
    }
    return 0;
}
