// ncx_sm86_stats.cpp - lists the routed-expert codec classes of a .strata pack (count, bytes, share of the p_hit weighted bytes).
// Tool of the nc-sm86 lane; build: g++ -O2 -I. ncx_sm86_stats.cpp ncx_pack.cpp libncx_zstd.a
#include "ncx_pack.hpp"

#include <cstdio>
#include <map>

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    ncx::Pack pk;
    std::string err;
    if (!pk.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    struct Acc { double n = 0, bytes = 0, hot = 0; };
    std::map<std::pair<int, int>, Acc> m;
    unsigned maxmag = 0;
    for (int i = 0; i < 2048; ++i) maxmag = pk.e8p[i] > maxmag ? pk.e8p[i] : maxmag;
    double tot = 0;
    for (auto& x : pk.experts) {
        auto& a = m[{x.c1, x.c2}];
        a.n += 1;
        a.bytes += x.bytes;
        a.hot += (double)x.bytes * x.p_hit;
        tot += (double)x.bytes * x.p_hit;
    }
    std::printf("experts %zu, e8p table max byte %u\n", pk.experts.size(), maxmag);
    for (auto& kv : m)
        std::printf("w1 code %d / w2 code %d : %6.0f experts, %7.3f GiB, %5.1f%% of the routing-weighted bytes\n", kv.first.first, kv.first.second, kv.second.n,
                    kv.second.bytes / 1073741824.0, 100.0 * kv.second.hot / tot);
    return 0;
}
