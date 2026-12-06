// src/kernels/route_pf_parity.cpp - the 1..4-row router plans with their lookups prefetched (STRATA_ROUTE_PF=1:
// route_and_plan_256x8_t1_pf / _m4_pf, dec2) against the kernels without it.  The switch is read once a process, so the
// test runs itself twice (--child FILE, the variable off and on) and compares the bytes: for 1..4 rows, random logits
// (ties, a hot set shared across rows), a residency table all resident and one with holes (the #871 empty plan), the
// blob addresses through slot_off and through slot * blob - ids, weights, the whole plan buffer and the error flag.
// --time: the time of a call (stream-serial, no graph), each arm in its own process.  GPU, synthetic, no model.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

constexpr int NE = 256, K = 8, maxT = 4, NSLOT = 300;
constexpr long long capx = (long long) maxT * K;
constexpr size_t plan_words = 2048;

struct Rig {
    float* dl = nullptr;
    int32_t *ids = nullptr, *res = nullptr, *pl = nullptr;
    float* w = nullptr;
    uint8_t* base = nullptr;
    unsigned long long* soff = nullptr;
    uint32_t* err = nullptr;
    cudaStream_t st{};
    Rig() {
        ck(cudaMalloc(&dl, (size_t) maxT * NE * 4));
        ck(cudaMalloc(&ids, maxT * K * 4));
        ck(cudaMalloc(&w, maxT * K * 4));
        ck(cudaMalloc(&res, NE * 4));
        ck(cudaMalloc(&pl, plan_words * 4));
        ck(cudaMalloc(&base, 1 << 20));
        ck(cudaMalloc(&soff, NSLOT * 8));
        std::vector<unsigned long long> so(NSLOT);
        for (int i = 0; i < NSLOT; ++i) so[i] = (unsigned long long) ((i * 7919) % 997) * 512ull;
        ck(cudaMemcpy(soff, so.data(), so.size() * 8, cudaMemcpyHostToDevice));
        ck(cudaMallocHost(&err, 8));
        ck(cudaStreamCreate(&st));
    }
};

int child(const char* path) {
    Rig r;
    FILE* f = std::fopen(path, "wb");
    if (!f) return 2;
    std::mt19937 g(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int hole = 0; hole < 2; ++hole) {
        std::vector<int32_t> rt(NE);
        for (int e = 0; e < NE; ++e) rt[e] = (e * 37 + 5) % NSLOT;
        if (hole) for (int e = 0; e < NE; e += 3) rt[e] = -1;
        ck(cudaMemcpy(r.res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
        for (int use_off = 0; use_off < 2; ++use_off)
            for (int T = 1; T <= maxT; ++T)
                for (int trial = 0; trial < 40; ++trial) {
                    std::vector<float> lg((size_t) T * NE);
                    for (int t = 0; t < T; ++t)
                        for (int e = 0; e < NE; ++e) {
                            float v = nd(g);
                            if (e < 24) v += 2.5f;
                            if (trial % 4 == 0 && e % 16 == 0) v = 3.0f;
                            lg[(size_t) t * NE + e] = v;
                        }
                    ck(cudaMemcpy(r.dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
                    ck(cudaMemset(r.pl, 0x5a, plan_words * 4));
                    ck(cudaMemset(r.ids, 0, maxT * K * 4));
                    ck(cudaMemset(r.w, 0, maxT * K * 4));
                    r.err[0] = 0;
                    k::route_and_plan_256x8(r.dl, r.ids, r.w, T, r.res, r.base, use_off ? r.soff : nullptr, 4096, r.pl, capx,
                                            r.st, r.err);
                    ck(cudaStreamSynchronize(r.st));
                    std::vector<int32_t> a(plan_words), ia(maxT * K);
                    std::vector<float> wa(maxT * K);
                    ck(cudaMemcpy(a.data(), r.pl, plan_words * 4, cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(ia.data(), r.ids, ia.size() * 4, cudaMemcpyDeviceToHost));
                    ck(cudaMemcpy(wa.data(), r.w, wa.size() * 4, cudaMemcpyDeviceToHost));
                    // the plan's blob addresses as offsets from cache_base (each process has its own allocation)
                    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
                    for (long long j = 0; j < capx; ++j) {
                        unsigned long long v;
                        std::memcpy(&v, &a[(size_t) (ptr_off + 2 * j)], 8);
                        if (v != 0x5a5a5a5a5a5a5a5aull) v -= (unsigned long long) (uintptr_t) r.base;
                        std::memcpy(&a[(size_t) (ptr_off + 2 * j)], &v, 8);
                    }
                    std::fwrite(a.data(), 4, a.size(), f);
                    std::fwrite(ia.data(), 4, ia.size(), f);
                    std::fwrite(wa.data(), 4, wa.size(), f);
                    std::fwrite(r.err, 4, 1, f);
                }
    }
    std::fclose(f);
    return 0;
}

void timing() {
    Rig r;
    std::vector<int32_t> rt(NE);
    for (int e = 0; e < NE; ++e) rt[e] = (e * 37 + 5) % NSLOT;
    ck(cudaMemcpy(r.res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
    std::vector<float> lg((size_t) maxT * NE);
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& x : lg) x = nd(g);
    ck(cudaMemcpy(r.dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1));
    for (int T = 1; T <= maxT; ++T) {
        for (int i = 0; i < 50; ++i) k::route_and_plan_256x8(r.dl, r.ids, r.w, T, r.res, r.base, r.soff, 4096, r.pl, capx, r.st, r.err);
        const int it = 2000;
        ck(cudaEventRecord(e0, r.st));
        for (int i = 0; i < it; ++i) k::route_and_plan_256x8(r.dl, r.ids, r.w, T, r.res, r.base, r.soff, 4096, r.pl, capx, r.st, r.err);
        ck(cudaEventRecord(e1, r.st)); ck(cudaEventSynchronize(e1));
        float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("  T%d: %.2f us a call\n", T, 1000.f * ms / it);
    }
}

std::vector<char> slurp(const std::string& p) {
    std::vector<char> v;
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return v;
    std::fseek(f, 0, SEEK_END);
    v.resize((size_t) std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    std::fclose(f);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_Q4_OPT)
    std::puts("route_pf_parity: skip (not a q4_lite build)");
    return 0;
#else
    if (!k::route_and_plan_256x8_supported()) { std::puts("route_pf_parity: skip (no fused plan here)"); return 0; }
    if (argc > 2 && std::string(argv[1]) == "--child") return child(argv[2]);
    const std::string self = argv[0];
    if (argc > 1 && std::string(argv[1]) == "--time") {
        std::printf("STRATA_ROUTE_PF=0:\n");
        if (std::system(("STRATA_ROUTE_PF=0 " + self + " --time-child").c_str()) != 0) return 2;
        std::printf("STRATA_ROUTE_PF=1:\n");
        return std::system(("STRATA_ROUTE_PF=1 " + self + " --time-child").c_str()) != 0 ? 2 : 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--time-child") { timing(); return 0; }
    const std::string pa = "/tmp/route_pf_a.bin", pb = "/tmp/route_pf_b.bin";
    if (std::system(("STRATA_ROUTE_PF=0 " + self + " --child " + pa).c_str()) != 0) return 2;
    if (std::system(("STRATA_ROUTE_PF=1 " + self + " --child " + pb).c_str()) != 0) return 2;
    const std::vector<char> a = slurp(pa), b = slurp(pb);
    std::remove(pa.c_str());
    std::remove(pb.c_str());
    const bool same = !a.empty() && a == b;
    std::printf("route_pf_parity: T 1..4, 40 trials, holes and slot_off both ways: %s (%zu bytes)\n",
                same ? "bitwise equal" : "DIFFER", a.size());
    return same ? 0 : 1;
#endif
}
