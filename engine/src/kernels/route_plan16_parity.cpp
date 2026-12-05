// src/kernels/route_plan16_parity.cpp - 9..16 rows routed (256 experts, top-8) and planned in one launch
// (route_and_plan_256x8 with route_and_plan_256x8_wide_on, dec2) against the two launches the verify path made for them:
// native_router_topk_logits, then resident_plan(skip = nullptr).  Random logits (with ties and repeated experts across rows),
// a residency table with every expert resident, then one with a hole (the #871 empty plan): ids, weights, the whole plan
// buffer and the error flag must be bitwise equal.  Timing of both.  GPU, synthetic, no model.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

int main() {
#if !defined(STRATA_Q4_OPT)
    std::puts("route_plan16_parity: skip (not a q4_lite build)");
    return 0;
#else
    if (!k::route_and_plan_256x8_wide_on()) { std::puts("route_plan16_parity: skip (the 16-row fused launch is off here)"); return 0; }
    const int NE = 256, K = 8, maxT = 16;
    const long long capx = (long long) maxT * K;
    const size_t plan_words = 8192;
    std::mt19937 r(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    float* dl; int32_t *ids0, *ids1, *res, *pl0, *pl1; float *w0, *w1; uint8_t* base; uint32_t* err;
    ck(cudaMalloc(&dl, (size_t) maxT * NE * 4));
    ck(cudaMalloc(&ids0, maxT * K * 4)); ck(cudaMalloc(&ids1, maxT * K * 4));
    ck(cudaMalloc(&w0, maxT * K * 4)); ck(cudaMalloc(&w1, maxT * K * 4));
    ck(cudaMalloc(&res, NE * 4));
    ck(cudaMalloc(&pl0, plan_words * 4)); ck(cudaMalloc(&pl1, plan_words * 4));
    ck(cudaMalloc(&base, 1 << 20));
    ck(cudaMallocHost(&err, 8));
    cudaStream_t st; ck(cudaStreamCreate(&st));
    int failures = 0;
    for (int hole = 0; hole < 2; ++hole) {
        std::vector<int32_t> rt(NE);
        for (int e = 0; e < NE; ++e) rt[e] = (e * 37) % NE;   // a permuted slot table
        if (hole) for (int e = 0; e < NE; e += 3) rt[e] = -1;
        ck(cudaMemcpy(res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
        for (int T = 9; T <= 16; ++T) {
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<float> lg((size_t) T * NE);
                for (int t = 0; t < T; ++t)
                    for (int e = 0; e < NE; ++e) {
                        float v = nd(r);
                        if (e < 24) v += 2.5f;   // a hot set: rows share experts (groups of several entries)
                        if (trial % 4 == 0 && e % 16 == 0) v = 3.0f;   // exact ties
                        lg[(size_t) t * NE + e] = v;
                    }
                ck(cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
                ck(cudaMemset(pl0, 0x5a, plan_words * 4)); ck(cudaMemset(pl1, 0x5a, plan_words * 4));
                ck(cudaMemset(ids0, 0, maxT * K * 4)); ck(cudaMemset(ids1, 0, maxT * K * 4));
                ck(cudaMemset(w0, 0, maxT * K * 4)); ck(cudaMemset(w1, 0, maxT * K * 4));
                err[0] = 0; err[1] = 0;
                k::native_router_topk_logits(dl, ids0, w0, T, st);
                k::resident_plan(ids0, T * K, K, res, NE, base, nullptr, 4096, pl0, capx, nullptr, 0, st, err);
                k::route_and_plan_256x8(dl, ids1, w1, T, res, base, nullptr, 4096, pl1, capx, st, err + 1);
                ck(cudaStreamSynchronize(st));
                std::vector<int32_t> a(plan_words), b(plan_words), ia(maxT * K), ib(maxT * K);
                std::vector<float> wa(maxT * K), wb(maxT * K);
                ck(cudaMemcpy(a.data(), pl0, plan_words * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(b.data(), pl1, plan_words * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(ia.data(), ids0, ia.size() * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(ib.data(), ids1, ib.size() * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(wa.data(), w0, wa.size() * 4, cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(wb.data(), w1, wb.size() * 4, cudaMemcpyDeviceToHost));
                const bool same = a == b && ia == ib && std::memcmp(wa.data(), wb.data(), wa.size() * 4) == 0 && err[0] == err[1];
                if (!same) {
                    ++failures;
                    if (failures < 5)
                        std::printf("T %d trial %d hole %d: DIFFER (plan %d ids %d weights %d err %u/%u; groups %d/%d)\n", T, trial, hole,
                                    (int) (a != b), (int) (ia != ib), std::memcmp(wa.data(), wb.data(), wa.size() * 4) != 0,
                                    err[0], err[1], a[0], b[0]);
                }
            }
        }
        std::printf("residency %s: %s\n", hole ? "with holes (the #871 empty plan)" : "all resident", failures ? "DIFFER" : "bitwise equal for T 9..16, 20 trials each");
    }
    for (int T : {9, 16}) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<int32_t> rt(NE);
        for (int e = 0; e < NE; ++e) rt[e] = e;
        ck(cudaMemcpy(res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
        const int it = 500;
        float m0 = 0, m1 = 0;
        cudaEventRecord(e0, st);
        for (int i = 0; i < it; ++i) {
            k::native_router_topk_logits(dl, ids0, w0, T, st);
            k::resident_plan(ids0, T * K, K, res, NE, base, nullptr, 4096, pl0, capx, nullptr, 0, st, err);
        }
        cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&m0, e0, e1);
        cudaEventRecord(e0, st);
        for (int i = 0; i < it; ++i) k::route_and_plan_256x8(dl, ids1, w1, T, res, base, nullptr, 4096, pl1, capx, st, err + 1);
        cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&m1, e0, e1);
        std::printf("T %2d: two launches %.2f us, one %.2f us (stream-serial, no graph)\n", T, 1000.f * m0 / it, 1000.f * m1 / it);
    }
    std::printf("route_plan16_parity: %d differing\n", failures);
    return failures ? 1 : 0;
#endif
}
