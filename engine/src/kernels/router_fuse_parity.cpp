// src/kernels/router_fuse_parity.cpp - a one-row window's router in one launch (router_aux_plan_t1, dec2) against the two
// launches the verify path made: bf16_gemv_fp32_mmvf_multi_aux (256 router rows + the shared expert's gate row, n_in 2048),
// then route_and_plan_256x8(n_tok = 1).  Random BF16 weights and inputs (some tiny, for the flush-to-zero of the fast-math
// GEMV; a hot set of experts and exact ties in the weights), every expert resident, then a table with holes: logits, gate,
// ids, weights, the whole plan buffer and the error flag must be bitwise equal; the block counter must be left zero.
// Then the time of both.  GPU, synthetic, no model.  Run it with STRATA_SMALL_UNR=0 / 1 for both GEMV loops.
#include "strata/kernels/bf16_gemv.hpp"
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
static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

int main() {
#if !defined(STRATA_Q4_OPT)
    std::puts("router_fuse_parity: skip (not a q4_lite build)");
    return 0;
#else
    setenv("STRATA_ROUTER_FUSE", "1", 0);   // the fused router is opt-in in the engine
    if (!k::router_aux_plan_t1_on()) { std::puts("router_fuse_parity: skip (the fused router is off here)"); return 0; }
    const int NE = 256, K = 8, N = 2048;
    const long long capx = 16LL * K;
    const size_t plan_words = 8192;
    std::mt19937 r(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    float *x, *lg0, *lg1, *g0, *g1, *w0, *w1;
    uint16_t *W, *Wa;
    int32_t *ids0, *ids1, *res, *pl0, *pl1;
    uint8_t* base;
    uint32_t* err;
    unsigned* cnt;
    ck(cudaMalloc(&x, N * 4));
    ck(cudaMalloc(&W, (size_t) NE * N * 2)); ck(cudaMalloc(&Wa, N * 2));
    ck(cudaMalloc(&lg0, NE * 4)); ck(cudaMalloc(&lg1, NE * 4));
    ck(cudaMalloc(&g0, 4)); ck(cudaMalloc(&g1, 4));
    ck(cudaMalloc(&ids0, K * 4)); ck(cudaMalloc(&ids1, K * 4));
    ck(cudaMalloc(&w0, K * 4)); ck(cudaMalloc(&w1, K * 4));
    ck(cudaMalloc(&res, NE * 4));
    ck(cudaMalloc(&pl0, plan_words * 4)); ck(cudaMalloc(&pl1, plan_words * 4));
    ck(cudaMalloc(&base, 1 << 20));
    ck(cudaMalloc(&cnt, 64)); ck(cudaMemset(cnt, 0, 64));
    ck(cudaMallocHost(&err, 8));
    cudaStream_t st; ck(cudaStreamCreate(&st));
    int failures = 0, trials = 0;
    std::vector<uint16_t> hw((size_t) NE * N), ha(N);
    std::vector<float> hx(N);
    for (int hole = 0; hole < 2; ++hole) {
        std::vector<int32_t> rt(NE);
        for (int e = 0; e < NE; ++e) rt[e] = (e * 37) % NE;
        if (hole) for (int e = 0; e < NE; e += 3) rt[e] = -1;
        ck(cudaMemcpy(res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
        for (int trial = 0; trial < 40; ++trial, ++trials) {
            for (int e = 0; e < NE; ++e) {
                const int dup = (trial % 4 == 0 && e % 16 == 1) ? e - 1 : e;   // exact ties: row e a copy of row e-1
                for (int i = 0; i < N; ++i) {
                    float v = 0.02f * nd(r) + (e < 24 ? 0.004f : 0.f);
                    if (trial % 5 == 1 && i % 97 == 0) v = 1e-30f;   // tiny products: subnormal partials
                    hw[(size_t) e * N + i] = dup != e ? hw[(size_t) dup * N + i] : to_bf16(v);
                }
            }
            for (int i = 0; i < N; ++i) {
                ha[i] = to_bf16(0.02f * nd(r));
                float v = nd(r);
                if (trial % 5 == 1 && i % 97 == 0) v = 1e-10f;
                if (trial % 7 == 3 && i % 13 == 0) v = 0.f;
                hx[i] = v;
            }
            ck(cudaMemcpy(W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(Wa, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            ck(cudaMemset(pl0, 0x5a, plan_words * 4)); ck(cudaMemset(pl1, 0x5a, plan_words * 4));
            ck(cudaMemset(lg0, 0, NE * 4)); ck(cudaMemset(lg1, 0, NE * 4));
            err[0] = err[1] = 0;
            if (!k::bf16_gemv_fp32_mmvf_multi_aux(x, N, W, lg0, NE, N, NE, 1, Wa, g0, 1, st)) {
                std::puts("router_fuse_parity: the reference aux GEMV did not take the shape");
                return 2;
            }
            k::route_and_plan_256x8(lg0, ids0, w0, 1, res, base, nullptr, 4096, pl0, capx, st, err);
            if (!k::router_aux_plan_t1(x, W, lg1, Wa, g1, N, NE, cnt, ids1, w1, res, base, nullptr, 4096, pl1, capx, st, err + 1)) {
                std::puts("router_fuse_parity: the fused router did not take the shape");
                return 2;
            }
            ck(cudaStreamSynchronize(st));
            std::vector<int32_t> a(plan_words), b(plan_words), ia(K), ib(K);
            std::vector<float> la(NE), lb(NE), wa(K), wb(K);
            float ga, gb;
            unsigned c[16];
            ck(cudaMemcpy(a.data(), pl0, plan_words * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(b.data(), pl1, plan_words * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(ia.data(), ids0, K * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(ib.data(), ids1, K * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(wa.data(), w0, K * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(wb.data(), w1, K * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(la.data(), lg0, NE * 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(lb.data(), lg1, NE * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(&ga, g0, 4, cudaMemcpyDeviceToHost)); ck(cudaMemcpy(&gb, g1, 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(c, cnt, 64, cudaMemcpyDeviceToHost));
            bool cz = true;
            for (unsigned v : c) cz = cz && v == 0;
            const bool same = a == b && ia == ib && std::memcmp(wa.data(), wb.data(), K * 4) == 0 &&
                              std::memcmp(la.data(), lb.data(), NE * 4) == 0 && std::memcmp(&ga, &gb, 4) == 0 && err[0] == err[1] && cz;
            if (!same && ++failures < 5)
                std::printf("trial %d hole %d: DIFFER (plan %d ids %d weights %d logits %d gate %d err %u/%u counter %d)\n", trial, hole,
                            (int) (a != b), (int) (ia != ib), std::memcmp(wa.data(), wb.data(), K * 4) != 0,
                            std::memcmp(la.data(), lb.data(), NE * 4) != 0, std::memcmp(&ga, &gb, 4) != 0, err[0], err[1], (int) !cz);
        }
        std::printf("residency %s: %s\n", hole ? "with holes" : "all resident", failures ? "DIFFER" : "bitwise equal, 40 trials");
    }
    {
        std::vector<int32_t> rt(NE);
        for (int e = 0; e < NE; ++e) rt[e] = e;
        ck(cudaMemcpy(res, rt.data(), NE * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int it = 1000;
        float m0 = 0, m1 = 0;
        for (int rep = 0; rep < 2; ++rep) {
            cudaEventRecord(e0, st);
            for (int i = 0; i < it; ++i) {
                k::bf16_gemv_fp32_mmvf_multi_aux(x, N, W, lg0, NE, N, NE, 1, Wa, g0, 1, st);
                k::route_and_plan_256x8(lg0, ids0, w0, 1, res, base, nullptr, 4096, pl0, capx, st, err);
            }
            cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&m0, e0, e1);
            cudaEventRecord(e0, st);
            for (int i = 0; i < it; ++i) k::router_aux_plan_t1(x, W, lg1, Wa, g1, N, NE, cnt, ids1, w1, res, base, nullptr, 4096, pl1, capx, st, err + 1);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1); cudaEventElapsedTime(&m1, e0, e1);
        }
        std::printf("two launches %.2f us, one %.2f us (stream-serial, no graph)\n", 1000.f * m0 / it, 1000.f * m1 / it);
    }
    std::printf("router_fuse_parity: %d of %d trials differ (GEMV mode %d)\n", failures, trials, k::bf16_mmvf_fast_mode());
    return failures ? 1 : 0;
#endif
}
