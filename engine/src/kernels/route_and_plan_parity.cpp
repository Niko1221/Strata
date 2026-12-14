// src/kernels/route_and_plan_parity.cpp - the qwen4-opt fused router + all-resident plan (route_and_plan_256x8, 1..8 rows: the
// t1 / m4 / m8 kernels) against the two-launch path it replaces: ids and weights bitwise native_router_topk_logits', and every
// plan word the host replay of resident_plan's contract (distinct experts in routing order, each with its entries ascending).
// A routed expert that is not resident: empty plan and *plan_err = 1.  GPU, synthetic, no model.  Exit 77 (skipped) on a
// build without STRATA_Q4_OPT or a device the fused path does not run on.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
int cases = 0, bad = 0;
void expect(bool ok, const char* what, int n, int rep) {
    ++cases;
    if (!ok) { std::printf("    *** %s (n=%d rep=%d) ***\n", what, n, rep); ++bad; }
}
}  // namespace

int main() {
    if (!k::route_and_plan_256x8_supported()) { std::printf("route_and_plan_parity: fused path off on this device, skipped\n"); return 77; }
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(4870);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int NE = 256, K = 8, MAXT = 8;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    float *d_logits, *d_w_ref, *d_w;
    int32_t *d_ids_ref, *d_ids, *d_res, *d_plan;
    uint32_t* d_err;
    ck(cudaMalloc(&d_logits, MAXT * NE * 4), "logits");
    ck(cudaMalloc(&d_ids_ref, MAXT * K * 4), "ids");
    ck(cudaMalloc(&d_ids, MAXT * K * 4), "ids");
    ck(cudaMalloc(&d_w_ref, MAXT * K * 4), "w");
    ck(cudaMalloc(&d_w, MAXT * K * 4), "w");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_err, 4), "err");
    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;
    const long long blob = 4096;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced
    for (int n = 1; n <= MAXT && n <= k::kVerifyMaxT; ++n) {
        for (int rep = 0; rep < 24; ++rep) {
            std::vector<float> logits((size_t) n * NE);
            for (auto& v : logits) v = nd(rng) * (rep % 3 == 0 ? 0.25f : 2.0f);
            if (rep % 4 == 1)   // the same experts in every row: groups with several entries
                for (int t = 1; t < n; ++t) std::memcpy(&logits[(size_t) t * NE], &logits[0], NE * 4);
            ck(cudaMemcpy(d_logits, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice), "logits");
            ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
            ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
            ck(cudaMemset(d_err, 0, 4), "err0");
            k::native_router_topk_logits(d_logits, d_ids_ref, d_w_ref, n, st);
            k::route_and_plan_256x8(d_logits, d_ids, d_w, n, d_res, cache_base, nullptr, blob, d_plan, capx, st, d_err);
            ck(cudaStreamSynchronize(st), "sync");
            std::vector<int32_t> ir(n * K), ig(n * K), plan(plan_words);
            std::vector<float> wr(n * K), wg(n * K);
            uint32_t perr = 9;
            ck(cudaMemcpy(ir.data(), d_ids_ref, n * K * 4, cudaMemcpyDeviceToHost), "ir");
            ck(cudaMemcpy(ig.data(), d_ids, n * K * 4, cudaMemcpyDeviceToHost), "ig");
            ck(cudaMemcpy(wr.data(), d_w_ref, n * K * 4, cudaMemcpyDeviceToHost), "wr");
            ck(cudaMemcpy(wg.data(), d_w, n * K * 4, cudaMemcpyDeviceToHost), "wg");
            ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
            ck(cudaMemcpy(&perr, d_err, 4, cudaMemcpyDeviceToHost), "perr");
            expect(ig == ir, "ids differ from native_router_topk_logits", n, rep);
            expect(std::memcmp(wg.data(), wr.data(), (size_t) n * K * 4) == 0, "weights not bitwise native_router_topk_logits'", n, rep);

            // host replay of resident_plan's contract
            const int ne = n * K;
            std::vector<int> first;
            for (int i = 0; i < ne; ++i) {
                bool seen = false;
                for (int f : first) seen = seen || f == ir[i];
                if (!seen) first.push_back(ir[i]);
            }
            const int groups = (int) first.size();
            std::vector<int32_t> start(groups + 1), dst(ne), tok(ne);
            std::vector<unsigned long long> ptr(groups);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr[g] = (unsigned long long) (uintptr_t) cache_base + (unsigned long long) res[first[g]] * (unsigned long long) blob;
                for (int i = 0; i < ne; ++i)
                    if (ir[i] == first[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = ne;
            const int32_t counts[3] = {groups, ne, 0};
            bool ok = perr == 0 && std::memcmp(plan.data(), counts, 12) == 0;
            ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
            const int32_t* pdst = plan.data() + 4 + capx + 1;
            ok = ok && std::memcmp(pdst, dst.data(), (size_t) ne * 4) == 0;
            ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) ne * 4) == 0;
            ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
            ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == ne;
            expect(ok, "plan differs from the host replay", n, rep);

            if (rep == 0) {   // a routed expert that is not resident: empty plan, *plan_err = 1
                std::vector<int32_t> res2 = res;
                res2[ir[0]] = -1;
                ck(cudaMemcpy(d_res, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
                ck(cudaMemset(d_err, 0, 4), "err0");
                k::route_and_plan_256x8(d_logits, d_ids, d_w, n, d_res, cache_base, nullptr, blob, d_plan, capx, st, d_err);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(plan.data(), d_plan, 16, cudaMemcpyDeviceToHost), "plan");
                ck(cudaMemcpy(&perr, d_err, 4, cudaMemcpyDeviceToHost), "perr");
                expect(perr == 1 && plan[0] == 0 && plan[1] == 0, "a non-resident expert was planned", n, rep);
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_ids_ref); cudaFree(d_ids); cudaFree(d_w_ref); cudaFree(d_w);
    cudaFree(d_res); cudaFree(d_plan); cudaFree(d_err);
    cudaStreamDestroy(st);
    std::printf("route_and_plan_parity: %d cases, %d failed\n", cases, bad);
    return bad ? 1 : 0;
}
#else
int main() {
    std::printf("route_and_plan_parity: built without STRATA_Q4_OPT, skipped\n");
    return 77;
}
#endif
