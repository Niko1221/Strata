// src/kernels/gdn_ab_wide_parity.cpp - a wide window's GDN gates (gdn_ab_multi at 9..16 tokens): one token a block row (dec2,
// STRATA_GDN_AB_WIDE) against the kernel the call used before (STRATA_GDN_AB_WIDE=0).  The test runs itself twice (the switch
// is read once a process) and compares the gate and beta bytes, then the time.  GPU, synthetic, no model; the q4_lite width.
#include "strata/core/geometry.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

static int child(const char* out_path) {
    const int n = (int) strata::core::kCompiledGeometry.n_embd, hv = (int) strata::core::kCompiledGeometry.ssm_v_heads;
    std::mt19937 r(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) 16 * n), dt((size_t) hv), sa((size_t) hv);
    std::vector<uint16_t> wa((size_t) hv * n), wb((size_t) hv * n);
    for (auto& v : x) v = nd(r);
    for (auto& v : dt) v = nd(r);
    for (auto& v : sa) v = -std::abs(nd(r));
    auto bf = [&](float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t) (u >> 16); };
    for (auto& v : wa) v = bf(0.05f * nd(r));
    for (auto& v : wb) v = bf(0.05f * nd(r));
    float *dx, *ddt, *dsa, *dg, *db;
    uint16_t *dwa, *dwb;
    ck(cudaMalloc(&dx, x.size() * 4)); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&ddt, dt.size() * 4)); ck(cudaMemcpy(ddt, dt.data(), dt.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dsa, sa.size() * 4)); ck(cudaMemcpy(dsa, sa.data(), sa.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dwa, wa.size() * 2)); ck(cudaMemcpy(dwa, wa.data(), wa.size() * 2, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dwb, wb.size() * 2)); ck(cudaMemcpy(dwb, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dg, (size_t) 16 * hv * 4)); ck(cudaMalloc(&db, (size_t) 16 * hv * 4));
    cudaStream_t st; ck(cudaStreamCreate(&st));
    FILE* f = std::fopen(out_path, "wb");
    if (!f) return 2;
    for (int T = 1; T <= strata::kernels::kVerifyMaxT; ++T) {
        ck(cudaMemset(dg, 0, (size_t) 16 * hv * 4)); ck(cudaMemset(db, 0, (size_t) 16 * hv * 4));
        strata::kernels::gdn_ab_multi(dx, dwa, dwb, ddt, dsa, dg, db, n, hv, T, st);
        ck(cudaStreamSynchronize(st));
        std::vector<float> g((size_t) 16 * hv), b((size_t) 16 * hv);
        ck(cudaMemcpy(g.data(), dg, g.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(b.data(), db, b.size() * 4, cudaMemcpyDeviceToHost));
        std::fwrite(g.data(), 4, g.size(), f);
        std::fwrite(b.data(), 4, b.size(), f);
        if (T == 2 || T == 4 || T == 8 || T == 9 || T == 12 || T == 16) {
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int it = 200;
            cudaEventRecord(e0, st);
            for (int i = 0; i < it; ++i) strata::kernels::gdn_ab_multi(dx, dwa, dwb, ddt, dsa, dg, db, n, hv, T, st);
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  T %2d: %.1f us a call (h_v %d, n %d)\n", T, 1000.f * ms / it, hv, n);
        }
    }
    std::fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--child") return child(argv[2]);
    const std::string self = argv[0], a = "/tmp/gdn_ab_wide_a.bin", b = "/tmp/gdn_ab_wide_b.bin";
    std::printf("old (STRATA_GDN_AB_WIDE=0):\n");
    if (std::system(("STRATA_GDN_AB_WIDE=0 " + self + " --child " + a).c_str()) != 0) return 2;
    std::printf("default:\n");
    if (std::system((self + " --child " + b).c_str()) != 0) return 2;
    auto rd = [](const std::string& p) { std::vector<char> v; FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return v;
        std::fseek(f, 0, SEEK_END); v.resize((size_t) std::ftell(f)); std::fseek(f, 0, SEEK_SET);
        if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); std::fclose(f); return v; };
    const auto x = rd(a), y = rd(b);
    const bool same = !x.empty() && x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size()) == 0;
    std::printf("gdn_ab_wide_parity: gates and betas for T 1..%d %s (%zu bytes)\n", strata::kernels::kVerifyMaxT,
                same ? "bitwise equal" : "DIFFER", x.size());
    std::remove(a.c_str()); std::remove(b.c_str());
    return same ? 0 : 1;
}
