// tests/q4lite/q4_moe_bench.cpp - GB/s of the routed-expert kernels at N = 1 (and small N) on real expert bodies of a Qwen4 .strata file.
//   q4_moe_bench <file.strata> [iters] [pool experts per code pair]
// For each code pair of the file: 8-expert sets rotate over a pool larger than the L2 cache; gate/up (rows 2I), down (rows D), the three-kernel chain and the fused kernel are timed;
// GB/s = bytes of the weights actually read (rows * superblocks * sb bytes + S_xd) / time.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <map>

#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "strata/artifact/strata_reader.hpp"

using namespace strata::q4lite;
namespace gpu = strata::q4lite::gpu;

#define CK(x)                                                                                   \
    do {                                                                                        \
        const cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                                \
            std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

static const int kD = 2048, kI = 512, kTop = 8;

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: q4_moe_bench <file.strata> [iters] [pool]\n"); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 300;
    const int pool = argc > 3 ? std::atoi(argv[3]) : 48;
    strata::artifact::StrataFileReader rd;
    std::string err;
    if (!rd.open(argv[1], err)) { std::printf("cannot open: %s\n", err.c_str()); return 1; }
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    int memclk = 0, buswidth = 0, l2 = 0;
    cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0);
    cudaDeviceGetAttribute(&buswidth, cudaDevAttrGlobalMemoryBusWidth, 0);
#ifndef STRATA_USE_HIP
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0);
#endif
    const double peak = 2.0 * memclk * 1e3 * (buswidth / 8) / 1e9;
    std::printf("device: %s sm_%d%d, %d SMs, memory peak %.0f GB/s (clock x bus), L2 %d MB\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount, peak, l2 >> 20);
    gpu::moe_init();
    const auto& dir = rd.expert_directory();
    const uint64_t sec4 = rd.header().sections[4].file_offset;
    uint8_t tab[2048];
    rd.read_at(rd.header().sections[1].file_offset, tab, 2048, err);
    gpu::moe_set_e8p_table(tab);
    std::map<int, std::vector<int>> by_type;
    for (int e = 0; e < 256; ++e) by_type[dir[e].gu_code_id * 16 + dir[e].dn_code_id].push_back(e);   // layer 0
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (auto& kv : by_type) {
        const int gc = kv.first / 16, dc = kv.first % 16;
        const int n = std::min<int>(pool, kv.second.size());
        if (n < 8) continue;
        std::vector<uint8_t> host;
        std::vector<ExpertDesc> desc(n);
        double bytes_gu = 0, bytes_dn = 0;
        for (int i = 0; i < n; ++i) {
            const auto& en = dir[kv.second[i]];
            const size_t off = host.size();
            host.resize(off + en.body_bytes);
            rd.read_at(sec4 + en.body_offset, host.data() + off, en.body_bytes, err);
            desc[i] = ExpertDesc{off, en.gu_code_id, en.dn_code_id, static_cast<int>(en.dn_offset), static_cast<int>(en.body_bytes)};
        }
        bytes_gu = kI * 2.0 + 2.0 * kI * (kD / 256) * sb_bytes(gc);
        bytes_dn = static_cast<double>(kD) * (kI / 256) * sb_bytes(dc);
        uint8_t* dsec;
        ExpertDesc* ddesc;
        CK(cudaMalloc(&dsec, host.size()));
        CK(cudaMemcpy(dsec, host.data(), host.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ddesc, n * sizeof(ExpertDesc)));
        CK(cudaMemcpy(ddesc, desc.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
        const int nsets = n / 8;
        std::vector<int> idx(nsets * 8);
        for (int s = 0; s < nsets; ++s)
            for (int k = 0; k < 8; ++k) idx[s * 8 + k] = s * 8 + k;
        int* didx;
        CK(cudaMalloc(&didx, idx.size() * 4));
        CK(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
        std::printf("code pair (%d,%d): pool %d experts = %.1f MB (L2 %d MB), %d sets of 8\n", gc, dc, n, host.size() / 1048576.0, l2 >> 20, nsets);
        for (int N : {1, 4, 16}) {
            const int P = N * kTop;
            // N > 1: pairs p use experts of the set cycling (several tokens hit the same experts)
            float *dx, *dgu, *dact, *dye, *dgf, *dyf;
            int* dctr;
            CK(cudaMalloc(&dx, N * kD * 4));
            CK(cudaMalloc(&dgu, P * 2 * kI * 4));
            CK(cudaMalloc(&dact, P * kI * 4));
            CK(cudaMalloc(&dye, P * kD * 4));
            CK(cudaMalloc(&dgf, kTop * 2 * kI * 4));
            CK(cudaMalloc(&dyf, kTop * kD * 4));
            CK(cudaMalloc(&dctr, 32 * 4));
            CK(cudaMemset(dctr, 0, 128));
            std::vector<float> hx(N * kD);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin(0.37f * i) * 0.5f;
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            std::vector<int> pidx(nsets * P);
            for (int s = 0; s < nsets; ++s)
                for (int p = 0; p < P; ++p) pidx[s * P + p] = idx[s * 8 + (p % 8)];
            int* dp;
            CK(cudaMalloc(&dp, pidx.size() * 4));
            CK(cudaMemcpy(dp, pidx.data(), pidx.size() * 4, cudaMemcpyHostToDevice));
            auto run = [&](int what, int it) {
                const int* ip = dp + (it % nsets) * P;
                if (what == 0) gpu::moe_gu(dsec, ddesc, 0, ip, N, kTop, n, kD, kI, dx, false, dgu, 0);
                else if (what == 1) gpu::moe_dn(dsec, ddesc, 0, ip, N, kTop, n, kD, kI, dact, false, dye, 0);
                else if (what == 2) {
                    gpu::moe_gu(dsec, ddesc, 0, ip, N, kTop, n, kD, kI, dx, false, dgu, 0);
                    gpu::moe_act(dsec, ddesc, 0, ip, dgu, N, kTop, kI, 0.0f, false, dact, false, 0);
                    gpu::moe_dn(dsec, ddesc, 0, ip, N, kTop, n, kD, kI, dact, false, dye, 0);
                } else gpu::moe_experts_fused(dsec, ddesc, 0, ip, kTop, kD, kI, dx, 0.0f, false, dgf, dyf, dctr, nullptr, 0);
            };
            // weights read per call: distinct experts of the call (N tokens may share experts: bytes of the pairs' experts counted once per pair, the achieved rate is "pair GB/s")
            const char* names[4] = {"gate/up", "down", "gu+act+dn", "fused"};
            for (int what = 0; what < 4; ++what) {
                if (what == 3 && N != 1) continue;
                for (int i = 0; i < 20; ++i) run(what, i);
                CK(cudaDeviceSynchronize());
                cudaEventRecord(e0);
                for (int i = 0; i < iters; ++i) run(what, i);
                cudaEventRecord(e1);
                CK(cudaEventSynchronize(e1));
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                const double per = ms / iters * 1e-3;
                const double b = (what == 0 ? bytes_gu : what == 1 ? bytes_dn : bytes_gu + bytes_dn) * P;   // pair-bytes (re-reads of an expert by several tokens count again)
                std::printf("  N=%2d %-10s %8.1f us   %7.1f GB/s (%4.0f%% of peak, pair-bytes)\n", N, names[what], per * 1e6, b / per / 1e9, 100.0 * b / per / 1e9 / peak);
            }
            cudaFree(dx); cudaFree(dgu); cudaFree(dact); cudaFree(dye); cudaFree(dgf); cudaFree(dyf); cudaFree(dctr); cudaFree(dp);
        }
        cudaFree(dsec); cudaFree(ddesc); cudaFree(didx);
    }
    return 0;
}
