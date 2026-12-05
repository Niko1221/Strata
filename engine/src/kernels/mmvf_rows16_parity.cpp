// src/kernels/mmvf_rows16_parity.cpp - bf16_gemv_fp32_mmvf_multi at 2..16 activation rows (the rows kernel from 7): the rows kernel (dec2,
// STRATA_MMVF_ROWS16) against bf16_f32_mmvf_multi_kernel<N, T>, which the call used before (STRATA_MMVF_ROWS16=0).  The test
// runs itself twice (the switch is read once a process) and compares the outputs byte for byte, on the verify window's
// shapes (the router, the indexer's key and query, the PLE key and value, strided outputs), then the time.  GPU, synthetic.
#include "strata/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

struct Shape { int n_in, n_out, ldy; };

static int child(const char* out_path) {
    const Shape shapes[] = {{2048, 256, 256}, {2048, 128, 128}, {2048, 512, 512}, {2048, 8192, 8192}, {2048, 2048, 2048},
                            {2048, 2048, 8192}, {4096, 1000, 1000}};
    std::mt19937 r(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_in = 4096, max_ld = 8192;
    std::vector<float> x((size_t) 16 * max_in);
    for (auto& v : x) v = nd(r);
    std::vector<uint16_t> w((size_t) 8192 * 4096);
    for (auto& v : w) { const float f = 0.05f * nd(r); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    float *dx, *dy; uint16_t* dw;
    ck(cudaMalloc(&dx, x.size() * 4)); ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dw, w.size() * 2)); ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dy, (size_t) 16 * max_ld * 4));
    cudaStream_t st; ck(cudaStreamCreate(&st));
    FILE* f = std::fopen(out_path, "wb");
    if (!f) return 2;
    for (const Shape& s : shapes)
        for (int T = std::getenv("MMVF_T_LO") ? std::atoi(std::getenv("MMVF_T_LO")) : 2; T <= 16; ++T) {
            ck(cudaMemset(dy, 0, (size_t) 16 * max_ld * 4));
            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, s.n_in, dw, dy, s.ldy, s.n_in, s.n_out, T, st);
            ck(cudaStreamSynchronize(st));
            std::vector<float> y((size_t) T * s.ldy);
            ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            std::fwrite(y.data(), 4, y.size(), f);
            if ((T == 16 || (T >= 4 && T <= 8)) && s.ldy == s.n_out && s.n_out <= 512) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                const int it = 200;
                cudaEventRecord(e0, st);
                for (int i = 0; i < it; ++i) strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, s.n_in, dw, dy, s.ldy, s.n_in, s.n_out, T, st);
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  %d -> %d, %d rows: %.1f us a call\n", s.n_in, s.n_out, T, 1000.f * ms / it);
            }
        }
    std::fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--child") return child(argv[2]);
    const std::string self = argv[0], a = "/tmp/mmvf_rows16_a.bin", b = "/tmp/mmvf_rows16_b.bin";
    std::printf("old (STRATA_MMVF_ROWS16=0):\n");
    if (std::system(("STRATA_MMVF_ROWS16=0 " + self + " --child " + a).c_str()) != 0) return 2;
    std::printf("default:\n");
    if (std::system((self + " --child " + b).c_str()) != 0) return 2;
    auto rd = [](const std::string& p) { std::vector<char> v; FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return v;
        std::fseek(f, 0, SEEK_END); v.resize((size_t) std::ftell(f)); std::fseek(f, 0, SEEK_SET);
        if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); std::fclose(f); return v; };
    const auto x = rd(a), y = rd(b);
    const bool same = !x.empty() && x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size()) == 0;
    std::printf("mmvf_rows16_parity: 2..16 rows on 7 shapes %s (%zu bytes)\n", same ? "bitwise equal" : "DIFFER", x.size());
    std::remove(a.c_str()); std::remove(b.c_str());
    return same ? 0 : 1;
}
