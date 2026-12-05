// src/kernels/qsa_scores_wide_parity.cpp - a wide window's 9..16 indexer queries: qsa_block_scores as two calls of the
// multi kernel (dec2, STRATA_QSA_SCORES_WIDE) against block_scores_kernel, which the call used before.  The test runs
// itself twice (the switch is read once a process): the child writes scores and top-k ids for nq = 9..16 at the
// verify path's shape (a 262144-cell capacity, no active count), the parent compares the bytes and the time.
// GPU, synthetic, no model.  Where the wide calls do not apply (another card, a narrow build) the two runs are the same
// kernel and the test still passes.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

static int child(const char* out_path) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_cells = 262144, max_blocks = max_cells / s.idx_block, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 r(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pooled((size_t) (max_blocks * s.idx_dim)), dead((size_t) s.idx_dim), q((size_t) (16 * s.idx_n_head * s.idx_dim));
    for (auto& v : pooled) v = nd(r);
    for (auto& v : dead) v = nd(r);
    for (auto& v : q) v = nd(r);
    float *dp, *dd, *dq, *dsc;
    int32_t *dst, *dids;
    ck(cudaMalloc(&dp, pooled.size() * 4)); ck(cudaMemcpy(dp, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dd, dead.size() * 4)); ck(cudaMemcpy(dd, dead.data(), dead.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dq, q.size() * 4)); ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMalloc(&dsc, (size_t) 16 * max_blocks * 4));
    ck(cudaMalloc(&dids, (size_t) 16 * cap * 4));
    ck(cudaMalloc(&dst, (size_t) 16 * k::kStepCount * 4));
    cudaStream_t st; ck(cudaStreamCreate(&st));
    FILE* f = std::fopen(out_path, "wb");
    if (!f) return 2;
    for (int ctx : {3000, 41000, 120001}) {   // a window of consecutive positions ending near ctx
        for (int nq = 9; nq <= 16; ++nq) {
            std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
            for (int i = 0; i < nq; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, ctx - nq + i, s);
            ck(cudaMemcpy(dst, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
            ck(cudaMemset(dsc, 0, (size_t) 16 * max_blocks * 4)); ck(cudaMemset(dids, 0, (size_t) 16 * cap * 4));
            k::qsa_block_scores(dp, dd, dq, dst, nq, max_blocks, s, dsc, st);
            k::qsa_block_topk(dsc, dst, nq, max_blocks, cap, s, dids, st);
            ck(cudaStreamSynchronize(st));
            std::vector<float> sc((size_t) nq * max_blocks);
            std::vector<int32_t> ids((size_t) nq * cap);
            ck(cudaMemcpy(sc.data(), dsc, sc.size() * 4, cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(ids.data(), dids, ids.size() * 4, cudaMemcpyDeviceToHost));
            std::fwrite(sc.data(), 4, sc.size(), f);
            std::fwrite(ids.data(), 4, ids.size(), f);
            if (ctx == 41000 && (nq == 9 || nq == 16)) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                const int it = 50;
                cudaEventRecord(e0, st);
                for (int i = 0; i < it; ++i) k::qsa_block_scores(dp, dd, dq, dst, nq, max_blocks, s, dsc, st);
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  nq %2d ctx %d: scores %.1f us a call\n", nq, ctx, 1000.f * ms / it);
            }
        }
    }
    std::fclose(f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--child") return child(argv[2]);
    const std::string self = argv[0], a = "/tmp/qsa_scores_wide_a.bin", b = "/tmp/qsa_scores_wide_b.bin";
    std::printf("old (STRATA_QSA_SCORES_WIDE=0, block_scores_kernel):\n");
    if (std::system(("STRATA_QSA_SCORES_WIDE=0 " + self + " --child " + a).c_str()) != 0) return 2;
    std::printf("default:\n");
    if (std::system((self + " --child " + b).c_str()) != 0) return 2;
    auto rd = [](const std::string& p) { std::vector<char> v; FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return v;
        std::fseek(f, 0, SEEK_END); v.resize((size_t) std::ftell(f)); std::fseek(f, 0, SEEK_SET);
        if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); std::fclose(f); return v; };
    const auto x = rd(a), y = rd(b);
    const bool same = !x.empty() && x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size()) == 0;
    std::printf("qsa_scores_wide_parity: scores and top-k ids for nq 9..16 %s (%zu bytes)\n", same ? "bitwise equal" : "DIFFER", x.size());
    std::remove(a.c_str()); std::remove(b.c_str());
    return same ? 0 : 1;
}
