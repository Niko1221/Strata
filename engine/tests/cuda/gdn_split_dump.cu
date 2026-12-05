// tests/cuda/gdn_split_dump.cu - cuda/wide64: gdn_step_norm_multi's outputs, q8_1 images and final states for the calls a
// verify window makes (all outputs; a commit of n_keep rows; outputs from t_out_begin with a keep), every T 1..kVerifyMaxT,
// written raw to argv[1].  Run once with STRATA_GDN_SPLIT=1 and once without (the switch is read once a process): the two
// files must be byte-identical (the split step + gdn_out_norm_kernel vs gdn_step_norm_multi_kernel / gdn_step_commit_kernel).
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "gdn_split_dump: %s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: gdn_split_dump <out file>\n"); return 2; }
    constexpr int S = 128, h_k = 16, h_v = 32;   // Qwen4-35B-A3B's GDN layers
    const int qk = S * h_k, C = 2 * qk + S * h_v, MT = K::kVerifyMaxT, VD = S * h_v;
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ug(-0.3f, -0.01f), ub(0.1f, 0.9f);
    std::vector<float> h((size_t) MT * C), gate((size_t) MT * h_v), beta((size_t) MT * h_v), z((size_t) MT * VD), gamma(S),
        st0((size_t) S * h_v * S);
    for (auto& v : h) v = 0.1f * nd(rng);
    for (auto& v : gate) v = ug(rng);
    for (auto& v : beta) v = ub(rng);
    for (auto& v : z) v = nd(rng);
    for (auto& v : gamma) v = 1.0f + 0.1f * nd(rng);
    for (auto& v : st0) v = 0.05f * nd(rng);
    float *dh, *dg, *db, *dz, *dgam, *dst, *dy;
    void* dxq;
    int32_t* dkeep;
    ck(cudaMalloc(&dh, h.size() * 4), "h"); ck(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "h");
    ck(cudaMalloc(&dg, gate.size() * 4), "g"); ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "g");
    ck(cudaMalloc(&db, beta.size() * 4), "b"); ck(cudaMemcpy(db, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice), "b");
    ck(cudaMalloc(&dz, z.size() * 4), "z"); ck(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "z");
    ck(cudaMalloc(&dgam, S * 4), "gam"); ck(cudaMemcpy(dgam, gamma.data(), S * 4, cudaMemcpyHostToDevice), "gam");
    ck(cudaMalloc(&dst, st0.size() * 4), "st");
    ck(cudaMalloc(&dy, (size_t) MT * VD * 4), "y");
    const size_t xq_bytes = (size_t) MT * VD / 32 * 36;
    ck(cudaMalloc(&dxq, xq_bytes), "xq");
    ck(cudaMalloc(&dkeep, 4), "keep");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    FILE* f = std::fopen(argv[1], "wb");
    if (!f) { std::perror(argv[1]); return 1; }
    std::vector<float> y((size_t) MT * VD), st(st0.size());
    std::vector<uint8_t> xq(xq_bytes);
    int calls = 0;
    for (int T = 1; T <= MT; ++T) {
        for (int mode = 0; mode < 4; ++mode) {   // 0 all outputs, 1 all outputs + q8_1, 2 commit (keep, no outputs), 3 keep + outputs from T/2
            const int keep = T > 2 ? T - 1 - (T % 3) : T;
            const int tob = mode == 2 ? T : mode == 3 ? T / 2 : 0;
            if (mode == 3 && T - tob < 1) continue;
            ck(cudaMemcpyAsync(dst, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice, s), "st");
            ck(cudaMemcpyAsync(dkeep, &keep, 4, cudaMemcpyHostToDevice, s), "keep");
            ck(cudaMemsetAsync(dy, 0, (size_t) MT * VD * 4, s), "y0");
            ck(cudaMemsetAsync(dxq, 0, xq_bytes, s), "xq0");
            K::gdn_step_norm_multi(dst, dh, C, dg, db, dz, dgam, 1e-6f, dy, h_k, h_v, T, mode >= 2 ? dkeep : nullptr, s, tob,
                                   mode == 1 ? dxq : nullptr);
            ck(cudaStreamSynchronize(s), "call");
            ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "y");
            ck(cudaMemcpy(st.data(), dst, st.size() * 4, cudaMemcpyDeviceToHost), "st");
            std::fwrite(y.data(), 4, y.size(), f);
            std::fwrite(st.data(), 4, st.size(), f);
            if (mode == 1) { ck(cudaMemcpy(xq.data(), dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq"); std::fwrite(xq.data(), 1, xq_bytes, f); }
            ++calls;
        }
    }
    std::fclose(f);
    std::printf("gdn_split_dump: %d calls (T 1..%d, 4 modes) -> %s\n", calls, MT, argv[1]);
    return 0;
}
