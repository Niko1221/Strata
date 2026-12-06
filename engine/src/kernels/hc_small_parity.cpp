// src/kernels/hc_small_parity.cpp - the Q8_0 hyper-connection read of 1..8 tokens (fused_gr_read_multi: plain decode and the
// MTP verify windows) - dec2's T1-5 work.  The test runs itself twice, as a child with STRATA_HC_SMALL=0 (the kernels the read
// used before) and as a child with the default, and compares every output byte for byte (mixed, the written R, the inject
// outputs, rs, the q8_1 image of mixed) for T = 1..8 in three call shapes: the pending write applied + inject rows (a layer's
// read), no pending write (the first read), no inject rows (the final mixer).  Then the time a call for T = 1..8 with the
// weights cycled over 8 copies (36 MB: not resident in a 3090's 6 MB L2, as in the engine, where 40 layers' weights stream).
// GPU, synthetic, no model.  `hc_small_parity --child <file>` writes one side; `--time` times only.
#include "strata/kernels/fused_gr.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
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
constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr int D = N * HC;
constexpr int TM = 8, NSET = 8;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dev(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 256), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return static_cast<T*>(p);
}
std::vector<uint8_t> q8_rows(size_t rows, size_t cols, std::mt19937& g) {
    std::vector<uint8_t> o(rows * cols / 32 * 34);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::uniform_real_distribution<float> du(0.002f, 0.02f);
    for (size_t b = 0; b < rows * cols / 32; ++b) {
        const __half h = __float2half(du(g));
        uint16_t u; std::memcpy(&u, &h, 2);
        o[b * 34] = (uint8_t) (u & 255u); o[b * 34 + 1] = (uint8_t) (u >> 8);
        for (int i = 0; i < 32; ++i) o[b * 34 + 2 + i] = (uint8_t) (int8_t) qi(g);
    }
    return o;
}

struct Rig {
    std::vector<float> R;
    float *dR, *dbo, *dinj, *dwn, *dlo, *drs, *dio, *dmix, *dxn;
    uint16_t* dwi;
    uint8_t *dqd[NSET], *dqu[NSET], *dqi[NSET], *dqm;
    unsigned* dcnt;
    cudaStream_t s;
    Rig() {
        std::mt19937 g(4321);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        R.resize((size_t) TM * D);
        std::vector<float> bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
        for (float& x : R) x = nd(g);
        for (float& x : bo) x = 0.5f * nd(g);
        for (float& x : inj) x = nd(g);
        for (float& x : wn) x = 1.0f + 0.1f * nd(g);
        std::vector<uint16_t> wi((size_t) HC * D);
        for (uint16_t& x : wi) { const float f = 0.01f * nd(g); uint32_t u; std::memcpy(&u, &f, 4); x = (uint16_t) (u >> 16); }
        for (int i = 0; i < NSET; ++i) { dqd[i] = dev(q8_rows(LR, D, g)); dqu[i] = dev(q8_rows(D, LR, g)); dqi[i] = dev(q8_rows(HC, D, g)); }
        dR = dev(R); dbo = dev(bo); dinj = dev(inj); dwn = dev(wn); dwi = dev(wi);
        ck(cudaMalloc((void**) &dlo, (size_t) TM * LR * 4), "lo"); ck(cudaMalloc((void**) &drs, (size_t) TM * HC * 4), "rs");
        ck(cudaMalloc((void**) &dio, (size_t) TM * HC * 4), "io"); ck(cudaMalloc((void**) &dmix, (size_t) TM * N * 4), "mix");
        ck(cudaMalloc((void**) &dxn, (size_t) TM * D * 4), "xn");
        ck(cudaMalloc((void**) &dqm, (size_t) TM * (N / 32) * 36), "qm"); ck(cudaMalloc((void**) &dcnt, (N / 32) * 4), "cnt");
        ck(cudaMemset(dcnt, 0, (N / 32) * 4), "cnt0");
        ck(cudaStreamCreate(&s), "stream");
    }
    // shape 0: apply + inject (a layer's read); 1: no pending write; 2: no inject rows (the final mixer)
    void args(k::FusedGrArgs* a, int shape, int set) {
        for (int t = 0; t < TM; ++t) {
            a[t] = k::FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = shape != 1;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_inject = shape == 2 ? nullptr : dwi;
            a[t].q8_down = dqd[set]; a[t].q8_up = dqu[set]; a[t].q8_inject = shape == 2 ? nullptr : dqi[set];
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = shape == 2 ? nullptr : dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
            a[t].q8_mixed = dqm + (size_t) t * (N / 32) * 36; a[t].q8_cnt = dcnt;
        }
    }
    void reset() {
        ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R");
        ck(cudaMemset(dmix, 0, (size_t) TM * N * 4), "m"); ck(cudaMemset(dio, 0, (size_t) TM * HC * 4), "i");
        ck(cudaMemset(drs, 0, (size_t) TM * HC * 4), "r"); ck(cudaMemset(dqm, 0, (size_t) TM * (N / 32) * 36), "q");
    }
    void collect(int T, std::vector<uint8_t>& out) {
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaGetLastError(), "kernel");
        const size_t nb = (size_t) T * ((size_t) N * 4 + (size_t) D * 4 + (size_t) HC * 8 + (size_t) (N / 32) * 36);
        out.resize(nb);
        uint8_t* p = out.data();
        ck(cudaMemcpy(p, dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * N * 4;
        ck(cudaMemcpy(p, dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * D * 4;
        ck(cudaMemcpy(p, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * HC * 4;
        ck(cudaMemcpy(p, drs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost), "d2h"); p += (size_t) T * HC * 4;
        ck(cudaMemcpy(p, dqm, (size_t) T * (N / 32) * 36, cudaMemcpyDeviceToHost), "d2h");
    }
};

int child(const char* path) {
    Rig r;
    FILE* f = std::fopen(path, "wb");
    if (!f) return 2;
    k::FusedGrArgs a[TM];
    std::vector<uint8_t> o;
    for (int shape = 0; shape < 3; ++shape)
        for (int T = 1; T <= TM; ++T) {
            r.args(a, shape, 0);
            r.reset();
            k::fused_gr_read_multi(a, T, r.dxn, r.s);
            r.collect(T, o);
            std::fwrite(o.data(), 1, o.size(), f);
            // twice in a row (the in-place R update, the counters): the second call's outputs too
            k::fused_gr_read_multi(a, T, r.dxn, r.s);
            r.collect(T, o);
            std::fwrite(o.data(), 1, o.size(), f);
        }
    std::fclose(f);
    return 0;
}

void timing() {
    Rig r;
    k::FusedGrArgs a[NSET][TM];
    for (int i = 0; i < NSET; ++i) r.args(a[i], 0, i);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
    for (int T = 1; T <= TM; ++T) {
        for (int i = 0; i < 40; ++i) k::fused_gr_read_multi(a[i % NSET], T, r.dxn, r.s);
        const int iters = 800;
        ck(cudaEventRecord(e0, r.s), "rec");
        for (int i = 0; i < iters; ++i) k::fused_gr_read_multi(a[i % NSET], T, r.dxn, r.s);
        ck(cudaEventRecord(e1, r.s), "rec"); ck(cudaEventSynchronize(e1), "sync");
        float ms = 0; ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        std::printf("  T%d: %.2f us a read (weights cycled over %d copies)\n", T, 1000.f * ms / iters, NSET);
    }
}

std::vector<char> slurp(const std::string& p) {
    std::vector<char> v; FILE* f = std::fopen(p.c_str(), "rb"); if (!f) return v;
    std::fseek(f, 0, SEEK_END); v.resize((size_t) std::ftell(f)); std::fseek(f, 0, SEEK_SET);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
    std::fclose(f); return v;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--child") return child(argv[2]);
    if (argc > 1 && std::string(argv[1]) == "--time") { timing(); return 0; }
    const std::string self = argv[0], pa = "/tmp/hc_small_a.bin", pb = "/tmp/hc_small_b.bin";
    if (std::system(("STRATA_HC_SMALL=0 " + self + " --child " + pa).c_str()) != 0) return 2;
    if (std::system((self + " --child " + pb).c_str()) != 0) return 2;
    std::printf("old (STRATA_HC_SMALL=0):\n");
    std::system(("STRATA_HC_SMALL=0 " + self + " --time").c_str());
    std::printf("default:\n");
    std::system((self + " --time").c_str());
    const auto x = slurp(pa), y = slurp(pb);
    const bool same = !x.empty() && x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size()) == 0;
    std::printf("hc_small_parity: T 1..8, 3 call shapes, 2 calls each: %s (%zu bytes)\n", same ? "bitwise equal" : "DIFFER", x.size());
    std::remove(pa.c_str()); std::remove(pb.c_str());
    return same ? 0 : 1;
}
