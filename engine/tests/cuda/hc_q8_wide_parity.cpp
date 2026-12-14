// tests/cuda/hc_q8_wide_parity.cpp - STRATA_HC_Q8_WIDE (the Q8_0 hyper-connection read's down projection with its
// weights staged into shared memory by 16-byte loads, fused_gr.cu gr_down_q8w_kernel) against the default Q8_0 read
// (gr_down_q8_kernel), bit for bit, in the geometry this build is compiled for.
//
// Synthetic, no model: random Q8_0 down / up / inject matrices, random residual streams and pending writes.  Every
// window width 1..8, the Q8_0 and the BF16 inject rows, with and without the pending write, with and without the
// q8_1 image of `mixed` (STRATA_QFUSE), a direct call and a captured graph replayed twice.  R (updated in place),
// rs, inject and mixed of the two reads must be the same bytes, and the staged kernel must have run for every width
// up to kFusedGrQ8WideMaxT (wider windows keep the default kernel, so they compare the default read with itself).
//
//     build/hc_q8_wide_parity [--bench]      --bench also prints a read's wall-clock time per width, both ways (cold weights,
//                                            host launches included: fused_gr_bench times the kernels alone)
//
// Exit 0 pass (or: not built for this geometry / backend), 1 fail, 77 no CUDA device (ctest SKIP_RETURN_CODE).
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc, D = N * HC,
              LR = (int) strata::core::kCompiledGeometry.hc_lr, T = k::kFusedGrMaxT;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename V> V* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(V)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(V)), "memset");
    return (V*) p;
}
template <typename V> V* up(const std::vector<V>& h) {
    V* p = dev<V>(h.size());
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice), "h2d");
    return p;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}
// Q8_0 blocks (fp16 d, 32 int8) of `n` values: d in [2^-10, 2^-6), any code
std::vector<uint8_t> q8_0_random(size_t n, std::mt19937& rng) {
    std::vector<uint8_t> out(n / 32 * 34);
    for (size_t b = 0; b < n / 32; ++b) {
        const uint16_t d = (uint16_t) (((5u + rng() % 4u) << 10) | (rng() & 0x3ffu));
        std::memcpy(&out[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) out[b * 34 + 2 + i] = (uint8_t) (rng() & 0xffu);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("hc_q8_wide_parity: no CUDA device, skipped\n");
        return 77;
    }
    if (!k::fused_gr_q8_wide_built()) {
        std::printf("hc_q8_wide_parity: STRATA_HC_Q8_WIDE is not built for this geometry (n_embd %d, hc_lr %d) or backend: nothing to check\n", N, LR);
        return 0;
    }
    std::mt19937 rng(20261205u);
    std::normal_distribution<float> gauss(0.f, 1.f);
    std::vector<float> h_r((size_t) T * D), h_bo((size_t) T * N), h_inj((size_t) T * HC), h_wn(D);
    for (auto& x : h_r) x = gauss(rng);
    for (auto& x : h_bo) x = 0.5f * gauss(rng);
    for (auto& x : h_inj) x = gauss(rng);
    for (auto& x : h_wn) x = 1.0f + 0.3f * gauss(rng);
    std::vector<uint16_t> h_wi((size_t) HC * D);
    for (auto& x : h_wi) x = bf16_of(0.02f * gauss(rng));
    float* d_r = dev<float>((size_t) T * D);
    float *d_bo = up(h_bo), *d_inj = up(h_inj), *d_wn = up(h_wn);
    uint16_t* d_wi = up(h_wi);
    uint8_t *d_qd = up(q8_0_random((size_t) LR * D, rng)), *d_qu = up(q8_0_random((size_t) D * LR, rng)),
            *d_qi = up(q8_0_random((size_t) HC * D, rng));
    float *d_xn = dev<float>((size_t) T * D), *d_lo = dev<float>((size_t) T * LR), *d_rs = dev<float>((size_t) T * HC),
          *d_io = dev<float>((size_t) T * HC), *d_mix = dev<float>((size_t) T * N);
    const size_t qbytes = (size_t) T * (N / 32) * 36;
    uint8_t* d_q = dev<uint8_t>(qbytes);
    unsigned* d_cnt = dev<unsigned>((size_t) N / 32);
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    struct Out { std::vector<float> r, rs, io, mix; std::vector<uint8_t> q; };
    auto args_of = [&](int tt, int qinj, int pend, int tail) {
        std::vector<k::FusedGrArgs> a((size_t) tt);
        for (int t = 0; t < tt; ++t) {
            a[t].R = d_r + (size_t) t * D; a[t].R_out = d_r + (size_t) t * D; a[t].apply = pend != 0;
            a[t].bo_prev = d_bo + (size_t) t * N; a[t].inj_prev = d_inj + (size_t) t * HC; a[t].w_norm = d_wn;
            a[t].q8_down = d_qd; a[t].q8_up = d_qu; a[t].w_inject = qinj ? nullptr : d_wi; a[t].q8_inject = qinj ? d_qi : nullptr;
            a[t].lo = d_lo + (size_t) t * LR; a[t].rs = d_rs + (size_t) t * HC;
            a[t].inject_out = d_io + (size_t) t * HC; a[t].mixed = d_mix + (size_t) t * N;
            a[t].q8_mixed = tail ? d_q + (size_t) t * (N / 32) * 36 : nullptr; a[t].q8_cnt = tail ? d_cnt : nullptr;
        }
        return a;
    };
    auto reset = [&] {
        ck(cudaMemcpyAsync(d_r, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyHostToDevice, s), "R");
        ck(cudaMemsetAsync(d_rs, 0x5a, (size_t) T * HC * sizeof(float), s), "rs poison");
        ck(cudaMemsetAsync(d_io, 0x5a, (size_t) T * HC * sizeof(float), s), "inject poison");
        ck(cudaMemsetAsync(d_mix, 0x5a, (size_t) T * N * sizeof(float), s), "mixed poison");
        ck(cudaMemsetAsync(d_q, 0x5a, qbytes, s), "q8_1 poison");
    };
    auto read_back = [&] {
        Out o;
        o.r.resize((size_t) T * D); o.rs.resize((size_t) T * HC); o.io.resize((size_t) T * HC); o.mix.resize((size_t) T * N); o.q.resize(qbytes);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(o.r.data(), d_r, o.r.size() * 4, cudaMemcpyDeviceToHost), "R back");
        ck(cudaMemcpy(o.rs.data(), d_rs, o.rs.size() * 4, cudaMemcpyDeviceToHost), "rs back");
        ck(cudaMemcpy(o.io.data(), d_io, o.io.size() * 4, cudaMemcpyDeviceToHost), "inject back");
        ck(cudaMemcpy(o.mix.data(), d_mix, o.mix.size() * 4, cudaMemcpyDeviceToHost), "mixed back");
        ck(cudaMemcpy(o.q.data(), d_q, qbytes, cudaMemcpyDeviceToHost), "q8_1 back");
        return o;
    };
    auto same = [](const Out& a, const Out& b) {
        return std::memcmp(a.r.data(), b.r.data(), a.r.size() * 4) == 0 && std::memcmp(a.rs.data(), b.rs.data(), a.rs.size() * 4) == 0 &&
               std::memcmp(a.io.data(), b.io.data(), a.io.size() * 4) == 0 && std::memcmp(a.mix.data(), b.mix.data(), a.mix.size() * 4) == 0 &&
               a.q == b.q;
    };

    int cases = 0, bad = 0;
    long long wide_reads = 0, wide_expected = 0;
    for (int tt = 1; tt <= T; ++tt)
        for (int mode = 0; mode < 8; ++mode) {
            const int qinj = mode & 1, pend = (mode >> 1) & 1, tail = (mode >> 2) & 1;
            const std::vector<k::FusedGrArgs> a = args_of(tt, qinj, pend, tail);
            Out o[3];
            for (int wide = 0; wide < 2; ++wide) {
                k::fused_gr_set_q8_wide(wide);
                const long long n0 = k::fused_gr_q8_wide_count();
                reset();
                k::fused_gr_read_multi(a.data(), tt, d_xn, s);
                o[wide] = read_back();
                if (wide) { wide_reads += k::fused_gr_q8_wide_count() - n0; wide_expected += tt <= k::kFusedGrQ8WideMaxT; }
            }
            // the staged read captured in a graph and replayed twice (the engine runs it that way)
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "capture");
            k::fused_gr_read_multi(a.data(), tt, d_xn, s);
            ck(cudaStreamEndCapture(s, &g), "end capture");
            ck(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0), "instantiate");
            bool graph_ok = true;
            for (int rep = 0; rep < 2; ++rep) {
                reset();
                ck(cudaGraphLaunch(gx, s), "graph launch");
                o[2] = read_back();
                graph_ok = graph_ok && same(o[0], o[2]);
            }
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(g);
            uint32_t first = 0;
            std::memcpy(&first, o[1].mix.data(), 4);
            ++cases;
            if (!same(o[0], o[1]) || !graph_ok || first == 0x5a5a5a5au) {
                std::printf("  T=%d q8_inject=%d pending=%d q8_1=%d: %s\n", tt, qinj, pend, tail,
                            first == 0x5a5a5a5au ? "mixed was not written" : !same(o[0], o[1]) ? "the staged read differs from the default read" : "the graph replay differs");
                ++bad;
            }
        }
    // STRATA_TSUM=1 sends the default read to gr_down_q8_fast_kernel, which the staged kernel does not replace: none may run then
    if (const char* ts = std::getenv("STRATA_TSUM"); ts != nullptr && std::atoi(ts) != 0) {
        std::printf("  STRATA_TSUM=%s: the default read takes gr_down_q8_fast_kernel, so the staged kernel must not run\n", ts);
        wide_expected = 0;
    }
    if (wide_reads != wide_expected) {
        std::printf("  the staged kernel ran for %lld of the %lld reads it should take\n", wide_reads, wide_expected);
        ++bad;
    }
    if (bench) {
        // the engine reads another layer's weights at every call: rotate over kSets copies of the matrices, so they are cold
        constexpr int kSets = 24, kReads = 600;
        std::vector<uint8_t*> c_qd(kSets), c_qu(kSets), c_qi(kSets);
        std::vector<float*> c_wn(kSets);
        for (int c = 0; c < kSets; ++c) {
            c_qd[c] = up(q8_0_random((size_t) LR * D, rng)); c_qu[c] = up(q8_0_random((size_t) D * LR, rng));
            c_qi[c] = up(q8_0_random((size_t) HC * D, rng)); c_wn[c] = up(h_wn);
        }
        for (int tt = 1; tt <= T; ++tt) {
            std::vector<std::vector<k::FusedGrArgs>> sets;
            for (int c = 0; c < kSets; ++c) {
                std::vector<k::FusedGrArgs> a = args_of(tt, 1, 1, 0);
                for (auto& x : a) { x.q8_down = c_qd[c]; x.q8_up = c_qu[c]; x.q8_inject = c_qi[c]; x.w_norm = c_wn[c]; }
                sets.push_back(a);
            }
            double us[2] = {0, 0};
            for (int wide = 0; wide < 2; ++wide) {
                k::fused_gr_set_q8_wide(wide);
                reset();
                for (int i = 0; i < 2 * kSets; ++i) k::fused_gr_read_multi(sets[(size_t) (i % kSets)].data(), tt, d_xn, s);
                ck(cudaStreamSynchronize(s), "warm-up sync");
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < kReads; ++i) k::fused_gr_read_multi(sets[(size_t) (i % kSets)].data(), tt, d_xn, s);
                ck(cudaStreamSynchronize(s), "bench sync");
                us[wide] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kReads;
            }
            std::printf("  T=%d: Q8_0 read (down + up, %d weight sets in turn), wall clock of %d calls incl. host launches: %.1f us -> %.1f us\n", tt, kSets, kReads, us[0], us[1]);
        }
    }
    k::fused_gr_set_q8_wide(-1);
    std::printf("hc_q8_wide_parity: n_embd %d, hc %d, hc_lr %d: %d cases, %d failures\n", N, HC, LR, cases, bad);
    return bad ? 1 : 0;
}
