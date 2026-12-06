// src/mimo2/mimo2_dev_test.cpp - the W2/W3 device kernels' smoke (mimo2_kernels.cu): allocates the miniature
// geometry's buffers, launches every kernel once, and checks the visible invariants on the host (the rope's
// pass-through tail, the attention's window truncation against a CPU recompute, the router's mass conservation).
// The numeric gate is the parity test on the CPU reference; this one is the launch-and-invariants gate that runs
// when the cards are back (the driver's .196 incident): it exits 0 with SKIP when no device is usable.
//
//   mimo2_dev_test
#include "mimo2_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using strata::mimo2::kern::attention;
using strata::mimo2::kern::rope_partial;
using strata::mimo2::kern::route_topk;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

#define CU(call)                                                                                                       \
    do {                                                                                                               \
        const cudaError_t e_ = (call);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                       \
            std::printf("  %s: %s\nFAIL\n", #call, cudaGetErrorString(e_));                                            \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mimo2_dev_test: no usable device (%s) - SKIP (the compile is the gate; rerun on the cards)\n",
                    cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    CU(cudaSetDevice(0));
    cudaStream_t st;
    CU(cudaStreamCreate(&st));
    std::printf("mimo2_dev_test: the miniature geometry (8 heads, d_k 48, d_v 32, rope 16, window 16, 16 experts)\n");

    // ---- the rope: 4 rows of 48 dims, rope 16 - the tail (dims 16..47) must pass through, the first pair
    // rotates by pos * inv_freq[0] with inv_freq[0] = 1 (base^(2*0/16))
    {
        std::vector<float> h(4 * 48);
        for (int i = 0; i < 4 * 48; ++i) h[i] = (float) (i % 17) * 0.25f;
        const std::vector<float> orig = h;
        float* d = nullptr;
        float* dinv = nullptr;
        CU(cudaMalloc(&d, h.size() * 4));
        CU(cudaMalloc(&dinv, 8 * 4));
        std::vector<float> invf(8);
        for (int i = 0; i < 8; ++i) invf[i] = (float) (1.0 / std::pow(1e4, 2.0 * i / 16.0));
        CU(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dinv, invf.data(), 8 * 4, cudaMemcpyHostToDevice));
        rope_partial(d, 4, 48, 16, dinv, 7, st);   // positions 7..10
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost));
        bool tail_ok = true, rot_ok = true;
        for (int r = 0; r < 4; ++r)
            for (int c = 16; c < 48; ++c) tail_ok = tail_ok && h[r * 48 + c] == orig[r * 48 + c];
        // head 0, pair (0, 8) of row 0 at pos 7: cos(7), sin(7)
        const float a = orig[0], b = orig[8];
        rot_ok = std::fabs(h[0] - (a * std::cos(7.0f) - b * std::sin(7.0f))) < 1e-4f &&
                 std::fabs(h[8] - (a * std::sin(7.0f) + b * std::cos(7.0f))) < 1e-4f;
        check(tail_ok, "rope: dims >= rope_dims pass through");
        check(rot_ok, "rope: the first pair rotates by pos * inv_freq[0]");
        CU(cudaFree(d));
        CU(cudaFree(dinv));
    }

    // ---- the attention: 1 query at pos 20, window 16 (the ring), 2 heads over 1 kv head, dk 4, dv 3 - the
    // window keeps positions 5..20 only; the CPU recompute is the oracle
    {
        const int T = 1, NH = 2, KV = 1, DK = 4, DV = 3, WIN = 8;
        const int pos = 20;
        std::vector<float> q(T * NH * DK);
        for (int i = 0; i < (int) q.size(); ++i) q[i] = 0.1f * (i % 7) - 0.3f;
        std::vector<float> kc(WIN * KV * DK), vc(WIN * KV * DV), sinks(NH);
        for (int i = 0; i < (int) kc.size(); ++i) kc[i] = 0.2f * (i % 5) - 0.4f;
        for (int i = 0; i < (int) vc.size(); ++i) vc[i] = 0.15f * (i % 9) - 0.5f;
        sinks[0] = 1.5f;
        sinks[1] = -2.0f;
        float *dq, *dkc, *dvc, *dsn, *dout;
        CU(cudaMalloc(&dq, q.size() * 4));
        CU(cudaMalloc(&dkc, kc.size() * 4));
        CU(cudaMalloc(&dvc, vc.size() * 4));
        CU(cudaMalloc(&dsn, sinks.size() * 4));
        CU(cudaMalloc(&dout, T * NH * DV * 4));
        CU(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dkc, kc.data(), kc.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dvc, vc.data(), vc.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(dsn, sinks.data(), sinks.size() * 4, cudaMemcpyHostToDevice));
        attention(dq, dkc, dvc, dsn, dout, T, pos - T + 1, NH, KV, DK, DV, true, WIN,
                  (float) (1.0 / std::sqrt((double) DK)), st);
        std::vector<float> out(T * NH * DV);
        CU(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaStreamSynchronize(st));

        // the oracle (the CPU reference's formula)
        bool ok = true;
        const int lo = pos - WIN + 1;
        for (int h = 0; h < NH && ok; ++h) {
            const float scale = (float) (1.0 / std::sqrt((double) DK));
            std::vector<double> sc(WIN);
            float mx = -1e30f;
            for (int j = 0; j < WIN; ++j) {
                double acc = 0.0;
                for (int d = 0; d < DK; ++d) acc += q[h * DK + d] * kc[((size_t) (lo + j) % WIN * KV + 0) * DK + d];
                sc[j] = acc * scale;
                mx = std::max(mx, (float) sc[j]);
            }
            mx = std::max(mx, sinks[h]);
            double z = 0.0;
            std::vector<double> p(WIN);
            for (int j = 0; j < WIN; ++j) {
                p[j] = std::exp(sc[j] - mx);
                z += p[j];
            }
            z += std::exp((double) sinks[h] - mx);   // the sink column joins, its probability is dropped
            for (int d = 0; d < DV; ++d) {
                double acc = 0.0;
                for (int j = 0; j < WIN; ++j)
                    acc += (p[j] / z) * vc[((size_t) (lo + j) % WIN * KV + 0) * DV + d];
                if (std::fabs(out[h * DV + d] - (float) acc) > 1e-4) ok = false;
            }
        }
        check(ok, "attention: SWA ring + sink matches the CPU oracle");
        CU(cudaFree(dq));
        CU(cudaFree(dkc));
        CU(cudaFree(dvc));
        CU(cudaFree(dsn));
        CU(cudaFree(dout));
    }

    // ---- the router: 8 experts, top-4, the bias moving the selection off the bare scores' order
    {
        const int E = 8, K = 4, T = 2;
        std::vector<float> lg{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
                              0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> bias{0.0f, 0.0f, 0.0f, 0.0f, -10.0f, -10.0f, -10.0f, -10.0f};
        float *dlg, *db;
        int* didx;
        float* dw;
        CU(cudaMalloc(&dlg, lg.size() * 4));
        CU(cudaMalloc(&db, bias.size() * 4));
        CU(cudaMalloc(&didx, T * K * 4));
        CU(cudaMalloc(&dw, T * K * 4));
        CU(cudaMemcpy(dlg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(db, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
        route_topk(dlg, db, didx, dw, T, E, K, 1.0f, true, st);
        std::vector<int> idx(T * K);
        std::vector<float> w(T * K);
        CU(cudaMemcpy(idx.data(), didx, idx.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaStreamSynchronize(st));
        // token 0: the bias cuts the top experts 4..7; the selection is 3,2,1,0; token 1 (all equal): 0,1,2,3
        bool sel_ok = idx[0] == 3 && idx[1] == 2 && idx[2] == 1 && idx[3] == 0 && idx[4] == 0 && idx[5] == 1 &&
                      idx[6] == 2 && idx[7] == 3;
        check(sel_ok, "router: the biased selection (ties to the lower index)");
        double sum = 0.0;
        for (int m = 0; m < K; ++m) sum += w[m];
        check(std::fabs(sum - 1.0) < 1e-5, "router: the normalized weights sum to 1");
        CU(cudaFree(dlg));
        CU(cudaFree(db));
        CU(cudaFree(didx));
        CU(cudaFree(dw));
    }

    CU(cudaStreamDestroy(st));
    std::printf("\n%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
