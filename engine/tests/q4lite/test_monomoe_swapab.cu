// tests/q4lite/test_monomoe_swapab.cu - Standalone numerical parity test for PR 2.2 MonoMoE Weight-Major SwapAB MoE.
//
// Tests M = 1..8 across all 8 S_K codecs (S1.5, S2_K, S3_K, S4_K, S5_K, S6_K, S2_E8P, S8_K) + folded shared expert (id=256)
// comparing both exact (FP32 reference) and fast (m16n8k32 SwapAB N_hw=8) modes against the stock moe_gu + moe_act + moe_dn +
// shared expert + moe_merge pipeline.
#include "q4_moe.hpp"
#include "q4_glue.hpp"
#include "ling32_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::q4lite;
namespace L = strata::ling32::gpu;

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(2);
    }
}

// Fill synthetic valid S_K superblocks for any code in 1..8 with small well-conditioned scales so outputs are O(1).
void fill_random_sk_matrix(int code, int rows, int K, uint32_t seed, std::vector<uint8_t>& out) {
    const int nsb = K / 256;
    const size_t sb_b = static_cast<size_t>(sb_bytes(code));
    out.assign(static_cast<size_t>(rows) * nsb * sb_b, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> s15_dist(0, 242);
    std::uniform_int_distribution<int> sub_dist(40, 220);
    const uint16_t dh_bits = __half_as_ushort(__float2half(0.015f));

    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nsb + sb) * sb_b;
            blk[0] = static_cast<uint8_t>(dh_bits & 0xFFu);
            blk[1] = static_cast<uint8_t>(dh_bits >> 8);
            for (int g = 0; g < 4; ++g) blk[2 + g] = static_cast<uint8_t>(sub_dist(rng));
            for (size_t i = 6; i < sb_b; ++i) {
                if (code == 1) blk[i] = static_cast<uint8_t>(s15_dist(rng));
                else blk[i] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
}

}  // namespace

int main() {
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp dp{};
    ck(cudaGetDeviceProperties(&dp, dev), "cudaGetDeviceProperties");
    std::printf("test_monomoe_swapab: device=%s (sm_%d%d)\n", dp.name, dp.major, dp.minor);

    if (!gpu::moe_init(dev)) {
        std::fprintf(stderr, "moe_init failed\n");
        return 1;
    }

    constexpr int D = 2048;
    constexpr int I = 512;
    constexpr int E = 16;       // 16 routed experts covering all 8 codecs (2 experts per codec 1..8)
    constexpr int TOPK = 8;
    constexpr int MAX_M = 8;

    // Build 16 routed expert slabs covering ALL 8 codecs (codes 1..8 for both GU and DN)
    const int gu_codes[E] = {1, 2, 3, 4, 5, 6, 7, 8, 4, 1, 7, 3, 5, 6, 8, 2};
    const int dn_codes[E] = {1, 2, 3, 4, 5, 6, 7, 8, 5, 7, 4, 4, 6, 8, 8, 3};

    std::vector<uint8_t> h_sec4;
    std::vector<ExpertDesc> h_desc(E);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> hs_dist(0.75f, 1.5f);

    for (int e = 0; e < E; ++e) {
        while ((h_sec4.size() & 255u) != 0) h_sec4.push_back(0);
        const size_t off = h_sec4.size();

        std::vector<uint8_t> w_gu, w_dn;
        fill_random_sk_matrix(gu_codes[e], 2 * I, D, 1000u + e * 2u, w_gu);
        fill_random_sk_matrix(dn_codes[e], D, I, 2000u + e * 2u, w_dn);

        // Slab: fp16 S_xd[I] | W_gu | (pad 16B) | W_dn
        h_sec4.resize(off + 2 * I);
        uint16_t* hs = reinterpret_cast<uint16_t*>(h_sec4.data() + off);
        for (int j = 0; j < I; ++j) hs[j] = __half_as_ushort(__float2half(hs_dist(rng)));

        h_sec4.insert(h_sec4.end(), w_gu.begin(), w_gu.end());
        while (((h_sec4.size() - off) & 15u) != 0) h_sec4.push_back(0);
        const uint32_t dn_off = static_cast<uint32_t>(h_sec4.size() - off);
        h_sec4.insert(h_sec4.end(), w_dn.begin(), w_dn.end());

        ExpertDesc d{};
        d.off = off;
        d.gu_code = static_cast<uint8_t>(gu_codes[e]);
        d.dn_code = static_cast<uint8_t>(dn_codes[e]);
        d.dn_off = dn_off;
        d.body_bytes = static_cast<uint32_t>(h_sec4.size() - off);
        h_desc[e] = d;
    }

    // Shared expert S8_K weights
    std::vector<uint8_t> h_sh_gate, h_sh_up, h_sh_down;
    fill_random_sk_matrix(8, I, D, 9001u, h_sh_gate);
    fill_random_sk_matrix(8, I, D, 9002u, h_sh_up);
    fill_random_sk_matrix(8, D, I, 9003u, h_sh_down);

    uint8_t *d_sec4 = nullptr, *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr;
    ExpertDesc* d_desc = nullptr;
    ck(cudaMalloc(&d_sec4, h_sec4.size()), "d_sec4");
    ck(cudaMemcpy(d_sec4, h_sec4.data(), h_sec4.size(), cudaMemcpyHostToDevice), "h2d sec4");
    ck(cudaMalloc(&d_desc, h_desc.size() * sizeof(ExpertDesc)), "d_desc");
    ck(cudaMemcpy(d_desc, h_desc.data(), h_desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "h2d desc");
    ck(cudaMalloc(&d_sh_g, h_sh_gate.size()), "d_sh_g");
    ck(cudaMemcpy(d_sh_g, h_sh_gate.data(), h_sh_gate.size(), cudaMemcpyHostToDevice), "h2d sh_g");
    ck(cudaMalloc(&d_sh_u, h_sh_up.size()), "d_sh_u");
    ck(cudaMemcpy(d_sh_u, h_sh_up.data(), h_sh_up.size(), cudaMemcpyHostToDevice), "h2d sh_u");
    ck(cudaMalloc(&d_sh_d, h_sh_down.size()), "d_sh_d");
    ck(cudaMemcpy(d_sh_d, h_sh_down.data(), h_sh_down.size(), cudaMemcpyHostToDevice), "h2d sh_d");

    float *d_xr = nullptr, *d_rw = nullptr, *d_sg = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    float *d_sh_a = nullptr, *d_shr = nullptr, *d_sh_y = nullptr;
    float *d_y_ref = nullptr, *d_y_exact = nullptr, *d_y_fast = nullptr;
    int *d_ridx = nullptr;

    ck(cudaMalloc(&d_xr, MAX_M * D * sizeof(float)), "d_xr");
    ck(cudaMalloc(&d_ridx, MAX_M * TOPK * sizeof(int)), "d_ridx");
    ck(cudaMalloc(&d_rw, MAX_M * TOPK * sizeof(float)), "d_rw");
    ck(cudaMalloc(&d_sg, MAX_M * sizeof(float)), "d_sg");
    ck(cudaMalloc(&d_gu, MAX_M * TOPK * 2 * I * sizeof(float)), "d_gu");
    ck(cudaMalloc(&d_act, MAX_M * TOPK * I * sizeof(float)), "d_act");
    ck(cudaMalloc(&d_ye, MAX_M * TOPK * D * sizeof(float)), "d_ye");
    ck(cudaMalloc(&d_sh_a, MAX_M * I * sizeof(float)), "d_sh_a");
    ck(cudaMalloc(&d_shr, MAX_M * I * sizeof(float)), "d_shr");
    ck(cudaMalloc(&d_sh_y, MAX_M * D * sizeof(float)), "d_sh_y");
    ck(cudaMalloc(&d_y_ref, MAX_M * D * sizeof(float)), "d_y_ref");
    ck(cudaMalloc(&d_y_exact, MAX_M * D * sizeof(float)), "d_y_exact");
    ck(cudaMalloc(&d_y_fast, MAX_M * D * sizeof(float)), "d_y_fast");

    std::normal_distribution<float> x_dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> sg_dist(-1.0f, 1.0f);
    gpu::MonoMoeSharedDesc shd{d_sh_g, 8, d_sh_u, 8, d_sh_d, 8};

    double worst_exact_rel = 0.0, worst_fast_rel = 0.0;
    for (int M = 1; M <= MAX_M; ++M) {
        std::vector<float> h_xr(M * D), h_rw(M * TOPK), h_sg(M);
        std::vector<int> h_ridx(M * TOPK);
        for (float& v : h_xr) v = x_dist(rng);
        for (float& v : h_sg) v = sg_dist(rng);
        // Deterministic routing ensuring all 8 codecs and multi-token duplicates are exercised
        for (int t = 0; t < M; ++t) {
            float wsum = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                h_ridx[t * TOPK + k] = (t * 2 + k) % E;
                h_rw[t * TOPK + k] = 0.05f + 0.02f * static_cast<float>(k + 1);
                wsum += h_rw[t * TOPK + k];
            }
            for (int k = 0; k < TOPK; ++k) h_rw[t * TOPK + k] /= wsum;
        }

        ck(cudaMemcpy(d_xr, h_xr.data(), h_xr.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d xr");
        ck(cudaMemcpy(d_ridx, h_ridx.data(), h_ridx.size() * sizeof(int), cudaMemcpyHostToDevice), "h2d ridx");
        ck(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d rw");
        ck(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d sg");

        // Reference stock pipeline: routed + shared + merge
        gpu::moe_gu(d_sec4, d_desc, 0, d_ridx, M, TOPK, E, D, I, d_xr, false, d_gu, nullptr, nullptr);
        gpu::moe_act(d_sec4, d_desc, 0, d_ridx, d_gu, M, TOPK, I, 0.0f, false, d_act, false, nullptr, nullptr);
        gpu::moe_dn(d_sec4, d_desc, 0, d_ridx, M, TOPK, E, D, I, d_act, false, d_ye, nullptr, nullptr);
        L::gemv2_swiglu_s8(d_sh_g, d_sh_u, I, D, d_xr, M, 0.0f, false, d_sh_a, I, nullptr);
        L::fwht128(d_sh_a, d_shr, M, I, nullptr);
        L::gemv_sk(d_sh_d, 8, D, I, d_shr, false, M, d_sh_y, D, false, nullptr);
        gpu::moe_merge(d_ye, d_rw, d_sh_y, d_sg, M, TOPK, D, d_y_ref, nullptr);

        // MonoMoE SwapAB EXACT
        if (!gpu::moe_monomoe_swapab(d_sec4, d_desc, 0, E, nullptr, shd, d_ridx, d_rw, d_sg, d_xr,
                                     M, TOPK, D, I, d_y_exact, true, dev, nullptr)) {
            std::fprintf(stderr, "monomoe_swapab exact returned false for M=%d\n", M);
            return 1;
        }
        // Exercise LAST-32 temporal L2 prefetch
        gpu::moe_monomoe_prefetch_last32(d_sec4, d_desc, 0, E, nullptr, I, dev, nullptr);

        // MonoMoE SwapAB FAST (m16n8k32 SwapAB N_hw=8)
        if (!gpu::moe_monomoe_swapab(d_sec4, d_desc, 0, E, nullptr, shd, d_ridx, d_rw, d_sg, d_xr,
                                     M, TOPK, D, I, d_y_fast, false, dev, nullptr)) {
            std::fprintf(stderr, "monomoe_swapab fast returned false for M=%d\n", M);
            return 1;
        }
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> h_ref(M * D), h_ex(M * D), h_fa(M * D);
        ck(cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref");
        ck(cudaMemcpy(h_ex.data(), d_y_exact, h_ex.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h exact");
        ck(cudaMemcpy(h_fa.data(), d_y_fast, h_fa.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h fast");

        double max_ex = 0.0, max_fa = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            max_ref = std::max(max_ref, static_cast<double>(std::fabs(h_ref[i])));
            max_ex  = std::max(max_ex,  static_cast<double>(std::fabs(h_ex[i] - h_ref[i])));
            max_fa  = std::max(max_fa,  static_cast<double>(std::fabs(h_fa[i] - h_ref[i])));
        }
        const double rel_ex = max_ref > 0.0 ? max_ex / max_ref : max_ex;
        const double rel_fa = max_ref > 0.0 ? max_fa / max_ref : max_fa;
        worst_exact_rel = std::max(worst_exact_rel, rel_ex);
        worst_fast_rel  = std::max(worst_fast_rel,  rel_fa);
        std::printf("  M=%d: max|ref|=%.4e  exact_rel=%.3e (abs=%.3e)  fast_rel=%.3e (abs=%.3e)\n",
                    M, max_ref, rel_ex, max_ex, rel_fa, max_fa);
    }

    const bool ok = (worst_exact_rel < 1e-6) && (worst_fast_rel < 1e-4);
    std::printf("test_monomoe_swapab: %s (worst_exact_rel=%.3e, worst_fast_rel=%.3e, gate=<1e-6 exact / <1e-4 fast)\n",
                ok ? "PASS" : "FAIL", worst_exact_rel, worst_fast_rel);
    return ok ? 0 : 1;
}
