// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/cuda/hip_kqp_wmma_exact_test.cpp - Standalone 0.000000-ULP bitwise parity & microbenchmark
// for AMD HIP RDNA4 (gfx1201 R9700) & RDNA3.5 (gfx1151 Strix Halo) INT8 WMMA dense & grouped MoE kernels.
//
// Usage:
//   hip_kqp_wmma_exact_test --dump <file>   (with STRATA_KQP_R9700=0 / STRATA_KQP_STRIX=0: saves exact stock reference)
//   hip_kqp_wmma_exact_test --check <file>  (with STRATA_KQP_R9700=1 STRATA_KQP_R9700_EXACT=1: proves max_ulp == 0 + timings)
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "hip_kqp_wmma_exact_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint16_t rand_fp16_scale(std::mt19937& rng, bool allow_neg) {
    const uint16_t sign = allow_neg ? (uint16_t) ((rng() & 1u) << 15) : 0u;
    const uint16_t exp = (uint16_t) ((7u + (rng() % 4u)) << 10);
    const uint16_t mant = (uint16_t) (rng() & 0x3ffu);
    return (uint16_t) (sign | exp | mant);
}

void fill_weights(int ty, uint8_t* dst, size_t n_rows, int n_in, std::mt19937& rng) {
    if (ty == 8) {  // Q8_0: 34 B per 32 weights
        const size_t nb = n_rows * (size_t) (n_in / 32);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 34u;
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p, &d, 2);
            for (int i = 2; i < 34; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
        return;
    }
    if (ty == 42) {  // Q2_0: 18 B per 64 weights
        const size_t nb = n_rows * (size_t) (n_in / 64);
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* p = dst + b * 18u;
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p, &d, 2);
            for (int i = 2; i < 18; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
        return;
    }
    const size_t n_sb = n_rows * (size_t) (n_in / 256);
    if (ty == 10) {
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 84u;
            for (int i = 0; i < 80; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            if (b == 0) for (int i = 0; i < 16; ++i) p[i] = (uint8_t) ((i & 1) ? 0xE3u : 0x5Au);
            const uint16_t d = rand_fp16_scale(rng, false), dm = rand_fp16_scale(rng, false);
            std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &dm, 2);
        }
    } else if (ty == 11) {
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 110u;
            for (int i = 0; i < 108; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            if (b == 0) { std::memset(p, 0, 96); std::memset(p + 96, 0, 12); }
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 108, &d, 2);
        }
    } else if (ty == 12) {
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 144u;
            const uint16_t d = rand_fp16_scale(rng, false), dm = rand_fp16_scale(rng, false);
            std::memcpy(p + 0, &d, 2); std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 144; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    } else if (ty == 14) {
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 210u;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            for (int i = 192; i < 208; ++i) p[i] = (uint8_t) (int8_t) ((int) (rng() % 63u) - 31);
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 208, &d, 2);
        }
    } else if (ty == 23) {
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 136u;
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 0, &d, 2);
            for (int i = 2; i < 136; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    }
}

uint32_t float_ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    if (a == b) return 0u;  // treats +0.0f == -0.0f
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    int32_t ia = (ua & 0x80000000u) ? -(int32_t) (ua & 0x7FFFFFFFu) : (int32_t) ua;
    int32_t ib = (ub & 0x80000000u) ? -(int32_t) (ub & 0x7FFFFFFFu) : (int32_t) ub;
    int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

struct CaseOut {
    std::string name;
    double ms = 0.0;
    std::vector<float> vals;
};

void build_zipf_plan(int T, int n_blobs, const uint8_t* d_blobs, size_t slot,
                     std::vector<unsigned long long>& hptr, std::vector<int32_t>& hstart,
                     std::vector<int32_t>& hdst, std::vector<int32_t>& htok, int& ng_out) {
    const int cap = T * 8;
    hptr.assign((size_t) cap, 0ull);
    hstart.assign((size_t) cap + 1, 0);
    hdst.assign((size_t) cap, 0);
    htok.assign((size_t) cap, 0);
    std::vector<int> counts;
    int rem = cap;
    if (T >= 64) {
        const int hot[] = {27, 21, 18, 16, 15, 13, 12, 11, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (T >= 32) {
        const int hot[] = {19, 14, 11, 9, 8, 6, 5, 4, 4, 3, 3};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else {
        const int hot[] = {13, 9, 7, 5, 4, 3, 3, 2, 2};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    }
    int r_idx = 0;
    while (rem > 0) {
        int c = (r_idx % 3 == 0) ? 3 : ((r_idx % 3 == 1) ? 2 : 1);
        if (c > rem) c = rem;
        counts.push_back(c);
        rem -= c;
        ++r_idx;
    }
    ng_out = (int) counts.size();
    int off = 0;
    for (int g = 0; g < ng_out; ++g) {
        hptr[(size_t) g] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) (g % n_blobs) * slot);
        hstart[(size_t) g] = off;
        for (int k_i = 0; k_i < counts[(size_t) g]; ++k_i) {
            const int ent = off + k_i;
            hdst[(size_t) ent] = ent;
            htok[(size_t) ent] = (ent * 7 + g * 3) % T;
        }
        off += counts[(size_t) g];
    }
    hstart[(size_t) ng_out] = off;
}

std::vector<CaseOut> run_all(cudaStream_t s) {
    std::vector<CaseOut> results;
    std::mt19937 rng(0x57A7A123u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    constexpr int kMaxT = 64;
    constexpr int kMaxIn = 4096;
    std::vector<float> h_xf((size_t) kMaxT * kMaxIn);
    for (float& v : h_xf) v = dist(rng);

    float* d_xf = nullptr;
    void* d_xq = nullptr;
    ck(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)), "malloc d_xf");
    ck(cudaMalloc(&d_xq, (size_t) kMaxT * (kMaxIn / 32) * 36u), "malloc d_xq");
    ck(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy d_xf");

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    // 1. Dense Q8_0 (n_in = 512, 2048, 4096; single & pair) across T = 4, 16, 32, 64
    struct DenseShape { int n_in; int n_out; bool pair; const char* tag; };
    const DenseShape dshapes[] = {
        {512,  2048, false, "q8_0_512x2048"},
        {2048, 4096, false, "q8_0_2048x4096"},
        {4096, 2048, false, "q8_0_4096x2048"},
        {2048,  512, true,  "q8_0_pair_2048x512"},
    };
    const int d_ts[] = {4, 16, 32, 64};
    for (const auto& ds : dshapes) {
        const size_t wbytes = (size_t) ds.n_out * (size_t) (ds.n_in / 32) * 34u;
        std::vector<uint8_t> hw1(wbytes), hw2(ds.pair ? wbytes : 1u);
        fill_weights(8, hw1.data(), (size_t) ds.n_out, ds.n_in, rng);
        if (ds.pair) fill_weights(8, hw2.data(), (size_t) ds.n_out, ds.n_in, rng);
        uint8_t *dw1 = nullptr, *dw2 = nullptr;
        float *dy1 = nullptr, *dy2 = nullptr;
        ck(cudaMalloc(&dw1, wbytes), "dw1");
        ck(cudaMemcpy(dw1, hw1.data(), wbytes, cudaMemcpyHostToDevice), "cpy dw1");
        ck(cudaMalloc(&dy1, (size_t) kMaxT * (size_t) ds.n_out * sizeof(float)), "dy1");
        if (ds.pair) {
            ck(cudaMalloc(&dw2, wbytes), "dw2");
            ck(cudaMemcpy(dw2, hw2.data(), wbytes, cudaMemcpyHostToDevice), "cpy dw2");
            ck(cudaMalloc(&dy2, (size_t) kMaxT * (size_t) ds.n_out * sizeof(float)), "dy2");
        }
        for (int T : d_ts) {
            k::native_quantize_q8_1(d_xf, d_xq, ds.n_in, T, s);
            auto run_one = [&]() {
                if (ds.pair) {
                    if (!k::native_mmvq_pair(8, dw1, dw2, d_xq, dy1, dy2, ds.n_in, ds.n_out, T, s)) {
                        k::native_mmvq(8, dw1, d_xq, dy1, ds.n_in, ds.n_out, T, s);
                        k::native_mmvq(8, dw2, d_xq, dy2, ds.n_in, ds.n_out, T, s);
                    }
                } else {
                    k::native_mmvq(8, dw1, d_xq, dy1, ds.n_in, ds.n_out, T, s);
                }
            };
            run_one();
            ck(cudaStreamSynchronize(s), "sync dense warmup");
            const int iters = 20;
            ck(cudaEventRecord(ev0, s), "ev0");
            for (int it = 0; it < iters; ++it) run_one();
            ck(cudaEventRecord(ev1, s), "ev1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            CaseOut co;
            co.name = std::string(ds.tag) + "_T" + std::to_string(T);
            co.ms = (double) ms / iters;
            const size_t n_el = (size_t) T * (size_t) ds.n_out;
            co.vals.resize(ds.pair ? 2 * n_el : n_el);
            ck(cudaMemcpy(co.vals.data(), dy1, n_el * sizeof(float), cudaMemcpyDeviceToHost), "cpy dy1");
            if (ds.pair) ck(cudaMemcpy(co.vals.data() + n_el, dy2, n_el * sizeof(float), cudaMemcpyDeviceToHost), "cpy dy2");
            results.push_back(std::move(co));
        }
        cudaFree(dw1); cudaFree(dy1);
        if (ds.pair) { cudaFree(dw2); cudaFree(dy2); }
    }

    // 2. Packed Q6_K LM Head (2048 -> 4096) across T = 4, 16, 32, 64
    {
        const int n_in = 2048, n_out = 4096;
        const size_t wbytes = (size_t) n_out * (size_t) (n_in / 256) * 210u;
        std::vector<uint8_t> hw(wbytes);
        fill_weights(14, hw.data(), (size_t) n_out, n_in, rng);
        uint8_t* dw = nullptr;
        float* dy = nullptr;
        ck(cudaMalloc(&dw, wbytes), "dw q6k");
        ck(cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice), "cpy dw q6k");
        ck(cudaMalloc(&dy, (size_t) kMaxT * (size_t) n_out * sizeof(float)), "dy q6k");
        k::native_q6_k_pack(dw, n_in, n_out, "test_q6k");
        for (int T : d_ts) {
            k::native_quantize_q8_1(d_xf, d_xq, n_in, T, s);
            k::native_mmvq(14, dw, d_xq, dy, n_in, n_out, T, s);
            ck(cudaStreamSynchronize(s), "sync q6k warmup");
            const int iters = 10;
            ck(cudaEventRecord(ev0, s), "ev0");
            for (int it = 0; it < iters; ++it) k::native_mmvq(14, dw, d_xq, dy, n_in, n_out, T, s);
            ck(cudaEventRecord(ev1, s), "ev1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            CaseOut co;
            co.name = "q6k_packed_2048x4096_T" + std::to_string(T);
            co.ms = (double) ms / iters;
            co.vals.resize((size_t) T * (size_t) n_out);
            ck(cudaMemcpy(co.vals.data(), dy, co.vals.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy dy q6k");
            results.push_back(std::move(co));
        }
        k::native_q6_k_unpack(dw);
        cudaFree(dw); cudaFree(dy);
    }

    // 3. Grouped MoE across ALL 5 GSQ-RCO formats (IQ4_XS, Q4_K, Q3_K, Q2_K, Q2_0) x T = 8, 16, 32, 64
    struct MoePair { int gu; int dn; const char* tag; };
    const MoePair mpairs[] = {
        {23, 23, "moe_IQ4_XS_IQ4_XS"},
        {23, 12, "moe_IQ4_XS_Q4_K"},
        {12, 12, "moe_Q4_K_Q4_K"},
        {11, 23, "moe_Q3_K_IQ4_XS"},
        {10, 12, "moe_Q2_K_Q4_K"},
        {42, 42, "moe_Q2_0_Q2_0"},
    };
    constexpr int n_embd = 2048, n_ff = 512, n_blobs = 16;
    const int m_ts[] = {8, 16, 32, 64};

    const int max_ent = kMaxT * 8;
    const size_t scr_bytes = k::native_expert_scratch_bytes(max_ent, n_ff);
    void* d_scr = nullptr;
    float* d_out = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    ck(cudaMalloc(&d_scr, scr_bytes), "d_scr");
    ck(cudaMalloc(&d_out, (size_t) max_ent * n_embd * sizeof(float)), "d_out");
    ck(cudaMalloc(&d_ptr, (size_t) max_ent * sizeof(unsigned long long)), "d_ptr");
    ck(cudaMalloc(&d_start, (size_t) (max_ent + 1) * sizeof(int32_t)), "d_start");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
    ck(cudaMalloc(&d_dst, (size_t) max_ent * sizeof(int32_t)), "d_dst");
    ck(cudaMalloc(&d_tok, (size_t) max_ent * sizeof(int32_t)), "d_tok");

    for (const auto& mp : mpairs) {
        const size_t gu_row = k::iq_row_bytes(mp.gu, n_embd);
        const size_t d_row  = k::iq_row_bytes(mp.dn, n_ff);
        const size_t up_off = (size_t) n_ff * gu_row;
        const size_t dn_off = up_off * 2;
        const size_t slot   = (dn_off + (size_t) n_embd * d_row + 255u) & ~(size_t) 255u;

        std::vector<uint8_t> hblobs((size_t) n_blobs * slot, 0u);
        for (int b = 0; b < n_blobs; ++b) {
            uint8_t* bp = hblobs.data() + (size_t) b * slot;
            fill_weights(mp.gu, bp, (size_t) n_ff, n_embd, rng);
            fill_weights(mp.gu, bp + up_off, (size_t) n_ff, n_embd, rng);
            fill_weights(mp.dn, bp + dn_off, (size_t) n_embd, n_ff, rng);
        }
        uint8_t* d_blobs = nullptr;
        ck(cudaMalloc(&d_blobs, hblobs.size()), "d_blobs");
        ck(cudaMemcpy(d_blobs, hblobs.data(), hblobs.size(), cudaMemcpyHostToDevice), "cpy d_blobs");

        k::NativeExpertLayout L{};
        L.n_embd = n_embd; L.n_ff = n_ff;
        L.gu_type = mp.gu; L.d_type = mp.dn;
        L.gu_row = gu_row; L.d_row = d_row;
        L.up_off = up_off; L.down_off = dn_off;

        for (int T : m_ts) {
            k::native_quantize_q8_1(d_xf, d_xq, n_embd, T, s);
            std::vector<unsigned long long> hptr;
            std::vector<int32_t> hstart, hdst, htok;
            int ng = 0;
            build_zipf_plan(T, n_blobs, d_blobs, slot, hptr, hstart, hdst, htok, ng);
            const int cap = T * 8;
            ck(cudaMemcpy(d_ptr, hptr.data(), (size_t) cap * sizeof(unsigned long long), cudaMemcpyHostToDevice), "ptr");
            ck(cudaMemcpy(d_start, hstart.data(), (size_t) (cap + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "start");
            ck(cudaMemcpy(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice), "ng");
            ck(cudaMemcpy(d_dst, hdst.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice), "dst");
            ck(cudaMemcpy(d_tok, htok.data(), (size_t) cap * sizeof(int32_t), cudaMemcpyHostToDevice), "tok");
            ck(cudaMemsetAsync(d_out, 0, (size_t) cap * n_embd * sizeof(float), s), "zero out");

            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, ng, cap, d_xq, d_scr, d_out, s);
            ck(cudaStreamSynchronize(s), "sync moe warmup");

            const int iters = 15;
            ck(cudaEventRecord(ev0, s), "ev0");
            for (int it = 0; it < iters; ++it) {
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, ng, cap, d_xq, d_scr, d_out, s);
            }
            ck(cudaEventRecord(ev1, s), "ev1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");

            CaseOut co;
            co.name = std::string(mp.tag) + "_T" + std::to_string(T);
            co.ms = (double) ms / iters;
            co.vals.resize((size_t) cap * n_embd);
            ck(cudaMemcpy(co.vals.data(), d_out, co.vals.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy moe out");
            results.push_back(std::move(co));
        }
        cudaFree(d_blobs);
    }

    cudaFree(d_scr); cudaFree(d_out); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_xf); cudaFree(d_xq);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return results;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s --dump <file> | --check <file>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string path = argv[2];
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("hip_kqp_wmma_exact_test: no GPU (skipped)\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    auto res = run_all(s);
    cudaStreamDestroy(s);

    if (mode == "--dump") {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::perror("fopen dump"); return 1; }
        uint32_t n = (uint32_t) res.size();
        std::fwrite(&n, sizeof(n), 1, f);
        for (const auto& r : res) {
            uint32_t nlen = (uint32_t) r.name.size();
            uint64_t vlen = (uint64_t) r.vals.size();
            std::fwrite(&nlen, sizeof(nlen), 1, f);
            std::fwrite(r.name.data(), 1, nlen, f);
            std::fwrite(&r.ms, sizeof(r.ms), 1, f);
            std::fwrite(&vlen, sizeof(vlen), 1, f);
            std::fwrite(r.vals.data(), sizeof(float), vlen, f);
            std::printf("[REF]   %-30s  %7.3f ms  (%zu floats)\n", r.name.c_str(), r.ms, r.vals.size());
        }
        std::fclose(f);
        return 0;
    }

    if (mode == "--check") {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::perror("fopen check"); return 1; }
        uint32_t n = 0;
        if (std::fread(&n, sizeof(n), 1, f) != 1 || n != res.size()) {
            std::fprintf(stderr, "case count mismatch: ref=%u cur=%zu\n", n, res.size());
            return 1;
        }
        int fails = 0;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t nlen = 0; uint64_t vlen = 0; double ref_ms = 0.0;
            if (std::fread(&nlen, sizeof(nlen), 1, f) != 1) return 1;
            std::string rname(nlen, '\0');
            if (std::fread(rname.data(), 1, nlen, f) != nlen) return 1;
            if (std::fread(&ref_ms, sizeof(ref_ms), 1, f) != 1) return 1;
            if (std::fread(&vlen, sizeof(vlen), 1, f) != 1 || vlen != res[i].vals.size()) return 1;
            std::vector<float> rvals(vlen);
            if (std::fread(rvals.data(), sizeof(float), vlen, f) != vlen) return 1;

            uint32_t max_ulp = 0;
            double max_abs = 0.0;
            size_t bad_cnt = 0;
            size_t first_bad = 0;
            for (size_t k_i = 0; k_i < vlen; ++k_i) {
                const uint32_t u = float_ulp_diff(rvals[k_i], res[i].vals[k_i]);
                if (u > 0) {
                    if (bad_cnt == 0) first_bad = k_i;
                    ++bad_cnt;
                    if (u > max_ulp) max_ulp = u;
                    const double ad = std::fabs((double) rvals[k_i] - (double) res[i].vals[k_i]);
                    if (ad > max_abs) max_abs = ad;
                }
            }
            const double sp = res[i].ms > 0.0 ? ref_ms / res[i].ms : 0.0;
            std::printf("[CHECK] %-30s  ref=%6.3f ms -> on=%6.3f ms (%5.2fx)  max_ulp=%u  bad=%zu/%llu  %s\n",
                        res[i].name.c_str(), ref_ms, res[i].ms, sp, max_ulp, bad_cnt, (unsigned long long) vlen,
                        bad_cnt == 0 ? "PASS_0ULP" : "FAIL");
            if (bad_cnt > 0) {
                std::printf("        first mismatch idx=%zu: ref=%.8g (0x%08x) vs on=%.8g (0x%08x) max_abs=%.3e\n",
                            first_bad, rvals[first_bad],
                            [&]{ uint32_t u; std::memcpy(&u, &rvals[first_bad], 4); return u; }(),
                            res[i].vals[first_bad],
                            [&]{ uint32_t u; std::memcpy(&u, &res[i].vals[first_bad], 4); return u; }(),
                            max_abs);
                ++fails;
            }
        }
        std::fclose(f);
        std::printf("hip_kqp_wmma_exact_test: %s (%d failures)\n", fails == 0 ? "ALL 0-ULP PASS" : "FAILED", fails);
        return fails == 0 ? 0 : 1;
    }
    return 2;
}
