// tests/cuda/moe_w64_tc_test.cpp - Parity, graph determinism & 40L DRAM-cold benchmark for
// Spec K7-2 (STRATA_MOE_W64_TC): Blackwell sm_120 O(1) tile-split Swap-AB INT8 TC K-quant MoE (T=16..64).
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/emulate.hpp"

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
        std::fprintf(stderr, "moe_w64_tc_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

void set_env(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

uint16_t rand_fp16_scale(std::mt19937& rng, bool allow_neg) {
    const uint16_t sign = allow_neg ? (uint16_t) ((rng() & 1u) << 15) : 0u;
    const uint16_t exp = (uint16_t) ((7u + (rng() % 4u)) << 10);   // ~[2^-8, 2^-4)
    const uint16_t mant = (uint16_t) (rng() & 0x3ffu);
    return (uint16_t) (sign | exp | mant);
}

void fill_kquant_blob(int ty, uint8_t* dst, size_t n_rows, int n_in, std::mt19937& rng) {
    const size_t n_sb = n_rows * (size_t) (n_in / 256);
    if (ty == 10) {   // Q2_K: 84 B (uint8 scales[16], uint8 qs[64], half d at 80, half dmin at 82)
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 84u;
            for (int i = 0; i < 80; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            // Guarantee distinct halves (s0 != s1, m0 != m1) on block 0
            if (b == 0) {
                for (int i = 0; i < 16; ++i) p[i] = (uint8_t) (((i & 1) ? 0xE3u : 0x5Au));
            }
            const uint16_t d = rand_fp16_scale(rng, false);
            const uint16_t dm = rand_fp16_scale(rng, false);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        }
    } else if (ty == 11) {   // Q3_K: 110 B (uint8 hmask[32], uint8 qs[64], uint8 scales[12], half d at 108)
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 110u;
            for (int i = 0; i < 108; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            // Force extreme Q3_K (-32)*(-4) = +128 pair on block 0!
            if (b == 0) {
                std::memset(p, 0, 96);         // hmask=0, qs=0 -> q = -4
                std::memset(p + 96, 0, 12);    // raw scale=0 -> s = -32
            }
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 108, &d, 2);
        }
    } else if (ty == 12) {   // Q4_K: 144 B (half d, half dmin, uint8 scales[12], uint8 qs[128])
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 144u;
            const uint16_t d = rand_fp16_scale(rng, false);
            const uint16_t dm = rand_fp16_scale(rng, false);
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 144; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    } else if (ty == 13) {   // Q5_K: 176 B (half d, half dmin, uint8 scales[12], uint8 qh[32], uint8 qs[128])
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 176u;
            const uint16_t d = rand_fp16_scale(rng, false);
            const uint16_t dm = rand_fp16_scale(rng, false);
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 176; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    } else if (ty == 14) {   // Q6_K: 210 B (uint8 ql[128], uint8 qh[64], int8 scales[16], half d)
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 210u;
            for (int i = 0; i < 192; ++i) p[i] = (uint8_t) (rng() & 0xffu);
            for (int i = 192; i < 208; ++i) p[i] = (uint8_t) (int8_t) ((int) (rng() % 63u) - 31);
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 208, &d, 2);
        }
    } else if (ty == 23) {   // IQ4_XS: 136 B (half d at 0, uint16 scales_h at 2, uint8 scales_l[4] at 4, uint8 qs[128] at 8)
        for (size_t b = 0; b < n_sb; ++b) {
            uint8_t* p = dst + b * 136u;
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 0, &d, 2);
            for (int i = 2; i < 136; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    } else if (ty == 42) {   // Q2_0: 18 B per 64 weights (half d at 0, uint8 qs[16] at 2)
        const size_t n_q2 = n_rows * (size_t) (n_in / 64);
        for (size_t b = 0; b < n_q2; ++b) {
            uint8_t* p = dst + b * 18u;
            const uint16_t d = rand_fp16_scale(rng, true);
            std::memcpy(p + 0, &d, 2);
            for (int i = 2; i < 18; ++i) p[i] = (uint8_t) (rng() & 0xffu);
        }
    }
}

// Build a realistic Zipf routing plan covering hot (>16 -> multi-tile split!), warm (9..16 -> has_nt1),
// and cold (1..8 -> 1-MMA shortcut) experts totaling `T * 8` entries.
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
    if (T >= 128) {
        const int hot[] = {43, 35, 31, 27, 24, 21, 19, 17, 16, 15, 13, 12, 11, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4, 4};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (T >= 64) {
        const int hot[] = {27, 21, 18, 16, 15, 13, 12, 11, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 4};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else if (T >= 32) {
        const int hot[] = {19, 14, 11, 9, 8, 6, 5, 4, 4, 3, 3};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    } else {
        const int hot[] = {13, 9, 7, 5, 4, 3, 3, 2, 2};
        for (int c : hot) { if (rem >= c) { counts.push_back(c); rem -= c; } }
    }
    while (rem > 0) {
        const int c = (rem >= 3 && (counts.size() % 3 == 0)) ? 3 : ((rem >= 2 && (counts.size() & 1)) ? 2 : 1);
        counts.push_back(c);
        rem -= c;
    }

    ng_out = (int) counts.size();
    int cur = 0;
    for (int g = 0; g < ng_out; ++g) {
        hptr[(size_t) g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
        hstart[(size_t) g] = cur;
        for (int j = 0; j < counts[(size_t) g]; ++j) {
            // Permute dst indices to exercise scatter write
            hdst[(size_t) cur] = (cur * 7 + 3) % cap;
            htok[(size_t) cur] = (cur + j * 3) % T;
            ++cur;
        }
    }
    // Guarantee bijective dst indices
    for (int i = 0; i < cap; ++i) hdst[(size_t) i] = (i * 5 + 1) % cap;
    for (int g = ng_out; g <= cap; ++g) hstart[(size_t) g] = cur;
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_Q4_OPT) || (STRATA_VERIFY_MAX_T <= 8) || defined(__HIPCC__)
    (void) argc; (void) argv;
    std::printf("moe_w64_tc_test: requires CUDA q4_lite W64 build (skipped)\n");
    return 77;
#else
    set_env("STRATA_EXP_MODE", "8");
    int dev = 0;
    int maj = 0, mnr = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        strata::cc_major_of(maj) < 8) {
        std::printf("moe_w64_tc_test: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }

    const bool bench = (argc > 1 && std::string(argv[1]) == "--bench");
    const bool exact_only = (argc > 1 && std::string(argv[1]) == "--exact-0ulp");
    (void) exact_only;
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    const int n_embd = 2048, n_ff = 512;
    const int max_T = 128, max_cap = max_T * 8;
    std::mt19937 rng(7264u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> hx((size_t) max_T * n_embd);
    for (float& v : hx) v = dist(rng);
    float* d_xf = nullptr;
    void* d_xq = nullptr;
    ck(cudaMalloc(&d_xf, hx.size() * 4), "xf");
    ck(cudaMalloc(&d_xq, (size_t) max_T * (n_embd / 32) * 36u), "xq");
    ck(cudaMemcpy(d_xf, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "xcp");
    k::quantize_q8_1_rows(d_xf, max_T, n_embd, d_xq, s);
    ck(cudaStreamSynchronize(s), "qsync");

    const size_t scr_b = k::native_expert_scratch_bytes(max_cap, n_ff);
    void* d_scr = nullptr;
    float *d_out0 = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
    ck(cudaMalloc(&d_scr, scr_b), "scr");
    ck(cudaMalloc(&d_out0, (size_t) max_cap * n_embd * 4), "o0");
    ck(cudaMalloc(&d_out1, (size_t) max_cap * n_embd * 4), "o1");
    ck(cudaMalloc(&d_out2, (size_t) max_cap * n_embd * 4), "o2");

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    ck(cudaMalloc(&d_ptr, (size_t) max_cap * 8), "ptr");
    ck(cudaMalloc(&d_start, (size_t) (max_cap + 1) * 4), "start");
    ck(cudaMalloc(&d_ng, 4), "ng");
    ck(cudaMalloc(&d_dst, (size_t) max_cap * 4), "dst");
    ck(cudaMalloc(&d_tok, (size_t) max_cap * 4), "tok");

    const std::pair<int, int> pairs[] = {
        {12, 13},
#ifdef STRATA_Q6K_EXPERTS
        {12, 14}, {13, 14}, {14, 14},
#endif
        {12, 12}, {13, 13},
    };

    double tot40_base = 0.0, tot40_m1 = 0.0, tot40_m2 = 0.0;

    for (auto [tg, td] : pairs) {
        const k::NativeExpertLayout L = k::native_expert_layout(tg, td, n_embd, n_ff);
        const size_t slot = (L.bytes + 255u) & ~(size_t) 255u;
        // Allocate enough distinct expert blobs (~260 MB when --bench so T=64 misses 96 MB L2!)
        const int n_blobs = bench ? std::max(32, std::min(160, (int) ((size_t(280u) * 1024u * 1024u) / slot))) : 24;
        uint8_t* d_blobs = nullptr;
        ck(cudaMalloc(&d_blobs, (size_t) n_blobs * slot), "blobs");
        std::vector<uint8_t> hb(L.bytes, 0);
        for (int b = 0; b < std::min(n_blobs, 16); ++b) {
            fill_kquant_blob(tg, hb.data(), (size_t) n_ff, n_embd, rng);
            fill_kquant_blob(tg, hb.data() + L.up_off, (size_t) n_ff, n_embd, rng);
            fill_kquant_blob(td, hb.data() + L.down_off, (size_t) n_embd, n_ff, rng);
            ck(cudaMemcpy(d_blobs + (size_t) b * slot, hb.data(), L.bytes, cudaMemcpyHostToDevice), "bcp");
        }
        for (int b = 16; b < n_blobs; ++b) {
            ck(cudaMemcpy(d_blobs + (size_t) b * slot, d_blobs + (size_t) (b % 16) * slot, L.bytes, cudaMemcpyDeviceToDevice), "bd2d");
        }
        ck(cudaStreamSynchronize(s), "bsync");

        for (int T : {32, 48, 64}) {
            const int cap = T * 8;
            std::vector<unsigned long long> hptr;
            std::vector<int32_t> hstart, hdst, htok;
            int ng = 0;
            build_zipf_plan(T, n_blobs, d_blobs, slot, hptr, hstart, hdst, htok, ng);
            ck(cudaMemcpy(d_ptr, hptr.data(), (size_t) cap * 8, cudaMemcpyHostToDevice), "up");
            ck(cudaMemcpy(d_start, hstart.data(), (size_t) (cap + 1) * 4, cudaMemcpyHostToDevice), "us");
            ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "ung");
            ck(cudaMemcpy(d_dst, hdst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "ud");
            ck(cudaMemcpy(d_tok, htok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "ut");

            const size_t n_el = (size_t) cap * (size_t) n_embd;
            ck(cudaMemsetAsync(d_out0, 0, n_el * 4, s), "z0");
            k::native_expert_set_mode(8, 0);
            set_env("STRATA_MOE_W64_TC", "0");
            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out0, s, 0);
            ck(cudaStreamSynchronize(s), "sync0");
            std::vector<float> o0(n_el), o1(n_el), o2(n_el);
            ck(cudaMemcpy(o0.data(), d_out0, n_el * 4, cudaMemcpyDeviceToHost), "r0");

            for (const char* mode_s : {"1", "5"}) {
                ck(cudaMemsetAsync(d_out1, 0, n_el * 4, s), "z1");
                ck(cudaMemsetAsync(d_out2, 0, n_el * 4, s), "z2");
                k::native_expert_set_mode(-1, 0);
                set_env("STRATA_MOE_W64_TC", mode_s);
                // Verify inside CUDA Graph + 5 replays + eager determinism
                cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "cap0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out1, s, 0);
                ck(cudaStreamEndCapture(s, &gr), "cap1");
                ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "inst");
                ck(cudaGraphDestroy(gr), "gdes");
                for (int r = 0; r < 5; ++r) ck(cudaGraphLaunch(ge, s), "gl");
                ck(cudaStreamSynchronize(s), "sync1");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out2, s, 0);
                ck(cudaStreamSynchronize(s), "sync2");
                ck(cudaGraphExecDestroy(ge), "ged");

                ck(cudaMemcpy(o1.data(), d_out1, n_el * 4, cudaMemcpyDeviceToHost), "r1");
                ck(cudaMemcpy(o2.data(), d_out2, n_el * 4, cudaMemcpyDeviceToHost), "r2");

                const bool det = (std::memcmp(o1.data(), o2.data(), n_el * 4) == 0);
                double sum_sq_d = 0.0, sum_sq_r = 0.0;
                float max_abs = 0.0f;
                int n_nan = 0;
                for (size_t i = 0; i < n_el; ++i) {
                    if (!std::isfinite(o1[i])) ++n_nan;
                    const double d = (double) o1[i] - (double) o0[i];
                    max_abs = std::max(max_abs, (float) std::fabs(d));
                    sum_sq_d += d * d;
                    sum_sq_r += (double) o0[i] * (double) o0[i];
                }
                const double rel_rms = std::sqrt(sum_sq_d / std::max(sum_sq_r, 1e-12));
                if (!det || n_nan > 0 || rel_rms > 2e-3) {
                    std::fprintf(stderr, "FAIL w64_tc m=%s (%d,%d) T=%d ng=%d det=%d nan=%d max_abs=%.3e rel_rms=%.3e\n",
                                 mode_s, tg, td, T, ng, (int) det, n_nan, max_abs, rel_rms);
                    return 1;
                }
                std::printf("  PASS w64_tc m=%s (%2d,%2d) T=%2d ng=%3d det=1 max_abs=%.2e rel_rms=%.2e\n",
                            mode_s, tg, td, T, ng, max_abs, rel_rms);
            }

            if (bench && T == 64 && ((tg == 12 && td == 13) || (tg == 12 && td == 14) || (tg == 13 && td == 14))) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                auto run_b = [&](const char* m) {
                    k::native_expert_set_mode(m[0] == '0' ? 8 : -1, 0);
                    set_env("STRATA_MOE_W64_TC", m);
                    cudaGraph_t bg = nullptr; cudaGraphExec_t bge = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "bc0");
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamEndCapture(s, &bg), "bc1");
                    ck(cudaGraphInstantiate(&bge, bg, nullptr, nullptr, 0), "bi");
                    ck(cudaGraphDestroy(bg), "bd");
                    for (int w = 0; w < 5; ++w) ck(cudaGraphLaunch(bge, s), "bw");
                    ck(cudaStreamSynchronize(s), "bws");
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 30; ++it) ck(cudaGraphLaunch(bge, s), "bit");
                    cudaEventRecord(e1, s);
                    ck(cudaEventSynchronize(e1), "bes");
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    ck(cudaGraphExecDestroy(bge), "bgd");
                    return (double) ms / 30.0;
                };
                const double ms0 = run_b("0");
                const double ms1 = run_b("1");
                const double ms5 = run_b("5");
                const double ms7 = run_b("7");
                const int weight_layers = (tg == 12 && td == 14) ? 8 : 16;
                tot40_base += ms0 * weight_layers;
                tot40_m1 += ms1 * weight_layers;
                tot40_m2 += ms5 * weight_layers;
                std::printf("  BENCH (%2d,%2d) T=64 (%3d blobs, %3d ng): base=%.3f  m1(allTC)=%.3f (%+.1f%%)  m5(def_hot8)=%.3f (%+.1f%%)  m7(hot8_hybQ6)=%.3f (%+.1f%%) ms/L\n",
                            tg, td, n_blobs, ng, ms0, ms1, 100.0 * (ms1 - ms0) / ms0, ms5, 100.0 * (ms5 - ms0) / ms0, ms7, 100.0 * (ms7 - ms0) / ms0);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
        }
        // Exact Hot/Cold boundary test (cnt in {64,33,32,17,16,9,8,7,4,2,1}) + pure-cold (all cnt==2, total_ntiles==0)
        if (tg == 12 && td == 14) {
            const int b_cnts[] = {64, 33, 32, 17, 16, 9, 8, 7, 4, 2, 1, 8, 9, 17, 16, 8, 1, 1, 1, 1};
            for (int case_id = 0; case_id < 2; ++case_id) {
                std::vector<int32_t> hst(1, 0), htok, hdst;
                std::vector<unsigned long long> hpt;
                if (case_id == 0) {
                    int pos = 0;
                    for (int g = 0; g < (int) (sizeof(b_cnts) / sizeof(b_cnts[0])); ++g) {
                        hpt.push_back((unsigned long long) ((uint8_t*) d_blobs + (size_t) (g % n_blobs) * (size_t) slot));
                        for (int j = 0; j < b_cnts[g]; ++j) {
                            htok.push_back((pos + j) % 64);
                            hdst.push_back(pos + j);
                        }
                        pos += b_cnts[g];
                        hst.push_back(pos);
                    }
                } else {
                    // Pure-cold: 256 groups x 2 tokens = 512 entries, ZERO hot experts (total_ntiles == 0)!
                    for (int g = 0; g < 256; ++g) {
                        hpt.push_back((unsigned long long) ((uint8_t*) d_blobs + (size_t) (g % n_blobs) * (size_t) slot));
                        htok.push_back((2 * g) % 64); hdst.push_back(2 * g);
                        htok.push_back((2 * g + 1) % 64); hdst.push_back(2 * g + 1);
                        hst.push_back(2 * (g + 1));
                    }
                }
                const int32_t bng = (int32_t) hpt.size();
                const int64_t bcap = 512;
                const size_t nel = (size_t) hst.back() * (size_t) n_embd;
                ck(cudaMemcpy(d_ptr, hpt.data(), (size_t) bng * sizeof(unsigned long long), cudaMemcpyHostToDevice), "bptr");
                ck(cudaMemcpy(d_start, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "bst");
                ck(cudaMemcpy(d_ng, &bng, 4, cudaMemcpyHostToDevice), "bng");
                ck(cudaMemcpy(d_tok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice), "btok");
                ck(cudaMemcpy(d_dst, hdst.data(), hdst.size() * 4, cudaMemcpyHostToDevice), "bdst");
                ck(cudaMemsetAsync(d_out0, 0, bcap * (size_t) n_embd * 4, s), "bz0");
                ck(cudaMemsetAsync(d_out1, 0, bcap * (size_t) n_embd * 4, s), "bz1");
                k::native_expert_set_mode(8, 0);
                set_env("STRATA_MOE_W64_TC", "0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, bcap, bcap, d_xq, d_scr, d_out0, s, 0);
                ck(cudaStreamSynchronize(s), "bsync0");
                std::vector<float> bo0(nel), bo1(nel);
                ck(cudaMemcpy(bo0.data(), d_out0, nel * 4, cudaMemcpyDeviceToHost), "br0");
                for (const char* bm : {"1", "5"}) {
                    ck(cudaMemsetAsync(d_out1, 0, bcap * (size_t) n_embd * 4, s), "bz1");
                    k::native_expert_set_mode(-1, 0);
                    set_env("STRATA_MOE_W64_TC", bm);
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, bcap, bcap, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamSynchronize(s), "bsync");
                    ck(cudaMemcpy(bo1.data(), d_out1, nel * 4, cudaMemcpyDeviceToHost), "br1");
                    double sd = 0.0, sr = 0.0; float ma = 0.0f;
                    for (size_t i = 0; i < nel; ++i) {
                        const double d = (double) bo1[i] - (double) bo0[i];
                        ma = std::max(ma, (float) std::fabs(d));
                        sd += d * d; sr += (double) bo0[i] * (double) bo0[i];
                    }
                    const double rel = std::sqrt(sd / std::max(sr, 1e-12));
                    // Compact cold grid (mode=5) must be 0-ULP bitwise identical on pure-cold (ntiles=0, 256 cold groups!)
                    const bool exact_cold = (case_id == 1 && bm[0] == '5') ? (std::memcmp(bo0.data(), bo1.data(), nel * 4) == 0) : true;
                    if (!exact_cold || rel > 2e-3) {
                        std::fprintf(stderr, "FAIL hot/cold m=%s boundary case=%d exact_cold=%d rel=%.3e\n", bm, case_id, (int) exact_cold, rel);
                        return 1;
                    }
                    std::printf("  PASS hot/cold m=%s %s (12,14): exact_cold=%d max_abs=%.2e rel_rms=%.2e\n",
                                bm, case_id == 0 ? "boundary(cnt=1..64)" : "pure-cold(256grps)", (int) exact_cold, ma, rel);
                }
            }
        }
        // Edge case: ng == 0 (empty call must not crash or corrupt)
        {
            const int32_t zng = 0;
            ck(cudaMemcpy(d_ng, &zng, 4, cudaMemcpyHostToDevice), "zng");
            k::native_expert_set_mode(-1, 0);
            set_env("STRATA_MOE_W64_TC", "1");
            k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 256, 256, d_xq, d_scr, d_out1, s, 0);
            ck(cudaStreamSynchronize(s), "zng sync");
        }
        cudaFree(d_blobs);
    }

    if (bench && tot40_base > 0.0) {
        std::printf("  WEIGHTED 40L UD-Q4_K_XL T=64: base=%.2f ms  m1(allTC)=%.2f ms (%+.1f%%, %+.2f ms)  m5(def_hot8)=%.2f ms (%+.1f%%, %+.2f ms)\n",
                    tot40_base, tot40_m1, 100.0 * (tot40_m1 - tot40_base) / tot40_base, tot40_m1 - tot40_base,
                    tot40_m2, 100.0 * (tot40_m2 - tot40_base) / tot40_base, tot40_m2 - tot40_base);
    }

    // ---- Phase 2C + GSQ-RCO 18-pair Multiplicity-Bucketed MoE (mode=8) & All-TC (mode=9) verification ----
    {
        const std::pair<int, int> gsq_pairs[] = {
            {10, 10}, {10, 11}, {10, 23},
            {11, 10}, {11, 11}, {11, 12}, {11, 23}, {11, 42},
            {12, 12}, {12, 23},
            {13, 10},
            {23, 11}, {23, 12}, {23, 23},
            {42, 10}, {42, 11}, {42, 12}, {42, 42},
        };
        std::printf("--- GSQ-RCO 18-pair + Phase 2C Descriptor Safety (T=8..64, 256x2 @ min_cnt=2, NaN-poisoned) ---\n");
        for (auto [tg, td] : gsq_pairs) {
            const k::NativeExpertLayout L = k::native_expert_layout(tg, td, n_embd, n_ff);
            const size_t slot = (L.bytes + 255u) & ~(size_t) 255u;
            const int n_blobs = (bench && (tg == 23 || tg == 11 || tg == 10 || tg == 42))
                                    ? std::max(32, std::min(224, (int) ((size_t(280u) * 1024u * 1024u) / slot)))
                                    : 16;
            uint8_t* d_blobs = nullptr;
            ck(cudaMalloc(&d_blobs, (size_t) n_blobs * slot), "gsq_blobs");
            std::vector<uint8_t> hb(L.bytes, 0);
            for (int b = 0; b < std::min(n_blobs, 16); ++b) {
                fill_kquant_blob(tg, hb.data(), (size_t) n_ff, n_embd, rng);
                fill_kquant_blob(tg, hb.data() + L.up_off, (size_t) n_ff, n_embd, rng);
                fill_kquant_blob(td, hb.data() + L.down_off, (size_t) n_embd, n_ff, rng);
                ck(cudaMemcpy(d_blobs + (size_t) b * slot, hb.data(), L.bytes, cudaMemcpyHostToDevice), "gsq_bcp");
            }
            for (int b = 16; b < n_blobs; ++b) {
                ck(cudaMemcpy(d_blobs + (size_t) b * slot, d_blobs + (size_t) (b % 16) * slot, L.bytes, cudaMemcpyDeviceToDevice), "gsq_bd2d");
            }
            ck(cudaStreamSynchronize(s), "gsq_bsync");

            for (int T : {8, 16, 64}) {
                const int cap = T * 8;
                std::vector<unsigned long long> hptr;
                std::vector<int32_t> hstart, hdst, htok;
                int ng = 0;
                build_zipf_plan(T, n_blobs, d_blobs, slot, hptr, hstart, hdst, htok, ng);
                ck(cudaMemcpy(d_ptr, hptr.data(), (size_t) cap * 8, cudaMemcpyHostToDevice), "gup");
                ck(cudaMemcpy(d_start, hstart.data(), (size_t) (cap + 1) * 4, cudaMemcpyHostToDevice), "gus");
                ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "gung");
                ck(cudaMemcpy(d_dst, hdst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "gud");
                ck(cudaMemcpy(d_tok, htok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "gut");

                const size_t n_el = (size_t) cap * (size_t) n_embd;
                ck(cudaMemsetAsync(d_out0, 0x7f, n_el * 4, s), "gpoison0");   // NaN poison
                k::native_expert_set_mode(8, 0);
                set_env("STRATA_MOE_W64_TC", "0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out0, s, 0);
                ck(cudaStreamSynchronize(s), "gsync0");
                std::vector<float> o0(n_el), o1(n_el);
                ck(cudaMemcpy(o0.data(), d_out0, n_el * 4, cudaMemcpyDeviceToHost), "gr0");

                for (const char* ms : {"8", "9"}) {
                    ck(cudaMemsetAsync(d_out1, 0x7f, n_el * 4, s), "gpoison1");   // NaN poison: catches any skipped/dropped route!
                    k::native_expert_set_mode(-1, 0);
                    set_env("STRATA_MOE_W64_TC", ms);
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamSynchronize(s), "gsync1");
                    ck(cudaMemcpy(o1.data(), d_out1, n_el * 4, cudaMemcpyDeviceToHost), "gr1");
                    double sd = 0.0, sr = 0.0; float ma = 0.0f; int n_nan = 0;
                    for (size_t i = 0; i < n_el; ++i) {
                        if (!std::isfinite(o1[i])) ++n_nan;
                        const double d = (double) o1[i] - (double) o0[i];
                        ma = std::max(ma, (float) std::fabs(d));
                        sd += d * d; sr += (double) o0[i] * (double) o0[i];
                    }
                    const double rel = std::sqrt(sd / std::max(sr, 1e-12));
                    if (n_nan > 0 || rel > 2e-3) {
                        std::fprintf(stderr, "FAIL gsq m=%s (%d,%d) T=%d ng=%d nan=%d max_abs=%.3e rel_rms=%.3e\n",
                                     ms, tg, td, T, ng, n_nan, ma, rel);
                        return 1;
                    }
                }
            }

            // Phase 2C critical safety stress test: 256 groups of cnt=2 (512 entries) with min_cnt=2 (emits 256 tile descriptors!)
            // plus NaN-poisoned destination buffer verifying every single route is written cleanly.
            if ((tg == 23 && td == 23) || (tg == 10 && td == 11) || (tg == 11 && td == 23) || (tg == 42 && td == 10)) {
                std::vector<unsigned long long> hpt(256);
                std::vector<int32_t> hst(257), htok(512), hdst(512);
                hst[0] = 0;
                for (int g = 0; g < 256; ++g) {
                    hpt[g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
                    htok[2 * g + 0] = (2 * g + 0) % 64;
                    htok[2 * g + 1] = (2 * g + 1) % 64;
                    hdst[2 * g + 0] = (2 * g * 5 + 1) % 512;
                    hdst[2 * g + 1] = ((2 * g + 1) * 5 + 1) % 512;
                    hst[g + 1] = 2 * (g + 1);
                }
                const int32_t ng256 = 256;
                const size_t nel = 512u * (size_t) n_embd;
                ck(cudaMemcpy(d_ptr, hpt.data(), 256 * 8, cudaMemcpyHostToDevice), "p2c_p");
                ck(cudaMemcpy(d_start, hst.data(), 257 * 4, cudaMemcpyHostToDevice), "p2c_s");
                ck(cudaMemcpy(d_ng, &ng256, 4, cudaMemcpyHostToDevice), "p2c_n");
                ck(cudaMemcpy(d_tok, htok.data(), 512 * 4, cudaMemcpyHostToDevice), "p2c_t");
                ck(cudaMemcpy(d_dst, hdst.data(), 512 * 4, cudaMemcpyHostToDevice), "p2c_d");

                ck(cudaMemsetAsync(d_out0, 0x7f, nel * 4, s), "p2c_z0");
                k::native_expert_set_mode(8, 0);
                set_env("STRATA_MOE_W64_TC", "0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 512, 512, d_xq, d_scr, d_out0, s, 0);
                ck(cudaStreamSynchronize(s), "p2c_sync0");
                std::vector<float> o0(nel), o1(nel);
                ck(cudaMemcpy(o0.data(), d_out0, nel * 4, cudaMemcpyDeviceToHost), "p2c_r0");

                // Test min_cnt=2 (256 descriptors!) AND min_cnt=5 (256 compact cold groups!)
                for (const char* tc_min : {"2", "5"}) {
                    ck(cudaMemsetAsync(d_out1, 0x7f, nel * 4, s), "p2c_z1");
                    k::native_expert_set_mode(-1, 0);
                    set_env("STRATA_MOE_W64_TC", "8");
                    set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", tc_min);
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 512, 512, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamSynchronize(s), "p2c_sync1");
                    ck(cudaMemcpy(o1.data(), d_out1, nel * 4, cudaMemcpyDeviceToHost), "p2c_r1");
                    double sd = 0.0, sr = 0.0; int n_nan = 0;
                    for (size_t i = 0; i < nel; ++i) {
                        if (!std::isfinite(o1[i])) ++n_nan;
                        const double d = (double) o1[i] - (double) o0[i];
                        sd += d * d; sr += (double) o0[i] * (double) o0[i];
                    }
                    const double rel = std::sqrt(sd / std::max(sr, 1e-12));
                    if (n_nan > 0 || rel > 2e-3) {
                        std::fprintf(stderr, "FAIL Phase2C 256x2 (%d,%d) tc_min=%s nan=%d rel=%.3e\n", tg, td, tc_min, n_nan, rel);
                        return 1;
                    }
                    std::printf("  PASS Phase2C 256x2 (%2d,%2d) tc_min=%s: nan=0 rel_rms=%.2e\n", tg, td, tc_min, rel);
                }
                set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
            }

            // Realistic independent-chat T=64 (U=222 groups: 69x1, 69x2, 46x3, 21x4, 17x5..8) benchmark!
            if (bench && ((tg == 23 && td == 23) || (tg == 23 && td == 12) || (tg == 11 && td == 23) ||
                          (tg == 11 && td == 11) || (tg == 10 && td == 10) || (tg == 42 && td == 10))) {
                std::vector<int> ucnts;
                for (int i = 0; i < 69; ++i) ucnts.push_back(1);
                for (int i = 0; i < 69; ++i) ucnts.push_back(2);
                for (int i = 0; i < 46; ++i) ucnts.push_back(3);
                for (int i = 0; i < 21; ++i) ucnts.push_back(4);
                for (int i = 0; i < 10; ++i) ucnts.push_back(5);
                for (int i = 0; i < 5; ++i) ucnts.push_back(6);
                for (int i = 0; i < 2; ++i) ucnts.push_back(7);
                // total = 69 + 138 + 138 + 84 + 50 + 30 + 14 = 523 -> trim to 512
                int sum_c = 0; for (int c : ucnts) sum_c += c;
                while (sum_c > 512) { ucnts.front()--; sum_c--; if (ucnts.front() == 0) ucnts.erase(ucnts.begin()); }
                const int32_t ung = (int32_t) ucnts.size();
                std::vector<unsigned long long> hpt(ung);
                std::vector<int32_t> hst(ung + 1, 0), htok(512), hdst(512);
                int cur = 0;
                for (int g = 0; g < ung; ++g) {
                    hpt[g] = (unsigned long long) (d_blobs + (size_t) (g % n_blobs) * slot);
                    hst[g] = cur;
                    for (int j = 0; j < ucnts[g]; ++j) {
                        htok[cur] = (cur + j * 3) % 64;
                        hdst[cur] = (cur * 5 + 1) % 512;
                        ++cur;
                    }
                }
                hst[ung] = cur;
                ck(cudaMemcpy(d_ptr, hpt.data(), (size_t) ung * 8, cudaMemcpyHostToDevice), "ubp");
                ck(cudaMemcpy(d_start, hst.data(), (size_t) (ung + 1) * 4, cudaMemcpyHostToDevice), "ubs");
                ck(cudaMemcpy(d_ng, &ung, 4, cudaMemcpyHostToDevice), "ubn");
                ck(cudaMemcpy(d_tok, htok.data(), 512 * 4, cudaMemcpyHostToDevice), "ubt");
                ck(cudaMemcpy(d_dst, hdst.data(), 512 * 4, cudaMemcpyHostToDevice), "ubd");

                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                auto run_u = [&](const char* m, const char* tc_min) {
                    k::native_expert_set_mode(m[0] == '0' ? 8 : -1, 0);
                    set_env("STRATA_MOE_W64_TC", m);
                    set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", tc_min);
                    cudaGraph_t bg = nullptr; cudaGraphExec_t bge = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "ubc0");
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 512, 512, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamEndCapture(s, &bg), "ubc1");
                    ck(cudaGraphInstantiate(&bge, bg, nullptr, nullptr, 0), "ubi");
                    ck(cudaGraphDestroy(bg), "ubd");
                    for (int w = 0; w < 5; ++w) ck(cudaGraphLaunch(bge, s), "ubw");
                    ck(cudaStreamSynchronize(s), "ubws");
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 30; ++it) ck(cudaGraphLaunch(bge, s), "ubit");
                    cudaEventRecord(e1, s);
                    ck(cudaEventSynchronize(e1), "ubes");
                    float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                    ck(cudaGraphExecDestroy(bge), "ubgd");
                    return (double) ms / 30.0;
                };
                const double b0 = run_u("0", nullptr);
                const double b8_5 = run_u("8", "5");
                const double b8_inf = run_u("8", "9999");
                const double b9 = run_u("9", nullptr);
                set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
                std::printf("  BENCH GSQ U=%d (%2d,%2d) T=64: base=%.3f  m8(bkt5)=%.3f (%+.1f%%)  m8(dp4a_compact)=%.3f (%+.1f%%)  m9(allTC)=%.3f (%+.1f%%) ms/L\n",
                            ung, tg, td, b0, b8_5, 100.0 * (b8_5 - b0) / b0, b8_inf, 100.0 * (b8_inf - b0) / b0, b9, 100.0 * (b9 - b0) / b0);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            cudaFree(d_blobs);
        }
        std::printf("  PASS all 18 GSQ-RCO pairs x {T=8,16,64} x {mode=8,9}!\n");
    }

    // ---- EXACT 0.000000-ULP Bitwise Gate (mode=10 bucketed tc_min=4 & mode=11 all-TC) across all 18 GSQ-RCO + K-quant pairs x {T=8,16,32,64,128} ----
    {
        auto ulp_diff = [](float a, float b) -> uint64_t {
            if (a == b) return 0ull;  // handles +0.0f == -0.0f
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a, 4);
            std::memcpy(&ub, &b, 4);
            auto ord = [](uint32_t u) -> int64_t {
                return (u & 0x80000000u) ? -(int64_t) (u & 0x7fffffffu) : (int64_t) u;
            };
            const int64_t d = ord(ua) - ord(ub);
            return (uint64_t) (d < 0 ? -d : d);
        };
        const std::pair<int, int> exact_pairs[] = {
            {10, 10}, {10, 11}, {10, 23},
            {11, 10}, {11, 11}, {11, 12}, {11, 23}, {11, 42},
            {12, 12}, {12, 13}, {12, 23},
            {13, 10}, {13, 13},
#ifdef STRATA_Q6K_EXPERTS
            {12, 14}, {14, 14},
#endif
            {23, 11}, {23, 12}, {23, 23},
            {42, 10}, {42, 11}, {42, 12}, {42, 42},
        };
        std::printf("--- EXACT 0-ULP INT8 TC Gate (mode=10 tc_min=4 & mode=11 all-TC, T=8..128, NaN-poisoned) ---\n");
        for (auto [tg, td] : exact_pairs) {
            const k::NativeExpertLayout L = k::native_expert_layout(tg, td, n_embd, n_ff);
            const size_t slot = (L.bytes + 255u) & ~(size_t) 255u;
            const int n_blobs = (bench && ((tg == 23 && td == 23) || (tg == 23 && td == 12) || (tg == 12 && td == 12) || (tg == 11 && td == 23) || (tg == 10 && td == 23)))
                                    ? std::max(32, std::min(224, (int) ((size_t(280u) * 1024u * 1024u) / slot)))
                                    : 16;
            uint8_t* d_blobs = nullptr;
            ck(cudaMalloc(&d_blobs, (size_t) n_blobs * slot), "ex_blobs");
            std::vector<uint8_t> hb(L.bytes, 0);
            for (int b = 0; b < std::min(n_blobs, 16); ++b) {
                fill_kquant_blob(tg, hb.data(), (size_t) n_ff, n_embd, rng);
                fill_kquant_blob(tg, hb.data() + L.up_off, (size_t) n_ff, n_embd, rng);
                fill_kquant_blob(td, hb.data() + L.down_off, (size_t) n_embd, n_ff, rng);
                ck(cudaMemcpy(d_blobs + (size_t) b * slot, hb.data(), L.bytes, cudaMemcpyHostToDevice), "ex_bcp");
            }
            for (int b = 16; b < n_blobs; ++b) {
                ck(cudaMemcpy(d_blobs + (size_t) b * slot, d_blobs + (size_t) (b % 16) * slot, L.bytes, cudaMemcpyDeviceToDevice), "ex_bd2d");
            }
            ck(cudaStreamSynchronize(s), "ex_bsync");

            for (int T : {8, 16, 32, 64, 128}) {
                const int cap = T * 8;
                std::vector<unsigned long long> hptr;
                std::vector<int32_t> hstart, hdst, htok;
                int ng = 0;
                build_zipf_plan(T, n_blobs, d_blobs, slot, hptr, hstart, hdst, htok, ng);
                ck(cudaMemcpy(d_ptr, hptr.data(), (size_t) cap * 8, cudaMemcpyHostToDevice), "eup");
                ck(cudaMemcpy(d_start, hstart.data(), (size_t) (cap + 1) * 4, cudaMemcpyHostToDevice), "eus");
                ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "eung");
                ck(cudaMemcpy(d_dst, hdst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "eud");
                ck(cudaMemcpy(d_tok, htok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "eut");

                const size_t n_el = (size_t) cap * (size_t) n_embd;
                ck(cudaMemsetAsync(d_out0, 0x7f, n_el * 4, s), "epoison0");
                k::native_expert_set_mode(8, 0);
                set_env("STRATA_MOE_W64_TC", "0");
                k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out0, s, 0);
                ck(cudaStreamSynchronize(s), "esync0");
                std::vector<float> o0(n_el), o1(n_el);
                ck(cudaMemcpy(o0.data(), d_out0, n_el * 4, cudaMemcpyDeviceToHost), "er0");

                for (const char* ms : {"10", "11"}) {
                    ck(cudaMemsetAsync(d_out1, 0x7f, n_el * 4, s), "epoison1");
                    k::native_expert_set_mode(-1, 0);
                    set_env("STRATA_MOE_W64_TC", ms);
                    set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
                    k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out1, s, 0);
                    ck(cudaStreamSynchronize(s), "esync1");
                    ck(cudaMemcpy(o1.data(), d_out1, n_el * 4, cudaMemcpyDeviceToHost), "er1");
                    uint64_t max_ulp = 0;
                    size_t n_diff = 0;
                    int n_nan = 0;
                    float max_abs = 0.0f;
                    size_t first_idx = 0;
                    for (size_t i = 0; i < n_el; ++i) {
                        if (!std::isfinite(o1[i])) ++n_nan;
                        const uint64_t u = ulp_diff(o1[i], o0[i]);
                        if (u > 0) {
                            if (n_diff == 0) first_idx = i;
                            ++n_diff;
                            if (u > max_ulp) max_ulp = u;
                            max_abs = std::max(max_abs, std::fabs(o1[i] - o0[i]));
                        }
                    }
                    if (n_nan > 0 || max_ulp > 0) {
                        std::fprintf(stderr, "FAIL EXACT_0ULP m=%s (%d,%d) T=%d ng=%d nan=%d n_diff=%zu/%zu max_ulp=%llu max_abs=%.3e first[%zu]: got=%.9g ref=%.9g\n",
                                     ms, tg, td, T, ng, n_nan, n_diff, n_el, (unsigned long long) max_ulp, max_abs, first_idx, o1[first_idx], o0[first_idx]);
                        return 1;
                    }
                }
            }

            if (bench && ((tg == 23 && td == 23) || (tg == 23 && td == 12) || (tg == 12 && td == 12) || (tg == 11 && td == 23) || (tg == 10 && td == 23))) {
                for (int T : {64, 128}) {
                    const int cap = T * 8;
                    std::vector<unsigned long long> hptr;
                    std::vector<int32_t> hstart, hdst, htok;
                    int ng = 0;
                    build_zipf_plan(T, n_blobs, d_blobs, slot, hptr, hstart, hdst, htok, ng);
                    ck(cudaMemcpy(d_ptr, hptr.data(), (size_t) cap * 8, cudaMemcpyHostToDevice), "bep");
                    ck(cudaMemcpy(d_start, hstart.data(), (size_t) (cap + 1) * 4, cudaMemcpyHostToDevice), "bes");
                    ck(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice), "ben");
                    ck(cudaMemcpy(d_dst, hdst.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "bed");
                    ck(cudaMemcpy(d_tok, htok.data(), (size_t) cap * 4, cudaMemcpyHostToDevice), "bet");
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0); cudaEventCreate(&e1);
                    auto run_e = [&](const char* m, const char* tc_min) {
                        k::native_expert_set_mode(m[0] == '0' ? 8 : -1, 0);
                        set_env("STRATA_MOE_W64_TC", m);
                        set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", tc_min);
                        cudaGraph_t bg = nullptr; cudaGraphExec_t bge = nullptr;
                        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "bec0");
                        k::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out1, s, 0);
                        ck(cudaStreamEndCapture(s, &bg), "bec1");
                        ck(cudaGraphInstantiate(&bge, bg, nullptr, nullptr, 0), "bei");
                        ck(cudaGraphDestroy(bg), "bede");
                        for (int w = 0; w < 5; ++w) ck(cudaGraphLaunch(bge, s), "bew");
                        ck(cudaStreamSynchronize(s), "bews");
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 30; ++it) ck(cudaGraphLaunch(bge, s), "beit");
                        cudaEventRecord(e1, s);
                        ck(cudaEventSynchronize(e1), "bees");
                        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                        ck(cudaGraphExecDestroy(bge), "begd");
                        return (double) ms / 30.0;
                    };
                    const double b0 = run_e("0", nullptr);
                    const double b10_4 = run_e("10", "4");
                    const double b11 = run_e("11", nullptr);
                    const double b8_4 = run_e("8", "4");
                    set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
                    std::printf("  BENCH EXACT_0ULP (%2d,%2d) T=%3d ng=%3d: base=%.3f  m10_ex(tc>=4)=%.3f (%+.1f%%)  m11_ex(allTC)=%.3f (%+.1f%%)  m8_fast(tc>=4)=%.3f (%+.1f%%) ms/L\n",
                                tg, td, T, ng, b0, b10_4, 100.0 * (b10_4 - b0) / b0, b11, 100.0 * (b11 - b0) / b0, b8_4, 100.0 * (b8_4 - b0) / b0);
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
            }
            cudaFree(d_blobs);
        }
        std::printf("  PASS EXACT_0ULP (max_ulp_diff == 0, 0.000000e+00) across ALL %zu pairs x {T=8,16,32,64,128} x {mode=10,11}!\n",
                    sizeof(exact_pairs) / sizeof(exact_pairs[0]));
    }

    k::native_expert_set_mode(-1, 0);
    set_env("STRATA_MOE_W64_TC", nullptr);
    set_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
    cudaFree(d_xf); cudaFree(d_xq); cudaFree(d_scr); cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_out2);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaStreamDestroy(s);
    std::printf("moe_w64_tc_test: ok\n");
    return 0;
#endif
}
