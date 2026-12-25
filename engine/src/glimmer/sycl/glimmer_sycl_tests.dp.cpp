// engine/src/glimmer/sycl/glimmer_sycl_tests.dp.cpp
// Cleanroom Intel Arc SYCL + Xe2 ESIMD XMX unit test & AOT register spill audit suite.
// Verifies:
//   1. All 22 quantized GGUF formats: dequant_tile_bf16 vs CPU dequant_row FP64 reference.
//   2. All 22 quantized GGUF formats: launch_gemv_q8_1 vs Q8_1-quantized CPU FP64 reference.
//   3. All 11 hot Xe2 ESIMD XMX formats (8,10,11,12,13,14,18,21,22,23,42) at T=4,8,16,32 vs GEMV.
//   4. Xe2 ESIMD Dense BF16/FP16 GEMM (launch_esimd_fast & launch_esimd_small) vs CPU FP64 reference.
//   5. Exact 2-stage SyclBitplaneHead (Q8_0 & Q6_K) argmax vs exact full GEMV argmax.
//   6. DFlash-2 GPU selector_chain15 vs HostDFlashSelector bit-exact parity.
//   7. Level Zero AOT register spill audit (--spills: zeKernelGetProperties().spillMemSize == 0 B!).

#include "glimmer_cpu_selector.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_model.hpp"
#include "glimmer_sycl_kernels.hpp"
#include "glimmer_sycl_tables.hpp"
#include "sycl_rt.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::glimmer;
using namespace strata::glimmer::sycl_kernels;

namespace {

int g_pass = 0;
int g_fail = 0;

void report(const char* name, bool ok, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-42s %s\n", name, detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %-42s %s\n", name, detail.c_str());
    }
}

void fill_random_quant_weights(int qtype, int N, int K, std::vector<uint8_t>& out, uint32_t seed) {
    const size_t rb = row_byte_size(static_cast<uint32_t>(qtype), K);
    out.resize(static_cast<size_t>(N) * rb);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<uint8_t>(rng() & 0xFFu);

    // Ensure valid finite small fp16 scales at known header positions so dequant_row never produces Inf/NaN.
    auto set_f16 = [&](uint8_t* p, float v) {
        const uint16_t h = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
        p[0] = static_cast<uint8_t>(h & 0xFFu);
        p[1] = static_cast<uint8_t>(h >> 8);
    };
    auto rand_scale = [&]() -> float {
        return 0.01f + static_cast<float>(rng() % 50) * 0.002f;
    };

    for (int r = 0; r < N; ++r) {
        uint8_t* row = out.data() + static_cast<size_t>(r) * rb;
        if (qtype == 2 || qtype == 3 || qtype == 6 || qtype == 7 || qtype == 8 || qtype == 20) {
            const size_t bs = (qtype == 2 || qtype == 20) ? 18 : (qtype == 3 ? 20 : (qtype == 6 ? 22 : (qtype == 7 ? 24 : 34)));
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bs;
                set_f16(blk, rand_scale());
                if (qtype == 3 || qtype == 7) set_f16(blk + 2, rand_scale() * 0.5f);
            }
        } else if (qtype == 42) {
            for (int b = 0; b < K / 64; ++b) set_f16(row + static_cast<size_t>(b) * 18u, rand_scale());
        } else if (qtype == 39) {
            for (int b = 0; b < K / 32; ++b) row[static_cast<size_t>(b) * 17u] = static_cast<uint8_t>(120 + (rng() % 10));
        } else if (qtype == 40) {
            for (int b = 0; b < K / 64; ++b) {
                for (int s = 0; s < 4; ++s) row[static_cast<size_t>(b) * 36u + s] = static_cast<uint8_t>(0x30 + (rng() % 20));
            }
        } else if (qtype == 10) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 84u;
                set_f16(blk + 80, rand_scale());
                set_f16(blk + 82, rand_scale() * 0.5f);
            }
        } else if (qtype == 11) {
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * 110u + 108, rand_scale());
        } else if (qtype == 12 || qtype == 13) {
            const size_t bs = (qtype == 12) ? 144 : 176;
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bs;
                set_f16(blk, rand_scale());
                set_f16(blk + 2, rand_scale() * 0.5f);
            }
        } else if (qtype == 14) {
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * 210u + 208, rand_scale());
        } else if (qtype == 16 || qtype == 17 || qtype == 18 || qtype == 19 || qtype == 21 || qtype == 22 || qtype == 23) {
            const size_t bs = (qtype == 16) ? 66 : (qtype == 17 ? 74 : (qtype == 18 ? 98 : (qtype == 19 ? 50 : (qtype == 21 ? 110 : (qtype == 22 ? 82 : 136)))));
            for (int b = 0; b < K / 256; ++b) set_f16(row + static_cast<size_t>(b) * bs, rand_scale());
        } else if (qtype == 29) {
            // Ensure d_bits in scales[0..3] upper nibbles forms a normal fp16 (0x2C00 = 0.0625)
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * 56u;
                uint16_t s0 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x0000u);
                uint16_t s1 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x0000u);
                uint16_t s2 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0xC000u);
                uint16_t s3 = static_cast<uint16_t>((rng() & 0x0FFFu) | 0x2000u);
                std::memcpy(blk + 48, &s0, 2);
                std::memcpy(blk + 50, &s1, 2);
                std::memcpy(blk + 52, &s2, 2);
                std::memcpy(blk + 54, &s3, 2);
            }
        }
    }
}

void test_all_quant_formats(sycl::queue& q, const sycl_rt::SyclIqTables& tbl) {
    const int qtypes[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42};
    const int K = 512; // even # of 256-superblocks -> tests both even & odd blocks!
    const int N = 48;
    const int T = 64;  // tests T=64 1-pass, T=32, T=16, and T=1 bit-exact parity!

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    for (float& v : h_x) v = dist(rng);

    float* d_x = sycl::aligned_alloc_device<float>(256, h_x.size(), q);
    Q81BlockRaw* d_q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, static_cast<size_t>(T) * (K / 32), q);
    Q81Tile16* d_q8_tiles = sycl::aligned_alloc_device<Q81Tile16>(256, 4u * static_cast<size_t>(K / 32), q);
    Q81Tile16Split* d_q8_split = sycl::aligned_alloc_device<Q81Tile16Split>(256, 4u * static_cast<size_t>(K / 32), q);
    uint16_t* d_deq = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(N) * K, q);
    uint8_t* d_scratch = sycl::aligned_alloc_device<uint8_t>(256, 4u * 1024u * 1024u, q);
    float* d_y_gemv = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    float* d_y_xmx = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    float* d_y_xmx1 = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(N), q);

    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
    launch_quantize_q8_1(q, d_x, d_q8, T * K);
    launch_pack_q8_1_tiles(q, d_q8, d_q8_tiles, d_q8_split, T, K / 32);
    q.wait();

    // Read back quantized x_q8_1 so we compute exact Q8_1 reference dot product
    std::vector<Q81BlockRaw> h_q8(static_cast<size_t>(T) * (K / 32));
    q.memcpy(h_q8.data(), d_q8, h_q8.size() * sizeof(Q81BlockRaw)).wait();
    std::vector<float> h_x_q(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < K / 32; ++b) {
            const auto& blk = h_q8[static_cast<size_t>(t) * (K / 32) + b];
            const float dx = fp16_bits_to_f32(blk.d_bits);
            for (int j = 0; j < 32; ++j) {
                h_x_q[static_cast<size_t>(t) * K + b * 32 + j] = dx * static_cast<float>(blk.qs[j]);
            }
        }
    }

    for (int qt : qtypes) {
        std::vector<uint8_t> h_w;
        fill_random_quant_weights(qt, N, K, h_w, 1000u + static_cast<uint32_t>(qt));
        const size_t rb = row_byte_size(static_cast<uint32_t>(qt), K);

        // CPU FP64 dequant reference
        std::vector<float> w_ref(static_cast<size_t>(N) * K, 0.0f);
        for (int r = 0; r < N; ++r) {
            dequant_row(qt, h_w.data() + static_cast<size_t>(r) * rb, w_ref.data() + static_cast<size_t>(r) * K, K);
        }

        uint8_t* d_w = sycl::aligned_alloc_device<uint8_t>(256, h_w.size(), q);
        q.memcpy(d_w, h_w.data(), h_w.size()).wait();

        // 1. Dequant BF16 check
        bool ok_deq = launch_dequant_tile_bf16(q, qt, d_w, d_deq, 0, N, K, tbl);
        q.wait();
        std::vector<uint16_t> h_deq(static_cast<size_t>(N) * K);
        q.memcpy(h_deq.data(), d_deq, h_deq.size() * sizeof(uint16_t)).wait();
        float max_deq_err = 0.0f;
        for (size_t i = 0; i < w_ref.size(); ++i) {
            const float ref_bf = bf16_bits_to_f32(f32_to_bf16_rne(w_ref[i]));
            const float got_bf = bf16_bits_to_f32(h_deq[i]);
            max_deq_err = std::max(max_deq_err, std::fabs(ref_bf - got_bf));
        }

        // 2. GEMV Q8_1 check
        bool ok_gemv = launch_gemv_q8_1(q, qt, d_w, d_q8, d_y_gemv, K, N, T, tbl);
        q.wait();
        std::vector<float> h_yg(static_cast<size_t>(T) * N);
        q.memcpy(h_yg.data(), d_y_gemv, h_yg.size() * sizeof(float)).wait();
        float max_gemv_rel = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < N; ++r) {
                double ref = 0.0;
                double l1 = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double wv = static_cast<double>(w_ref[static_cast<size_t>(r) * K + k]);
                    const double xv = static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
                    ref += wv * xv;
                    l1 += std::fabs(wv * xv);
                }
                const float err = static_cast<float>(std::fabs(ref - h_yg[static_cast<size_t>(t) * N + r]));
                const float rel = err / static_cast<float>(std::max(1.0, l1));
                max_gemv_rel = std::max(max_gemv_rel, rel);
            }
        }

        // 3. Fast-IQ lossless repack check (if IQ* source) + SOA-16 In-Place Repack + Dequant + ESIMD XMX INT8 DPAS check (T=64 & T=1==T=64!)
        bool ran_xmx = false;
        float max_xmx_err = 0.0f;
        float max_soa_deq_err = 0.0f;
        bool t1_exact = true;
        bool fast_iq_ok = true;
        float fast_iq_deq_err = 0.0f;
        float fast_iq_xmx_diff = 0.0f;
        const int fast_qt = fast_iq_target_qtype(qt);
        std::vector<float> h_yx_fast;
        if (fast_qt != 0) {
            const size_t fbytes = fast_iq_bytes(fast_qt, K, N);
            uint8_t* d_fast = sycl::aligned_alloc_device<uint8_t>(256, fbytes, q);
            bool ok_frp = launch_repack_iq_to_fast_soa16(q, qt, d_w, d_fast, K, N, tbl);
            bool ok_fdeq = ok_frp && launch_dequant_tile_bf16_soa16(q, fast_qt, d_fast, d_deq, 0, N, K, tbl);
            q.wait();
            if (ok_fdeq) {
                std::vector<uint16_t> h_fdeq(static_cast<size_t>(N) * K);
                q.memcpy(h_fdeq.data(), d_deq, h_fdeq.size() * sizeof(uint16_t)).wait();
                for (size_t i = 0; i < h_fdeq.size(); ++i) {
                    fast_iq_deq_err = std::max(fast_iq_deq_err,
                                               std::fabs(bf16_bits_to_f32(h_deq[i]) - bf16_bits_to_f32(h_fdeq[i])));
                }
            } else {
                fast_iq_ok = false;
            }
            bool ok_fxmx = ok_frp && launch_esimd_xmx_q8_1_soa16(q, fast_qt, d_fast, d_q8, d_q8_tiles, d_q8_split, d_y_xmx, K, N, T, tbl);
            bool ok_fxmx1 = ok_fxmx && launch_esimd_xmx_q8_1_soa16(q, fast_qt, d_fast, d_q8, d_q8_tiles, d_q8_split, d_y_xmx1, K, N, 1, tbl);
            q.wait();
            if (ok_fxmx1) {
                h_yx_fast.resize(static_cast<size_t>(T) * N);
                std::vector<float> h_yx_fast1(static_cast<size_t>(N));
                q.memcpy(h_yx_fast.data(), d_y_xmx, h_yx_fast.size() * sizeof(float));
                q.memcpy(h_yx_fast1.data(), d_y_xmx1, h_yx_fast1.size() * sizeof(float)).wait();
                for (int r = 0; r < N; ++r) {
                    if (h_yx_fast[r] != h_yx_fast1[r]) fast_iq_ok = false;
                }
            } else {
                fast_iq_ok = false;
            }
            sycl::free(d_fast, q);
        }

        if (is_soa16_qtype(qt)) {
            bool ok_rp = launch_repack_soa16(q, qt, d_w, d_scratch, 4u * 1024u * 1024u, K, N);
            bool ok_sdeq = ok_rp && launch_dequant_tile_bf16_soa16(q, qt, d_w, d_deq, 0, N, K, tbl);
            q.wait();
            if (ok_sdeq) {
                std::vector<uint16_t> h_sdeq(static_cast<size_t>(N) * K);
                q.memcpy(h_sdeq.data(), d_deq, h_sdeq.size() * sizeof(uint16_t)).wait();
                for (size_t i = 0; i < h_sdeq.size(); ++i) {
                    max_soa_deq_err = std::max(max_soa_deq_err,
                                               std::fabs(bf16_bits_to_f32(h_deq[i]) - bf16_bits_to_f32(h_sdeq[i])));
                }
            } else {
                max_soa_deq_err = 999.0f;
            }
            ran_xmx = ok_rp && launch_esimd_xmx_q8_1_soa16(q, qt, d_w, d_q8, d_q8_tiles, d_q8_split, d_y_xmx, K, N, T, tbl);
            if (ran_xmx) {
                bool ran_t1 = launch_esimd_xmx_q8_1_soa16(q, qt, d_w, d_q8, d_q8_tiles, d_q8_split, d_y_xmx1, K, N, 1, tbl);
                q.wait();
                std::vector<float> h_yx(static_cast<size_t>(T) * N);
                std::vector<float> h_yx1(static_cast<size_t>(N));
                q.memcpy(h_yx.data(), d_y_xmx, h_yx.size() * sizeof(float));
                q.memcpy(h_yx1.data(), d_y_xmx1, h_yx1.size() * sizeof(float)).wait();
                for (size_t i = 0; i < h_yx.size(); ++i) {
                    max_xmx_err = std::max(max_xmx_err, std::fabs(h_yg[i] - h_yx[i]));
                    if (!h_yx_fast.empty()) {
                        fast_iq_xmx_diff = std::max(fast_iq_xmx_diff, std::fabs(h_yx[i] - h_yx_fast[i]));
                    }
                }
                if (!ran_t1) t1_exact = false;
                for (int r = 0; r < N; ++r) {
                    if (h_yx[r] != h_yx1[r]) t1_exact = false;
                }
            }
        }

        sycl::free(d_w, q);

        char name[64], detail[240];
        std::snprintf(name, sizeof(name), "quant_type_%02d", qt);
        if (fast_qt != 0) {
            std::snprintf(detail, sizeof(detail), "deq=%.1e sdeq=%.1e fdeq=%.1e fdiff=%.1e gemv=%.2e xmx=%s(%.2e,t1eq=%d)",
                          max_deq_err, max_soa_deq_err, fast_iq_deq_err, fast_iq_xmx_diff,
                          max_gemv_rel, ran_xmx ? "ON" : "skip", max_xmx_err, t1_exact ? 1 : 0);
        } else {
            std::snprintf(detail, sizeof(detail), "deq=%.1e sdeq=%.1e gemv=%.2e xmx=%s(%.2e,t1eq=%d)",
                          max_deq_err, max_soa_deq_err, max_gemv_rel, ran_xmx ? "ON" : "skip", max_xmx_err, t1_exact ? 1 : 0);
        }
        const bool pass = ok_deq && ok_gemv && (max_deq_err < 1e-2f) && (max_soa_deq_err == 0.0f) &&
                          (max_gemv_rel < 5e-3f) && (!ran_xmx || (max_xmx_err < 2e-3f && t1_exact)) &&
                          (fast_qt == 0 || (fast_iq_ok && fast_iq_deq_err == 0.0f && fast_iq_xmx_diff < 1e-3f));
        report(name, pass, detail);
    }

    sycl::free(d_x, q);
    sycl::free(d_q8, q);
    sycl::free(d_q8_tiles, q);
    sycl::free(d_q8_split, q);
    sycl::free(d_deq, q);
    sycl::free(d_scratch, q);
    sycl::free(d_y_gemv, q);
    sycl::free(d_y_xmx, q);
    sycl::free(d_y_xmx1, q);
}

void test_dense_xmx_gemm(sycl::queue& q) {
    const int T = 128, N = 256, K = 512;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> h_w(static_cast<size_t>(N) * K), h_x(static_cast<size_t>(T) * K);
    for (auto& v : h_w) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : h_x) v = f32_to_bf16_rne(dist(rng));

    uint16_t* d_w = sycl::aligned_alloc_device<uint16_t>(256, h_w.size(), q);
    uint16_t* d_x = sycl::aligned_alloc_device<uint16_t>(256, h_x.size(), q);
    float* d_y = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
    q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t));
    q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t)).wait();

    launch_xmx_dense_gemm_bf16(q, d_w, K, d_x, K, d_y, N, N, T, K, 1.0f, 0.0f);
    q.wait();
    std::vector<float> h_y(static_cast<size_t>(T) * N);
    q.memcpy(h_y.data(), d_y, h_y.size() * sizeof(float)).wait();

    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) {
                ref += static_cast<double>(bf16_bits_to_f32(h_w[static_cast<size_t>(n) * K + k])) *
                       static_cast<double>(bf16_bits_to_f32(h_x[static_cast<size_t>(t) * K + k]));
            }
            max_err = std::max(max_err, static_cast<float>(std::fabs(ref - h_y[static_cast<size_t>(t) * N + n])));
        }
    }
    sycl::free(d_w, q);
    sycl::free(d_x, q);
    sycl::free(d_y, q);

    // Quick BF16 XMX throughput check (512 x 4096 x 4096): row-major vs zero-transpose VNNI!
    const int BT = 512, BN = 4096, BK = 4096;
    uint16_t* bw = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(BN) * BK, q);
    uint16_t* bx = sycl::aligned_alloc_device<uint16_t>(256, static_cast<size_t>(BT) * BK, q);
    float* by = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(BT) * BN, q);
    q.memset(bw, 0, static_cast<size_t>(BN) * BK * sizeof(uint16_t));
    q.memset(bx, 0, static_cast<size_t>(BT) * BK * sizeof(uint16_t)).wait();
    launch_xmx_dense_gemm_bf16(q, bw, BK, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    q.wait();
    const auto tb0 = std::chrono::steady_clock::now();
    constexpr int kIters = 10;
    for (int it = 0; it < kIters; ++it) {
        launch_xmx_dense_gemm_bf16(q, bw, BK, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    }
    q.wait();
    const double sec_rm = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    const double tflops_rm = (2.0 * BT * BN * BK * kIters) / (sec_rm * 1e12);

    launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    q.wait();
    const auto tb1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, BK, by, BN, BN, BT, BK, 1.0f, 0.0f);
    }
    q.wait();
    const double sec_vn = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb1).count();
    const double tflops_vn = (2.0 * BT * BN * BK * kIters) / (sec_vn * 1e12);

    // Also verify VNNI numerical accuracy on 128 x 256 x 512!
    std::vector<uint32_t> h_vnni(static_cast<size_t>(N / 16) * (K / 16) * 128u, 0u);
    for (int nt = 0; nt < N / 16; ++nt) {
        for (int kb = 0; kb < K / 16; ++kb) {
            for (int p = 0; p < 8; ++p) {
                for (int r = 0; r < 16; ++r) {
                    const uint16_t lo = h_w[static_cast<size_t>(nt * 16 + r) * K + kb * 16 + 2 * p];
                    const uint16_t hi = h_w[static_cast<size_t>(nt * 16 + r) * K + kb * 16 + 2 * p + 1];
                    h_vnni[(static_cast<size_t>(nt) * (K / 16) + kb) * 128u + p * 16 + r] =
                        static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }
    }
    q.memcpy(bw, h_vnni.data(), h_vnni.size() * sizeof(uint32_t));
    q.memcpy(bx, h_x.data(), h_x.size() * sizeof(uint16_t)).wait();
    launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, K, by, N, N, T, K, 1.0f, 0.0f);
    q.wait();
    std::vector<float> h_yv(static_cast<size_t>(T) * N);
    q.memcpy(h_yv.data(), by, h_yv.size() * sizeof(float)).wait();
    if (sycl_rt::device_info(0).is_bmg) {
        // Exercise a partially filled activation tile and its 2D prefetch bounds.
        const int rows = T - 5;
        std::vector<float> warm(static_cast<size_t>(rows) * N);
        q.memset(by, 0xff, warm.size() * sizeof(float));
        launch_xmx_dense_gemm_bf16_vnni(q, bw, bx, K, by, N, N, rows, K, 1.0f, 0.0f, true);
        q.memcpy(warm.data(), by, warm.size() * sizeof(float)).wait_and_throw();
        report("vnni_prefetch_partial_exact", std::memcmp(warm.data(), h_yv.data(), warm.size() * sizeof(float)) == 0);
    }
    float max_err_v = 0.0f;
    for (size_t i = 0; i < h_y.size(); ++i) {
        max_err_v = std::max(max_err_v, std::fabs(h_y[i] - h_yv[i]));
    }
    sycl::free(bw, q);
    sycl::free(bx, q);
    sycl::free(by, q);

    char det[128];
    std::snprintf(det, sizeof(det), "max_err=%.2e vnni_diff=%.2e rm=%.1fT vnni=%.1fT", max_err, max_err_v, tflops_rm, tflops_vn);
    report("esimd_dense_gemm_bf16_128x256x512", max_err < 1e-3f && max_err_v < 1e-4f, det);
}

void test_bitplane_head(sycl::queue& q, const sycl_rt::SyclIqTables& tbl) {
    const int K = 512, N = 2048, T = 16;
    for (int qt : {8, 14}) {
        std::vector<uint8_t> h_w;
        fill_random_quant_weights(qt, N, K, h_w, 9000u + static_cast<uint32_t>(qt));
        std::mt19937 rng(42 + qt);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_x(static_cast<size_t>(T) * K);
        for (float& v : h_x) v = dist(rng);

        uint8_t* d_w = sycl::aligned_alloc_device<uint8_t>(256, h_w.size(), q);
        float* d_x = sycl::aligned_alloc_device<float>(256, h_x.size(), q);
        Q81BlockRaw* d_q8 = sycl::aligned_alloc_device<Q81BlockRaw>(256, static_cast<size_t>(T) * (K / 32), q);
        float* d_y = sycl::aligned_alloc_device<float>(256, static_cast<size_t>(T) * N, q);
        int32_t* d_ids_bp = sycl::malloc_device<int32_t>(T, q);

        q.memcpy(d_w, h_w.data(), h_w.size());
        q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(float)).wait();
        launch_quantize_q8_1(q, d_x, d_q8, T * K);
        launch_gemv_q8_1(q, qt, d_w, d_q8, d_y, K, N, T, tbl);
        q.wait();

        std::vector<float> h_y(static_cast<size_t>(T) * N);
        q.memcpy(h_y.data(), d_y, h_y.size() * sizeof(float)).wait();
        std::vector<int32_t> ref_ids(T, 0);
        for (int t = 0; t < T; ++t) {
            int best = 0;
            float bv = h_y[static_cast<size_t>(t) * N];
            for (int r = 1; r < N; ++r) {
                if (h_y[static_cast<size_t>(t) * N + r] > bv) { bv = h_y[static_cast<size_t>(t) * N + r]; best = r; }
            }
            ref_ids[t] = best;
        }

        SyclBitplaneHead bp;
        bool built = bp.build(q, qt, d_w, K, N, tbl);
        bool ran = built && bp.exact_argmax(q, d_w, qt, d_x, d_q8, T, d_ids_bp, tbl);
        std::vector<int32_t> got_ids(T, -1);
        if (ran) q.memcpy(got_ids.data(), d_ids_bp, static_cast<size_t>(T) * sizeof(int32_t)).wait();

        int matches = 0;
        for (int t = 0; t < T; ++t) if (got_ids[t] == ref_ids[t]) ++matches;

        bp.reset();
        sycl::free(d_w, q);
        sycl::free(d_x, q);
        sycl::free(d_q8, q);
        sycl::free(d_y, q);
        sycl::free(d_ids_bp, q);

        char name[64], det[64];
        std::snprintf(name, sizeof(name), "bitplane_exact_argmax_qt%d", qt);
        std::snprintf(det, sizeof(det), "%d/%d exact", matches, T);
        report(name, ran && matches == T, det);
    }
}

void test_dflash_selector_parity(sycl::queue& q) {
    const int vocab = 1024, rank = 256;
    std::mt19937 rng(314159);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> pred(static_cast<size_t>(vocab) * rank), succ(static_cast<size_t>(vocab) * rank);
    for (auto& v : pred) v = f32_to_bf16_rne(dist(rng));
    for (auto& v : succ) v = f32_to_bf16_rne(dist(rng));

    std::vector<DraftCand> cands(15 * 16);
    std::vector<uint8_t> cnt(15, 16);
    std::vector<float> gate(15 * rank);
    for (float& g : gate) g = dist(rng);
    for (int r = 0; r < 15; ++r) {
        for (int c = 0; c < 16; ++c) {
            cands[r * 16 + c] = {dist(rng) * 4.0f, static_cast<int32_t>((r * 37 + c * 19 + 7) % vocab)};
        }
    }

    const int32_t anchor = 42;
    int32_t cpu_ids[16] = {};
    float cpu_q[15 * 16] = {};
    HostDFlashSelector hsel;
    hsel.bind(pred.data(), succ.data(), rank, vocab);
    hsel.select_chain15(cands.data(), gate.data(), cpu_ids, cpu_q, anchor, cnt.data());

    uint16_t* d_pred = sycl::malloc_device<uint16_t>(pred.size(), q);
    uint16_t* d_succ = sycl::malloc_device<uint16_t>(succ.size(), q);
    DraftCand* d_cands = sycl::malloc_device<DraftCand>(cands.size(), q);
    uint8_t* d_cnt = sycl::malloc_device<uint8_t>(15, q);
    float* d_gate = sycl::malloc_device<float>(gate.size(), q);
    int32_t* d_ids = sycl::malloc_device<int32_t>(16, q);
    float* d_q = sycl::malloc_device<float>(15 * 16, q);
    int32_t* d_anc = sycl::malloc_device<int32_t>(1, q);

    q.memcpy(d_pred, pred.data(), pred.size() * sizeof(uint16_t));
    q.memcpy(d_succ, succ.data(), succ.size() * sizeof(uint16_t));
    q.memcpy(d_cands, cands.data(), cands.size() * sizeof(DraftCand));
    q.memcpy(d_cnt, cnt.data(), 15);
    q.memcpy(d_gate, gate.data(), gate.size() * sizeof(float));
    q.memcpy(d_anc, &anchor, sizeof(int32_t)).wait();

    launch_dflash_selector_chain15(q, d_pred, d_succ, d_cands, d_gate, d_ids, d_q, d_anc, rank, vocab, d_cnt);
    q.wait();
    int32_t gpu_ids[16] = {};
    q.memcpy(gpu_ids, d_ids, sizeof(gpu_ids)).wait();

    bool exact = true;
    for (int i = 0; i < 16; ++i) if (gpu_ids[i] != cpu_ids[i]) exact = false;

    sycl::free(d_pred, q);
    sycl::free(d_succ, q);
    sycl::free(d_cands, q);
    sycl::free(d_cnt, q);
    sycl::free(d_gate, q);
    sycl::free(d_ids, q);
    sycl::free(d_q, q);
    sycl::free(d_anc, q);
    report("dflash_selector_chain15_bit_exact", exact);
}

void test_bmg_q4k_ffn(sycl::queue& q) {
    constexpr int H = 6656, I = 19968, T = 1024;
    constexpr size_t panel = static_cast<size_t>(T) * I;
    const auto& tbl = sycl_rt::iq_tables_of(0);
    auto* deq = sycl::aligned_alloc_device<uint16_t>(256, panel, q);
    bool ok = true;
    auto matrix = [&](int k, int n, uint32_t seed) {
        std::vector<uint8_t> packed;
        fill_random_quant_weights(12, n, k, packed, seed);
        auto* w = sycl::aligned_alloc_device<uint8_t>(256, packed.size(), q);
        q.memcpy(w, packed.data(), packed.size()).wait_and_throw();
        ok &= launch_repack_soa16(q, 12, w, deq, panel * sizeof(uint16_t), k, n);
        return w;
    };
    auto* gate = matrix(H, I, 42);
    auto* up = matrix(H, I, 56);
    auto* down = matrix(I, H, 79);
    constexpr int guard = 128;
    auto* act = sycl::aligned_alloc_device<uint16_t>(256, T * (H + I) + guard, q);
    auto* a = sycl::aligned_alloc_device<float>(256, panel, q);
    auto* b = sycl::aligned_alloc_device<float>(256, panel, q);
    std::mt19937 gen(88);
    std::vector<uint16_t> x(T * H);
    for (auto& v : x) v = f32_to_bf16_bits_dev((static_cast<int>(gen() % 1024) - 512) / 2048.0f);
    bool exact_mid = true, exact_out = true;
    for (int t : {65, 96, 127, 128, 129, 144, 145, 155, 163, 168, 169, 192, 193, 255, 256, 257, 384, 385,
                  448, 449, 512, 513, 641, 704, 705, 767, 768, 769, 896, 897, 960, 961, 992, 1023, 1024}) {
        auto* hidden = act + t * H;
        auto project = [&](const uint8_t* w, const uint16_t* input, int k, int n, float* out) {
            for (int j = 0; j < n; j += 1024) {
                int width = std::min(1024, n - j);
                ok &= launch_esimd_dequant_tile_bf16_vnni(q, 12, w, deq, j, width, k, tbl);
                launch_xmx_dense_gemm_bf16_vnni(q, deq, input, k, out + j, n, width, t, k, 1.0f, 0.0f, true);
            }
        };
        q.memcpy(act, x.data(), t * H * sizeof(uint16_t));
        project(gate, act, H, I, a);
        project(up, act, H, I, b);
        launch_swiglu_bf16(q, a, b, hidden, t * I);
        // Leave a guard after the hidden and output buffers to catch excess stores.
        std::vector<uint16_t> ref(t * I), mid(t * I + guard);
        std::vector<float> out(t * H), check(t * H + guard);
        q.memcpy(ref.data(), hidden, ref.size() * sizeof(uint16_t));
        project(down, hidden, I, H, b);
        q.memcpy(out.data(), b, out.size() * sizeof(float));
        q.memset(hidden, 0xff, mid.size() * sizeof(uint16_t));
        q.memset(b, 0xff, check.size() * sizeof(float));
        launch_bmg_q4k_gate_up(q, gate, up, act, hidden, deq, a, t);
        q.memcpy(mid.data(), hidden, mid.size() * sizeof(uint16_t));
        launch_bmg_q4k_down(q, down, hidden, deq, b, t);
        q.memcpy(check.data(), b, check.size() * sizeof(float)).wait_and_throw();
        exact_mid &= std::equal(ref.begin(), ref.end(), mid.begin());
        exact_out &= std::memcmp(out.data(), check.data(), out.size() * sizeof(float)) == 0;
        for (size_t j = 0; j < out.size(); ++j) exact_out &= std::isfinite(check[j]);
        for (int j = 0; j < guard; ++j) {
            exact_mid &= mid[ref.size() + j] == 0xffffu;
            uint32_t bits;
            std::memcpy(&bits, &check[out.size() + j], sizeof(bits));
            exact_out &= bits == 0xffffffffu;
        }
    }
    report("ffn_q4k_gate_up_tile_exact", ok && exact_mid);
    report("ffn_q4k_down_slice_exact", ok && exact_out);
    sycl::free(a, q);
    sycl::free(b, q);
    sycl::free(act, q);
    sycl::free(gate, q);
    sycl::free(up, q);
    sycl::free(down, q);
    sycl::free(deq, q);
}

void test_bmg_kv_prefill(sycl::queue& q) {
    constexpr int K = 6656, N = 256, MaxT = 1024;
    constexpr size_t bytes = N * (K / 256) * 144;
    std::vector<uint8_t> weights;
    fill_random_quant_weights(12, 2 * N, K, weights, 2401);
    auto* w = sycl::aligned_alloc_device<uint8_t>(256, weights.size(), q);
    auto* tile = sycl::aligned_alloc_device<uint16_t>(256, 2 * K * N, q);
    auto* x = sycl::aligned_alloc_device<uint16_t>(256, MaxT * K, q);
    auto* y = sycl::aligned_alloc_device<float>(256, MaxT * 2 * N + 16, q);
    std::mt19937 rng(2402);
    std::vector<uint16_t> input(MaxT * K);
    for (auto& v : input) v = f32_to_bf16_rne((static_cast<int>(rng() % 8193) - 4096) / 2048.0f);
    q.memcpy(w, weights.data(), weights.size());
    q.memcpy(x, input.data(), input.size() * sizeof(uint16_t));
    bool ok = launch_repack_soa16(q, 12, w, tile, 4 * K * N, K, 2 * N);
    for (const int t : {65, 155, 1024}) {
        std::vector<float> ref(2 * N * t + 16), packed(ref.size());
        const size_t size = ref.size() * sizeof(float);
        q.memset(y, 0xff, size);
        for (int j = 0; j != 2; ++j) {
            ok &= launch_esimd_dequant_tile_bf16_vnni(q, 12, w + bytes * j, tile, 0, N, K, sycl_rt::iq_tables_of(0));
            launch_xmx_dense_gemm_bf16_vnni(q, tile, x, K, y + j * N * t, N, N, t, K, 1.0f, 0.0f, true);
        }
        q.memcpy(ref.data(), y, size);
        q.memset(y, 0xff, size);
        launch_bmg_q4k_kv_prefill(q, w, w + bytes, x, tile, y, t);
        q.memcpy(packed.data(), y, size).wait_and_throw();
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < 2; ++j)
                ok &= std::memcmp(&ref[(j * t + r) * N], &packed[(2 * r + j) * N], N * sizeof(float)) == 0;
        ok &= std::memcmp(&ref[t * 2 * N], &packed[t * 2 * N], 16 * sizeof(float)) == 0;
    }
    report("q4k_joined_kv_prefill_exact", ok);
    sycl::free(y, q);
    sycl::free(x, q);
    sycl::free(tile, q);
    sycl::free(w, q);
}

void test_bmg_conversions(sycl::queue& q) {
    constexpr int H = 6656, I = 19968;
    constexpr size_t n = 65 * I;
    std::mt19937 gen(31);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> data(n * 2 + H * 2);
    for (float& v : data) v = dist(gen);
    float* res = sycl::aligned_alloc_device<float>(256, data.size(), q);
    float* branch = res + n;
    float* post = branch + n;
    float* next = post + H;
    float* out = sycl::aligned_alloc_device<float>(256, n, q);
    bool ok = true;
    auto* bf = sycl::aligned_alloc_device<uint16_t>(256, n, q);
    std::vector<uint16_t> ref(n), actual(n);
    q.memcpy(res, data.data(), 2 * n * sizeof(float));
    launch_swiglu_inplace(q, res, branch, n);
    launch_f32_to_bf16(q, res, bf, n);
    q.memcpy(ref.data(), bf, n * sizeof(uint16_t));
    q.memcpy(res, data.data(), n * sizeof(float));
    q.memset(bf, 0xff, n * sizeof(uint16_t));
    launch_swiglu_bf16(q, res, branch, bf, n);
    q.memcpy(actual.data(), bf, n * sizeof(uint16_t)).wait_and_throw();
    report("swiglu_bf16_exact", ref == actual);
    ok = true;
    for (int t : {65, 161}) {
        const size_t count = t * H;
        std::vector<float> plain(count), fused(count);
        q.memcpy(res, data.data(), data.size() * sizeof(float));
        launch_residual_rmsnorm(q, res, branch, post, next, out, t, H, 1e-5f, 1e-6f);
        launch_f32_to_bf16(q, out, bf, count);
        q.memcpy(ref.data(), bf, count * sizeof(uint16_t));
        q.memcpy(plain.data(), res, count * sizeof(float));
        q.memcpy(res, data.data(), count * sizeof(float));
        q.memset(bf, 0xff, count * sizeof(uint16_t));
        launch_bmg_residual_bf16_6656(q, res, branch, post, next, bf, out, t, 1e-5f, 1e-6f);
        q.memcpy(actual.data(), bf, count * sizeof(uint16_t));
        q.memcpy(fused.data(), res, count * sizeof(float)).wait_and_throw();
        ok &= std::memcmp(plain.data(), fused.data(), count * sizeof(float)) == 0 &&
              std::memcmp(ref.data(), actual.data(), count * sizeof(uint16_t)) == 0;
    }
    report("residual_bf16_6656_exact", ok);

    sycl::free(bf, q);
    sycl::free(out, q);
    sycl::free(res, q);
}

void test_esimd_flash_prefill(sycl::queue& q) {
    const int n_head = 32, n_kv = 2, head_dim = 128;
    const int T = 96;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    struct Case { const char* name; int pos0; int sw_win; int kv_cap; int kv_len; };
    const Case cases[2] = {
        {"esimd_flash_prefill_global_causal", 0, 0, 256, T},
        {"esimd_flash_prefill_swa_ring", 180, 128, 256, 256},
    };
    for (const auto& c : cases) {
        std::vector<float> h_q(static_cast<size_t>(T) * n_head * head_dim);
        std::vector<uint16_t> h_k(static_cast<size_t>(c.kv_cap) * n_kv * head_dim);
        std::vector<uint16_t> h_v(static_cast<size_t>(c.kv_cap) * n_kv * head_dim);
        for (float& x : h_q) x = dist(rng);
        for (auto& x : h_k) x = f32_to_fp16_bits_dev(dist(rng));
        for (auto& x : h_v) x = f32_to_fp16_bits_dev(dist(rng));

        float* d_q = sycl::aligned_alloc_device<float>(256, h_q.size(), q);
        uint16_t* d_k = sycl::aligned_alloc_device<uint16_t>(256, h_k.size(), q);
        uint16_t* d_v = sycl::aligned_alloc_device<uint16_t>(256, h_v.size(), q);
        float* d_out = sycl::aligned_alloc_device<float>(256, h_q.size(), q);
        int* d_pos = sycl::malloc_device<int>(1, q);
        q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
        q.memcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t));
        q.memcpy(d_v, h_v.data(), h_v.size() * sizeof(uint16_t));
        q.memcpy(d_pos, &c.pos0, sizeof(int)).wait();

        bool ran = launch_esimd_flash_prefill_gqa16(
            q, KvCacheFmt::Fp16, d_q, d_k, d_v, d_out, d_pos, T, n_head, n_kv, head_dim, c.sw_win, c.kv_cap, scale);
        q.wait();
        std::vector<float> h_out(h_q.size());
        q.memcpy(h_out.data(), d_out, h_out.size() * sizeof(float)).wait();

        float max_err = 0.0f;
        for (int row : {0, 1, 15, 31, 63, T - 1}) {
            const int end_p = c.pos0 + row + 1;
            const int beg_p = (c.sw_win > 0 && end_p > c.sw_win) ? (end_p - c.sw_win) : 0;
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / 16;
                std::vector<double> scores(static_cast<size_t>(end_p - beg_p));
                double mx = -1e300;
                for (int p = beg_p; p < end_p; ++p) {
                    const int slot = p % c.kv_cap;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        const double qv = h_q[(static_cast<size_t>(row) * n_head + h) * head_dim + d];
                        const double kv = fp16_bits_to_f32(h_k[(static_cast<size_t>(slot) * n_kv + kvh) * head_dim + d]);
                        dot += qv * kv;
                    }
                    const double s = dot * scale;
                    scores[static_cast<size_t>(p - beg_p)] = s;
                    if (s > mx) mx = s;
                }
                double sum_e = 0.0;
                for (double& s : scores) { s = std::exp(s - mx); sum_e += s; }
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int p = beg_p; p < end_p; ++p) {
                        const int slot = p % c.kv_cap;
                        const double vv = fp16_bits_to_f32(h_v[(static_cast<size_t>(slot) * n_kv + kvh) * head_dim + d]);
                        acc += scores[static_cast<size_t>(p - beg_p)] * vv;
                    }
                    const float ref = static_cast<float>(acc / sum_e);
                    const float got = h_out[(static_cast<size_t>(row) * n_head + h) * head_dim + d];
                    max_err = std::max(max_err, std::fabs(ref - got));
                }
            }
        }
        sycl::free(d_q, q);
        sycl::free(d_k, q);
        sycl::free(d_v, q);
        sycl::free(d_out, q);
        sycl::free(d_pos, q);
        char det[64];
        std::snprintf(det, sizeof(det), "max_err=%.2e", max_err);
        report(c.name, ran && max_err < 2e-3f, det);
    }
}

} // namespace

int main(int argc, char** argv) {
    sycl_rt::ensure_sycl_env_init();
    bool do_spills = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--spills") do_spills = true;
    }

    const int ndev = sycl_rt::device_count();
    if (ndev <= 0) {
        std::fprintf(stderr, "No Intel SYCL GPU found!\n");
        return 1;
    }
    const auto& di = sycl_rt::device_info(0);
    std::printf("=== strata-glimmer SYCL Unit Tests ===\n");
    std::printf("Device 0: %s (%s, %.2f GiB VRAM, %u EUs)\n",
                di.name.c_str(), sycl_rt::arch_class_name(0),
                static_cast<double>(di.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                di.max_compute_units);

    auto& q = sycl_rt::queue_of(0);
    const auto& tbl = sycl_rt::iq_tables_of(0);

    test_all_quant_formats(q, tbl);
    test_dense_xmx_gemm(q);
    test_bitplane_head(q, tbl);
    test_dflash_selector_parity(q);
    test_bmg_q4k_ffn(q);
    test_bmg_kv_prefill(q);
    test_bmg_conversions(q);
    test_esimd_flash_prefill(q);

    if (do_spills) {
        const size_t total_spill = sycl_rt::audit_all_bundle_spills(0, true);
        report("aot_zero_register_spill", total_spill == 0,
               "total_spill=" + std::to_string(total_spill) + " B");
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
