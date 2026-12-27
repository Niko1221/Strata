// engine/tests/dsv41/ds4_q10_cuda_test.cu
// Cleanroom CUDA GPU unit test for strata-dsv41:
//   1. Q1_0 (qt=41) CUDA dequant_rows (F16 + BF16), f16_rows, mv (dense GEMV), gate_up, down vs FP64 ref
//   2. CUDA engram_dequant & engram_dequant_tok for all 3 formats: BF16 (fmt=4), Q8_0 (fmt=5), IQ4_NL (fmt=2)

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "ds4_q10_cpu.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

double ref_q10_elem(const uint8_t* blk, int j) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = (double) strata::kernels::f32_from_f16(dh);
    return ((blk[2 + (j >> 3)] >> (j & 7)) & 1) ? d : -d;
}

double ref_bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return (double) f;
}

void test_cuda_q10() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    CHECK(iq::supported(iq::kQ1_0), "iq::supported(Q1_0) must be true");
    CHECK(iq::f16_rows_ok(iq::kQ1_0), "iq::f16_rows_ok(Q1_0) must be true");
    CHECK(iq::block_values(iq::kQ1_0) == 128, "Q1_0 block_values must be 128");
    CHECK(iq::block_bytes(iq::kQ1_0) == 18, "Q1_0 block_bytes must be 18");
    CHECK(std::strcmp(iq::name(iq::kQ1_0), "Q1_0") == 0, "Q1_0 name mismatch");

    constexpr int D = 512;
    constexpr int FF = 256;
    constexpr int T = 4;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t d_rb = (size_t) (FF / 128) * 18;

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    auto make_q10 = [&](int rows, int cols) {
        std::vector<uint8_t> m((size_t) rows * (size_t) (cols / 128) * 18);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* p = m.data() + ((size_t) r * (cols / 128) + b) * 18;
                const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.25f);
                std::memcpy(p, &dh, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = (uint8_t) bdist(rng);
            }
        return m;
    };

    const auto h_w1 = make_q10(FF, D);
    const auto h_w3 = make_q10(FF, D);
    const auto h_w2 = make_q10(D, FF);

    // Pack one expert blob: [w1 | w3 | w2] at 256-byte aligned offsets
    const size_t off_w1 = 0;
    const size_t off_w3 = (h_w1.size() + 255u) & ~255u;
    const size_t off_w2 = (off_w3 + h_w3.size() + 255u) & ~255u;
    const size_t blob_bytes = off_w2 + h_w2.size();
    std::vector<uint8_t> h_blob(blob_bytes, 0);
    std::memcpy(h_blob.data() + off_w1, h_w1.data(), h_w1.size());
    std::memcpy(h_blob.data() + off_w3, h_w3.data(), h_w3.size());
    std::memcpy(h_blob.data() + off_w2, h_w2.data(), h_w2.size());

    std::vector<float> h_x((size_t) T * D);
    for (float& v : h_x) v = fdist(rng);

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_hid = nullptr, *d_y = nullptr, *d_mv = nullptr;
    uint16_t *d_deq16 = nullptr, *d_f16 = nullptr;
    int8_t *d_xq = nullptr, *d_hq = nullptr;
    float *d_xd = nullptr, *d_hd = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;

    CK(cudaMalloc(&d_blob, blob_bytes));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_deq16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_f16, (size_t) FF * D * 2));
    CK(cudaMalloc(&d_hid, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) T * D * 4));
    CK(cudaMalloc(&d_mv, (size_t) T * FF * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * D));
    CK(cudaMalloc(&d_xd, (size_t) T * (D / 32) * 4));
    CK(cudaMalloc(&d_hq, (size_t) T * FF));
    CK(cudaMalloc(&d_hd, (size_t) T * (FF / 32) * 4));
    CK(cudaMalloc(&d_grp_ptr, sizeof(unsigned long long)));
    CK(cudaMalloc(&d_grp_start, 2 * sizeof(int)));
    CK(cudaMalloc(&d_grp_ent, T * sizeof(int)));
    CK(cudaMalloc(&d_n_groups, sizeof(int)));

    CK(cudaMemcpy(d_blob, h_blob.data(), blob_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    const uint8_t* d_w1 = d_blob + off_w1;

    // 1. dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ1_0, d_w1, gu_rb, D, FF, d_deq16, /*bf16=*/false, 0),
          "iq::dequant_rows(Q1_0, F16) returned false");
    std::vector<uint16_t> h_deq16((size_t) FF * D);
    CK(cudaMemcpy(h_deq16.data(), d_deq16, h_deq16.size() * 2, cudaMemcpyDeviceToHost));
    double deq_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            deq_err = std::max(deq_err, std::abs((double) strata::kernels::f32_from_f16(h_deq16[(size_t) r * D + c]) - ref));
        }
    CHECK(deq_err == 0.0, "CUDA Q1_0 dequant_rows(F16) max_err=%g", deq_err);

    // 2. f16_rows
    CHECK(iq::f16_rows(iq::kQ1_0, d_w1, D, FF, d_f16, D, 0), "iq::f16_rows(Q1_0) returned false");
    std::vector<uint16_t> h_f16((size_t) FF * D);
    CK(cudaMemcpy(h_f16.data(), d_f16, h_f16.size() * 2, cudaMemcpyDeviceToHost));
    double f16_err = 0.0;
    for (int r = 0; r < FF; ++r)
        for (int c = 0; c < D; ++c) {
            const double ref = ref_q10_elem(h_w1.data() + (size_t) r * gu_rb + (size_t) (c / 128) * 18, c & 127);
            f16_err = std::max(f16_err, std::abs((double) strata::kernels::f32_from_f16(h_f16[(size_t) r * D + c]) - ref));
        }
    CHECK(f16_err == 0.0, "CUDA Q1_0 f16_rows max_err=%g", f16_err);

    // 3. Quantize activations with act_q8k and verify mv + gate_up + down against FP64 ref
    gg::act_q8k(d_x, T, D, d_xq, d_xd, 0);

    // 3a. iq::mv
    iq::MvJob job;
    job.w = d_w1;
    job.ld = gu_rb;
    job.type = iq::kQ1_0;
    job.k = D;
    job.n = FF;
    job.ncol = T;
    job.xq = d_xq;
    job.xd = d_xd;
    job.y = d_mv;
    job.ycs = FF;
    CHECK(iq::mv(&job, 1, 0), "iq::mv(Q1_0) returned false");

    // 3b. iq::gate_up + iq::down (1 group with T entries: entry e = (t << 3) | 0)
    const unsigned long long h_gptr = reinterpret_cast<unsigned long long>(d_blob);
    const int h_gstart[2] = {0, T};
    int h_gent[T];
    for (int t = 0; t < T; ++t) h_gent[t] = t << 3;
    const int h_ngrp = 1;
    CK(cudaMemcpy(d_grp_ptr, &h_gptr, sizeof(h_gptr), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_start, h_gstart, sizeof(h_gstart), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_ent, h_gent, sizeof(h_gent), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_n_groups, &h_ngrp, sizeof(h_ngrp), cudaMemcpyHostToDevice));

    iq::Args a;
    a.grp_ptr = d_grp_ptr;
    a.grp_start = d_grp_start;
    a.grp_ent = d_grp_ent;
    a.n_groups = d_n_groups;
    a.tr[0] = off_w1;
    a.tr[1] = off_w3;
    a.tr[2] = off_w2;
    a.n_embd = D;
    a.n_ff = FF;
    a.limit = 10.0f;
    a.xq = d_xq;
    a.xd = d_xd;
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;
    a.tg = iq::kQ1_0;
    a.td = iq::kQ1_0;

    // Wait: gate_up writes h[e] indexed by entry e (where e = t << 3), so allocate T*8 slots!
    // Use compact entry ids: token t -> entry e = t << 3 means h/part/hq/hd must have T*8 entries.
    // Reallocate d_hid, d_y, d_hq, d_hd for T*8 entries so e = t << 3 is in-bounds!
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_hq); cudaFree(d_hd);
    const int E_SLOTS = T * 8;
    CK(cudaMalloc(&d_hid, (size_t) E_SLOTS * FF * 4));
    CK(cudaMalloc(&d_y, (size_t) E_SLOTS * D * 4));
    CK(cudaMalloc(&d_hq, (size_t) E_SLOTS * FF));
    CK(cudaMalloc(&d_hd, (size_t) E_SLOTS * (FF / 32) * 4));
    CK(cudaMemset(d_hid, 0, (size_t) E_SLOTS * FF * 4));
    CK(cudaMemset(d_y, 0, (size_t) E_SLOTS * D * 4));
    a.hq = d_hq;
    a.hd = d_hd;
    a.h = d_hid;
    a.part = d_y;

    CHECK(iq::gate_up(a, 1, T, 0), "iq::gate_up(Q1_0) returned false");
    gg::act_q8k(d_hid, E_SLOTS, FF, d_hq, d_hd, 0);
    CHECK(iq::down(a, 1, T, 0), "iq::down(Q1_0) returned false");

    std::vector<float> h_mv((size_t) T * FF);
    std::vector<float> h_hid((size_t) E_SLOTS * FF), h_y((size_t) E_SLOTS * D);
    std::vector<int8_t> h_xq((size_t) T * D), h_hq((size_t) E_SLOTS * FF);
    std::vector<float> h_xd((size_t) T * (D / 32)), h_hd((size_t) E_SLOTS * (FF / 32));
    CK(cudaMemcpy(h_mv.data(), d_mv, h_mv.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hid.data(), d_hid, h_hid.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_hd.data(), d_hd, h_hd.size() * 4, cudaMemcpyDeviceToHost));

    auto ref_dot_q8 = [](const uint8_t* w, const int8_t* q, const float* d, int K) {
        double acc = 0.0;
        for (int b = 0; b < K / 128; ++b) {
            const uint8_t* wb = w + (size_t) b * 18;
            uint16_t dh;
            std::memcpy(&dh, wb, 2);
            const double dw = (double) strata::kernels::f32_from_f16(dh);
            for (int sb = 0; sb < 4; ++sb) {
                int64_t isum = 0;
                for (int j = 0; j < 32; ++j) {
                    const int idx = sb * 32 + j;
                    const int bit = (wb[2 + (idx >> 3)] >> (idx & 7)) & 1;
                    isum += bit ? (int64_t) q[b * 128 + idx] : -(int64_t) q[b * 128 + idx];
                }
                acc += dw * (double) d[b * 4 + sb] * (double) isum;
            }
        }
        return acc;
    };

    double mv_err = 0.0, gu_err = 0.0, dn_err = 0.0;
    for (int t = 0; t < T; ++t) {
        const int e = t << 3;
        for (int r = 0; r < FF; ++r) {
            const double g = ref_dot_q8(h_w1.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            const double u = ref_dot_q8(h_w3.data() + (size_t) r * gu_rb, h_xq.data() + (size_t) t * D,
                                        h_xd.data() + (size_t) t * (D / 32), D);
            mv_err = std::max(mv_err, std::abs((double) h_mv[(size_t) t * FF + r] - g));
            const double ggv = std::min(g, (double) a.limit);
            const double uuv = std::max(-(double) a.limit, std::min((double) a.limit, u));
            const double ref = (ggv / (1.0 + std::exp(-ggv))) * uuv;
            gu_err = std::max(gu_err, std::abs((double) h_hid[(size_t) e * FF + r] - ref));
        }
        for (int r = 0; r < D; ++r) {
            const double ref = ref_dot_q8(h_w2.data() + (size_t) r * d_rb, h_hq.data() + (size_t) e * FF,
                                          h_hd.data() + (size_t) e * (FF / 32), FF);
            dn_err = std::max(dn_err, std::abs((double) h_y[(size_t) e * D + r] - ref));
        }
    }
    CHECK(mv_err < 1e-4, "CUDA Q1_0 mv max_err=%g", mv_err);
    CHECK(gu_err < 1e-4, "CUDA Q1_0 gate_up max_err=%g", gu_err);
    CHECK(dn_err < 1e-4, "CUDA Q1_0 down max_err=%g", dn_err);
    std::printf("  [GPU Q1_0] deq=%.1e f16=%.1e mv=%.3e gate_up=%.3e down=%.3e PASS\n",
                deq_err, f16_err, mv_err, gu_err, dn_err);

    // 5. Prompt-set Q1_0 (set_gate_up + set_down with 32 rows: exercises HIP WMMA hipk::set_kernel_r<kQ1_0> on gfx11/12 & CUDA TC/scalar)
    {
        constexpr int R = 32;
        std::vector<float> h_xf((size_t) R * D);
        std::vector<uint16_t> h_xf16((size_t) R * D);
        std::vector<int> h_idx(R);
        for (int r = 0; r < R; ++r) {
            h_idx[r] = r;
            for (int c = 0; c < D; ++c) {
                const float v = fdist(rng);
                h_xf[(size_t) r * D + c] = v;
                h_xf16[(size_t) r * D + c] = strata::kernels::f16_from_f32(v);
            }
        }
        const int h_bounds[2] = {0, R};
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, sizeof(h_bounds)));
        CK(cudaMalloc(&d_ix, (size_t) R * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) R * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) R * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) R * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) R * D * sizeof(float)));
        CK(cudaMemcpy(d_b, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ix, h_idx.data(), (size_t) R * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf, h_xf.data(), (size_t) R * D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xf16, h_xf16.data(), (size_t) R * D * sizeof(uint16_t), cudaMemcpyHostToDevice));

        iq::SetArgs sa{};
        sa.wbase = d_blob;
        sa.stride = blob_bytes;
        sa.tr[0] = off_w1;
        sa.tr[1] = off_w3;
        sa.tr[2] = off_w2;
        sa.bounds = d_b;
        sa.row0 = 0;
        sa.max_rows = R;
        sa.n_exp = 1;
        sa.n_embd = D;
        sa.n_ff = FF;
        sa.limit = 0.0f;
        sa.xf = d_xf;
        sa.xf16 = d_xf16;
        sa.idx = d_ix;
        sa.ldx = D;
        sa.h = d_h16;
        sa.ldo = FF;
        sa.tg = iq::kQ1_0;
        sa.td = iq::kQ1_0;

        const long long launches_before = iq::hipk_launches();
        CHECK(iq::set_gate_up(sa, nullptr), "iq::set_gate_up(Q1_0, 32 rows) failed");
        sa.xh = d_h16;
        sa.ldx = FF;
        sa.y = d_sy;
        sa.ldo = D;
        CHECK(iq::set_down(sa, nullptr), "iq::set_down(Q1_0, 32 rows) failed");
        CK(cudaDeviceSynchronize());
        const long long launches_after = iq::hipk_launches();

        std::vector<uint16_t> h_h16((size_t) R * FF);
        std::vector<float> h_sy((size_t) R * D);
        CK(cudaMemcpy(h_h16.data(), d_h16, (size_t) R * FF * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sy.data(), d_sy, (size_t) R * D * sizeof(float), cudaMemcpyDeviceToHost));

        double max_h_err = 0.0, max_y_err = 0.0;
        std::vector<double> ref_h((size_t) R * FF);
        for (int r = 0; r < R; ++r) {
            for (int o = 0; o < FF; ++o) {
                double gv = 0.0, uv = 0.0;
                const uint8_t* gr = h_w1.data() + (size_t) o * gu_rb;
                const uint8_t* ur = h_w3.data() + (size_t) o * gu_rb;
                for (int c = 0; c < D; ++c) {
                    const double xv = (double) strata::kernels::f32_from_f16(h_xf16[(size_t) r * D + c]);
                    gv += xv * ref_q10_elem(gr + (size_t) (c / 128) * 18, c & 127);
                    uv += xv * ref_q10_elem(ur + (size_t) (c / 128) * 18, c & 127);
                }
                const double hv = (gv / (1.0 + std::exp(-gv))) * uv;
                const float h_got = strata::kernels::f32_from_f16(h_h16[(size_t) r * FF + o]);
                ref_h[(size_t) r * FF + o] = (double) strata::kernels::f32_from_f16(strata::kernels::f16_from_f32((float) hv));
                max_h_err = std::max(max_h_err, std::abs((double) h_got - hv));
            }
            for (int o = 0; o < D; ++o) {
                double dv = 0.0;
                const uint8_t* dr = h_w2.data() + (size_t) o * d_rb;
                for (int c = 0; c < FF; ++c) {
                    dv += ref_h[(size_t) r * FF + c] * ref_q10_elem(dr + (size_t) (c / 128) * 18, c & 127);
                }
                max_y_err = std::max(max_y_err, std::abs((double) h_sy[(size_t) r * D + o] - dv));
            }
        }
        CHECK(max_h_err < 1.5e-2, "GPU Q1_0 set_gate_up max_err=%g", max_h_err);
        CHECK(max_y_err < 2.5e-2, "GPU Q1_0 set_down max_err=%g", max_y_err);
        std::printf("  [GPU Q1_0 set_gate_up+set_down (32 rows, hipk_delta=%lld)] h_err=%.3e y_err=%.3e PASS\n",
                    (long long) (launches_after - launches_before), max_h_err, max_y_err);
        cudaFree(d_b);
        cudaFree(d_ix);
        cudaFree(d_xf);
        cudaFree(d_xf16);
        cudaFree(d_h16);
        cudaFree(d_sy);
    }

    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_deq16); cudaFree(d_f16);
    cudaFree(d_hid); cudaFree(d_y); cudaFree(d_mv);
    cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
    cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
}

void test_cuda_engram_3formats() {
    using namespace strata::ds4;
    constexpr int T = 3;
    constexpr int cols = 4;
    constexpr int hd = 256;
    constexpr size_t row_stride = 512;  // max(256, BF16=512, Q8_0=272)
    constexpr size_t per_tok = (size_t) cols * (row_stride + hd / 32);

    std::mt19937 rng(999);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);

    uint8_t* d_rows = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_rows, (size_t) T * per_tok));
    CK(cudaMalloc(&d_out, (size_t) T * cols * hd * 4));

    // Format 4: BF16 (1214 safetensors)
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e) {
                    const float f = fdist(rng);
                    uint32_t u;
                    std::memcpy(&u, &f, 4);
                    dst[e] = (uint16_t) (u >> 16);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 4, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride);
                for (int e = 0; e < hd; ++e)
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref_bf16_to_f64(src[e])));
            }
        CHECK(err == 0.0, "CUDA Engram BF16 (fmt=4) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=4 BF16] max_err=%.1e PASS\n", err);
    }

    // Format 5: Q8_0 GGUF
    {
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 34;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 5, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 34;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) (int8_t) blk[2 + (e & 31)];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram Q8_0 (fmt=5) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=5 Q8_0] max_err=%.3e PASS\n", err);
    }

    // Format 2: IQ4_NL GGUF with padded row_stride=512
    {
        static constexpr int8_t kIq4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::vector<uint8_t> h_tok((size_t) T * per_tok, 0);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                uint8_t* dst = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int b = 0; b < hd / 32; ++b) {
                    uint8_t* blk = dst + (size_t) b * 18;
                    const uint16_t dh = strata::kernels::f16_from_f32(fdist(rng) * 0.1f);
                    std::memcpy(blk, &dh, 2);
                    for (int j = 0; j < 16; ++j) blk[2 + j] = (uint8_t) bdist(rng);
                }
            }
        CK(cudaMemcpy(d_rows, h_tok.data(), h_tok.size(), cudaMemcpyHostToDevice));
        engram_dequant_tok(d_rows, per_tok, cols, T, hd, d_out, 0, 2, row_stride);
        std::vector<float> h_out((size_t) T * cols * hd);
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < cols; ++c) {
                const uint8_t* src = h_tok.data() + (size_t) t * per_tok + (size_t) c * row_stride;
                for (int e = 0; e < hd; ++e) {
                    const uint8_t* blk = src + (size_t) (e / 32) * 18;
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const int j = e & 31;
                    const uint8_t q = blk[2 + (j & 15)];
                    const int nib = (j < 16) ? (q & 0x0f) : (q >> 4);
                    const double ref = (double) strata::kernels::f32_from_f16(dh) * (double) kIq4[nib];
                    err = std::max(err, std::abs((double) h_out[((size_t) t * cols + c) * hd + e] - ref));
                }
            }
        CHECK(err < 1e-6, "CUDA Engram IQ4_NL (fmt=2) max_err=%g", err);
        std::printf("  [CUDA Engram fmt=2 IQ4_NL] max_err=%.3e PASS\n", err);
    }

    cudaFree(d_rows);
    cudaFree(d_out);
}

void test_cuda_q5k_and_wmma() {
    namespace iq = strata::ds4::gguf::iq;
    namespace gg = strata::ds4::gguf;

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    // 1. Q5_K dequant_rows (k=1280 like wq_b, non-multiple of 1024!) + mv (NC=1 vs NC=6 bit-exact!)
    constexpr int K = 1280;
    constexpr int N = 131;  // non-multiple of 32 to test edge warps
    constexpr int T = 6;
    const size_t rb = (size_t) (K / 256) * 176;
    const size_t ld = (rb + 15u) & ~15u;  // 16-byte aligned (880 is already 16-byte aligned!)

    std::vector<uint8_t> h_w((size_t) N * ld, 0);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* p = h_w.data() + (size_t) r * ld + (size_t) b * 176;
            const uint16_t d = strata::kernels::f16_from_f32(fdist(rng) * 0.05f);
            const uint16_t dm = strata::kernels::f16_from_f32(std::abs(fdist(rng)) * 0.02f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            for (int i = 4; i < 176; ++i) p[i] = (uint8_t) bdist(rng);
        }
    }
    auto ref_q5k_val = [](const uint8_t* blk, int idx) -> float {
        const int ib = idx >> 5;
        const int j = idx & 31;
        uint16_t d16, dm16;
        std::memcpy(&d16, blk, 2);
        std::memcpy(&dm16, blk + 2, 2);
        const float d = strata::kernels::f32_from_f16(d16);
        const float dm = strata::kernels::f32_from_f16(dm16);
        const uint8_t* scb = blk + 4;
        int sc, m;
        if (ib < 4) {
            sc = scb[ib] & 63;
            m = scb[ib + 4] & 63;
        } else {
            sc = (scb[ib + 4] & 15) | ((scb[ib - 4] >> 6) << 4);
            m = (scb[ib + 4] >> 4) | ((scb[ib] >> 6) << 4);
        }
        const uint8_t* qs = blk + 48 + 32 * (ib >> 1);
        const uint8_t* qh = blk + 16;
        const int q = ((qs[j] >> (4 * (ib & 1))) & 15) | (((qh[j] >> ib) & 1) << 4);
        return (d * (float) sc) * (float) q - (dm * (float) m);
    };

    uint8_t* d_w = nullptr;
    uint16_t* d_dq = nullptr;
    float *d_x = nullptr, *d_y6 = nullptr, *d_y1 = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xd = nullptr;
    CK(cudaMalloc(&d_w, h_w.size()));
    CK(cudaMalloc(&d_dq, (size_t) N * K * 2));
    CK(cudaMalloc(&d_x, (size_t) T * K * 4));
    CK(cudaMalloc(&d_xq, (size_t) T * K));
    CK(cudaMalloc(&d_xd, (size_t) T * (K / 32) * 4));
    CK(cudaMalloc(&d_y6, (size_t) T * N * 4));
    CK(cudaMalloc(&d_y1, (size_t) N * 4));

    CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) T * K);
    for (float& v : h_x) v = fdist(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // Q5_K dequant_rows (F16)
    CHECK(iq::dequant_rows(iq::kQ5_K, d_w, ld, K, N, d_dq, false, 0), "iq::dequant_rows(Q5_K, F16) failed");
    std::vector<uint16_t> h_dq((size_t) N * K);
    CK(cudaMemcpy(h_dq.data(), d_dq, h_dq.size() * 2, cudaMemcpyDeviceToHost));
    double dq_err = 0.0;
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c) {
            const float ref = ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
            const float ref16 = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(ref));
            const float got = strata::kernels::f32_from_f16(h_dq[(size_t) r * K + c]);
            dq_err = std::max(dq_err, std::abs((double) got - (double) ref16));
        }
    CHECK(dq_err < 1e-4, "CUDA Q5_K dequant_rows(F16) max_err=%g", dq_err);

    // Q5_K mv: NC=6 vs FP64 ref AND NC=1 bit-exact match with col 0 of NC=6!
    gg::act_q8k(d_x, T, K, d_xq, d_xd, 0);
    iq::MvJob j6{};
    j6.w = d_w; j6.ld = ld; j6.type = iq::kQ5_K; j6.k = K; j6.n = N; j6.ncol = T;
    j6.xq = d_xq; j6.xd = d_xd; j6.y = d_y6; j6.ycs = N;
    CHECK(iq::mv(&j6, 1, 0), "iq::mv(Q5_K, NC=6) failed");
    iq::MvJob j1 = j6;
    j1.ncol = 1; j1.y = d_y1;
    CHECK(iq::mv(&j1, 1, 0), "iq::mv(Q5_K, NC=1) failed");

    std::vector<float> h_y6((size_t) T * N), h_y1(N);
    std::vector<int8_t> h_xq((size_t) T * K);
    std::vector<float> h_xd((size_t) T * (K / 32));
    CK(cudaMemcpy(h_y6.data(), d_y6, h_y6.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_xd.data(), d_xd, h_xd.size() * 4, cudaMemcpyDeviceToHost));

    double mv6_err = 0.0;
    int bit_diffs = 0;
    for (int r = 0; r < N; ++r) {
        if (std::memcmp(&h_y1[r], &h_y6[r], 4) != 0) ++bit_diffs;
        for (int t = 0; t < T; ++t) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) {
                const double wv = (double) ref_q5k_val(h_w.data() + (size_t) r * ld + (size_t) (c / 256) * 176, c & 255);
                const double xv = (double) h_xq[(size_t) t * K + c] * (double) h_xd[(size_t) t * (K / 32) + (c >> 5)];
                acc += wv * xv;
            }
            mv6_err = std::max(mv6_err, std::abs((double) h_y6[(size_t) t * N + r] - acc));
        }
    }
    CHECK(mv6_err < 1e-3, "CUDA Q5_K mv(NC=6) max_err=%g", mv6_err);
    CHECK(bit_diffs == 0, "CUDA Q5_K mv NC=1 vs NC=6 bit_diffs=%d", bit_diffs);

    // 2. Cleanroom WMMA FP16->FP32 GEMM (sm_70+) or Pascal (sm_6x) safe rejection + f16_to_f32 check
#if !defined(STRATA_USE_HIP)
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    constexpr int GM = 100, GN = 192, GK = 256;
    std::vector<uint16_t> h_a((size_t) GM * GK), h_b((size_t) GN * GK);
    std::vector<float> h_c0((size_t) GM * GN), h_c((size_t) GM * GN);
    for (auto& v : h_a) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_b) v = strata::kernels::f16_from_f32(fdist(rng) * 0.5f);
    for (auto& v : h_c0) v = fdist(rng);

    uint16_t *d_a = nullptr, *d_b = nullptr;
    float* d_c = nullptr;
    CK(cudaMalloc(&d_a, h_a.size() * 2));
    CK(cudaMalloc(&d_b, h_b.size() * 2));
    CK(cudaMalloc(&d_c, h_c.size() * 4));
    CK(cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_c, h_c0.data(), h_c0.size() * 4, cudaMemcpyHostToDevice));

    if (cc_major >= 7) {
        CHECK(!iq::use_fp32_dense_gemm(), "sm_%d0+ should not default to Pascal FP32 dense GEMM", cc_major);
        CHECK(iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0), "gemm_f16_f32_wmma failed");
        CK(cudaMemcpy(h_c.data(), d_c, h_c.size() * 4, cudaMemcpyDeviceToHost));
        double gemm_err = 0.0;
        for (int r = 0; r < GM; ++r)
            for (int c = 0; c < GN; ++c) {
                double acc = 1.5 * (double) h_c0[(size_t) r * GN + c];
                for (int k = 0; k < GK; ++k)
                    acc += (double) strata::kernels::f32_from_f16(h_a[(size_t) r * GK + k]) *
                           (double) strata::kernels::f32_from_f16(h_b[(size_t) c * GK + k]);
                gemm_err = std::max(gemm_err, std::abs((double) h_c[(size_t) r * GN + c] - acc));
            }
        CHECK(gemm_err < 1e-3, "CUDA WMMA GEMM max_err=%g", gemm_err);
        std::printf("  [CUDA Q5_K + WMMA] dq=%.2e mv6=%.3e bit_diffs=%d wmma=%.3e PASS\n",
                    dq_err, mv6_err, bit_diffs, gemm_err);
    } else {
        CHECK(iq::use_fp32_dense_gemm(), "Pascal (sm_%dx) must default to FP32 dense GEMM", cc_major);
        CHECK(!iq::gemm_f16_f32_wmma(d_b, GK, d_a, GK, d_c, GN, GM, GN, GK, 1.5f, 0),
              "Pascal (sm_%dx) must reject WMMA GEMM cleanly", cc_major);
        float* d_af = nullptr;
        CK(cudaMalloc(&d_af, (size_t) GM * GK * sizeof(float)));
        iq::f16_to_f32(d_a, GK, d_af, GK, GM, GK, 0);
        std::vector<float> h_af((size_t) GM * GK);
        CK(cudaMemcpy(h_af.data(), d_af, h_af.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double f16_f32_err = 0.0;
        for (size_t i = 0; i < h_a.size(); ++i)
            f16_f32_err = std::max(f16_f32_err, std::abs((double) h_af[i] - (double) strata::kernels::f32_from_f16(h_a[i])));
        CHECK(f16_f32_err == 0.0, "Pascal f16_to_f32 max_err=%g", f16_f32_err);
        cudaFree(d_af);
        std::printf("  [CUDA Q5_K + Pascal FP32] dq=%.2e mv6=%.3e bit_diffs=%d f16_to_f32=%.1e wmma_rejected=ok PASS\n",
                    dq_err, mv6_err, bit_diffs, f16_f32_err);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
#else
    std::printf("  [HIP Q5_K] dq=%.2e mv6=%.3e bit_diffs=%d PASS\n", dq_err, mv6_err, bit_diffs);
#endif

    cudaFree(d_w); cudaFree(d_dq); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_xd);
    cudaFree(d_y6); cudaFree(d_y1);
}

void bench_q10_1214() {
    namespace iq = strata::ds4::gguf::iq;

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
#if defined(STRATA_USE_HIP)
    const char* arch = prop.gcnArchName;
#else
    const char* arch = "cuda";
#endif
    std::printf("\n=== Q1_0 1214 MoE Benchmark (D=5120, FF=2304) on %s (%s) ===\n", prop.name, arch);

    constexpr int D = 5120, FF = 2304, NEXP = 8, GROUPS = 6;
    const size_t gu_rb = (size_t) (D / 128) * 18;
    const size_t dn_rb = (size_t) (FF / 128) * 18;
    const size_t gu_bytes = (size_t) FF * gu_rb;
    const size_t dn_bytes = (size_t) D * dn_rb;
    const size_t off_w1 = 0;
    const size_t off_w3 = (gu_bytes + 255) & ~(size_t) 255;
    const size_t off_w2 = (off_w3 + gu_bytes + 255) & ~(size_t) 255;
    const size_t stride = (off_w2 + dn_bytes + 255) & ~(size_t) 255;

    uint8_t* d_wb = nullptr;
    CK(cudaMalloc(&d_wb, stride * NEXP));
    CK(cudaMemset(d_wb, 0x3c, stride * NEXP));

    {
        constexpr int MAX_T = 8;
        int8_t *d_xq = nullptr, *d_hq = nullptr;
        float *d_xd = nullptr, *d_hd = nullptr, *d_hid = nullptr, *d_part = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int *d_grp_start = nullptr, *d_grp_ent = nullptr, *d_n_groups = nullptr;
        CK(cudaMalloc(&d_xq, (size_t) MAX_T * D));
        CK(cudaMalloc(&d_xd, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMalloc(&d_hq, (size_t) MAX_T * 8 * FF));
        CK(cudaMalloc(&d_hd, (size_t) MAX_T * 8 * (FF / 32) * 4));
        CK(cudaMalloc(&d_hid, (size_t) MAX_T * 8 * FF * 4));
        CK(cudaMalloc(&d_part, (size_t) MAX_T * 8 * D * 4));
        CK(cudaMalloc(&d_grp_ptr, GROUPS * sizeof(unsigned long long)));
        CK(cudaMalloc(&d_grp_start, (GROUPS + 1) * sizeof(int)));
        CK(cudaMalloc(&d_grp_ent, MAX_T * GROUPS * sizeof(int)));
        CK(cudaMalloc(&d_n_groups, sizeof(int)));
        CK(cudaMemset(d_xq, 1, (size_t) MAX_T * D));
        CK(cudaMemset(d_xd, 0x3f, (size_t) MAX_T * (D / 32) * 4));
        CK(cudaMemset(d_hq, 1, (size_t) MAX_T * 8 * FF));
        CK(cudaMemset(d_hd, 0x3f, (size_t) MAX_T * 8 * (FF / 32) * 4));

        std::vector<unsigned long long> h_ptr(GROUPS);
        for (int g = 0; g < GROUPS; ++g) h_ptr[g] = (unsigned long long) (uintptr_t) (d_wb + (size_t) g * stride);
        CK(cudaMemcpy(d_grp_ptr, h_ptr.data(), GROUPS * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        const int ng = GROUPS;
        CK(cudaMemcpy(d_n_groups, &ng, sizeof(int), cudaMemcpyHostToDevice));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int ne : {1, 4, 8}) {
            std::vector<int> h_st(GROUPS + 1), h_ent(GROUPS * ne);
            for (int g = 0; g <= GROUPS; ++g) h_st[g] = g * ne;
            for (int g = 0; g < GROUPS; ++g)
                for (int t = 0; t < ne; ++t) h_ent[g * ne + t] = (t << 3) + g;
            CK(cudaMemcpy(d_grp_start, h_st.data(), (GROUPS + 1) * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_grp_ent, h_ent.data(), GROUPS * ne * sizeof(int), cudaMemcpyHostToDevice));

            iq::Args a{};
            a.grp_ptr = d_grp_ptr; a.grp_start = d_grp_start; a.grp_ent = d_grp_ent; a.n_groups = d_n_groups;
            a.tr[0] = off_w1; a.tr[1] = off_w3; a.tr[2] = off_w2;
            a.n_embd = D; a.n_ff = FF; a.limit = 7.0f;
            a.xq = d_xq; a.xd = d_xd; a.hq = d_hq; a.hd = d_hd;
            a.h = d_hid; a.part = d_part;
            a.tg = iq::kQ1_0; a.td = iq::kQ1_0;

            for (int i = 0; i < 5; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaDeviceSynchronize());
            constexpr int ITERS = 40;
            CK(cudaEventRecord(ev0));
            for (int i = 0; i < ITERS; ++i) { iq::gate_up(a, GROUPS, ne, nullptr); iq::down(a, GROUPS, ne, nullptr); }
            CK(cudaEventRecord(ev1));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double per_ms = ms / ITERS;
            const double bytes = (double) GROUPS * (2.0 * gu_bytes + dn_bytes);
            std::printf("  [Decode Q1_0 6-exp ne=%d] %.3f ms/layer (%.1f GB/s)\n", ne, per_ms, bytes / (per_ms * 1e6));
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_xq); cudaFree(d_xd); cudaFree(d_hq); cudaFree(d_hd);
        cudaFree(d_hid); cudaFree(d_part); cudaFree(d_grp_ptr);
        cudaFree(d_grp_start); cudaFree(d_grp_ent); cudaFree(d_n_groups);
    }

    {
        constexpr int MAX_R = 256;
        const int tot_r = NEXP * MAX_R;
        int *d_b = nullptr, *d_ix = nullptr;
        float *d_xf = nullptr, *d_sy = nullptr;
        uint16_t *d_xf16 = nullptr, *d_h16 = nullptr;
        CK(cudaMalloc(&d_b, (NEXP + 1) * sizeof(int)));
        CK(cudaMalloc(&d_ix, (size_t) tot_r * sizeof(int)));
        CK(cudaMalloc(&d_xf, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMalloc(&d_xf16, (size_t) tot_r * D * sizeof(uint16_t)));
        CK(cudaMalloc(&d_h16, (size_t) tot_r * FF * sizeof(uint16_t)));
        CK(cudaMalloc(&d_sy, (size_t) tot_r * D * sizeof(float)));
        std::vector<int> h_ix(tot_r);
        for (int i = 0; i < tot_r; ++i) h_ix[i] = i;
        CK(cudaMemcpy(d_ix, h_ix.data(), (size_t) tot_r * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_xf, 0x3c, (size_t) tot_r * D * sizeof(float)));
        CK(cudaMemset(d_xf16, 0x3c, (size_t) tot_r * D * sizeof(uint16_t)));

        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        for (int R : {32, 64, 128, 256}) {
            std::vector<int> h_b(NEXP + 1);
            for (int e = 0; e <= NEXP; ++e) h_b[e] = e * R;
            CK(cudaMemcpy(d_b, h_b.data(), (NEXP + 1) * sizeof(int), cudaMemcpyHostToDevice));
            iq::SetArgs sa{};
            sa.wbase = d_wb; sa.stride = stride;
            sa.tr[0] = off_w1; sa.tr[1] = off_w3; sa.tr[2] = off_w2;
            sa.bounds = d_b; sa.row0 = 0; sa.max_rows = R; sa.n_exp = NEXP;
            sa.n_embd = D; sa.n_ff = FF; sa.limit = 7.0f;
            sa.xf = d_xf; sa.xf16 = d_xf16; sa.idx = d_ix;
            sa.tg = iq::kQ1_0; sa.td = iq::kQ1_0;
            iq::SetArgs sd = sa;
            sa.ldx = D; sa.h = d_h16; sa.ldo = FF;
            sd.xh = d_h16; sd.ldx = FF; sd.y = d_sy; sd.ldo = D;

            for (int mode : {0, 1}) {
                if (mode == 1 && !iq::hipk_force(1)) continue;
                iq::hipk_force(mode);
                const long long b0 = iq::hipk_launches();
                for (int i = 0; i < 3; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaDeviceSynchronize());
                constexpr int ITERS = 15;
                CK(cudaEventRecord(ev0));
                for (int i = 0; i < ITERS; ++i) { iq::set_gate_up(sa, nullptr); iq::set_down(sd, nullptr); }
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                const long long b1 = iq::hipk_launches();
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double per_ms = ms / ITERS;
                const double flops = (double) NEXP * R * (6.0 * D * FF);
                std::printf("  [Prefill Q1_0 8exp x %3d rows | hipk=%d (delta=%lld)] %.3f ms (%.2f TFLOPS)\n",
                            R, mode, (long long) (b1 - b0), per_ms, flops / (per_ms * 1e9));
            }
            iq::hipk_force(-1);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_b); cudaFree(d_ix); cudaFree(d_xf); cudaFree(d_xf16); cudaFree(d_h16); cudaFree(d_sy);
    }
    cudaFree(d_wb);
}

// Regression test for #11671: partial WMMA/packed attention tiles (n_win = 1..15 at query positions 0..14)
// must stay strictly finite and match exact softmax reference n/(n+1) for zero Q/sinks and BF16 window=1.0.
void test_sparse_attn_partial_tile_finite() {
    constexpr int T = 32;
    constexpr int H = 16;
    constexpr int D = 512;
    constexpr int WIN = 64;
    const size_t q_elems = (size_t) T * H * D;
    const size_t win_rows = (size_t) (WIN + T);
    const size_t win_elems = win_rows * D;

    std::vector<uint16_t> h_win(win_elems, 0x3f80u);   // BF16 +1.0f
    float* d_q = nullptr;
    uint16_t* d_win = nullptr;
    uint8_t* d_ckv = nullptr;
    int* d_sel = nullptr;
    float* d_sink = nullptr;
    float* d_out = nullptr;

    CK(cudaMalloc(&d_q, q_elems * sizeof(float)));
    CK(cudaMalloc(&d_win, win_elems * sizeof(uint16_t)));
    CK(cudaMalloc(&d_ckv, 512));
    CK(cudaMalloc(&d_sel, (size_t) T * 16 * sizeof(int)));
    CK(cudaMalloc(&d_sink, (size_t) H * sizeof(float)));
    CK(cudaMalloc(&d_out, q_elems * sizeof(float)));

    CK(cudaMemset(d_q, 0, q_elems * sizeof(float)));
    CK(cudaMemcpy(d_win, h_win.data(), win_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ckv, 0, 512));
    CK(cudaMemset(d_sel, 0, (size_t) T * 16 * sizeof(int)));
    CK(cudaMemset(d_sink, 0, (size_t) H * sizeof(float)));

    strata::ds4::AttnRows ar{};
    ar.gen = 1;
    ar.p0 = 0;
    ar.t0 = 0;
    ar.win = WIN;
    ar.R = 0;
    ar.kcap = 0;

    std::vector<float> h_out(q_elems, 0.0f);
    for (int iter = 0; iter < 5; ++iter) {
        CK(cudaMemset(d_out, 0x7f, q_elems * sizeof(float)));   // poison output with NaNs before launch
        strata::ds4::sparse_attn(d_q, d_win, d_ckv, d_sel, 16, ar, d_sink, H, D, T,
                                 1.0f / std::sqrt((float) D), d_out, 0, strata::ds4::kKvFp4, 0, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_out.data(), d_out, q_elems * sizeof(float), cudaMemcpyDeviceToHost));
        int nonfinite = 0;
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            const double n = (double) (t + 1);
            const double want = n / (n + 1.0);
            for (int h = 0; h < H; ++h) {
                for (int c = 0; c < D; ++c) {
                    const float v = h_out[((size_t) t * H + h) * D + c];
                    if (!std::isfinite(v)) {
                        ++nonfinite;
                    } else {
                        max_err = std::max(max_err, std::abs((double) v - want));
                    }
                }
            }
        }
        CHECK(nonfinite == 0, "sparse_attn partial-tile iter=%d had %d nonfinite outputs", iter, nonfinite);
        CHECK(max_err < 1e-3, "sparse_attn partial-tile iter=%d max_err=%g (expected < 1e-3)", iter, max_err);
    }

    cudaFree(d_q);
    cudaFree(d_win);
    cudaFree(d_ckv);
    cudaFree(d_sel);
    cudaFree(d_sink);
    cudaFree(d_out);
    std::printf("  [PASS] sparse_attn partial-tile finiteness & accuracy (#11671)\n");
}

uint16_t ref_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) ((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void test_cuda_f16_dense() {
    namespace gg = strata::ds4::gguf;
    namespace x3 = strata::dsv41k::exl3;
    const int fail0 = g_failures;

    std::mt19937 rng(11890);
    std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
    const uint16_t special[6] = {0x3c01u, 0x0001u, 0x8000u, 0x3555u, 0xb955u, 0x4248u};

    constexpr int N = 192, K = 256, C0 = 128, NC = 64, T = 4;
    constexpr size_t XCS = K + 4, YCS = N + 3;
    std::vector<uint16_t> h_w((size_t) N * K), h_bf((size_t) N * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = i < 6 ? special[i] : strata::kernels::f16_from_f32(fdist(rng));
        h_bf[i] = ref_f32_to_bf16_rn(fdist(rng));
    }
    std::vector<float> h_x((size_t) T * XCS, 0.0f), h_bias(N), h_bf_bias(N);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) h_x[(size_t) t * XCS + k] = fdist(rng);
    for (int r = 0; r < N; ++r) {
        h_bias[r] = fdist(rng) * 0.25f;
        h_bf_bias[r] = fdist(rng) * 0.25f;
    }

    uint16_t *d_w = nullptr, *d_bf = nullptr, *d_out16 = nullptr;
    float *d_x = nullptr, *d_bias = nullptr, *d_bf_bias = nullptr, *d_y = nullptr, *d_y2 = nullptr;
    CK(cudaMalloc(&d_w, h_w.size() * 2));
    CK(cudaMalloc(&d_bf, h_bf.size() * 2));
    CK(cudaMalloc(&d_out16, h_w.size() * 2));
    CK(cudaMalloc(&d_x, h_x.size() * 4));
    CK(cudaMalloc(&d_bias, (size_t) N * 4));
    CK(cudaMalloc(&d_bf_bias, (size_t) N * 4));
    CK(cudaMalloc(&d_y, (size_t) T * YCS * 4));
    CK(cudaMalloc(&d_y2, (size_t) T * YCS * 4));
    CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bf, h_bf.data(), h_bf.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bias, h_bias.data(), (size_t) N * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bf_bias, h_bf_bias.data(), (size_t) N * 4, cudaMemcpyHostToDevice));

    x3::Mat mf{};
    mf.fmt = gg::kFmtF16;
    mf.raw = d_w;
    mf.k = K;
    mf.n = N;
    const x3::Mat mv_slice = gg::view(mf, C0, NC);
    CHECK(mv_slice.raw == (const void*) (d_w + (size_t) C0 * K), "gg::view(kFmtF16) wrong pointer stride");
    CHECK(mv_slice.ld == K && mv_slice.n == NC && mv_slice.fmt == gg::kFmtF16, "gg::view(kFmtF16) metadata mismatch");

    std::vector<uint16_t> h_out16(h_w.size());
    gg::rows(mf, d_out16, false, 0);
    CK(cudaMemcpy(h_out16.data(), d_out16, h_out16.size() * 2, cudaMemcpyDeviceToHost));
    int f16_diffs = 0;
    for (size_t i = 0; i < h_w.size(); ++i) f16_diffs += (h_out16[i] != h_w[i]);
    CHECK(f16_diffs == 0, "gg::rows(kFmtF16, bf16=false) diffs=%d", f16_diffs);

    gg::rows(mv_slice, d_out16, false, 0);
    CK(cudaMemcpy(h_out16.data(), d_out16, (size_t) NC * K * 2, cudaMemcpyDeviceToHost));
    int slice_diffs = 0;
    for (size_t i = 0; i < (size_t) NC * K; ++i) slice_diffs += (h_out16[i] != h_w[(size_t) C0 * K + i]);
    CHECK(slice_diffs == 0, "gg::rows(view(kFmtF16), bf16=false) diffs=%d", slice_diffs);

    gg::rows(mf, d_out16, true, 0);
    CK(cudaMemcpy(h_out16.data(), d_out16, h_out16.size() * 2, cudaMemcpyDeviceToHost));
    int bf_diffs = 0;
    for (size_t i = 0; i < h_w.size(); ++i) {
        const uint16_t exp = ref_f32_to_bf16_rn(strata::kernels::f32_from_f16(h_w[i]));
        bf_diffs += (h_out16[i] != exp);
    }
    CHECK(bf_diffs == 0, "gg::rows(kFmtF16, bf16=true) diffs=%d", bf_diffs);

    auto eval_mv_err = [&](const std::vector<float>& hy, int n_rows, int k_cols, const std::vector<uint16_t>& w_host,
                           int row_off, size_t w_ld, const std::vector<float>& b_host, int ncol, size_t xcs, size_t ycs,
                           float alpha, bool is_bf16, bool& finite) {
        double max_err = 0.0;
        for (int t = 0; t < ncol; ++t) {
            for (int r = 0; r < n_rows; ++r) {
                double acc = 0.0;
                for (int k = 0; k < k_cols; ++k) {
                    const uint16_t bits = w_host[(size_t) (row_off + r) * w_ld + k];
                    const double wv = is_bf16 ? ref_bf16_to_f64(bits) : (double) strata::kernels::f32_from_f16(bits);
                    acc += wv * (double) h_x[(size_t) t * xcs + k];
                }
                const double ref = (double) alpha * acc + (double) b_host[row_off + r];
                const double err = std::fabs((double) hy[(size_t) t * ycs + r] - ref);
                if (!std::isfinite(err)) finite = false;
                else max_err = std::max(max_err, err);
            }
        }
        return max_err;
    };

    auto check_mv = [&](const char* label, const x3::Mat& m, const std::vector<uint16_t>& w_host, int row_off,
                        size_t w_ld, const float* d_b, const std::vector<float>& b_host, int ncol, size_t xcs,
                        size_t ycs, float alpha) {
        CK(cudaMemset(d_y, 0, (size_t) ncol * ycs * 4));
        x3::MvJob j{};
        j.m = &m;
        j.xf = d_x;
        j.y = d_y;
        j.bias = d_b;
        j.alpha = alpha;
        j.ncol = ncol;
        j.xf_cs = xcs;
        j.y_cs = ycs;
        CHECK(gg::mv(&j, 1, 0), "gg::mv(%s) returned false", label);
        std::vector<float> h_y((size_t) ncol * ycs);
        CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
        bool finite = true;
        const double max_err = eval_mv_err(h_y, m.n, m.k, w_host, row_off, w_ld, b_host, ncol, xcs, ycs, alpha, false, finite);
        CHECK(finite && max_err < 1e-4, "gg::mv(%s) finite=%d max_err=%g", label, (int) finite, max_err);
        return max_err;
    };

    const double err_v1 = check_mv("f16 vec NC=1", mf, h_w, 0, K, d_bias, h_bias, 1, XCS, YCS, 0.75f);
    const double err_v4 = check_mv("f16 vec NC=4", mf, h_w, 0, K, d_bias, h_bias, T, XCS, YCS, 0.75f);
    const double err_sl = check_mv("f16 view NC=4", mv_slice, h_w, C0, K, d_bias + C0, h_bias, T, XCS, YCS, -0.5f);

    constexpr int NS = 19, KS = 26, LDS = 30;
    std::vector<uint16_t> h_ws((size_t) NS * LDS, 0);
    for (int r = 0; r < NS; ++r)
        for (int k = 0; k < KS; ++k) h_ws[(size_t) r * LDS + k] = (r == 0 && k < 6) ? special[k] : strata::kernels::f16_from_f32(fdist(rng));
    uint16_t* d_ws = nullptr;
    CK(cudaMalloc(&d_ws, h_ws.size() * 2));
    CK(cudaMemcpy(d_ws, h_ws.data(), h_ws.size() * 2, cudaMemcpyHostToDevice));
    x3::Mat ms{};
    ms.fmt = gg::kFmtF16;
    ms.raw = d_ws;
    ms.k = KS;
    ms.n = NS;
    ms.ld = LDS;
    const double err_s1 = check_mv("f16 scalar NC=1", ms, h_ws, 0, LDS, d_bias, h_bias, 1, KS + 1, NS + 2, -1.25f);
    const double err_s3 = check_mv("f16 scalar ncol=3 (NC=4)", ms, h_ws, 0, LDS, d_bias, h_bias, 3, KS + 1, NS + 2, -1.25f);

    x3::Mat mbf{};
    mbf.fmt = gg::kFmtBF16;
    mbf.raw = d_bf;
    mbf.k = K;
    mbf.n = N;
    CK(cudaMemset(d_y, 0, (size_t) T * YCS * 4));
    CK(cudaMemset(d_y2, 0, (size_t) T * YCS * 4));
    x3::MvJob batch[2] = {};
    batch[0] = {&mbf, d_x, nullptr, d_y, d_bf_bias, 1.0f, T, XCS, 0, YCS};
    batch[1] = {&mf, d_x, nullptr, d_y2, d_bias, 0.75f, T, XCS, 0, YCS};
    CHECK(gg::mv(batch, 2, 0), "gg::mv(mixed BF16+F16) returned false");
    std::vector<float> hy_bf((size_t) T * YCS), hy_f16((size_t) T * YCS);
    CK(cudaMemcpy(hy_bf.data(), d_y, hy_bf.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy_f16.data(), d_y2, hy_f16.size() * 4, cudaMemcpyDeviceToHost));
    bool mix_finite = true;
    const double mix_bf_err = eval_mv_err(hy_bf, N, K, h_bf, 0, K, h_bf_bias, T, XCS, YCS, 1.0f, true, mix_finite);
    const double mix_f16_err = eval_mv_err(hy_f16, N, K, h_w, 0, K, h_bias, T, XCS, YCS, 0.75f, false, mix_finite);
    CHECK(mix_finite && mix_bf_err < 1e-4 && mix_f16_err < 1e-4, "gg::mv(mixed BF16+F16) finite=%d err=(%g, %g)",
          (int) mix_finite, mix_bf_err, mix_f16_err);
    CHECK(gg::launch_errors() == 0, "gg::launch_errors()=%d", gg::launch_errors());

    std::printf("  [CUDA F16 dense] f16_diffs=%d slice_diffs=%d bf_diffs=%d mv=(%.2e,%.2e,%.2e,%.2e,%.2e) mixed=(%.2e,%.2e) %s\n",
                f16_diffs, slice_diffs, bf_diffs, err_v1, err_v4, err_sl, err_s1, err_s3, mix_bf_err, mix_f16_err,
                g_failures == fail0 ? "PASS" : "FAIL");

    (void) cudaFree(d_ws);
    (void) cudaFree(d_w);
    (void) cudaFree(d_bf);
    (void) cudaFree(d_out16);
    (void) cudaFree(d_x);
    (void) cudaFree(d_bias);
    (void) cudaFree(d_bf_bias);
    (void) cudaFree(d_y);
    (void) cudaFree(d_y2);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device found\n");
        return 77;
    }
    std::printf("Running strata-dsv41 GPU Q1_0 + Q5_K + WMMA + 3-format Engram + F16 dense tests...\n");
    test_cuda_q10();
    test_cuda_engram_3formats();
    test_cuda_q5k_and_wmma();
    test_sparse_attn_partial_tile_finite();
    test_cuda_f16_dense();
    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL ds4_q10_cuda_test CHECKS PASSED!\n");
    if (do_bench) bench_q10_1214();
    return 0;
}
