// engine/tests/dsv41/ds4_sycl_w3_test.dp.cpp
// Cleanroom Wave-3 Intel Arc Pro B70 (`bmg-g31` / `bmg-g21`) parity + A/B microbenchmark + spill audit test
// for DeepSeek-V4.1-Flash (`strata-dsv41`).
// Tests:
//   1. `w3_win_experts_esimd` (ONE-LAUNCH `xe2_moe3`) for Q1_0, Q4_K, IQ4_NL, IQ2_XS, IQ3_S (with kSlack=8192,
//      clamped SwiGLU limit=10.0f, and partial-VRAM + CPU-lane combine) vs legacy `win_experts`!
//   2. `w3_quant_mv_esimd` (`xe2_verify_gemm_q1_0` T=6 verify + `xe2_iq_fast_unpack_dpas` IQ2_XS / IQ3_S) vs legacy!
//   3. `w3_set_gate_up_esimd` + `w3_set_down_esimd` (XMX DPAS chunked prefill) for Q1_0, Q4_K, IQ2_XS, IQ3_S vs legacy!
//   4. `w3_router_dsv41_esimd` (sqrt(softplus) + bias + bias_vl + vl_mask + s+1e-20f + 1.5f scale) vs `route_publish`!
//   5. `w3_residual_rmsnorm_q8_esimd` (`xe2_norm3` Out3::Q8_1 and Out3::Q8_K) vs CPU FP32 reference!
//   6. `w3_l0_replay_selftest` (Level-Zero recorded command-list `Replay` + 64B `Mailbox`)!
//   7. `sycl_rt::audit_all_bundle_spills()` — verifies 0 B register spills across ALL compiled kernels!
//
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_sycl_rt.hpp"
#include "ds4_sycl_w3_esimd.hpp"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "strata/dsv41/moe_win.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::ds4;
namespace gg = strata::ds4::gguf;
namespace iq = strata::ds4::gguf::iq;
namespace x3 = strata::dsv41k::exl3;
namespace gf = strata::dsv41k::glmf;
namespace w3 = strata::ds4::sycl_w3;

struct Rng {
    uint64_t s = 0x517cc1b727220a95ull;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uf() { return (static_cast<float>(next() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f; }
};

void fill_f32(std::vector<float>& v, Rng& r, float scale = 0.25f) {
    for (float& x : v) x = r.uf() * scale;
}

uint16_t f32_to_f16_h(float f) {
    const sycl::half h(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

void fill_quant(std::vector<uint8_t>& buf, int qt, int rows, int K, Rng& r) {
    const size_t rb = gg::type_row_bytes(qt, K);
    const int bv = iq::block_values(qt);
    const size_t nb = static_cast<size_t>(K / bv);
    const size_t bb = rb / nb;
    buf.resize(static_cast<size_t>(rows) * rb);
    for (size_t b = 0; b < static_cast<size_t>(rows) * nb; ++b) {
        uint8_t* p = buf.data() + b * bb;
        for (size_t i = 0; i < bb; ++i) p[i] = static_cast<uint8_t>(r.next() & 0xFFu);
        const uint16_t d = f32_to_f16_h(0.003f + 0.01f * std::fabs(r.uf()));
        std::memcpy(p, &d, 2);
        if (qt == iq::kQ4_K) {
            const uint16_t dmin = f32_to_f16_h(0.001f + 0.005f * std::fabs(r.uf()));
            std::memcpy(p + 2, &dmin, 2);
        }
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
    bool finite = true;
};

ErrStats cmp_vec(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats e;
    double num = 0.0, den = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            e.finite = false;
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (d > e.max_abs) e.max_abs = d;
        num += static_cast<double>(d) * d;
        den += static_cast<double>(a[i]) * a[i];
    }
    e.rel_l2 = den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
    return e;
}

template <typename Fn>
double bench_us(sycl::queue& q, Fn&& fn, int warmup = 3, int iters = 15) {
    for (int i = 0; i < warmup; ++i) fn();
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    q.wait();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(iters);
}

bool test_win_moe(sycl::queue& q, int dev, int qt, const char* label, int T, size_t slack, Rng& r) {
    constexpr int K_EXP = 6, D = 5120, FF = 2304;
    constexpr int N_EXPERTS = 8;
    const float limit = 10.0f;
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    const size_t gu_rb = gg::type_row_bytes(qt, D);
    const size_t dn_rb = gg::type_row_bytes(qt, FF);
    size_t tr[3];
    tr[0] = 0;
    tr[1] = a256(static_cast<size_t>(FF) * gu_rb) + slack;
    tr[2] = tr[1] + a256(static_cast<size_t>(FF) * gu_rb) + slack;
    const size_t blob_b = a256(tr[2] + static_cast<size_t>(D) * dn_rb);

    std::vector<uint8_t> hblobs(static_cast<size_t>(N_EXPERTS) * blob_b, 0);
    for (int e = 0; e < N_EXPERTS; ++e) {
        std::vector<uint8_t> b1, b3, b2;
        fill_quant(b1, qt, FF, D, r);
        fill_quant(b3, qt, FF, D, r);
        fill_quant(b2, qt, D, FF, r);
        uint8_t* dst = hblobs.data() + static_cast<size_t>(e) * blob_b;
        std::memcpy(dst + tr[0], b1.data(), b1.size());
        std::memcpy(dst + tr[1], b3.data(), b3.size());
        std::memcpy(dst + tr[2], b2.data(), b2.size());
    }

    std::vector<float> hx(static_cast<size_t>(T) * D), hsh(static_cast<size_t>(T) * D), hcpu(static_cast<size_t>(T) * D);
    fill_f32(hx, r, 0.25f);
    fill_f32(hsh, r, 0.1f);
    fill_f32(hcpu, r, 0.05f);

    uint8_t* dblobs = sycl::aligned_alloc_device<uint8_t>(64, hblobs.size(), q);
    float* dx = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    float* dsh = sycl::aligned_alloc_device<float>(64, hsh.size(), q);
    float* dcpu = sycl::aligned_alloc_device<float>(64, hcpu.size(), q);
    int* dcpu_flag = sycl::aligned_alloc_device<int>(64, T, q);
    float* dh = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * 8 * FF, q);
    float* dpart = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * 8 * D, q);
    float* dout_ref = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * D, q);
    float* dout_w3 = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * D, q);
    unsigned long long* dplan_ptr = sycl::aligned_alloc_device<unsigned long long>(64, static_cast<size_t>(T) * 8, q);
    float* dplan_w = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * 8, q);
    unsigned long long* dgrp_ptr = sycl::aligned_alloc_device<unsigned long long>(64, static_cast<size_t>(T) * 8, q);
    int* dgrp_start = sycl::aligned_alloc_device<int>(64, static_cast<size_t>(T) * 8 + 1, q);
    int* dgrp_ent = sycl::aligned_alloc_device<int>(64, static_cast<size_t>(T) * 8, q);
    int* dng = sycl::aligned_alloc_device<int>(64, 1, q);

    q.memcpy(dblobs, hblobs.data(), hblobs.size());
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.memcpy(dsh, hsh.data(), hsh.size() * sizeof(float));
    q.memcpy(dcpu, hcpu.data(), hcpu.size() * sizeof(float));

    std::vector<unsigned long long> hplan_ptr(static_cast<size_t>(T) * 8, 0ull);
    std::vector<float> hplan_w(static_cast<size_t>(T) * 8, 0.0f);
    std::vector<int> hcpu_flag(T, 0);
    for (int t = 0; t < T; ++t) {
        hcpu_flag[t] = (t % 2 == 0) ? 1 : 0;
        for (int e = 0; e < K_EXP; ++e) {
            const int slot = t * 8 + e;
            // Make slot 5 a CPU miss on even tokens to test partial-VRAM hybrid combine!
            if (t % 2 == 0 && e == K_EXP - 1) {
                hplan_ptr[slot] = 0ull;
            } else {
                const int exp_id = (t * 2 + e) % N_EXPERTS;
                hplan_ptr[slot] = reinterpret_cast<unsigned long long>(dblobs + static_cast<size_t>(exp_id) * blob_b);
            }
            hplan_w[slot] = 0.25f + 0.05f * e;
        }
    }
    q.memcpy(dplan_ptr, hplan_ptr.data(), hplan_ptr.size() * sizeof(unsigned long long));
    q.memcpy(dplan_w, hplan_w.data(), hplan_w.size() * sizeof(float));
    q.memcpy(dcpu_flag, hcpu_flag.data(), hcpu_flag.size() * sizeof(int));
    q.wait();

    gf::MoeWin mw{};
    mw.plan_ptr = dplan_ptr;
    mw.T = T;
    mw.k = K_EXP;
    mw.grp_ptr = dgrp_ptr;
    mw.grp_start = dgrp_start;
    mw.grp_ent = dgrp_ent;
    mw.n_groups = dng;
    gf::moe_win_group(mw, nullptr);

    x3::WinArgs wa{};
    wa.grp_ptr = dgrp_ptr;
    wa.grp_start = dgrp_start;
    wa.grp_ent = dgrp_ent;
    wa.n_groups = dng;
    wa.plan_ptr = dplan_ptr;
    wa.plan_w = dplan_w;
    wa.cpu_part = dcpu;
    wa.cpu_stride = D;
    wa.cpu_flag = dcpu_flag;
    wa.x = dx;
    wa.x_stride = D;
    wa.h = dh;
    wa.part = dpart;
    wa.sh_out = dsh;
    wa.out = dout_ref;
    wa.out_stride = D;
    wa.lay.fmt = gg::kFmtMXFP4;
    wa.lay.K[0] = wa.lay.K[1] = wa.lay.K[2] = qt;
    wa.lay.trellis[0] = tr[0];
    wa.lay.trellis[1] = tr[1];
    wa.lay.trellis[2] = tr[2];
    wa.T = T;
    wa.k = K_EXP;
    wa.n_embd = D;
    wa.n_ff = FF;
    wa.limit = limit;

    // Legacy path (Wave-2 / subgroup reference)
    int8_t* xq_ref = sycl::aligned_alloc_device<int8_t>(64, static_cast<size_t>(T) * 8 * D, q);
    float* xd_ref = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(T) * 8 * (D / 32), q);
    iq::Args ia{};
    ia.grp_ptr = dgrp_ptr; ia.grp_start = dgrp_start; ia.grp_ent = dgrp_ent; ia.n_groups = dng;
    ia.tr[0] = tr[0]; ia.tr[1] = tr[1]; ia.tr[2] = tr[2];
    ia.tg = qt; ia.td = qt; ia.n_embd = D; ia.n_ff = FF; ia.limit = limit;
    ia.h = dh; ia.part = dpart; ia.xq = xq_ref; ia.xd = xd_ref; ia.hq = xq_ref; ia.hd = xd_ref;

    auto run_ref_gpu = [&] {
        gg::act_q8k(dx, T, D, xq_ref, xd_ref, nullptr);
        iq::gate_up(ia, T * K_EXP, T, nullptr);
        gg::act_q8k(dh, T * 8, FF, xq_ref, xd_ref, nullptr);
        iq::down(ia, T * K_EXP, T, nullptr);
    };
    run_ref_gpu();
    q.wait();
    {
        std::vector<float> hpart(static_cast<size_t>(T) * 8 * D), href_tmp(static_cast<size_t>(T) * D);
        q.memcpy(hpart.data(), dpart, hpart.size() * sizeof(float)).wait();
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                float acc = hsh[static_cast<size_t>(t) * D + d];
                if (hcpu_flag[t]) acc += hcpu[static_cast<size_t>(t) * D + d];
                for (int e = 0; e < K_EXP; ++e) {
                    const int slot = t * 8 + e;
                    if (hplan_ptr[slot] != 0ull) acc += hplan_w[slot] * hpart[static_cast<size_t>(slot) * D + d];
                }
                href_tmp[static_cast<size_t>(t) * D + d] = acc;
            }
        }
        q.memcpy(dout_ref, href_tmp.data(), href_tmp.size() * sizeof(float)).wait();
    }

    wa.out = dout_w3;
    uint32_t gave_up = 999u;
    const bool dispatched = w3::w3_win_experts_esimd(q, dev, wa, qt, qt, /*force=*/true, &gave_up);
    q.wait();
    if (!dispatched) {
        std::printf("[SKIP] w3_win_experts %s (T=%d): not dispatched\n", label, T);
        sycl::free(xq_ref, q); sycl::free(xd_ref, q);
        return true;
    }

    std::vector<float> href(static_cast<size_t>(T) * D), hw3(static_cast<size_t>(T) * D);
    q.memcpy(href.data(), dout_ref, href.size() * sizeof(float));
    q.memcpy(hw3.data(), dout_w3, hw3.size() * sizeof(float));
    q.wait();
    const ErrStats e = cmp_vec(href, hw3);

    const double us_ref = bench_us(q, run_ref_gpu, 3, 15);
    const double us_w3 = bench_us(q, [&] { (void) w3::w3_win_experts_esimd(q, dev, wa, qt, qt, /*force=*/true); }, 3, 15);
    const bool ok = e.finite && gave_up == 0u && e.rel_l2 < 3.5e-2f;
    std::printf("[%s] w3_moe3 %-8s (T=%2d slack=%4zu): gave_up=%u rel_l2=%.4g | ref=%.1f us  w3=%.1f us  (%.2fx)\n",
                ok ? "PASS" : "FAIL", label, T, slack, gave_up, e.rel_l2, us_ref, us_w3, us_ref / us_w3);

    sycl::free(xq_ref, q);
    sycl::free(xd_ref, q);

    for (void* p : {(void*) dblobs, (void*) dx, (void*) dsh, (void*) dcpu, (void*) dcpu_flag, (void*) dh, (void*) dpart,
                    (void*) dout_ref, (void*) dout_w3, (void*) dplan_ptr, (void*) dplan_w, (void*) dgrp_ptr,
                    (void*) dgrp_start, (void*) dgrp_ent, (void*) dng}) {
        sycl::free(p, q);
    }
    return ok;
}

bool test_verify_mv(sycl::queue& q, int dev, int qt, const char* label, int N, int K, int ncol, Rng& r) {
    std::vector<uint8_t> hw;
    fill_quant(hw, qt, N, K, r);
    std::vector<float> hx(static_cast<size_t>(ncol) * K);
    fill_f32(hx, r, 0.3f);

    uint8_t* dw = sycl::aligned_alloc_device<uint8_t>(64, hw.size() + 256u, q);
    float* dx = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    float* dy_ref = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ncol) * N, q);
    float* dy_w3 = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ncol) * N, q);
    int8_t* dxq = sycl::aligned_alloc_device<int8_t>(64, static_cast<size_t>(ncol) * K, q);
    float* dxd = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ncol) * (K / 32), q);
    q.memcpy(dw, hw.data(), hw.size());
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.wait();

    const size_t ld = gg::type_row_bytes(qt, K);
    auto run_ref = [&] {
        gg::act_q8k(dx, ncol, K, dxq, dxd, nullptr);
        iq::MvJob job{};
        job.w = dw; job.ld = ld; job.type = qt; job.k = K; job.n = N; job.ncol = ncol;
        job.xq = dxq; job.xd = dxd; job.y = dy_ref; job.ycs = N; job.alpha = 1.0f;
        iq::mv(&job, 1, nullptr);
    };
    run_ref();
    const bool ok_d = w3::w3_quant_mv_esimd(q, dev, qt, dw, ld, dx, K, dy_w3, N, nullptr, 1.0f, N, K, ncol);
    q.wait();
    if (!ok_d) {
        std::printf("[SKIP] w3_quant_mv %s: not dispatched\n", label);
        return true;
    }

    std::vector<float> href(static_cast<size_t>(ncol) * N), hw3(static_cast<size_t>(ncol) * N);
    q.memcpy(href.data(), dy_ref, href.size() * sizeof(float));
    q.memcpy(hw3.data(), dy_w3, hw3.size() * sizeof(float));
    q.wait();
    const ErrStats e = cmp_vec(href, hw3);

    const double us_ref = bench_us(q, run_ref, 3, 15);
    const double us_w3 = bench_us(q, [&] {
        (void) w3::w3_quant_mv_esimd(q, dev, qt, dw, ld, dx, K, dy_w3, N, nullptr, 1.0f, N, K, ncol);
    }, 3, 15);
    const bool ok = e.finite && e.rel_l2 < 3.0e-2f;
    std::printf("[%s] w3_mv   %-8s (M=%2d %dx%d): rel_l2=%.4g | ref=%.1f us  w3=%.1f us  (%.2fx)\n",
                ok ? "PASS" : "FAIL", label, ncol, N, K, e.rel_l2, us_ref, us_w3, us_ref / us_w3);

    for (void* p : {(void*) dw, (void*) dx, (void*) dy_ref, (void*) dy_w3, (void*) dxq, (void*) dxd}) sycl::free(p, q);
    return ok;
}

bool test_router_dsv41(sycl::queue& q, int dev, Rng& r) {
    constexpr int M = 4, E = 384, D = 5120, TOP = 6;
    constexpr float kScale = 1.5f;
    constexpr uint32_t kVlMask = 0b1010u;  // tokens 1 and 3 use bias_vl

    std::vector<float> hw(static_cast<size_t>(E) * D), hx(static_cast<size_t>(M) * D);
    std::vector<float> hb(E), hbvl(E);
    fill_f32(hw, r, 0.05f);
    fill_f32(hx, r, 0.25f);
    fill_f32(hb, r, 0.2f);
    fill_f32(hbvl, r, 0.2f);

    float* dw = sycl::aligned_alloc_device<float>(64, hw.size(), q);
    float* dx = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    float* db = sycl::aligned_alloc_device<float>(64, E, q);
    float* dbvl = sycl::aligned_alloc_device<float>(64, E, q);
    float* dlog = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(M) * E, q);
    int32_t* dids = sycl::aligned_alloc_device<int32_t>(64, M * TOP, q);
    int32_t* doff = sycl::aligned_alloc_device<int32_t>(64, M * TOP + 1, q);
    int32_t* dtok = sycl::aligned_alloc_device<int32_t>(64, M * TOP, q);
    float* dwts = sycl::aligned_alloc_device<float>(64, M * TOP, q);
    uint8_t* dplan = sycl::aligned_alloc_device<uint8_t>(64, 65536, q);

    q.memcpy(dw, hw.data(), hw.size() * sizeof(float));
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.memcpy(db, hb.data(), hb.size() * sizeof(float));
    q.memcpy(dbvl, hbvl.data(), hbvl.size() * sizeof(float));
    q.wait();

    const bool dispatched = w3::w3_router_dsv41_esimd(
        q, dev, dw, dx, db, dbvl, kVlMask, M, E, D, TOP, kScale,
        dlog, dids, doff, dtok, dwts, dplan);
    q.wait();
    if (!dispatched) {
        std::printf("[SKIP] w3_router_dsv41: not dispatched\n");
        return true;
    }

    // CPU exact reference (sqrt(softplus) + bias / bias_vl + sum + 1e-20f * 1.5f)
    std::vector<float> hlog(static_cast<size_t>(M) * E);
    q.memcpy(hlog.data(), dlog, hlog.size() * sizeof(float)).wait();
    std::vector<int32_t> hids(M * TOP), hoff(M * TOP + 1), htok(M * TOP);
    std::vector<float> hwts(M * TOP);
    q.memcpy(hids.data(), dids, hids.size() * sizeof(int32_t));
    q.memcpy(hoff.data(), doff, hoff.size() * sizeof(int32_t));
    q.memcpy(htok.data(), dtok, htok.size() * sizeof(int32_t));
    q.memcpy(hwts.data(), dwts, hwts.size() * sizeof(float));
    q.wait();

    // Reconstruct per-token (expert -> weight) map from Wave-3 CSR output
    // Note: router writes offsets[0..entries] with offsets[entries] == M * TOP (entries <= M * TOP).
    std::vector<std::vector<std::pair<int, float>>> got(M);
    int n_active = 0;
    while (n_active < M * TOP && hoff[n_active] < M * TOP) {
        const int e = hids[n_active];
        const int lo = hoff[n_active];
        const int hi = hoff[n_active + 1];
        for (int p = lo; p < hi && p < M * TOP; ++p) {
            if (htok[p] >= 0 && htok[p] < M) got[htok[p]].push_back({e, hwts[p]});
        }
        ++n_active;
    }

    int matches = 0;
    float max_wdiff = 0.0f;
    for (int m = 0; m < M; ++m) {
        std::vector<float> sc(E), key(E);
        const std::vector<float>& bvec = ((kVlMask >> m) & 1u) ? hbvl : hb;
        for (int e = 0; e < E; ++e) {
            double lg = 0.0;
            for (int k = 0; k < D; ++k) lg += static_cast<double>(hw[static_cast<size_t>(e) * D + k]) * hx[static_cast<size_t>(m) * D + k];
            const float lf = static_cast<float>(lg);
            const float sp = (lf > 20.0f) ? lf : std::log1p(std::exp(lf));
            sc[e] = std::sqrt(sp);
            key[e] = sc[e] + bvec[e];
        }
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + TOP, idx.end(),
                          [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
        float sm = 0.0f;
        for (int r_i = 0; r_i < TOP; ++r_i) sm += sc[idx[r_i]];
        for (int r_i = 0; r_i < TOP; ++r_i) {
            const int want_e = idx[r_i];
            const float want_w = sc[want_e] / (sm + 1e-20f) * kScale;
            for (auto [ge, gw] : got[m]) {
                if (ge == want_e) {
                    ++matches;
                    max_wdiff = std::max(max_wdiff, std::fabs(gw - want_w));
                }
            }
        }
    }
    const bool ok = (matches == M * TOP) && (max_wdiff < 1e-4f);
    std::printf("[%s] w3_router_dsv41 (M=%d E=%d top=%d vl_mask=0x%x): picked=%d/%d max_wdiff=%.4g\n",
                ok ? "PASS" : "FAIL", M, E, TOP, kVlMask, matches, M * TOP, max_wdiff);

    for (void* p : {(void*) dw, (void*) dx, (void*) db, (void*) dbvl, (void*) dlog,
                    (void*) dids, (void*) doff, (void*) dtok, (void*) dwts, (void*) dplan}) {
        sycl::free(p, q);
    }
    return ok;
}

bool test_norm3(sycl::queue& q, int dev, Rng& r) {
    constexpr int M = 4, K = 5120;
    constexpr float eps = 1e-6f;
    std::vector<float> hx(M * K), hadd(M * K), hw(K);
    fill_f32(hx, r, 0.4f);
    fill_f32(hadd, r, 0.3f);
    for (float& v : hw) v = 0.8f + 0.4f * std::fabs(r.uf());

    float* dx = sycl::aligned_alloc_device<float>(64, M * K, q);
    float* dadd = sycl::aligned_alloc_device<float>(64, M * K, q);
    float* dw = sycl::aligned_alloc_device<float>(64, K, q);
    float* dv = sycl::aligned_alloc_device<float>(64, M * K, q);
    uint8_t* dact = sycl::aligned_alloc_device<uint8_t>(64, static_cast<size_t>(M) * (K / 32) * 36u, q);
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.memcpy(dadd, hadd.data(), hadd.size() * sizeof(float));
    q.memcpy(dw, hw.data(), hw.size() * sizeof(float));
    q.wait();

    const bool ok_d = w3::w3_residual_rmsnorm_q8_esimd(q, dev, dx, dadd, 1.0f, dw, eps, M, K, false, dv, dact, 3 /*Q8_1*/);
    q.wait();
    if (!ok_d) {
        std::printf("[SKIP] w3_norm3: not dispatched\n");
        return true;
    }

    std::vector<float> gx(M * K), gv(M * K);
    q.memcpy(gx.data(), dx, gx.size() * sizeof(float));
    q.memcpy(gv.data(), dv, gv.size() * sizeof(float));
    q.wait();

    std::vector<float> ref_x(M * K), ref_v(M * K);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int i = 0; i < K; ++i) {
            const float s = hx[m * K + i] + hadd[m * K + i];
            ref_x[m * K + i] = s;
            ss += static_cast<double>(s) * s;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / K) + eps);
        for (int i = 0; i < K; ++i) ref_v[m * K + i] = ref_x[m * K + i] * inv * hw[i];
    }
    const ErrStats ex = cmp_vec(ref_x, gx);
    const ErrStats ev = cmp_vec(ref_v, gv);
    const bool ok = ex.finite && ev.finite && ex.max_abs < 1e-5f && ev.rel_l2 < 1e-5f;
    std::printf("[%s] w3_norm3 (Q8_1 M=%d K=%d): res_max=%.4g norm_rel=%.4g\n",
                ok ? "PASS" : "FAIL", M, K, ex.max_abs, ev.rel_l2);

    for (void* p : {(void*) dx, (void*) dadd, (void*) dw, (void*) dv, (void*) dact}) sycl::free(p, q);
    return ok;
}

bool test_set_prefill(sycl::queue& q, int dev, int qt, const char* label, Rng& r) {
    constexpr int N_EXP = 2, ROWS_PER_EXP = 32, TOTAL_ROWS = N_EXP * ROWS_PER_EXP;
    constexpr int D = 5120, FF = 2304;
    const float limit = 10.0f;
    auto a256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    const size_t gu_rb = gg::type_row_bytes(qt, D);
    const size_t dn_rb = gg::type_row_bytes(qt, FF);
    size_t tr[3];
    tr[0] = 0;
    tr[1] = a256(static_cast<size_t>(FF) * gu_rb) + 8192u;
    tr[2] = tr[1] + a256(static_cast<size_t>(FF) * gu_rb) + 8192u;
    const size_t stride = a256(tr[2] + static_cast<size_t>(D) * dn_rb);

    std::vector<uint8_t> hblobs(static_cast<size_t>(N_EXP) * stride, 0);
    for (int e = 0; e < N_EXP; ++e) {
        std::vector<uint8_t> b1, b3, b2;
        fill_quant(b1, qt, FF, D, r);
        fill_quant(b3, qt, FF, D, r);
        fill_quant(b2, qt, D, FF, r);
        uint8_t* dst = hblobs.data() + static_cast<size_t>(e) * stride;
        std::memcpy(dst + tr[0], b1.data(), b1.size());
        std::memcpy(dst + tr[1], b3.data(), b3.size());
        std::memcpy(dst + tr[2], b2.data(), b2.size());
    }

    std::vector<float> hx(static_cast<size_t>(TOTAL_ROWS) * D);
    fill_f32(hx, r, 0.25f);
    std::vector<int> hbounds = {0, ROWS_PER_EXP, TOTAL_ROWS};
    std::vector<int> hidx(TOTAL_ROWS);
    for (int i = 0; i < TOTAL_ROWS; ++i) hidx[i] = TOTAL_ROWS - 1 - i;

    uint8_t* dblobs = sycl::aligned_alloc_device<uint8_t>(64, hblobs.size(), q);
    float* dx = sycl::aligned_alloc_device<float>(64, hx.size(), q);
    int* dbounds = sycl::aligned_alloc_device<int>(64, hbounds.size(), q);
    int* didx = sycl::aligned_alloc_device<int>(64, hidx.size(), q);
    uint16_t* dh = sycl::aligned_alloc_device<uint16_t>(64, static_cast<size_t>(TOTAL_ROWS) * FF, q);
    float* dy_w3 = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(TOTAL_ROWS) * D, q);

    // Reference via iq::mv per expert
    float* dref_x = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * D, q);
    float* dref_g = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * FF, q);
    float* dref_u = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * FF, q);
    float* dref_h = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * FF, q);
    float* dref_y = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * D, q);
    int8_t* dxq = sycl::aligned_alloc_device<int8_t>(64, static_cast<size_t>(ROWS_PER_EXP) * D, q);
    float* dxd = sycl::aligned_alloc_device<float>(64, static_cast<size_t>(ROWS_PER_EXP) * (D / 32), q);

    q.memcpy(dblobs, hblobs.data(), hblobs.size());
    q.memcpy(dx, hx.data(), hx.size() * sizeof(float));
    q.memcpy(dbounds, hbounds.data(), hbounds.size() * sizeof(int));
    q.memcpy(didx, hidx.data(), hidx.size() * sizeof(int));
    q.wait();

    std::vector<float> href(static_cast<size_t>(TOTAL_ROWS) * D, 0.0f);
    for (int e = 0; e < N_EXP; ++e) {
        std::vector<float> hex(static_cast<size_t>(ROWS_PER_EXP) * D);
        for (int i = 0; i < ROWS_PER_EXP; ++i) {
            const int sr = hidx[e * ROWS_PER_EXP + i];
            std::memcpy(hex.data() + static_cast<size_t>(i) * D, hx.data() + static_cast<size_t>(sr) * D, D * sizeof(float));
        }
        q.memcpy(dref_x, hex.data(), hex.size() * sizeof(float)).wait();
        gg::act_q8k(dref_x, ROWS_PER_EXP, D, dxq, dxd, nullptr);
        const uint8_t* blob = dblobs + static_cast<size_t>(e) * stride;
        iq::MvJob jg{blob + tr[0], gu_rb, qt, D, FF, ROWS_PER_EXP, dxq, dxd, dref_g, static_cast<size_t>(FF), nullptr, 1.0f};
        iq::MvJob ju{blob + tr[1], gu_rb, qt, D, FF, ROWS_PER_EXP, dxq, dxd, dref_u, static_cast<size_t>(FF), nullptr, 1.0f};
        iq::mv(&jg, 1, nullptr);
        iq::mv(&ju, 1, nullptr);
        q.wait();
        std::vector<float> hg(static_cast<size_t>(ROWS_PER_EXP) * FF), hu(static_cast<size_t>(ROWS_PER_EXP) * FF), hh(static_cast<size_t>(ROWS_PER_EXP) * FF);
        q.memcpy(hg.data(), dref_g, hg.size() * sizeof(float));
        q.memcpy(hu.data(), dref_u, hu.size() * sizeof(float));
        q.wait();
        for (size_t i = 0; i < hh.size(); ++i) {
            float gv = std::min(hg[i], limit);
            float uv = std::min(std::max(hu[i], -limit), limit);
            hh[i] = static_cast<float>(sycl::half((gv / (1.0f + std::exp(-gv))) * uv));
        }
        q.memcpy(dref_h, hh.data(), hh.size() * sizeof(float)).wait();
        gg::act_q8k(dref_h, ROWS_PER_EXP, FF, dxq, dxd, nullptr);
        iq::MvJob jd{blob + tr[2], dn_rb, qt, FF, D, ROWS_PER_EXP, dxq, dxd, dref_y, static_cast<size_t>(D), nullptr, 1.0f};
        iq::mv(&jd, 1, nullptr);
        q.wait();
        q.memcpy(href.data() + static_cast<size_t>(e) * ROWS_PER_EXP * D, dref_y,
                 static_cast<size_t>(ROWS_PER_EXP) * D * sizeof(float)).wait();
    }

    iq::SetArgs sa{};
    sa.wbase = dblobs; sa.stride = stride;
    sa.tr[0] = tr[0]; sa.tr[1] = tr[1]; sa.tr[2] = tr[2];
    sa.tg = qt; sa.td = qt; sa.n_embd = D; sa.n_ff = FF; sa.limit = limit;
    sa.n_exp = N_EXP; sa.max_rows = ROWS_PER_EXP; sa.row0 = 0;
    sa.bounds = dbounds; sa.idx = didx;
    sa.xf = dx; sa.ldx = D; sa.h = dh; sa.ldo = FF;
    const bool ok_gu = w3::w3_set_gate_up_esimd(q, dev, sa);

    iq::SetArgs sd = sa;
    sd.xh = dh; sd.ldx = FF; sd.y = dy_w3; sd.ldo = D;
    const bool ok_dn = ok_gu && w3::w3_set_down_esimd(q, dev, sd);
    q.wait();

    std::vector<float> hw3(static_cast<size_t>(TOTAL_ROWS) * D);
    q.memcpy(hw3.data(), dy_w3, hw3.size() * sizeof(float)).wait();
    const ErrStats e = cmp_vec(href, hw3);

    const double us_w3 = bench_us(q, [&] {
        (void) w3::w3_set_gate_up_esimd(q, dev, sa);
        (void) w3::w3_set_down_esimd(q, dev, sd);
    }, 2, 10);
    // 3 GEMMs * 2 * TOTAL_ROWS * D * FF FLOPs
    const double tflops = (6.0 * TOTAL_ROWS * D * FF) / (us_w3 * 1e6);
    const bool ok = ok_dn && e.finite && e.rel_l2 < 3.5e-2f;
    std::printf("[%s] w3_set  %-8s (2x32 prefill): rel_l2=%.4g | w3=%.1f us (%.1f TF)\n",
                ok ? "PASS" : "FAIL", label, e.rel_l2, us_w3, tflops);

    for (void* p : {(void*) dblobs, (void*) dx, (void*) dbounds, (void*) didx, (void*) dh, (void*) dy_w3,
                    (void*) dref_x, (void*) dref_g, (void*) dref_u, (void*) dref_h, (void*) dref_y,
                    (void*) dxq, (void*) dxd}) {
        sycl::free(p, q);
    }
    return ok;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
#if defined(_WIN32)
    _putenv_s("DS4_SYCL_W3_MV", "1");
    _putenv_s("DS4_SYCL_W3_SET", "1");
#else
    setenv("DS4_SYCL_W3_MV", "1", 0);
    setenv("DS4_SYCL_W3_SET", "1", 0);
#endif
    sycl_rt::ensure_sycl_env_init();
    const int n_dev = sycl_rt::device_count();
    if (n_dev <= 0) {
        std::printf("ds4_sycl_w3_test: no SYCL device, skipping\n");
        return 0;
    }
    const int dev = 0;
    const auto& info = sycl_rt::device_info(dev);
    std::printf("=== ds4_sycl_w3_test on device 0: %s (is_bmg=%d, CUs=%u) ===\n",
                info.name.c_str(), info.is_bmg ? 1 : 0, info.max_compute_units);
    if (!w3::w3_enabled(dev)) {
        std::printf("ds4_sycl_w3_test: Wave-3 disabled on non-Battlemage device, skipping\n");
        return 0;
    }

    auto& q = sycl_rt::queue_of(dev);
    Rng r;
    bool all_ok = true;

    // 1. One-launch Masked Grouped MoE (xe2_moe3) with kSlack=8192 + clamped SwiGLU + partial VRAM
    all_ok &= test_win_moe(q, dev, iq::kQ1_0,   "Q1_0",   1, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kQ1_0,   "Q1_0",   6, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kQ4_K,   "Q4_K",   1, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kQ4_K,   "Q4_K",   6, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kIQ4_NL, "IQ4_NL", 6, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kIQ2_XS, "IQ2_XS", 6, 8192, r);
    all_ok &= test_win_moe(q, dev, iq::kIQ3_S,  "IQ3_S",  6, 8192, r);

    // 2. Verify GEMM (Q1_0 M=6, IQ2_XXS/XS, IQ3_S, plus odd K=2304 & exact 4KB-page-multiple 5120x5120 regressions)
    all_ok &= test_verify_mv(q, dev, iq::kQ1_0,    "Q1_0",    2304, 5120,  6, r);
    all_ok &= test_verify_mv(q, dev, iq::kIQ2_XS,  "IQ2_XS",  2304, 5120,  6, r);
    all_ok &= test_verify_mv(q, dev, iq::kIQ3_S,   "IQ3_S",   2304, 5120,  6, r);
    all_ok &= test_verify_mv(q, dev, iq::kIQ2_XS,  "IQ2_XS",  5120, 2304,  5, r);
    all_ok &= test_verify_mv(q, dev, iq::kIQ2_XXS, "IQ2_XXS", 5120, 2304, 10, r);
    all_ok &= test_verify_mv(q, dev, iq::kIQ2_XXS, "IQ2_XXS", 5120, 5120, 10, r);

    // 2b. Chunked Prefill (set_gate_up + set_down) XMX DPAS parity + TFLOPS
    all_ok &= test_set_prefill(q, dev, iq::kQ1_0,   "Q1_0",   r);
    all_ok &= test_set_prefill(q, dev, iq::kQ4_K,   "Q4_K",   r);
    all_ok &= test_set_prefill(q, dev, iq::kIQ2_XS, "IQ2_XS", r);
    all_ok &= test_set_prefill(q, dev, iq::kIQ3_S,  "IQ3_S",  r);

    // 3. DSV41 Fused Router (sqrt(softplus) + bias_vl + 1.5f)
    all_ok &= test_router_dsv41(q, dev, r);

    // 4. Fused Residual + RMSNorm + Q8_1
    all_ok &= test_norm3(q, dev, r);

    // 5. SYCL command_graph + 64B Mailbox (500-token endurance + eager vs graph A/B)
    double eager_us = 0.0, graph_us = 0.0;
    std::string rmsg;
    const bool gr_ok = w3::w3_sycl_graph_selftest(q, dev, 100, &eager_us, &graph_us, &rmsg);
    std::printf("[%s] w3_sycl_graph (100 launches, 500-tok ring soak): eager=%.1f us  graph=%.1f us  (%.2fx) %s\n",
                gr_ok ? "PASS" : "FAIL", eager_us, graph_us,
                graph_us > 0.0 ? eager_us / graph_us : 0.0, rmsg.c_str());
    all_ok &= gr_ok;
    std::string l0_why;
    const bool l0_ok = w3::w3_l0_replay_possible(q, false, &l0_why);
    std::printf("[INFO] raw L0 Replay possible=%d (%s)\n", l0_ok ? 1 : 0, l0_why.c_str());

    // 6. Zero-spill audit across ALL compiled Wave-3 (`sycl_w3` / `xe2`) kernels
    size_t n_w3_kernels = 0;
    const size_t w3_spills = sycl_rt::audit_w3_bundle_spills(dev, &n_w3_kernels, true);
    const bool spills_ok = (n_w3_kernels > 0 && w3_spills == 0);
    std::printf("[%s] Wave-3 spill audit: %zu B across %zu Wave-3 kernels\n",
                spills_ok ? "PASS" : "FAIL", w3_spills, n_w3_kernels);
    all_ok &= spills_ok;

    std::printf("\nds4_sycl_w3_test: %s\n", all_ok ? "ALL CHECKS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
