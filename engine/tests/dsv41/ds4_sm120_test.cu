// engine/tests/dsv41/ds4_sm120_test.cu
// Cleanroom Blackwell Wave 2 (sm_120a) parity & A/B microbenchmark test for DeepSeek-V4.1-Flash (`strata-dsv41`).
// Tests:
//   1. `sm120::wo_a_grouped` (8 x [1024 x 4096], Q8_0 and Q6_K, T=1) vs existing `gg::mv` 8-job loop.
//   2. `sm120::dense_mv` (`attn_wq_a` 1280x5120, `attn_wq_b` 32768x1280, `attn_wo_b` 5120x8192, Q8_0 / Q6_K, T=1) vs `gg::mv`.
//   3. `sm120::moe_gate_up_t1` + `sm120::moe_down_t1` for IQ2_XXS, IQ2_S, IQ3_S, Q4_K (k=6, 5120x2304):
//      - contiguous [w1; w3] (kSlack = 0)
//      - kSlack = 8192 gapped [w1; kSlack; w3]
//      - partial-VRAM mask (plan_ptr[2] = 0, plan_ptr[5] = 0)
//      against existing `gg::iq::gate_up` + `gg::iq::down`!
//   4. Task 20 `allreduce_sm120.cuh` (`Proto::kLocal`, `Elem::kF32`, D = 5120, M = 1) vs host reference.

#include "ds4_sm120_bridge.cuh"
#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"

#include "strata/cuda/sm120/allreduce_sm120.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace gg = strata::ds4::gguf;
namespace iq = strata::ds4::gguf::iq;
namespace x3 = strata::dsv41k::exl3;
namespace ds4_sm = strata::ds4::sm120;
namespace tp = strata::cuda::sm120::tp;

#define CK(expr)                                                                                              \
    do {                                                                                                      \
        cudaError_t _e = (expr);                                                                              \
        if (_e != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));       \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uf() { return (static_cast<float>(next() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f; }
};

void fill_f32(std::vector<float>& v, Rng& r, float scale = 0.5f) {
    for (float& x : v) x = r.uf() * scale;
}

void fill_q8_0(std::vector<uint8_t>& buf, int rows, int K, Rng& r) {
    const size_t nb = (size_t) (K / 32);
    buf.resize((size_t) rows * nb * 34u);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        uint8_t* p = buf.data() + b * 34u;
        const __half d = __float2half(0.01f + 0.04f * std::fabs(r.uf()));
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>((int) (r.next() % 251u) - 125));
    }
}

void fill_q6_k(std::vector<uint8_t>& buf, int rows, int K, Rng& r) {
    const size_t nb = (size_t) (K / 256);
    buf.resize((size_t) rows * nb * 210u);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        uint8_t* p = buf.data() + b * 210u;
        for (int i = 0; i < 208; ++i) p[i] = static_cast<uint8_t>(r.next() & 0xFFu);
        const __half d = __float2half(0.005f + 0.02f * std::fabs(r.uf()));
        std::memcpy(p + 208, &d, 2);
    }
}

void fill_iq_or_q4k(std::vector<uint8_t>& buf, int iq_type, int rows, int K, Rng& r) {
    const size_t rb = gg::type_row_bytes(iq_type, K);
    const size_t nb = (size_t) (K / 256);
    const size_t bb = rb / nb;
    buf.resize((size_t) rows * rb);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        uint8_t* p = buf.data() + b * bb;
        for (size_t i = 0; i < bb; ++i) p[i] = static_cast<uint8_t>(r.next() & 0xFFu);
        const __half d = __float2half(0.004f + 0.015f * std::fabs(r.uf()));
        if (iq_type == iq::kQ4_K) {
            const __half dmin = __float2half(0.002f + 0.01f * std::fabs(r.uf()));
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dmin, 2);
        } else {
            // IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S all start with fp16 d at offset 0.
            std::memcpy(p, &d, 2);
        }
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
    bool finite = true;
};

ErrStats compare_vec(const std::vector<float>& ref, const std::vector<float>& got, size_t n) {
    ErrStats e;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            e.finite = false;
            continue;
        }
        const float d = std::fabs(ref[i] - got[i]);
        if (d > e.max_abs) e.max_abs = d;
        num += (double) d * d;
        den += (double) ref[i] * ref[i];
    }
    e.rel_l2 = den > 0.0 ? static_cast<float>(std::sqrt(num / den)) : static_cast<float>(std::sqrt(num));
    return e;
}

__global__ void flush_l2_kernel(uint4* buf, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = make_uint4((unsigned) i, (unsigned) (i + 1), (unsigned) (i + 2), (unsigned) (i + 3));
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n = (256ull * 1024 * 1024) / sizeof(uint4);
    L2Flusher() { CK(cudaMalloc(&buf, n * sizeof(uint4))); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
    void flush(cudaStream_t s) { flush_l2_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(buf, n); }
};

template <typename Fn>
float bench_us(Fn&& fn, L2Flusher& fl, int iters = 25, cudaStream_t s = nullptr) {
    fn();
    CK(cudaStreamSynchronize(s));
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    fn();
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    float total_ms = 0.0f;
    for (int i = 0; i < iters + 5; ++i) {
        fl.flush(s);
        CK(cudaEventRecord(t0, s));
        CK(cudaGraphLaunch(exec, s));
        CK(cudaEventRecord(t1, s));
        CK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        if (i >= 5) total_ms += ms;
    }
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(gr));
    return (total_ms * 1000.0f) / static_cast<float>(iters);
}

bool test_wo_a_grouped(int gg_fmt, int gg_ktype, const char* label, Rng& r, L2Flusher& fl, cudaStream_t s) {
    constexpr int G = 8, N = 1024, K = 4096;
    std::vector<float> hx(G * K);
    fill_f32(hx, r, 0.4f);

    std::vector<uint8_t> hw_all;
    const size_t mat_bytes = (gg_fmt == gg::kFmtQ8_0) ? ((size_t) N * (K / 32) * 34u)
                                                      : ((size_t) N * (K / 256) * 210u);
    const size_t stride_bytes = (mat_bytes + 255u) & ~size_t(255u);
    hw_all.resize(G * stride_bytes, 0);
    for (int g = 0; g < G; ++g) {
        std::vector<uint8_t> tmp;
        if (gg_fmt == gg::kFmtQ8_0) fill_q8_0(tmp, N, K, r);
        else fill_q6_k(tmp, N, K, r);
        std::memcpy(hw_all.data() + g * stride_bytes, tmp.data(), tmp.size());
    }

    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_new = nullptr;
    CK(cudaMalloc(&dw, hw_all.size()));
    CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CK(cudaMalloc(&dy_ref, G * N * sizeof(float)));
    CK(cudaMalloc(&dy_new, G * N * sizeof(float)));
    CK(cudaMemcpy(dw, hw_all.data(), hw_all.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    x3::Mat mats[G];
    x3::MvJob jobs[G];
    const void* ptrs[G];
    for (int g = 0; g < G; ++g) {
        mats[g] = {};
        mats[g].raw = dw + g * stride_bytes;
        mats[g].fmt = gg_fmt;
        mats[g].K = gg_ktype;
        mats[g].n = N;
        mats[g].k = K;
        mats[g].ld = 0;
        ptrs[g] = mats[g].raw;
        jobs[g] = {};
        jobs[g].m = &mats[g];
        jobs[g].xf = dx + (size_t) g * K;
        jobs[g].y = dy_ref + (size_t) g * N;
        jobs[g].ncol = 1;
        jobs[g].xf_cs = G * K;
        jobs[g].y_cs = G * N;
        jobs[g].alpha = 1.0f;
    }

    // Reference: existing gg::mv with 8 jobs (bypasses sm120::dense_mv because n == 8 != 1).
    CK(cudaMemsetAsync(dy_ref, 0, G * N * sizeof(float), s));
    CK(cudaMemsetAsync(dy_new, 0, G * N * sizeof(float), s));
    if (!gg::mv(jobs, G, s)) {
        std::fprintf(stderr, "[FAIL] wo_a_grouped %s: ref gg::mv failed\n", label);
        return false;
    }
    if (!ds4_sm::wo_a_grouped(ptrs, gg_fmt, gg_ktype, G, N, K, dx, dy_new, 1, s)) {
        std::fprintf(stderr, "[FAIL] wo_a_grouped %s: sm120::wo_a_grouped returned false\n", label);
        return false;
    }
    CK(cudaStreamSynchronize(s));

    std::vector<float> href(G * N), hnew(G * N);
    CK(cudaMemcpy(href.data(), dy_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hnew.data(), dy_new, hnew.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats e = compare_vec(href, hnew, href.size());

    const float us_ref = bench_us([&] { (void) gg::mv(jobs, G, s); }, fl, 20, s);
    const float us_new = bench_us([&] { (void) ds4_sm::wo_a_grouped(ptrs, gg_fmt, gg_ktype, G, N, K, dx, dy_new, 1, s); }, fl, 20, s);
    const bool ok = e.finite && e.rel_l2 < 1.5e-2f;
    std::printf("[%s] wo_a_grouped (%s, 8x1024x4096): max_abs=%.4g rel_l2=%.4g | ref=%.1f us  sm120=%.1f us  (%.2fx)\n",
                ok ? "PASS" : "FAIL", label, e.max_abs, e.rel_l2, us_ref, us_new, us_ref / us_new);

    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy_ref));
    CK(cudaFree(dy_new));
    return ok;
}

bool test_dense_op(const char* name, int gg_fmt, int gg_ktype, int N, int K, Rng& r, L2Flusher& fl, cudaStream_t s) {
    std::vector<float> hx(K);
    fill_f32(hx, r, 0.4f);
    std::vector<uint8_t> hw;
    if (gg_fmt == gg::kFmtQ8_0) fill_q8_0(hw, N, K, r);
    else fill_q6_k(hw, N, K, r);

    uint8_t* dw = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_new = nullptr;
    CK(cudaMalloc(&dw, hw.size()));
    CK(cudaMalloc(&dx, hx.size() * sizeof(float)));
    CK(cudaMalloc(&dy_ref, (size_t) N * sizeof(float)));
    CK(cudaMalloc(&dy_new, (size_t) N * sizeof(float)));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Use alpha = 1.000001f? No — pass a 2-job batch with a tiny dummy or call gg::mv with bias != nullptr?
    // Cleanest: pass a zero bias buffer to force existing gg::mv path without modifying env!
    float* dzero_bias = nullptr;
    CK(cudaMalloc(&dzero_bias, (size_t) N * sizeof(float)));
    CK(cudaMemset(dzero_bias, 0, (size_t) N * sizeof(float)));

    x3::Mat mat{};
    mat.raw = dw;
    mat.fmt = gg_fmt;
    mat.K = gg_ktype;
    mat.n = N;
    mat.k = K;
    mat.ld = 0;

    x3::MvJob job{};
    job.m = &mat;
    job.xf = dx;
    job.y = dy_ref;
    job.bias = dzero_bias;  // forces legacy gg::mv path for exact A/B comparison
    job.ncol = 1;
    job.xf_cs = (size_t) K;
    job.y_cs = (size_t) N;
    job.alpha = 1.0f;

    if (!gg::mv(&job, 1, s)) {
        std::fprintf(stderr, "[FAIL] dense %s: ref gg::mv failed\n", name);
        return false;
    }
    if (!ds4_sm::dense_mv(dw, gg_fmt, gg_ktype, N, K, dx, dy_new, 1, s)) {
        std::fprintf(stderr, "[FAIL] dense %s: sm120::dense_mv returned false\n", name);
        return false;
    }
    CK(cudaStreamSynchronize(s));

    std::vector<float> href(N), hnew(N);
    CK(cudaMemcpy(href.data(), dy_ref, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hnew.data(), dy_new, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost));
    const ErrStats e = compare_vec(href, hnew, (size_t) N);

    const float us_ref = bench_us([&] { (void) gg::mv(&job, 1, s); }, fl, 20, s);
    const float us_new = bench_us([&] { (void) ds4_sm::dense_mv(dw, gg_fmt, gg_ktype, N, K, dx, dy_new, 1, s); }, fl, 20, s);
    const bool ok = e.finite && e.rel_l2 < 1.5e-2f;
    std::printf("[%s] dense %-22s (%dx%d): max_abs=%.4g rel_l2=%.4g | ref=%.1f us  sm120=%.1f us  (%.2fx)\n",
                ok ? "PASS" : "FAIL", name, N, K, e.max_abs, e.rel_l2, us_ref, us_new, us_ref / us_new);

    CK(cudaFree(dzero_bias));
    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy_ref));
    CK(cudaFree(dy_new));
    return ok;
}

bool test_moe_format(int iq_type, const char* label, size_t slack, bool partial_mask, Rng& r, L2Flusher& fl, cudaStream_t s) {
    constexpr int K_EXP = 6, D = 5120, FF = 2304;
    const float limit = 10.0f;

    const size_t gu_rb = gg::type_row_bytes(iq_type, D);
    const size_t dn_rb = gg::type_row_bytes(iq_type, FF);
    const size_t w1_bytes = (size_t) FF * gu_rb;
    const size_t w3_bytes = (size_t) FF * gu_rb;
    const size_t w2_bytes = (size_t) D * dn_rb;
    const auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

    size_t tr[3];
    tr[0] = 0;
    tr[1] = align256(w1_bytes) + slack;
    tr[2] = tr[1] + align256(w3_bytes) + slack;
    const size_t blob_bytes = align256(tr[2] + w2_bytes);

    std::vector<uint8_t> hblobs((size_t) K_EXP * blob_bytes, 0);
    for (int e = 0; e < K_EXP; ++e) {
        std::vector<uint8_t> bw1, bw3, bw2;
        fill_iq_or_q4k(bw1, iq_type, FF, D, r);
        fill_iq_or_q4k(bw3, iq_type, FF, D, r);
        fill_iq_or_q4k(bw2, iq_type, D, FF, r);
        uint8_t* dst = hblobs.data() + (size_t) e * blob_bytes;
        std::memcpy(dst + tr[0], bw1.data(), bw1.size());
        std::memcpy(dst + tr[1], bw3.data(), bw3.size());
        std::memcpy(dst + tr[2], bw2.data(), bw2.size());
    }

    std::vector<float> hx(D);
    fill_f32(hx, r, 0.3f);

    uint8_t* dblobs = nullptr;
    unsigned long long* dplan = nullptr;
    float *dx = nullptr, *dh_ref = nullptr, *dh_new = nullptr, *dp_ref = nullptr, *dp_new = nullptr;
    int8_t* dxq = nullptr;
    float* dxd = nullptr;
    CK(cudaMalloc(&dblobs, hblobs.size()));
    CK(cudaMalloc(&dplan, K_EXP * sizeof(unsigned long long)));
    CK(cudaMalloc(&dx, D * sizeof(float)));
    CK(cudaMalloc(&dh_ref, K_EXP * FF * sizeof(float)));
    CK(cudaMalloc(&dh_new, K_EXP * FF * sizeof(float)));
    CK(cudaMalloc(&dp_ref, K_EXP * D * sizeof(float)));
    CK(cudaMalloc(&dp_new, K_EXP * D * sizeof(float)));
    CK(cudaMalloc(&dxq, K_EXP * D));
    CK(cudaMalloc(&dxd, K_EXP * (D / 32) * sizeof(float)));

    CK(cudaMemcpy(dblobs, hblobs.data(), hblobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    unsigned long long hplan[K_EXP];
    for (int e = 0; e < K_EXP; ++e) {
        if (partial_mask && (e == 2 || e == 5)) hplan[e] = 0ull;
        else hplan[e] = reinterpret_cast<unsigned long long>(dblobs + (size_t) e * blob_bytes);
    }
    CK(cudaMemcpy(dplan, hplan, sizeof(hplan), cudaMemcpyHostToDevice));

    // Sentinel pattern in output buffers to prove masked slots (ids[e] < 0) are untouched.
    std::vector<float> sentinel_h(K_EXP * FF, 123.5f), sentinel_p(K_EXP * D, -77.25f);
    CK(cudaMemcpy(dh_ref, sentinel_h.data(), sentinel_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dh_new, sentinel_h.data(), sentinel_h.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp_ref, sentinel_p.data(), sentinel_p.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp_new, sentinel_p.data(), sentinel_p.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Legacy iq::gate_up + iq::down reference
    iq::Args ia{};
    ia.plan_ptr = dplan;
    ia.tr[0] = tr[0]; ia.tr[1] = tr[1]; ia.tr[2] = tr[2];
    ia.tg = iq_type; ia.td = iq_type;
    ia.n_embd = D; ia.n_ff = FF; ia.limit = limit;
    ia.h = dh_ref; ia.part = dp_ref;
    ia.xq = dxq; ia.xd = dxd;
    ia.hq = dxq; ia.hd = dxd;

    auto run_ref_gu = [&] {
        gg::act_q8k(dx, 1, D, dxq, dxd, s);
        iq::gate_up(ia, K_EXP, 1, s);
    };
    auto run_new_gu = [&] {
        (void) ds4_sm::moe_gate_up_t1(dplan, tr, iq_type, K_EXP, D, FF, limit, dx, dh_new, s, /*force_iq=*/true);
    };
    auto run_ref_dn = [&] {
        gg::act_q8k(dh_ref, K_EXP, FF, dxq, dxd, s);
        iq::down(ia, K_EXP, 1, s);
    };
    auto run_new_dn = [&] {
        (void) ds4_sm::moe_down_t1(dplan, tr, iq_type, K_EXP, D, FF, dh_ref, dp_new, s, /*force_iq=*/true);
    };

    run_ref_gu();
    if (!ds4_sm::moe_gate_up_t1(dplan, tr, iq_type, K_EXP, D, FF, limit, dx, dh_new, s, /*force_iq=*/true)) {
        std::fprintf(stderr, "[FAIL] moe_gate_up %s: sm120 returned false\n", label);
        return false;
    }
    run_ref_dn();
    if (!ds4_sm::moe_down_t1(dplan, tr, iq_type, K_EXP, D, FF, dh_ref, dp_new, s, /*force_iq=*/true)) {
        std::fprintf(stderr, "[FAIL] moe_down %s: sm120 returned false\n", label);
        return false;
    }
    CK(cudaStreamSynchronize(s));

    std::vector<float> h_gu_ref(K_EXP * FF), h_gu_new(K_EXP * FF), h_dn_ref(K_EXP * D), h_dn_new(K_EXP * D);
    CK(cudaMemcpy(h_gu_ref.data(), dh_ref, h_gu_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_gu_new.data(), dh_new, h_gu_new.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dn_ref.data(), dp_ref, h_dn_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dn_new.data(), dp_new, h_dn_new.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify masked experts stayed at sentinel and active experts match closely.
    bool mask_ok = true;
    std::vector<float> act_gu_ref, act_gu_new, act_dn_ref, act_dn_new;
    for (int e = 0; e < K_EXP; ++e) {
        if (hplan[e] == 0ull) {
            for (int c = 0; c < FF; ++c)
                if (h_gu_new[e * FF + c] != 123.5f) mask_ok = false;
            for (int c = 0; c < D; ++c)
                if (h_dn_new[e * D + c] != -77.25f) mask_ok = false;
        } else {
            act_gu_ref.insert(act_gu_ref.end(), h_gu_ref.begin() + e * FF, h_gu_ref.begin() + (e + 1) * FF);
            act_gu_new.insert(act_gu_new.end(), h_gu_new.begin() + e * FF, h_gu_new.begin() + (e + 1) * FF);
            act_dn_ref.insert(act_dn_ref.end(), h_dn_ref.begin() + e * D, h_dn_ref.begin() + (e + 1) * D);
            act_dn_new.insert(act_dn_new.end(), h_dn_new.begin() + e * D, h_dn_new.begin() + (e + 1) * D);
        }
    }
    const ErrStats e_gu = compare_vec(act_gu_ref, act_gu_new, act_gu_ref.size());
    const ErrStats e_dn = compare_vec(act_dn_ref, act_dn_new, act_dn_ref.size());

    const float us_gu_ref = bench_us(run_ref_gu, fl, 20, s);
    const float us_gu_new = bench_us(run_new_gu, fl, 20, s);
    const float us_dn_ref = bench_us(run_ref_dn, fl, 20, s);
    const float us_dn_new = bench_us(run_new_dn, fl, 20, s);

    // Note: iq::gate_up uses Q8_K (256-elem activation scale) whereas sm120 uses Q8_1 (32-elem activation scale),
    // so relative L2 diff reflects finer 32-elem vs 256-elem quantization (~1-2e-2).
    const bool ok = mask_ok && e_gu.finite && e_dn.finite && e_gu.rel_l2 < 3.5e-2f && e_dn.rel_l2 < 3.5e-2f;
    std::printf("[%s] moe %-8s (slack=%4zu mask=%d): GU rel=%.4g ref=%.1fus sm120=%.1fus (%.2fx) | DN rel=%.4g ref=%.1fus sm120=%.1fus (%.2fx)\n",
                ok ? "PASS" : "FAIL", label, slack, partial_mask ? 1 : 0,
                e_gu.rel_l2, us_gu_ref, us_gu_new, us_gu_ref / us_gu_new,
                e_dn.rel_l2, us_dn_ref, us_dn_new, us_dn_ref / us_dn_new);

    CK(cudaFree(dblobs)); CK(cudaFree(dplan)); CK(cudaFree(dx));
    CK(cudaFree(dh_ref)); CK(cudaFree(dh_new)); CK(cudaFree(dp_ref)); CK(cudaFree(dp_new));
    CK(cudaFree(dxq)); CK(cudaFree(dxd));
    return ok;
}

bool test_task20_allreduce_local(Rng& r, cudaStream_t s) {
    constexpr int D = 5120, M = 1;
    constexpr float eps = 1e-6f;
    std::vector<float> hp0(D), hp1(D), hres(D), hgam(D);
    fill_f32(hp0, r, 0.5f);
    fill_f32(hp1, r, 0.5f);
    fill_f32(hres, r, 0.5f);
    for (float& g : hgam) g = 0.8f + 0.4f * std::fabs(r.uf());

    float *dp0 = nullptr, *dp1 = nullptr, *dres = nullptr, *dgam = nullptr, *dhid = nullptr;
    std::int8_t* dq = nullptr;
    strata::cuda::sm120::Q81Meta* dmeta = nullptr;
    CK(cudaMalloc(&dp0, D * sizeof(float)));
    CK(cudaMalloc(&dp1, D * sizeof(float)));
    CK(cudaMalloc(&dres, D * sizeof(float)));
    CK(cudaMalloc(&dgam, D * sizeof(float)));
    CK(cudaMalloc(&dhid, D * sizeof(float)));
    CK(cudaMalloc(&dq, D));
    CK(cudaMalloc(&dmeta, (D / 32) * sizeof(strata::cuda::sm120::Q81Meta)));
    CK(cudaMemcpy(dp0, hp0.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp1, hp1.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dres, hres.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgam, hgam.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    tp::SyncJob job{};
    job.part = dp0;
    job.elem = tp::Elem::kF32;
    job.residual = dres;
    job.gamma = dgam;
    job.hidden = dhid;
    job.q = dq;
    job.meta = dmeta;
    job.M = M;
    job.D = D;
    job.eps = eps;

    CK(tp::launch_local(job, dp1, /*late_trigger=*/false, s, /*pdl=*/false));
    CK(cudaStreamSynchronize(s));

    std::vector<float> hhid(D);
    std::vector<std::int8_t> hq(D);
    std::vector<strata::cuda::sm120::Q81Meta> hmeta(D / 32);
    CK(cudaMemcpy(hhid.data(), dhid, D * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq.data(), dq, D, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hmeta.data(), dmeta, hmeta.size() * sizeof(strata::cuda::sm120::Q81Meta), cudaMemcpyDeviceToHost));

    std::vector<float> ref_hid(D), ref_norm(D), got_norm(D);
    double ss = 0.0;
    for (int i = 0; i < D; ++i) {
        ref_hid[i] = hres[i] + (hp0[i] + hp1[i]);
        ss += (double) ref_hid[i] * ref_hid[i];
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
    for (int i = 0; i < D; ++i) {
        ref_norm[i] = ref_hid[i] * inv * hgam[i];
        const float sc = hmeta[i / 32].scale;
        got_norm[i] = static_cast<float>(hq[i]) * sc;
    }
    const ErrStats eh = compare_vec(ref_hid, hhid, D);
    const ErrStats en = compare_vec(ref_norm, got_norm, D);
    const bool ok = eh.finite && en.finite && eh.max_abs < 1e-5f && en.rel_l2 < 1.5e-2f;
    std::printf("[%s] task20 allreduce_sm120 (kLocal D=5120): hid_max=%.4g q8_rel=%.4g\n",
                ok ? "PASS" : "FAIL", eh.max_abs, en.rel_l2);

    CK(cudaFree(dp0)); CK(cudaFree(dp1)); CK(cudaFree(dres)); CK(cudaFree(dgam));
    CK(cudaFree(dhid)); CK(cudaFree(dq)); CK(cudaFree(dmeta));
    return ok;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("ds4_sm120_test: no CUDA device, skipping (77)\n");
        return 77;
    }
    int maj = 0, min = 0;
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0));
    CK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0));
    if (maj != 12 || min != 0) {
        std::printf("ds4_sm120_test: device 0 is sm_%d%d (not sm_120), skipping (77)\n", maj, min);
        return 77;
    }
    if (!ds4_sm::enabled_on_device()) {
        std::fprintf(stderr, "[FAIL] sm120::enabled_on_device() returned false on sm_120!\n");
        return 1;
    }
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    L2Flusher fl;
    Rng r;
    bool all_ok = true;

    all_ok &= test_wo_a_grouped(gg::kFmtQ8_0, 0, "Q8_0", r, fl, s);
    all_ok &= test_wo_a_grouped(gg::kFmtGG, iq::kQ6_K, "Q6_K", r, fl, s);

    all_ok &= test_dense_op("attn_wq_a Q8_0", gg::kFmtQ8_0, 0, 1280, 5120, r, fl, s);
    all_ok &= test_dense_op("attn_wkv  Q8_0", gg::kFmtQ8_0, 0, 512, 5120, r, fl, s);
    all_ok &= test_dense_op("attn_wq_b Q6_K", gg::kFmtGG, iq::kQ6_K, 32768, 1280, r, fl, s);
    all_ok &= test_dense_op("attn_wo_b Q8_0", gg::kFmtQ8_0, 0, 5120, 8192, r, fl, s);
    all_ok &= test_dense_op("attn_wo_b Q6_K", gg::kFmtGG, iq::kQ6_K, 5120, 8192, r, fl, s);

    all_ok &= test_moe_format(iq::kIQ2_XXS, "IQ2_XXS", 0, false, r, fl, s);
    all_ok &= test_moe_format(iq::kIQ2_XXS, "IQ2_XXS", 8192, true, r, fl, s);
    all_ok &= test_moe_format(iq::kIQ2_S, "IQ2_S", 0, false, r, fl, s);
    all_ok &= test_moe_format(iq::kIQ2_S, "IQ2_S", 8192, true, r, fl, s);
    all_ok &= test_moe_format(iq::kIQ3_S, "IQ3_S", 0, false, r, fl, s);
    all_ok &= test_moe_format(iq::kQ4_K, "Q4_K", 0, false, r, fl, s);
    all_ok &= test_moe_format(iq::kQ4_K, "Q4_K", 8192, true, r, fl, s);

    all_ok &= test_task20_allreduce_local(r, s);

    CK(cudaStreamDestroy(s));
    std::printf("\nds4_sm120_test: %s\n", all_ok ? "ALL CHECKS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
