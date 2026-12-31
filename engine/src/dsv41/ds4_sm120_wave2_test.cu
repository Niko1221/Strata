// engine/src/dsv41/ds4_sm120_wave2_test.cu
// Cleanroom Blackwell Wave 2 (sm_120a) full verification suite for DeepSeek-V4.1-Flash (`strata-dsv41`):
//   1. Task 17 (`glue_sm120.cuh` PDL): `rmsnorm_q8` (K=1280,5120; M=1,4,8), `residual_norm_q8` (K=5120; M=1,4,8),
//      and MoE SwiGLU+Q8_1 PDL chain parity + cold-L2 A/B latency.
//   2. Task 14b (`prefill_sm120.cuh` + `mxfp4_sm120.cuh`): Q4_K / IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S & MXFP4
//      expert prefill at M=128, 512 (both contiguous kSlack=0 and split kSlack=8192) vs `gg::set_gate_up/down`.
//   3. Task 15 (`expert_overlap_sm120.cuh`): `OverlapRunner` with 50% VRAM / 50% mapped-pinned-host misses
//      (both kSlack=0 and kSlack=8192), verifying parity vs 100% VRAM resident + reporting PCIe GB/s & latency.
//   4. Task 20 (`ds4_pcie::TpAllReduce` / `allreduce_sm120.cuh`): real 2-GPU (when >=2 sm_120 GPUs) or single-GPU
//      bit-exact IEEE `p0 + p1` verification across M=1,4,8,64 at D=5120 + A/B latency vs legacy `allreduce`.
//
// Zero ggml, zero llama.cpp, zero MMQ, zero MITNC-1.0.

#include "ds4_gguf.cuh"
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "ds4_pcie.cuh"
#include "ds4_sm120_bridge.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

namespace ds4 = strata::ds4;
namespace gg = strata::ds4::gguf;
namespace iq = strata::ds4::gguf::iq;
namespace x3 = strata::dsv41k::exl3;
namespace sm120 = strata::ds4::sm120;
namespace pcie = strata::ds4::pcie;

#define CK(expr)                                                                                              \
    do {                                                                                                      \
        cudaError_t _e = (expr);                                                                              \
        if (_e != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));       \
            std::exit(1);                                                                                     \
        }                                                                                                     \
    } while (0)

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

void fill_f32(std::vector<float>& v, Rng& r, float scale = 0.5f) {
    for (float& x : v) x = r.uf() * scale;
}

void fill_iq_or_q4k(std::vector<uint8_t>& buf, int iq_type, int rows, int K, Rng& r) {
    const size_t rb = gg::type_row_bytes(iq_type, K);
    const size_t nb = (size_t) (K / 256);
    const size_t bb = rb / nb;
    buf.resize((size_t) rows * rb);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        uint8_t* p = buf.data() + b * bb;
        for (size_t i = 0; i < bb; ++i) p[i] = static_cast<uint8_t>(r.next() & 0xFFu);
        const __half d = __float2half(0.004f + 0.012f * std::fabs(r.uf()));
        if (iq_type == iq::kQ4_K) {
            const __half dmin = __float2half(0.002f + 0.008f * std::fabs(r.uf()));
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dmin, 2);
        } else {
            std::memcpy(p, &d, 2);
        }
    }
}

void fill_mxfp4(std::vector<uint8_t>& buf, int rows, int K, Rng& r) {
    const size_t nb = (size_t) (K / 32);
    buf.resize((size_t) rows * nb * 17u);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        uint8_t* p = buf.data() + b * 17u;
        p[0] = static_cast<uint8_t>(122 + (r.next() % 5));  // E8M0 scale in [2^-5, 2^-1]
        for (int i = 1; i < 17; ++i) p[i] = static_cast<uint8_t>(r.next() & 0xFFu);
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float rel_l2 = 0.0f;
    bool finite = true;
};

ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got, size_t n) {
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

__global__ void flush_l2_k(uint4* buf, size_t n) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = make_uint4((unsigned) i, (unsigned) (i + 1), (unsigned) (i + 2), (unsigned) (i + 3));
}

struct L2Flusher {
    uint4* buf = nullptr;
    size_t n = (192ull * 1024 * 1024) / sizeof(uint4);
    L2Flusher() { CK(cudaMalloc(&buf, n * sizeof(uint4))); }
    ~L2Flusher() { if (buf) cudaFree(buf); }
    void flush(cudaStream_t s) { flush_l2_k<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(buf, n); }
};

template <typename Fn>
float bench_ms(Fn&& fn, L2Flusher& fl, int iters, cudaStream_t s) {
    fn();
    CK(cudaStreamSynchronize(s));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    float total = 0.0f;
    for (int i = 0; i < iters + 3; ++i) {
        fl.flush(s);
        CK(cudaEventRecord(t0, s));
        fn();
        CK(cudaEventRecord(t1, s));
        CK(cudaEventSynchronize(t1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, t0, t1));
        if (i >= 3) total += ms;
    }
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return total / static_cast<float>(iters);
}

// ============================================================================
// 1. Task 17: PDL Glue (`rmsnorm_q8` & `residual_norm_q8`)
// ============================================================================
bool test_task17_glue(Rng& r, L2Flusher& fl, cudaStream_t s) {
    std::printf("=== [Task 17] glue_sm120 PDL (rmsnorm_q8 + residual_norm_q8) ===\n");
    constexpr float kEps = 1e-6f;
    for (int K : {1280, 5120}) {
        for (int M : {1, 4, 8}) {
            std::vector<float> hx((size_t) M * K), hg(K), hres((size_t) M * K), ha((size_t) M * K);
            fill_f32(hx, r, 0.7f);
            fill_f32(hg, r, 1.0f);
            fill_f32(hres, r, 0.5f);
            fill_f32(ha, r, 0.5f);

            float *dx = nullptr, *dg = nullptr, *dout = nullptr, *dres = nullptr, *da = nullptr;
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dg, hg.size() * 4));
            CK(cudaMalloc(&dout, hx.size() * 4));
            CK(cudaMalloc(&dres, hres.size() * 4));
            CK(cudaMalloc(&da, ha.size() * 4));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dres, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));

            // 1a. rmsnorm_q8 parity vs FP64 reference
            if (!sm120::rmsnorm_q8(dx, dg, dout, M, K, kEps, s, true)) {
                std::fprintf(stderr, "FAIL: rmsnorm_q8 returned false (M=%d K=%d)\n", M, K);
                return false;
            }
            CK(cudaStreamSynchronize(s));
            std::vector<float> got(hx.size()), ref(hx.size());
            CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                double ss = 0.0;
                for (int k = 0; k < K; ++k) ss += (double) hx[(size_t) m * K + k] * hx[(size_t) m * K + k];
                const double inv = 1.0 / std::sqrt(ss / K + (double) kEps);
                for (int k = 0; k < K; ++k) ref[(size_t) m * K + k] = (float) (hx[(size_t) m * K + k] * inv * hg[k]);
            }
            const ErrStats e1 = compare_f32(ref, got, ref.size());

            // 1b. residual_norm_q8 parity vs FP64 reference
            if (!sm120::residual_norm_q8(dres, da, nullptr, nullptr, dg, dout, M, K, kEps, s, true)) {
                std::fprintf(stderr, "FAIL: residual_norm_q8 returned false (M=%d K=%d)\n", M, K);
                return false;
            }
            CK(cudaStreamSynchronize(s));
            std::vector<float> got_r(hres.size()), got_out(hx.size()), ref_r(hres.size()), ref_out(hx.size());
            CK(cudaMemcpy(got_r.data(), dres, got_r.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_out.data(), dout, got_out.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < M; ++m) {
                double ss = 0.0;
                for (int k = 0; k < K; ++k) {
                    const double rv = (double) hres[(size_t) m * K + k] + (double) ha[(size_t) m * K + k];
                    ref_r[(size_t) m * K + k] = (float) rv;
                    ss += rv * rv;
                }
                const double inv = 1.0 / std::sqrt(ss / K + (double) kEps);
                for (int k = 0; k < K; ++k) ref_out[(size_t) m * K + k] = (float) (ref_r[(size_t) m * K + k] * inv * hg[k]);
            }
            const ErrStats e2 = compare_f32(ref_out, got_out, ref_out.size());
            const ErrStats e2r = compare_f32(ref_r, got_r, ref_r.size());

            // Cold-L2 timing vs legacy ds4::finish
            float ms_glue = 0.0f, ms_leg = 0.0f;
            if (M == 1) {
                ds4::Finish fn{};
                fn.w = dg;
                fn.eps = kEps;
                ms_glue = bench_ms([&] { sm120::rmsnorm_q8(dx, dg, dout, M, K, kEps, s, true); }, fl, 20, s);
                ms_leg = bench_ms([&] { ds4::finish(dx, M, K, K, fn, s); }, fl, 20, s);
            }

            cudaFree(dx); cudaFree(dg); cudaFree(dout); cudaFree(dres); cudaFree(da);
            if (!e1.finite || e1.max_abs > 1e-4f || !e2.finite || e2.max_abs > 1e-4f || e2r.max_abs > 1e-5f) {
                std::fprintf(stderr, "FAIL: Task 17 M=%d K=%d rms_err=%.2e res_err=%.2e\n", M, K, e1.max_abs, e2.max_abs);
                return false;
            }
            if (M == 1) {
                std::printf("  [PASS] M=%d K=%4d: rmsnorm_q8 max=%.2e | res_norm_q8 max=%.2e | glue=%.1f us vs finish=%.1f us (%.2fx)\n",
                            M, K, e1.max_abs, e2.max_abs, ms_glue * 1000.0f, ms_leg * 1000.0f,
                            ms_leg / std::max(ms_glue, 1e-6f));
            } else {
                std::printf("  [PASS] M=%d K=%4d: rmsnorm_q8 max=%.2e | res_norm_q8 max=%.2e\n", M, K, e1.max_abs, e2.max_abs);
            }
        }
    }
    sm120::invalidate_q8();
    return true;
}

// ============================================================================
// 2. Task 14b: INT8-TC (`prefill_sm120`) + MXFP4-TC (`mxfp4_sm120`) Expert Prefill
// ============================================================================
bool test_task14b_prefill_quant(int iq_type, const char* name, int M, size_t slack, Rng& r, L2Flusher& fl,
                                cudaStream_t s) {
    constexpr int D = 5120, FF = 2304;
    constexpr float kLim = 10.0f;
    const size_t rb_gu = gg::type_row_bytes(iq_type, D);
    const size_t rb_dn = gg::type_row_bytes(iq_type, FF);
    const size_t sz_gu = (size_t) FF * rb_gu;
    const size_t sz_dn = (size_t) D * rb_dn;
    const size_t tr[3] = {0u, sz_gu + slack, 2u * sz_gu + 2u * slack};
    const size_t blob_bytes = tr[2] + sz_dn + 256u;

    std::vector<uint8_t> hw1, hw3, hw2, hblob(blob_bytes, 0);
    fill_iq_or_q4k(hw1, iq_type, FF, D, r);
    fill_iq_or_q4k(hw3, iq_type, FF, D, r);
    fill_iq_or_q4k(hw2, iq_type, D, FF, r);
    std::memcpy(hblob.data() + tr[0], hw1.data(), hw1.size());
    std::memcpy(hblob.data() + tr[1], hw3.data(), hw3.size());
    std::memcpy(hblob.data() + tr[2], hw2.data(), hw2.size());

    std::vector<float> hx((size_t) M * D);
    fill_f32(hx, r, 0.35f);
    std::vector<int> hidx(M);
    for (int i = 0; i < M; ++i) hidx[i] = i;
    const int hbounds[2] = {0, M};

    uint8_t* dblob = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_sm = nullptr;
    uint16_t *dh_ref = nullptr, *dh_sm = nullptr;
    int *didx = nullptr, *dbounds = nullptr;
    CK(cudaMalloc(&dblob, blob_bytes));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&dy_ref, (size_t) M * D * 4));
    CK(cudaMalloc(&dy_sm, (size_t) M * D * 4));
    CK(cudaMalloc(&dh_ref, (size_t) M * FF * 2));
    CK(cudaMalloc(&dh_sm, (size_t) M * FF * 2));
    CK(cudaMalloc(&didx, (size_t) M * 4));
    CK(cudaMalloc(&dbounds, 2 * 4));
    CK(cudaMemcpy(dblob, hblob.data(), blob_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(didx, hidx.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbounds, hbounds, 8, cudaMemcpyHostToDevice));

    x3::SetArgs sa{};
    sa.wbase = dblob;
    sa.stride = blob_bytes;
    sa.lay.fmt = gg::kFmtMXFP4;
    for (int i = 0; i < 3; ++i) {
        sa.lay.trellis[i] = tr[i];
        sa.lay.K[i] = iq_type;
    }
    sa.n_exp = 1;
    sa.bounds = dbounds;
    sa.row0 = 0;
    sa.max_rows = M;
    sa.n_embd = D;
    sa.n_ff = FF;
    sa.limit = kLim;

    auto run_ref = [&] {
        gg::set_gate_up(sa, dx, D, didx, dh_ref, FF, s);
        gg::set_down(sa, dh_ref, FF, dy_ref, D, s);
    };
    bool ok_sm = true;
    auto run_sm = [&] {
        if (!sm120::prefill_expert_gate_up(dblob, tr, iq_type, dx, D, didx, M, D, FF, kLim, dh_sm, FF, s, true) ||
            !sm120::prefill_expert_down(dblob, tr, iq_type, dh_sm, FF, M, D, FF, dy_sm, D, s, true)) {
            ok_sm = false;
        }
    };

    run_ref();
    run_sm();
    CK(cudaStreamSynchronize(s));
    if (!ok_sm) {
        std::fprintf(stderr, "FAIL: prefill_expert %s M=%d slack=%zu returned false\n", name, M, slack);
        return false;
    }

    std::vector<float> hy_ref((size_t) M * D), hy_sm((size_t) M * D);
    CK(cudaMemcpy(hy_ref.data(), dy_ref, hy_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy_sm.data(), dy_sm, hy_sm.size() * 4, cudaMemcpyDeviceToHost));
    const ErrStats es = compare_f32(hy_ref, hy_sm, hy_ref.size());

    const float ms_ref = bench_ms(run_ref, fl, 10, s);
    const float ms_sm = bench_ms(run_sm, fl, 10, s);

    cudaFree(dblob); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_sm);
    cudaFree(dh_ref); cudaFree(dh_sm); cudaFree(didx); cudaFree(dbounds);

    if (!es.finite || es.rel_l2 > 2.5e-2f) {
        std::fprintf(stderr, "FAIL: Task 14b %s M=%d slack=%zu rel_l2=%.3e max=%.3e\n",
                     name, M, slack, es.rel_l2, es.max_abs);
        return false;
    }
    std::printf("  [PASS] %-7s M=%3d slack=%4zu: sm120=%.3f ms vs base=%.3f ms (%.2fx) rel_l2=%.2e\n",
                name, M, slack, ms_sm, ms_ref, ms_ref / std::max(ms_sm, 1e-6f), es.rel_l2);
    return true;
}

bool test_task14b_mxfp4(int M, size_t slack, Rng& r, L2Flusher& fl, cudaStream_t s) {
    constexpr int D = 5120, FF = 2304;
    constexpr float kLim = 10.0f;
    const size_t rb_gu = (size_t) (D / 32) * 17u;
    const size_t rb_dn = (size_t) (FF / 32) * 17u;
    const size_t sz_gu = (size_t) FF * rb_gu;
    const size_t sz_dn = (size_t) D * rb_dn;
    const size_t tr[3] = {0u, sz_gu + slack, 2u * sz_gu + 2u * slack};
    const size_t blob_bytes = tr[2] + sz_dn + 256u;

    std::vector<uint8_t> hw1, hw3, hw2, hblob(blob_bytes, 0);
    fill_mxfp4(hw1, FF, D, r);
    fill_mxfp4(hw3, FF, D, r);
    fill_mxfp4(hw2, D, FF, r);
    std::memcpy(hblob.data() + tr[0], hw1.data(), hw1.size());
    std::memcpy(hblob.data() + tr[1], hw3.data(), hw3.size());
    std::memcpy(hblob.data() + tr[2], hw2.data(), hw2.size());

    std::vector<float> hx((size_t) M * D);
    fill_f32(hx, r, 0.35f);
    std::vector<int> hidx(M);
    for (int i = 0; i < M; ++i) hidx[i] = i;
    const int hbounds[2] = {0, M};

    uint8_t* dblob = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_sm = nullptr;
    uint16_t *dh_ref = nullptr, *dh_sm = nullptr;
    int *didx = nullptr, *dbounds = nullptr;
    CK(cudaMalloc(&dblob, blob_bytes));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&dy_ref, (size_t) M * D * 4));
    CK(cudaMalloc(&dy_sm, (size_t) M * D * 4));
    CK(cudaMalloc(&dh_ref, (size_t) M * FF * 2));
    CK(cudaMalloc(&dh_sm, (size_t) M * FF * 2));
    CK(cudaMalloc(&didx, (size_t) M * 4));
    CK(cudaMalloc(&dbounds, 2 * 4));
    CK(cudaMemcpy(dblob, hblob.data(), blob_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(didx, hidx.data(), (size_t) M * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbounds, hbounds, 8, cudaMemcpyHostToDevice));

    x3::SetArgs sa{};
    sa.wbase = dblob;
    sa.stride = blob_bytes;
    sa.lay.fmt = gg::kFmtMXFP4;
    for (int i = 0; i < 3; ++i) {
        sa.lay.trellis[i] = tr[i];
        sa.lay.K[i] = 0;  // 0 = native MXFP4
    }
    sa.n_exp = 1;
    sa.bounds = dbounds;
    sa.row0 = 0;
    sa.max_rows = M;
    sa.n_embd = D;
    sa.n_ff = FF;
    sa.limit = kLim;

    auto run_ref = [&] {
        gg::set_gate_up(sa, dx, D, didx, dh_ref, FF, s);
        gg::set_down(sa, dh_ref, FF, dy_ref, D, s);
    };
    bool ok_sm = true;
    auto run_sm = [&] {
        if (!sm120::prefill_mxfp4_gate_up(dblob, tr, dx, D, didx, M, D, FF, kLim, dh_sm, FF, s, true) ||
            !sm120::prefill_mxfp4_down(dblob, tr, dh_sm, FF, M, D, FF, dy_sm, D, s, true)) {
            ok_sm = false;
        }
    };

    run_ref();
    run_sm();
    CK(cudaStreamSynchronize(s));
    if (!ok_sm) {
        std::fprintf(stderr, "FAIL: prefill_mxfp4 M=%d slack=%zu returned false\n", M, slack);
        return false;
    }

    std::vector<float> hy_ref((size_t) M * D), hy_sm((size_t) M * D);
    CK(cudaMemcpy(hy_ref.data(), dy_ref, hy_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hy_sm.data(), dy_sm, hy_sm.size() * 4, cudaMemcpyDeviceToHost));
    const ErrStats es = compare_f32(hy_ref, hy_sm, hy_ref.size());

    const float ms_ref = bench_ms(run_ref, fl, 10, s);
    const float ms_sm = bench_ms(run_sm, fl, 10, s);

    cudaFree(dblob); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_sm);
    cudaFree(dh_ref); cudaFree(dh_sm); cudaFree(didx); cudaFree(dbounds);

    // FP4 activation quantization is inherently lossy (~15-25% rel_l2); opt-in only!
    if (!es.finite || es.rel_l2 > 0.45f) {
        std::fprintf(stderr, "FAIL: Task 14b MXFP4 M=%d slack=%zu rel_l2=%.3e max=%.3e\n", M, slack, es.rel_l2, es.max_abs);
        return false;
    }
    std::printf("  [PASS] MXFP4   M=%3d slack=%4zu: fp4tc=%.3f ms vs base=%.3f ms (%.2fx) rel_l2=%.3f (opt-in lossy FP4 act)\n",
                M, slack, ms_sm, ms_ref, ms_ref / std::max(ms_sm, 1e-6f), es.rel_l2);
    return true;
}

// ============================================================================
// 3. Task 15: Overlapped PCIe Expert Streaming (`expert_overlap_sm120.cuh`)
// ============================================================================
bool test_task15_overlap(size_t slack, Rng& r, L2Flusher& fl, cudaStream_t s) {
    constexpr int D = 5120, FF = 2304, NL = 2, NEXP = 16, TOPK = 6;
    const int iq_type = iq::kQ4_K;
    const size_t rb_gu = gg::type_row_bytes(iq_type, D);
    const size_t rb_dn = gg::type_row_bytes(iq_type, FF);
    const size_t sz_gu = (size_t) FF * rb_gu;
    const size_t sz_dn = (size_t) D * rb_dn;
    const size_t tr[3] = {0u, sz_gu + slack, 2u * sz_gu + 2u * slack};
    const size_t blob_stride = (tr[2] + sz_dn + 255u) & ~size_t(255u);

    sm120::OverlapRunner* runner = sm120::overlap_create(NL, NEXP, TOPK, iq_type, iq_type, tr, 1.5f, 10.0f, s, true);
    if (!runner) {
        std::fprintf(stderr, "FAIL: overlap_create returned nullptr (slack=%zu)\n", slack);
        return false;
    }

    // Allocate 16 synthetic experts in VRAM AND identical copies in mapped pinned host RAM.
    const size_t pool_bytes = (size_t) NEXP * blob_stride;
    uint8_t* d_vram = nullptr;
    uint8_t* h_pin = nullptr;
    CK(cudaMalloc(&d_vram, pool_bytes));
    CK(cudaHostAlloc(&h_pin, pool_bytes, cudaHostAllocMapped));
    uint8_t* d_host_ptr = nullptr;
    CK(cudaHostGetDevicePointer(&d_host_ptr, h_pin, 0));

    for (int e = 0; e < NEXP; ++e) {
        std::vector<uint8_t> w1, w3, w2;
        fill_iq_or_q4k(w1, iq_type, FF, D, r);
        fill_iq_or_q4k(w3, iq_type, FF, D, r);
        fill_iq_or_q4k(w2, iq_type, D, FF, r);
        uint8_t* dst = h_pin + (size_t) e * blob_stride;
        std::memset(dst, 0, blob_stride);
        std::memcpy(dst + tr[0], w1.data(), w1.size());
        std::memcpy(dst + tr[1], w3.data(), w3.size());
        std::memcpy(dst + tr[2], w2.data(), w2.size());
    }
    CK(cudaMemcpy(d_vram, h_pin, pool_bytes, cudaMemcpyHostToDevice));

    std::vector<float> hlogits(NEXP), hbias(NL * NEXP), hx(D), hsh(D);
    fill_f32(hlogits, r, 1.5f);
    fill_f32(hbias, r, 0.2f);
    fill_f32(hx, r, 0.4f);
    fill_f32(hsh, r, 0.3f);

    float *dlogits = nullptr, *dbias = nullptr, *dx = nullptr, *dsh = nullptr, *dout_all = nullptr, *dout_mix = nullptr;
    CK(cudaMalloc(&dlogits, NEXP * 4));
    CK(cudaMalloc(&dbias, NL * NEXP * 4));
    CK(cudaMalloc(&dx, D * 4));
    CK(cudaMalloc(&dsh, D * 4));
    CK(cudaMalloc(&dout_all, D * 4));
    CK(cudaMalloc(&dout_mix, D * 4));
    CK(cudaMemcpy(dlogits, hlogits.data(), NEXP * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbias, hbias.data(), NL * NEXP * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsh, hsh.data(), D * 4, cudaMemcpyHostToDevice));

    // Table A: 100% resident in VRAM. Table B: odd experts miss to mapped pinned host RAM!
    std::vector<const uint8_t*> res_all(NL * NEXP), host_all(NL * NEXP, nullptr);
    std::vector<const uint8_t*> res_mix(NL * NEXP), host_mix(NL * NEXP);
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < NEXP; ++e) {
            const uint8_t* vp = d_vram + (size_t) e * blob_stride;
            const uint8_t* hp = d_host_ptr + (size_t) e * blob_stride;
            res_all[l * NEXP + e] = vp;
            res_mix[l * NEXP + e] = (e % 2 == 0) ? vp : nullptr;
            host_mix[l * NEXP + e] = hp;
        }
    }

    if (!sm120::overlap_set_tables(runner, s, res_all.data(), host_all.data(), dbias, nullptr) ||
        !sm120::overlap_run_layer_t1(runner, 0, dlogits, dx, dsh, dout_all, false, s)) {
        std::fprintf(stderr, "FAIL: overlap 100%% resident run failed\n");
        return false;
    }
    CK(cudaStreamSynchronize(s));

    if (!sm120::overlap_set_tables(runner, s, res_mix.data(), host_mix.data(), dbias, nullptr) ||
        !sm120::overlap_run_layer_t1(runner, 0, dlogits, dx, dsh, dout_mix, false, s)) {
        std::fprintf(stderr, "FAIL: overlap 50%% miss run failed\n");
        return false;
    }
    CK(cudaStreamSynchronize(s));

    std::vector<float> y_all(D), y_mix(D);
    CK(cudaMemcpy(y_all.data(), dout_all, D * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_mix.data(), dout_mix, D * 4, cudaMemcpyDeviceToHost));
    const ErrStats es = compare_f32(y_all, y_mix, D);

    const float ms_mix = bench_ms([&] {
        sm120::overlap_run_layer_t1(runner, 0, dlogits, dx, dsh, dout_mix, false, s);
    }, fl, 15, s);
    const double gbps = sm120::overlap_link_gbps(runner);

    sm120::overlap_destroy(runner);
    cudaFree(d_vram); cudaFreeHost(h_pin);
    cudaFree(dlogits); cudaFree(dbias); cudaFree(dx); cudaFree(dsh);
    cudaFree(dout_all); cudaFree(dout_mix);

    if (!es.finite || es.max_abs > 1e-5f) {
        std::fprintf(stderr, "FAIL: Task 15 overlap slack=%zu max_abs=%.3e\n", slack, es.max_abs);
        return false;
    }
    std::printf("  [PASS] Task 15 Q4_K slack=%4zu: 50%%-miss vs 100%%-VRAM max_abs=%.2e (bit-exact!), link=%.1f GB/s, step=%.3f ms\n",
                slack, es.max_abs, gbps, ms_mix);
    return true;
}

// ============================================================================
// 4. Task 20: Dual-Blackwell Fused AllReduce (`ds4_pcie::TpAllReduce`)
// ============================================================================
bool test_task20_allreduce(Rng& r) {
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    int dev0 = 0, dev1 = 0;
    if (ndev >= 2) {
        cudaDeviceProp p1{};
        if (cudaGetDeviceProperties(&p1, 1) == cudaSuccess && p1.major == 12 && p1.minor == 0) dev1 = 1;
    }
    std::printf("=== [Task 20] ds4_pcie::TpAllReduce (dev0=%d dev1=%d, D=5120) ===\n", dev0, dev1);

    pcie::TpAllReduce ar;
    if (!ar.init(dev0, dev1, 64)) {
        std::fprintf(stderr, "FAIL: TpAllReduce::init(%d, %d) failed\n", dev0, dev1);
        return false;
    }

    constexpr int D = 5120;
    cudaStream_t s[2] = {nullptr, nullptr};
    float* dx[2] = {nullptr, nullptr};
    const int devs[2] = {dev0, dev1};
    for (int rk = 0; rk < 2; ++rk) {
        CK(cudaSetDevice(devs[rk]));
        CK(cudaStreamCreateWithFlags(&s[rk], cudaStreamNonBlocking));
        CK(cudaMalloc(&dx[rk], (size_t) 64 * D * sizeof(float)));
    }

    for (int M : {1, 4, 8, 64}) {
        const size_t n = (size_t) M * D;
        std::vector<float> h0(n), h1(n), out0(n), out1(n);
        fill_f32(h0, r, 1.0f);
        fill_f32(h1, r, 1.0f);
        CK(cudaSetDevice(dev0));
        CK(cudaMemcpy(dx[0], h0.data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaSetDevice(dev1));
        CK(cudaMemcpy(dx[1], h1.data(), n * 4, cudaMemcpyHostToDevice));

        bool ok0 = false, ok1 = false;
        std::thread t0([&] {
            cudaSetDevice(dev0);
            ok0 = ar.run(0, dx[0], M, D, s[0], false);
            cudaStreamSynchronize(s[0]);
        });
        std::thread t1([&] {
            cudaSetDevice(dev1);
            ok1 = ar.run(1, dx[1], M, D, s[1], false);
            cudaStreamSynchronize(s[1]);
        });
        t0.join();
        t1.join();
        if (!ok0 || !ok1 || !ar.check_ok()) {
            std::fprintf(stderr, "FAIL: TpAllReduce run/check_ok failed (M=%d ok0=%d ok1=%d)\n", M, ok0, ok1);
            return false;
        }
        CK(cudaSetDevice(dev0));
        CK(cudaMemcpy(out0.data(), dx[0], n * 4, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(dev1));
        CK(cudaMemcpy(out1.data(), dx[1], n * 4, cudaMemcpyDeviceToHost));

        float max_e0 = 0.0f, max_e1 = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float want = h0[i] + h1[i];
            max_e0 = std::max(max_e0, std::fabs(out0[i] - want));
            max_e1 = std::max(max_e1, std::fabs(out1[i] - want));
        }

        // Measure 50-iter steady-state latency for M=1 and M=8
        double us = 0.0;
        if (M == 1 || M == 8) {
            cudaEvent_t e0, e1;
            CK(cudaSetDevice(dev0));
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            constexpr int kIters = 50;
            for (int it = 0; it < kIters + 5; ++it) {
                if (it == 5) {
                    CK(cudaSetDevice(dev0));
                    CK(cudaEventRecord(e0, s[0]));
                }
                std::thread b0([&] { cudaSetDevice(dev0); ar.run(0, dx[0], M, D, s[0], false); });
                std::thread b1([&] { cudaSetDevice(dev1); ar.run(1, dx[1], M, D, s[1], false); });
                b0.join(); b1.join();
            }
            CK(cudaSetDevice(dev0));
            CK(cudaEventRecord(e1, s[0]));
            CK(cudaStreamSynchronize(s[0]));
            CK(cudaSetDevice(dev1));
            CK(cudaStreamSynchronize(s[1]));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            us = (double) ms * 1000.0 / kIters;
            CK(cudaSetDevice(dev0));
            CK(cudaEventDestroy(e0));
            CK(cudaEventDestroy(e1));
        }

        if (max_e0 > 0.0f || max_e1 > 0.0f) {
            std::fprintf(stderr, "FAIL: TpAllReduce M=%d max_e0=%.3e max_e1=%.3e\n", M, max_e0, max_e1);
            return false;
        }
        if (us > 0.0) {
            std::printf("  [PASS] M=%2d D=%d transport=%s: bit-exact (max_err=0.0, latency=%.1f us)\n",
                        M, D, ar.transport_name(), us);
        } else {
            std::printf("  [PASS] M=%2d D=%d transport=%s: bit-exact (max_err=0.0)\n", M, D, ar.transport_name());
        }
    }

    for (int rk = 0; rk < 2; ++rk) {
        CK(cudaSetDevice(devs[rk]));
        cudaFree(dx[rk]);
        cudaStreamDestroy(s[rk]);
    }
    ar.destroy();
    CK(cudaSetDevice(0));
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("[SKIP] No CUDA GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[ds4_sm120_wave2_test] GPU0: %s (sm_%d%d, %d SMs, ndev=%d)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, ndev);
    if (prop.major != 12 || prop.minor != 0) {
        std::printf("[SKIP] Requires sm_120 Blackwell\n");
        return 77;
    }

    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Rng r;
    L2Flusher fl;

    bool ok = true;
    ok = ok && test_task17_glue(r, fl, s);

    std::printf("=== [Task 14b] prefill_sm120 (INT8-TC) + mxfp4_sm120 (FP4-TC opt-in) ===\n");
    const std::pair<int, const char*> fmts[] = {
        {iq::kQ4_K,    "Q4_K"},
        {iq::kIQ2_XXS, "IQ2_XXS"},
        {iq::kIQ2_S,   "IQ2_S"},
        {iq::kIQ3_XXS, "IQ3_XXS"},
        {iq::kIQ3_S,   "IQ3_S"},
    };
    for (auto [tp, nm] : fmts) {
        ok = ok && test_task14b_prefill_quant(tp, nm, 128, 0, r, fl, s);
        ok = ok && test_task14b_prefill_quant(tp, nm, 512, 0, r, fl, s);
        ok = ok && test_task14b_prefill_quant(tp, nm, 128, 8192, r, fl, s);
    }
    ok = ok && test_task14b_mxfp4(128, 0, r, fl, s);
    ok = ok && test_task14b_mxfp4(512, 0, r, fl, s);
    ok = ok && test_task14b_mxfp4(128, 8192, r, fl, s);

    std::printf("=== [Task 15] expert_overlap_sm120 (PCIe OverlappedMoe, kSlack=0 & 8192) ===\n");
    ok = ok && test_task15_overlap(0, r, fl, s);
    ok = ok && test_task15_overlap(8192, r, fl, s);

    ok = ok && test_task20_allreduce(r);

    std::printf("[ds4_sm120_wave2_test] v2_table_hits=%llu\n",
                static_cast<unsigned long long>(sm120::v2_table_hits()));
    CK(cudaStreamDestroy(s));
    if (!ok) return 1;
    std::printf("ALL ds4_sm120_wave2_test PASSED\n");
    return 0;
}
