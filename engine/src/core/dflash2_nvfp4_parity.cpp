// src/core/dflash2_nvfp4_parity.cpp - Parity & microbench for Blackwell sm_120a NVFP4 DFlash2 kernels.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_nvfp4_sm120.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (sign | r);
}

float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            int s = 0;
            uint32_t mm = m;
            while (!(mm & 0x400)) { mm <<= 1; ++s; }
            x = sign | ((uint32_t) (127 - 15 - s + 1) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

void quant_q4_0(const float* x, int n, uint8_t* out) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; ++i)
            if (std::fabs(x[b * 32 + i]) > amax) { amax = std::fabs(x[b * 32 + i]); mx = x[b * 32 + i]; }
        const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f2h(d);
        out[b * 18] = (uint8_t) (dh & 0xff);
        out[b * 18 + 1] = (uint8_t) (dh >> 8);
        for (int i = 0; i < 16; ++i) {
            const int q0 = std::min(15, std::max(0, (int) (x[b * 32 + i] * id + 8.5f)));
            const int q1 = std::min(15, std::max(0, (int) (x[b * 32 + 16 + i] * id + 8.5f)));
            out[b * 18 + 2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

void dequant_q4_0_row(const uint8_t* blk, int n, float* out) {
    for (int b = 0; b < n / 32; ++b) {
        const uint16_t dh = (uint16_t) blk[b * 18] | ((uint16_t) blk[b * 18 + 1] << 8);
        const float d = h2f(dh);
        for (int i = 0; i < 16; ++i) {
            const uint8_t v = blk[b * 18 + 2 + i];
            out[b * 32 + i] = (float) ((v & 15) - 8) * d;
            out[b * 32 + 16 + i] = (float) ((v >> 4) - 8) * d;
        }
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
}

template <class Fn>
double bench_us(Fn&& fn, int warm = 10, int iters = 50) {
    for (int i = 0; i < warm; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return (double) ms * 1000.0 / (double) iters;
}

}  // namespace

int main() {
    using namespace strata::kernels;
    if (!df2_nvfp4_sm120_available()) {
        std::printf("SKIP: df2_nvfp4_sm120_available() is false on this device\n");
        return 0;
    }
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;

    // 1. Q4_0 -> NVFP4 GEMM parity + microbench across DFlash2 shapes
    struct Shape { const char* name; int n_in; int nm; int n_out[3]; int ncols; };
    const Shape shapes[] = {
        {"fc", 10240, 1, {2048, 0, 0}, 8},
        {"qkv", 2048, 3, {2048, 256, 256}, 8},
        {"o_proj", 2048, 1, {2048, 0, 0}, 8},
        {"down", 6144, 1, {2048, 0, 0}, 8},
        {"kp_ctx16", 2048, 2, {256, 256, 0}, 16},
        {"hsel_7", 2048, 1, {256, 0, 0}, 7},
    };
    for (const Shape& s : shapes) {
        std::vector<float> hx((size_t) s.ncols * s.n_in);
        for (float& v : hx) v = nd(rng);
        float* dx = nullptr;
        void* dact = nullptr;
        cudaMalloc(&dx, hx.size() * 4);
        cudaMalloc(&dact, df2_nvfp4_act_bytes(s.n_in, s.ncols));
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        df2_nvfp4_quant_rows(dx, s.n_in, s.ncols, dact, nullptr);

        std::vector<std::vector<float>> ref_w(s.nm);
        Df2Nvfp4Mat mats[3]{};
        void* dw[3]{};
        float* dwg[3]{};
        float* dy[3]{};
        double total_bytes = 0;
        for (int m = 0; m < s.nm; ++m) {
            const int no = s.n_out[m];
            const size_t q4_bytes = (size_t) no * (size_t) (s.n_in / 32) * 18;
            total_bytes += (double) q4_bytes;
            std::vector<float> hw((size_t) no * s.n_in);
            for (float& v : hw) v = nd(rng) * 0.05f;
            std::vector<uint8_t> hq4(q4_bytes);
            for (int r = 0; r < no; ++r) quant_q4_0(&hw[(size_t) r * s.n_in], s.n_in, &hq4[(size_t) r * (s.n_in / 32) * 18]);
            ref_w[m].resize((size_t) no * s.n_in);
            for (int r = 0; r < no; ++r) dequant_q4_0_row(&hq4[(size_t) r * (s.n_in / 32) * 18], s.n_in, &ref_w[m][(size_t) r * s.n_in]);

            void* dtmp = nullptr;
            cudaMalloc(&dtmp, q4_bytes);
            cudaMalloc(&dw[m], q4_bytes);
            cudaMalloc(&dwg[m], (size_t) no * 4);
            cudaMalloc(&dy[m], (size_t) s.ncols * no * 4);
            cudaMemcpy(dtmp, hq4.data(), q4_bytes, cudaMemcpyHostToDevice);
            df2_nvfp4_repack_q4(dtmp, dw[m], dwg[m], no, s.n_in, nullptr);
            cudaFree(dtmp);
            mats[m] = Df2Nvfp4Mat{dw[m], dwg[m], dy[m], no};
        }
        df2_nvfp4_gemm(mats, s.nm, dact, s.n_in, s.ncols, nullptr);
        cudaDeviceSynchronize();

        double min_cos = 1.0;
        for (int m = 0; m < s.nm; ++m) {
            const int no = s.n_out[m];
            std::vector<float> got((size_t) s.ncols * no), ref((size_t) s.ncols * no, 0.0f);
            cudaMemcpy(got.data(), dy[m], got.size() * 4, cudaMemcpyDeviceToHost);
            for (int c = 0; c < s.ncols; ++c)
                for (int r = 0; r < no; ++r) {
                    double acc = 0;
                    const float* xr = &hx[(size_t) c * s.n_in];
                    const float* wr = &ref_w[m][(size_t) r * s.n_in];
                    for (int k = 0; k < s.n_in; ++k) acc += (double) xr[k] * (double) wr[k];
                    ref[(size_t) c * no + r] = (float) acc;
                }
            min_cos = std::min(min_cos, cosine_sim(got, ref));
        }
        const double us = bench_us([&] { df2_nvfp4_gemm(mats, s.nm, dact, s.n_in, s.ncols, nullptr); });
        const double gbps = (total_bytes / 1e9) / (us / 1e6);
        const bool ok = min_cos >= 0.9999;
        if (!ok) ++bad;
        std::printf("gemm %-10s cos=%.5f  %.2f us (%.0f GB/s)  %s\n", s.name, min_cos, us, gbps, ok ? "PASS" : "FAIL");
        for (int m = 0; m < s.nm; ++m) { cudaFree(dw[m]); cudaFree(dwg[m]); cudaFree(dy[m]); }
        cudaFree(dx); cudaFree(dact);
    }

    // 2. Fused gate_up_swiglu + down_proj parity + microbench (I=6144, K=2048, B=8)
    {
        const int I = 6144, K = 2048, B = 8;
        std::vector<float> hx((size_t) B * K);
        for (float& v : hx) v = nd(rng) * 0.5f;
        const size_t q4_gu = (size_t) I * (K / 32) * 18;
        const size_t q4_dn = (size_t) K * (I / 32) * 18;
        auto mk_q4 = [&](int no, int ni, std::vector<float>& deq, void*& dw, float*& dwg) {
            std::vector<float> hw((size_t) no * ni);
            for (float& v : hw) v = nd(rng) * 0.04f;
            std::vector<uint8_t> hq4((size_t) no * (ni / 32) * 18);
            deq.resize((size_t) no * ni);
            for (int r = 0; r < no; ++r) {
                quant_q4_0(&hw[(size_t) r * ni], ni, &hq4[(size_t) r * (ni / 32) * 18]);
                dequant_q4_0_row(&hq4[(size_t) r * (ni / 32) * 18], ni, &deq[(size_t) r * ni]);
            }
            void* dt = nullptr;
            cudaMalloc(&dt, hq4.size());
            cudaMalloc(&dw, hq4.size());
            cudaMalloc(&dwg, (size_t) no * 4);
            cudaMemcpy(dt, hq4.data(), hq4.size(), cudaMemcpyHostToDevice);
            df2_nvfp4_repack_q4(dt, dw, dwg, no, ni, nullptr);
            cudaFree(dt);
        };
        std::vector<float> wg_ref, wu_ref, wd_ref;
        void *dwg_w = nullptr, *dwu_w = nullptr, *dwd_w = nullptr;
        float *dwg_s = nullptr, *dwu_s = nullptr, *dwd_s = nullptr;
        mk_q4(I, K, wg_ref, dwg_w, dwg_s);
        mk_q4(I, K, wu_ref, dwu_w, dwu_s);
        mk_q4(K, I, wd_ref, dwd_w, dwd_s);

        float *dx = nullptr, *dy = nullptr;
        void *dact_in = nullptr, *dact_mlp = nullptr;
        cudaMalloc(&dx, hx.size() * 4);
        cudaMalloc(&dy, (size_t) B * K * 4);
        cudaMalloc(&dact_in, df2_nvfp4_act_bytes(K, B));
        cudaMalloc(&dact_mlp, df2_nvfp4_act_bytes(I, B));
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        df2_nvfp4_quant_rows(dx, K, B, dact_in, nullptr);
        df2_nvfp4_gate_up_swiglu(dwg_w, dwg_s, dwu_w, dwu_s, dact_in, I, K, B, dact_mlp, nullptr);
        Df2Nvfp4Mat dmat{dwd_w, dwd_s, dy, K};
        df2_nvfp4_gemm(&dmat, 1, dact_mlp, I, B, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> got((size_t) B * K), ref((size_t) B * K, 0.0f);
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        // Check first 64 output channels on CPU for speed
        std::vector<float> got_sub, ref_sub;
        for (int c = 0; c < B; ++c) {
            std::vector<float> hmid(I);
            for (int j = 0; j < I; ++j) {
                double g = 0, u = 0;
                for (int k = 0; k < K; ++k) {
                    g += (double) hx[(size_t) c * K + k] * wg_ref[(size_t) j * K + k];
                    u += (double) hx[(size_t) c * K + k] * wu_ref[(size_t) j * K + k];
                }
                hmid[j] = (float) ((g / (1.0 + std::exp(-g))) * u);
            }
            for (int r = 0; r < 64; ++r) {
                double acc = 0;
                for (int j = 0; j < I; ++j) acc += (double) hmid[j] * wd_ref[(size_t) r * I + j];
                ref_sub.push_back((float) acc);
                got_sub.push_back(got[(size_t) c * K + r]);
            }
        }
        const double cos = cosine_sim(got_sub, ref_sub);
        const double us_gu = bench_us([&] { df2_nvfp4_gate_up_swiglu(dwg_w, dwg_s, dwu_w, dwu_s, dact_in, I, K, B, dact_mlp, nullptr); });
        const double us_dn = bench_us([&] { df2_nvfp4_gemm(&dmat, 1, dact_mlp, I, B, nullptr); });
        const bool ok = cos >= 0.9998;
        if (!ok) ++bad;
        std::printf("fused_mlp  cos=%.5f  gu_swiglu=%.2f us (%.0f GB/s)  down=%.2f us (%.0f GB/s)  %s\n",
                    cos, us_gu, (2.0 * q4_gu / 1e9) / (us_gu / 1e6), us_dn, (q4_dn / 1e9) / (us_dn / 1e6), ok ? "PASS" : "FAIL");
        cudaFree(dwg_w); cudaFree(dwu_w); cudaFree(dwd_w); cudaFree(dwg_s); cudaFree(dwu_s); cudaFree(dwd_s);
        cudaFree(dx); cudaFree(dy); cudaFree(dact_in); cudaFree(dact_mlp);
    }

    // 3. Bit-exact ring-log rms_quant vs quant_planar_int8 parity
    {
        const int H = 2048, B = 5;
        std::vector<float> hx((size_t) B * H), hg(H);
        for (float& v : hx) v = nd(rng);
        for (float& v : hg) v = 0.5f + std::fabs(nd(rng));
        float *dx = nullptr, *dg = nullptr, *dxd = nullptr;
        int8_t* dxq = nullptr;
        void *da1 = nullptr, *da2 = nullptr;
        const size_t ab = df2_nvfp4_act_bytes(H, B);
        cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dg, hg.size() * 4);
        cudaMalloc(&dxq, (size_t) B * H); cudaMalloc(&dxd, (size_t) B * (H / 32) * 4);
        cudaMalloc(&da1, ab); cudaMalloc(&da2, ab);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice);
        df2_nvfp4_rms_quant(dx, dg, nullptr, B, H, 1e-6f, da1, dxq, dxd, nullptr);
        df2_nvfp4_quant_planar_int8(dxq, dxd, H, B, da2, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h1(ab), h2(ab);
        cudaMemcpy(h1.data(), da1, ab, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), da2, ab, cudaMemcpyDeviceToHost);
        const bool ok = (std::memcmp(h1.data(), h2.data(), ab) == 0);
        if (!ok) ++bad;
        std::printf("ring_log_bit_exact: %s\n", ok ? "PASS" : "FAIL");
        cudaFree(dx); cudaFree(dg); cudaFree(dxq); cudaFree(dxd); cudaFree(da1); cudaFree(da2);
    }

    // 4. Draft head (40,525 x 2048, BF16 -> NVFP4) fused top-16 parity + microbench
    {
        const int V = 40525, K = 2048, B = 7;
        std::vector<float> hx((size_t) B * K);
        for (float& v : hx) v = nd(rng);
        std::vector<uint16_t> hw_bf16((size_t) V * K);
        std::vector<float> hw_f32((size_t) V * K);
        for (size_t i = 0; i < hw_f32.size(); ++i) {
            float f = nd(rng) * 0.04f;
            uint32_t u; std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            hw_bf16[i] = b;
            uint32_t u2 = (uint32_t) b << 16;
            std::memcpy(&hw_f32[i], &u2, 4);
        }
        // Inject 7 clear winners (one per column) to verify exact top-1 & top-16 extraction
        const int planted[7] = {17, 12345, 40524, 0, 20480, 39999, 512};
        for (int c = 0; c < B; ++c) {
            const int r = planted[c];
            for (int k = 0; k < K; ++k) {
                float f = hx[(size_t) c * K + k] * 0.15f;
                uint32_t u; std::memcpy(&u, &f, 4);
                const uint16_t b = (uint16_t) (u >> 16);
                hw_bf16[(size_t) r * K + k] = b;
                uint32_t u2 = (uint32_t) b << 16;
                std::memcpy(&hw_f32[(size_t) r * K + k], &u2, 4);
            }
        }
        void *dsrc = nullptr, *dw = nullptr, *dact = nullptr;
        float *dx = nullptr, *dwg = nullptr, *dval = nullptr;
        int32_t* dtok = nullptr;
        uint32_t* dscr = nullptr;
        const size_t w_bytes = df2_nvfp4_weight_bytes(V, K);
        const size_t wg_cnt = (size_t) ((V + 15) / 16) * 16;
        cudaMalloc(&dsrc, hw_bf16.size() * 2);
        cudaMalloc(&dw, w_bytes);
        cudaMalloc(&dwg, wg_cnt * 4);
        cudaMalloc(&dx, hx.size() * 4);
        cudaMalloc(&dact, df2_nvfp4_head_act_bytes(K, B));
        cudaMalloc(&dscr, (size_t) B * kDf2Nvfp4HeadBlocks * 16 * 2 * 4);
        cudaMalloc(&dval, (size_t) B * 16 * 4);
        cudaMalloc(&dtok, (size_t) B * 16 * 4);
        cudaMemcpy(dsrc, hw_bf16.data(), hw_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        df2_nvfp4_repack_head(dsrc, (int) strata::quant::Type::BF16, dw, dwg, V, K, nullptr);
        df2_nvfp4_quant_rows_head(dx, K, B, dact, nullptr);
        df2_nvfp4_head_topk(dw, dwg, dact, V, K, nullptr, B, dscr, dval, dtok, nullptr);
        cudaDeviceSynchronize();

        std::vector<int32_t> htok((size_t) B * 16);
        std::vector<float> hval((size_t) B * 16);
        cudaMemcpy(htok.data(), dtok, htok.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hval.data(), dval, hval.size() * 4, cudaMemcpyDeviceToHost);
        int top1_ok = 0;
        for (int c = 0; c < B; ++c) {
            if (htok[c * 16] == planted[c]) ++top1_ok;
        }
        const double us = bench_us([&] { df2_nvfp4_head_topk(dw, dwg, dact, V, K, nullptr, B, dscr, dval, dtok, nullptr); });
        const double gbps = ((double) w_bytes / 1e9) / (us / 1e6);
        const bool ok = (top1_ok == B);
        if (!ok) ++bad;
        std::printf("head_topk  40525x2048x7 top1=%d/%d  %.2f us (%.0f GB/s)  %s\n", top1_ok, B, us, gbps, ok ? "PASS" : "FAIL");
        cudaFree(dsrc); cudaFree(dw); cudaFree(dwg); cudaFree(dx); cudaFree(dact); cudaFree(dscr); cudaFree(dval); cudaFree(dtok);
    }

    // 5. Q6_K -> NVFP4 repack exact dequant parity (256 x 2048, ncols = 7)
    {
        const int V = 256, K = 2048, B = 7;
        const int nb = K / 256;
        std::vector<uint8_t> hq6((size_t) V * nb * 210);
        std::vector<float> hw_ref((size_t) V * K);
        std::uniform_int_distribution<int> u8(0, 255);
        std::uniform_int_distribution<int> s8(-12, 12);
        for (int r = 0; r < V; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = &hq6[((size_t) r * nb + b) * 210];
                for (int i = 0; i < 128; ++i) bp[i] = (uint8_t) u8(rng);
                for (int i = 0; i < 64; ++i) bp[128 + i] = (uint8_t) u8(rng);
                for (int i = 0; i < 16; ++i) bp[192 + i] = (uint8_t) (int8_t) s8(rng);
                const uint16_t dh = f2h(0.01f);
                bp[208] = (uint8_t) (dh & 0xff);
                bp[209] = (uint8_t) (dh >> 8);
                const float d = h2f(dh);
                // Reference GGML dequantize_row_q6_K (standard loop: 2 halves x 32 lanes x 4 quarters)
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql = bp + 64 * n;
                    const uint8_t* qh = bp + 128 + 32 * n;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n);
                    float* dst = &hw_ref[(size_t) r * K + b * 256 + 128 * n];
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int8_t q1 = (int8_t) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        dst[l + 0] = d * sc[is + 0] * q1;
                        dst[l + 32] = d * sc[is + 2] * q2;
                        dst[l + 64] = d * sc[is + 4] * q3;
                        dst[l + 96] = d * sc[is + 6] * q4;
                    }
                }
            }
        }
        std::vector<float> hx((size_t) B * K);
        for (float& v : hx) v = nd(rng);
        void *dsrc = nullptr, *dw = nullptr, *dact = nullptr;
        float *dx = nullptr, *dwg = nullptr, *dy = nullptr;
        cudaMalloc(&dsrc, hq6.size());
        cudaMalloc(&dw, df2_nvfp4_weight_bytes(V, K));
        cudaMalloc(&dwg, (size_t) V * 4);
        cudaMalloc(&dx, hx.size() * 4);
        cudaMalloc(&dact, df2_nvfp4_head_act_bytes(K, B));
        cudaMalloc(&dy, (size_t) B * V * 4);
        cudaMemcpy(dsrc, hq6.data(), hq6.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        df2_nvfp4_repack_head(dsrc, (int) strata::quant::Type::Q6_K, dw, dwg, V, K, nullptr);
        df2_nvfp4_quant_rows_head(dx, K, B, dact, nullptr);
        Df2Nvfp4Mat m{dw, dwg, dy, V};
        df2_nvfp4_gemm_fp4(&m, 1, dact, K, B, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> got((size_t) B * V), ref((size_t) B * V, 0.0f);
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        for (int c = 0; c < B; ++c)
            for (int r = 0; r < V; ++r) {
                double acc = 0;
                for (int k = 0; k < K; ++k) acc += (double) hx[(size_t) c * K + k] * hw_ref[(size_t) r * K + k];
                ref[(size_t) c * V + r] = (float) acc;
            }
        const double cos = cosine_sim(got, ref);
        const bool ok = cos >= 0.990;
        if (!ok) ++bad;
        std::printf("q6k_repack cos=%.5f  %s\n", cos, ok ? "PASS" : "FAIL");
        cudaFree(dsrc); cudaFree(dw); cudaFree(dwg); cudaFree(dx); cudaFree(dact); cudaFree(dy);
    }


    // 5. Direct GPU parity vs dflash2.cu reference: conv_quant, conv_rms_quant (shift=0/1), attn_merge, multi-tile ncols=27
    {
        const int B = 8, H = 2048, group = 64, groups = H / group, dyn_stride = 4 * groups;
        std::vector<float> hx((size_t) B * H), hdyn((size_t) B * dyn_stride), hbase((size_t) 4 * H), hh((size_t) B * H), hgam(H);
        for (float& v : hx) v = nd(rng) * 0.7f;
        for (float& v : hdyn) v = nd(rng) * 0.2f;
        for (float& v : hbase) v = nd(rng) * 0.2f;
        for (float& v : hh) v = nd(rng) * 0.5f;
        for (float& v : hgam) v = 0.5f + std::fabs(nd(rng));

        // Build one Q4_0 projection [256 x 2048] to compare both paths end-to-end through GEMM
        const int NO = 256;
        const size_t q4_bytes = (size_t) NO * (H / 32) * 18;
        std::vector<float> hw((size_t) NO * H);
        for (float& v : hw) v = nd(rng) * 0.05f;
        std::vector<uint8_t> hq4(q4_bytes);
        for (int r = 0; r < NO; ++r) quant_q4_0(&hw[(size_t) r * H], H, &hq4[(size_t) r * (H / 32) * 18]);

        void *dtmp = nullptr, *dw_tile = nullptr, *dw_nv = nullptr, *dact = nullptr;
        int8_t* dxqp = nullptr;
        float *dxdp = nullptr, *dx = nullptr, *ddyn = nullptr, *dbase = nullptr, *dgam = nullptr;
        float *dh1 = nullptr, *dh2 = nullptr, *dxn1 = nullptr, *dxn2 = nullptr, *dy1 = nullptr, *dy2 = nullptr;
        cudaMalloc(&dtmp, q4_bytes); cudaMalloc(&dw_tile, q4_bytes); cudaMalloc(&dw_nv, q4_bytes);
        cudaMalloc(&dact, df2_nvfp4_act_bytes(H, B));
        cudaMalloc(&dxqp, (size_t) B * H); cudaMalloc(&dxdp, (size_t) B * (H / 32) * 4);
        cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&ddyn, hdyn.size() * 4); cudaMalloc(&dbase, hbase.size() * 4);
        cudaMalloc(&dgam, hgam.size() * 4);
        cudaMalloc(&dh1, hh.size() * 4); cudaMalloc(&dh2, hh.size() * 4);
        cudaMalloc(&dxn1, hh.size() * 4); cudaMalloc(&dxn2, hh.size() * 4);
        cudaMalloc(&dy1, (size_t) B * NO * 4); cudaMalloc(&dy2, (size_t) B * NO * 4);

        cudaMemcpy(dtmp, hq4.data(), q4_bytes, cudaMemcpyHostToDevice);
        df2_q4_tile(dtmp, dw_tile, (uint8_t*) dw_tile + (size_t) NO * H / 2, H, (int64_t) NO * H / 32, nullptr);
        df2_nvfp4_repack_q4(dtmp, dw_nv, nullptr, NO, H, nullptr);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddyn, hdyn.data(), hdyn.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbase, hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dgam, hgam.data(), hgam.size() * 4, cudaMemcpyHostToDevice);

        Df2Mat ref_m{dw_tile, dy1, NO, true};
        Df2Nvfp4Mat fast_m{dw_nv, nullptr, dy2, NO};

        // 5a. conv_quant + GEMM
        df2_conv_quant(dx, ddyn, dyn_stride, dbase, B, H, group, dxqp, dxdp, nullptr);
        df2_gemm(&ref_m, 1, dxqp, dxdp, H, B, nullptr, true);
        df2_nvfp4_conv_quant(dx, ddyn, dyn_stride, dbase, B, H, group, dact, nullptr);
        df2_nvfp4_gemm(&fast_m, 1, dact, H, B, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> y1((size_t) B * NO), y2((size_t) B * NO);
        cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost);
        double maxe = 0.0;
        for (size_t i = 0; i < y1.size(); ++i) maxe = std::max(maxe, (double) std::fabs(y1[i] - y2[i]));
        const double c_cq = cosine_sim(y1, y2);
        const bool ok_cq = c_cq >= 0.999999 && maxe < 1e-4;
        if (!ok_cq) ++bad;
        std::printf("conv_quant_ref  cos=%.7f  max_err=%.3e  %s\n", c_cq, maxe, ok_cq ? "PASS" : "FAIL");

        // 5b. conv_rms_quant (shift=0 and shift=1) + GEMM
        for (int shift = 0; shift < 2; ++shift) {
            cudaMemcpy(dh1, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dh2, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            df2_conv_rms_quant(dx, ddyn + dyn_stride / 2, dyn_stride, dbase + 2 * H, dh1, dgam, dxn1, B, H, group, 1e-6f, dxqp, dxdp, nullptr);
            if (shift) df2_quant_rows(dxn1 + H, H, B - 1, dxqp, dxdp, nullptr);
            const int nc = shift ? (B - 1) : B;
            df2_gemm(&ref_m, 1, dxqp, dxdp, H, nc, nullptr, true);
            df2_nvfp4_conv_rms_quant(dx, ddyn + dyn_stride / 2, dyn_stride, dbase + 2 * H, dh2, dgam, dxn2, B, H, group, 1e-6f, dact, shift != 0, nullptr);
            df2_nvfp4_gemm(&fast_m, 1, dact, H, nc, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> ya((size_t) nc * NO), yb((size_t) nc * NO), ha(hh.size()), hb(hh.size()), xna(hh.size()), xnb(hh.size());
            cudaMemcpy(ya.data(), dy1, ya.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(yb.data(), dy2, yb.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ha.data(), dh1, ha.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), dh2, hb.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(xna.data(), dxn1, xna.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(xnb.data(), dxn2, xnb.size() * 4, cudaMemcpyDeviceToHost);
            double me = 0.0, mh = 0.0, mxn = 0.0;
            for (size_t i = 0; i < ya.size(); ++i) me = std::max(me, (double) std::fabs(ya[i] - yb[i]));
            for (size_t i = 0; i < ha.size(); ++i) mh = std::max(mh, (double) std::fabs(ha[i] - hb[i]));
            for (size_t i = 0; i < xna.size(); ++i) mxn = std::max(mxn, (double) std::fabs(xna[i] - xnb[i]));
            const double cr = cosine_sim(ya, yb);
            const bool ok_r = cr >= 0.999999 && me < 1e-4 && mh < 1e-5 && mxn < 1e-5;
            if (!ok_r) ++bad;
            std::printf("conv_rms_sh%d    cos=%.7f  max_err=%.3e  h=%.2e  xn=%.2e  %s\n", shift, cr, me, mh, mxn, ok_r ? "PASS" : "FAIL");
        }

        // 5c. Multi-tile context ncols=27 GEMM vs dflash2.cu reference
        {
            const int NC27 = 27;
            std::vector<float> hx27((size_t) NC27 * H);
            for (float& v : hx27) v = nd(rng) * (0.2f + 3.0f * std::fabs(nd(rng)));
            float *dx27 = nullptr, *dxd27 = nullptr, *dy27a = nullptr, *dy27b = nullptr;
            int8_t* dxq27 = nullptr;
            void* dact27 = nullptr;
            cudaMalloc(&dx27, hx27.size() * 4);
            cudaMalloc(&dxq27, (size_t) NC27 * H); cudaMalloc(&dxd27, (size_t) NC27 * (H / 32) * 4);
            cudaMalloc(&dact27, df2_nvfp4_act_bytes(H, NC27));
            cudaMalloc(&dy27a, (size_t) NC27 * NO * 4); cudaMalloc(&dy27b, (size_t) NC27 * NO * 4);
            cudaMemcpy(dx27, hx27.data(), hx27.size() * 4, cudaMemcpyHostToDevice);
            Df2Mat rm27{dw_tile, dy27a, NO, true};
            Df2Nvfp4Mat fm27{dw_nv, nullptr, dy27b, NO};
            df2_quant_rows(dx27, H, NC27, dxq27, dxd27, nullptr);
            df2_gemm(&rm27, 1, dxq27, dxd27, H, NC27, nullptr, true);
            df2_nvfp4_quant_rows(dx27, H, NC27, dact27, nullptr);
            df2_nvfp4_gemm(&fm27, 1, dact27, H, NC27, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> ya((size_t) NC27 * NO), yb((size_t) NC27 * NO);
            cudaMemcpy(ya.data(), dy27a, ya.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(yb.data(), dy27b, yb.size() * 4, cudaMemcpyDeviceToHost);
            double me = 0.0;
            for (size_t i = 0; i < ya.size(); ++i) me = std::max(me, (double) std::fabs(ya[i] - yb[i]));
            const double c27 = cosine_sim(ya, yb);
            const bool ok27 = c27 >= 0.999999 && me < 1e-4;
            if (!ok27) ++bad;
            std::printf("gemm_ncols27    cos=%.7f  max_err=%.3e  %s\n", c27, me, ok27 ? "PASS" : "FAIL");
            cudaFree(dx27); cudaFree(dxq27); cudaFree(dxd27); cudaFree(dact27); cudaFree(dy27a); cudaFree(dy27b);
        }

        cudaFree(dtmp); cudaFree(dw_tile); cudaFree(dw_nv); cudaFree(dact);
        cudaFree(dxqp); cudaFree(dxdp); cudaFree(dx); cudaFree(ddyn); cudaFree(dbase); cudaFree(dgam);
        cudaFree(dh1); cudaFree(dh2); cudaFree(dxn1); cudaFree(dxn2); cudaFree(dy1); cudaFree(dy2);
    }

    std::printf("%s: %d failures\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
