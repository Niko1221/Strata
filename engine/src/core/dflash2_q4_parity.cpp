// src/core/dflash2_q4_parity.cpp - the drafter's Q4_0 GEMM (kernels/dflash2.hpp df2_gemm with Df2Mat::q4, after df2_q4_tile) against a CPU reference.
//
//     dflash2_q4_parity
//
// Random float matrices are quantized to ggml Q4_0 blocks on the CPU (the reference of tools/dflash2_pack.py quant_q4_0), tiled on the device, and multiplied by
// random planar-int8 activations (df2_quant_rows).  The reference reads the same blocks and the same activation codes back and sums per block in integers,
// so the only difference to the kernel is the float order of the sum over blocks.  Shapes: the drafter's (n_in 2560, 4096, 7680, 12800), one, two and three
// matrices to a launch, 1..8 columns.  Exit 0 when every output is within 2e-5 of the largest value (relative), 1 otherwise.
#include "strata/kernels/dflash2.hpp"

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

uint16_t f2h(float f) {   // IEEE half, round to nearest even (the d of a block is stored this way)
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

// ggml quantize_row_q4_0_ref: 18 bytes a block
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
            const int q0 = std::min(15, (int) (x[b * 32 + i] * id + 8.5f)), q1 = std::min(15, (int) (x[b * 32 + 16 + i] * id + 8.5f));
            out[b * 18 + 2 + i] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

#if defined(STRATA_USE_HIP)
// Queue two independent heads before waiting. A partial selection or a merge
// must never consume the other request's scratch, scores or vocabulary.
struct DraftHead {
    static constexpr int rows = 7;
    static constexpr int k = strata::kernels::kDf2TopK;
    int n;
    bool mapped;
    std::vector<float> logits;
    std::vector<int32_t> ids;
    cudaStream_t stream = nullptr;
    float *in = nullptr, *scores = nullptr;
    int32_t *map = nullptr, *tokens = nullptr;
    uint32_t* scratch = nullptr;

    DraftHead(int size, bool use_map) : n(size), mapped(use_map), logits(rows * n), ids(n) {}
    DraftHead(const DraftHead&) = delete;
    DraftHead& operator=(const DraftHead&) = delete;
    ~DraftHead() {
        if (stream) cudaStreamDestroy(stream);
        cudaFree(in); cudaFree(scores); cudaFree(map); cudaFree(tokens); cudaFree(scratch);
    }

    bool init() {
        std::mt19937 rng(n);
        for (auto& v : logits) v = float(rng() % 32768) / 512.f;
        for (int i = 0; i < n; ++i) ids[i] = n - 1 - i;  // ties use column order, before mapping
        // A tie crossing partitions and winners from a single partition.
        logits[n-1] = logits[5] = 110.f;
        for (int j = 0; j < k; ++j) logits[n + 19 * j] = 100.f - float(j);
        // Force all 16 winners to come from one thread at the maximum
        // partition size. The thread must rescan after each selection.
        if (n == 4096 * strata::kernels::kDf2TopBlocks)
            for (int j = 0; j < k; ++j) logits[2*n + 255 + 256*j] = 128.f - float(j);
        // Equal negative scores test both the tie break and padded lanes.
        std::fill_n(logits.data() + 3*n, n, -3.f);
        constexpr size_t words = rows * strata::kernels::kDf2TopBlocks * k * 2;
        return cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
               cudaMalloc((void**)&in, logits.size() * sizeof(float)) == cudaSuccess &&
               cudaMalloc((void**)&scores, rows * k * sizeof(float)) == cudaSuccess &&
               cudaMalloc((void**)&map, n * sizeof(int32_t)) == cudaSuccess &&
               cudaMalloc((void**)&tokens, rows * k * sizeof(int32_t)) == cudaSuccess &&
               cudaMalloc((void**)&scratch, words * sizeof(uint32_t)) == cudaSuccess &&
               cudaMemcpy(in, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(map, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    bool change_input() {
        // Reuse the same device buffers with a different set of winners.
        // Leave the previous scratch and outputs intact.
        for (int r = 0; r < rows; ++r)
            std::reverse(logits.begin() + r*n, logits.begin() + (r+1)*n);
        return cudaMemcpy(in, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    void launch() {
        strata::kernels::df2_topk(in, n, mapped ? map : nullptr, rows, scratch, scores, tokens, stream);
    }

    bool check() {
        float values[rows * k];
        int32_t out[rows * k];
        if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(values, scores, sizeof(values), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(out, tokens, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        std::vector<int> order(n);
        for (int r = 0; r < rows; ++r) {
            const float* l = logits.data() + r * n;
            for (int i = 0; i < n; ++i) order[i] = i;
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
                return l[a] > l[b] || (l[a] == l[b] && a < b);
            });
            for (int j = 0; j < k; ++j) {
                const int i = order[j], expected = mapped ? ids[i] : i;
                if (out[r*k+j] != expected || values[r*k+j] != l[i]) {
                    std::fprintf(stderr, "df2_topk n=%d row=%d j=%d expected %d:%g got %d:%g\n",
                                 n, r, j, expected, l[i], out[r*k+j], values[r*k+j]);
                    return false;
                }
            }
        }
        std::printf("df2_topk: %d score/ID pairs match CPU, vocab=%d\n", rows*k, n);
        return true;
    }
};
#endif

struct Case { int n_in; std::vector<int> n_out; };

}  // namespace

int main() {
#if defined(STRATA_USE_HIP)
    {
        DraftHead subset(58963, true), full(248320, false);
        if (!subset.init() || !full.init()) {
            std::fprintf(stderr, "df2_topk test setup failed\n");
            return 1;
        }
        for (int pass = 0; pass < 2; ++pass) {
            if (pass && (!subset.change_input() || !full.change_input())) return 1;
            subset.launch();
            full.launch();
            const bool ok = subset.check();
            if (!full.check() || !ok) return 1;
        }
        DraftHead limit(4096 * strata::kernels::kDf2TopBlocks, false);
        if (!limit.init()) return 1;
        limit.launch();
        if (!limit.check()) return 1;
    }
#endif
    std::mt19937 rng(20261031);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    const Case cases[] = {{2560, {64}}, {2560, {64, 32}}, {2560, {4096, 1024, 1024}}, {4096, {2560}}, {7680, {2560}}, {12800, {2560}}, {2560, {7680, 7680}}, {2560, {16}}};
    int bad = 0, total = 0;
    for (const Case& cs : cases) {
        const int n_in = cs.n_in, nb = n_in / 32, nm = (int) cs.n_out.size();
        std::vector<std::vector<uint8_t>> blocks(nm);
        std::vector<uint8_t*> dev_w(nm);
        std::vector<float*> dev_y(nm);
        for (int m = 0; m < nm; ++m) {
            const int n_out = cs.n_out[m];
            std::vector<float> w((size_t) n_out * n_in);
            for (float& v : w) v = nd(rng);
            blocks[m].resize((size_t) n_out * nb * 18);
            for (int r = 0; r < n_out; ++r) quant_q4_0(&w[(size_t) r * n_in], n_in, &blocks[m][(size_t) r * nb * 18]);
            uint8_t* tmp;
            cudaMalloc((void**) &tmp, blocks[m].size());
            cudaMemcpy(tmp, blocks[m].data(), blocks[m].size(), cudaMemcpyHostToDevice);
            cudaMalloc((void**) &dev_w[m], blocks[m].size());
            strata::kernels::df2_q4_tile(tmp, dev_w[m], dev_w[m] + (size_t) n_out * n_in / 2, n_in, (int64_t) n_out * nb, nullptr);
            cudaDeviceSynchronize();
            cudaFree(tmp);
            cudaMalloc((void**) &dev_y[m], (size_t) 8 * n_out * 4);
        }
        std::vector<float> x((size_t) 8 * n_in);
        for (float& v : x) v = nd(rng) * 4.0f;
        float* dx;
        int8_t* dxq;
        float* dxd;
        cudaMalloc((void**) &dx, x.size() * 4);
        cudaMalloc((void**) &dxq, (size_t) 8 * n_in + 4096);
        cudaMalloc((void**) &dxd, (size_t) 8 * nb * 4 + 64);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        strata::kernels::df2_quant_rows(dx, n_in, 8, dxq, dxd, nullptr);
        cudaDeviceSynchronize();
        std::vector<int8_t> xq((size_t) 8 * n_in);
        std::vector<float> xd((size_t) 8 * nb);
        cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(xd.data(), dxd, xd.size() * 4, cudaMemcpyDeviceToHost);
        for (int ncols : {1, 2, 3, 5, 8}) {
            strata::kernels::Df2Mat mats[3];
            for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y[m], cs.n_out[m], true};
            strata::kernels::df2_gemm(mats, nm, dxq, dxd, n_in, ncols, nullptr);
            cudaDeviceSynchronize();
            double worst = 0, big = 0;
            for (int m = 0; m < nm; ++m) {
                const int n_out = cs.n_out[m];
                std::vector<float> y((size_t) 8 * n_out);
                cudaMemcpy(y.data(), dev_y[m], y.size() * 4, cudaMemcpyDeviceToHost);
                for (int c = 0; c < ncols; ++c)
                    for (int r = 0; r < n_out; ++r) {
                        double ref = 0;
                        for (int b = 0; b < nb; ++b) {
                            const uint8_t* blk = &blocks[m][((size_t) r * nb + b) * 18];
                            const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                            long isum = 0;
                            for (int i = 0; i < 16; ++i) {
                                isum += (long) ((blk[2 + i] & 15) - 8) * xq[(size_t) c * n_in + b * 32 + i];
                                isum += (long) ((blk[2 + i] >> 4) - 8) * xq[(size_t) c * n_in + b * 32 + 16 + i];
                            }
                            ref += (double) h2f(dh) * (double) xd[(size_t) c * nb + b] * (double) isum;
                        }
                        const double got = y[(size_t) c * n_out + r];
                        worst = std::max(worst, std::fabs(got - ref));
                        big = std::max(big, std::fabs(ref));
                    }
            }
            const bool ok = worst <= 2e-5 * std::max(big, 1e-9);
            ++total;
            if (!ok) ++bad;
            std::printf("n_in %5d mats %d rows %5d cols %d: max |kernel - cpu| %.3g of %.3g (%.2g)  %s\n", n_in, nm, cs.n_out[0], ncols, worst, big, worst / std::max(big, 1e-9), ok ? "ok" : "MISMATCH");
        }
        // prefer_tc parity: ncols <= 8 (gemm_tc_kernel) must match the CPU reference and be bitwise identical to ncols > 8 (gemm_batch_tc_kernel),
        // including multi-subtile (17) and multi-CTA-Y (72, repeating columns 0..7 at 64..71) launches.
        {
            constexpr int kBig = 72;
            std::vector<int8_t> xq_big((size_t) kBig * n_in, 0);
            std::vector<float> xd_big((size_t) kBig * nb, 0.0f);
            for (int c = 0; c < kBig; ++c) {
                std::memcpy(&xq_big[(size_t) c * n_in], &xq[(size_t) (c % 8) * n_in], (size_t) n_in);
                std::memcpy(&xd_big[(size_t) c * nb], &xd[(size_t) (c % 8) * nb], (size_t) nb * sizeof(float));
            }
            int8_t* dxq_big = nullptr;
            float* dxd_big = nullptr;
            std::vector<float*> dev_y_big(nm, nullptr);
            cudaMalloc((void**) &dxq_big, (size_t) kBig * n_in + 4096);
            cudaMalloc((void**) &dxd_big, (size_t) kBig * nb * 4 + 64);
            cudaMemcpy(dxq_big, xq_big.data(), xq_big.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dxd_big, xd_big.data(), xd_big.size() * 4, cudaMemcpyHostToDevice);
            for (int m = 0; m < nm; ++m) cudaMalloc((void**) &dev_y_big[m], (size_t) kBig * cs.n_out[m] * 4);

            std::vector<std::vector<float>> ref_tc(nm);
            for (int ncols : {72, 17, 1, 2, 3, 5, 8}) {
                for (int m = 0; m < nm; ++m) cudaMemset(dev_y_big[m], 0, (size_t) ncols * cs.n_out[m] * 4);
                strata::kernels::Df2Mat mats[3];
                for (int m = 0; m < nm; ++m) mats[m] = strata::kernels::Df2Mat{dev_w[m], dev_y_big[m], cs.n_out[m], true};
                strata::kernels::df2_gemm(mats, nm, dxq_big, dxd_big, n_in, ncols, nullptr, /*prefer_tc=*/true);
                cudaDeviceSynchronize();
                if (ncols == 72) {
                    bool bit_ok = true;
                    double worst = 0, big = 0;
                    for (int m = 0; m < nm; ++m) {
                        const int n_out = cs.n_out[m];
                        std::vector<float> y((size_t) ncols * n_out);
                        cudaMemcpy(y.data(), dev_y_big[m], y.size() * 4, cudaMemcpyDeviceToHost);
                        ref_tc[m].assign(y.begin(), y.begin() + (ptrdiff_t) 8 * n_out);
                        // every repeated 8-column tile (including blockIdx.y == 1 at 64..71) must be bitwise equal to columns 0..7
                        for (int c0 = 8; c0 < ncols; c0 += 8)
                            if (std::memcmp(y.data(), y.data() + (size_t) c0 * n_out, (size_t) 8 * n_out * 4) != 0) bit_ok = false;
                        for (int c = 0; c < 8; ++c)
                            for (int r = 0; r < n_out; ++r) {
                                double ref = 0;
                                for (int b = 0; b < nb; ++b) {
                                    const uint8_t* blk = &blocks[m][((size_t) r * nb + b) * 18];
                                    const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                                    long isum = 0;
                                    for (int i = 0; i < 16; ++i) {
                                        isum += (long) ((blk[2 + i] & 15) - 8) * xq[(size_t) c * n_in + b * 32 + i];
                                        isum += (long) ((blk[2 + i] >> 4) - 8) * xq[(size_t) c * n_in + b * 32 + 16 + i];
                                    }
                                    ref += (double) h2f(dh) * (double) xd[(size_t) c * nb + b] * (double) isum;
                                }
                                const double got = ref_tc[m][(size_t) c * n_out + r];
                                worst = std::max(worst, std::fabs(got - ref));
                                big = std::max(big, std::fabs(ref));
                            }
                    }
                    const bool ok = bit_ok && worst <= 2e-5 * std::max(big, 1e-9);
                    ++total;
                    if (!ok) ++bad;
                    std::printf("n_in %5d mats %d rows %5d cols %2d (tc): max |kernel - cpu| %.3g of %.3g (%.2g) bit_tiles=%s  %s\n",
                                n_in, nm, cs.n_out[0], ncols, worst, big, worst / std::max(big, 1e-9), bit_ok ? "ok" : "MISMATCH", ok ? "ok" : "MISMATCH");
                } else {
                    bool bit_ok = true;
                    for (int m = 0; m < nm; ++m) {
                        const int n_out = cs.n_out[m];
                        std::vector<float> y((size_t) ncols * n_out);
                        cudaMemcpy(y.data(), dev_y_big[m], y.size() * 4, cudaMemcpyDeviceToHost);
                        for (int c = 0; c < ncols; ++c)
                            if (std::memcmp(&y[(size_t) c * n_out], &ref_tc[m][(size_t) (c % 8) * n_out], (size_t) n_out * 4) != 0) bit_ok = false;
                    }
                    ++total;
                    if (!bit_ok) ++bad;
                    std::printf("n_in %5d mats %d rows %5d cols %2d (tc): bitwise == cols 72  %s\n",
                                n_in, nm, cs.n_out[0], ncols, bit_ok ? "ok" : "MISMATCH");
                }
            }
            for (int m = 0; m < nm; ++m) cudaFree(dev_y_big[m]);
            cudaFree(dxq_big); cudaFree(dxd_big);
        }
        for (int m = 0; m < nm; ++m) { cudaFree(dev_w[m]); cudaFree(dev_y[m]); }
        cudaFree(dx); cudaFree(dxq); cudaFree(dxd);
    }
    std::printf("%s: %d of %d cases match the CPU reference\n", bad == 0 ? "PASS" : "FAIL", total - bad, total);
    return bad == 0 ? 0 : 1;
}
