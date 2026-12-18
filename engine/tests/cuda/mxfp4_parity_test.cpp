// tests/cuda/mxfp4_parity_test.cpp - MXFP4 (ggml type 39) in iq_kernels against the CPU reference:
// dequantize_row_mxfp4 (ggml-base) for the weights and the device's own q8_1 quantization for the
// activations.  Synthetic blocks, no model.  Exit 0 pass, 1 fail, 77 no CUDA device.
//
// The dot y[c][r] = W[r] . x[c] is checked for ncols 1, 3 and 8 (the per-entry and the decode-once
// kernels of iq_mmvq), and iq_dequant_f32 against dequantize_row_mxfp4 value by value (every E8M0
// exponent byte 0..255).  The MXFP4 path is plain software (integer nibble extraction, one float
// multiply per 32 values), so the same code runs on every architecture: run it on each card and
// compare the printed numbers (this PC: RTX 3080 sm_86, RTX 5060 Ti sm_120).
//
// Not registered in CMake yet: compile it by hand against a CUDA build, with the flags of
// tests/cuda/native_expert_down_ref_test.cpp plus -I<ggml>/src for ggml-quants.h, linking
// strata_kernels, ggml-base and the CUDA runtime.
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"
#include "ggml-quants.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int kType = 39;       // GGML_TYPE_MXFP4
constexpr int64_t kRows = 64;
constexpr int64_t kN = 512;     // 16 MXFP4 blocks = 16 q8_1 blocks per row

// The q8_1 activation's fp16 scale.  In a host build ggml_half2 is a uint32_t: the low half is d, the
// high half the sum term.
float q8_scale(const block_q8_1& b) { return ggml_fp16_to_fp32((ggml_fp16_t) (b.ds & 0xFFFF)); }

// Random MXFP4 rows: every code byte random, the E8M0 exponent in [100, 155] (2^-28 .. 2^27, no
// overflow in the dot).  The dequant check below covers every exponent byte instead.
std::vector<uint8_t> random_rows(std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) kRows * k::iq_row_bytes(kType, kN));
    std::uniform_int_distribution<int> byte(0, 255), exp_range(100, 155);
    const int64_t nb = kN / 32;
    for (int64_t r = 0; r < kRows; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            block_mxfp4& blk = *reinterpret_cast<block_mxfp4*>(w.data() + ((size_t) r * nb + b) * sizeof(block_mxfp4));
            blk.e = (uint8_t) exp_range(rng);
            for (int j = 0; j < 16; ++j) blk.qs[j] = (uint8_t) byte(rng);
        }
    return w;
}

// The reference dot in double: dequantize_row_mxfp4 on the weight row, the q8_1 activation as the
// device quantized it (per 32 values: d * q).
double ref_dot(const uint8_t* row, const block_q8_1* q8) {
    std::vector<float> wf((size_t) kN);
    dequantize_row_mxfp4(reinterpret_cast<const block_mxfp4*>(row), wf.data(), kN);
    double s = 0.0;
    for (int64_t i = 0; i < kN; i += 32) {
        const double d8 = (double) q8_scale(q8[i / 32]);
        for (int j = 0; j < 32; ++j) s += (double) wf[i + j] * (double) q8[i / 32].qs[j] * d8;
    }
    return s;
}

void check_dots(const std::vector<uint8_t>& h_w, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(kType, kN);
    for (int ncols : {1, 3, 8}) {
        std::uniform_real_distribution<float> f(-1.0f, 1.0f);
        std::vector<float> h_x((size_t) ncols * kN);
        for (float& v : h_x) v = f(rng);
        std::vector<block_q8_1> h_q((size_t) ncols * (kN / 32));
        std::vector<float> h_y((size_t) ncols * kRows);

        uint8_t* d_w = nullptr;
        float* d_x = nullptr;
        void* d_q = nullptr;
        float* d_y = nullptr;
        ck(cudaMalloc(&d_w, h_w.size()), "cudaMalloc w");
        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "cudaMalloc x");
        ck(cudaMalloc(&d_q, h_q.size() * sizeof(block_q8_1)), "cudaMalloc q");
        ck(cudaMalloc(&d_y, h_y.size() * sizeof(float)), "cudaMalloc y");
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "upload w");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "upload x");
        k::quantize_q8_1_rows(d_x, ncols, kN, d_q, nullptr);
        k::iq_mmvq(kType, d_w, d_q, d_y, (int) kN, (int) kRows, ncols, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(h_q.data(), d_q, h_q.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost), "read q");
        ck(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "read y");

        double max_abs = 0.0, max_rel = 0.0;
        int bad = 0, n = 0;
        for (int c = 0; c < ncols; ++c)
            for (int64_t r = 0; r < kRows; ++r) {
                const double ref = ref_dot(h_w.data() + (size_t) r * rb, h_q.data() + (size_t) c * (kN / 32));
                const double got = (double) h_y[(size_t) c * kRows + r];
                const double err = std::fabs(got - ref), rel = err / std::max(1e-30, std::fabs(ref));
                max_abs = std::max(max_abs, err);
                max_rel = std::max(max_rel, rel);
                ++n;
                if (err > 1e-6 + 1e-4 * std::fabs(ref)) {
                    if (bad < 5) std::printf("FAIL dot ncols %d col %d row %lld: gpu %.9g ref %.9g\n", ncols, c, (long long) r, got, ref);
                    ++bad;
                }
            }
        std::printf("dot ncols %d: %d comparisons, %d bad, max abs %.3g, max rel %.3g\n", ncols, n, bad, max_abs, max_rel);
        g_fail += bad;
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_q);
        cudaFree(d_y);
    }
}

// iq_dequant_f32 against dequantize_row_mxfp4, bit for bit, over every E8M0 exponent byte.
void check_dequant(std::mt19937& rng) {
    const int64_t n = kRows * kN;   // a multiple of 256, the entry point's superblock
    std::vector<uint8_t> h_src((size_t) (n / 32) * sizeof(block_mxfp4));
    std::uniform_int_distribution<int> byte(0, 255);
    for (int64_t b = 0; b < n / 32; ++b) {
        block_mxfp4& blk = *reinterpret_cast<block_mxfp4*>(h_src.data() + (size_t) b * sizeof(block_mxfp4));
        blk.e = (uint8_t) (b % 256);
        for (int j = 0; j < 16; ++j) blk.qs[j] = (uint8_t) byte(rng);
    }
    std::vector<float> h_ref((size_t) n), h_got((size_t) n);
    dequantize_row_mxfp4(reinterpret_cast<const block_mxfp4*>(h_src.data()), h_ref.data(), n);
    uint8_t* d_src = nullptr;
    float* d_dst = nullptr;
    ck(cudaMalloc(&d_src, h_src.size()), "cudaMalloc src");
    ck(cudaMalloc(&d_dst, (size_t) n * sizeof(float)), "cudaMalloc dst");
    ck(cudaMemcpy(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice), "upload src");
    k::iq_dequant_f32(kType, d_src, n, d_dst, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(h_got.data(), d_dst, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "read dst");
    int bad = 0;
    float max_abs = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        if (std::memcmp(&h_ref[i], &h_got[i], sizeof(float)) != 0) {
            if (bad < 5) std::printf("FAIL dequant %lld: gpu %.9g ref %.9g\n", (long long) i, h_got[i], h_ref[i]);
            ++bad;
        }
        if (std::isfinite(h_ref[i]) && std::isfinite(h_got[i])) max_abs = std::max(max_abs, std::fabs(h_got[i] - h_ref[i]));
    }
    std::printf("dequant: %lld values (every E8M0 byte), %d differ from dequantize_row_mxfp4, max abs %.3g\n", (long long) n, bad, max_abs);
    g_fail += bad;
    cudaFree(d_src);
    cudaFree(d_dst);
}

}  // namespace

int main() {
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
    if (ndev == 0) {
        std::printf("mxfp4_parity: no CUDA device\n");
        return 77;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    std::printf("mxfp4_parity: device %s (sm_%d%d), iq_mmvq_supported(39) %d, row bytes %zu\n", prop.name, prop.major, prop.minor,
                (int) k::iq_mmvq_supported(kType), k::iq_row_bytes(kType, kN));
    if (!k::iq_mmvq_supported(kType) || k::iq_row_bytes(kType, kN) != (size_t) (kN / 32) * sizeof(block_mxfp4)) {
        std::printf("FAIL: MXFP4 is not in iq_mmvq / iq_row_bytes\n");
        return 1;
    }
    std::mt19937 rng(1234);
    const std::vector<uint8_t> h_w = random_rows(rng);
    check_dots(h_w, rng);
    check_dequant(rng);
    std::printf("mxfp4_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
