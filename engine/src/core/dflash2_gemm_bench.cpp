// src/core/dflash2_gemm_bench.cpp - the drafter's Q8/Q4 GEMM (kernels/dflash2.hpp df2_gemm) on random planar weights: GB/s per shape and column count.
//
//     dflash2_gemm_bench [iters] [q4|q8] [q4lite]
//       q4     : the Q4_0 pack's GEMM (kernels/cuda/dflash2.cu gemm4_*); default is Q8_0 (gemm8_*)
//       q4lite : Qwen4 DFlash2 shapes; default is Flash-Next DFlash2 shapes
//
// Weight sets are cycled through 1 GiB of distinct matrices so the L2 cache cannot hold them (the drafter reads each matrix once per round).
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    int iters = 50;
    bool q4 = false;
    bool q4lite = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "q4") == 0) {
            q4 = true;
        } else if (std::strcmp(argv[i], "q8") == 0) {
            q4 = false;
        } else if (std::strcmp(argv[i], "q4lite") == 0) {
            q4lite = true;
        } else if (int n = std::atoi(argv[i]); n > 0) {
            iters = n;
        }
    }
    const int wnum = q4 ? 18 : 34;   // bytes of a 32-weight block: the Q8 pack's int8 + fp16 scale, the Q4_0 pack's nibbles + fp16 scale
    struct Shape { const char* name; int n_in; int n_out[3]; int mats; };
    static const Shape kFlashNextShapes[] = {
        {"gate+up 2560->7680 x2",      2560,  {7680, 7680, 0},    2},
        {"down 7680->2560",            7680,  {2560, 0, 0},       1},
        {"qkv 2560->(4096,1024,1024)", 2560,  {4096, 1024, 1024}, 3},
        {"o 4096->2560",               4096,  {2560, 0, 0},       1},
        {"fc 12800->2560",             12800, {2560, 0, 0},       1},
        {"kv 2560->1024 x2",           2560,  {1024, 1024, 0},    2},
        {"akp 2560->640",              2560,  {640, 0, 0},        1},
        {"sel 2560->256",              2560,  {256, 0, 0},        1},
    };
    static const Shape kQ4LiteShapes[] = {
        {"gate+up 2048->6144 x2",      2048,  {6144, 6144, 0},    2},
        {"down 6144->2048",            6144,  {2048, 0, 0},       1},
        {"qkv 2048->(2048,256,256)",   2048,  {2048, 256, 256},   3},
        {"o 2048->2048",               2048,  {2048, 0, 0},       1},
        {"fc 10240->2048",             10240, {2048, 0, 0},       1},
        {"kv 2048->256 x2",            2048,  {256, 256, 0},      2},
        {"akp 2048->512",              2048,  {512, 0, 0},        1},
        {"sel 2048->256",              2048,  {256, 0, 0},        1},
    };
    const Shape* shapes = q4lite ? kQ4LiteShapes : kFlashNextShapes;
    const size_t nshapes = q4lite ? (sizeof(kQ4LiteShapes) / sizeof(kQ4LiteShapes[0]))
                                  : (sizeof(kFlashNextShapes) / sizeof(kFlashNextShapes[0]));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (size_t si = 0; si < nshapes; ++si) {
        const Shape& sh = shapes[si];
        size_t wbytes[3] = {0, 0, 0};
        size_t wstride[3] = {0, 0, 0};
        size_t woff[3] = {0, 0, 0};
        size_t yoff[3] = {0, 0, 0};
        size_t per_set = 0;
        size_t set_stride = 0;
        size_t total_out = 0;
        for (int i = 0; i < sh.mats; ++i) {
            wbytes[i] = (size_t) sh.n_out[i] * sh.n_in * wnum / 32;
            wstride[i] = (wbytes[i] + 255u) & ~size_t(255u);
            woff[i] = set_stride;
            yoff[i] = total_out * 8;
            per_set += wbytes[i];
            set_stride += wstride[i];
            total_out += (size_t) sh.n_out[i];
        }
        const int sets = (int) std::max<size_t>(2, ((size_t) 1 << 30) / per_set);
        uint8_t* wbuf = nullptr;
        if (cudaMalloc((void**) &wbuf, (size_t) sets * set_stride) != cudaSuccess) {
            std::fprintf(stderr, "alloc\n");
            return 1;
        }
        cudaMemset(wbuf, 0x11, (size_t) sets * set_stride);
        uint8_t* xq = nullptr;
        float *xd = nullptr, *y = nullptr;
        const size_t ny = 8 * total_out;
        if (cudaMalloc((void**) &xq, (size_t) sh.n_in * 8) != cudaSuccess ||
            cudaMalloc((void**) &xd, (size_t) sh.n_in / 32 * 8 * 4) != cudaSuccess ||
            cudaMalloc((void**) &y, ny * 4) != cudaSuccess) {
            std::fprintf(stderr, "alloc\n");
            return 1;
        }
        {
            std::vector<int8_t> hx((size_t) sh.n_in * 8);
            uint32_t rs = 777u;
            for (auto& v : hx) { rs = rs * 1664525u + 1013904223u; v = (int8_t) (rs >> 20); }
            cudaMemcpy(xq, hx.data(), hx.size(), cudaMemcpyHostToDevice);
            std::vector<float> ones((size_t) sh.n_in / 32 * 8);
            for (auto& v : ones) { rs = rs * 1664525u + 1013904223u; v = 0.005f + 0.001f * (float) ((rs >> 20) % 16); }
            cudaMemcpy(xd, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice);
        }
        std::vector<float> yref;
        std::vector<int> vars = {1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
        if (q4) {
            for (int v = 27; v <= 45; ++v) vars.push_back(v);
            vars.push_back(50);   // HIP: gemm4_lds_pf_kernel (n_in 2048); elsewhere, and for other shapes, it falls back to 21 / 26
            vars.push_back(51);   // HIP: gemm4_lds_kernel (n_in up to 7168); likewise
        }
        for (int var : vars) {
            strata::kernels::df2_gemm_variant(var);
            const int ncols = 8;
            {   // bitwise against variant 1
                strata::kernels::Df2Mat m[3];
                for (int i = 0; i < sh.mats; ++i) m[i] = {wbuf + woff[i], y + yoff[i], sh.n_out[i], q4};
                cudaMemset(y, 0, ny * 4);
                strata::kernels::df2_gemm(m, sh.mats, xq, xd, sh.n_in, ncols, nullptr);
                cudaDeviceSynchronize();
                std::vector<float> hy(ny);
                cudaMemcpy(hy.data(), y, ny * 4, cudaMemcpyDeviceToHost);
                if (var == 1) yref = hy;
                std::printf("%s %-30s variant %2d: %s  ", q4 ? "q4" : "q8", sh.name, var, std::memcmp(hy.data(), yref.data(), ny * 4) == 0 ? "bitwise" : "DIFFERS");
            }
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int it = 0; it < iters; ++it) {
                strata::kernels::Df2Mat m[3];
                uint8_t* set_base = wbuf + (size_t) (it % sets) * set_stride;
                for (int i = 0; i < sh.mats; ++i) m[i] = {set_base + woff[i], y + yoff[i], sh.n_out[i], q4};
                strata::kernels::df2_gemm(m, sh.mats, xq, xd, sh.n_in, ncols, nullptr);
            }
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            const double bytes = (double) per_set;
            std::printf("%7.1f us  %6.1f GB/s\n", 1000.0 * ms / iters, bytes * iters / (ms / 1000.0) / 1e9);
        }
        strata::kernels::df2_gemm_variant(0);
        cudaFree(wbuf);
        cudaFree(xq); cudaFree(xd); cudaFree(y);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}
