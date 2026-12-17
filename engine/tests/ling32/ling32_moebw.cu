// tests/ling32/ling32_moebw.cu - routed-expert decode GEMV bandwidth lab (L32-SPARK): the gate/up and down GEMVs of one token (8 experts of 512, S5_K slabs as in the real model) with a
// rotating expert set (every call reads cold slabs, the working set is 1.96 GB, far above the L2), several kernel variants, us per call and GB/s of slab bytes.
//   ling32_moebw [code=5] [iters=300]
// Variants: plain (the engine's moe_gemv_kernel arithmetic), stage (row staged in shared memory first), memonly (the same bytes read with 16-byte loads, no decode),
// cmponly (the decode + dot on one L1-resident row, no DRAM traffic).  Checks that every variant that computes the dot gives bit-identical results to `plain`.
#include "../../src/ling32/ling32_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::ling32;
using namespace strata::ling32::gpu;
using namespace strata::ling32::gpu::dev;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

__host__ __device__ constexpr int sbytes(int code) { return code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

template <int CODE>
__device__ __forceinline__ float dot_row(const uint8_t* rp, int K, const float* a, int lane) {
    float r[1] = {0.0f};
    row_dot<CODE, 1, false>(rp, K >> 8, a, K, 1, 0, lane, r);
    return r[0];
}

// mode 0 plain, 1 stage (4-byte cp.async), 2 memonly, 3 cmponly
template <int CODE, int MODE, bool DN>
__global__ void __launch_bounds__(128) kern(const uint8_t* __restrict__ slabs, size_t slab, const int* __restrict__ idx, int rows, int K, const float* __restrict__ act, float* __restrict__ out, int stride, int goff) {
    extern __shared__ __align__(16) uint8_t stg[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int p = blockIdx.y;
    const uint8_t* sl = slabs + slab * idx[p];
    const int rbytes = (K >> 8) * sbytes(CODE);
    const uint8_t* rowp = sl + goff + static_cast<size_t>(row) * rbytes;
    const float* a = act + static_cast<size_t>(DN ? p : 0) * K;
    float acc = 0.0f;
    if (MODE == 0) {
        acc = dot_row<CODE>(rowp, K, a, lane);
    } else if (MODE == 1) {
        uint8_t* buf = stg + warp * stride;
        const uint64_t ua = reinterpret_cast<uint64_t>(rowp);
        const int off = static_cast<int>(ua & 3), nw = (rbytes + off + 3) >> 2;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(ua & ~3ull);
        for (int i = lane; i < nw; i += 32) cp_async4(buf + 4 * i, src + 4 * i);
        cp_async_commit();
        cp_async_wait<0>();
        __syncwarp();
        acc = dot_row<CODE>(buf + off, K, a, lane);
    } else if (MODE == 2) {
        const uint64_t ua = reinterpret_cast<uint64_t>(rowp);
        const uint64_t g16 = ua & ~15ull, e = ua + rbytes;
        uint32_t x = 0;
        for (uint64_t g = g16 + 16 * lane; g < e; g += 512) {
            const uint4 v = *reinterpret_cast<const uint4*>(g);
            x ^= v.x ^ v.y ^ v.z ^ v.w;
        }
        acc = static_cast<float>(x & 0xFFFF);
    } else {
        acc = dot_row<CODE>(slabs + goff + static_cast<size_t>(row & 15) * rbytes, K, a, lane);
    }
    acc = wsum(acc);
    if (lane == 0) out[static_cast<size_t>(p) * rows + row] = acc;
}

template <int CODE, int MODE>
static float run(const uint8_t* slabs, size_t slab, const int* idx_sets, int nsets, int iters, const float* x, const float* act, float* gu, float* ye, int I, int D, int gu_off, int dn_off,
                 float* us_gu, float* us_dn) {
    const int top_k = 8;
    const int stride_gu = (((D >> 8) * 262 + 32) + 15) & ~15, stride_dn = (((I >> 8) * 262 + 32) + 15) & ~15;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto launch_gu = [&](const int* idx) { kern<CODE, MODE, false><<<dim3((2 * I + 3) / 4, top_k), 128, MODE == 1 ? 4 * stride_gu : 0>>>(slabs, slab, idx, 2 * I, D, x, gu, stride_gu, gu_off); };
    auto launch_dn = [&](const int* idx) { kern<CODE, MODE, true><<<dim3((D + 3) / 4, top_k), 128, MODE == 1 ? 4 * stride_dn : 0>>>(slabs, slab, idx, D, I, act, ye, stride_dn, dn_off); };
    for (int w = 0; w < 4; ++w) { launch_gu(idx_sets); launch_dn(idx_sets); }
    CK(cudaDeviceSynchronize());
    float t = 0;
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) launch_gu(idx_sets + (i % nsets) * top_k);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&t, e0, e1);
    *us_gu = t * 1000.0f / iters;
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) launch_dn(idx_sets + (i % nsets) * top_k);
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&t, e0, e1);
    *us_dn = t * 1000.0f / iters;
    // result of set 0 for the identity check
    launch_gu(idx_sets);
    launch_dn(idx_sets);
    CK(cudaDeviceSynchronize());
    return 0;
}

template <int CODE>
static void bench(int iters) {
    const int D = 2560, I = 768, E = 512, top_k = 8, nsets = 64;
    const size_t gu_b = size_t(2 * I) * (D / 256) * sbytes(CODE), dn_b = size_t(D) * (I / 256) * sbytes(CODE);
    const size_t slab = (2 * I + gu_b + dn_b + 255) / 256 * 256;
    std::vector<uint8_t> h(slab * E);
    std::mt19937 rng(11);
    for (auto& b : h) b = static_cast<uint8_t>(rng());
    auto fix = [&](uint8_t* base, size_t nsb) {
        for (size_t i = 0; i < nsb; ++i) {
            const __half d = __float2half(1e-3f);
            std::memcpy(base + i * sbytes(CODE), &d, 2);
            for (int g = 0; g < 4; ++g) base[i * sbytes(CODE) + 2 + g] = static_cast<uint8_t>(64 + (rng() & 127));
        }
    };
    for (int e = 0; e < E; ++e) {
        fix(h.data() + slab * e + 2 * I, size_t(2 * I) * (D / 256));
        fix(h.data() + slab * e + 2 * I + gu_b, size_t(D) * (I / 256));
    }
    uint8_t* dsl;
    CK(cudaMalloc(&dsl, h.size()));
    CK(cudaMemcpy(dsl, h.data(), h.size(), cudaMemcpyHostToDevice));
    std::vector<int> idx(nsets * top_k), perm(E);
    for (int s = 0; s < nsets; ++s) {
        for (int e = 0; e < E; ++e) perm[e] = e;
        for (int k = 0; k < top_k; ++k) std::swap(perm[k], perm[k + rng() % (E - k)]);
        for (int k = 0; k < top_k; ++k) idx[s * top_k + k] = perm[k];
    }
    int* didx;
    CK(cudaMalloc(&didx, idx.size() * 4));
    CK(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> hx(D), ha(top_k * I);
    for (auto& v : hx) v = (static_cast<int>(rng() % 2001) - 1000) / 777.0f;
    for (auto& v : ha) v = (static_cast<int>(rng() % 2001) - 1000) / 555.0f;
    float *x, *act, *gu, *ye;
    CK(cudaMalloc(&x, D * 4));
    CK(cudaMalloc(&act, top_k * I * 4));
    CK(cudaMalloc(&gu, size_t(top_k) * 2 * I * 4));
    CK(cudaMalloc(&ye, size_t(top_k) * D * 4));
    CK(cudaMemcpy(x, hx.data(), D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(act, ha.data(), top_k * I * 4, cudaMemcpyHostToDevice));
    const double gb_gu = top_k * double(gu_b) / 1e9, gb_dn = top_k * double(dn_b) / 1e9;
    std::vector<float> ref_gu(size_t(top_k) * 2 * I), ref_ye(size_t(top_k) * D), g2(ref_gu.size()), y2(ref_ye.size());
    const char* names[4] = {"plain", "stage", "memonly", "cmponly"};
    for (int mode = 0; mode < 4; ++mode) {
        float ug = 0, ud = 0;
        CK(cudaMemset(gu, 0, ref_gu.size() * 4));
        CK(cudaMemset(ye, 0, ref_ye.size() * 4));
        if (mode == 0) run<CODE, 0>(dsl, slab, didx, nsets, iters, x, act, gu, ye, I, D, 2 * I, int(2 * I + gu_b), &ug, &ud);
        if (mode == 1) run<CODE, 1>(dsl, slab, didx, nsets, iters, x, act, gu, ye, I, D, 2 * I, int(2 * I + gu_b), &ug, &ud);
        if (mode == 2) run<CODE, 2>(dsl, slab, didx, nsets, iters, x, act, gu, ye, I, D, 2 * I, int(2 * I + gu_b), &ug, &ud);
        if (mode == 3) run<CODE, 3>(dsl, slab, didx, nsets, iters, x, act, gu, ye, I, D, 2 * I, int(2 * I + gu_b), &ug, &ud);
        CK(cudaMemcpy(g2.data(), gu, g2.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y2.data(), ye, y2.size() * 4, cudaMemcpyDeviceToHost));
        if (mode == 0) { ref_gu = g2; ref_ye = y2; }
        const bool same = (mode == 1) && std::memcmp(ref_gu.data(), g2.data(), g2.size() * 4) == 0 && std::memcmp(ref_ye.data(), y2.data(), y2.size() * 4) == 0;
        std::printf("  S%d %-8s gate/up %7.1f us (%6.1f GB/s)   down %7.1f us (%6.1f GB/s)   layer %7.1f us (%6.1f GB/s)  %s\n", CODE, names[mode], ug, gb_gu / (ug * 1e-6), ud, gb_dn / (ud * 1e-6), ug + ud,
                    (gb_gu + gb_dn) / ((ug + ud) * 1e-6), mode == 1 ? (same ? "bit-identical to plain" : "DIFFERS from plain") : "");
    }
    cudaFree(dsl); cudaFree(didx); cudaFree(x); cudaFree(act); cudaFree(gu); cudaFree(ye);
}

int main(int argc, char** argv) {
    const int code = argc > 1 ? std::atoi(argv[1]) : 5, iters = argc > 2 ? std::atoi(argv[2]) : 300;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("device %s, %d SMs; rotating sets of 8 experts of 512, %d iterations per kernel\n", pr.name, pr.multiProcessorCount, iters);
    if (code == 4) bench<4>(iters);
    else if (code == 6) bench<6>(iters);
    else bench<5>(iters);
    return 0;
}
