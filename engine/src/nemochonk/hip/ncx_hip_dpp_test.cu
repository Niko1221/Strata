// ncx_hip_dpp_test: the lane exchanges of ncx_hip_dpp.cuh against HIP's __shfl_xor, in the shapes ncx uses them. Every result must be bit-identical.
// Exit 77 = no GPU. The two reductions store from lane 0 only: that is where the compiler can sink an exchange into the branch.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "ncx_hip_dpp.cuh"

namespace {
constexpr int kWarps = 4096, kIn = kWarps * 32;

template <bool Reg> __device__ __forceinline__ float swap(float v, int k) {
    if constexpr (Reg) return __shfl_xor_sync(0xffffffffu, v, k);
    else return ::strata::hip_compat::shfl_xor_sync(0xffffffffu, v, k, 32);
}
// sum (Max = false) or largest magnitude of the warp's 32 values, stored by lane 0
template <bool Reg, bool Max> __global__ void k_reduce(const float* in, float* out) {
    const int lane = threadIdx.x & 31, w = blockIdx.x * 8 + (threadIdx.x >> 5);
    float a = Max ? fabsf(in[w * 32 + lane]) : in[w * 32 + lane];
#pragma unroll
    for (int k = 16; k > 0; k >>= 1) a = Max ? fmaxf(a, swap<Reg>(a, k)) : a + swap<Reg>(a, k);
    if (lane == 0) out[w] = a;
}
// Walsh-Hadamard over the 32 lanes, stored by every lane
template <bool Reg> __global__ void k_fwht(const float* in, float* out) {
    const int lane = threadIdx.x & 31, i = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 32 + lane;
    float v = in[i];
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) { const float o = swap<Reg>(v, k); v = (lane & k) ? o - v : v + o; }
    out[i] = v;
}
using Kernel = void (*)(const float*, float*);

int differ(const char* name, Kernel ref, Kernel reg, const float* in, float* out, int n) {
    std::vector<float> a(n), b(n);
    for (int pass = 0; pass < 2; ++pass) {
        cudaMemset(out, 0, sizeof(float) * n);
        (pass ? reg : ref)<<<kWarps / 8, 256>>>(in, out);
        if (cudaMemcpy((pass ? b : a).data(), out, sizeof(float) * n, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("%s: GPU error\n", name); return 1; }
    }
    int bad = 0;
    for (int i = 0; i < n; ++i) bad += std::memcmp(&a[i], &b[i], 4) != 0;
    std::printf("%-8s %d of %d values differ\n", name, bad, n);
    return bad != 0;
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { std::puts("SKIP: no GPU"); return 77; }
    std::vector<float> h(kIn);
    uint32_t s = 1;
    for (float& v : h) { s = s * 1664525u + 1013904223u; v = (float) (int32_t) s / 2147483648.f; }
    float *in = nullptr, *out = nullptr;
    if (cudaMalloc((void**) &in, sizeof(float) * kIn) != cudaSuccess || cudaMalloc((void**) &out, sizeof(float) * kIn) != cudaSuccess) return 1;
    cudaMemcpy(in, h.data(), sizeof(float) * kIn, cudaMemcpyHostToDevice);
    int bad = differ("sum", k_reduce<false, false>, k_reduce<true, false>, in, out, kWarps);
    bad += differ("max", k_reduce<false, true>, k_reduce<true, true>, in, out, kWarps);
    bad += differ("fwht", k_fwht<false>, k_fwht<true>, in, out, kIn);
    cudaFree(in); cudaFree(out);
    return bad ? 1 : 0;
}
