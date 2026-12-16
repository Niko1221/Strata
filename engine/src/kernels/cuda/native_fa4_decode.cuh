#include <math_constants.h>
#pragma once
#include <mma.h>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::fa4_decode {
// Pack all 12 queries sharing a KV head; last four WMMA rows are zero.
// SM120 uses two score warps; SM86 trades tile width for shared memory.
template<int N>
__global__ void decode(const float* q, const half* k, const half* v, const int32_t* step,
                       int limit, float* out, int32_t* status, const half* mask) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const int t = threadIdx.x, group = blockIdx.x, width = step[kStepWidth];
    const bool valid = width >= 1 && width <= limit && step[kStepNKv] == width &&
                       step[kStepPos] == width - 1 && step[kStepNBid] == width / 4;
    if (!group && !t) *status = valid ? kNativeFlashAttnSuccess : kNativeFlashAttnUnsupportedStep;
    if (!valid) {
        for (int h = 0; h < 12; ++h) out[(group*12+h)*256+t] = CUDART_NAN_F;
        return;
    }
    __shared__ __align__(32) half query[16*256], keys[N*256];
    __shared__ __align__(32) float score[16*N];
    __shared__ float correction[12], denom[12];
    float acc[12] = {};
    float anchor = -CUDART_INF_F, sum = 0;
    for (int h = 0; h < 16; ++h)
        query[h*256+t] = __float2half_rn(h < 12 ? q[(group*12+h)*256+t] * 0.0625f : 0.f);
    for (int base = 0; base < width; base += N) {
        const int count = min(N, width-base);
        for (int j = 0; j < N; ++j)
            keys[j*256+t] = j < count ? k[((base+j)*2+group)*256+t] : __float2half(0.f);
        __syncthreads();
        if (t < 32*(N/16)) {
            const int col = (t/32)*16;
            wm::fragment<wm::accumulator,16,16,16,float> c;
            wm::fill_fragment(c, 0.f);
            for (int d = 0; d < 256; d += 16) {
                wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a;
                wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
                wm::load_matrix_sync(a, query+d, 256);
                wm::load_matrix_sync(b, keys+col*256+d, 256);
                wm::mma_sync(c,a,b,c);
            }
            wm::store_matrix_sync(score+col,c,N,wm::mem_row_major);
        }
        __syncthreads();
        if (t < 12) {
            float* row = score+t*N;
            float peak = anchor;
            for (int j = 0; j < count; ++j) {
                row[j] = (row[j] + (mask ? __half2float(mask[base+j]) : 0.f))*1.44269504089f;
                peak = fmaxf(peak,row[j]);
            }
            // FA4 conditional rescaling: keep BOTH the old anchor and numerator
            // within eight log2 units. Never exponentiate -inf minus -inf.
            float factor = 1.f;
            if (peak > anchor + 8.f) {
                factor = exp2f(anchor-peak);
                sum *= factor;
                anchor = peak;
            }
            correction[t] = factor;
            for (int j = 0; j < count; ++j) {
                row[j] = anchor == -CUDART_INF_F ? 0.f : exp2f(row[j]-anchor);
                sum += row[j];
            }
            denom[t] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 12; ++h)
            if (correction[h] != 1.f) acc[h] *= correction[h];
        for (int j = 0; j < count; ++j) {
            const float value = __half2float(v[((base+j)*2+group)*256+t]);
#pragma unroll
            for (int h = 0; h < 12; ++h) acc[h] = fmaf(score[h*N+j],value,acc[h]);
        }
        __syncthreads();
    }
    for (int h = 0; h < 12; ++h) out[(group*12+h)*256+t] = acc[h]/denom[h];
#endif
}

inline int tile() {
    const char* flag = std::getenv("STRATA_FA4_DECODE");
    if (!flag || std::strcmp(flag,"1")) return 0;
    int dev, major, minor;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,dev) != cudaSuccess) return 0;
    const int sm = 10*major+minor;
    if (sm != 120 && sm != 86) return 0;
    cudaFuncAttributes attr{};
    const auto rc = sm == 120 ? cudaFuncGetAttributes(&attr,decode<32>) : cudaFuncGetAttributes(&attr,decode<16>);
    if (rc != cudaSuccess || attr.ptxVersion < 80) return 0;
    return sm == 120 ? 32 : 16;
}
} // namespace strata::kernels::fa4_decode
