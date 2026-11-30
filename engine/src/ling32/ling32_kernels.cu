// src/ling32/ling32_kernels.cu - CUDA kernels of the Ling-3.2-Air engine.  Written for this engine from the maths of the model
// (docs 02 / 05 of the hand-off pack and the upstream modeling file); the S_K superblock layout is the one of src/quant/sk_codecs.cpp.
// Built without fast-math: the float steps are IEEE, so the FWHT and the Q8_1 quantiser reproduce the CPU functions bit for bit.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {

#define L32_CHECK(call)                                                                                    \
    do {                                                                                                   \
        cudaError_t e_ = (call);                                                                           \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "ling32 CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::abort();                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

using namespace dev;

template <bool FWHT>
__global__ void quant_q8_kernel(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) fwht128_warp(v, lane);
    q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}

__global__ void fwht128_kernel(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

template <int CODE, int NT, bool Q8>
__global__ void __launch_bounds__(128) gemv_sk_kernel(const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, int N, float* __restrict__ out,
                                                       int out_stride, int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    row_dot<CODE, NT, Q8>(W + static_cast<size_t>(row) * nsb * Sk<CODE>::kBytes, nsb, act, K, N, t0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) {
                float* o = out + static_cast<size_t>(t0 + t) * out_stride + row;
                *o = accumulate ? *o + acc[t] : acc[t];
            }
    }
}

template <int CODE, int NT>
void launch_gemv_nt(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    const dim3 grid((rows + 3) / 4, (N + NT - 1) / NT);
    if (q8) gemv_sk_kernel<CODE, NT, true><<<grid, 128, 0, s>>>(W, rows, K, act, N, out, out_stride, accumulate);
    else gemv_sk_kernel<CODE, NT, false><<<grid, 128, 0, s>>>(W, rows, K, act, N, out, out_stride, accumulate);
}
template <int CODE>
void launch_gemv_code(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (N <= 1) launch_gemv_nt<CODE, 1>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 4) launch_gemv_nt<CODE, 4>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 8) launch_gemv_nt<CODE, 8>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else launch_gemv_nt<CODE, 16>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
}

// ------------------------------------------------------------------------------------------------ float matrices, norms, embedding
template <int NT>
__global__ void __launch_bounds__(128) gemv_f32_kernel(const float* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const float4* wr = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    for (int i = lane; i < (K >> 2); i += 32) {
        const float4 w = wr[i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K)[i];
            acc[t] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    }
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ gamma, float eps, float* __restrict__ y, int D) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * D;
    float* yr = y + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[32];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * r * (gamma ? gamma[i] : 1.0f);
}

__global__ void embed_s8k_kernel(const uint8_t* __restrict__ W, int D, const int* __restrict__ ids, float* __restrict__ x) {
    const int nsb = D >> 8;
    const uint8_t* row = W + static_cast<size_t>(ids[blockIdx.x]) * nsb * 262;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t* blk = row + (i >> 8) * 262;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const float eff = Dh * (static_cast<float>(blk[2 + ((i & 255) >> 6)]) / 255.0f);
        x[static_cast<size_t>(blockIdx.x) * D + i] = static_cast<float>(static_cast<int8_t>(blk[6 + (i & 255)])) * eff;
    }
}


// ------------------------------------------------------------------------------------------------ tensor-core GEMM (prefill / verify batches)
// out[t][r] (+)= sum_k W[r][k] * x[t][k] with the S_K weights decoded to fp16 tiles and the float activations rounded to fp16 (fp32 accumulate).
// Block: 64 weight rows x 64 tokens, K in groups of 64 (one S_K scale per row and group), 4 warps, each 16 rows x 64 tokens with wmma 16x16x16.
constexpr int kTcM = 64, kTcN = 64, kTcLd = 72;

template <int CODE>
__global__ void __launch_bounds__(128) gemm_sk_tc_kernel(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out, int out_stride, int accumulate) {
    namespace wm = nvcuda::wmma;
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int SB = Stage<CODE>::kBytes;
    uint8_t* stg[2] = {smem, smem + SB};
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xs = Ws + kTcM * kTcLd;
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5;
    const int row0 = blockIdx.x * kTcM, tok0 = blockIdx.y * kTcN;
    const int nsb = K >> 8;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;        // this thread decodes 32 weights of tile row wr
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int xk4 = tid & 15, xtl = tid >> 4;                // activation tile: lane = float4 index within 64 k, 8 tokens per pass
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) wm::fill_fragment(acc[j], 0.0f);
    float4 xc[8], xn[8];
    auto fetch_x = [&](int gi, float4 (&xv)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = tok0 + xtl + 8 * i;
            xv[i] = t < N ? *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + gi * 64 + xk4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    stage_issue<CODE>(stg[0], W, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0, xc);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) {
            stage_issue<CODE>(stg[(sb + 1) & 1], W, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* blk = stage_row<CODE>(stg[sb & 1], W, grow, wr, nsb, sb);
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1, xn);
            const float eff = row_ok ? Dh * (static_cast<float>(blk[2 + g]) / 255.0f) : 0.0f;
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w[2];
                load_w8<CODE>(blk + 6, g * 64 + half_ + c * 8, w);
                wd[c] = decode8_h<CODE>(w, eff);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint2 v;
                v.x = pack_h2(xc[i].x, xc[i].y);
                v.y = pack_h2(xc[i].z, xc[i].w);
                *reinterpret_cast<uint2*>(Xs + (xtl + 8 * i) * kTcLd + xk4 * 4) = v;
            }
            __syncthreads();
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::load_matrix_sync(a, Ws + warp * 16 * kTcLd + k16 * 16, kTcLd);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(b, Xs + j * 16 * kTcLd + k16 * 16, kTcLd);
                    wm::mma_sync(acc[j], a, b, acc[j]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) xc[i] = xn[i];
        }
    }
    // epilogue: accumulators -> smem [token][row] -> global, rows contiguous
#pragma unroll
    for (int j = 0; j < 4; ++j) wm::store_matrix_sync(Cb + j * 16 * (kTcM + 4) + warp * 16, acc[j], kTcM + 4, wm::mem_col_major);
    __syncthreads();
    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int t = i / kTcM, r = i % kTcM;
        if (tok0 + t < N && row0 + r < rows) {
            float* o = out + static_cast<size_t>(tok0 + t) * out_stride + row0 + r;
            const float v = Cb[t * (kTcM + 4) + r];
            *o = accumulate ? *o + v : v;
        }
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host launchers
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    const int n128 = M * (K / 128);
    const int blocks = (n128 + 3) / 4;
    if (fwht) quant_q8_kernel<true><<<blocks, 128, 0, s>>>(x, out, n128);
    else quant_q8_kernel<false><<<blocks, 128, 0, s>>>(x, out, n128);
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    fwht128_kernel<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}


int g_tc_min_n = 0;   // 0: the float / dp4a GEMV always; n > 0: float activations with at least n tokens go through the tensor-core GEMM

template <int CODE>
static void launch_tc_code(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    constexpr size_t smem = 2 * Stage<CODE>::kBytes + 2 * kTcM * kTcLd * 2;   // static_assert below: the epilogue tile fits the staging area
    static_assert(2 * Stage<CODE>::kBytes >= kTcN * (kTcM + 4) * 4, "epilogue tile fits the staging area");
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(gemm_sk_tc_kernel<CODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)); attr = true; }
    gemm_sk_tc_kernel<CODE><<<dim3((rows + kTcM - 1) / kTcM, (N + kTcN - 1) / kTcN), 128, smem, s>>>(W, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
}

void gemm_sk_tc(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    switch (code) {
    case 4: launch_tc_code<4>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 5: launch_tc_code<5>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 6: launch_tc_code<6>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 8: launch_tc_code<8>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemm_sk_tc: unknown S_K code %d\n", code); std::abort();
    }
}

void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (!act_q8 && g_tc_min_n > 0 && N >= g_tc_min_n && (K & 255) == 0) { gemm_sk_tc(W, code, rows, K, static_cast<const float*>(act), N, out, out_stride, accumulate, s); return; }
    switch (code) {
    case 4: launch_gemv_code<4>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 5: launch_gemv_code<5>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 6: launch_gemv_code<6>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 8: launch_gemv_code<8>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemv_sk: unknown S_K code %d\n", code); std::abort();
    }
}

void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 1) gemv_f32_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N <= 4) gemv_f32_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, K, x, N, out);
    else gemv_f32_kernel<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
}

void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) { rmsnorm_kernel<<<N, 256, 0, s>>>(x, gamma, eps, y, D); }

void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) { embed_s8k_kernel<<<N, 256, 0, s>>>(W, D, ids, x); }

}  // namespace strata::ling32::gpu
