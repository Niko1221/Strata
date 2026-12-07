// src/ling32/ling32_kernels.cu - CUDA kernels of the Ling-3.2-Air engine.  Written for this engine from the maths of the model
// (docs 02 / 05 of the hand-off pack and the upstream modeling file); the S_K superblock layout is the one of src/quant/sk_codecs.cpp.
// Built without fast-math: the float steps are IEEE, so the FWHT and the Q8_1 quantiser reproduce the CPU functions bit for bit.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
int g_w2_nt = [] { const char* e = std::getenv("STRATA_L32_W2_NT"); return e ? std::atoi(e) : 0; }();
int g_w2_pack = [] { const char* e = std::getenv("STRATA_L32_W2_PACK"); return e ? std::atoi(e) : -1; }();   // AMD trunk GEMM from a coalesced repack of the S8 weights: 1 on, 0 off, -1 = by the device (on for gfx12)
int g_w2_etn = [] { const char* e = std::getenv("STRATA_L32_W2_ETN"); return e ? std::atoi(e) : 0; }();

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
    pdl_trigger();
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    prefetch_row_l2(W + static_cast<size_t>(row) * nsb * Sk<CODE>::kBytes, nsb * Sk<CODE>::kBytes, lane);
    pdl_wait();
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
    else if (NT == 1) launch_pdl(gemv_sk_kernel<CODE, NT, false>, grid, dim3(128), 0, s, W, rows, K, act, N, out, out_stride, accumulate);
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
// NR weight rows per warp for batches (L32-SPARK): the activation block of a token group is read once for NR rows instead of once per row (the 4096-token router gate was L2-bound at 1.2 TFLOP/s).
// Per output the arithmetic is the one of gemv_f32_kernel below, statement for statement (lane-strided float4 steps, the same expression, the same xor-shuffle reduction): bit-identical results.
template <int NT, int NR>
__global__ void __launch_bounds__(128) gemv_f32_rows_kernel(const float* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * NR;
    if (row0 >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    const float4* wr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) wr[r] = reinterpret_cast<const float4*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * K);
    for (int i = lane; i < (K >> 2); i += 32) {
        float4 w[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) w[r] = wr[r][i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += w[r].x * xv.x + w[r].y * xv.y + w[r].z * xv.z + w[r].w * xv.w;
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
        }
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (row0 + r < rows && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row0 + r] = acc[r][t];
}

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

#if !defined(STRATA_USE_HIP)   // the CUDA kernel (PTX mma); AMD uses ling32_wmma2.inc
// ONE: a single weight stage (the next superblock is loaded after the last group of the current one) instead of two.  The double-buffered S8 block needs 62 KB of shared memory (S6: 54 KB): on an SM with
// 100 KB (sm_86 / sm_89 / sm_120 / sm_121) that is one block of 4 warps per SM, with ONE stage two blocks fit and hide each other's waits.  The launcher picks by the measured occupancy of the two variants
// (prefer_one_stage), so a device with more shared memory keeps two stages.  Same decode and MMA sequence: the results are bit-identical.
template <int CODE, int MODE, bool ONE>
__global__ void __launch_bounds__(128) gemm_sk_tc_kernel(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out, int out_stride, int accumulate) {
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr int SB = Stage<CODE>::kBytes;
    constexpr bool kOneStage = ONE;
    constexpr int NST = kOneStage ? 1 : Stage<CODE>::kStages;
    uint8_t* stg[2] = {smem, smem + (NST - 1) * SB};
    __half* Ws = reinterpret_cast<__half*>(smem + NST * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + kTcN * kTcLd;
    __half* Xm = Xl + kTcN * kTcLd;   // third term, MODE & 1 only
    float* Sx = reinterpret_cast<float*>(Xl + kTcN * kTcLd + ((MODE & 1) ? kTcN * kTcLd : 0));   // per token: the inverse power-of-two scale of the current group
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM, tok0 = blockIdx.y * kTcN;
    const int nsb = K >> 8;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;        // this thread decodes 32 weights of tile row wr
    const bool row_ok = row0 + wr < rows;
    const int xk4 = tid & 15, xtl = tid >> 4;                // activation tile: lane = float4 index within 64 k, 8 tokens per pass
    const int gq = lane >> 2, tq = lane & 3;                 // MMA fragment coordinates
    const int rA = warp * 16 + gq, rB = rA + 8;              // the two tile rows of this lane's accumulators
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    float tot[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.0f;
    float4 xc[8], xn[8];
    auto fetch_x = [&](int gi, float4 (&xv)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = tok0 + xtl + 8 * i;
            xv[i] = t < N ? *reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + gi * 64 + xk4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    const int grow = row_ok ? row0 + wr : row0;
    stage_issue<CODE>(stg[0], W, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0, xc);
    for (int sb = 0; sb < nsb; ++sb) {
        if (!kOneStage && sb + 1 < nsb) {
            stage_issue<CODE>(stg[(sb + 1) & 1], W, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            if (kOneStage && sb > 0) {   // the single stage is free again: the last group of the previous superblock ended with a __syncthreads after its last read of it
                stage_issue<CODE>(stg[0], W, row0, rows, nsb, sb, tid);
                cp_async_commit();
            }
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* blk = stage_row<CODE>(stg[sb & 1], W, grow, wr, nsb, sb);
        const uint8_t* blkA = stage_row<CODE>(stg[sb & 1], W, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = stage_row<CODE>(stg[sb & 1], W, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(blkA[0] | (blkA[1] << 8))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(blkB[0] | (blkB[1] << 8))));
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1, xn);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w[2];
                load_w8<CODE>(blk + 6, g * 64 + half_ + c * 8, w);
                wd[c] = decode8_int<CODE>(w);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float am = fmaxf(fmaxf(fabsf(xc[i].x), fabsf(xc[i].y)), fmaxf(fabsf(xc[i].z), fabsf(xc[i].w)));
#pragma unroll
                for (int m = 8; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m, 16));
                float sc, isc;
                group_pow2(am, sc, isc);
                if (xk4 == 0) Sx[xtl + 8 * i] = isc;
                uint2 hi, mid, lo;
                split_x4<(MODE & 1) != 0>(make_float4(xc[i].x * sc, xc[i].y * sc, xc[i].z * sc, xc[i].w * sc), hi, mid, lo);
                *reinterpret_cast<uint2*>(Xh + (xtl + 8 * i) * kTcLd + xk4 * 4) = hi;
                *reinterpret_cast<uint2*>(Xl + (xtl + 8 * i) * kTcLd + xk4 * 4) = lo;
                if (MODE & 1) *reinterpret_cast<uint2*>(Xm + (xtl + 8 * i) * kTcLd + xk4 * 4) = mid;
            }
            __syncthreads();
            float cg[8][4];
#if defined(L32_VOLTA_PATH)   // sm_70: WMMA group step (ling32_dev.cuh); the fresh-accumulator mode (MODE & 2) is not modelled there
            volta_group_step<MODE, 4>(Ws + warp * 16 * kTcLd, Xh, Xl, Xm, kTcLd, Sx + kTcN + warp * 16 * kVoltaCwLd, lane, cg);
#else
#pragma unroll
            for (int j = 0; j < 8; ++j) cg[j][0] = cg[j][1] = cg[j][2] = cg[j][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4];
                ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
                float cz[8][4];
                if (MODE & 2) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) cz[j][0] = cz[j][1] = cz[j][2] = cz[j][3] = 0.0f;
                }
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t bh[4], bl[4], bm[4];
                    const int off = (nb * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh, Xh + off);
                    ldsm_x4(bl, Xl + off);
                    if (MODE & 1) ldsm_x4(bm, Xm + off);
                    float (&c0)[4] = (MODE & 2) ? cz[2 * nb] : cg[2 * nb];
                    float (&c1)[4] = (MODE & 2) ? cz[2 * nb + 1] : cg[2 * nb + 1];
                    mma16816(c0, a, bh[0], bh[1]);
                    mma16816(c1, a, bh[2], bh[3]);
                    if (MODE & 1) {
                        mma16816(c0, a, bm[0], bm[1]);
                        mma16816(c1, a, bm[2], bm[3]);
                    }
                    mma16816(c0, a, bl[0], bl[1]);
                    mma16816(c1, a, bl[2], bl[3]);
                }
                if (MODE & 2) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) { cg[j][0] += cz[j][0]; cg[j][1] += cz[j][1]; cg[j][2] += cz[j][2]; cg[j][3] += cz[j][3]; }
                }
            }
#endif
            const float effA = okA ? group_scale<CODE>(blkA, DhA, g) : 0.0f, effB = okB ? group_scale<CODE>(blkB, DhB, g) : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float c0 = Sx[j * 8 + 2 * tq], c1 = Sx[j * 8 + 2 * tq + 1];
                tot[j][0] += (effA * c0) * cg[j][0];
                tot[j][1] += (effA * c1) * cg[j][1];
                tot[j][2] += (effB * c0) * cg[j][2];
                tot[j][3] += (effB * c1) * cg[j][3];
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) xc[i] = xn[i];
        }
    }
    // epilogue: accumulators -> smem [token][row] -> global, rows contiguous
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        Cb[(j * 8 + 2 * tq) * (kTcM + 4) + rA] = tot[j][0];
        Cb[(j * 8 + 2 * tq + 1) * (kTcM + 4) + rA] = tot[j][1];
        Cb[(j * 8 + 2 * tq) * (kTcM + 4) + rB] = tot[j][2];
        Cb[(j * 8 + 2 * tq + 1) * (kTcM + 4) + rB] = tot[j][3];
    }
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

#endif   // !STRATA_USE_HIP


// ------------------------------------------------------------------------------------------------ packed S8_K (decode GEMV)
// A S8_K matrix repacked at load: q int8 [rows][K] (16-byte aligned rows) and the group scales eff = D * (u / 255) as fp32 [rows][K / 64] (the exact value the superblock path computes).
// One warp per row, 16 weights per lane and step in one 16-byte load, the group scale shared by 4 lanes.
__global__ void repack_s8_kernel(const uint8_t* __restrict__ W, int rows, int K, int8_t* __restrict__ q, float* __restrict__ sc) {
    const int nsb = K >> 8;
    const size_t total = static_cast<size_t>(rows) * nsb * 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t g = i & 3, sbi = i >> 2;               // group within the superblock, superblock index (row * nsb + sb)
        const uint8_t* blk = W + sbi * 262;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const size_t row = sbi / nsb, sb = sbi % nsb;
        sc[row * (K >> 6) + sb * 4 + g] = Dh * (static_cast<float>(blk[2 + g]) / 255.0f);
        int8_t* dst = q + row * K + sb * 256 + g * 64;
        for (int j = 0; j < 64; ++j) dst[j] = static_cast<int8_t>(blk[6 + g * 64 + j]);
    }
}

template <int NT>
__global__ void __launch_bounds__(128) gemv_s8p_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out, int out_stride,
                                                       int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nch = K >> 4;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint4* qr = reinterpret_cast<const uint4*>(q + static_cast<size_t>(row) * K);
    const float* sr = sc + static_cast<size_t>(row) * (K >> 6);
    for (int c = lane; c < nch; c += 32) {
        const uint4 w = qr[c];
        const float s = sr[c >> 2];
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + static_cast<size_t>(c) * 16);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = xp[j];
                d += static_cast<float>(static_cast<int8_t>(ww[j] & 0xFFu)) * xv.x;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 8) & 0xFFu)) * xv.y;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 16) & 0xFFu)) * xv.z;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 24) & 0xFFu)) * xv.w;
            }
            acc[t] += s * d;
        }
    }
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


// ------------------------------------------------------------------------------------------------ packed S8_K for single-token decode
// An S8_K matrix repacked once at load into q int8 [rows][K] (payload bytes in row order, 256 B per superblock) and eff fp32 [rows][K / 64] = D * (u / 255) (the exact value row_dot computes per group):
// a lane then reads its 8 weights of a superblock as ONE aligned 8-byte word and the group scale as one float, instead of 8 byte loads at odd addresses + 3 more.  The arithmetic per lane is the one of row_dot
// (float activation, N = 1): s = sum_j q_j x_j in order, acc += eff * s per superblock, then the same butterfly: the results are bit-identical to gemv_sk.
__global__ void __launch_bounds__(128) gemv_s8p1_kernel(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    pdl_trigger();
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const int8_t* qr = q + static_cast<size_t>(row) * K;
    const float* er = ep + static_cast<size_t>(row) * (K >> 6);
    prefetch_row_l2(qr, K, lane);
    prefetch_row_l2(er, (K >> 6) * 4, lane);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const float eff = er[sb * 4 + g];
        const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
        const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
        const float4 xa = xp[0], xb2 = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb2.x, xb2.y, xb2.z, xb2.w};
        const uint32_t ww[2] = {w.x, w.y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t byte = (ww[j >> 2] >> (8 * (j & 3))) & 0xFFu;
            s += static_cast<float>(static_cast<int8_t>(byte)) * xs[j];
        }
        acc += eff * s;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        float* o = out + row;
        *o = accumulate ? *o + acc : acc;
    }
}

#if defined(STRATA_USE_HIP)
#define W2_SUNROLL 4
#include "ling32_wmma2.inc"
#endif

}  // namespace

#if defined(STRATA_USE_HIP)
const void* w2_split_acts(const float* x, size_t rows_n, int K, int mode, cudaStream_t s, size_t* dl, size_t* dm) {
    return (mode & 1) ? w2_split_impl<1>(x, rows_n, K, s, dl, dm) : w2_split_impl<0>(x, rows_n, K, s, dl, dm);
}
void w2_reserve(cudaStream_t s) {
    if (g_w2_pack > 0) (void)w2p_scratch(s);   // the repack scratch of the packed trunk GEMM, taken here with the other scratch (before the KV cache); nullptr = no room, the unpacked kernel is used
    std::lock_guard<std::mutex> lk(w2_mu());
    W2Scratch& sc = w2_map()[s];
    if (!sc.p) {
        sc.cap = static_cast<size_t>(1024) * 8192;
        if (cudaMalloc(reinterpret_cast<void**>(&sc.p), w2_scratch_halves(sc.cap) * sizeof(__half)) != cudaSuccess) { std::fprintf(stderr, "ling32: no memory for the split activations\n"); std::abort(); }
    }
}
#endif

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



void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s) {
    repack_s8_kernel<<<4096, 256, 0, s>>>(W, rows, K, q, sc);
}

void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (N <= 1) gemv_s8p_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(q, sc, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
    else gemv_s8p_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(q, sc, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
}

void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s) {
    launch_pdl(gemv_s8p1_kernel, dim3((rows + 3) / 4), dim3(128), 0, s, q, ep, rows, K, x, out, accumulate ? 1 : 0);
}

int g_tc_min_n = 0;   // 0: the float / dp4a GEMV always; n > 0: float activations with at least n tokens go through the tensor-core GEMM

int g_tc_mode = 0;   // bit 0: split the activation in three fp16 terms (exact float); bit 1: a fresh accumulator per MMA, summed in fp32 (no long chain in the tensor core)

template <int CODE, int MODE>
static void launch_tc_mode(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    launch_w2<CODE, MODE>(W, rows, K, x, N, out, out_stride, accumulate, s);   // AMD: WMMA from registers (ling32_wmma2.inc)
    return;
#else
    const size_t vx = volta_extra_smem();   // sm_70: the per-warp accumulator tiles of the WMMA group step
    const size_t smem1 = 1 * Stage<CODE>::kBytes + (3 + (MODE & 1)) * kTcM * kTcLd * 2 + 64 * 4 + vx, smem2 = 2 * Stage<CODE>::kBytes + (3 + (MODE & 1)) * kTcM * kTcLd * 2 + 64 * 4 + vx;   // the weight stage(s), the weight tile, the hi / lo (/ mid) activation tiles
    static_assert(1 * Stage<CODE>::kBytes + kTcM * kTcLd * 2 >= kTcN * (kTcM + 4) * 4, "epilogue tile fits the staging area (and the weight tile behind it, free by then)");
    static std::atomic<int> pick[16] = {};   // per device: 0 unknown, 1 two stages, 2 one stage (prefer_one_stage)
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!pick[dev].load()) pick[dev].store(prefer_one_stage(gemm_sk_tc_kernel<CODE, MODE, false>, smem2, gemm_sk_tc_kernel<CODE, MODE, true>, smem1, 128) ? 2 : 1);
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + kTcN - 1) / kTcN);
    if (pick[dev].load() == 2) {
        static std::atomic<unsigned> attr1{0};
        if (!(attr1.load() & (1u << dev))) { set_dyn_smem(gemm_sk_tc_kernel<CODE, MODE, true>, smem1, 0, "gemm_sk_tc_kernel"); attr1.fetch_or(1u << dev); }
        gemm_sk_tc_kernel<CODE, MODE, true><<<grid, 128, smem1, s>>>(W, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
    } else {
        static std::atomic<unsigned> attr2{0};
        if (!(attr2.load() & (1u << dev))) { set_dyn_smem(gemm_sk_tc_kernel<CODE, MODE, false>, smem2, 0, "gemm_sk_tc_kernel"); attr2.fetch_or(1u << dev); }
        gemm_sk_tc_kernel<CODE, MODE, false><<<grid, 128, smem2, s>>>(W, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
    }
#endif
}

template <int CODE>
static void launch_tc_code(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    switch (g_tc_mode & 3) {
    case 1: launch_tc_mode<CODE, 1>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 2: launch_tc_mode<CODE, 2>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 3: launch_tc_mode<CODE, 3>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    default: launch_tc_mode<CODE, 0>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    }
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
    case 2: launch_gemv_code<2>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 3: launch_gemv_code<3>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 4: launch_gemv_code<4>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 5: launch_gemv_code<5>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 6: launch_gemv_code<6>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 8: launch_gemv_code<8>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemv_sk: unknown S_K code %d\n", code); std::abort();
    }
}

static bool gemv_f32_rows_on() {   // STRATA_L32_GATE_ROWS=0 turns the row-blocked batch kernel off (A/B); on by default, bit-identical to gemv_f32_kernel
    static const bool on = [] { const char* e = std::getenv("STRATA_L32_GATE_ROWS"); return !(e && e[0] == '0'); }();
    return on;
}
void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 1) gemv_f32_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N <= 4) gemv_f32_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N >= 64 && rows % 4 == 0 && (K & 3) == 0 && gemv_f32_rows_on()) gemv_f32_rows_kernel<8, 4><<<dim3((rows + 15) / 16, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
    else gemv_f32_kernel<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
}

void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) { rmsnorm_kernel<<<N, 256, 0, s>>>(x, gamma, eps, y, D); }

void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) { embed_s8k_kernel<<<N, 256, 0, s>>>(W, D, ids, x); }

namespace {
__device__ inline float loop_block_sum256(float v) {
    __shared__ float sm[8];
    const int tid = threadIdx.x;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm[w];
    __syncthreads();
    return tot;
}

__global__ void loop_rms_stack_kernel(const float* __restrict__ src, float* __restrict__ dst, int D) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const float* xr = src + static_cast<size_t>(r) * D;
    float* yr = dst + static_cast<size_t>(r) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss += xr[i] * xr[i];
    ss = loop_block_sum256(ss);
    const float inv = rsqrtf(ss / static_cast<float>(D) + 1e-6f);
    for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv;
}

__global__ void loop_depth_read_kernel(const float* __restrict__ prev_states, const float* __restrict__ key_stack,
                                       const float* __restrict__ msg_query, float* __restrict__ out_attn,
                                       float* __restrict__ out_ffn, int core_len, int N, int D) {
    __shared__ float wts[64];
    const int t = blockIdx.x, site = blockIdx.y, tid = threadIdx.x;
    const float* q = msg_query + static_cast<size_t>(site) * D;
    const float scale = rsqrtf(static_cast<float>(D));
    for (int s = 0; s < core_len; ++s) {
        const float* ks = key_stack + (static_cast<size_t>(s) * N + t) * D;
        float dot = 0.0f;
        for (int i = tid; i < D; i += 256) dot += ks[i] * q[i];
        dot = loop_block_sum256(dot);
        if (tid == 0) wts[s] = dot * scale;
        __syncthreads();
    }
    if (tid == 0) {
        float mx = wts[0];
        for (int s = 1; s < core_len; ++s) mx = fmaxf(mx, wts[s]);
        float sum = 0.0f;
        for (int s = 0; s < core_len; ++s) { wts[s] = expf(wts[s] - mx); sum += wts[s]; }
        const float inv = 1.0f / sum;
        for (int s = 0; s < core_len; ++s) wts[s] *= inv;
    }
    __syncthreads();
    float* dst = (site == 0 ? out_attn : out_ffn) + static_cast<size_t>(t) * D;
    for (int i = tid; i < D; i += 256) {
        float acc = 0.0f;
        for (int s = 0; s < core_len; ++s) acc += wts[s] * prev_states[(static_cast<size_t>(s) * N + t) * D + i];
        dst[i] = acc;
    }
}

__global__ void loop_gate_prep_kernel(const float* __restrict__ x, const float* __restrict__ msg, float* __restrict__ cat, int D) {
    const int t = blockIdx.x, which = blockIdx.y, tid = threadIdx.x;
    const float* xr = (which == 0 ? x : msg) + static_cast<size_t>(t) * D;
    float* yr = cat + static_cast<size_t>(t) * (2 * D) + static_cast<size_t>(which) * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) ss += xr[i] * xr[i];
    ss = loop_block_sum256(ss);
    const float inv = rsqrtf(ss / static_cast<float>(D) + 1e-6f);
    for (int i = tid; i < D; i += 256) yr[i] = xr[i] * inv;
}

__global__ void loop_gate_apply_kernel(const float* __restrict__ x, const float* __restrict__ msg,
                                       const float* __restrict__ gain_pre, const float* __restrict__ forget_pre,
                                       float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = x[i];
    const float g = tanhf(gain_pre[i]);
    const float f = tanhf(forget_pre[i]);
    out[i] = (xv - f * xv) + g * msg[i];
}
}  // namespace

void loop_rms_stack(const float* src, float* dst, int rows, int D, cudaStream_t s) {
    if (rows > 0) loop_rms_stack_kernel<<<rows, 256, 0, s>>>(src, dst, D);
}
void loop_depth_read(const float* prev_states, const float* key_stack, const float* msg_query, float* out_attn, float* out_ffn, int core_len, int N, int D, cudaStream_t s) {
    if (N > 0 && core_len > 0) loop_depth_read_kernel<<<dim3(N, 2), 256, 0, s>>>(prev_states, key_stack, msg_query, out_attn, out_ffn, core_len, N, D);
}
void loop_gate_prep(const float* x, const float* msg, float* cat, int N, int D, cudaStream_t s) {
    if (N > 0) loop_gate_prep_kernel<<<dim3(N, 2), 256, 0, s>>>(x, msg, cat, D);
}
void loop_gate_apply(const float* x, const float* msg, const float* gain_pre, const float* forget_pre, float* out, int n, cudaStream_t s) {
    if (n > 0) loop_gate_apply_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, msg, gain_pre, forget_pre, out, n);
}

}  // namespace strata::ling32::gpu
