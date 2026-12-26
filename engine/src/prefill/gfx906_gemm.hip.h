// gfx906 (Vega 20) FP16-input / FP32-output GEMM on v_dot2_f32_f16, no matrix cores.
//   Y[T, N] (fp32, row stride ldy) = X[T, K] (fp16, row stride K) . W[N, K]^T (fp16, row stride K)
// Both operands are K-contiguous (the layout of Strata's prefill: cublasGemmEx(OP_T, OP_N, N, T, K, W, X)).
// Tile BT x BN of outputs per 256-thread workgroup, K in steps of 32 (16 half2 pairs), LDS double buffered, one
// barrier per step, the next step's global loads issued before the current step's math.  LDS holds both tiles as
// [k-pair][row] dwords (a half2 of two consecutive K), so a thread reads 4 rows of one k-pair with one ds_read_b128
// and every v_dot2 takes a whole register of each operand.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace gfx906_gemm {

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx1030__) || defined(__gfx1100__)
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2_t, a), __builtin_bit_cast(h2_t, b), c, false);
#else
    h2_t x = __builtin_bit_cast(h2_t, a), y = __builtin_bit_cast(h2_t, b);
    return c + (float) x[0] * (float) y[0] + (float) x[1] * (float) y[1];
#endif
}

// TM x TN outputs per thread as (TM/4) x (TN/4) sub-blocks of 4 x 4, sub-blocks 64 rows / cols apart
// (BT = 16 * TM, BN = 16 * TN; 256 threads = 16 x 16).
template <int TM, int TN>
struct Cfg {
    static constexpr int BT = 16 * TM, BN = 16 * TN, KP = 16;   // KP k-pairs (32 K) per step
    static constexpr int LDS_X = KP * BT, LDS_W = KP * BN;      // dwords per buffer
};

// One 16-byte chunk (8 halfs = 4 k-pairs) of a row per lane and load: rows r = 32 * (wave) + lane % 32 (+128 ...),
// k-chunk = 2 * j + lane / 32.  Half a wave writes 32 consecutive rows of one k-pair: 32 distinct banks.
template <int ROWS>
__device__ __forceinline__ void gload(const uint16_t* __restrict__ base, int64_t ld, int row0, int rows_valid, int k0,
                                      uint4 (&r)[ROWS / 64]) {
    const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
#pragma unroll
    for (int i = 0; i < ROWS / 64; ++i) {
        // chunk index i: rows block (i / 2), k-chunk pair (i % 2)
        const int rb = i >> 1, j = i & 1;
        int row = rb * 128 + w * 32 + (lane & 31);
        const int kc = 2 * j + (lane >> 5);
        int grow = row0 + row;
        if (grow >= rows_valid) grow = rows_valid - 1;
        r[i] = *(const uint4*) (base + (int64_t) grow * ld + k0 + kc * 8);
    }
}
template <int ROWS>
__device__ __forceinline__ void lstore(uint32_t* __restrict__ s, const uint4 (&r)[ROWS / 64]) {
    const int tid = threadIdx.x, lane = tid & 63, w = tid >> 6;
#pragma unroll
    for (int i = 0; i < ROWS / 64; ++i) {
        const int rb = i >> 1, j = i & 1;
        const int row = rb * 128 + w * 32 + (lane & 31);
        const int kc = 2 * j + (lane >> 5);
        s[(kc * 4 + 0) * ROWS + row] = r[i].x;
        s[(kc * 4 + 1) * ROWS + row] = r[i].y;
        s[(kc * 4 + 2) * ROWS + row] = r[i].z;
        s[(kc * 4 + 3) * ROWS + row] = r[i].w;
    }
}

// Workgroup -> output tile.  SW = 0: the 2-D grid as is (x: N tiles, y: T tiles).  SW > 0: a 1-D grid walked in
// groups of SW tile rows, N tiles outer inside a group, so the workgroups resident together share W tiles in L2.
template <int SW>
__device__ __forceinline__ void tile_of(int BT, int BN, int T, int N, int& t0, int& n0) {
    if constexpr (SW == 0) {
        t0 = blockIdx.y * BT; n0 = blockIdx.x * BN;
    } else {
        const int ntt = (T + BT - 1) / BT, ntn = (N + BN - 1) / BN;
        const int id = blockIdx.x, per = SW * ntn, g = id / per, f = g * SW;
        const int gs = ntt - f < SW ? ntt - f : SW, r = id - g * per;
        t0 = (f + r % gs) * BT; n0 = (r / gs) * BN;
    }
}

// R registers of 4 rows each (sub-blocks 64 apart) of one k-pair row of LDS
template <int R, int ROWS>
__device__ __forceinline__ void frag(const uint32_t* __restrict__ p, int t, uint32_t (&r)[R]) {
#pragma unroll
    for (int s = 0; s < R / 4; ++s) {
        const uint4 v = *(const uint4*) (p + s * 64 + t * 4);
        r[4 * s + 0] = v.x; r[4 * s + 1] = v.y; r[4 * s + 2] = v.z; r[4 * s + 3] = v.w;
    }
}

// ADD: Y += product (beta = 1) instead of Y = product
// PF: the next k-pair's fragments read while the current one is multiplied (two register sets).  PF = false: one set,
// fewer registers (the 8 x 8 tile then fits two waves per SIMD without spilling) and the other wave hides the latency.
template <int TM, int TN, int ILV, bool ADD = false, int SW = 0, bool PF = true>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(TM * TN > 64 ? 1 : 2, TM * TN > 64 ? 1 : 2)))
void gemm_f16_dot2(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y, int T,
                   int N, int K, int ldy) {
    using C = Cfg<TM, TN>;
    static_assert(C::BT % 128 == 0 || C::BT == 64, "BT");
    __shared__ __attribute__((aligned(16))) uint32_t sx[2][C::LDS_X];
    __shared__ __attribute__((aligned(16))) uint32_t sw[2][C::LDS_W];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int t0, n0;
    tile_of<SW>(C::BT, C::BN, T, N, t0, n0);
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    uint4 rx[C::BT / 64 > 0 ? C::BT / 64 : 1], rw[C::BN / 64];
    gload<C::BT>(X, K, t0, T, 0, rx);
    gload<C::BN>(W, K, n0, N, 0, rw);
    lstore<C::BT>(sx[0], rx);
    lstore<C::BN>(sw[0], rw);
    __syncthreads();
    const int nk = K / 32;
    int buf = 0;
    for (int kt = 0; kt < nk; ++kt) {
        const bool more = kt + 1 < nk;
        if (more) {
            gload<C::BT>(X, K, t0, T, (kt + 1) * 32, rx);
            gload<C::BN>(W, K, n0, N, (kt + 1) * 32, rw);
        }
        const uint32_t* px = sx[buf];
        const uint32_t* pw = sw[buf];
        if constexpr (!PF) {
#pragma unroll 2
            for (int kp = 0; kp < C::KP; ++kp) {
                uint32_t a[TM], b[TN];
                frag<TM, C::BT>(px + kp * C::BT, ty, a);
                frag<TN, C::BN>(pw + kp * C::BN, tx, b);
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = dot2(a[i], b[j], acc[i][j]);
            }
        } else {
        uint32_t a0[TM], b0[TN], a1[TM], b1[TN];
        frag<TM, C::BT>(px, ty, a0);
        frag<TN, C::BN>(pw, tx, b0);
#pragma unroll 1
        for (int kp = 0; kp < C::KP; kp += 2) {
            frag<TM, C::BT>(px + (kp + 1) * C::BT, ty, a1);
            frag<TN, C::BN>(pw + (kp + 1) * C::BN, tx, b1);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = dot2(a0[i], b0[j], acc[i][j]);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
            if (kp + 2 < C::KP) {
                frag<TM, C::BT>(px + (kp + 2) * C::BT, ty, a0);
                frag<TN, C::BN>(pw + (kp + 2) * C::BN, tx, b0);
            }
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = dot2(a1[i], b1[j], acc[i][j]);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
        }
        }
        if (more) {
            lstore<C::BT>(sx[buf ^ 1], rx);
            lstore<C::BN>(sw[buf ^ 1], rw);
        }
        __syncthreads();
        buf ^= 1;
    }
#pragma unroll
    for (int si = 0; si < TM / 4; ++si)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = t0 + si * 64 + ty * 4 + i;
            if (t >= T) continue;
            float* yr = Y + (int64_t) t * ldy + n0;
#pragma unroll
            for (int sj = 0; sj < TN / 4; ++sj) {
                const int c = sj * 64 + tx * 4;
                if (n0 + c + 3 < N) {
                    float4 v = make_float4(acc[si * 4 + i][sj * 4 + 0], acc[si * 4 + i][sj * 4 + 1],
                                           acc[si * 4 + i][sj * 4 + 2], acc[si * 4 + i][sj * 4 + 3]);
                    if constexpr (ADD) {
                        const float4 o = *(const float4*) (yr + c);
                        v.x += o.x; v.y += o.y; v.z += o.z; v.w += o.w;
                    }
                    *(float4*) (yr + c) = v;
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        if (n0 + c + q < N) {
                            if constexpr (ADD) yr[c + q] += acc[si * 4 + i][sj * 4 + q];
                            else yr[c + q] = acc[si * 4 + i][sj * 4 + q];
                        }
                }
            }
        }
}

template <int TM, int TN, int ILV = 0, bool ADD = false, int SW = 0, bool PF = true>
inline hipError_t launch(const uint16_t* X, const uint16_t* W, float* Y, int T, int N, int K, int ldy,
                         hipStream_t st) {
    using C = Cfg<TM, TN>;
    dim3 grid((N + C::BN - 1) / C::BN, (T + C::BT - 1) / C::BT);
    if (SW > 0) grid = dim3(grid.x * grid.y, 1);
    hipLaunchKernelGGL((gemm_f16_dot2<TM, TN, ILV, ADD, SW, PF>), grid, dim3(256), 0, st, X, W, Y, T, N, K, ldy);
    return hipGetLastError();
}

// ---- W8A8 on v_dot4_i32_i8 ----------------------------------------------------------------------------------------
// Xq[T, K] / Wq[N, K] int8 (row stride K), scales per row and per block of KB values (KB = 64: sx[K/64][T],
// sw[K/64][N]; KB = 0: one scale per row, sx[T], sw[N]).  The tile machinery of the FP16 kernel with 4 int8 per dword:
// a K step is 64 values, 16 dwords per row.  Block scales: an int32 sum per step, folded into the fp32 sum with
// sx * sw; row scales: int32 sums over all of K (|sum| <= 127 * 127 * K < 2^31 for K <= 133 000), scaled at the end.
__device__ __forceinline__ int dot4(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sdot4((int) a, (int) b, c, false);
}

// PF as in gemm_f16_dot2: false = one fragment register set, two waves per SIMD (row scales only)
template <int TM, int TN, int KB, int ILV, int SW = 0, bool PF = true>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(PF ? 1 : 2, PF ? 1 : 2)))
void gemm_i8_dot4(const int8_t* __restrict__ Xq, const float* __restrict__ sxv, const int8_t* __restrict__ Wq,
                  const float* __restrict__ swv, float* __restrict__ Y, int T, int N, int K, int ldy, int ldsx,
                  int ldsw, int ksplit, int ldq) {   // ldq: bytes from one int8 row to the next, both operands
    using C = Cfg<TM, TN>;
    __shared__ __attribute__((aligned(16))) uint32_t sx[2][C::LDS_X];
    __shared__ __attribute__((aligned(16))) uint32_t sw[2][C::LDS_W];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    int t0, n0;
    tile_of<SW>(C::BT, C::BN, T, N, t0, n0);
    const uint16_t* X16 = (const uint16_t*) Xq;
    const uint16_t* W16 = (const uint16_t*) Wq;
    const int ld16 = ldq / 2;
    float acc[KB ? TM : 1][KB ? TN : 1];
    int isum[TM][TN];
    if constexpr (KB != 0) {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) isum[i][j] = 0;
    // ksplit > 1 (row scales only): the grid's z splits K, this workgroup adds the int32 sums of its K steps to Y's words
    // (zeroed before, scaled after: launch_i8); every output is the same integer sum, so the same bits as one workgroup
    const int nk_all = K / 64;
    const int kt0 = ksplit > 1 ? (int) ((int64_t) nk_all * (int) blockIdx.z / ksplit) : 0;
    const int nk = ksplit > 1 ? (int) ((int64_t) nk_all * ((int) blockIdx.z + 1) / ksplit) : nk_all;
    uint4 rx[C::BT / 64], rw[C::BN / 64];
    gload<C::BT>(X16, ld16, t0, T, kt0 * 32, rx);
    gload<C::BN>(W16, ld16, n0, N, kt0 * 32, rw);
    lstore<C::BT>(sx[0], rx);
    lstore<C::BN>(sw[0], rw);
    __syncthreads();
    int buf = 0;
    for (int kt = kt0; kt < nk; ++kt) {
        const bool more = kt + 1 < nk;
        if (more) {
            gload<C::BT>(X16, ld16, t0, T, (kt + 1) * 32, rx);
            gload<C::BN>(W16, ld16, n0, N, (kt + 1) * 32, rw);
        }
        float fx[KB ? TM : 1], fw[KB ? TN : 1];
        if constexpr (KB != 0) {   // this step's scales (rows / cols past the end read a clamped row: never stored)
#pragma unroll
            for (int s = 0; s < TM / 4; ++s) {
                int r = t0 + s * 64 + ty * 4;   // ldsx: T rounded up to 4; rows past it are never stored
                if (r >= ldsx) r = 0;
                const float4 v = *(const float4*) (sxv + (int64_t) kt * ldsx + r);
                fx[4 * s] = v.x; fx[4 * s + 1] = v.y; fx[4 * s + 2] = v.z; fx[4 * s + 3] = v.w;
            }
#pragma unroll
            for (int s = 0; s < TN / 4; ++s) {
                int c = n0 + s * 64 + tx * 4;
                if (c >= ldsw) c = 0;
                const float4 v = *(const float4*) (swv + (int64_t) kt * ldsw + c);
                fw[4 * s] = v.x; fw[4 * s + 1] = v.y; fw[4 * s + 2] = v.z; fw[4 * s + 3] = v.w;
            }
        }
        const uint32_t* px = sx[buf];
        const uint32_t* pw = sw[buf];
        if constexpr (!PF) {
#pragma unroll 2
            for (int kp = 0; kp < C::KP; ++kp) {
                uint32_t a[TM], b[TN];
                frag<TM, C::BT>(px + kp * C::BT, ty, a);
                frag<TN, C::BN>(pw + kp * C::BN, tx, b);
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) isum[i][j] = dot4(a[i], b[j], isum[i][j]);
            }
        } else {
        uint32_t a0[TM], b0[TN], a1[TM], b1[TN];
        frag<TM, C::BT>(px, ty, a0);
        frag<TN, C::BN>(pw, tx, b0);
#pragma unroll 1
        for (int kp = 0; kp < C::KP; kp += 2) {
            frag<TM, C::BT>(px + (kp + 1) * C::BT, ty, a1);
            frag<TN, C::BN>(pw + (kp + 1) * C::BN, tx, b1);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) isum[i][j] = dot4(a0[i], b0[j], isum[i][j]);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
            if (kp + 2 < C::KP) {
                frag<TM, C::BT>(px + (kp + 2) * C::BT, ty, a0);
                frag<TN, C::BN>(pw + (kp + 2) * C::BN, tx, b0);
            }
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) isum[i][j] = dot4(a1[i], b1[j], isum[i][j]);
            if constexpr (ILV == 0) __builtin_amdgcn_sched_barrier(0);   // ILV 1: the compiler schedules freely
        }
        }
        if constexpr (KB != 0) {
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = __builtin_fmaf((float) isum[i][j], fx[i] * fw[j], acc[i][j]);
                    isum[i][j] = 0;
                }
        }
        if (more) {
            lstore<C::BT>(sx[buf ^ 1], rx);
            lstore<C::BN>(sw[buf ^ 1], rw);
        }
        __syncthreads();
        buf ^= 1;
    }
    if constexpr (KB == 0) {
        if (ksplit > 1) {   // the partial sums into Y's words (launch_i8 zeroed them and scales them after)
#pragma unroll
            for (int si = 0; si < TM / 4; ++si)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int t = t0 + si * 64 + ty * 4 + i;
                    if (t >= T) continue;
                    int* yr = (int*) (Y + (int64_t) t * ldy + n0);
#pragma unroll
                    for (int sj = 0; sj < TN / 4; ++sj)
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int c = sj * 64 + tx * 4 + q;
                            if (n0 + c < N) atomicAdd(yr + c, isum[si * 4 + i][sj * 4 + q]);
                        }
                }
            return;
        }
    }
    float fx[TM], fw[TN];
    if constexpr (KB == 0) {
#pragma unroll
        for (int s = 0; s < TM / 4; ++s)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = t0 + s * 64 + ty * 4 + i;
                fx[4 * s + i] = sxv[r < T ? r : T - 1];
            }
#pragma unroll
        for (int s = 0; s < TN / 4; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int c = n0 + s * 64 + tx * 4 + j;
                fw[4 * s + j] = swv[c < N ? c : N - 1];
            }
    }
#pragma unroll
    for (int si = 0; si < TM / 4; ++si)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = t0 + si * 64 + ty * 4 + i;
            if (t >= T) continue;
            float* yr = Y + (int64_t) t * ldy + n0;
#pragma unroll
            for (int sj = 0; sj < TN / 4; ++sj) {
                const int c = sj * 64 + tx * 4;
                float v[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int ii = si * 4 + i, jj = sj * 4 + q;
                    if constexpr (KB != 0) v[q] = acc[ii][jj];
                    else v[q] = (float) isum[ii][jj] * fx[ii] * fw[jj];
                }
                if (n0 + c + 3 < N) {
                    *(float4*) (yr + c) = make_float4(v[0], v[1], v[2], v[3]);
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        if (n0 + c + q < N) yr[c + q] = v[q];
                }
            }
        }
}

// FP16 rows -> int8 with one scale per row (KB = 0; one 256-thread block per row) or per block of 64 values
// (KB = 64; one thread per block, scales stored [K/64][rows]).  Symmetric, round to nearest, scale = amax / 127.
template <int KB>
__global__ void quant_i8(const uint16_t* __restrict__ X, int rows, int K, int8_t* __restrict__ Q, float* __restrict__ S,
                         int lds) {
    if constexpr (KB == 64) {
        const int64_t g = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        const int nb = K / 64;
        if (g >= (int64_t) rows * nb) return;
        const int r = (int) (g / nb), kb = (int) (g % nb);
        const uint4* src = (const uint4*) (X + (int64_t) r * K + kb * 64);
        float v[64];
        float amax = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 u = src[c];
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const h2_t h = __builtin_bit_cast(h2_t, w[q]);
                v[c * 8 + q * 2] = (float) h[0];
                v[c * 8 + q * 2 + 1] = (float) h[1];
            }
        }
#pragma unroll
        for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const float d = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t p = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) p |= ((uint32_t) (uint8_t) (int8_t) __float2int_rn(v[4 * i + q] * id)) << (8 * q);
            o[i] = p;
        }
        uint4* dst = (uint4*) (Q + (int64_t) r * K + kb * 64);
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = make_uint4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
        S[(int64_t) kb * lds + r] = d;
    } else {
        __shared__ float red[256];
        const int r = blockIdx.x;
        const uint16_t* src = X + (int64_t) r * K;
        float amax = 0.0f;
        for (int k = threadIdx.x * 2; k < K; k += 512) {
            const h2_t h = __builtin_bit_cast(h2_t, *(const uint32_t*) (src + k));
            amax = fmaxf(amax, fmaxf(fabsf((float) h[0]), fabsf((float) h[1])));
        }
        red[threadIdx.x] = amax;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
            __syncthreads();
        }
        amax = red[0];
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int k = threadIdx.x * 2; k < K; k += 512) {
            const h2_t h = __builtin_bit_cast(h2_t, *(const uint32_t*) (src + k));
            const int a = __float2int_rn((float) h[0] * id), b = __float2int_rn((float) h[1] * id);
            *(uint16_t*) (Q + (int64_t) r * K + k) = (uint16_t) ((uint8_t) a | ((uint32_t) (uint8_t) b << 8));
        }
        if (threadIdx.x == 0) S[r] = amax / 127.0f;
    }
}

// the split-K form's prologue and epilogue: Y's [T, N] words zeroed as int32 sums, and the sums scaled in place with the
// expression of the kernel's own epilogue ((float) sum * sx * sw)
__global__ void i8_split_zero(float* __restrict__ Y, int T, int N, int ldy) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * N) return;
    *(int*) (Y + (i / N) * (int64_t) ldy + i % N) = 0;
}
__global__ void i8_split_scale(float* __restrict__ Y, const float* __restrict__ sxv, const float* __restrict__ swv, int T,
                               int N, int ldy) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * N) return;
    const int t = (int) (i / N), c = (int) (i % N);
    float* y = Y + (int64_t) t * ldy + c;
    *y = (float) *(const int*) y * sxv[t] * swv[c];
}
// ksplit > 1 (KB = 0, SW = 0 only): K in ksplit parts, one grid layer each, for a product whose output tiles alone leave most of
// the card idle (320 x 204 x 10240: 6 workgroups of 160 K steps on 60 CUs); the same bits as ksplit = 1
template <int TM, int TN, int KB, int ILV = 0, int SW = 0, bool PF = true>
inline hipError_t launch_i8k(const int8_t* Xq, const float* sx, const int8_t* Wq, const float* sw, float* Y, int T,
                             int N, int K, int ldy, hipStream_t st, int ksplit, int ldq = 0) {
    const int ldsx = (T + 3) & ~3, ldsw = (N + 3) & ~3;
    using C = Cfg<TM, TN>;
    dim3 grid((N + C::BN - 1) / C::BN, (T + C::BT - 1) / C::BT);
    if (SW > 0) grid = dim3(grid.x * grid.y, 1);
    if (KB != 0 || SW > 0 || ksplit < 1) ksplit = 1;
    const unsigned cells = (unsigned) (((int64_t) T * N + 255) / 256);
    if (ksplit > 1) {
        grid.z = (unsigned) ksplit;
        hipLaunchKernelGGL(i8_split_zero, dim3(cells), dim3(256), 0, st, Y, T, N, ldy);
    }
    hipLaunchKernelGGL((gemm_i8_dot4<TM, TN, KB, ILV, SW, PF>), grid, dim3(256), 0, st, Xq, sx, Wq, sw, Y, T, N, K, ldy, ldsx, ldsw, ksplit, ldq > 0 ? ldq : K);
    if (ksplit > 1) hipLaunchKernelGGL(i8_split_scale, dim3(cells), dim3(256), 0, st, Y, sx, sw, T, N, ldy);
    return hipGetLastError();
}
template <int TM, int TN, int KB, int ILV = 0, int SW = 0, bool PF = true>
inline hipError_t launch_i8(const int8_t* Xq, const float* sx, const int8_t* Wq, const float* sw, float* Y, int T,
                            int N, int K, int ldy, hipStream_t st) {
    return launch_i8k<TM, TN, KB, ILV, SW, PF>(Xq, sx, Wq, sw, Y, T, N, K, ldy, st, 1);
}
template <int KB>
// S: K/64 x ((rows + 3) & ~3) floats for KB = 64, rows floats for KB = 0
inline hipError_t quantize(const uint16_t* X, int rows, int K, int8_t* Q, float* S, hipStream_t st) {
    const int lds = (rows + 3) & ~3;
    if (KB == 64) {
        const int64_t n = (int64_t) rows * (K / 64);
        hipLaunchKernelGGL((quant_i8<64>), dim3((unsigned) ((n + 127) / 128)), dim3(128), 0, st, X, rows, K, Q, S, lds);
    } else {
        hipLaunchKernelGGL((quant_i8<0>), dim3(rows), dim3(256), 0, st, X, rows, K, Q, S, lds);
    }
    return hipGetLastError();
}

}  // namespace gfx906_gemm
