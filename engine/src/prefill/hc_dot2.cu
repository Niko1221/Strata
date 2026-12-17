// src/prefill/hc_dot2.cu - the hyper-connection read's projections on v_dot2_f32_f16 tiles for gfx103x (include/strata/prefill/hc_dot2.hpp).
//
// The tile is hix2's dense GEMM (kernels/hip/hix2_dense_gemm.h, the non-WMMA branch) cut down to what these shapes need: BM tokens x BN
// weight rows a block, BK halves of K a stage, each thread TM x TN outputs at rows ty + TY i and columns tx + TX j; 16-byte chunks of K
// staged through registers into a double-buffered LDS tile whose chunk index is XORed with the row (so a quarter-wave reading 16 rows
// at the same k spreads over the banks), and every fragment read is one 16-byte LDS read feeding four v_dot2_f32_f16.  Global loads are
// raw buffer loads (one VGPR offset each); a block's rows past the end are clamped to the last row and never stored.
#include "strata/prefill/hc_dot2.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#define HCD2_BODY 1   // the kernels' bodies: gfx103x device passes (and the host pass); an empty kernel elsewhere
#else
#define HCD2_BODY 0
#endif

namespace strata::prefill {
namespace {

constexpr int kHc = 4;   // hyper-connection streams (every model with these tensors)
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
typedef _Float16 h2v __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2v, a), __builtin_bit_cast(h2v, b), c, false);
}
// what the rocBLAS FP16 output holds once widened (round to nearest even, overflow to inf)
__device__ __forceinline__ float r16(float v) { return __half2float(__float2half_rn(v)); }
__device__ __forceinline__ uint16_t hf_bits(float f) { return __half_as_ushort(__float2half_rn(f)); }
// kernels.cu's hf_sat without the STRATA_F16_RANGE note
__device__ __forceinline__ uint16_t hf_sat_bits(float f) { return hf_bits(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }   // kernels.cu's

template <int BM_, int BN_, int BK_, int TM_, int TN_, int SRP_>
struct Td {
    static constexpr int BM = BM_, BN = BN_, BK = BK_, TM = TM_, TN = TN_, SRP = SRP_;
    static constexpr int TX = BN / TN, TY = BM / TM, T = TX * TY;
    static constexpr int CPR = BK / 8;                          // 16-byte chunks per row of a stage
    static constexpr int A_CH = BM * CPR, B_CH = BN * CPR;
    static constexpr int A_PER_T = (A_CH + T - 1) / T, B_PER_T = (B_CH + T - 1) / T;
    static constexpr int A_BYTES = BM * BK * 2, STAGE = (BM + BN) * BK * 2;
    static constexpr int LDS = 2 * STAGE;
    static_assert(CPR == 4 || CPR == 8, "BK 32 or 64");
    static_assert(BM % TM == 0 && BN % TN == 0 && T % 32 == 0 && T <= 256, "block shape");
    static_assert(TY % SRP == 0 && TX % SRP == 0 && (TY / SRP) % CPR == 0 && (TX / SRP) % CPR == 0,
                  "all of a thread's rows share its swizzle");
    static_assert(LDS <= 65536, "LDS");
};
using Down64x64 = Td<64, 64, 64, 8, 4, 1>;    // hix2 D64x64
using Down32x64 = Td<32, 64, 64, 4, 4, 1>;    // hix2 D32x64
using Down64x128 = Td<64, 128, 64, 8, 8, 1>;  // hix2 D64x128 (KSTEP 8 here)
using Up64x64k64 = Td<64, 64, 64, 8, 4, 1>;   // the D64x64 shape over K = hc_lr
using Up64x64 = Td<64, 64, 32, 8, 4, 2>;      // hix2 HcUp64x64
using Up32x64 = Td<32, 64, 32, 4, 4, 2>;      // hix2 HcUp32x64

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short) 0, (int) bytes, 0x31014000);   // gfx10 raw buffer
}
__device__ __forceinline__ int swz_off(int r, int kc, int ld_bytes, int srp, int cpr) {
    return r * ld_bytes + ((kc ^ ((r / srp) & (cpr - 1))) << 4);
}

// acc[i][j] += sum over k tiles [kt0, kt1) of A[m0 + ty + TY i, k] B[n0 + tx + TX j, k]; aoff / boff: byte offsets of each thread's
// chunks at k = 0 (rows already clamped).  Ends with every thread past its last LDS read of the stage buffers.
template <class P>
__device__ __forceinline__ void tile_loop(char* lds, const __amdgpu_buffer_rsrc_t& ra_, const uint32_t (&aoff)[P::A_PER_T],
                                          const __amdgpu_buffer_rsrc_t& rb_, const uint32_t (&boff)[P::B_PER_T], int nk,
                                          float (&acc)[P::TM][P::TN]) {
    const int tid = (int) threadIdx.x, tx = tid % P::TX, ty = tid / P::TX;
    const int swa = (ty / P::SRP) & (P::CPR - 1), swb = (tx / P::SRP) & (P::CPR - 1);
    u32x4 ra[P::A_PER_T], rb[P::B_PER_T];
    auto gload = [&](int kt) {
        const int kb = kt * P::BK * 2;
#pragma unroll
        for (int v = 0; v < P::A_PER_T; ++v)
            if (P::A_PER_T * P::T == P::A_CH || tid + v * P::T < P::A_CH)
                ra[v] = __builtin_amdgcn_raw_buffer_load_b128(ra_, aoff[v], kb, 0);
#pragma unroll
        for (int v = 0; v < P::B_PER_T; ++v)
            if (P::B_PER_T * P::T == P::B_CH || tid + v * P::T < P::B_CH)
                rb[v] = __builtin_amdgcn_raw_buffer_load_b128(rb_, boff[v], kb, 0);
    };
    auto lstore = [&](int buf) {
        char* as = lds + buf * P::STAGE;
        char* bs = as + P::A_BYTES;
#pragma unroll
        for (int v = 0; v < P::A_PER_T; ++v) {
            const int c = tid + v * P::T;
            if (P::A_PER_T * P::T == P::A_CH || c < P::A_CH)
                *reinterpret_cast<u32x4*>(as + swz_off(c / P::CPR, c % P::CPR, P::BK * 2, P::SRP, P::CPR)) = ra[v];
        }
#pragma unroll
        for (int v = 0; v < P::B_PER_T; ++v) {
            const int c = tid + v * P::T;
            if (P::B_PER_T * P::T == P::B_CH || c < P::B_CH)
                *reinterpret_cast<u32x4*>(bs + swz_off(c / P::CPR, c % P::CPR, P::BK * 2, P::SRP, P::CPR)) = rb[v];
        }
    };
    auto compute = [&](int buf) {
        const char* as = lds + buf * P::STAGE;
        const char* bs = as + P::A_BYTES;
#pragma unroll 1
        for (int kc = 0; kc < P::CPR; ++kc) {
            u32x4 af[P::TM], bf[P::TN];
#pragma unroll
            for (int i = 0; i < P::TM; ++i)
                af[i] = *reinterpret_cast<const u32x4*>(as + (ty + P::TY * i) * P::BK * 2 + ((kc ^ swa) << 4));
#pragma unroll
            for (int j = 0; j < P::TN; ++j)
                bf[j] = *reinterpret_cast<const u32x4*>(bs + (tx + P::TX * j) * P::BK * 2 + ((kc ^ swb) << 4));
#pragma unroll
            for (int i = 0; i < P::TM; ++i)
#pragma unroll
                for (int j = 0; j < P::TN; ++j) {
                    float a = acc[i][j];
                    a = dot2(af[i][0], bf[j][0], a);
                    a = dot2(af[i][1], bf[j][1], a);
                    a = dot2(af[i][2], bf[j][2], a);
                    a = dot2(af[i][3], bf[j][3], a);
                    acc[i][j] = a;
                }
        }
    };
    gload(0);
    lstore(0);
    __syncthreads();
    int kt = 0;
    for (; kt + 2 < nk; kt += 2) {
        gload(kt + 1);
        compute(0);
        lstore(1);
        __syncthreads();
        gload(kt + 2);
        compute(1);
        lstore(0);
        __syncthreads();
    }
    if (kt + 1 < nk) {
        gload(kt + 1);
        compute(0);
        lstore(1);
        __syncthreads();
        compute(1);
    } else {
        compute(0);
    }
}

template <class P>
__device__ __forceinline__ void row_offsets(uint32_t (&off)[P::A_PER_T > P::B_PER_T ? P::A_PER_T : P::B_PER_T], int per_t,
                                            int rows, int r0, int nrows, int64_t ld) {
    const int tid = (int) threadIdx.x;
    for (int v = 0; v < per_t; ++v) {
        const int c = tid + v * P::T;
        const int row = c / P::CPR < rows - 1 ? c / P::CPR : rows - 1;
        const int g = r0 + row < nrows - 1 ? r0 + row : nrows - 1;
        off[v] = (uint32_t) (((int64_t) g * ld + (c % P::CPR) * 8) * 2);
    }
}

// lo16 = hf_sat(silu(r16(x16 . w16^T) / 4)): gr_silu's arithmetic on the value the FP16 GEMM output holds
template <class P>
__global__ void __launch_bounds__(P::T) hc_down_silu_kernel(const uint16_t* __restrict__ X, int64_t ldx, const uint16_t* __restrict__ W,
                                                            uint16_t* __restrict__ lo16, int M, int N, int K) {
#if HCD2_BODY
    __shared__ __attribute__((aligned(16))) char lds[P::LDS];
    const int n0 = (int) blockIdx.x * P::BN, m0 = (int) blockIdx.y * P::BM;   // the weight tiles of one token tile are neighbours
    constexpr int PM = P::A_PER_T > P::B_PER_T ? P::A_PER_T : P::B_PER_T;
    uint32_t ao[PM], bo[PM];
    row_offsets<P>(ao, P::A_PER_T, P::BM, m0, M, ldx);
    row_offsets<P>(bo, P::B_PER_T, P::BN, n0, N, K);
    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
#pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) aoff[v] = ao[v];
#pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) boff[v] = bo[v];
    float acc[P::TM][P::TN];
#pragma unroll
    for (int i = 0; i < P::TM; ++i)
#pragma unroll
        for (int j = 0; j < P::TN; ++j) acc[i][j] = 0.0f;
    tile_loop<P>(lds, rsrc(X, (uint32_t) ((int64_t) M * ldx * 2)), aoff, rsrc(W, (uint32_t) ((int64_t) N * K * 2)), boff,
                 K / P::BK, acc);
    const int tid = (int) threadIdx.x, tx = tid % P::TX, ty = tid / P::TX;
#pragma unroll
    for (int i = 0; i < P::TM; ++i) {
        const int row = m0 + ty + P::TY * i;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < P::TN; ++j) {
            const int col = n0 + tx + P::TX * j;
            if (col >= N) continue;
            const float x = r16(acc[i][j]) / (float) kHc;
            const float v = x / (1.0f + __expf(-x));
            lo16[(int64_t) row * N + col] = hf_sat_bits(v);
        }
    }
#endif
}

// gr_mix_r with the up projection as its prologue: for c = 0..3 the block's accumulators are this tile of stream c's columns
// (W rows c*n + n0 ..), then s = fmaf(R * rs * w_norm, sigmoid(r16(acc)), s) exactly as gr_mix_r_kernel in the same c order
template <class P>
__global__ void __launch_bounds__(P::T) hc_upmix_kernel(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ W,
                                                        const float* __restrict__ R, const float* __restrict__ rs,
                                                        const float* __restrict__ wn, float* __restrict__ mixed,
                                                        uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int M, int N,
                                                        int K) {
#if HCD2_BODY
    __shared__ __attribute__((aligned(16))) char lds[P::LDS];
    const int n0 = (int) blockIdx.x * P::BN, m0 = (int) blockIdx.y * P::BM;
    constexpr int PM = P::A_PER_T > P::B_PER_T ? P::A_PER_T : P::B_PER_T;
    uint32_t ao[PM], bo[PM];
    row_offsets<P>(ao, P::A_PER_T, P::BM, m0, M, K);
    row_offsets<P>(bo, P::B_PER_T, P::BN, n0, N, K);
    uint32_t aoff[P::A_PER_T], boff[P::B_PER_T];
#pragma unroll
    for (int v = 0; v < P::A_PER_T; ++v) aoff[v] = ao[v];
#pragma unroll
    for (int v = 0; v < P::B_PER_T; ++v) boff[v] = bo[v];
    const int tid = (int) threadIdx.x, tx = tid % P::TX, ty = tid / P::TX;
    const int64_t D = (int64_t) kHc * N;
    const __amdgpu_buffer_rsrc_t ra = rsrc(lo16, (uint32_t) ((int64_t) M * K * 2));
    float s[P::TM][P::TN];
#pragma unroll
    for (int i = 0; i < P::TM; ++i)
#pragma unroll
        for (int j = 0; j < P::TN; ++j) s[i][j] = 0.0f;
#pragma unroll 1
    for (int c = 0; c < kHc; ++c) {
        float acc[P::TM][P::TN];
#pragma unroll
        for (int i = 0; i < P::TM; ++i)
#pragma unroll
            for (int j = 0; j < P::TN; ++j) acc[i][j] = 0.0f;
        tile_loop<P>(lds, ra, aoff, rsrc(W + (int64_t) c * N * K, (uint32_t) ((int64_t) N * K * 2)), boff, K / P::BK, acc);
#pragma unroll
        for (int i = 0; i < P::TM; ++i) {
            const int row = m0 + ty + P::TY * i;
            if (row >= M) continue;
            const float rsv = rs[(int64_t) row * kHc + c];
#pragma unroll
            for (int j = 0; j < P::TN; ++j) {
                const int col = n0 + tx + P::TX * j;
                if (col >= N) continue;
                const float x = R[(int64_t) row * D + (int64_t) c * N + col] * rsv * wn[(int64_t) c * N + col];
                s[i][j] = fmaf(x, sigm(r16(acc[i][j])), s[i][j]);
            }
        }
        if (c + 1 < kHc) __syncthreads();   // the next stream's first stage overwrites buffer 0
    }
#pragma unroll
    for (int i = 0; i < P::TM; ++i) {
        const int row = m0 + ty + P::TY * i;
        if (row >= M) continue;
#pragma unroll
        for (int j = 0; j < P::TN; ++j) {
            const int col = n0 + tx + P::TX * j;
            if (col >= N) continue;
            float v = s[i][j];
            v /= (float) kHc;
            const int64_t o = (int64_t) row * N + col;
            mixed[o] = v;
            if (mixed16) mixed16[o] = hf_sat_bits(v);
            if (mixed_h) mixed_h[o] = hf_bits(v);
        }
    }
#endif
}

// inj[t, c] = r16(x16[t, :] . w16[c, :]) for NT tokens a block: each thread walks 16-byte chunks p = tid + 256 i, the four weight
// chunks loaded once for the NT rows; per (token, stream) a wave sum (xor 16..1) and the eight waves added in order
template <int NT>
__global__ void __launch_bounds__(256) hc_inj_kernel(const uint16_t* __restrict__ X, int64_t ldx, const uint16_t* __restrict__ W,
                                                     float* __restrict__ inj, int M, int K) {
#if HCD2_BODY
    __shared__ float part[8][NT * kHc];
    const int tid = (int) threadIdx.x, t0 = (int) blockIdx.x * NT;
    const int nv = K / 8;
    float acc[NT][kHc];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < kHc; ++c) acc[n][c] = 0.0f;
    const u32x4* w4 = reinterpret_cast<const u32x4*>(W);
    for (int p = tid; p < nv; p += 256) {
        u32x4 w[kHc];
#pragma unroll
        for (int c = 0; c < kHc; ++c) w[c] = w4[(int64_t) c * nv + p];
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int t = t0 + n < M ? t0 + n : M - 1;
            const u32x4 x = *reinterpret_cast<const u32x4*>(X + (int64_t) t * ldx + (int64_t) p * 8);
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                float a = acc[n][c];
                a = dot2(x[0], w[c][0], a);
                a = dot2(x[1], w[c][1], a);
                a = dot2(x[2], w[c][2], a);
                a = dot2(x[3], w[c][3], a);
                acc[n][c] = a;
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            float a = acc[n][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor(a, o, 32);
            if ((tid & 31) == 0) part[tid >> 5][n * kHc + c] = a;
        }
    __syncthreads();
    if (tid < NT * kHc && t0 + tid / kHc < M) {
        float a = part[0][tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) a += part[w][tid];
        inj[(int64_t) (t0 + tid / kHc) * kHc + tid % kHc] = r16(a);
    }
#endif
}

__global__ void w16_kernel(const uint16_t* __restrict__ s, uint16_t* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        d[i] = __half_as_ushort(__float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
    }
}

int env_int(const char* name) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : 0;
}
bool aligned16(const void* p) { return ((uintptr_t) p & 15u) == 0; }

template <class P>
bool launch_down(const uint16_t* x16, int64_t ldx, const uint16_t* w16, uint16_t* lo16, int64_t T, int64_t lr, int64_t K, hipStream_t s) {
    if (K % P::BK != 0 || T * ldx * 2 >= ((int64_t) 1 << 31) || lr * K * 2 >= ((int64_t) 1 << 31)) return false;
    const dim3 grid((unsigned) ((lr + P::BN - 1) / P::BN), (unsigned) ((T + P::BM - 1) / P::BM));
    hc_down_silu_kernel<P><<<grid, P::T, 0, s>>>(x16, ldx, w16, lo16, (int) T, (int) lr, (int) K);
    return hipGetLastError() == hipSuccess;
}
template <class P>
bool launch_upmix(const uint16_t* lo16, const uint16_t* w16, const float* R, const float* rs, const float* wn, float* mixed,
                  uint16_t* mixed16, uint16_t* mixed_h, int64_t T, int64_t n, int64_t lr, hipStream_t s) {
    if (lr % P::BK != 0 || T * lr * 2 >= ((int64_t) 1 << 31) || n * lr * 2 >= ((int64_t) 1 << 31)) return false;
    const dim3 grid((unsigned) ((n + P::BN - 1) / P::BN), (unsigned) ((T + P::BM - 1) / P::BM));
    hc_upmix_kernel<P><<<grid, P::T, 0, s>>>(lo16, w16, R, rs, wn, mixed, mixed16, mixed_h, (int) T, (int) n, (int) lr);
    return hipGetLastError() == hipSuccess;
}

}  // namespace

int hc_down_dot2_mode() {
    static const int v = env_int("STRATA_HC_DOWN_DOT2");
    return v;
}
int hc_upmix_dot2_mode() {
    static const int v = env_int("STRATA_HC_UPMIX_DOT2");
    return v;
}
bool hc_inj_dot2_on() {
    static const bool v = env_int("STRATA_HC_INJ_DOT2") == 1;
    return v;
}
bool hc_dot2_device_ok() {
    static int ok[64] = {};   // per device: 0 not asked, 1 gfx103x, 2 no
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    if (ok[dev] == 0) {
        hipDeviceProp_t p;
        ok[dev] = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        (void) hipGetLastError();
    }
    return ok[dev] == 1;
}
bool hc_dot2_w16(const uint16_t* w_bf16, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0 || !hc_dot2_device_ok()) return false;
    w16_kernel<<<512, 256, 0, (hipStream_t) stream>>>(w_bf16, dst, n);
    return hipGetLastError() == hipSuccess;
}
bool hc_dot2_down_silu(const uint16_t* x16, int64_t ldx, const uint16_t* w16, uint16_t* lo16, int64_t T, int64_t lr, int64_t K,
                       int design, void* stream) {
    if (T <= 0 || lr <= 0 || ldx < K || ldx % 8 != 0 || !aligned16(x16) || !aligned16(w16) || !hc_dot2_device_ok()) return false;
    const hipStream_t s = (hipStream_t) stream;
    switch (design) {
    case 1:   // 64x64; a chunk under 256 tokens on 32x64 (more blocks for the few token tiles)
        return T < 256 ? launch_down<Down32x64>(x16, ldx, w16, lo16, T, lr, K, s) : launch_down<Down64x64>(x16, ldx, w16, lo16, T, lr, K, s);
    case 2: return launch_down<Down32x64>(x16, ldx, w16, lo16, T, lr, K, s);
    case 3: return launch_down<Down64x128>(x16, ldx, w16, lo16, T, lr, K, s);
    default: return false;
    }
}
bool hc_dot2_inject(const uint16_t* x16, int64_t ldx, const uint16_t* w16, float* inj, int64_t T, int64_t K, void* stream) {
    if (T <= 0 || K % 8 != 0 || ldx < K || ldx % 8 != 0 || !aligned16(x16) || !aligned16(w16) || !hc_dot2_device_ok()) return false;
    constexpr int NT = 4;
    hc_inj_kernel<NT><<<(unsigned) ((T + NT - 1) / NT), 256, 0, (hipStream_t) stream>>>(x16, ldx, w16, inj, (int) T, (int) K);
    return hipGetLastError() == hipSuccess;
}
bool hc_dot2_upmix(const uint16_t* lo16, const uint16_t* w16, const float* R, const float* rs, const float* w_norm, float* mixed,
                   uint16_t* mixed16, uint16_t* mixed_h, int64_t T, int64_t n, int64_t lr, int design, void* stream) {
    if (T <= 0 || n <= 0 || lr % 8 != 0 || !aligned16(lo16) || !aligned16(w16) || !hc_dot2_device_ok()) return false;
    const hipStream_t s = (hipStream_t) stream;
    switch (design) {
    case 1: return launch_upmix<Up64x64k64>(lo16, w16, R, rs, w_norm, mixed, mixed16, mixed_h, T, n, lr, s);
    case 2: return launch_upmix<Up32x64>(lo16, w16, R, rs, w_norm, mixed, mixed16, mixed_h, T, n, lr, s);
    case 3: return launch_upmix<Up64x64>(lo16, w16, R, rs, w_norm, mixed, mixed16, mixed_h, T, n, lr, s);
    default: return false;
    }
}

}  // namespace strata::prefill
