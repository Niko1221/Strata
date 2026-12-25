// src/prefill/mmq_dense_sm61.cuh - Pascal GP102 (sm_61) native INT8 DP4A dense prefill GEMM.
//
// Targets dense quantized prefill projections (GDN qkv/gate/out, QSA q/k/v/o, shared expert) on sm_61
// (GTX 1080 Ti: 45 TOPS INT8 IDP.4A.S8.S8 vs 11.3 TFLOPS FP32). Opt-in via STRATA_DENSE_MMQ=1.
//
// Design (BM=64, BN=128, BK=32, 256 threads, double-buffered ~15.5 KB smem, 2 CTAs/SM under 96 KB/SM):
// - Step 1: Quantize FP16 X[T_slice, K] into Gemm::scratch_ as int8_t Xq + float Xd (+ float Xs for Q4_K).
// - Step 2: Cooperative decode-on-load of quantized weights (IQ4_XS=23, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, Q8_0=8) into
//   padded, double-buffered int8x4 shared memory (0 bank conflicts). For IQ4_XS/IQ4_NL, iq4nl_raw + 2x prmt
//   (0x6420/0x7531) de-interleaves nibbles to contiguous int8x4 during load so the inner loop is pure
//   LDS.128 + __dp4a, flushing int32 -> float once per BK=32 sub-block.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq_sm61 {

namespace detail {

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

// Pure-register 16-entry kvalues_iq4nl LUT lookup -> interleaved int8x4 (t0, t1), then de-interleave
// to contiguous low-half [w0..w3] and high-half [w16..w19] matching block_q8_1 / contiguous Xq.
__device__ __forceinline__ void iq4nl_decode_pair(uint32_t q4, int& lo4, int& hi4) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    const uint32_t a0 = prmt(prmt(t0, t1, q4), prmt(t2, t3, qx), sel);
    const uint32_t a1 = prmt(prmt(t0, t1, q4 >> 16), prmt(t2, t3, qx >> 16), sel >> 16);
    lo4 = (int) prmt(a0, a1, 0x6420u);
    hi4 = (int) prmt(a0, a1, 0x7531u);
}

__device__ __forceinline__ uint32_t load_u32_a2(const uint8_t* p) {
    const uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    const uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ uint32_t q4k_byte(const uint32_t (&w)[3], int i) {
    return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}

__device__ __forceinline__ void q4k_scale_min(const uint32_t (&q)[3], int j, int& d, int& m) {
    if (j < 4) {
        d = int(q4k_byte(q, j) & 63u);
        m = int(q4k_byte(q, j + 4) & 63u);
    } else {
        d = int((q4k_byte(q, j + 4) & 0xFu) | ((q4k_byte(q, j - 4) >> 6) << 4));
        m = int((q4k_byte(q, j + 4) >> 4) | ((q4k_byte(q, j) >> 6) << 4));
    }
}

template <bool COMPUTE_SUM, bool INPUT_BF16 = false>
__global__ void __launch_bounds__(256) quant_f16_to_q8_kernel(const uint16_t* __restrict__ X,
                                                              int8_t* __restrict__ Xq,
                                                              float* __restrict__ Xd,
                                                              float* __restrict__ Xs,
                                                              int64_t T, int64_t K) {
    const int64_t nb32 = K >> 5;
    const int64_t b32 = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int64_t row = blockIdx.y;
    if (row >= T || b32 >= nb32) return;
    const int lane = threadIdx.x & 31;

    const uint16_t raw = X[row * K + b32 * 32 + lane];
    const float v = INPUT_BF16 ? __uint_as_float(uint32_t(raw) << 16) : __half2float(__ushort_as_half(raw));
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, off);
        amax = other > amax ? other : amax;
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    Xq[row * K + b32 * 32 + lane] = (int8_t) q;

    if constexpr (COMPUTE_SUM) {
        int qsum = q;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
        if (lane == 0) {
            Xd[row * nb32 + b32] = d;
            Xs[row * nb32 + b32] = d * float(qsum);
        }
    } else {
        if (lane == 0) Xd[row * nb32 + b32] = d;
    }
}

template <int TY> struct TypeInfo;
template <> struct TypeInfo<23> { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 136; };
template <> struct TypeInfo<12> { static constexpr bool HAS_MIN = true,  DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 144; };
template <> struct TypeInfo<13> { static constexpr bool HAS_MIN = true,  DUAL_SC = false; static constexpr size_t QK = 256, BYTES = 176; };
template <> struct TypeInfo<14> { static constexpr bool HAS_MIN = false, DUAL_SC = true;  static constexpr size_t QK = 256, BYTES = 210; };
template <> struct TypeInfo<20> { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 32,  BYTES = 18;  };
template <> struct TypeInfo<8>  { static constexpr bool HAS_MIN = false, DUAL_SC = false; static constexpr size_t QK = 32,  BYTES = 34;  };

// BM=64, BN=128, BK=32 (8 x int8x4), 256 threads (16x16 grid, 4x8 outputs/thread).
// Double-buffered smem: ~15.5 KB/CTA -> 2 CTAs/SM on GP102 (96 KB smem/SM, 64K regs/SM).
template <int TY, bool SWPIPE = false>
__global__ void __launch_bounds__(256, 2) gemm_dp4a_sm61_kernel(const int8_t* __restrict__ Xq,
                                                                const float* __restrict__ Xd,
                                                                const float* __restrict__ Xs,
                                                                const uint8_t* __restrict__ W,
                                                                float* __restrict__ Y,
                                                                int64_t T, int64_t N, int64_t K,
                                                                int64_t ldy, float beta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    constexpr int BM = 64, BN = 128;
    constexpr int AS_STRIDE = BM + 4;   // 68 ints = 272 B (4 mod 32 banks -> 0 bank conflicts)
    constexpr int BS_STRIDE = BN + 4;   // 132 ints = 528 B
    constexpr bool HAS_MIN = TypeInfo<TY>::HAS_MIN;
    constexpr bool DUAL_SC = TypeInfo<TY>::DUAL_SC;
    constexpr bool HAS_W2  = HAS_MIN || DUAL_SC;

    __shared__ __align__(16) int As[2][8][AS_STRIDE];
    __shared__ __align__(16) int Bs[2][8][BS_STRIDE];
    __shared__ float Ad_s[2][BM];
    __shared__ float As_s[2][HAS_MIN ? BM : 1];
    __shared__ float Wd_s[2][BN];
    __shared__ float Wm_s[2][HAS_W2 ? BN : 1];

    const int64_t m0 = (int64_t) blockIdx.y * BM;
    const int64_t n0 = (int64_t) blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb32 = (int) (K >> 5);
    const size_t row_bytes = ((size_t) K / TypeInfo<TY>::QK) * TypeInfo<TY>::BYTES;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    auto load_tile = [&](int b32, int buf) {
        // ---- Load A (64 rows x 8 int32 = 256 x int2, 1 coalesced LDG.64 per thread)
        {
            const int m = tid >> 2;
            const int k8 = tid & 3;
            int2 v = make_int2(0, 0);
            if (m0 + m < T) {
                v = *reinterpret_cast<const int2*>(Xq + (m0 + m) * K + (int64_t) b32 * 32 + k8 * 8);
            }
            As[buf][k8 * 2 + 0][m] = v.x;
            As[buf][k8 * 2 + 1][m] = v.y;
            if (tid < BM) {
                const bool ok = (m0 + tid) < T;
                Ad_s[buf][tid] = ok ? Xd[(m0 + tid) * nb32 + b32] : 0.0f;
                if constexpr (HAS_MIN) As_s[buf][tid] = ok ? Xs[(m0 + tid) * nb32 + b32] : 0.0f;
            }
        }
        // ---- Cooperative decode-on-load of B (128 rows x 32 weights, 2 threads per row)
        {
            const int n = tid >> 1;
            const int half = tid & 1;
            if (n0 + n < N) {
                const uint8_t* row = W + (size_t) (n0 + n) * row_bytes;
                if constexpr (TY == 23) {
                    // IQ4_XS: 256 elems / 136 B (8B-aligned)
                    const int b256 = b32 >> 3;
                    const int s = b32 & 7;
                    const uint8_t* blk = row + (size_t) b256 * 136u;
                    if (half == 0) {
                        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
                        const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
                        const uint32_t sh = hdr.x >> 16;
                        const int ls = int(((hdr.y >> (8 * (s >> 1) + 4 * (s & 1))) & 0xFu) |
                                           (((sh >> (2 * s)) & 3u) << 4)) - 32;
                        Wd_s[buf][n] = d * float(ls);
                    }
                    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk + 8 + s * 16 + half * 8));
                    int lo0, hi0, lo1, hi1;
                    iq4nl_decode_pair(q2.x, lo0, hi0);
                    iq4nl_decode_pair(q2.y, lo1, hi1);
                    Bs[buf][half * 2 + 0][n] = lo0;
                    Bs[buf][half * 2 + 1][n] = lo1;
                    Bs[buf][4 + half * 2 + 0][n] = hi0;
                    Bs[buf][4 + half * 2 + 1][n] = hi1;
                } else if constexpr (TY == 12) {
                    // Q4_K: 256 elems / 144 B (16B-aligned)
                    const int b256 = b32 >> 3;
                    const int s = b32 & 7;
                    const int q = s >> 1;
                    const int hi_nib = s & 1;
                    const uint8_t* blk = row + (size_t) b256 * 144u;
                    if (half == 0) {
                        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
                        const float d = __half2float(__ushort_as_half(uint16_t(dm & 0xFFFFu)));
                        const float dmin = __half2float(__ushort_as_half(uint16_t(dm >> 16)));
                        uint32_t scq[3];
                        scq[0] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
                        scq[1] = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
                        scq[2] = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
                        int sc_i, mn_i;
                        q4k_scale_min(scq, s, sc_i, mn_i);
                        Wd_s[buf][n] = d * float(sc_i);
                        Wm_s[buf][n] = -dmin * float(mn_i);
                    }
                    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + q * 32 + half * 16));
                    const uint32_t sh = (uint32_t) (4 * hi_nib);
                    Bs[buf][half * 4 + 0][n] = (int) ((w4.x >> sh) & 0x0F0F0F0Fu);
                    Bs[buf][half * 4 + 1][n] = (int) ((w4.y >> sh) & 0x0F0F0F0Fu);
                    Bs[buf][half * 4 + 2][n] = (int) ((w4.z >> sh) & 0x0F0F0F0Fu);
                    Bs[buf][half * 4 + 3][n] = (int) ((w4.w >> sh) & 0x0F0F0F0Fu);
                } else if constexpr (TY == 13) {
                    // Q5_K: 256 elems / 176 B (16B-aligned), 5-bit unsigned [0..31] + dmin
                    const int b256 = b32 >> 3;
                    const int s = b32 & 7;
                    const int q = s >> 1;
                    const int hi_nib = s & 1;
                    const uint8_t* blk = row + (size_t) b256 * 176u;
                    if (half == 0) {
                        const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(blk));
                        const float d = __half2float(__ushort_as_half(uint16_t(dm & 0xFFFFu)));
                        const float dmin = __half2float(__ushort_as_half(uint16_t(dm >> 16)));
                        uint32_t scq[3];
                        scq[0] = __ldg(reinterpret_cast<const uint32_t*>(blk + 4));
                        scq[1] = __ldg(reinterpret_cast<const uint32_t*>(blk + 8));
                        scq[2] = __ldg(reinterpret_cast<const uint32_t*>(blk + 12));
                        int sc_i, mn_i;
                        q4k_scale_min(scq, s, sc_i, mn_i);
                        Wd_s[buf][n] = d * float(sc_i);
                        Wm_s[buf][n] = -dmin * float(mn_i);
                    }
                    const uint4 qh4 = __ldg(reinterpret_cast<const uint4*>(blk + 16 + half * 16));
                    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(blk + 48 + q * 32 + half * 16));
                    const uint32_t sh = (uint32_t) (4 * hi_nib);
                    Bs[buf][half * 4 + 0][n] = (int) (((qs4.x >> sh) & 0x0F0F0F0Fu) | (((qh4.x >> s) & 0x01010101u) << 4));
                    Bs[buf][half * 4 + 1][n] = (int) (((qs4.y >> sh) & 0x0F0F0F0Fu) | (((qh4.y >> s) & 0x01010101u) << 4));
                    Bs[buf][half * 4 + 2][n] = (int) (((qs4.z >> sh) & 0x0F0F0F0Fu) | (((qh4.z >> s) & 0x01010101u) << 4));
                    Bs[buf][half * 4 + 3][n] = (int) (((qs4.w >> sh) & 0x0F0F0F0Fu) | (((qh4.w >> s) & 0x01010101u) << 4));
                } else if constexpr (TY == 14) {
                    // Q6_K: 256 elems / 210 B (2B-aligned), signed 6-bit (q - 32) in [-32..31], 2 scales per 32 elems
                    const int b256 = b32 >> 3;
                    const int s = b32 & 7;
                    const int h = s >> 2;
                    const int s_in_h = s & 3;
                    const int hi_nib = s_in_h >> 1;
                    const int p = s_in_h & 1;
                    const uint8_t* blk = row + (size_t) b256 * 210u;
                    if (half == 0) {
                        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
                        const int8_t sc0 = __ldg(reinterpret_cast<const int8_t*>(blk + 192 + 2 * s + 0));
                        const int8_t sc1 = __ldg(reinterpret_cast<const int8_t*>(blk + 192 + 2 * s + 1));
                        Wd_s[buf][n] = d * float(sc0);
                        Wm_s[buf][n] = d * float(sc1);
                    }
                    const uint8_t* ql_p = blk + 64 * h + 32 * p + half * 16;
                    const uint8_t* qh_p = blk + 128 + 32 * h + half * 16;
                    const uint32_t ql_sh = (uint32_t) (4 * hi_nib);
                    const uint32_t qh_sh = (uint32_t) (2 * p + 4 * hi_nib);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t wl = load_u32_a2(ql_p + 4 * i);
                        const uint32_t wh = load_u32_a2(qh_p + 4 * i);
                        const uint32_t q6 = ((wl >> ql_sh) & 0x0F0F0F0Fu) | (((wh >> qh_sh) & 0x03030303u) << 4);
                        const uint32_t neg = (~q6) & 0x20202020u;
                        Bs[buf][half * 4 + i][n] = (int) ((q6 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
                    }
                } else if constexpr (TY == 20) {
                    // IQ4_NL: 32 elems / 18 B (2B-aligned)
                    const uint8_t* blk = row + (size_t) b32 * 18u;
                    if (half == 0) {
                        Wd_s[buf][n] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                    }
                    const uint32_t qx = load_u32_a2(blk + 2 + half * 8);
                    const uint32_t qy = load_u32_a2(blk + 2 + half * 8 + 4);
                    int lo0, hi0, lo1, hi1;
                    iq4nl_decode_pair(qx, lo0, hi0);
                    iq4nl_decode_pair(qy, lo1, hi1);
                    Bs[buf][half * 2 + 0][n] = lo0;
                    Bs[buf][half * 2 + 1][n] = lo1;
                    Bs[buf][4 + half * 2 + 0][n] = hi0;
                    Bs[buf][4 + half * 2 + 1][n] = hi1;
                } else if constexpr (TY == 8) {
                    // Q8_0: 32 elems / 34 B (2B-aligned)
                    const uint8_t* blk = row + (size_t) b32 * 34u;
                    if (half == 0) {
                        Wd_s[buf][n] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        Bs[buf][half * 4 + i][n] = (int) load_u32_a2(blk + 2 + half * 16 + i * 4);
                    }
                }
            } else {
                if (half == 0) {
                    Wd_s[buf][n] = 0.0f;
                    if constexpr (HAS_W2) Wm_s[buf][n] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) Bs[buf][half * 4 + i][n] = 0;
            }
        }
    };

    load_tile(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int b32 = 0; b32 < nb32; ++b32) {
        const int cur = b32 & 1;
        const int nxt = cur ^ 1;
        if (b32 + 1 < nb32) load_tile(b32 + 1, nxt);

        if constexpr (DUAL_SC) {
            // Q6_K: k4=0..3 uses Wd_s (sc0), k4=4..7 uses Wm_s (sc1); load scales after each k4 loop to minimize live regs
            int iacc[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) iacc[i][j] = 0;
            auto run_k4_half = [&](int k4_base) {
                if constexpr (SWPIPE) {
                    int ar[2][4], br[2][8];
                    {
                        const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][k4_base][ty * 4]);
                        const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base][tx * 4]);
                        const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base][64 + tx * 4]);
                        ar[0][0] = a4.x; ar[0][1] = a4.y; ar[0][2] = a4.z; ar[0][3] = a4.w;
                        br[0][0] = b0.x; br[0][1] = b0.y; br[0][2] = b0.z; br[0][3] = b0.w;
                        br[0][4] = b1.x; br[0][5] = b1.y; br[0][6] = b1.z; br[0][7] = b1.w;
                    }
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4) {
                        const int p = s4 & 1, np = p ^ 1;
                        if (s4 + 1 < 4) {
                            const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][k4_base + s4 + 1][ty * 4]);
                            const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4 + 1][tx * 4]);
                            const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4 + 1][64 + tx * 4]);
                            ar[np][0] = a4.x; ar[np][1] = a4.y; ar[np][2] = a4.z; ar[np][3] = a4.w;
                            br[np][0] = b0.x; br[np][1] = b0.y; br[np][2] = b0.z; br[np][3] = b0.w;
                            br[np][4] = b1.x; br[np][5] = b1.y; br[np][6] = b1.z; br[np][7] = b1.w;
                        }
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[p][i], br[p][j], iacc[i][j]);
                    }
                } else {
#pragma unroll
                    for (int s4 = 0; s4 < 4; ++s4) {
                        const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][k4_base + s4][ty * 4]);
                        const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4][tx * 4]);
                        const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4_base + s4][64 + tx * 4]);
                        const int ar[4] = {a4.x, a4.y, a4.z, a4.w};
                        const int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[i], br[j], iacc[i][j]);
                    }
                }
            };
            run_k4_half(0);
            {
                const float4 ad4 = *reinterpret_cast<const float4*>(&Ad_s[cur][ty * 4]);
                const float ad[4] = {ad4.x, ad4.y, ad4.z, ad4.w};
                const float4 wd0 = *reinterpret_cast<const float4*>(&Wd_s[cur][tx * 4]);
                const float4 wd1 = *reinterpret_cast<const float4*>(&Wd_s[cur][64 + tx * 4]);
                const float wd[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), acc[i][j]);
                        iacc[i][j] = 0;
                    }
            }
            run_k4_half(4);
            {
                const float4 ad4 = *reinterpret_cast<const float4*>(&Ad_s[cur][ty * 4]);
                const float ad[4] = {ad4.x, ad4.y, ad4.z, ad4.w};
                const float4 wd2_0 = *reinterpret_cast<const float4*>(&Wm_s[cur][tx * 4]);
                const float4 wd2_1 = *reinterpret_cast<const float4*>(&Wm_s[cur][64 + tx * 4]);
                const float wd2[8] = {wd2_0.x, wd2_0.y, wd2_0.z, wd2_0.w, wd2_1.x, wd2_1.y, wd2_1.z, wd2_1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ad[i] * wd2[j], float(iacc[i][j]), acc[i][j]);
                    }
            }
        } else {
            int iacc[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) iacc[i][j] = 0;

            if constexpr (SWPIPE) {
                int ar[2][4], br[2][8];
                {
                    const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][0][ty * 4]);
                    const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][0][tx * 4]);
                    const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][0][64 + tx * 4]);
                    ar[0][0] = a4.x; ar[0][1] = a4.y; ar[0][2] = a4.z; ar[0][3] = a4.w;
                    br[0][0] = b0.x; br[0][1] = b0.y; br[0][2] = b0.z; br[0][3] = b0.w;
                    br[0][4] = b1.x; br[0][5] = b1.y; br[0][6] = b1.z; br[0][7] = b1.w;
                }
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    const int p = k4 & 1, np = p ^ 1;
                    if (k4 + 1 < 8) {
                        const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][k4 + 1][ty * 4]);
                        const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4 + 1][tx * 4]);
                        const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4 + 1][64 + tx * 4]);
                        ar[np][0] = a4.x; ar[np][1] = a4.y; ar[np][2] = a4.z; ar[np][3] = a4.w;
                        br[np][0] = b0.x; br[np][1] = b0.y; br[np][2] = b0.z; br[np][3] = b0.w;
                        br[np][4] = b1.x; br[np][5] = b1.y; br[np][6] = b1.z; br[np][7] = b1.w;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[p][i], br[p][j], iacc[i][j]);
                }
            } else {
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    const int4 a4 = *reinterpret_cast<const int4*>(&As[cur][k4][ty * 4]);
                    const int4 b0 = *reinterpret_cast<const int4*>(&Bs[cur][k4][tx * 4]);
                    const int4 b1 = *reinterpret_cast<const int4*>(&Bs[cur][k4][64 + tx * 4]);
                    const int ar[4] = {a4.x, a4.y, a4.z, a4.w};
                    const int br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j) iacc[i][j] = dp4a_s8(ar[i], br[j], iacc[i][j]);
                }
            }

            const float4 ad4 = *reinterpret_cast<const float4*>(&Ad_s[cur][ty * 4]);
            const float ad[4] = {ad4.x, ad4.y, ad4.z, ad4.w};
            const float4 wd0 = *reinterpret_cast<const float4*>(&Wd_s[cur][tx * 4]);
            const float4 wd1 = *reinterpret_cast<const float4*>(&Wd_s[cur][64 + tx * 4]);
            const float wd[8] = {wd0.x, wd0.y, wd0.z, wd0.w, wd1.x, wd1.y, wd1.z, wd1.w};

            if constexpr (HAS_MIN) {
                const float4 as4 = *reinterpret_cast<const float4*>(&As_s[cur][ty * 4]);
                const float as[4] = {as4.x, as4.y, as4.z, as4.w};
                const float4 wm0 = *reinterpret_cast<const float4*>(&Wm_s[cur][tx * 4]);
                const float4 wm1 = *reinterpret_cast<const float4*>(&Wm_s[cur][64 + tx * 4]);
                const float wm[8] = {wm0.x, wm0.y, wm0.z, wm0.w, wm1.x, wm1.y, wm1.z, wm1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), fmaf(as[i], wm[j], acc[i][j]));
                    }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[i][j] = fmaf(ad[i] * wd[j], float(iacc[i][j]), acc[i][j]);
                    }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + ty * 4 + i;
        if (m >= T) continue;
        float* yrow = Y + m * ldy;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int64_t n = n0 + (j >> 2) * 64 + tx * 4 + (j & 3);
            if (n >= N) continue;
            yrow[n] = (beta == 0.0f) ? acc[i][j] : fmaf(beta, yrow[n], acc[i][j]);
        }
    }
#else
    (void) Xq; (void) Xd; (void) Xs; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta;
#endif
}

}  // namespace detail

inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool hc_q8_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HC_PREFILL_Q8_MMQ");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool swpipe_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_MMQ_SWPIPE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline bool type_supported(int ggml_type) {
    return ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 || ggml_type == 8;
}

inline bool shape_ok(int ggml_type, const void* W_blocks, int64_t T, int64_t N, int64_t K,
                     int64_t scratch_elems) {
    if (!type_supported(ggml_type)) return false;
    if (T < 32 || N < 64 || K < 256 || (K & 255) != 0) return false;
    if (ggml_type == 23 && ((uintptr_t) W_blocks & 7u) != 0) return false;
    if ((ggml_type == 12 || ggml_type == 13) && ((uintptr_t) W_blocks & 15u) != 0) return false;
    if ((ggml_type == 14 || ggml_type == 20 || ggml_type == 8) && ((uintptr_t) W_blocks & 1u) != 0) return false;
    // Scratch needs at least 64 rows of quantized X (Xq + Xd + optional Xs).
    const bool has_min = (ggml_type == 12 || ggml_type == 13);
    const int64_t nb32 = K >> 5;
    const int64_t row_b = K + nb32 * (has_min ? 8 : 4);
    const int64_t scratch_b = scratch_elems * 2;
    return scratch_b >= 64 * row_b + 512;
}

inline bool run(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                uint16_t* scratch, int64_t scratch_elems, cudaStream_t stream,
                bool x_bf16 = false) {
    if (!shape_ok(ggml_type, W_blocks, T, N, K, scratch_elems)) return false;
    if (ldy <= 0) ldy = N;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "prefill gemm: Pascal sm_61 DP4A dense MMQ active (STRATA_DENSE_MMQ=1)\n");
    }

    const bool has_min = (ggml_type == 12 || ggml_type == 13);
    const int64_t nb32 = K >> 5;
    const int64_t scratch_b = scratch_elems * 2;
    const int64_t row_b = K + nb32 * (has_min ? 8 : 4);
    int64_t max_rows = (scratch_b - 512) / row_b;
    if (max_rows > 65472) max_rows = 65472;   // keep qgrid.y <= maxGridSize[1] (65535) & multiple of BM=64
    if (max_rows > T) max_rows = T;
    if (max_rows < T && max_rows >= 64) max_rows &= ~63ll;   // keep slices multiple of BM=64
    if (max_rows < 1) return false;

    auto align16 = [](uintptr_t p) -> uintptr_t { return (p + 15u) & ~uintptr_t(15u); };

    const uint8_t* W_bytes = reinterpret_cast<const uint8_t*>(W_blocks);
    for (int64_t t0 = 0; t0 < T; t0 += max_rows) {
        const int64_t ts = std::min<int64_t>(max_rows, T - t0);
        const uintptr_t base = align16(reinterpret_cast<uintptr_t>(scratch));
        int8_t* Xq = reinterpret_cast<int8_t*>(base);
        float* Xd = reinterpret_cast<float*>(align16(base + (size_t) ts * (size_t) K));
        float* Xs = has_min ? reinterpret_cast<float*>(align16(reinterpret_cast<uintptr_t>(Xd) +
                                                               (size_t) ts * (size_t) nb32 * sizeof(float)))
                            : nullptr;

        const dim3 qgrid((unsigned) ((nb32 + 7) / 8), (unsigned) ts);
        if (has_min) {
            if (x_bf16) detail::quant_f16_to_q8_kernel<true, true><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, Xs, ts, K);
            else detail::quant_f16_to_q8_kernel<true, false><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, Xs, ts, K);
        } else {
            if (x_bf16) detail::quant_f16_to_q8_kernel<false, true><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, nullptr, ts, K);
            else detail::quant_f16_to_q8_kernel<false, false><<<qgrid, 256, 0, stream>>>(X + t0 * K, Xq, Xd, nullptr, ts, K);
        }

        const dim3 ggrid((unsigned) ((N + 127) / 128), (unsigned) ((ts + 63) / 64));
        float* Y_sl = Y + t0 * ldy;
        const bool swp = swpipe_enabled();
        if (swp) {
            static std::atomic<bool> logged_swp{false};
            if (!logged_swp.exchange(true))
                std::fprintf(stderr, "prefill gemm: Pascal sm_61 DP4A MMQ register software pipeline active (STRATA_MMQ_SWPIPE=1)\n");
        }
        switch (ggml_type) {
            case 23:
                detail::gemm_dp4a_sm61_kernel<23, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            case 12:
                if (swp) detail::gemm_dp4a_sm61_kernel<12, true><<<ggrid, 256, 0, stream>>>(Xq, Xd, Xs, W_bytes, Y_sl, ts, N, K, ldy, beta);
                else detail::gemm_dp4a_sm61_kernel<12, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, Xs, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            case 13:
                if (swp) detail::gemm_dp4a_sm61_kernel<13, true><<<ggrid, 256, 0, stream>>>(Xq, Xd, Xs, W_bytes, Y_sl, ts, N, K, ldy, beta);
                else detail::gemm_dp4a_sm61_kernel<13, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, Xs, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            case 14:
                if (swp) detail::gemm_dp4a_sm61_kernel<14, true><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                else detail::gemm_dp4a_sm61_kernel<14, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            case 20:
                detail::gemm_dp4a_sm61_kernel<20, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            case 8:
                if (swp) detail::gemm_dp4a_sm61_kernel<8, true><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                else detail::gemm_dp4a_sm61_kernel<8, false><<<ggrid, 256, 0, stream>>>(Xq, Xd, nullptr, W_bytes, Y_sl, ts, N, K, ldy, beta);
                break;
            default:
                return false;
        }
    }
    return true;
}

}  // namespace strata::prefill::mmq_sm61
