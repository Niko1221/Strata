// src/q4lite/q4_moe.cu - see q4_moe.hpp.  One warp computes a row of a weight matrix: lane l owns the 8 weights 8l .. 8l+7 of every 256-weight superblock (the arithmetic of
// ling32_dev.cuh row_dot, so the codes shared with Ling give the same bits), accumulates s = fma chain over its 8 products, acc = fma(eff, s, acc) over the superblocks, and the 32
// lane sums are added by the xor butterfly 16, 8, 4, 2, 1.  RB rows are decoded and dotted together (more loads in flight) and NT tokens share one decode of the weights.
#include "q4_moe.hpp"
#include "q4_halo.hpp"
#include "q4_r9700_pf.hpp"
#include "q4_prefill.hpp"
#include "q4_bw.hpp"
#include "q4_prefill_bw.hpp"
#include "q4_rdna23.hpp"
#include "strata/core/q4_arch_switch.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "q4_monomoe_swapab.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

#include "ling32_dev.cuh"

namespace strata::q4lite::gpu {

namespace {
std::atomic<uint64_t> g_scratch_epoch{0};   // q4_prefill.hpp: scratch_epoch (#8955)
}  // namespace
uint64_t scratch_epoch() { return g_scratch_epoch.load(std::memory_order_acquire); }
void scratch_epoch_bump() { g_scratch_epoch.fetch_add(1, std::memory_order_acq_rel); }

namespace {

namespace dk = strata::ling32::gpu::dev;

#if defined(STRATA_USE_HIP)
#define Q4_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // data of other blocks, read after their fence
#else
#define Q4_LDCG(p) __ldcg(p)
#endif
constexpr unsigned kFull = 0xFFFFFFFFu;
#ifndef Q4_RB
#define Q4_RB 2
#endif
#ifndef Q4_SB_UNROLL
#if defined(STRATA_USE_HIP)
#define Q4_SB_UNROLL 2   // HIP: plain decode on the R9700 87.1 tok/s at 2, 83.9 at 8 (unroll 1: 86.9; 4 rows per warp 86.3)
#else
#define Q4_SB_UNROLL 8
#endif
#endif
#ifndef Q4_FRB
#define Q4_FRB 4
#endif
constexpr int kFRB = Q4_FRB;   // rows per warp in the fused kernel
constexpr int kRB = Q4_RB;   // rows per warp in the per-pair kernels
constexpr int kSbUnroll = Q4_SB_UNROLL;
constexpr int kGRB = 2;      // rows per warp in the grouped kernels
constexpr int kGNT = 16;     // pairs per tile in the grouped kernels

// ---------------------------------------------------------------------------------------------------------------------------------------------- small helpers
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;   // sm_60 and the host pass: four signed byte products in plain integer arithmetic (no asm)
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {   // per-byte x - y modulo 256
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded without the slow division (reciprocal, then one fma residual step): checked against the true division for all 256 values by q4_moe_test
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

template <class F>
__device__ __forceinline__ void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the shared / constant table
// Codes 1 (S1.5 trit LUT) and 7 (E8P codebook):
//   c_use_const_lut == 0 (0.2.29 default): compute S1.5 trit LUT in fill_tab<1> and read shared s_tab.
//   c_use_const_lut == 1 (STRATA_Q4_ARCH=1 / STRATA_Q4_CONST_LUT=1): copy precomputed g_trit_tab[512] into shared s_tab
//                        (zero per-CTA % 3 / / 3 loops, while keeping 32-bank parallel shared reads without __constant__ serialization).
//   c_use_const_lut == 2 (STRATA_Q4_CONST_LUT=2): direct __constant__ c_e8p_tab / c_trit_tab lookup (skipping fill_tab).
// All three give the same table values.  The mode is a template parameter L of the kernels that read the table: L = 0 is the 0.2.29 code
// (shared table only, no constant-bank read, no branch: the default build of every kernel), L = 1 reads c_use_const_lut at run time and is
// launched only when STRATA_Q4_CONST_LUT (or STRATA_Q4_ARCH=1) asks for a constant table (lut_mode() != 0, the host side picks the instance).
__constant__ uint32_t c_e8p_tab[512];
__constant__ uint32_t c_trit_tab[512];
__device__ uint32_t g_trit_tab[512];
__constant__ int c_use_const_lut;

// the host's choice of instance (read once; moe_set_e8p_table fills the constant tables only when it is not 0)
int lut_mode() {
    static const int m = strata::core::q4_arch_int("STRATA_Q4_CONST_LUT", 0, 1, /*lossy=*/false);
    return m;
}

template <int C, int L = 0>
__device__ __forceinline__ void fill_tab(uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    if constexpr (L == 0) {
        if constexpr (C == 7) {
            for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
            __syncthreads();
        } else if constexpr (C == 1) {
            for (int b = tid; b < 256; b += nt) {
                uint32_t lo = 0, hi = 0;
                if (b < 243) {
                    int x = b;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                        x /= 3;
                    }
                    hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
                }
                s_tab[2 * b] = lo;
                s_tab[2 * b + 1] = hi;
            }
            __syncthreads();
        }
        return;
    }
    if (c_use_const_lut >= 2) return;
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nt) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        if (c_use_const_lut == 1) {
            for (int i = tid; i < 512; i += nt) s_tab[i] = g_trit_tab[i];
        } else {
            for (int b = tid; b < 256; b += nt) {
                uint32_t lo = 0, hi = 0;
                if (b < 243) {
                    int x = b;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                        x /= 3;
                    }
                    hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
                }
                s_tab[2 * b] = lo;
                s_tab[2 * b + 1] = hi;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- weight unpack: 8 weights of a lane as 2 words of 4 bytes
// bytes are the unsigned bit patterns of codes 2..6 (q = byte - half) and signed int8 integers for codes 1, 7, 8
template <int C, int L = 0>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (L == 0 && C == 7) {   // the 0.2.29 code (shared table only)
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = tab[idx * 2], m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (L == 0 && C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;   // weights p .. p+7 sit in payload bytes k0 .. k0+2, starting at trit o of byte k0
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);          // trit bytes 0..7 of the 15-trit window
        const uint64_t hi = (u1 >> 24) | (u2 << 16);  // trit bytes 8..14
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 7) {   // L == 1: the run-time constant-table mode
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = (c_use_const_lut >= 2) ? c_e8p_tab[idx * 2] : tab[idx * 2];
        const uint32_t m1 = (c_use_const_lut >= 2) ? c_e8p_tab[idx * 2 + 1] : tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;   // weights p .. p+7 sit in payload bytes k0 .. k0+2, starting at trit o of byte k0
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = (c_use_const_lut >= 2)
            ? (static_cast<uint64_t>(c_trit_tab[2 * b0]) | (static_cast<uint64_t>(c_trit_tab[2 * b0 + 1]) << 32))
            : (static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32));
        const uint64_t u1 = (c_use_const_lut >= 2)
            ? (static_cast<uint64_t>(c_trit_tab[2 * b1]) | (static_cast<uint64_t>(c_trit_tab[2 * b1 + 1]) << 32))
            : (static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32));
        const uint64_t u2 = (c_use_const_lut >= 2)
            ? (static_cast<uint64_t>(c_trit_tab[2 * b2]) | (static_cast<uint64_t>(c_trit_tab[2 * b2 + 1]) << 32))
            : (static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32));
        const uint64_t lo = u0 | (u1 << 40);          // trit bytes 0..7 of the 15-trit window
        const uint64_t hi = (u1 >> 24) | (u2 << 16);  // trit bytes 8..14
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else {
        uint32_t w[2];
        dk::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
__device__ __forceinline__ uint32_t qprep(uint32_t w) { return code_signed(C) ? (w ^ 0x80808080u) : w; }   // signed codes: bytes become q + 128 (unsigned)
// weight j (0..3) of a word (after qprep) as the float q of the CPU reference, without the slow int -> float conversion: 2^23 + byte as float bits, minus 2^23 (+ 128 / - half), all exact
template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (code_signed(C)) return f - 8388736.0f;
    else return (f - 8388608.0f) - sk_half(C);
}
template <int C>
__device__ __forceinline__ float qval_raw(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (code_signed(C)) return f - 8388736.0f;
    else return f - 8388608.0f;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the row dot
// rowp[r]: the first superblock of RB rows; act[t]: the activation row of token t (float [K] or Q8Blk [K/64]); only the first ntok tokens are used.  acc[r][t] gets the butterfly-summed row dots.
template <int C, bool Q8, int RB, int NT, int L = 0>
__device__ __forceinline__ void row_dot(const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll kSbUnroll
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            eff[r] = D * div255(blk[2 + g]);
            unpack8<C, L>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            if constexpr (NT == 1) {
                if (0 < ntok) {
                    const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[0]) + sb * 256 + idx0);
                    const float4 xa = xp[0], xb = xp[1];
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        const uint32_t p0 = qprep<C>(w0[r]), p1 = qprep<C>(w1[r]);
                        float s0 = qval<C>(p0, 0) * xa.x;
                        float s1 = qval<C>(p0, 1) * xa.y;
                        s0 = fmaf(qval<C>(p0, 2), xa.z, s0);
                        s1 = fmaf(qval<C>(p0, 3), xa.w, s1);
                        s0 = fmaf(qval<C>(p1, 0), xb.x, s0);
                        s1 = fmaf(qval<C>(p1, 1), xb.y, s1);
                        s0 = fmaf(qval<C>(p1, 2), xb.z, s0);
                        s1 = fmaf(qval<C>(p1, 3), xb.w, s1);
                        acc[r][0] = fmaf(eff[r], s0 + s1, acc[r][0]);
                    }
                }
            } else {
                float q[RB][8];
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    const uint32_t p0 = qprep<C>(w0[r]), p1 = qprep<C>(w1[r]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) q[r][j] = qval<C>(p0, j);
#pragma unroll
                    for (int j = 0; j < 4; ++j) q[r][4 + j] = qval<C>(p1, j);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < ntok) {
                        const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
                        const float4 xa = xp[0], xb = xp[1];
#pragma unroll
                        for (int r = 0; r < RB; ++r) {
                            float s0 = q[r][0] * xa.x;
                            float s1 = q[r][1] * xa.y;
                            s0 = fmaf(q[r][2], xa.z, s0);
                            s1 = fmaf(q[r][3], xa.w, s1);
                            s0 = fmaf(q[r][4], xb.x, s0);
                            s1 = fmaf(q[r][5], xb.y, s1);
                            s0 = fmaf(q[r][6], xb.z, s0);
                            s1 = fmaf(q[r][7], xb.w, s1);
                            acc[r][t] = fmaf(eff[r], s0 + s1, acc[r][t]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const Q8Blk& xb = static_cast<const Q8Blk*>(act[t])[sb * 4 + g];
                    const int x0 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8), x1 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8 + 4);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = q4_dp4a(static_cast<int>(w0[r]), x0, 0);
                        isum = q4_dp4a(static_cast<int>(w1[r]), x1, isum);
                        if constexpr (code_signed(C)) {
                            acc[r][t] = fmaf(eff[r] * xb.d, static_cast<float>(isum), acc[r][t]);
                        } else {
                            const float tt = fmaf(xb.d, static_cast<float>(isum), -((sk_half(C) * 0.125f) * xb.s));
                            acc[r][t] = fmaf(eff[r], tt, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = warp_sum(acc[r][t]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- per-pair gate/up and down
// DN = false: gu[p][r] = W_gu(row r) . act[token], rows = 2I, K = D;  DN = true: ye[p][r] = W_dn(row r) . act[p], rows = D, K = I
template <bool DN, bool Q8, int L = 0>
__global__ void __launch_bounds__(128) k_gemv(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
                                              const void* __restrict__ act, float* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;   // another pass of the layer (tiering); uniform for the block
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C, L>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kRB];
#pragma unroll
        for (int r = 0; r < kRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kRB][1];
        const void* ap[1] = {a};
        row_dot<C, Q8, kRB, 1, L>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kRB; ++r)
                if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
        }
    });
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  grid P, block (I / 128) * 32
template <bool Q8>
__global__ void k_act(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu, int I, float lim, int post_silu,
                      void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = b * 128 + lane * 4 + i;
        v[i] = q4_swiglu(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
    }
    dk::fwht128_warp(v, lane);
    if (Q8) dk::q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- one token, all three stages
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

// A persistent grid takes work units from a queue (RB rows per warp, one unit = nwarps * RB rows): the gate/up rows of all experts first, then the down rows.  A down unit of expert p waits until all
// gate/up units of p are done (a counter per expert; the queue order guarantees that every unit it waits for is already running), builds the expert's activation vector in shared memory (the arithmetic
// of k_act, once per block and expert) and streams its rows.  The last block to leave resets the queue and the counters.
template <int C, int L = 0>
__device__ __forceinline__ void ensure_tab(int& kind, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    constexpr int want = (C == 1) ? 1 : (C == 7) ? 7 : 0;
    if constexpr (want != 0) {
        if (kind != want) {
            __syncthreads();   // nobody may still read the old table
            fill_tab<C, L>(s_tab, e8p, tid, nt);
            kind = want;
        }
    }
}

template <int L = 0>
__global__ void __launch_bounds__(256) k_fused(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                               const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr, const uint8_t* const* __restrict__ slab_ptrs,
                                               const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float act_s[1024];
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5, nt = blockDim.x;
    const int per_unit = nw * kFRB;
    const int rows1 = 2 * I, u1 = (rows1 + per_unit - 1) / per_unit, u2 = (D + per_unit - 1) / per_unit;
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1, tab_kind = 0;
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        __syncthreads();
        const int u = s_unit;
        __syncthreads();
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of expert slot p
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (slab) {
                dispatch_code(d.gu_code, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    ensure_tab<C, L>(tab_kind, s_tab, e8p, tid, nt);
                    const int nsb = D >> 8;
                    const uint8_t* rp[kFRB];
#pragma unroll
                    for (int r = 0; r < kFRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kFRB][1];
                    const void* ap[1] = {act_in};
                    row_dot<C, false, kFRB, 1, L>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kFRB; ++r)
                            if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                    }
                });
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of expert slot p
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {   // the activation vector of this expert: wait for its gate/up rows, then the arithmetic of k_act
                if (tid == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 || defined(STRATA_USE_HIP)
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                __syncthreads();
                if (warp * 128 < I) {
                    const __half* sxd = reinterpret_cast<const __half*>(slab);
                    const float* g = gu + static_cast<size_t>(p) * rows1;
                    float vv[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int e = warp * 128 + lane * 4 + i;
                        vv[i] = q4_swiglu(Q4_LDCG(g + e), Q4_LDCG(g + I + e), lim, post_silu) / __half2float(sxd[e]);
                    }
                    dk::fwht128_warp(vv, lane);
                    *reinterpret_cast<float4*>(act_s + warp * 128 + lane * 4) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                }
                __syncthreads();
                cur = p;
            }
            dispatch_code(d.dn_code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                ensure_tab<C, L>(tab_kind, s_tab, e8p, tid, nt);
                const int nsb = I >> 8;
                const uint8_t* rp[kFRB];
#pragma unroll
                for (int r = 0; r < kFRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kFRB][1];
                const void* ap[1] = {act_s};
                row_dot<C, false, kFRB, 1, L>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kFRB; ++r)
                        if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                }
            });
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- grouped by expert
// one block: sort the pairs by expert (counting sort), list the tiles of up to kGNT pairs
__global__ void __launch_bounds__(1024) k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles, int tn) {
    extern __shared__ int sm[];   // cnt[E], cur[E]
    int* cnt = sm;
    int* cur = sm + E;
    for (int e = threadIdx.x; e < 2 * E; e += blockDim.x) sm[e] = 0;
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            exp_start[e] = run;
            exp_cnt[e] = cnt[e];
            run += cnt[e];
            for (int j = 0; j * tn < cnt[e]; ++j) {
                tile_e[nt] = e;
                tile_j[nt] = j;
                ++nt;
            }
        }
        ntiles[0] = nt;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// grid (row blocks, max_tiles), block 128 = 4 warps x kGRB rows.  DN = false: gu[pp][r] = W_gu(r) . x[pp / top_k]; DN = true: ye[pp][r] = W_dn(r) . act[pp]
template <bool DN, bool Q8 = false, int L = 0>
__global__ void __launch_bounds__(128) k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const void* __restrict__ act,
                                                 float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int start = exp_start[e] + j * kGNT;
    const int cnt = min(kGNT, exp_cnt[e] - j * kGNT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const void* ap[kGNT];
    int pp[kGNT];
#pragma unroll
    for (int t = 0; t < kGNT; ++t) {
        pp[t] = t < cnt ? perm[start + t] : perm[start];
        const size_t idx_r = static_cast<size_t>(DN ? pp[t] : pp[t] / top_k);
        if constexpr (Q8) ap[t] = static_cast<const Q8Blk*>(act) + idx_r * static_cast<size_t>(K >> 6);
        else ap[t] = static_cast<const float*>(act) + idx_r * static_cast<size_t>(K);
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C, L>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kGRB][kGNT];
        row_dot<C, Q8, kGRB, kGNT, L>(rp, nsb, ap, cnt, lane, s_tab, acc);
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kGRB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < kGNT; ++t)
                        if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- STRATA_RDNA23: parallel route + code compaction & RDNA2 LDS-tiled FP32 kernels
__device__ __forceinline__ int scan256_excl(int val, int* wsum, int& total_out) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = val;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(kFull, inc, d);
        if (lane >= d) inc += n;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int w = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int n = __shfl_up_sync(kFull, w, d);
            if (lane >= d) w += n;
        }
        if (lane < 8) wsum[lane] = w;
    }
    __syncthreads();
    const int base = (warp > 0) ? wsum[warp - 1] : 0;
    total_out = wsum[7];
    __syncthreads();
    return base + inc - val;
}

// Parallel k_route for E <= 256: builds perm, exp_start, exp_cnt, tile_e/j, ntiles, AND per-code compacted tile lists for gu (0..8) and dn (9..17).
__global__ void __launch_bounds__(256) k_route_rdna23(const int* __restrict__ idx, int P, int E, const ExpertDesc* __restrict__ desc, int layer_base,
                                                      const uint8_t* const* __restrict__ slab_ptrs, int* perm, int* tile_e, int* tile_j, int* exp_start,
                                                      int* exp_cnt, int* ntiles, int* code_tile_e, int* code_tile_j, int code_stride, int* code_ntiles, int tn) {
    __shared__ int cnt[256];
    __shared__ int cur[256];
    __shared__ int wsum[8];
    const int tid = threadIdx.x;
    cnt[tid] = 0;
    cur[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += 256) atomicAdd(&cnt[idx[p]], 1);
    __syncthreads();

    const int my_cnt = (tid < E) ? cnt[tid] : 0;
    int dummy_tot = 0;
    const int my_start = scan256_excl(my_cnt, wsum, dummy_tot);
    if (tid < E) {
        exp_start[tid] = my_start;
        exp_cnt[tid] = my_cnt;
    }

    const bool slab_ok = !slab_ptrs || (tid < E && slab_ptrs[layer_base + tid] != nullptr);
    const int my_tiles = (my_cnt > 0 && slab_ok) ? (my_cnt + tn - 1) / tn : 0;
    int tot_tiles = 0;
    const int my_toff = scan256_excl(my_tiles, wsum, tot_tiles);
    if (tid == 0) ntiles[0] = tot_tiles;
    for (int j = 0; j < my_tiles; ++j) {
        tile_e[my_toff + j] = tid;
        tile_j[my_toff + j] = j;
    }

    if (code_ntiles && desc) {
        const bool active = my_cnt > 0 && (!slab_ptrs || slab_ptrs[layer_base + tid] != nullptr);
        const ExpertDesc d = (tid < E && active) ? desc[layer_base + tid] : ExpertDesc{};
        const int gc = active ? d.gu_code : 0;
        const int dc = active ? d.dn_code : 0;
        for (int c = 1; c <= 8; ++c) {
            int g_tot = 0;
            const int g_off = scan256_excl(gc == c ? my_tiles : 0, wsum, g_tot);
            if (tid == 0) code_ntiles[c] = g_tot;
            if (gc == c) {
                for (int j = 0; j < my_tiles; ++j) {
                    code_tile_e[c * code_stride + g_off + j] = tid;
                    code_tile_j[c * code_stride + g_off + j] = j;
                }
            }
            int d_tot = 0;
            const int d_off = scan256_excl(dc == c ? my_tiles : 0, wsum, d_tot);
            if (tid == 0) code_ntiles[9 + c] = d_tot;
            if (dc == c) {
                for (int j = 0; j < my_tiles; ++j) {
                    code_tile_e[(9 + c) * code_stride + d_off + j] = tid;
                    code_tile_j[(9 + c) * code_stride + d_off + j] = j;
                }
            }
        }
        if (tid == 0) {
            code_ntiles[0] = 0;
            code_ntiles[9] = 0;
        }
    }
    __syncthreads();
    for (int p = tid; p < P; p += 256) {
        const int e = idx[p];
        perm[exp_start[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// RDNA2 (gfx1031): 0-ULP bit-exact LDS-tiled FP32-FMA dense GEMM (TN = 32 tokens staged in s_x[8][32][32] = 32 KiB, ZERO bank conflicts, RB = 2 rows/warp, 256 threads = 16 rows/block).
template <int C>
__global__ void __launch_bounds__(256) k_rdna2_dense_f32(const uint8_t* __restrict__ W, int rows, int K, int N, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    __shared__ __align__(16) float s_x[8][32][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tok0 = blockIdx.y * 32;
    const int cnt = min(32, N - tok0);
    if (cnt <= 0) return;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const int nsb = K >> 8, g = lane >> 3;
    constexpr int SBB = sb_bytes(C);
    const uint8_t* wr0 = W + static_cast<size_t>(min(row0, rows - 1)) * nsb * SBB;
    const uint8_t* wr1 = W + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * SBB;

    float acc0[32], acc1[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        for (int t = warp; t < cnt; t += 8) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok0 + t) * K + sb * 256 + lane * 8);
            const float4 xa = xp[0], xb = xp[1];
            s_x[0][t][lane] = xa.x; s_x[1][t][lane] = xa.y; s_x[2][t][lane] = xa.z; s_x[3][t][lane] = xa.w;
            s_x[4][t][lane] = xb.x; s_x[5][t][lane] = xb.y; s_x[6][t][lane] = xb.z; s_x[7][t][lane] = xb.w;
        }
        __syncthreads();
        if (row0 < rows) {
            const uint8_t* blk0 = wr0 + static_cast<size_t>(sb) * SBB;
            const uint8_t* blk1 = wr1 + static_cast<size_t>(sb) * SBB;
            const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk0)))) * div255(blk0[2 + g]);
            const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk1)))) * div255(blk1[2 + g]);
            uint32_t w00, w01, w10, w11;
            unpack8<C>(blk0, lane, nullptr, w00, w01);
            unpack8<C>(blk1, lane, nullptr, w10, w11);
            float q0[8], q1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                q0[j] = qval<C>(qprep<C>(j < 4 ? w00 : w01), j & 3);
                q1[j] = qval<C>(qprep<C>(j < 4 ? w10 : w11), j & 3);
            }
            for (int t = 0; t < cnt; ++t) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xs = s_x[j][t][lane];
                    s0 = fmaf(q0[j], xs, s0);
                    s1 = fmaf(q1[j], xs, s1);
                }
                acc0[t] = fmaf(eff0, s0, acc0[t]);
                acc1[t] = fmaf(eff1, s1, acc1[t]);
            }
        }
        __syncthreads();
    }
    if (row0 < rows) {
        for (int t = 0; t < cnt; ++t) {
            const float v0 = warp_sum(acc0[t]);
            const float v1 = warp_sum(acc1[t]);
            if (lane == 0) {
                out[static_cast<size_t>(tok0 + t) * out_stride + row0] = v0;
                if (row0 + 1 < rows) out[static_cast<size_t>(tok0 + t) * out_stride + row0 + 1] = v1;
            }
        }
    }
}

// RDNA2 (gfx1031): 0-ULP bit-exact LDS-tiled TN=32 grouped expert kernel (s_x[8][32][32] = 32 KiB + s_tab[512] = 34 KiB <= 64 KiB, RB = 2 rows/warp, 256 threads = 16 rows/block).
template <bool DN, int L = 0>
__global__ void __launch_bounds__(256) k_grouped_rdna2_t32(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                            const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                            const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const float* __restrict__ act,
                                                            float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float s_x[8][32][32];
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], jt = tile_j[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int start = exp_start[e] + jt * 32;
    const int cnt = min(32, exp_cnt[e] - jt * 32);
    if (cnt <= 0) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    int pp[32];
    for (int t = 0; t < cnt; ++t) pp[t] = perm[start + t];

    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        constexpr int SBB = sb_bytes(C);
        fill_tab<C, L>(s_tab, e8p, tid, 256);
        const int nsb = K >> 8, g = lane >> 3;
        const uint8_t* wr0 = wbase + static_cast<size_t>(min(row0, rows - 1)) * nsb * SBB;
        const uint8_t* wr1 = wbase + static_cast<size_t>(min(row0 + 1, rows - 1)) * nsb * SBB;

        float acc0[32], acc1[32];
#pragma unroll
        for (int t = 0; t < 32; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            for (int t = warp; t < cnt; t += 8) {
                const size_t a_row = static_cast<size_t>(DN ? pp[t] : pp[t] / top_k);
                const float4* xp = reinterpret_cast<const float4*>(act + a_row * K + sb * 256 + lane * 8);
                const float4 xa = xp[0], xb = xp[1];
                s_x[0][t][lane] = xa.x; s_x[1][t][lane] = xa.y; s_x[2][t][lane] = xa.z; s_x[3][t][lane] = xa.w;
                s_x[4][t][lane] = xb.x; s_x[5][t][lane] = xb.y; s_x[6][t][lane] = xb.z; s_x[7][t][lane] = xb.w;
            }
            __syncthreads();
            if (row0 < rows) {
                const uint8_t* blk0 = wr0 + static_cast<size_t>(sb) * SBB;
                const uint8_t* blk1 = wr1 + static_cast<size_t>(sb) * SBB;
                const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk0)))) * div255(blk0[2 + g]);
                const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk1)))) * div255(blk1[2 + g]);
                uint32_t w00, w01, w10, w11;
                unpack8<C, L>(blk0, lane, s_tab, w00, w01);
                unpack8<C, L>(blk1, lane, s_tab, w10, w11);
                float q0[8], q1[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    q0[j] = qval<C>(qprep<C>(j < 4 ? w00 : w01), j & 3);
                    q1[j] = qval<C>(qprep<C>(j < 4 ? w10 : w11), j & 3);
                }
                for (int t = 0; t < cnt; ++t) {
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float xs = s_x[j][t][lane];
                        s0 = fmaf(q0[j], xs, s0);
                        s1 = fmaf(q1[j], xs, s1);
                    }
                    acc0[t] = fmaf(eff0, s0, acc0[t]);
                    acc1[t] = fmaf(eff1, s1, acc1[t]);
                }
            }
            __syncthreads();
        }
        if (row0 < rows) {
            for (int t = 0; t < cnt; ++t) {
                const float v0 = warp_sum(acc0[t]);
                const float v1 = warp_sum(acc1[t]);
                if (lane == 0) {
                    out[static_cast<size_t>(pp[t]) * rows + row0] = v0;
                    if (row0 + 1 < rows) out[static_cast<size_t>(pp[t]) * rows + row0 + 1] = v1;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- tensor-core grouped kernels (prefill)
// out[pair][r] = W_row(r) . x(pair) for the pairs of one expert tile.  The weights of a 64-row block are decoded to fp16 INTEGERS (exact: ternary, E8P, S8_K q, the doubled S3..S6_K q), the float
// activations come pre-split by k_split_act into fp16 terms (hi + lo = 22 bits, mid for the 3-term mode, MODE & 4: hi only) with a power-of-two scale per 64-group; the tensor cores form the
// group sums in fp32 (mma m16n8k16 on sm_80+, two k8 steps on sm_75, WMMA on sm_70: Ling's helpers) and each group sum is scaled by eff * (1 / activation scale) in fp32.  This is the arithmetic of
// Ling's moe_tc (ling32_moe_tc.cu) for the codes it has, extended by the codes 1 (S1.5) and 7 (S2_E8P) and by the activation pre-split.  Not on HIP (the scalar grouped kernels stay there).
constexpr int kTcM = 64, kTcLd = 72, kTcCl = kTcM + 4;

#if !defined(STRATA_USE_HIP)
template <int C>
struct TcStage {   // the staged superblock of 64 rows (4-byte cp.async words covering a span of sb_bytes(C) at any byte offset), padded to 128 B
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNw = (kB + 3 + 3) / 4;
    static constexpr int kBytes = ((64 * kNw * 4) + 127) / 128 * 128;
};
template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows, int nsb, int sb, int tid) {
    constexpr int NW = TcStage<C>::kNw, B = TcStage<C>::kB;
    for (int i = tid; i < 64 * NW; i += 128) {
        const int r = i / NW, w = i - r * NW;
        const int gr = row0 + r < rows ? row0 + r : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3) + B) dk::cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * w));
    }
}
template <int C>
__device__ __forceinline__ const uint8_t* tc_stage_row(const uint8_t* stage, const uint8_t* wbase, int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(row) * nsb * TcStage<C>::kB + static_cast<size_t>(sb) * TcStage<C>::kB);
    return stage + r * TcStage<C>::kNw * 4 + (ua & 3);
}
#endif   // !STRATA_USE_HIP
constexpr int tc_nterms(int mode) { return (mode & 4) ? 1 : (mode & 1) ? 3 : 2; }
template <int C>
constexpr size_t tc_smem_bytes(int mode, int tn, size_t vx) {
#if defined(STRATA_USE_HIP)
    // HIP: no staging buffers (plain loads from global memory); the epilogue tile Cb aliases the start of the area and is at most TN * kTcCl * 4 = 17.4 KiB
    return kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#else
    return 2 * TcStage<C>::kBytes + kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#endif
}

// x [n_groups * 64] floats -> hi / lo / mid fp16 [n_groups * 64] and isc [n_groups] (the inverse of the group's power-of-two scale).  One warp per 64-group.
template <int MODE>
__global__ void __launch_bounds__(256) k_split_act(const float* __restrict__ x, size_t n_groups, __half* __restrict__ xh, __half* __restrict__ xl, __half* __restrict__ xm, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    float sc, isc;
    dk::group_pow2(am, sc, isc);
    uint2 hi, mid, lo;
    dk::split_x4<(MODE & 1) != 0>(make_float4(v.x * sc, v.y * sc, 0.0f, 0.0f), hi, mid, lo);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = hi.x;
    if (!(MODE & 4)) *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = lo.x;
    if (MODE & 1) *reinterpret_cast<uint32_t*>(xm + gi * 64 + lane * 2) = mid.x;
    if (lane == 0) isc_out[gi] = isc;
}

// grid (row blocks of 64, tiles), block 128 = 4 warps x 16 weight rows.  DN = false: out[p][r] = W_gu(r) . x[p / top_k] (x [N][K]); DN = true: out[p][r] = W_dn(r) . x[p] (x [P][K]).  Only the tiles whose
// expert has code C do any work (the launcher runs one grid per code that occurs).  Tokens of a tile beyond nt are not loaded and their 16-token MMA groups are skipped.
//
// tc_body: the tile itself.  wbase: the weight rows (row stride K / 256 superblocks); the K range is the superblocks [sb0, sb1) (split-K slices of the dense GEMM; the experts do all of them); pairs: the tile's
// pair ids (null: the tokens tok0 .. tok0 + nt - 1 of a dense GEMM); the x row of pair p is p (DN) or p / top_k, its output row is p, out[row * out_stride + r].
#if defined(STRATA_USE_HIP)
// HIP (wave32 WMMA, gfx11 / gfx12): the same tile, group arithmetic and epilogue as the CUDA body below; no cp.async / ldmatrix / mma.sync: the 64-row weight tile is decoded straight from global memory
// (each lane decodes 4 chunks of 8 weights of one row), the group step is 16x16x16 f16 WMMA with A = the weight tile (rows), B = the activation tile (tokens) from LDS, fp32 accumulators.  The accumulator
// element i of a lane is (row wmma_row_of(i, lane), token lane & 15), so the per-row group scale is read per element.
template <int C, bool DN, int MODE, int TN, int L = 0>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C, L>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    // accumulator rows of this lane (same for every token tile)
    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + dk::wmma_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * nsb * SBB;
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(sb0 * 4);
    store_x();
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(abase[i] + static_cast<size_t>(sb) * SBB))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C, L>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            __syncthreads();   // the weight tile of the group and the activation tile are complete
            dk::wacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = dk::wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const dk::wfrag_t a = dk::wmma_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = dk::wmma_f16(a, dk::wmma_load(Xh + off, lane), cg[q]);
                        if (MODE & 1) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xm + off, lane), cg[q]);
                        if (!(MODE & 4)) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = aok[i] ? Dh[i] * (static_cast<float>(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) / 255.0f) * kHalfScale : 0.0f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * c0) * cg[q][i];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}
#else
template <int C, bool DN, int MODE, int TN, int L = 0>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int SB = TcStage<C>::kBytes, NQ = TN / 16;
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* stg[2] = {smem, smem + SB};
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area and the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;   // nsb: superblocks per weight row
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    // activation tile: thread = (row phase tid >> 3, 16-byte chunk tid & 7 of the 64 halves of a group)
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C, L>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    tc_stage_issue<C>(stg[0], wbase, row0, rows, nsb, sb0, tid);
    dk::cp_async_commit();
    fetch_x(sb0 * 4);
    store_x();
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            tc_stage_issue<C>(stg[(sb - sb0 + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();   // the staged superblock (and the first activation tile) is visible
        const uint8_t* cur = stg[(sb - sb0) & 1];
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C, L>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            __syncthreads();   // the weight tile of the group is complete
            float cg[TN / 8][4];
#if defined(L32_VOLTA_PATH)   // sm_70: WMMA group step (ling32_dev.cuh); the host passes MODE without bit 2 there
            dk::volta_group_step<MODE & 3, NQ>(Ws + warp * 16 * kTcLd, Xh, Xl, Xm, kTcLd, Sx + TN + warp * 16 * dk::kVoltaCwLd, lane, cg);
#else
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4];
                dk::ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        uint32_t bh[4], bl[4], bm[4];
                        const int off = (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                        dk::ldsm_x4(bh, Xh + off);
                        if (!(MODE & 4)) dk::ldsm_x4(bl, Xl + off);
                        if (MODE & 1) dk::ldsm_x4(bm, Xm + off);
                        dk::mma16816(cg[2 * q], a, bh[0], bh[1]);
                        dk::mma16816(cg[2 * q + 1], a, bh[2], bh[3]);
                        if (MODE & 1) {
                            dk::mma16816(cg[2 * q], a, bm[0], bm[1]);
                            dk::mma16816(cg[2 * q + 1], a, bm[2], bm[3]);
                        }
                        if (!(MODE & 4)) {
                            dk::mma16816(cg[2 * q], a, bl[0], bl[1]);
                            dk::mma16816(cg[2 * q + 1], a, bl[2], bl[3]);
                        }
                    }
                }
            }
#endif
            const float effA = okA ? DhA * div255(blkA[2 + g]) * kHalfScale : 0.0f, effB = okB ? DhB * div255(blkB[2 + g]) * kHalfScale : 0.0f;
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
                tot[jj][0] += (effA * c0) * cg[jj][0];
                tot[jj][1] += (effA * c1) * cg[jj][1];
                tot[jj][2] += (effB * c0) * cg[jj][2];
                tot[jj][3] += (effB * c1) * cg[jj][3];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pair_of(c)) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
}

#endif   // STRATA_USE_HIP: tc_body

// the expert kernel: one tile of one expert per blockIdx.y; only the tiles whose expert has code C work
template <int C, bool DN, int MODE, int TN, int L = 0>
__global__ void __launch_bounds__(128) k_tc(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                            const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                            const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                            const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;   // no tensor cores below Volta: the host never launches this there
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    tc_body<C, DN, MODE, TN, L>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, xh, xl, xm, xs, out, rows, e8p);
#endif
}

// dense GEMM: out[t][r] = W_row(r) . x[t] for tokens t < N (x pre-split like the experts' activations), tile (row block blockIdx.x, token tile blockIdx.y, K slice blockIdx.z of nz): the slice's
// partial sums go to out + z * zstride (the caller sums the slices)
template <int C, int MODE, int TN, int L = 0>
__global__ void __launch_bounds__(128) k_tc_dense(const uint8_t* __restrict__ W, int rows, int K, int N, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                                  const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int nsb = K >> 8, per = nsb / gridDim.z;
    const int tok0 = blockIdx.y * TN;
    tc_body<C, true, MODE, TN, L>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, xh, xl, xm, xs, out + blockIdx.z * zstride, out_stride, e8p);
#endif
}
#include "q4_moe_i8_dev.inc"   // the int8 tensor-core tile (STRATA_Q4_PF_I8)
#if defined(STRATA_USE_HIP)
#include "q4_moe_i8_direct.inc"   // HIP: the register-direct int8 WMMA kernels (trunk projections and routed experts)
#include "q4_moe_halo.inc"        // STRATA_HALO_Q4: zero-scratch wire-direct dense + low-VGPR routed WMMA for gfx1151
#include "q4_moe_r9700.inc"       // STRATA_R9700_Q4: gfx1201 zero-scratch wire-direct dense + compacted per-code routed WMMA
#endif
// ---------------------------------------------------------------------------------------------------------------------------------------------- utilities
template <bool FWHT>
__global__ void k_quant_q8(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) dk::fwht128_warp(v, lane);
    dk::q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}
__global__ void k_fwht128(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    dk::fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

template <int L = 0>
__global__ void __launch_bounds__(32) k_debug_decode(int code, const uint8_t* __restrict__ blocks, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C, L>(s_tab, e8p, lane, 32);
        const uint8_t* blk = blocks + static_cast<size_t>(blockIdx.x) * sb_bytes(C);
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
        const float eff = D * div255(blk[2 + (lane >> 3)]);
        uint32_t w0, w1;
        unpack8<C, L>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(qprep<C>(j < 4 ? w0 : w1), j & 3) * eff;
    });
}

__global__ void k_div255(float* out) { out[threadIdx.x] = div255(threadIdx.x); }

template <bool Q8, int L = 0>
__global__ void __launch_bounds__(128) k_debug_dot(int code, const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C, L>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[1] = {W + static_cast<size_t>(min(row, rows - 1)) * nsb * sb_bytes(C)};
        float acc[1][1];
        const void* ap[1] = {act};
        row_dot<C, Q8, 1, 1, L>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0 && row < rows) out[row] = acc[0][0];
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side: the E8P table per device
std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

}  // namespace

bool moe_set_e8p_table(const uint8_t* host_2048) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t* p = const_cast<uint32_t*>(g_e8p_dev[dev & 63]);
    if (!p) {
        void* q = nullptr;
        if (cudaMalloc(&q, 2048) != cudaSuccess) return false;
        p = static_cast<uint32_t*>(q);
        g_e8p_dev[dev & 63] = p;
    }
    if (lut_mode() == 0) return cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) == cudaSuccess;   // 0.2.29: the L = 0 kernels read only this copy
    // the constant-table mode (L = 1 kernels): the constant / global tables and the mode they read
    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
    }
    const int use_const = lut_mode();
    return cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpyToSymbol(c_e8p_tab, host_2048, 2048) == cudaSuccess &&
           cudaMemcpyToSymbol(c_trit_tab, trit_host, 2048) == cudaSuccess &&
           cudaMemcpyToSymbol(g_trit_tab, trit_host, 2048) == cudaSuccess &&
           cudaMemcpyToSymbol(c_use_const_lut, &use_const, sizeof(int)) == cudaSuccess;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) return false;
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = true;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = g_e8p_dev[dev & 63] != nullptr;
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (ok && arch::monomoe_on(dev)) monomoe_swapab_init(dev);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

const uint32_t* moe_e8p_table_dev(int device) {
    int dev = device;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    }
    const uint32_t* p = g_e8p_dev[dev & 63];
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63];
    }
    return p;
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    k_fwht128<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    if (fwht) {
        const int n128 = M * (K / 128);
        k_quant_q8<true><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    } else {
        // plain Q8_1 without the rotation: treat as 128-blocks too (K % 128 == 0 for every matrix of this model)
        const int n128 = M * (K / 128);
        k_quant_q8<false><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    }
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    const dim3 grid((2 * I + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) (lut_mode() != 0 ? k_gemv<false, true, 1> : k_gemv<false, true, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
    else (lut_mode() != 0 ? k_gemv<false, false, 1> : k_gemv<false, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (out_q8) k_act<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else k_act<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    const dim3 grid((D + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) (lut_mode() != 0 ? k_gemv<true, true, 1> : k_gemv<true, true, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
    else (lut_mode() != 0 ? k_gemv<true, false, 1> : k_gemv<true, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
}

bool moe_experts_fused_ok(int top_k, int D, int I) { return top_k == 8 && I >= 128 && I <= 1024 && (I % 128) == 0 && (D & 255) == 0 && (I & 255) == 0; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load();
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n);
    }
    const int nw = I / 128, per_unit = nw * kFRB;
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    static const int mult = std::getenv("Q4_FUSED_BLK") ? std::atoi(std::getenv("Q4_FUSED_BLK")) : 4;
    int blocks = std::min(units, mult * n);
#if !defined(STRATA_USE_HIP)
    if (bw::wave_exact_on(dev)) {
        const int bw_ctas = bw::device_profile(dev).persistent_gemm_ctas;
        if (bw_ctas > 0) blocks = std::min(units, std::getenv("Q4_FUSED_BLK") ? mult * n : bw_ctas);
    }
#endif
    (lut_mode() != 0 ? k_fused<1> : k_fused<0>)<<<blocks, nw * 32, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs, e8p_dev());
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp) {
    grouped_free(w);
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / kGNT + n_exp + 1;
    bool ok = true;
    ok = ok && cudaMalloc(&w.perm, sizeof(int) * max_pairs) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_e, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_j, sizeof(int) * w.max_tiles) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_start, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_cnt, sizeof(int) * n_exp) == cudaSuccess;
    ok = ok && cudaMalloc(&w.ntiles, sizeof(int)) == cudaSuccess;
    if (!ok) grouped_free(w);
    return ok;
}

void grouped_free(GroupWork& w) {
    cudaFree(w.perm); cudaFree(w.tile_e); cudaFree(w.tile_j); cudaFree(w.exp_start); cudaFree(w.exp_cnt); cudaFree(w.ntiles);
    cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
    cudaFree(w.code_tile_e); cudaFree(w.code_tile_j); cudaFree(w.code_ntiles);
    w = GroupWork{};
}

void rdna2_grouped_route(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s) {
    w.use_code_lists = false;
    if (w.n_exp <= 256) {
        k_route_rdna23<<<1, 256, 0, s>>>(idx, P, w.n_exp, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, nullptr, nullptr, 0, nullptr, 32);
    } else {
        k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, 32);
    }
}

void rdna2_grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                      cudaStream_t s, int host_ntiles) {
    if (host_ntiles == 0) return;
    int max_tiles = std::min(w.max_tiles, P / 32 + w.n_exp + 1);
    if (host_ntiles > 0 && w.n_exp <= 256) max_tiles = std::min(max_tiles, host_ntiles);
    const dim3 grid((2 * I + 15) / 16, max_tiles);
    (lut_mode() != 0 ? k_grouped_rdna2_t32<false, 1> : k_grouped_rdna2_t32<false, 0>)<<<grid, 256, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void rdna2_grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                      cudaStream_t s, int host_ntiles) {
    if (host_ntiles == 0) return;
    int max_tiles = std::min(w.max_tiles, P / 32 + w.n_exp + 1);
    if (host_ntiles > 0 && w.n_exp <= 256) max_tiles = std::min(max_tiles, host_ntiles);
    const dim3 grid((D + 15) / 16, max_tiles);
    (lut_mode() != 0 ? k_grouped_rdna2_t32<true, 1> : k_grouped_rdna2_t32<true, 0>)<<<grid, 256, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT);
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
#if defined(STRATA_USE_HIP)
    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    if (bucket_moe && halo_q4_fast()) {
        if (Q8Blk* q8 = halo_q8_quant(x, static_cast<size_t>(P / top_k), D, s)) {
            (lut_mode() != 0 ? k_halo_bucketed_moe_vdot4<false, false, 1> : k_halo_bucketed_moe_vdot4<false, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT, top_k, 2 * I, D, I, q8, gu, e8p_dev());
            return;
        }
    }
#endif
    (lut_mode() != 0 ? k_grouped<false, false, 1> : k_grouped<false, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
#if defined(STRATA_USE_HIP)
    static const bool bucket_moe = halo_q4_env_sub("STRATA_HALO_Q4_BUCKET_MOE", true);
    if (bucket_moe && halo_q4_fast()) {
        if (Q8Blk* q8 = halo_q8_quant(act, static_cast<size_t>(P), I, s)) {
            (lut_mode() != 0 ? k_halo_bucketed_moe_vdot4<true, false, 1> : k_halo_bucketed_moe_vdot4<true, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT, top_k, D, I, I, q8, ye, e8p_dev());
            return;
        }
    }
#endif
    (lut_mode() != 0 ? k_grouped<true, false, 1> : k_grouped<true, false, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

void grouped_gu_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* x, float* gu,
                   cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    (lut_mode() != 0 ? k_grouped<false, true, 1> : k_grouped<false, true, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn_q8(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const Q8Blk* act, float* ye,
                   cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, std::min(P, P / kGNT + w.n_exp + 1));
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    (lut_mode() != 0 ? k_grouped<true, true, 1> : k_grouped<true, true, 0>)<<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side of the tensor-core grouped kernels
namespace {
struct TcArgs {
    const GroupWork* w;
    const uint8_t* sec4;
    const ExpertDesc* desc;
    int layer_base;
    const uint8_t* const* slab_ptrs;
    int P, top_k, rows, K, I;
    float* out;
    unsigned mask;
    cudaStream_t s;
};

template <bool DN, int MODE, int TN, int C>
void tc_run(const TcArgs& a) {
#if defined(STRATA_USE_HIP)
    const size_t smem = tc_smem_bytes<C>(MODE, TN, 0);
#else
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
#endif
    auto kern = k_tc<C, DN, MODE, TN, 0>;
    if constexpr (C == 1 || C == 7) {   // the run-time table mode (lut_mode) only for the codes with a table
        if (lut_mode() != 0) kern = k_tc<C, DN, MODE, TN, 1>;
    }
#if !defined(STRATA_USE_HIP)
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
#endif
    const GroupWork& w = *a.w;
    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    kern<<<grid, 128, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I, w.xh, w.xl, w.xm, w.xs, a.out, e8p_dev());
    {
        static bool said = false;
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess && !said) {
            said = true;
            std::fprintf(stderr, "q4lite: tensor-core expert kernel (code %d, TN %d) did not launch: %s (dynamic smem %zu, grid %u x %u)\n", C, TN, cudaGetErrorString(le), smem, grid.x, grid.y);
        }
    }
}
template <bool DN, int MODE, int TN>
void tc_codes(const TcArgs& a) {
    if (a.mask & (1u << 1)) tc_run<DN, MODE, TN, 1>(a);
    if (a.mask & (1u << 3)) tc_run<DN, MODE, TN, 3>(a);
    if (a.mask & (1u << 4)) tc_run<DN, MODE, TN, 4>(a);
    if (a.mask & (1u << 5)) tc_run<DN, MODE, TN, 5>(a);
    if (a.mask & (1u << 6)) tc_run<DN, MODE, TN, 6>(a);
    if (a.mask & (1u << 7)) tc_run<DN, MODE, TN, 7>(a);
    if (a.mask & (1u << 8)) tc_run<DN, MODE, TN, 8>(a);
}
template <bool DN, int MODE>
void tc_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc_codes<DN, MODE, 64>(a); break;
    case 32: tc_codes<DN, MODE, 32>(a); break;
    default: tc_codes<DN, MODE, 16>(a); break;
    }
}
template <bool DN>
void tc_mode(int mode, const TcArgs& a) {
    switch (mode) {
    case 1: tc_tn<DN, 1>(a); break;
    case 4: tc_tn<DN, 4>(a); break;
    default: tc_tn<DN, 0>(a); break;
    }
}

bool tc_is_volta(int dev) {
#if defined(STRATA_USE_HIP)
    (void) dev;
    return false;
#else
    int maj = 0, mnr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
    return maj == 7 && mnr == 0;
#endif
}

// x [n_rows][K] floats -> the fp16 terms and scales in w
bool tc_split(GroupWork& w, const float* x, size_t n_rows, int K, int mode, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    const bool want_mid = (mode & 1) != 0;
    if (elems > w.x_cap || (want_mid && !w.xm)) {
        scratch_epoch_bump();
        cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
        w.xh = w.xl = w.xm = nullptr;
        w.xs = nullptr;
        const size_t cap = std::max(elems, w.x_cap);
        bool ok = cudaMalloc(reinterpret_cast<void**>(&w.xh), cap * 2) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.xl), cap * 2) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&w.xs), cap / 64 * 4) == cudaSuccess && (!want_mid || cudaMalloc(reinterpret_cast<void**>(&w.xm), cap * 2) == cudaSuccess);
        if (!ok) { cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs); w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0; return false; }
        w.x_cap = cap;
    }
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (mode & 1) k_split_act<1><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else if (mode & 4) k_split_act<4><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else k_split_act<0><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    return true;
}

#include "q4_moe_i8_host.inc"   // tc8_go: the int8 tensor-core grouped experts
#include "q4_moe_unified_prefill.cuh"   // Phase 2 PR 2.4: unified single-grid multi-codec MoE prefill + fused GDN input GEMM

bool tc_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int mode,
           unsigned mask, cudaStream_t s) {
    if (w.tn == 0) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (g_pf_i8_moe > 0 && tc8_available(dev)) {
        const int ns_moe = bw::pf_ns1_on(dev) ? 1 : tc8_ns(g_pf_i8_moe);
#if !defined(STRATA_USE_HIP)
        const bool use_unified = (g_moe_unified_override >= 0) ? (g_moe_unified_override != 0) : arch::moe_unified_on(dev);
        if (use_unified) {
            return tc8_unified_go(dn, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, out, ns_moe, mask, dev, s);
        }
#endif
        return tc8_go(dn, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, out, ns_moe, mask, s);
    }
    if (tc_is_volta(dev)) mode &= ~4;   // the WMMA group step uses both terms
    const int K = dn ? I : D;
    if (!tc_split(w, x, dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k), K, mode, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    if (dn) tc_mode<true>(mode, a);
    else tc_mode<false>(mode, a);
    return true;
}
}  // namespace

bool grouped_tc_available(int device) {
#if defined(STRATA_USE_HIP)
    // wave32 WMMA: gfx11 (RDNA3 / 3.5) and gfx12 (RDNA4)
    cudaDeviceProp dp{};
    return cudaGetDeviceProperties(&dp, device < 0 ? 0 : device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
#else
    int maj = 0;
    return cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device < 0 ? 0 : device) == cudaSuccess && maj >= 7;
#endif
}
bool grouped_tc_code_ok(int code) { return code == 1 || (code >= 3 && code <= 8); }

// ---------------------------------------------------------------------------------------------------------------------------------------------- dense GEMM on the tensor cores (q4_prefill.hpp)
namespace {
__global__ void k_swiglu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q4_swiglu(g[i], u[i], 0.0f, 0);
}
}  // namespace
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) { k_swiglu_mul<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(g, u, out, n); }

int g_dense_tc_min_n = 0;
int g_dense_tc_mode = 0;
int g_pf_i8_moe = 0;
int g_pf_i8_dense = 0;
int g_moe_unified_override = -1;

// R <= 8 rows of a packed S8_K matrix, one warp per token, fp32 arithmetic on the float activations (both CUDA and HIP)
namespace {
template <int R>
__global__ void __launch_bounds__(128) k_s8_rows_tok(const int8_t* __restrict__ q, const float* __restrict__ ep, int K, int N, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0), xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(r) * K + sb * 256 + idx0);
            const float eff = ep[static_cast<size_t>(r) * (K >> 6) + sb * 4 + g];
            const uint32_t ww[2] = {w.x, w.y};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
    }
}
}  // namespace

#if !defined(STRATA_USE_HIP)
namespace {

template <int MODE, int TN>
__global__ void __launch_bounds__(128) k_tc_dense_p(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const __half* __restrict__ xh, const __half* __restrict__ xl,
                                                    const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    constexpr int NQ = TN / 16;
    extern __shared__ __align__(128) uint8_t smem[];
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    float* Sx = reinterpret_cast<float*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM, tok0 = blockIdx.y * TN;
    const int nt = min(TN, N - tok0);
    const int nsb = K >> 8, ngr = K >> 6, per = nsb / gridDim.z;
    const int gi0 = blockIdx.z * per * 4, gi1 = (blockIdx.z + 1) * per * 4;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) xrow[q] = (xr0 + 16 * q < nt) ? (tok0 + xr0 + 16 * q) : -1;
    const int sxrow = tid < nt ? (tok0 + tid) : -1;
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(gi0);
    store_x();
    __syncthreads();
    for (int gi = gi0; gi < gi1; ++gi) {
        if (gi + 1 < gi1) fetch_x(gi + 1);
        uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
        const int8_t* qg = qp + static_cast<size_t>(grow) * K + static_cast<size_t>(gi) * 64 + half_;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 u = *reinterpret_cast<const uint2*>(qg + c * 8);
            const uint32_t w[2] = {u.x, u.y};
            wd[c] = dk::decode8_int<8>(w);
        }
        __syncthreads();
        float cg[TN / 8][4];
#if defined(L32_VOLTA_PATH)
        dk::volta_group_step<MODE & 3, NQ>(Ws + warp * 16 * kTcLd, Xh, Xl, Xm, kTcLd, Sx + TN + warp * 16 * dk::kVoltaCwLd, lane, cg);
#else
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0.0f;
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            uint32_t a[4];
            dk::ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q * 16 < nt) {
                    uint32_t bh[4], bl[4], bm[4];
                    const int off = (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    dk::ldsm_x4(bh, Xh + off);
                    if (!(MODE & 4)) dk::ldsm_x4(bl, Xl + off);
                    if (MODE & 1) dk::ldsm_x4(bm, Xm + off);
                    dk::mma16816(cg[2 * q], a, bh[0], bh[1]);
                    dk::mma16816(cg[2 * q + 1], a, bh[2], bh[3]);
                    if (MODE & 1) {
                        dk::mma16816(cg[2 * q], a, bm[0], bm[1]);
                        dk::mma16816(cg[2 * q + 1], a, bm[2], bm[3]);
                    }
                    if (!(MODE & 4)) {
                        dk::mma16816(cg[2 * q], a, bl[0], bl[1]);
                        dk::mma16816(cg[2 * q + 1], a, bl[2], bl[3]);
                    }
                }
            }
        }
#endif
        const float effA = okA ? ep[static_cast<size_t>(row0 + rA) * ngr + gi] : 0.0f;
        const float effB = okB ? ep[static_cast<size_t>(row0 + rB) * ngr + gi] : 0.0f;
#pragma unroll
        for (int jj = 0; jj < TN / 8; ++jj) {
            const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
            tot[jj][0] += (effA * c0) * cg[jj][0];
            tot[jj][1] += (effA * c1) * cg[jj][1];
            tot[jj][2] += (effB * c0) * cg[jj][2];
            tot[jj][3] += (effB * c1) * cg[jj][3];
        }
        __syncthreads();
        if (gi + 1 < gi1) store_x();
    }
    float* out_z = out + blockIdx.z * zstride;
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTcM; i += 128) {
        const int c = i / kTcM, r = i % kTcM;
        if (c < nt && row0 + r < rows) out_z[static_cast<size_t>(tok0 + c) * out_stride + row0 + r] = Cb[c * kTcCl + r];
    }
#endif
}

template <int MODE, int TN>
void dense_run_p(const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const int nterms = (MODE & 4) ? 1 : ((MODE & 1) ? 3 : 2);
    const size_t main_sm = (kTcM + static_cast<size_t>(nterms) * TN) * kTcLd * 2 + TN * 4 + dk::volta_extra_smem();
    const size_t cb_sm = static_cast<size_t>(TN) * kTcCl * 4;
    const size_t smem = main_sm > cb_sm ? main_sm : cb_sm;
    auto kern = k_tc_dense_p<MODE, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(qp, ep, rows, K, N, g.xh, g.xl, g.xm, g.xs, out, out_stride, zstride);
}
inline void dense_mode_p(int mode, int tn, const int8_t* qp, const float* ep, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (mode == 1) {
        if (tn == 64) dense_run_p<1, 64>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (tn == 32) dense_run_p<1, 32>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else dense_run_p<1, 16>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    } else if (mode == 4) {
        if (tn == 64) dense_run_p<4, 64>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (tn == 32) dense_run_p<4, 32>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else dense_run_p<4, 16>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    } else {
        if (tn == 64) dense_run_p<0, 64>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (tn == 32) dense_run_p<0, 32>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
        else dense_run_p<0, 16>(qp, ep, rows, K, N, g, out, out_stride, zstride, nz, s);
    }
}

struct DenseWs {
    GroupWork g;   // only the pre-split activation buffers are used
    float* part = nullptr;
    size_t part_cap = 0;
#ifdef STRATA_RTX30_CUDA
    const float* last_x = nullptr;
    int last_N = 0;
    int last_K = 0;
    int last_i8 = -1;
    int last_mode = -1;
#endif  // STRATA_RTX30_CUDA
};
std::mutex g_dw_mu;
std::map<cudaStream_t, DenseWs>& dense_map() {
    static std::map<cudaStream_t, DenseWs> m;
    return m;
}

template <int C, int MODE, int TN>
void dense_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
    auto kern = k_tc_dense<C, MODE, TN, 0>;
    if constexpr (C == 1 || C == 7) {
        if (lut_mode() != 0) kern = k_tc_dense<C, MODE, TN, 1>;
    }
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(W, rows, K, N, g.xh, g.xl, g.xm, g.xs, out, out_stride, zstride, e8p_dev());
}
template <int C, int MODE>
void dense_tn(int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (tn == 64) dense_run<C, MODE, 64>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (tn == 32) dense_run<C, MODE, 32>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dense_run<C, MODE, 16>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
}
template <int C>
void dense_mode(int mode, int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    switch (mode) {
    case 1: dense_tn<C, 1>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    case 4: dense_tn<C, 4>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    default: dense_tn<C, 0>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    }
}

// out[t][r] = sum_z part[z][t][r], fixed order
__global__ void k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}
#include "q4_moe_i8_dense.inc"   // dense8_ns: the int8 tensor-core dense GEMM launchers
}  // namespace

#ifdef STRATA_RTX30_CUDA
static bool dense_gemm_cuda_impl(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s, bool reuse_split) {
#else  // not STRATA_RTX30_CUDA: the base text
bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
#endif  // STRATA_RTX30_CUDA
    if ((!W && !(code == 8 && qp && ep)) || (K & 255) || N < 1 || rows < 1) return false;
    {
        int dv = 0;
        cudaGetDevice(&dv);
        if (!grouped_tc_available(dv)) return false;   // Pascal and older: no tensor cores, the scalar GEMV stays
    }
    if (rows <= 8 && code == 8 && qp && ep) {
        const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
        switch (rows) {
        case 1: k_s8_rows_tok<1><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 2: k_s8_rows_tok<2><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 3: k_s8_rows_tok<3><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 4: k_s8_rows_tok<4><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        default: k_s8_rows_tok<8><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        }
        return true;
    }
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    int mode = g_dense_tc_mode;
    if (tc_is_volta(dev)) mode &= ~4;
    if (mode != 1 && mode != 4) mode = 0;
    DenseWs* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    const int i8 = (g_pf_i8_dense > 0 && tc8_available(dev)) ? tc8_ns(g_pf_i8_dense) : 0;   // STRATA_Q4_PF_I8: int8 tensor cores (sm_80+)
    // Blackwell Stage 2 dense trunk prefill:
    //   1) Optional cublasLt FP8 E4M3 Tensor-Core GEMM for large dense trunk matrices (rows>=512, N>=128, K>=512)
    //   2) 2-stage 16B cp.async INT8 m16n8k32 directly reusing resident packed S8_K (qp, ep) with 0x4B400000 fast I2F
    if (bw::cublaslt_on(dev) && (code == 8 || code == 6) && (N >= 512 && rows >= 256 && K >= 256)) {
#ifdef STRATA_RTX30_CUDA
        if (bw_dense_gemm_cublaslt_fp8(W, code, qp, ep, rows, K, x, N, out, out_stride, dev, s)) {
            ws->last_x = nullptr;
            return true;
        }
    }
    const bool rtx30_on = strata::core::rtx30_q4_active(dev);
    const bool can_reuse = reuse_split && rtx30_on &&
                           ws->last_x == x && ws->last_N == N && ws->last_K == K &&
                           ws->last_i8 == i8 && ws->last_mode == mode;
    if (!can_reuse) {
        if (i8 ? !tc8_split(ws->g, x, static_cast<size_t>(N), K, i8, s) : !tc_split(ws->g, x, static_cast<size_t>(N), K, mode, s)) {
            ws->last_x = nullptr;
            return false;
        }
        ws->last_x = x;
        ws->last_N = N;
        ws->last_K = K;
        ws->last_i8 = i8;
        ws->last_mode = mode;
#else  // not STRATA_RTX30_CUDA: the base text
        if (bw_dense_gemm_cublaslt_fp8(W, code, qp, ep, rows, K, x, N, out, out_stride, dev, s)) return true;
#endif  // STRATA_RTX30_CUDA
    }
#ifdef STRATA_RTX30_CUDA
#else  // not STRATA_RTX30_CUDA: the base text
    if (i8 ? !tc8_split(ws->g, x, static_cast<size_t>(N), K, i8, s) : !tc_split(ws->g, x, static_cast<size_t>(N), K, mode, s)) return false;
#endif  // STRATA_RTX30_CUDA
    if (i8 && bw::pf_i8_bw_on(dev) && code == 8 && qp && ep && N >= 16) {
        if (bw_dense_gemm_qp(qp, ep, rows, K, N, i8, reinterpret_cast<const int8_t*>(ws->g.xh),
                             reinterpret_cast<const int8_t*>(ws->g.xl), ws->g.xs, out, out_stride, dev, s)) {
            return true;
        }
    }
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    const bool bw_wave = bw::wave_fast_on(dev);
    const int bw_sms = bw_wave ? bw::device_profile(dev).sm_count : 0;
    const int target_tn = bw_wave ? bw_sms : 160;
    const int target_nz = bw_wave ? bw::device_profile(dev).persistent_gemm_ctas : 256;
    const int target_64 = bw_wave ? bw_sms : 192;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= target_tn) { tn = cand; break; }
    }
    static const int force_tn = std::getenv("STRATA_Q4_DENSE_TN") ? std::atoi(std::getenv("STRATA_Q4_DENSE_TN")) : 0;
    if (force_tn == 16 || force_tn == 32 || force_tn == 64) tn = force_tn;
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < target_nz && nz < 8 && nsb % (nz * 2) == 0 && nsb / (nz * 2) >= 4) nz *= 2;
    if (i8 && tn < 64 && !(force_tn == 16 || force_tn == 32)) {
        // int8 path, few rows and long K (the hyper-connection down projection: 256 rows, K = 8192): the 64-token tile with the K axis split beats 16-token tiles that each walk all of K
        const int tt64 = (N + 63) / 64;
        for (int z = 1; z <= 8; z *= 2) {
            if (nsb % z == 0 && nsb / z >= 4 && rb * tt64 * z >= target_64) {
                tn = 64;
                tt = tt64;
                nz = z;
                break;
            }
        }
    }
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (nz > 1) {
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
            scratch_epoch_bump();
            cudaFree(ws->part);
            ws->part = nullptr;
            ws->part_cap = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need * 4) != cudaSuccess) { ws->part = nullptr; return false; }
            ws->part_cap = need;
        }
        dst = ws->part;
        stride = rows;
        zstride = static_cast<size_t>(N) * rows;
    }
    static const bool pack_p = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
#ifdef STRATA_RTX30_CUDA
    if (code == 8 && qp && ep && (!W || pack_p || rtx30_on)) {
#else  // not STRATA_RTX30_CUDA: the base text
    if (code == 8 && qp && ep && (!W || pack_p)) {
#endif  // STRATA_RTX30_CUDA
        if (i8) dense8_ns_p(i8, tn, qp, ep, rows, K, N, ws->g, dst, stride, zstride, nz, s);
        else dense_mode_p(mode, tn, qp, ep, rows, K, N, ws->g, dst, stride, zstride, nz, s);
    } else if (i8) {
        switch (code) {
        case 4: dense8_ns<4>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        case 5: dense8_ns<5>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        case 6: dense8_ns<6>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        default: dense8_ns<8>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        }
    } else switch (code) {
    case 4: dense_mode<4>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 5: dense_mode<5>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 6: dense_mode<6>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    default: dense_mode<8>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, nz, zstride, N, rows, out, out_stride);
    return true;
}
#ifdef STRATA_RTX30_CUDA
bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_cuda_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, /*reuse_split=*/false);
}
#endif  // STRATA_RTX30_CUDA
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
#ifdef STRATA_RTX30_CUDA
    return dense_gemm_cuda_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, /*reuse_split=*/true);
#else  // not STRATA_RTX30_CUDA: the base text
    return dense_gemm(W, code, rows, K, qp, ep, x, N, out, out_stride, s);
#endif  // STRATA_RTX30_CUDA
}
bool dense_gemm_fwht(const uint8_t*, int, int, int, const int8_t*, const float*, const float*, int, float*, int, cudaStream_t) { return false; }
bool dense_gemm_fwht_h16(const uint8_t*, int, int, int, const uint16_t*, int, float*, int, cudaStream_t) { return false; }

void dense_release() {
#ifdef Q4I8_PROF
    {
        unsigned long long h[32];
        cudaDeviceSynchronize();
        if (cudaMemcpyFromSymbol(h, g_i8prof, sizeof h) == cudaSuccess) {
            static const char* nm[8] = {"prologue", "stage wait+sync", "decode", "sync1", "mma", "epilogue", "sync2+store_x", "final"};
            for (int k = 0; k < 2; ++k) {
                const unsigned long long* p = h + 16 * k;
                std::fprintf(stderr, "i8prof %s: %llu blocks, mean block %.0f cycles;", k ? "dense" : "experts", p[8], p[8] ? double(p[9]) / double(p[8]) : 0.0);
                for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s %.1f%%", nm[i], p[9] ? 100.0 * double(p[i]) / double(p[9]) : 0.0);
                std::fprintf(stderr, "\n");
            }
        }
    }
#endif
    std::lock_guard<std::mutex> lk(g_dw_mu);
    if (!dense_map().empty()) scratch_epoch_bump();
    for (auto& kv : dense_map()) {
        grouped_free(kv.second.g);
        cudaFree(kv.second.part);
    }
    dense_map().clear();
    bw_prefill_release();
}
#else
// HIP (gfx11 / gfx12): the dense projections stay on Ling's WMMA GEMM (gemv_sk) unless STRATA_Q4_PF_I8 is on; then they run on the int8 WMMA tile (q4_moe_i8_dev.inc), the same split-K logic as the CUDA path.
namespace {
struct DenseWsH {
    GroupWork g;   // only the pre-split activation buffers are used
    float* part = nullptr;
    size_t part_cap = 0;
    int8_t* dq = nullptr;   // k_i8_dir: planar int8 weights / group scales decoded per call for matrices without a packed copy
    float* de = nullptr;
    size_t dq_cap = 0, de_cap = 0;
};
std::mutex g_dw_mu;
std::map<cudaStream_t, DenseWsH>& dense_map() {
    static std::map<cudaStream_t, DenseWsH> m;
    return m;
}
__global__ void k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}
#include "q4_moe_i8_dense.inc"   // dense8_ns: the int8 WMMA dense GEMM launchers
}  // namespace

// Internal helper for HIP dense_gemm: split_mode 0 = normal tc8_split, 1 = reuse existing split in ws->g,
// 2 = fused FWHT-128 + split (FP32 x), 3 = fused FP16->FWHT-128 + split (y16).
static bool dense_gemm_hip_impl(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep,
                                const void* x_in, int N, float* out, int out_stride, cudaStream_t s, int split_mode) {
    if ((!W && !(code == 8 && qp && ep)) || (K & 255) || N < 1 || rows < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (split_mode == 0 && W && N >= 16 && rows >= 9 && (code == 4 || code == 5 || code == 6 || code == 8) && !rdna23_exact_enabled() && rdna23_rdna2_pf_on(dev)) {   // STRATA_RDNA23 (RX 6700 XT)
        const float* x = static_cast<const float*>(x_in);
        const dim3 grid(static_cast<unsigned>((rows + 15) / 16), static_cast<unsigned>((N + 31) / 32));
        switch (code) {
        case 4: k_rdna2_dense_f32<4><<<grid, 256, 0, s>>>(W, rows, K, N, x, out, out_stride); break;
        case 5: k_rdna2_dense_f32<5><<<grid, 256, 0, s>>>(W, rows, K, N, x, out, out_stride); break;
        case 6: k_rdna2_dense_f32<6><<<grid, 256, 0, s>>>(W, rows, K, N, x, out, out_stride); break;
        default: k_rdna2_dense_f32<8><<<grid, 256, 0, s>>>(W, rows, K, N, x, out, out_stride); break;
        }
        return true;
    }
    if (rows <= 8 && split_mode == 0 && code == 8 && qp && ep && (!W || strata::core::q4_arch_flag("STRATA_Q4_PACK_S8"))) {
        const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
        const float* xf = static_cast<const float*>(x_in);
        switch (rows) {
        case 1: k_s8_rows_tok<1><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 2: k_s8_rows_tok<2><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 3: k_s8_rows_tok<3><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        case 4: k_s8_rows_tok<4><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        default: k_s8_rows_tok<8><<<blocks, 128, 0, s>>>(qp, ep, K, N, xf, out, out_stride); break;
        }
        return true;
    }
    if (g_pf_i8_dense <= 0) return false;
    const int halo_m = halo_q4_mode(dev);
    const int r9700_m = r9700_pf_mode(dev);
    static const bool r9700_reuse = r9700_pf_env_sub("STRATA_R9700_Q4_PF_REUSE", true);
    const bool r9700_reuse_ok = r9700_m != 0 && r9700_reuse;
    if (rows <= 8) {
        if (W && split_mode == 0 && halo_m == 2 && code == 8 && N >= 16) {
            const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
            const float* xf = static_cast<const float*>(x_in);
            switch (rows) {
            case 1: k_halo_s8_rows_tok<1><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 2: k_halo_s8_rows_tok<2><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 3: k_halo_s8_rows_tok<3><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            case 4: k_halo_s8_rows_tok<4><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            default: k_halo_s8_rows_tok<8><<<blocks, 128, 0, s>>>(W, rows, K, N, xf, out, out_stride); break;
            }
            return true;
        }
        return false;   // stock: rows <= 8 (the hyper-connection inject): Ling's path
    }
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    if (!tc8_available(dev)) return false;
    if (split_mode >= 2 && halo_m == 0 && !r9700_reuse_ok) return false;
    static const int halo_ns = halo_q4_env_sub_int("STRATA_HALO_Q4_PF_I8_NS", 1);   // FAST default: 1-slice INT8 WMMA (36/36 golden PASS; =2 restores 2-slice)
    static const int r9700_ns = r9700_pf_env_sub_int("STRATA_R9700_Q4_PF_I8_NS", 2);
    const int i8 = (halo_m == 2 && (halo_ns == 1 || halo_ns == 2)) ? halo_ns
                 : (r9700_m == 2 && (r9700_ns == 1 || r9700_ns == 2)) ? r9700_ns
                 : tc8_ns(g_pf_i8_dense);
    DenseWsH* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    static const bool r9700_f16 = r9700_pf_env_sub("STRATA_R9700_Q4_PF_F16_WMMA", true);
    if (W && r9700_m == 2 && r9700_f16 && N >= 32) {
        if (r9700_f16_prep_mode(ws->g, x_in, static_cast<size_t>(N), K, split_mode, s)) {
            const int nsb16 = K >> 8;
            const int nq16 = (N >= 128) ? 4 : ((N >= 64) ? 2 : 1);
            const int bn16 = 2 * nq16 * 16;
            const int blk16 = ((rows + 127) / 128) * ((N + bn16 - 1) / bn16);
            int z16 = 1;
            while (blk16 * z16 < 128 && z16 < 8 && nsb16 % (z16 * 2) == 0 && nsb16 / (z16 * 2) >= 2) z16 *= 2;
            float* dst16 = out;
            int str16 = out_stride;
            size_t zs16 = 0;
            if (z16 > 1) {
                const size_t need16 = static_cast<size_t>(z16) * N * rows;
                if (need16 > ws->part_cap) {
                    cudaFree(ws->part); ws->part = nullptr; ws->part_cap = 0;
                    if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need16 * 4) != cudaSuccess) { ws->part = nullptr; z16 = 1; }
                    else ws->part_cap = need16;
                }
                if (z16 > 1) { dst16 = ws->part; str16 = rows; zs16 = static_cast<size_t>(N) * rows; }
            }
            r9700_f16_dir_wire_code(code, nq16, W, rows, K, N, ws->g, dst16, str16, zs16, z16, s);
            if (z16 > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z16, zs16, N, rows, out, out_stride);
            return true;
        }
    }
    const size_t elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (split_mode == 1) {
        if ((halo_m == 0 && !r9700_reuse_ok) || elems > ws->g.x_cap || !ws->g.xh || !ws->g.xs) {
            if (!tc8_split(ws->g, static_cast<const float*>(x_in), static_cast<size_t>(N), K, i8, s)) return false;
        }
    } else if (split_mode == 2 || split_mode == 3) {
        if (elems > ws->g.x_cap || !ws->g.xh || !ws->g.xl || !ws->g.xs) {
            scratch_epoch_bump();
            cudaFree(ws->g.xh); cudaFree(ws->g.xl); cudaFree(ws->g.xm); cudaFree(ws->g.xs);
            ws->g.xh = ws->g.xl = ws->g.xm = nullptr;
            ws->g.xs = nullptr;
            const size_t cap = std::max(elems, ws->g.x_cap);
            const bool ok = cudaMalloc(reinterpret_cast<void**>(&ws->g.xh), cap * 2) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&ws->g.xl), cap * 2) == cudaSuccess &&
                            cudaMalloc(reinterpret_cast<void**>(&ws->g.xs), cap / 64 * 4) == cudaSuccess;
            if (!ok) {
                cudaFree(ws->g.xh); cudaFree(ws->g.xl); cudaFree(ws->g.xm); cudaFree(ws->g.xs);
                ws->g.xh = ws->g.xl = ws->g.xm = nullptr; ws->g.xs = nullptr; ws->g.x_cap = 0;
                return false;
            }
            ws->g.x_cap = cap;
        }
        const size_t n128 = elems / 128;
        const unsigned blocks = static_cast<unsigned>((n128 + 3) / 4);
        if (split_mode == 3) {
            if (i8 >= 2) k_halo_fwht_split_i8<true, 2><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<int8_t*>(ws->g.xh), reinterpret_cast<int8_t*>(ws->g.xl), ws->g.xs);
            else k_halo_fwht_split_i8<true, 1><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<int8_t*>(ws->g.xh), reinterpret_cast<int8_t*>(ws->g.xl), ws->g.xs);
        } else {
            if (i8 >= 2) k_halo_fwht_split_i8<false, 2><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<int8_t*>(ws->g.xh), reinterpret_cast<int8_t*>(ws->g.xl), ws->g.xs);
            else k_halo_fwht_split_i8<false, 1><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<int8_t*>(ws->g.xh), reinterpret_cast<int8_t*>(ws->g.xl), ws->g.xs);
        }
    } else {
        if (!tc8_split(ws->g, static_cast<const float*>(x_in), static_cast<size_t>(N), K, i8, s)) return false;
    }
    static const int use_dir = std::getenv("STRATA_Q4_PF_I8_DIR") ? std::atoi(std::getenv("STRATA_Q4_PF_I8_DIR")) : 1;   // 0: the LDS tile (q4_moe_i8_dev.inc) instead of the register-direct kernel
    if ((use_dir && N >= 16) || (!W && qp && ep)) {
        const int nsb_d = K >> 8;
        const int nq = N >= 64 ? 4 : N >= 32 ? 2 : 1;
        const int blocks = ((rows + 127) / 128) * ((N + nq * 16 - 1) / (nq * 16));
        const int z_target = (halo_m == 2) ? 80 : 192;   // FAST on 40-CU Strix Halo: 2 blocks/CU saturates CUs without split-K overhead
        int z = 1;
        while (blocks * z < z_target && z < 8 && nsb_d % (z * 2) == 0 && nsb_d / (z * 2) >= 2) z *= 2;
        float* dst_d = out;
        int stride_d = out_stride;
        size_t zstride_d = 0;
        if (z > 1) {
            const size_t need = static_cast<size_t>(z) * N * rows;
            if (need > ws->part_cap) {
                scratch_epoch_bump();
                cudaFree(ws->part);
                ws->part = nullptr;
                ws->part_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need * 4) != cudaSuccess) { ws->part = nullptr; return false; }
                ws->part_cap = need;
            }
            dst_d = ws->part;
            stride_d = rows;
            zstride_d = static_cast<size_t>(N) * rows;
        }
        static const bool r9700_wire = r9700_pf_env_sub("STRATA_R9700_Q4_PF_WIRE", true);
        if (W && r9700_m != 0 && r9700_wire) {
            if (i8 >= 2) r9700_dir_wire_code<2>(code, nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            else r9700_dir_wire_code<1>(code, nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
            return true;
        }
        static const bool halo_wire = halo_q4_env_sub("STRATA_HALO_Q4_DIR_WIRE", true);
        if (W && halo_m != 0 && halo_wire) {
            if (i8 >= 2) halo_dir_wire_code<2>(code, nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            else halo_dir_wire_code<1>(code, nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
            return true;
        }
        if ((!qp || !ep) && code == 8 && rdna23_pf_direct_on(dev)) {
            if (i8 >= 2) dir_s8_nq<2>(nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            else dir_s8_nq<1>(nq, W, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
            if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
            return true;
        }
        const int8_t* q = qp;
        const float* e = ep;
        if (!q || !e) {   // no packed copy: decode the matrix into a scratch (per call)
            const size_t nq_b = static_cast<size_t>(rows) * K, ne = static_cast<size_t>(rows) * (K >> 6);
            if (nq_b > ws->dq_cap) {
                scratch_epoch_bump();
                cudaFree(ws->dq);
                ws->dq = nullptr;
                ws->dq_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->dq), nq_b) != cudaSuccess) { ws->dq = nullptr; return false; }
                ws->dq_cap = nq_b;
            }
            if (ne > ws->de_cap) {
                scratch_epoch_bump();
                cudaFree(ws->de);
                ws->de = nullptr;
                ws->de_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->de), ne * 4) != cudaSuccess) { ws->de = nullptr; return false; }
                ws->de_cap = ne;
            }
            switch (code) {
            case 4: dir_decode<4>(W, rows, K, ws->dq, ws->de, s); break;
            case 5: dir_decode<5>(W, rows, K, ws->dq, ws->de, s); break;
            case 6: dir_decode<6>(W, rows, K, ws->dq, ws->de, s); break;
            default: dir_decode<8>(W, rows, K, ws->dq, ws->de, s); break;
            }
            q = ws->dq;
            e = ws->de;
        }
        if (i8 >= 2) dir_nq<2>(nq, q, e, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
        else dir_nq<1>(nq, q, e, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
        if (z > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, z, zstride_d, N, rows, out, out_stride);
        return true;
    }
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= 160) { tn = cand; break; }
    }
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < 256 && nz < 8 && nsb % (nz * 2) == 0 && nsb / (nz * 2) >= 4) nz *= 2;
    if (tn < 64) {
        const int tt64 = (N + 63) / 64;
        for (int z = 1; z <= 8; z *= 2) {
            if (nsb % z == 0 && nsb / z >= 4 && rb * tt64 * z >= 192) {
                tn = 64;
                tt = tt64;
                nz = z;
                break;
            }
        }
    }
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (nz > 1) {
        const size_t need = static_cast<size_t>(nz) * N * rows;
        if (need > ws->part_cap) {
            scratch_epoch_bump();
            cudaFree(ws->part);
            ws->part = nullptr;
            ws->part_cap = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&ws->part), need * 4) != cudaSuccess) { ws->part = nullptr; return false; }
            ws->part_cap = need;
        }
        dst = ws->part;
        stride = rows;
        zstride = static_cast<size_t>(N) * rows;
    }
    switch (code) {
    case 4: dense8_ns<4>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 5: dense8_ns<5>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 6: dense8_ns<6>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    default: dense8_ns<8>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(ws->part, nz, zstride, N, rows, out, out_stride);
    return true;
}
bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 0);
}
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 1);
}
bool dense_gemm_fwht(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, qp, ep, x, N, out, out_stride, s, 2);
}
bool dense_gemm_fwht_h16(const uint8_t* W, int code, int rows, int K, const uint16_t* y16, int N, float* out, int out_stride, cudaStream_t s) {
    return dense_gemm_hip_impl(W, code, rows, K, nullptr, nullptr, y16, N, out, out_stride, s, 3);
}
void dense_release() {
    halo_q8_release();
    std::lock_guard<std::mutex> lk(g_dw_mu);
    if (!dense_map().empty()) scratch_epoch_bump();
    for (auto& kv : dense_map()) {
        grouped_free(kv.second.g);
        cudaFree(kv.second.part);
        cudaFree(kv.second.dq);
        cudaFree(kv.second.de);
    }
    dense_map().clear();
    bw_prefill_release();
}
#endif

void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s) {
    static const int force = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
    const int avg = P / std::max(1, w.n_exp);
    int auto_tn = avg >= 40 ? 64 : avg >= 12 ? 32 : 16;
#if !defined(STRATA_USE_HIP)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && bw::wave_fast_on(dev)) {
        auto_tn = avg >= 32 ? 64 : avg >= 8 ? 32 : 16;
    }
#endif
    w.tn = (force == 16 || force == 32 || force == 64) ? force : auto_tn;
    w.use_code_lists = false;
    k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, w.tn);
}

void grouped_tc_route_rdna23(GroupWork& w, const int* idx, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, cudaStream_t s) {
    static const int force = std::getenv("STRATA_Q4_TC_TN") ? std::atoi(std::getenv("STRATA_Q4_TC_TN")) : 0;
    const int avg = P / std::max(1, w.n_exp);
    static const bool r9700_f16_tn = r9700_pf_env_sub("STRATA_R9700_Q4_PF_F16_WMMA", true);
    const bool allow_128 = r9700_pf_fast() && r9700_f16_tn;
    w.tn = (force == 16 || force == 32 || force == 64 || (force == 128 && allow_128)) ? force
         : (allow_128 && avg >= 80) ? 128 : avg >= 40 ? 64 : avg >= 12 ? 32 : 16;
    if (w.n_exp > 256 || !desc) {
        grouped_tc_route(w, idx, P, s);
        return;
    }
    if (!w.code_tile_e) {
        const int cs = w.max_tiles;
        bool ok = cudaMalloc(&w.code_tile_e, static_cast<size_t>(18) * cs * sizeof(int)) == cudaSuccess &&
                  cudaMalloc(&w.code_tile_j, static_cast<size_t>(18) * cs * sizeof(int)) == cudaSuccess &&
                  cudaMalloc(&w.code_ntiles, 18 * sizeof(int)) == cudaSuccess;
        if (!ok) {
            cudaFree(w.code_tile_e); cudaFree(w.code_tile_j); cudaFree(w.code_ntiles);
            w.code_tile_e = w.code_tile_j = w.code_ntiles = nullptr;
            grouped_tc_route(w, idx, P, s);
            return;
        }
        w.code_stride = cs;
    }
    w.use_code_lists = true;
    for (int i = 0; i < 18; ++i) w.h_code_ntiles[i] = -1;
    k_route_rdna23<<<1, 256, 0, s>>>(idx, P, w.n_exp, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles,
                                     w.code_tile_e, w.code_tile_j, w.code_stride, w.code_ntiles, w.tn);
}

bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, gu, mode, code_mask, s);
}

bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, mode, code_mask, s);
}

bool dense_gemm_gdn_in_fused(const uint8_t* w_qkv, int code_qkv, int rows_qkv,
                             const uint8_t* w_z,   int code_z,   int rows_z,
                             const float*   w_a,   const float* w_b, int hv,
                             int K, const float* xr, const float* x_f32, int N,
                             float* out_qkv, float* out_z, float* out_a, float* out_b,
                             bool exact, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)w_qkv; (void)code_qkv; (void)rows_qkv; (void)w_z; (void)code_z; (void)rows_z;
    (void)w_a; (void)w_b; (void)hv; (void)K; (void)xr; (void)x_f32; (void)N;
    (void)out_qkv; (void)out_z; (void)out_a; (void)out_b; (void)exact; (void)s;
    return false;
#else
    if (!w_qkv || !w_z || !w_a || !w_b || !xr || !x_f32 || (K & 255) != 0 || N < 16) return false;
    auto dense_ok = [](int c) { return c == 4 || c == 5 || c == 6 || c == 8; };
    if (!dense_ok(code_qkv) || !dense_ok(code_z)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !tc8_available(dev)) return false;
    const int ns = exact ? 2 : ((g_pf_i8_dense > 0) ? tc8_ns(g_pf_i8_dense) : 2);
    DenseWs* ws = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    if (!tc8_split(ws->g, xr, static_cast<size_t>(N), K, ns, s)) return false;
    const int tn = (N >= 64) ? 64 : ((N >= 32) ? 32 : 16);
    const int8_t* x1 = reinterpret_cast<const int8_t*>(ws->g.xh);
    const int8_t* x2 = reinterpret_cast<const int8_t*>(ws->g.xl);
    const float*  xs = ws->g.xs;
    if (ns >= 2) {
        if (tn == 64) launch_gdn_in_fused_t<2, 64>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
        else if (tn == 32) launch_gdn_in_fused_t<2, 32>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
        else launch_gdn_in_fused_t<2, 16>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
    } else {
        if (tn == 64) launch_gdn_in_fused_t<1, 64>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
        else if (tn == 32) launch_gdn_in_fused_t<1, 32>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
        else launch_gdn_in_fused_t<1, 16>(x1, x2, xs, w_qkv, code_qkv, rows_qkv, w_z, code_z, rows_z, w_a, w_b, hv, K, N, x_f32, out_qkv, out_z, out_a, out_b, dev, s);
    }
    return true;
#endif
}

bool moe_monomoe_swapab(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                        const uint8_t* const* slab_ptrs, const MonoMoeSharedDesc& sh,
                        const int* ridx, const float* rw, const float* sg,
                        const float* xr_f32, int M, int top_k, int D, int I,
                        float* y_out, bool exact, int device, cudaStream_t s) {
    MonoMoeSharedMat sm{sh.gate_p, sh.gate_code, sh.up_p, sh.up_code, sh.down_p, sh.down_code};
    return monomoe_swapab_run(sec4, desc, il, n_exp, slab_ptrs, sm, ridx, rw, sg, xr_f32, M, top_k, D, I, y_out,
                              moe_e8p_table_dev(device), exact, device, s);
}

void moe_monomoe_prefetch_last32(const uint8_t* sec4, const ExpertDesc* desc, int il, int n_exp,
                                 const uint8_t* const* slab_ptrs, int I, int device, cudaStream_t s) {
    monomoe_prefetch_last32(sec4, desc, il, n_exp, slab_ptrs, I, device, s);
}

namespace debug {
void div255_all(float* out256, cudaStream_t s) { k_div255<<<1, 256, 0, s>>>(out256); }
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) { (lut_mode() != 0 ? k_debug_decode<1> : k_debug_decode<0>)<<<n_sb, 32, 0, s>>>(code, blocks, out, e8p_dev()); }
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    const int grid = (rows + 3) / 4;
    if (q8) (lut_mode() != 0 ? k_debug_dot<true, 1> : k_debug_dot<true, 0>)<<<grid, 128, 0, s>>>(code, W, rows, K, q8, out, e8p_dev());
    else (lut_mode() != 0 ? k_debug_dot<false, 1> : k_debug_dot<false, 0>)<<<grid, 128, 0, s>>>(code, W, rows, K, x, out, e8p_dev());
}
}  // namespace debug

}  // namespace strata::q4lite::gpu
