// src/q4lite/q4_moe.cu - see q4_moe.hpp.  One warp computes a row of a weight matrix: lane l owns the 8 weights 8l .. 8l+7 of every 256-weight superblock (the arithmetic of
// ling32_dev.cuh row_dot, so the codes shared with Ling give the same bits), accumulates s = fma chain over its 8 products, acc = fma(eff, s, acc) over the superblocks, and the 32
// lane sums are added by the xor butterfly 16, 8, 4, 2, 1.  RB rows are decoded and dotted together (more loads in flight) and NT tokens share one decode of the weights.
#include "q4_moe.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include "ling32_dev.cuh"

namespace strata::q4lite::gpu {

namespace {

namespace dk = strata::ling32::gpu::dev;

#if defined(STRATA_USE_HIP)
#define Q4_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // data of other blocks, read after their fence
#else
#define Q4_LDCG(p) __ldcg(p)
#endif
constexpr unsigned kFull = 0xFFFFFFFFu;
<<<<<<< HEAD
constexpr int kRB = 4;       // rows per warp in the per-pair kernels
=======
#ifndef Q4_RB
#define Q4_RB 2
#endif
#ifndef Q4_SB_UNROLL
#define Q4_SB_UNROLL 8
#endif
#ifndef Q4_FRB
#define Q4_FRB 4
#endif
constexpr int kFRB = Q4_FRB;   // rows per warp in the fused kernel
constexpr int kRB = Q4_RB;   // rows per warp in the per-pair kernels
constexpr int kSbUnroll = Q4_SB_UNROLL;
>>>>>>> f-0226-q4-kexp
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

<<<<<<< HEAD
=======
// u / 255.0f correctly rounded without the slow division (reciprocal, then one fma residual step): checked against the true division for all 256 values by q4_moe_test
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

>>>>>>> f-0226-q4-kexp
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

// ---------------------------------------------------------------------------------------------------------------------------------------------- the shared table
// Codes 1 and 7 need a 2 KiB table in shared memory: the E8P codebook (256 x 8 bytes, copied from global memory) or the S1.5 trit LUT (byte b -> its 5 signed trits as 5 bytes, 8 bytes per entry).
// A block-uniform call: it contains a __syncthreads().
template <int C>
__device__ __forceinline__ void fill_tab(uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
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
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- weight unpack: 8 weights of a lane as 2 words of 4 bytes
// bytes are the unsigned bit patterns of codes 2..6 (q = byte - half) and signed int8 integers for codes 1, 7, 8
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 7) {
        const uint32_t v = ld16(blk + 6 + 2 * lane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = tab[idx * 2], m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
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
    } else {
        uint32_t w[2];
        dk::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
    }
}

template <int C>
<<<<<<< HEAD
__device__ __forceinline__ float qval(uint32_t w, int j) {   // weight j (0..3) of a word as the float q of the CPU reference
    const uint32_t byte = (w >> (8 * j)) & 0xFFu;
    if constexpr (code_signed(C)) return static_cast<float>(static_cast<int8_t>(byte));
    else return static_cast<float>(byte) - sk_half(C);
=======
__device__ __forceinline__ uint32_t qprep(uint32_t w) { return code_signed(C) ? (w ^ 0x80808080u) : w; }   // signed codes: bytes become q + 128 (unsigned)
// weight j (0..3) of a word (after qprep) as the float q of the CPU reference, without the slow int -> float conversion: 2^23 + byte as float bits, minus 2^23 (+ 128 / - half), all exact
template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (code_signed(C)) return f - 8388736.0f;
    else return (f - 8388608.0f) - sk_half(C);
>>>>>>> f-0226-q4-kexp
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the row dot
// rowp[r]: the first superblock of RB rows; act[t]: the activation row of token t (float [K] or Q8Blk [K/64]); only the first ntok tokens are used.  acc[r][t] gets the butterfly-summed row dots.
template <int C, bool Q8, int RB, int NT>
__device__ __forceinline__ void row_dot(const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
<<<<<<< HEAD
#pragma unroll 2
=======
#pragma unroll kSbUnroll
>>>>>>> f-0226-q4-kexp
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
<<<<<<< HEAD
            eff[r] = D * (static_cast<float>(blk[2 + g]) / 255.0f);
=======
            eff[r] = D * div255(blk[2 + g]);
>>>>>>> f-0226-q4-kexp
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
<<<<<<< HEAD
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(j < 4 ? w0[r] : w1[r], j & 3);
=======
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(qprep<C>(j < 4 ? w0[r] : w1[r]), j & 3);
>>>>>>> f-0226-q4-kexp
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
                    const float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = fmaf(q[r][j], xs[j], s);
                        acc[r][t] = fmaf(eff[r], s, acc[r][t]);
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
template <bool DN, bool Q8>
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
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kRB];
#pragma unroll
        for (int r = 0; r < kRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kRB][1];
        const void* ap[1] = {a};
        row_dot<C, Q8, kRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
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
template <int C>
__device__ __forceinline__ void ensure_tab(int& kind, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    constexpr int want = (C == 1) ? 1 : (C == 7) ? 7 : 0;
    if constexpr (want != 0) {
        if (kind != want) {
            __syncthreads();   // nobody may still read the old table
            fill_tab<C>(s_tab, e8p, tid, nt);
            kind = want;
        }
    }
}

__global__ void __launch_bounds__(256) k_fused(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                               const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr, const uint8_t* const* __restrict__ slab_ptrs,
                                               const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float act_s[1024];
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5, nt = blockDim.x;
<<<<<<< HEAD
    const int per_unit = nw * kRB;
=======
    const int per_unit = nw * kFRB;
>>>>>>> f-0226-q4-kexp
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
<<<<<<< HEAD
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kRB;
=======
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kFRB;
>>>>>>> f-0226-q4-kexp
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (slab) {
                dispatch_code(d.gu_code, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                    const int nsb = D >> 8;
<<<<<<< HEAD
                    const uint8_t* rp[kRB];
#pragma unroll
                    for (int r = 0; r < kRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kRB][1];
                    const void* ap[1] = {act_in};
                    row_dot<C, false, kRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kRB; ++r)
=======
                    const uint8_t* rp[kFRB];
#pragma unroll
                    for (int r = 0; r < kFRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kFRB][1];
                    const void* ap[1] = {act_in};
                    row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
#pragma unroll
                        for (int r = 0; r < kFRB; ++r)
>>>>>>> f-0226-q4-kexp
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
<<<<<<< HEAD
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kRB;
=======
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kFRB;
>>>>>>> f-0226-q4-kexp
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
                ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                const int nsb = I >> 8;
<<<<<<< HEAD
                const uint8_t* rp[kRB];
#pragma unroll
                for (int r = 0; r < kRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kRB][1];
                const void* ap[1] = {act_s};
                row_dot<C, false, kRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kRB; ++r)
=======
                const uint8_t* rp[kFRB];
#pragma unroll
                for (int r = 0; r < kFRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kFRB][1];
                const void* ap[1] = {act_s};
                row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
#pragma unroll
                    for (int r = 0; r < kFRB; ++r)
>>>>>>> f-0226-q4-kexp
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
__global__ void __launch_bounds__(1024) k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles) {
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
            for (int j = 0; j * kGNT < cnt[e]; ++j) {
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
template <bool DN>
__global__ void __launch_bounds__(128) k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const float* __restrict__ act,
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
        ap[t] = act + static_cast<size_t>(DN ? pp[t] : pp[t] / top_k) * K;
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kGRB][kGNT];
        row_dot<C, false, kGRB, kGNT>(rp, nsb, ap, cnt, lane, s_tab, acc);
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

__global__ void __launch_bounds__(32) k_debug_decode(int code, const uint8_t* __restrict__ blocks, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, lane, 32);
        const uint8_t* blk = blocks + static_cast<size_t>(blockIdx.x) * sb_bytes(C);
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
<<<<<<< HEAD
        const float eff = D * (static_cast<float>(blk[2 + (lane >> 3)]) / 255.0f);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(j < 4 ? w0 : w1, j & 3) * eff;
    });
}

=======
        const float eff = D * div255(blk[2 + (lane >> 3)]);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(qprep<C>(j < 4 ? w0 : w1), j & 3) * eff;
    });
}

__global__ void k_div255(float* out) { out[threadIdx.x] = div255(threadIdx.x); }

>>>>>>> f-0226-q4-kexp
template <bool Q8>
__global__ void __launch_bounds__(128) k_debug_dot(int code, const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[1] = {W + static_cast<size_t>(min(row, rows - 1)) * nsb * sb_bytes(C)};
        float acc[1][1];
        const void* ap[1] = {act};
        row_dot<C, Q8, 1, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0 && row < rows) out[row] = acc[0][0];
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side: the E8P table per device
std::mutex g_mu;
const uint32_t* g_e8p_dev[64] = {};

<<<<<<< HEAD
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4lite: %s failed: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
=======
>>>>>>> f-0226-q4-kexp
}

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
    return cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) == cudaSuccess;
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
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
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
    if (act_q8) k_gemv<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
    else k_gemv<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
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
    if (act_q8) k_gemv<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
    else k_gemv<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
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
<<<<<<< HEAD
    const int nw = I / 128, per_unit = nw * kRB;
=======
    const int nw = I / 128, per_unit = nw * kFRB;
>>>>>>> f-0226-q4-kexp
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    static const int mult = std::getenv("Q4_FUSED_BLK") ? std::atoi(std::getenv("Q4_FUSED_BLK")) : 4;
    const int blocks = std::min(units, mult * n);
    k_fused<<<blocks, nw * 32, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs, e8p_dev());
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
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    k_route<<<1, 1024, sizeof(int) * 2 * w.n_exp, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles);
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

namespace debug {
<<<<<<< HEAD
=======
void div255_all(float* out256, cudaStream_t s) { k_div255<<<1, 256, 0, s>>>(out256); }
>>>>>>> f-0226-q4-kexp
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) { k_debug_decode<<<n_sb, 32, 0, s>>>(code, blocks, out, e8p_dev()); }
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    const int grid = (rows + 3) / 4;
    if (q8) k_debug_dot<true><<<grid, 128, 0, s>>>(code, W, rows, K, q8, out, e8p_dev());
    else k_debug_dot<false><<<grid, 128, 0, s>>>(code, W, rows, K, x, out, e8p_dev());
}
}  // namespace debug

}  // namespace strata::q4lite::gpu
