// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "s26_tsum.cuh"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_q4k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q4k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_head_argmax(const void* w, const void* xq, uint32_t* out_nonfinite,
                          unsigned long long* scratch_u64, int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__) && !defined(__GFX9__)
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t ld32u_any(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

template <bool NT = false>
__device__ __forceinline__ uint32_t nt_ld32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint16_t nt_ld16(const uint16_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT = false>
__device__ __forceinline__ int nt_ld_s8(const int8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return static_cast<int>(__builtin_nontemporal_load(p));
    else return static_cast<int>(*p);
#else
    return static_cast<int>(*p);
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint2 ld64_b2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
        const auto* p4 = reinterpret_cast<const uint32_t*>(p);
        return make_uint2(nt_ld32<NT>(p4), nt_ld32<NT>(p4 + 1));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t d0 = nt_ld32<NT>(p4), d1 = nt_ld32<NT>(p4 + 1), d2 = nt_ld32<NT>(p4 + 2);
    return make_uint2(__builtin_amdgcn_alignbyte(d1, d0, 2),
                      __builtin_amdgcn_alignbyte(d2, d1, 2));
#else
    if constexpr (NT) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
            const auto* p4 = reinterpret_cast<const uint32_t*>(p);
            return make_uint2(nt_ld32<true>(p4), nt_ld32<true>(p4 + 1));
        }
        const auto* p2 = reinterpret_cast<const uint16_t*>(p);
        const uint32_t l0 = static_cast<uint32_t>(nt_ld16<true>(p2 + 0)) |
                            (static_cast<uint32_t>(nt_ld16<true>(p2 + 1)) << 16);
        const uint32_t l1 = static_cast<uint32_t>(nt_ld16<true>(p2 + 2)) |
                            (static_cast<uint32_t>(nt_ld16<true>(p2 + 3)) << 16);
        return make_uint2(l0, l1);
    }
    return make_uint2(ld32u_any(p), ld32u_any(p + 4));
#endif
}

template <bool NT = false>
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
        return nt_ld32<NT>(reinterpret_cast<const uint32_t*>(p));
    }
    const auto* p4 = reinterpret_cast<const uint32_t*>(p - 2);
    const uint32_t d0 = nt_ld32<NT>(p4), d1 = nt_ld32<NT>(p4 + 1);
    return __builtin_amdgcn_alignbyte(d1, d0, 2);
#else
    if constexpr (NT) {
        if ((reinterpret_cast<std::uintptr_t>(p) & 2u) == 0u) {
            return nt_ld32<true>(reinterpret_cast<const uint32_t*>(p));
        }
        const auto* p2 = reinterpret_cast<const uint16_t*>(p);
        return static_cast<uint32_t>(nt_ld16<true>(p2 + 0)) |
               (static_cast<uint32_t>(nt_ld16<true>(p2 + 1)) << 16);
    }
    return ld32u_any(p);
#endif
}

__device__ __forceinline__ int sub32_bytes_fast(uint32_t q) {
    return static_cast<int>((q + 0x60606060u) ^ 0x80808080u);
}

struct Q6ExactDec {
    int vi0, vi1, sc0, sc1;
    float d;
};

template <bool NT>
__device__ __forceinline__ Q6ExactDec load_q6_exact_dec(
        const uint8_t* b, int ql_off, int qh_off, int sc_base, int sc_byte, int vh_shift) {
    const uint32_t vl = ld32_b2<NT>(b + ql_off);
    const uint32_t vh = ld32_b2<NT>(b + qh_off) >> vh_shift;
    const uint32_t sc0_w = ld32_b2<NT>(b + sc_base);
    const uint32_t sc1_w = ld32_b2<NT>(b + sc_base + 4);
    uint16_t d_bits;
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__) || defined(__gfx906__) || defined(__GFX9__))
    if ((reinterpret_cast<std::uintptr_t>(b) & 2u) != 0u) {
        d_bits = static_cast<uint16_t>(nt_ld32<NT>(reinterpret_cast<const uint32_t*>(b + 206)) >> 16);
    } else {
        d_bits = nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208));
    }
#else
    d_bits = nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208));
#endif
    Q6ExactDec r;
    r.vi0 = sub32_bytes_fast((vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u));
    r.vi1 = sub32_bytes_fast(((vl >> 4) & 0x0f0f0f0fu) | (vh & 0x30303030u));
    r.sc0 = static_cast<int>(static_cast<int8_t>((sc0_w >> (8 * sc_byte)) & 0xffu));
    r.sc1 = static_cast<int>(static_cast<int8_t>((sc1_w >> (8 * sc_byte)) & 0xffu));
    r.d = __half2float(__ushort_as_half(d_bits));
    return r;
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

// K-tiled LDS Q6_K Wave32 kernel supporting R rows per wave and single-pass NC=1..16 (eliminating 2-pass head
// weight re-read on T=9..16) with optional non-temporal weight loads (NT).
template <int NC, int R, bool NT>
__global__ void __launch_bounds__(256) rdna_q6k_lds_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out,
                                                           const uint8_t* __restrict__ w2, float* __restrict__ y2,
                                                           int n_out2, int tile_sb) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2; (void) tile_sb;
    return;
#else
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = in_w2 ? w2 : w;
    float* yp = in_w2 ? y2 : y;
    const int n_out_cur = in_w2 ? n_out2 : n_out;
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = (blk_idx * 8 + wave) * R;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    bool valid[R];
    const uint8_t* wr[R];
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + tile_sb * NC * 64);
    const int q_t = tid & 3;
    for (int sb0 = 0; sb0 < nsb; sb0 += tile_sb) {
        if (sb0 > 0) __syncthreads();
        const int tile_len = (nsb - sb0) < tile_sb ? (nsb - sb0) : tile_sb;
        const int total_q8 = tile_len * NC * 8;
        for (int idx = tid >> 2; idx < total_q8; idx += 64) {
            const int sb_off = idx / (NC * 8);
            const int rem = idx - sb_off * (NC * 8);
            const int c = rem >> 3;
            const int xb_i = rem & 7;
            const Q81* src = x + static_cast<std::size_t>(c) * xs + static_cast<std::size_t>(sb0 + sb_off) * 8 + xb_i;
            const int* qp = reinterpret_cast<const int*>(src->qs);
            int* dst_q = s_qs + idx * 8;
            dst_q[q_t]     = qp[q_t];
            dst_q[q_t + 4] = qp[q_t + 4];
            if (q_t == 0) s_d8[idx] = __low2float(src->ds);
        }
        __syncthreads();

#pragma unroll 2
        for (int sb_off = 0; sb_off < tile_len; ++sb_off) {
            const int sb = sb0 + sb_off;
            uint32_t l0[R], l1[R], h0[R], h1[R];
            int w0[R], w1[R];
            float ds[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const uint8_t* b = wr[r] + static_cast<std::size_t>(sb) * BB_Q6K;
                    const uint2 lv = ld64_b2<NT>(b + ql_off);
                    const uint2 hv = ld64_b2<NT>(b + qh_off);
                    l0[r] = lv.x; l1[r] = lv.y;
                    h0[r] = hv.x; h1[r] = hv.y;
                    const int sc = nt_ld_s8<NT>(reinterpret_cast<const int8_t*>(b + sc_off));
                    const float d = __half2float(__ushort_as_half(nt_ld16<NT>(reinterpret_cast<const uint16_t*>(b + 208))));
                    ds[r] = d * static_cast<float>(sc);
                } else {
                    l0[r] = 0u; l1[r] = 0u; h0[r] = 0u; h1[r] = 0u; ds[r] = 0.0f;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t lo0 = (l0[r] >> ns) & 0x0f0f0f0fu, lo1 = (l1[r] >> ns) & 0x0f0f0f0fu;
                const uint32_t hi0 = ((h0[r] >> hs) & 0x03030303u) << 4, hi1 = ((h1[r] >> hs) & 0x03030303u) << 4;
                w0[r] = static_cast<int>(((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
                w1[r] = static_cast<int>(((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int idx_base = (sb_off * NC + c) * 8 + xb;
                const int2 q2 = *reinterpret_cast<const int2*>(s_qs + idx_base * 8 + xi);
                const float d8 = s_d8[idx_base];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int s = dot4_s8(w0[r], q2.x, 0);
                    s = dot4_s8(w1[r], q2.y, s);
                    acc[r][c] = fmaf(ds[r] * d8, static_cast<float>(s), acc[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (valid[r] && lane == 0) yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = v;
        }
    }
#endif
}

// Bit-exact single-pass multi-column LDS Q6_K Wave32 kernel (NC=1..8, R=1 or 2, optional NT for n_out >= 32768).
// Stages all NC * (n_in / 32) Q8_1 blocks into LDS once per block, replays the 4 virtual warps in ascending order,
// and reduces NC columns with s26ts::tsum (MSB-first 16->8->4->2->1, zero epilogue barrier or LDS partials).
template <int NC, int R, bool NT, bool BPR8 = false>
__global__ void __launch_bounds__(256) rdna_q6k_exact_lds_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_kernel supports R=1 or 2");
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = in_w2 ? w2 : w;
    float* yp = in_w2 ? y2 : y;
    const int n_out_cur = in_w2 ? n_out2 : n_out;
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = (blk_idx * 8 + wave) * R;
    const int nsb = BPR8 ? 8 : (n_in / QK);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    const int q_t = tid & 7;
    const int total_q8 = NC * xs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Q81* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    bool valid[R];
    const uint8_t* wr[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    if constexpr (BPR8) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            Q6ExactDec w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    w0[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(vw) * BB_Q6K,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    w1[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K,
                                                  ql_off, qh_off, sc_base, sc_byte, vh_shift);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col_base = c * 64 + vw * 8 + bq8_offset;
                const int u0a = s_qs[col_base * 8 + qi];
                const int u1a = s_qs[(col_base + 2) * 8 + qi];
                const float d8a_0 = s_d8[col_base];
                const float d8a_1 = s_d8[col_base + 2];
                float s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                        float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w0[r].d, sumf, 0.0f);
                    }
                }
                const int u0b = s_qs[(col_base + 32) * 8 + qi];
                const int u1b = s_qs[(col_base + 34) * 8 + qi];
                const float d8b_0 = s_d8[col_base + 32];
                const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                        float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w1[r].d, sumf, s[r]);
                        total[r][c] = (vw == 0) ? s[r] : (total[r][c] + s[r]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
            for (int kbx = vw; kbx < nsb; kbx += 4) {
                Q6ExactDec wd[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        wd[r] = load_q6_exact_dec<NT>(wr[r] + static_cast<std::size_t>(kbx) * BB_Q6K,
                                                      ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    }
                }
                const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int idx0 = c * xs + q8_base;
                    const int u0 = s_qs[idx0 * 8 + qi];
                    const int u1 = s_qs[(idx0 + 2) * 8 + qi];
                    const float d8_0 = s_d8[idx0];
                    const float d8_1 = s_d8[idx0 + 2];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (valid[r]) {
                            const int dp0 = __mul24(STRATA_DP4A(wd[r].vi0, u0, 0), wd[r].sc0);
                            const int dp1 = __mul24(STRATA_DP4A(wd[r].vi1, u1, 0), wd[r].sc1);
                            float sumf = fmaf(d8_0, static_cast<float>(dp0), 0.0f);
                            sumf = fmaf(d8_1, static_cast<float>(dp1), sumf);
                            s[r][c] = fmaf(wd[r].d, sumf, s[r][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                }
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
        }
    }
#endif
}

#define STRATA_RDNA_AS1 __attribute__((address_space(1)))
typedef uint32_t rdna_u32x4_a16 __attribute__((ext_vector_type(4), aligned(16)));
typedef uint32_t rdna_u32x2_a8 __attribute__((ext_vector_type(2), aligned(8)));

__device__ __forceinline__ int rdna_rfl_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

__device__ __forceinline__ const uint8_t* rdna_rfl_ptr(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr >> 32)));
    return reinterpret_cast<const uint8_t*>((static_cast<std::uintptr_t>(hi) << 32) | lo);
#else
    return p;
#endif
}

__device__ __forceinline__ const STRATA_RDNA_AS1 uint8_t* rdna_to_as1(const uint8_t* p) {
    return (const STRATA_RDNA_AS1 uint8_t*) (std::uintptr_t) p;
}

template <bool NT>
__device__ __forceinline__ int rdna_as1_ld_i32(const STRATA_RDNA_AS1 int* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) {
        return static_cast<int>(__builtin_nontemporal_load(reinterpret_cast<const STRATA_RDNA_AS1 uint32_t*>(p)));
    } else {
        return *p;
    }
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ rdna_u32x4_a16 rdna_as1_ld_u32x4(const STRATA_RDNA_AS1 rdna_u32x4_a16* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

template <bool NT>
__device__ __forceinline__ rdna_u32x2_a8 rdna_as1_ld_u32x2(const STRATA_RDNA_AS1 rdna_u32x2_a8* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
#else
    return *p;
#endif
}

struct Q4ExactDec {
    int v0, v1;
    uint32_t scm01;
    float d, m;
};

template <bool NT = false>
__device__ __forceinline__ Q4ExactDec load_q4_exact_dec(
        const STRATA_RDNA_AS1 uint8_t* b, int bq8_offset, int qi, int jm, uint32_t hi) {
    const rdna_u32x4_a16 hdr = rdna_as1_ld_u32x4<NT>(reinterpret_cast<const STRATA_RDNA_AS1 rdna_u32x4_a16*>(b));
    const STRATA_RDNA_AS1 int* ql = reinterpret_cast<const STRATA_RDNA_AS1 int*>(b + 16 + 16 * bq8_offset + 4 * qi);
    Q4ExactDec r;
    r.v0 = rdna_as1_ld_i32<NT>(ql);
    r.v1 = rdna_as1_ld_i32<NT>(ql + 4);
    const uint32_t s0 = (hdr.y >> (16 * jm)) & 0xffffu;
    const uint32_t s2 = (hdr.z >> (16 * jm)) & 0xffffu;
    const uint32_t s4 = (hdr.w >> (16 * jm)) & 0xffffu;
    const uint16_t aux0 = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint16_t aux1 = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
    r.scm01 = static_cast<uint32_t>(aux0) | (static_cast<uint32_t>(aux1) << 16);
    half2 dm_h;
    const uint32_t hdr_x = hdr.x;
    __builtin_memcpy(&dm_h, &hdr_x, 4);
    const float2 dmf = __half22float2(dm_h);
    r.d = dmf.x;
    r.m = dmf.y;
    return r;
}

// Bit-exact single-pass multi-column LDS Q4_K Wave32 kernel (NC=1..8, R=2 default).
template <int NC, int R = 2, int BPR_KIND = 0, bool NT = false>
__global__ void __launch_bounds__(256) rdna_q4k_exact_lds_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, float* __restrict__ y,
        int n_in, int n_out, const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) w2; (void) y2; (void) n_out2;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q4k_exact_lds_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q4k_exact_lds_kernel supports R=1 or 2");
    constexpr int kBB_Q4K = 144;
    extern __shared__ int4 s_buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const unsigned blocks_w1 = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const bool in_w2 = (w2 != nullptr) && (blockIdx.x >= blocks_w1);
    const uint8_t* wp = rdna_rfl_ptr(in_w2 ? w2 : w);
    float* yp = reinterpret_cast<float*>(const_cast<uint8_t*>(
        rdna_rfl_ptr(reinterpret_cast<const uint8_t*>(in_w2 ? y2 : y))));
    const int n_out_cur = rdna_rfl_i32(in_w2 ? n_out2 : n_out);
    const int blk_idx = in_w2 ? static_cast<int>(blockIdx.x - blocks_w1) : static_cast<int>(blockIdx.x);
    const int row_base = rdna_rfl_i32((blk_idx * 8 + wave) * R);
    constexpr int kNsbCt = (BPR_KIND == 2) ? 2 : (BPR_KIND == 8 ? 8 : (BPR_KIND == 16 ? 16 : 0));
    const int nsb = (BPR_KIND != 0) ? kNsbCt : (n_in / QK);
    const int xs = nsb * 8;

    int* s_qs = reinterpret_cast<int*>(s_buf);
    float* s_d8 = reinterpret_cast<float*>(s_qs + NC * xs * 8);
    int16_t* s_dot2 = reinterpret_cast<int16_t*>(s_d8 + NC * xs);
    const int q_t = tid & 7;
    const int total_q8 = NC * xs;
    for (int base = 0; base < total_q8; base += 32) {
        const int idx = base + (tid >> 3);
        int qv = 0;
        if (idx < total_q8) {
            const Q81* src = x + idx;
            qv = reinterpret_cast<const int*>(src->qs)[q_t];
            s_qs[idx * 8 + q_t] = qv;
            if (q_t == 0) s_d8[idx] = __low2float(src->ds);
        }
        const int d2_part = STRATA_DP4A(0x01010101, qv, 0);
        const int d2_other = __shfl_xor_sync(0xffffffffu, d2_part, 4, 32);
        if (idx < total_q8 && q_t < 4) {
            s_dot2[idx * 4 + q_t] = static_cast<int16_t>(d2_part + d2_other);
        }
    }
    __syncthreads();

    if (row_base >= n_out_cur) return;

    const int l_half = lane >> 4;
    const int bq8_offset = 2 * ((lane & 15) >> 2);
    const int qi = lane & 3;
    const int sj = bq8_offset >> 1;
    const int jm = sj & 1;
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(sj >= 2));

    bool valid[R];
    const STRATA_RDNA_AS1 uint8_t* wr[R];
    float total[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out_cur;
        wr[r] = rdna_to_as1(rdna_rfl_ptr(wp + static_cast<std::size_t>(valid[r] ? row : 0) * nsb * kBB_Q4K));
#pragma unroll
        for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
    }

    auto eval_kbx = [&](int kbx, float (&dst)[R][NC], bool assign_init) {
        Q4ExactDec wd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) {
                wd[r] = load_q4_exact_dec<NT>(wr[r] + static_cast<std::size_t>(kbx) * kBB_Q4K, bq8_offset, qi, jm, hi);
            }
        }
        const int q8_base = kbx * 8 + bq8_offset;
#pragma unroll 2
        for (int c = 0; c < NC; ++c) {
            const int idx0 = c * xs + q8_base;
            const int q0l = s_qs[idx0 * 8 + qi];
            const int q0h = s_qs[idx0 * 8 + qi + 4];
            const int q1l = s_qs[(idx0 + 1) * 8 + qi];
            const int q1h = s_qs[(idx0 + 1) * 8 + qi + 4];
            const float d8_0 = s_d8[idx0];
            const float d8_1 = s_d8[idx0 + 1];
            const int dot2_0 = static_cast<int>(s_dot2[idx0 * 4 + qi]);
            const int dot2_1 = static_cast<int>(s_dot2[(idx0 + 1) * 4 + qi]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    const int v0_lo = wd[r].v0 & 0x0f0f0f0f;
                    const int v1_lo = wd[r].v1 & 0x0f0f0f0f;
                    const int v0_hi = (wd[r].v0 >> 4) & 0x0f0f0f0f;
                    const int v1_hi = (wd[r].v1 >> 4) & 0x0f0f0f0f;
                    const int sc0 = static_cast<int>(wd[r].scm01 & 0xffu);
                    const int sc1 = static_cast<int>((wd[r].scm01 >> 8) & 0xffu);
                    const int m0  = static_cast<int>((wd[r].scm01 >> 16) & 0xffu);
                    const int m1  = static_cast<int>(wd[r].scm01 >> 24);
                    const int dot1_0 = STRATA_DP4A(v1_lo, q0h, STRATA_DP4A(v0_lo, q0l, 0));
                    const int dot1_1 = STRATA_DP4A(v1_hi, q1h, STRATA_DP4A(v0_hi, q1l, 0));
                    float sumf_d = fmaf(d8_0, static_cast<float>(__mul24(dot1_0, sc0)), 0.0f);
                    float sumf_m = fmaf(d8_0, static_cast<float>(__mul24(dot2_0, m0)),  0.0f);
                    sumf_d       = fmaf(d8_1, static_cast<float>(__mul24(dot1_1, sc1)), sumf_d);
                    sumf_m       = fmaf(d8_1, static_cast<float>(__mul24(dot2_1, m1)),  sumf_m);
                    const float term = wd[r].d * sumf_d - wd[r].m * sumf_m;
                    dst[r][c] = assign_init ? term : (dst[r][c] + term);
                }
            }
        }
    };

    if constexpr (BPR_KIND == 2) {
        eval_kbx(l_half, total, true);
    } else if constexpr (BPR_KIND == 8) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            eval_kbx(2 * vw + l_half, total, vw == 0);
        }
    } else if constexpr (BPR_KIND == 16) {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
            eval_kbx(2 * vw + l_half, s, true);
            eval_kbx(2 * vw + l_half + 8, s, false);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
                }
        }
    } else {
#pragma unroll 1
        for (int vw = 0; vw < 4; ++vw) {
            float s[R][NC];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll 1
            for (int kbx = 2 * vw + l_half; kbx < nsb; kbx += 8) {
                eval_kbx(kbx, s, false);
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int c = 0; c < NC; ++c) total[r][c] = (vw == 0) ? s[r][c] : (total[r][c] + s[r][c]);
        }
    }

    constexpr int P = s26ts::pow2_ceil(NC);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!valid[r]) continue;
        float v[P];
#pragma unroll
        for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
        for (int c = NC; c < P; ++c) v[c] = 0.0f;
        const float sum = s26ts::tsum<P>(v, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
            yp[static_cast<std::size_t>(c) * n_out_cur + (row_base + r)] = sum;
        }
    }
#endif
}

// Stride matching verify_kernels.hpp kNonfiniteBlocks = 16 so out_nonfinite matches Verifier::note_nonfinite.
constexpr int kHeadNfStride = 16;

__device__ __forceinline__ unsigned long long head_argmax_pack_key(uint32_t bits, int row) {
    if ((bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u) return 0ULL;
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<unsigned long long>(ord) << 32) |
           static_cast<unsigned long long>(~static_cast<uint32_t>(row));
}

__device__ __forceinline__ unsigned long long head_shfl_xor_u64(unsigned long long v, int off) {
    const uint32_t lo = static_cast<uint32_t>(v & 0xffffffffULL);
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    const uint32_t rlo = __shfl_xor_sync(0xffffffffu, lo, off);
    const uint32_t rhi = __shfl_xor_sync(0xffffffffu, hi, off);
    return (static_cast<unsigned long long>(rhi) << 32) | static_cast<unsigned long long>(rlo);
}

// Fused Stage-1 Q6_K LM head GEMV + CTA argmax + nonfinite (n_in == 2048, NT = true, static LDS -> dyn_lds = 0).
template <int NC, int R>
__global__ void __launch_bounds__(256) rdna_q6k_lds_head_argmax_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, uint32_t* __restrict__ out_nonfinite,
        unsigned long long* __restrict__ scratch_u64, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) out_nonfinite; (void) scratch_u64; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_lds_head_argmax_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_lds_head_argmax_kernel supports R=1 or 2");
    constexpr int kNsb = 8;
    constexpr int kXs = 64;
    __shared__ alignas(16) int s_qs[NC * kNsb * 64];
    __shared__ float s_d8[NC * kNsb * 8];
    __shared__ unsigned long long s_cand[NC][8];
    __shared__ uint32_t s_nf_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_base = (static_cast<int>(blockIdx.x) * 8 + wave) * R;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    if (tid == 0) s_nf_mask = 0u;
    const int q_t = tid & 3;
    constexpr int total_q8 = kNsb * NC * 8;
    for (int idx = tid >> 2; idx < total_q8; idx += 64) {
        const int sb_off = idx / (NC * 8);
        const int rem = idx - sb_off * (NC * 8);
        const int c = rem >> 3;
        const int xb_i = rem & 7;
        const Q81* src = x + static_cast<std::size_t>(c) * kXs + static_cast<std::size_t>(sb_off) * 8 + xb_i;
        const int* qp = reinterpret_cast<const int*>(src->qs);
        int* dst_q = s_qs + idx * 8;
        dst_q[q_t]     = qp[q_t];
        dst_q[q_t + 4] = qp[q_t + 4];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    __syncthreads();

    bool valid[R];
    const uint8_t* wr[R];
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row_base + r;
        valid[r] = row < n_out;
        wr[r] = w + static_cast<std::size_t>(valid[r] ? row : 0) * kNsb * BB_Q6K;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }

#pragma unroll 2
    for (int sb = 0; sb < kNsb; ++sb) {
        uint32_t l0[R], l1[R], h0[R], h1[R];
        int w0[R], w1[R];
        float ds[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (valid[r]) {
                const uint8_t* b = wr[r] + static_cast<std::size_t>(sb) * BB_Q6K;
                const uint2 lv = ld64_b2<true>(b + ql_off);
                const uint2 hv = ld64_b2<true>(b + qh_off);
                l0[r] = lv.x; l1[r] = lv.y;
                h0[r] = hv.x; h1[r] = hv.y;
                const int sc = nt_ld_s8<true>(reinterpret_cast<const int8_t*>(b + sc_off));
                const float d = __half2float(__ushort_as_half(nt_ld16<true>(reinterpret_cast<const uint16_t*>(b + 208))));
                ds[r] = d * static_cast<float>(sc);
            } else {
                l0[r] = 0u; l1[r] = 0u; h0[r] = 0u; h1[r] = 0u; ds[r] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t lo0 = (l0[r] >> ns) & 0x0f0f0f0fu, lo1 = (l1[r] >> ns) & 0x0f0f0f0fu;
            const uint32_t hi0 = ((h0[r] >> hs) & 0x03030303u) << 4, hi1 = ((h1[r] >> hs) & 0x03030303u) << 4;
            w0[r] = static_cast<int>(((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
            w1[r] = static_cast<int>(((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int idx_base = (sb * NC + c) * 8 + xb;
            const int2 q2 = *reinterpret_cast<const int2*>(s_qs + idx_base * 8 + xi);
            const float d8 = s_d8[idx_base];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int s = dot4_s8(w0[r], q2.x, 0);
                s = dot4_s8(w1[r], q2.y, s);
                acc[r][c] = fmaf(ds[r] * d8, static_cast<float>(s), acc[r][c]);
            }
        }
    }

    uint32_t local_nf = 0u;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[r][c]);
            if (lane == 0) {
                unsigned long long cand = 0ULL;
                if (valid[r]) {
                    const uint32_t bits = __float_as_uint(v);
                    if ((bits & 0x7f800000u) == 0x7f800000u) local_nf |= (1u << c);
                    cand = head_argmax_pack_key(bits, row_base + r);
                }
                if (r == 0) s_cand[c][wave] = cand;
                else if (cand > s_cand[c][wave]) s_cand[c][wave] = cand;
            }
        }
    }
    if (lane == 0 && local_nf != 0u) atomicOr(&s_nf_mask, local_nf);
    __syncthreads();

    if (tid < 64) {
        const int c = tid >> 3;
        const int wv = tid & 7;
        unsigned long long bk = (c < NC) ? s_cand[c][wv] : 0ULL;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const unsigned long long o = head_shfl_xor_u64(bk, off);
            if (o > bk) bk = o;
        }
        if (wv == 0 && c < NC) {
            if (bk != 0ULL) atomicMax(&scratch_u64[c], bk);
            if (out_nonfinite != nullptr && ((s_nf_mask >> c) & 1u) != 0u) {
                atomicOr(&out_nonfinite[c * kHeadNfStride], 1u);
            }
        }
    }
#endif
}

// Bit-exact fused Stage-1 Q6_K LM head GEMV + CTA argmax + nonfinite (n_in == 2048, NT = true, static LDS -> dyn_lds = 0).
template <int NC, int R>
__global__ void __launch_bounds__(256) rdna_q6k_exact_lds_head_argmax_kernel(
        const uint8_t* __restrict__ w, const Q81* __restrict__ x, uint32_t* __restrict__ out_nonfinite,
        unsigned long long* __restrict__ scratch_u64, int n_out) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx906__) || defined(__GFX9__))
    (void) w; (void) x; (void) out_nonfinite; (void) scratch_u64; (void) n_out;
    return;
#else
    static_assert(NC >= 1 && NC <= 8, "rdna_q6k_exact_lds_head_argmax_kernel supports NC=1..8");
    static_assert(R == 1 || R == 2, "rdna_q6k_exact_lds_head_argmax_kernel supports R=1 or 2");
    constexpr int kNsb = 8;
    constexpr int kXs = 64;
    __shared__ alignas(16) int s_qs[NC * kXs * 8];
    __shared__ float s_d8[NC * kXs];
    __shared__ unsigned long long s_cand[NC][8];
    __shared__ uint32_t s_nf_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (tid == 0) s_nf_mask = 0u;
    const int q_t = tid & 7;
    constexpr int total_q8 = NC * kXs;
    for (int idx = tid >> 3; idx < total_q8; idx += 32) {
        const Q81* src = x + idx;
        s_qs[idx * 8 + q_t] = reinterpret_cast<const int*>(src->qs)[q_t];
        if (q_t == 0) s_d8[idx] = __low2float(src->ds);
    }
    if (tid < NC * 8) s_cand[tid >> 3][tid & 7] = 0ULL;
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane >> 3) & 1);
    const int qi = lane & 7;
    const int ql_off = 4 * lane;
    const int qh_off = 128 + 4 * (8 * (lane >> 4) + qi);
    const int sc_base = 192 + 8 * (lane >> 4);
    const int sc_byte = (lane >> 2) & 3;
    const int vh_shift = 2 * ((lane >> 3) & 1);

    constexpr int P = s26ts::pow2_ceil(NC);
    uint32_t local_nf = 0u;
    for (int blk = static_cast<int>(blockIdx.x); blk * 8 * R < n_out; blk += static_cast<int>(gridDim.x)) {
        const int row_base = (blk * 8 + wave) * R;
        bool valid[R];
        const uint8_t* wr[R];
        float total[R][NC];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row_base + r;
            valid[r] = row < n_out;
            wr[r] = w + static_cast<std::size_t>(valid[r] ? row : 0) * kNsb * BB_Q6K;
#pragma unroll
            for (int c = 0; c < NC; ++c) total[r][c] = 0.0f;
        }

        for (int vw = 0; vw < 4; ++vw) {
            Q6ExactDec w0[R], w1[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (valid[r]) {
                    w0[r] = load_q6_exact_dec<true>(wr[r] + static_cast<std::size_t>(vw) * BB_Q6K,
                                                    ql_off, qh_off, sc_base, sc_byte, vh_shift);
                    w1[r] = load_q6_exact_dec<true>(wr[r] + static_cast<std::size_t>(vw + 4) * BB_Q6K,
                                                    ql_off, qh_off, sc_base, sc_byte, vh_shift);
                }
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int col_base = c * 64 + vw * 8 + bq8_offset;
                const int u0a = s_qs[col_base * 8 + qi];
                const int u1a = s_qs[(col_base + 2) * 8 + qi];
                const float d8a_0 = s_d8[col_base];
                const float d8a_1 = s_d8[col_base + 2];
                float s[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w0[r].vi0, u0a, 0), w0[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w0[r].vi1, u1a, 0), w0[r].sc1);
                        float sumf = fmaf(d8a_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8a_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w0[r].d, sumf, 0.0f);
                    }
                }
                const int u0b = s_qs[(col_base + 32) * 8 + qi];
                const int u1b = s_qs[(col_base + 34) * 8 + qi];
                const float d8b_0 = s_d8[col_base + 32];
                const float d8b_1 = s_d8[col_base + 34];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (valid[r]) {
                        const int dp0 = __mul24(STRATA_DP4A(w1[r].vi0, u0b, 0), w1[r].sc0);
                        const int dp1 = __mul24(STRATA_DP4A(w1[r].vi1, u1b, 0), w1[r].sc1);
                        float sumf = fmaf(d8b_0, static_cast<float>(dp0), 0.0f);
                        sumf = fmaf(d8b_1, static_cast<float>(dp1), sumf);
                        s[r] = fmaf(w1[r].d, sumf, s[r]);
                        total[r][c] = (vw == 0) ? s[r] : (total[r][c] + s[r]);
                    }
                }
            }
        }

#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v[P];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = total[r][c];
#pragma unroll
            for (int c = NC; c < P; ++c) v[c] = 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int c = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(c) && c < NC) {
                unsigned long long cand = 0ULL;
                if (valid[r]) {
                    const uint32_t bits = __float_as_uint(sum);
                    if ((bits & 0x7f800000u) == 0x7f800000u) local_nf |= (1u << c);
                    cand = head_argmax_pack_key(bits, row_base + r);
                }
                if (cand > s_cand[c][wave]) s_cand[c][wave] = cand;
            }
        }
    }
    if (local_nf != 0u) atomicOr(&s_nf_mask, local_nf);
    __syncthreads();

    if (tid < 64) {
        const int c = tid >> 3;
        const int wv = tid & 7;
        unsigned long long bk = (c < NC) ? s_cand[c][wv] : 0ULL;
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const unsigned long long o = head_shfl_xor_u64(bk, off);
            if (o > bk) bk = o;
        }
        if (wv == 0 && c < NC) {
            if (bk != 0ULL && bk > *reinterpret_cast<const volatile unsigned long long*>(&scratch_u64[c])) {
                atomicMax(&scratch_u64[c], bk);
            }
            if (out_nonfinite != nullptr && ((s_nf_mask >> c) & 1u) != 0u) {
                atomicOr(&out_nonfinite[c * kHeadNfStride], 1u);
            }
        }
    }
#endif
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool dev_is_rdna_wave32() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cached = ok[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        cudaDeviceProp p{};
        const bool prop_ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!prop_ok) (void) cudaGetLastError();
        const bool is_rdna = prop_ok && p.warpSize == 32 &&
            (std::strncmp(p.gcnArchName, "gfx103", 6) == 0 ||
             std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ||
             std::strncmp(p.gcnArchName, "gfx12", 5) == 0);
        cached = is_rdna ? 2 : 1;
        ok[dev].store(cached, std::memory_order_release);
    }
    return cached == 2;
}

bool dev_is_gfx1030_wave32() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cached = ok[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        cudaDeviceProp p{};
        const bool prop_ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!prop_ok) (void) cudaGetLastError();
        cached = (prop_ok && p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1030")) ? 2 : 1;
        ok[dev].store(cached, std::memory_order_release);
    }
    return cached == 2;
}

bool rdna_q6k_lds_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q6K_LDS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

template <int R, bool NT>
void q6k_launch_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                       const uint8_t* w2, float* y2, int n_out2) {
    constexpr int kMaxSmem = 49152;
    const int nsb = n_in / QK;
    const int sb_bytes = nc * 8 * static_cast<int>(sizeof(Q81));
    const int max_tile_sb = kMaxSmem / sb_bytes;
    const int tile_sb = nsb < max_tile_sb ? nsb : max_tile_sb;
    const std::size_t smem = static_cast<std::size_t>(tile_sb) * static_cast<std::size_t>(sb_bytes);
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q6k_lds_kernel<1,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 2:  rdna_q6k_lds_kernel<2,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 3:  rdna_q6k_lds_kernel<3,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 4:  rdna_q6k_lds_kernel<4,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 5:  rdna_q6k_lds_kernel<5,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 6:  rdna_q6k_lds_kernel<6,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 7:  rdna_q6k_lds_kernel<7,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 8:  rdna_q6k_lds_kernel<8,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 9:  rdna_q6k_lds_kernel<9,  R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 10: rdna_q6k_lds_kernel<10, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 11: rdna_q6k_lds_kernel<11, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 12: rdna_q6k_lds_kernel<12, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 13: rdna_q6k_lds_kernel<13, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 14: rdna_q6k_lds_kernel<14, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        case 15: rdna_q6k_lds_kernel<15, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
        default: rdna_q6k_lds_kernel<16, R, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2, tile_sb); break;
    }
}

void q6k_launch_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                    cudaStream_t s, const uint8_t* w2, float* y2, int n_out2) {
    if (r == 2) {
        if (nt) q6k_launch_lds_nr<2, true>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
        else    q6k_launch_lds_nr<2, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
    } else {
        if (nt) q6k_launch_lds_nr<1, true>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
        else    q6k_launch_lds_nr<1, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2);
    }
}

template <int R, bool NT, bool BPR8>
void q6k_launch_exact_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                             const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q6k_exact_lds_kernel<1, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q6k_exact_lds_kernel<2, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q6k_exact_lds_kernel<3, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q6k_exact_lds_kernel<4, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q6k_exact_lds_kernel<5, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q6k_exact_lds_kernel<6, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q6k_exact_lds_kernel<7, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q6k_exact_lds_kernel<8, R, NT, BPR8><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

void q6k_launch_exact_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r, bool nt,
                          cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const bool bpr8 = (n_in == 2048);
    if (r == 2) {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_nr<2, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<2, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_nr<2, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<2, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    } else {
        if (nt) {
            if (bpr8) q6k_launch_exact_lds_nr<1, true,  true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<1, true,  false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        } else {
            if (bpr8) q6k_launch_exact_lds_nr<1, false, true >(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
            else      q6k_launch_exact_lds_nr<1, false, false>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        }
    }
}

template <int R, int BPR_KIND, bool NT = false>
void q4k_launch_exact_lds_nr(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, cudaStream_t s,
                             const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R) +
                                                  (w2 ? (n_out2 + 8 * R - 1) / (8 * R) : 0));
    switch (nc) {
        case 1:  rdna_q4k_exact_lds_kernel<1, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2:  rdna_q4k_exact_lds_kernel<2, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3:  rdna_q4k_exact_lds_kernel<3, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4:  rdna_q4k_exact_lds_kernel<4, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5:  rdna_q4k_exact_lds_kernel<5, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6:  rdna_q4k_exact_lds_kernel<6, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7:  rdna_q4k_exact_lds_kernel<7, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_q4k_exact_lds_kernel<8, R, BPR_KIND, NT><<<blocks, 256, smem, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

template <bool NT>
void q4k_launch_exact_lds_nt(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r,
                             cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem) {
    if (r == 2) {
        if (n_in == 512)       q4k_launch_exact_lds_nr<2, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_nr<2, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_nr<2, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_nr<2, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    } else {
        if (n_in == 512)       q4k_launch_exact_lds_nr<1, 2,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 2048) q4k_launch_exact_lds_nr<1, 8,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else if (n_in == 4096) q4k_launch_exact_lds_nr<1, 16, NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
        else                   q4k_launch_exact_lds_nr<1, 0,  NT>(wb, x, y, n_in, n_out, nc, s, w2, y2, n_out2, smem);
    }
}

void q4k_launch_exact_lds(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int nc, int r,
                          cudaStream_t s, const uint8_t* w2, float* y2, int n_out2, std::size_t smem,
                          bool nt = false) {
    if (nt) q4k_launch_exact_lds_nt<true >(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
    else    q4k_launch_exact_lds_nt<false>(wb, x, y, n_in, n_out, nc, r, s, w2, y2, n_out2, smem);
}

template <int R>
void q6k_launch_lds_head_argmax_nr(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                   unsigned long long* scratch_u64, int n_out, int nc, cudaStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    switch (nc) {
        case 1: rdna_q6k_lds_head_argmax_kernel<1, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 2: rdna_q6k_lds_head_argmax_kernel<2, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 3: rdna_q6k_lds_head_argmax_kernel<3, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 4: rdna_q6k_lds_head_argmax_kernel<4, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 5: rdna_q6k_lds_head_argmax_kernel<5, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 6: rdna_q6k_lds_head_argmax_kernel<6, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 7: rdna_q6k_lds_head_argmax_kernel<7, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        default: rdna_q6k_lds_head_argmax_kernel<8, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
    }
}

void q6k_launch_lds_head_argmax(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                unsigned long long* scratch_u64, int n_out, int nc, int r, cudaStream_t s) {
    if (r == 2) q6k_launch_lds_head_argmax_nr<2>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
    else        q6k_launch_lds_head_argmax_nr<1>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
}

unsigned rdna_head_argmax_grid_cap() {
    static const unsigned cap = [] {
        const char* v = std::getenv("STRATA_HEAD_ARGMAX_GRID");
        const int iv = (v != nullptr && v[0] != '\0') ? std::atoi(v) : 480;
        return iv > 0 ? static_cast<unsigned>(iv) : 0u;
    }();
    return cap;
}

template <int R>
void q6k_launch_exact_lds_head_argmax_nr(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                         unsigned long long* scratch_u64, int n_out, int nc, cudaStream_t s) {
    const unsigned full_blocks = static_cast<unsigned>((n_out + 8 * R - 1) / (8 * R));
    const unsigned cap = rdna_head_argmax_grid_cap();
    const unsigned blocks = (cap > 0u && full_blocks > cap) ? cap : full_blocks;
    switch (nc) {
        case 1: rdna_q6k_exact_lds_head_argmax_kernel<1, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 2: rdna_q6k_exact_lds_head_argmax_kernel<2, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 3: rdna_q6k_exact_lds_head_argmax_kernel<3, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 4: rdna_q6k_exact_lds_head_argmax_kernel<4, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 5: rdna_q6k_exact_lds_head_argmax_kernel<5, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 6: rdna_q6k_exact_lds_head_argmax_kernel<6, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        case 7: rdna_q6k_exact_lds_head_argmax_kernel<7, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
        default: rdna_q6k_exact_lds_head_argmax_kernel<8, R><<<blocks, 256, 0, s>>>(wb, x, out_nonfinite, scratch_u64, n_out); break;
    }
}

void q6k_launch_exact_lds_head_argmax(const uint8_t* wb, const Q81* x, uint32_t* out_nonfinite,
                                      unsigned long long* scratch_u64, int n_out, int nc, int r, cudaStream_t s) {
    if (r == 2) q6k_launch_exact_lds_head_argmax_nr<2>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
    else        q6k_launch_exact_lds_head_argmax_nr<1>(wb, x, out_nonfinite, scratch_u64, n_out, nc, s);
}

}  // namespace

bool rdna_q4k_exact_lds_on() {
    if (!dev_is_rdna_wave32()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA_Q4K_EXACT_LDS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
}

bool rdna_q4k_exact_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                          const void* w2v, float* y2, int n_out2) {
    if (!rdna_q4k_exact_lds_on()) return false;
    if (!w || !xq || !y || !stream) return false;
    if ((reinterpret_cast<std::uintptr_t>(w) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0u) return false;
    if (n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && (!y2 || n_out2 <= 0 ||
        (reinterpret_cast<std::uintptr_t>(w2v) & 15u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(y2) & 3u) != 0u)) return false;
    const int xs = n_in / 32;
    const std::size_t bytes_per_col = static_cast<std::size_t>(xs) * 44u;
    const int max_nc = static_cast<int>(49152u / bytes_per_col);
    if (max_nc < 1) return false;
    const int cap_nc = max_nc > 8 ? 8 : max_nc;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int r = 2;
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int nc = (cap_nc == 8 && rem > 8) ? (rem == 9 ? 5 : 8) : (rem < cap_nc ? rem : cap_nc);
        const std::size_t smem = static_cast<std::size_t>(nc) * bytes_per_col;
        const Q81* xc = x + static_cast<std::size_t>(c0) * xs;
        float* yc = y + static_cast<std::size_t>(c0) * n_out;
        float* y2c = y2 ? (y2 + static_cast<std::size_t>(c0) * n_out2) : nullptr;
        q4k_launch_exact_lds(wb, xc, yc, n_in, n_out, nc, r, s, w2, y2c, n_out2, smem, false);
        c0 += nc;
    }
    return true;
}

bool rdna_q4k_exact_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q4k_exact_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_head_argmax(const void* w, const void* xq, uint32_t* out_nonfinite,
                          unsigned long long* scratch_u64, int n_in, int n_out, int ncols, void* stream) {
    if (!dev_is_gfx1030_wave32()) return false;
    if (!w || !xq || !scratch_u64 || !stream) return false;
    if (n_in != 2048 || n_out < 32768 || ncols < 1 || ncols > 8) return false;
    if ((reinterpret_cast<std::uintptr_t>(w) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(xq) & 3u) != 0u ||
        (reinterpret_cast<std::uintptr_t>(scratch_u64) & 7u) != 0u) return false;
    if (out_nonfinite != nullptr && (reinterpret_cast<std::uintptr_t>(out_nonfinite) & 3u) != 0u) return false;

    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int r = 2;
    if (!rdna_q6k_enabled() || strata::core::rdna23_exact()) {
        q6k_launch_exact_lds_head_argmax(wb, x, out_nonfinite, scratch_u64, n_out, ncols, r, s);
    } else {
        q6k_launch_lds_head_argmax(wb, x, out_nonfinite, scratch_u64, n_out, ncols, r, s);
    }
    return true;
}

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    const bool use_lds = rdna_q6k_lds_on() && !strata::core::rdna23_exact() && dev_is_rdna_wave32();
    if (w2v != nullptr) {
        if (use_lds) {
            if (!y2 || n_out2 <= 0) return false;
        } else if (n_out % 8 != 0) {
            return false;
        }
    }
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    if (use_lds) {
        q6k_launch_lds(wb, x, y, n_in, n_out, ncols, 2, false, s, w2, y2, n_out2);
        return true;
    }
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled()) return false;
    static const bool wmma_dec_off = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    if (wmma_dec_off) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}
#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q4k_exact_lds_on() { return false; }
bool rdna_q4k_exact_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q4k_exact_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q6k_head_argmax(const void*, const void*, uint32_t*, unsigned long long*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels
