// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_gr.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 DPP hyper-connection read:
// split-K down + partial-folding up (opt-in via STRATA_GR_RDNA=1 or STRATA_HIP_FAST_DEC=1 on gfx11).
// Ported from MIT Strata-rdna3 with CU-count-safe persistent fusion gating and WDDM-safe wall_clock64() spin guards
// (rdna3_wddm_guard.hpp), operating directly on 0.2.18 FusedGrArgs (BF16 and s_down/s_up per-32 FP32-scale int8).
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

bool rdna_gr_enabled();
bool rdna_gr_q8_no_cnt();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int N = (int) (strata::core::kCompiledGeometry.n_embd >= 512 ? strata::core::kCompiledGeometry.n_embd : 2560);
constexpr int HC = (int) (strata::core::kCompiledGeometry.hc > 0 ? strata::core::kCompiledGeometry.hc : 4);
constexpr int D = N * HC;
constexpr int LR = (int) (strata::core::kCompiledGeometry.hc_lr >= 32 ? strata::core::kCompiledGeometry.hc_lr : 320);
constexpr int PR = LR + HC;
constexpr int LU = LR / 32;
constexpr int H = N / 2;
constexpr int TH = 256, WV = TH / 32;
constexpr int HQ = H / 8 / 32;
constexpr int UC = 16;
constexpr int UB = N / UC;
constexpr bool kRdnaGrShapeOk = strata::core::kCompiledGeometry.hc == 4 &&
                                (strata::core::kCompiledGeometry.n_embd % 512) == 0 &&
                                strata::core::kCompiledGeometry.hc_lr >= 32 &&
                                (strata::core::kCompiledGeometry.hc_lr % 32) == 0 &&
                                (LR / (2 * WV) + 1) * 2 * HC >= UB;
static_assert(HQ >= 1 && 32 * HQ * 8 == H, "the down read needs whole 32x8 blocks per half stream");
static_assert(H % 4 == 0, "the down read loads float4");
static_assert(LR % 32 == 0, "up reads LR / 8 uint4 per lane pair");
static_assert(LR % (2 * WV) == 0, "the a8 inject row is rg = LR / (RW * WV)");
static_assert(N % UC == 0, "up covers N in UC columns");
static_assert(8 * UC <= TH, "T * UC lanes fit a block, the threads read one token each up to 8");

unsigned* g_gr_bar[64] = {};
int g_gr_can_fuse[64] = {};   // 0 unknown, 1 no, 2 yes
int g_gr_off[64] = {};        // set by the verifier's check (fused_gr_check): the read disagreed, the default one runs

struct RdnaGr {
    FusedGrArgs a[kFusedGrMaxT];
    float* part = nullptr;
    float* ss = nullptr;
    unsigned* bar = nullptr;
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 ntload(const uint4* p) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

#define STRATA_GR_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false))

__device__ __forceinline__ float wsum(float v) {
    v += STRATA_GR_DPP(v, 0xB1);
    v += STRATA_GR_DPP(v, 0x4E);
    v += STRATA_GR_DPP(v, 0x141);
    v += STRATA_GR_DPP(v, 0x140);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

__device__ __forceinline__ float max8(float v) {
    v = fmaxf(v, STRATA_GR_DPP(v, 0x161));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP(v, 0x164));
    return v;
}

__device__ __forceinline__ void quant4(float4 x, uint32_t* q, float* d, bool first) {
    const float amax = max8(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float dd = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int a = __float2int_rn(x.x * id), b = __float2int_rn(x.y * id);
    const int c = __float2int_rn(x.z * id), e = __float2int_rn(x.w * id);
    *q = (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (e & 0xff) << 24);
    if (first) *d = dd;
}

__device__ __forceinline__ int dot8i(uint2 w, uint2 a) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y,
                                   __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, 0, false), false);
#elif defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __dp4a((int) w.y, (int) a.y, __dp4a((int) w.x, (int) a.x, 0));
#else
    return __builtin_amdgcn_sdot4((int) w.y, (int) a.y, __builtin_amdgcn_sdot4((int) w.x, (int) a.x, 0, false), false);
#endif
}

__device__ __forceinline__ float dot8(const uint4 w, const float4 x0, const float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc); acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc); acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc); acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc); acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

__device__ __forceinline__ float dot8q(const uint2 w, float d, const float4 x0, const float4 x1, float acc) {
    float s = 0.0f;
    s = fmaf((float) (int8_t) (w.x), x0.x, s);       s = fmaf((float) (int8_t) (w.x >> 8), x0.y, s);
    s = fmaf((float) (int8_t) (w.x >> 16), x0.z, s); s = fmaf((float) (int8_t) (w.x >> 24), x0.w, s);
    s = fmaf((float) (int8_t) (w.y), x1.x, s);       s = fmaf((float) (int8_t) (w.y >> 8), x1.y, s);
    s = fmaf((float) (int8_t) (w.y >> 16), x1.z, s); s = fmaf((float) (int8_t) (w.y >> 24), x1.w, s);
    return fmaf(d, s, acc);
}

// Raw GGUF Q8_0 (34 B/block: 2B half d + 32B int8 qs; only 2-byte alignment guaranteed across blocks).
__device__ __forceinline__ void ld_q8_8(const uint8_t* __restrict__ row, int j, uint2& wq, float& d) {
    const uint8_t* blk = row + (size_t) (j >> 5) * 34;
    const uint16_t dh = *reinterpret_cast<const uint16_t*>(blk);
    d = __half2float(__ushort_as_half(dh));
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + (j & 31));
    wq.x = (uint32_t) q16[0] | ((uint32_t) q16[1] << 16);
    wq.y = (uint32_t) q16[2] | ((uint32_t) q16[3] << 16);
}

// #9039 piece 1 (STRATA_GR_LOADS=1, opt-in): issue all tokens' global/LDS loads side-by-side instead of serially per token.
template <int T, int RW, bool PAR_LOADS = false>
__global__ void __launch_bounds__(TH) rdna_gr_down(RdnaGr m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    uint4 wv4[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
        if (act[r]) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    const int e0 = c * N + h * H;
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
        *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
    if constexpr (PAR_LOADS) {
#pragma unroll 1
        for (int k0 = 0; k0 < T; k0 += 4) {
            constexpr int KT = (T < 4) ? T : 4;
            float acc[KT][RW];
#pragma unroll
            for (int kk = 0; kk < KT; ++kk)
#pragma unroll
                for (int r = 0; r < RW; ++r) acc[kk][r] = 0.0f;
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = (lane + 32 * q) * 8;
                float4 a0[KT], a1[KT];
#pragma unroll
                for (int kk = 0; kk < KT; ++kk) {
                    const int k = k0 + kk;
                    if (k < T) {
                        a0[kk] = *reinterpret_cast<const float4*>(&xs[k][j]);
                        a1[kk] = *reinterpret_cast<const float4*>(&xs[k][j + 4]);
                    } else {
                        a0[kk] = make_float4(0.f, 0.f, 0.f, 0.f);
                        a1[kk] = a0[kk];
                    }
                }
#pragma unroll
                for (int r = 0; r < RW; ++r) {
#pragma unroll
                    for (int kk = 0; kk < KT; ++kk)
                        acc[kk][r] = dot8(wv4[r][q], a0[kk], a1[kk], acc[kk][r]);
                }
            }
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const int k = k0 + kk;
                if (k < T) {
#pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const int row = (rg * WV + wv) * RW + r;
                        const float v = wsum(acc[kk][r]);
                        if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
                    }
                }
            }
        }
    } else {
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) {
                b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]);
                b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]);
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]), v1 = wsum(acc1[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (act[r] && lane == 1 && two) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
        }
    }
    }
}

template <int T>
__device__ __forceinline__ void inject_slice(const RdnaGr& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inject + (size_t) row * D + e0);
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        uint4 wb[HQ];
#pragma unroll
        for (int q = 0; q < HQ; ++q) wb[q] = ntload(w4 + lane + 32 * q);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u);
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
            acc = dot8(wb[q], v[0], v[1], acc);
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

// Per-32 FP32-scale int8 weights (0.2.18 FusedGrArgs: w_down holds int8 codes, s_down holds float scales).
template <int T, int RW>
__device__ __forceinline__ void down_a8_body(const RdnaGr& m, const int bx, const int by) {
    __shared__ __align__(16) uint32_t xq[T][H / 4];
    __shared__ float xd[T][H / 32];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.a[0].w_down);
    const float* sd = m.a[0].s_down;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        if (!act[r]) continue;
        const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
        const float* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            wq[r][q] = ntload2(w2 + lane + 32 * q);
            wd[r][q] = s2[(lane + 32 * q) >> 2];
        }
    }
    const int e0 = c * N + h * H;
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
        const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = lane + 32 * q;
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int RW>
__global__ void __launch_bounds__(TH) rdna_gr_down_a8(RdnaGr m) {
    down_a8_body<T, RW>(m, blockIdx.x, blockIdx.y);
}

struct RdnaQ81 {
    half2 ds;
    int8_t qs[32];
};

template <int T>
__device__ __forceinline__ void q8_tail(const RdnaGr& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = __hip_atomic_fetch_add(c, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 1u;
        if (last) __hip_atomic_store(c, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wave >= T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[wave].mixed + c0 + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[wave].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

template <int T>
__device__ __forceinline__ void inject_slice_q8_raw(const RdnaGr& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    const uint8_t* qi = reinterpret_cast<const uint8_t*>(m.a[0].q8_inject);
    constexpr size_t Q8_D_ROW = (size_t) (D / 32) * 34;
    const size_t slice_off = (size_t) (e0 / 32) * 34;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const FusedGrArgs& a = m.a[k];
        const uint8_t* rptr = qi + (size_t) row * Q8_D_ROW + slice_off;
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        uint2 wq[HQ];
        float wd[HQ];
#pragma unroll
        for (int q = 0; q < HQ; ++q) ld_q8_8(rptr, (lane + 32 * q) * 8, wq[q], wd[q]);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u);
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
            acc = dot8q(wq[q], wd[q], v[0], v[1], acc);
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

template <int T, int RW, bool A8>
__global__ void __launch_bounds__(TH) rdna_gr_down_q8_raw(RdnaGr m) {
    __shared__ __align__(16) uint32_t xq[A8 ? T : 1][A8 ? H / 4 : 1];
    __shared__ float xd[A8 ? T : 1][A8 ? H / 32 : 1];
    __shared__ __align__(16) float xs[A8 ? 1 : T][A8 ? 1 : H];
    __shared__ float sq[WV][T];
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.a[0].q8_inject != nullptr) inject_slice_q8_raw<T>(m, slice);
        else if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const uint8_t* qd = reinterpret_cast<const uint8_t*>(m.a[0].q8_down);
    constexpr size_t Q8_D_ROW = (size_t) (D / 32) * 34;
    const int e0 = c * N + h * H;
    const size_t slice_off = (size_t) (e0 / 32) * 34;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        if (!act[r]) continue;
        const uint8_t* rptr = qd + (size_t) row * Q8_D_ROW + slice_off;
#pragma unroll
        for (int q = 0; q < HQ; ++q) ld_q8_8(rptr, (lane + 32 * q) * 8, wq[r][q], wd[r][q]);
    }
#pragma unroll 4
    for (int it = t; it < T * (H / 4); it += TH) {
        const int k = it / (H / 4), i = (it - k * (H / 4)) * 4;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
        if (a.apply) {
            const float gw = 2.0f * sigm(a.inj_prev[c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + e0 + i);
        const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        if constexpr (A8) {
            quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
        } else {
            *reinterpret_cast<float4*>(&xs[k][i]) = v;
        }
    }
    if (rg == 0) {
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
            float s = 0.0f;
            for (int i = t * 4; i < H; i += TH * 4) {
                float4 r = *reinterpret_cast<const float4*>(a.R + e0 + i);
                if (a.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + h * H + i);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            }
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = lane + 32 * q;
            if constexpr (A8) {
                const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
                const float ad = xd[k][ch >> 2];
#pragma unroll
                for (int r = 0; r < RW; ++r)
                    acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
            } else {
                const int j = ch * 8;
                const float4 a0 = *reinterpret_cast<const float4*>(&xs[k][j]);
                const float4 a1 = *reinterpret_cast<const float4*>(&xs[k][j + 4]);
#pragma unroll
                for (int r = 0; r < RW; ++r)
                    acc[r] = dot8q(wq[r][q], wd[r][q], a0, a1, acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, bool A8>
__global__ void __launch_bounds__(TH) rdna_gr_up_q8_raw(RdnaGr m) {
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][A8 ? LR / 4 : 1];
    __shared__ float lod[A8 ? T : 1][A8 ? LR / 32 : 1];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC];
    const int t = threadIdx.x, bx = (int) blockIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    const uint8_t* qu = reinterpret_cast<const uint8_t*>(m.a[0].q8_up);
    constexpr size_t Q8_LR_ROW = (size_t) (LR / 32) * 34;
    const uint8_t* rptr = qu + (size_t) i * Q8_LR_ROW;
    uint2 w8[LU];
    float d8[LU];
#pragma unroll
    for (int u = 0; u < LU; ++u) ld_q8_8(rptr, (q + 4 * u) * 8, w8[u], d8[u]);
    const float wn = m.a[0].w_norm[i];
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    const bool has_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
    for (int idx = t; idx < T * PR; idx += TH) {
        const int k = idx / PR, j = idx - k * PR;
        if (j >= LR && (bx != 0 || !has_inj)) continue;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.a[k].lo[j] = lo[k][j];
        } else if (bx == 0 && has_inj) {
            m.a[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            if constexpr (A8)
                a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else
                a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        if (q == 0) {
            const FusedGrArgs& ak = m.a[k];
            float r = ak.R[i];
            if (ak.apply) {
                r = fmaf(ak.bo_prev[d], 2.0f * sigm(ak.inj_prev[c] / (float) HC), r);
                ak.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(a);
        }
    }
    __syncthreads();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UC);
}

template <int T>
__global__ void __launch_bounds__(TH) rdna_gr_up_q8_raw_uc32(RdnaGr m) {
    constexpr int UC2 = 32;
    __shared__ __align__(16) uint32_t loq[T][LR / 4];
    __shared__ float lod[T][LR / 32];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC2];
    const int t = threadIdx.x, bx = (int) blockIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / 16, dd0 = rr - c * 16;
    const int d0 = bx * UC2 + dd0, d1 = d0 + 16;
    const int i0 = c * N + d0, i1 = c * N + d1;
    const uint8_t* qu = reinterpret_cast<const uint8_t*>(m.a[0].q8_up);
    constexpr size_t Q8_LR_ROW = (size_t) (LR / 32) * 34;
    const uint8_t* rptr0 = qu + (size_t) i0 * Q8_LR_ROW;
    const uint8_t* rptr1 = qu + (size_t) i1 * Q8_LR_ROW;
    uint2 w8_0[LU], w8_1[LU];
    float d8_0[LU], d8_1[LU];
#pragma unroll
    for (int u = 0; u < LU; ++u) {
        ld_q8_8(rptr0, (q + 4 * u) * 8, w8_0[u], d8_0[u]);
        ld_q8_8(rptr1, (q + 4 * u) * 8, w8_1[u], d8_1[u]);
    }
    const float wn0 = m.a[0].w_norm[i0];
    const float wn1 = m.a[0].w_norm[i1];
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    const bool has_inj = (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr);
    for (int idx = t; idx < T * (LR / 4); idx += TH) {
        const int k = idx / (LR / 4), f = idx - k * (LR / 4);
        const int j0 = 4 * f;
        float yv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float* p = m.part + (size_t) k * 2 * HC * PR + j0 + u;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
            const float x = s / (float) HC;
            yv[u] = x / (1.0f + __expf(-x));
            if (bx == 0) m.a[k].lo[j0 + u] = yv[u];
        }
        quant4(make_float4(yv[0], yv[1], yv[2], yv[3]), &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
    }
    if (bx == 0 && has_inj && t < T * (PR - LR)) {
        const int k = t / (PR - LR), jj = t - k * (PR - LR), j = LR + jj;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        m.a[k].inject_out[jj] = s;
    }
    __syncthreads();
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            const uint2 lqv = *reinterpret_cast<const uint2*>(&loq[k][j >> 2]);
            const float ld = lod[k][j >> 5];
            a0 = fmaf(d8_0[u] * ld, (float) dot8i(w8_0[u], lqv), a0);
            a1 = fmaf(d8_1[u] * ld, (float) dot8i(w8_1[u], lqv), a1);
        }
        a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
        a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
        a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
        a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
        if (q == 0) {
            const FusedGrArgs& ak = m.a[k];
            const float gw = ak.apply ? 2.0f * sigm(ak.inj_prev[c] / (float) HC) : 0.0f;
            float r0 = ak.R[i0], r1 = ak.R[i1];
            if (ak.apply) {
                r0 = fmaf(ak.bo_prev[d0], gw, r0);
                r1 = fmaf(ak.bo_prev[d1], gw, r1);
                ak.R_out[i0] = r0;
                ak.R_out[i1] = r1;
            }
            const float rsc = rs[k][c];
            g[k][c][dd0] = r0 * wn0 * rsc * sigm(a0);
            g[k][c][dd0 + 16] = r1 * wn1 * rsc * sigm(a1);
        }
    }
    __syncthreads();
    const int wave = t >> 5, lane = t & 31;
    if (wave < T) {
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[wave][cc][lane];
        const float xi = s / (float) HC;
        m.a[wave].mixed[bx * UC2 + lane] = xi;
        if (m.a[0].q8_mixed != nullptr) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qv = q8_1_quant(xi, d, amax);
            RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[wave].q8_mixed) + bx;
            y->qs[lane] = qv;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

int rdna_gr_q8_a8_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_GR_RDNA_Q8_MODE");
        if (!v || v[0] == '\0') return 0;   // 0 = lossless W8A32; 3 = W8A8 sdot4
        const int x = std::atoi(v);
        return (x >= 0 && x <= 3) ? x : 0;
    }();
    return mode;
}

bool gr_loads_requested() {
    static const bool req = [] {
        const char* v = std::getenv("STRATA_GR_LOADS");
        return v != nullptr && v[0] == '1';
    }();
    return req;
}

template <int T, bool Q8 = false, bool A8 = false>
__device__ __forceinline__ void up_body(const RdnaGr& m, const int bx) {
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rs[T][HC];
    __shared__ float g[T][HC][UC];
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    uint4 w[LU];
    uint2 w8[LU];
    float d8[LU];
    if constexpr (Q8) {
        const int8_t* qu = reinterpret_cast<const int8_t*>(m.a[0].w_up);
        const float* su = m.a[0].s_up;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            w8[u] = ntload2(w2 + q + 4 * u);
            d8[u] = su[(size_t) i * (LR / 32) + ((q + 4 * u) >> 2)];
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < LU; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    float rv[T], wn = m.a[0].w_norm[i];
#pragma unroll
    for (int k = 0; k < T; ++k) rv[k] = m.a[k].R[i];
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        rs[k][cs] = rsqrtf(s / (float) N + m.a[k].eps);
        if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
    }
    __syncthreads();
    for (int idx = t; idx < T * PR; idx += TH) {
        const int k = idx / PR, j = idx - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            lo[k][j] = x / (1.0f + __expf(-x));
            if (bx == 0) m.a[k].lo[j] = lo[k][j];
        } else if (bx == 0 && m.a[0].w_inject != nullptr) {
            m.a[k].inject_out[j - LR] = s;
        }
    }
    __syncthreads();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        __syncthreads();
    }
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < LU; ++u) {
            const int j = (q + 4 * u) * 8;
            if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else if constexpr (Q8) a = dot8q(w8[u], d8[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        acc[k] = a;
    }
    if (q == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = rv[k];
            if (a.apply) {
                r = fmaf(a.bo_prev[d], 2.0f * sigm(a.inj_prev[c] / (float) HC), r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    __syncthreads();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T>(m, bx * UC);
}

template <int T, bool Q8 = false, bool A8 = false>
__global__ void __launch_bounds__(TH) rdna_gr_up(RdnaGr m) {
    up_body<T, Q8, A8>(m, blockIdx.x);
}

__device__ __forceinline__ bool grid_barrier_bounded(unsigned* bar, unsigned nblocks, uint64_t t0) {
    __shared__ int ok;
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        int done = 1;
        if (atomicAdd(bar, 1u) == nblocks - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            uint32_t iter = 0;
            while (*gen == g) {
                __builtin_amdgcn_s_sleep(1);
                if (rdna3_spin_expired(t0, iter, nullptr, 1u)) {
                    done = 0;
                    break;
                }
            }
        }
        ok = done;
    }
    __syncthreads();
    __threadfence();
    return ok != 0;
}

template <int T>
__global__ void __launch_bounds__(TH) rdna_gr_fused(RdnaGr m) {
    constexpr int NBX = LR / (2 * WV) + 1;
    const uint64_t t0 = (uint64_t) wall_clock64();
    const int b = (int) blockIdx.x;
    down_a8_body<T, 2>(m, b % NBX, b / NBX);
    if (!grid_barrier_bounded(m.bar, gridDim.x, t0)) return;
    if (b < UB) up_body<T, true, true>(m, b);
}

// The fused read is asked for with STRATA_GR_FUSED=1 only (any other value, 0 included, leaves it off and allocates nothing).
bool gr_fused_requested() {
    static const bool req = [] {
        const char* v = std::getenv("STRATA_GR_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    return req;
}

template <int T>
void launch_gr(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si, int dev) {
    if (sb) gpu_stamp(sb, si, st);
    if (m.a[0].q8_down != nullptr && m.a[0].q8_up != nullptr) {
        const int qm = rdna_gr_q8_a8_mode();
        constexpr int kQ8Rw = (LR % (4 * WV) == 0) ? 4 : 2;
        const dim3 gd_q8(LR / (kQ8Rw * WV) + 1, 2 * HC);
        if (qm & 1) rdna_gr_down_q8_raw<T, kQ8Rw, true><<<gd_q8, TH, 0, st>>>(m);
        else        rdna_gr_down_q8_raw<T, kQ8Rw, false><<<gd_q8, TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        if (qm & 2) {
            if constexpr ((N % 32) == 0 && (LR % 32) == 0)
                rdna_gr_up_q8_raw_uc32<T><<<N / 32, TH, 0, st>>>(m);
            else
                rdna_gr_up_q8_raw<T, true><<<UB, TH, 0, st>>>(m);
        } else {
            rdna_gr_up_q8_raw<T, false><<<UB, TH, 0, st>>>(m);
        }
        return;
    }
    if (m.a[0].s_down != nullptr && m.a[0].s_up != nullptr) {
        const bool fused_req = gr_fused_requested();
        constexpr int kFusedBlocks = (LR / (2 * WV) + 1) * 2 * HC;  // 136 on q4_lite, 168 on Flash-Next
        if (fused_req && m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64) {
            if (g_gr_can_fuse[dev] == 0) {
                int cus = 0, per = 0;
                cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev);
                (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rdna_gr_fused<8>, TH, 0);
#if defined(_WIN32)
                constexpr bool kWin = true;
#else
                constexpr bool kWin = false;
#endif
                const PersistentGridPlan plan = compute_safe_persistent_grid(cus, per > 0 ? per : 1, kFusedBlocks, kWin);
                g_gr_can_fuse[dev] = plan.can_fuse_fixed ? 2 : 1;
            }
            if (g_gr_can_fuse[dev] == 2) {
                rdna_gr_fused<T><<<kFusedBlocks, TH, 0, st>>>(m);
                return;
            }
        }
        rdna_gr_down_a8<T, 2><<<dim3(LR / (2 * WV) + 1, 2 * HC), TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        rdna_gr_up<T, true, true><<<UB, TH, 0, st>>>(m);
        return;
    }
    if (gr_loads_requested())
        rdna_gr_down<T, 2, true><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
    else
        rdna_gr_down<T, 2, false><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
    if (sb) gpu_stamp(sb, si + 1, st);
    rdna_gr_up<T><<<UB, TH, 0, st>>>(m);
}

}  // namespace

bool rdna_gr_q8_no_cnt() {
    return kRdnaGrShapeOk && (N % 32) == 0 && (LR % 32) == 0 && (rdna_gr_q8_a8_mode() & 2) != 0;
}

bool rdna_gr_enabled() {
    if constexpr (!kRdnaGrShapeOk) return false;
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_GR_RDNA")) return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC")) return f[0] == '1' ? 2 : 0;
        return 0;
    }();
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return env == 1;
    if (g_gr_off[dev]) return false;
    if (env == 1) return true;
    static int arch_ok[64] = {};
    if (arch_ok[dev] == 0) {
        cudaDeviceProp p{};
        arch_ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return arch_ok[dev] == 2;
}

// Once per card, from the verifier's init (fused_gr_check), outside any stream capture: the fused read's grid barrier word.
void rdna_gr_init() {
    if (!gr_fused_requested()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_gr_bar[dev] != nullptr) return;
    unsigned* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64) == cudaSuccess) {
        if (cudaMemset(bar, 0, 64) == cudaSuccess) g_gr_bar[dev] = bar;
        else cudaFree(bar);
    }
}

// fused_gr_check found the rdna read disagreeing with the plain read on this card: the default read runs instead.
void rdna_gr_mark_bad(int dev) {
    if (dev >= 0 && dev < 64) g_gr_off[dev] = 1;
}

void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si) {
    RdnaGr m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        // #6730 / #6760: the barrier word is made by rdna_gr_init() before any graph capture; a cudaMalloc here (the first call
        // is the verifier's capture of its 1-token window) invalidated the capture and the engine exited. No word: the two-kernel read runs.
        m.bar = g_gr_bar[dev];
    }
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_gr<1>(m, st, sb, si, dev); break;
        case 2: launch_gr<2>(m, st, sb, si, dev); break;
        case 3: launch_gr<3>(m, st, sb, si, dev); break;
        case 4: launch_gr<4>(m, st, sb, si, dev); break;
        case 5: launch_gr<5>(m, st, sb, si, dev); break;
        case 6: launch_gr<6>(m, st, sb, si, dev); break;
        case 7: launch_gr<7>(m, st, sb, si, dev); break;
        default: launch_gr<8>(m, st, sb, si, dev); break;
    }
}

#else

bool rdna_gr_q8_no_cnt() { return false; }
bool rdna_gr_enabled() { return false; }
void rdna_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) {}
void rdna_gr_init() {}
void rdna_gr_mark_bad(int) {}

#endif

}  // namespace strata::kernels
