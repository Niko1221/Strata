// Cleanroom Pascal sm_61 (GTX 1080 Ti / Tesla P40 / GP102-GP106) Decode & MLA Kernel Suite:
//   1) 4x4 __dp4a Multi-Row Decode MMVQ (kR = 4 rows/warp, NC = 1..4 columns) with split-16 SMEM
//      IQ codebook staging (`sGrid`) and Activation-First streaming (0 B register spills).
//   2) Head-Grouped G = 8 Shared-KV Split-K MLA Attention with hardware __dp4a Q8_0/Q4_0 KV scoring,
//      8x global KV bandwidth reuse, and full CUDA-Graph per-query `d_n_kv_q` support.
//
// See strata/hy4flash_gguf/pascal_sm61_decode_mla.hpp for the API contract.
#include "strata/hy4flash_gguf/pascal_sm61_decode_mla.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "act_quant.cuh"
#include "iq_smem_codebooks.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {

namespace {

namespace iqtab_dec61 {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_dec61

constexpr int kMaxDevices = 32;
constexpr int kMlaThreads = 256;
constexpr int kMlaR = 512;
constexpr int kMlaP = 64;
constexpr int kMlaG = 8;
constexpr int kMlaMaxSplit = 256;

std::atomic<std::uint64_t> g_mmvq_launches{0};
std::atomic<std::uint64_t> g_mmvq_pair_launches{0};
std::atomic<std::uint64_t> g_mmvq_grouped_launches{0};
std::atomic<std::uint64_t> g_mla_partial_launches{0};
std::atomic<std::uint64_t> g_mla_merge_launches{0};

// ---------------------------------------------------------------------------------------------------------------
// Device helpers

__device__ __forceinline__ int d61_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ float d61_i2f(int v) {
    return __uint_as_float(0x4B400000u + static_cast<std::uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ float d61_wsum(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float d61_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float d61_neg_inf() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

__device__ __forceinline__ unsigned d61_ld_u8(const char* p) {
    return __ldg(reinterpret_cast<const unsigned char*>(p));
}
__device__ __forceinline__ unsigned d61_ld_u16(const char* p) {
    return __ldg(reinterpret_cast<const unsigned short*>(p));
}
__device__ __forceinline__ unsigned d61_ld_u32(const char* p) {
    return __ldg(reinterpret_cast<const unsigned*>(p));
}
__device__ __forceinline__ unsigned d61_ld_u32_h(const char* p) {
    return d61_ld_u16(p) | (d61_ld_u16(p + 2) << 16);
}
__device__ __forceinline__ float d61_ld_f32(const char* p) {
    return __ldg(reinterpret_cast<const float*>(p));
}
__device__ __forceinline__ int4 d61_ld_i32x4(const char* p) {
    return __ldg(reinterpret_cast<const int4*>(p));
}
__device__ __forceinline__ float d61_h2f(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

constexpr __host__ __device__ int d61_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

constexpr __host__ __device__ int d61_block_elems(int type) {
    return (type == kTypeQ8_0) ? 32 : 256;
}

// ===============================================================================================================
// PART 1: sm_61 4x4 __dp4a Multi-Row Decode MMVQ (kR = 4, NC = 1..4) with SMEM Split-16 Codebooks
// ===============================================================================================================

struct Sm61SingleRowAddr {
    const char* w0;
    std::size_t stride;
    int max_r;
    __device__ __forceinline__ const char* row(int s) const {
        return w0 + static_cast<std::size_t>(min(s, max_r)) * stride;
    }
};

template <int R>
struct Sm61PairRowAddr {
    const char* g0;
    const char* u0;
    std::size_t stride;
    int max_r;
    __device__ __forceinline__ const char* row(int s) const {
        if (s < R) return g0 + static_cast<std::size_t>(min(s, max_r)) * stride;
        return u0 + static_cast<std::size_t>(min(s - R, max_r)) * stride;
    }
};

template <int T>
__device__ __forceinline__ void d61_stage_grid(std::uint32_t* s_buf, int tid, int nt) {
    stage_iq_codebook<T>(s_buf, tid, nt,
                         iqtab_dec61::iq2xxs_grid, iqtab_dec61::iq2xs_grid, iqtab_dec61::iq2s_grid,
                         iqtab_dec61::iq3xxs_grid, iqtab_dec61::iq3s_grid);
}

// Activation-first row dot-products matching decode_mv.cu lane reduction contract (0-ULP bit-exact across R=1,2,4 & NC=1..4)
template <int TYPE, int NC, int S, class RowAddr>
__device__ __forceinline__ void d61_row_dot(const RowAddr& wa, int nb, const char* xb, std::size_t cs,
                                            int n_in, std::size_t dsz, int lane,
                                            const std::uint32_t* __restrict__ s_grid,
                                            float (&acc)[S][NC]) {
    if constexpr (TYPE == kTypeQ8_0) {
        const int part = lane & 1;
        const int bl = lane >> 1;
#pragma unroll 1
        for (int b0 = 0; b0 < nb; b0 += 16) {
            const int b = b0 + bl;
            if (b < nb) {
                int4 xa[NC];
                float da[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const char* xc = xb + static_cast<std::size_t>(c) * cs;
                    xa[c] = d61_ld_i32x4(xc + 32u * static_cast<std::size_t>(b) + static_cast<std::size_t>(16 * part));
                    da[c] = d61_ld_f32(xc + static_cast<std::size_t>(n_in) + 4u * static_cast<std::size_t>(b));
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const char* wp = wa.row(s) + static_cast<std::size_t>(b) * 34u;
                    const float dw = d61_h2f(d61_ld_u16(wp));
                    const char* qp = wp + 2 + 16 * part;
                    const int w0 = static_cast<int>(d61_ld_u32_h(qp));
                    const int w1 = static_cast<int>(d61_ld_u32_h(qp + 4));
                    const int w2 = static_cast<int>(d61_ld_u32_h(qp + 8));
                    const int w3 = static_cast<int>(d61_ld_u32_h(qp + 12));
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int sum = d61_dp4a(w0, xa[c].x, 0);
                        sum = d61_dp4a(w1, xa[c].y, sum);
                        sum = d61_dp4a(w2, xa[c].z, sum);
                        sum = d61_dp4a(w3, xa[c].w, sum);
                        acc[s][c] = __fmaf_rn(d61_i2f(sum), __fmul_rn(dw, da[c]), acc[s][c]);
                    }
                }
            }
        }
    } else if constexpr (TYPE == kTypeIQ2_XXS) {
        const int ib32 = lane & 7;
        const int sb_off = lane >> 3;
#pragma unroll 1
        for (int sb = sb_off; sb < nb; sb += 4) {
            const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib32);
            const std::size_t q_off = blk_i * 32u;
            const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;
            int4 xa0[NC], xa1[NC];
            float da[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const char* xc = xb + static_cast<std::size_t>(c) * cs;
                xa0[c] = d61_ld_i32x4(xc + q_off);
                xa1[c] = d61_ld_i32x4(xc + q_off + 16u);
                da[c] = d61_ld_f32(xc + d_off);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wa.row(s) + static_cast<std::size_t>(sb) * 66u;
                const unsigned d_bits = d61_ld_u16(blk);
                const std::uint32_t a0 = d61_ld_u32_h(blk + 2 + 8 * ib32);
                const std::uint32_t a1 = d61_ld_u32_h(blk + 6 + 8 * ib32);
                const float db = __fmul_rn(__fmul_rn(d61_h2f(d_bits), __fadd_rn(0.5f, static_cast<float>(a1 >> 28))), 0.25f);
                int w0, w1, w2, w3, w4, w5, w6, w7;
                iq2xxs_smem_decode8(s_grid, a0 & 0xFFu, a1 & 127u, w0, w1);
                iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 0xFFu, (a1 >> 7) & 127u, w2, w3);
                iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 0xFFu, (a1 >> 14) & 127u, w4, w5);
                iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, w6, w7);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int isum = d61_dp4a(w0, xa0[c].x, 0);
                    isum = d61_dp4a(w1, xa0[c].y, isum);
                    isum = d61_dp4a(w2, xa0[c].z, isum);
                    isum = d61_dp4a(w3, xa0[c].w, isum);
                    isum = d61_dp4a(w4, xa1[c].x, isum);
                    isum = d61_dp4a(w5, xa1[c].y, isum);
                    isum = d61_dp4a(w6, xa1[c].z, isum);
                    isum = d61_dp4a(w7, xa1[c].w, isum);
                    acc[s][c] = __fmaf_rn(d61_i2f(isum), __fmul_rn(db, da[c]), acc[s][c]);
                }
            }
        }
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const int ib32 = lane & 7;
        const int sb_off = lane >> 3;
#pragma unroll 1
        for (int sb = sb_off; sb < nb; sb += 4) {
            const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib32);
            const std::size_t q_off = blk_i * 32u;
            const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;
            int4 xa0[NC], xa1[NC];
            float da[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const char* xc = xb + static_cast<std::size_t>(c) * cs;
                xa0[c] = d61_ld_i32x4(xc + q_off);
                xa1[c] = d61_ld_i32x4(xc + q_off + 16u);
                da[c] = d61_ld_f32(xc + d_off);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wa.row(s) + static_cast<std::size_t>(sb) * 82u;
                const float d = d61_h2f(d61_ld_u16(blk));
                const std::uint32_t qv = d61_ld_u32_h(blk + 2 + 4 * ib32);
                const std::uint32_t sv = d61_ld_u32_h(blk + 34 + 4 * ib32);
                const std::uint32_t qhb = d61_ld_u8(blk + 66 + ib32);
                const unsigned sc_b = d61_ld_u8(blk + 74 + ib32);
                const float db0 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b & 0x0Fu))), 0.25f);
                const float db1 = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(sc_b >> 4))), 0.25f);
                int w0, w1, w2, w3, w4, w5, w6, w7;
                iq2s_smem_decode8(s_grid, (qv & 0xFFu) | ((qhb << 8) & 0x300u), sv & 0xFFu, w0, w1);
                iq2s_smem_decode8(s_grid, ((qv >> 8) & 0xFFu) | ((qhb << 6) & 0x300u), (sv >> 8) & 0xFFu, w2, w3);
                iq2s_smem_decode8(s_grid, ((qv >> 16) & 0xFFu) | ((qhb << 4) & 0x300u), (sv >> 16) & 0xFFu, w4, w5);
                iq2s_smem_decode8(s_grid, (qv >> 24) | ((qhb << 2) & 0x300u), sv >> 24, w6, w7);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int isum0 = d61_dp4a(w0, xa0[c].x, 0);
                    isum0 = d61_dp4a(w1, xa0[c].y, isum0);
                    isum0 = d61_dp4a(w2, xa0[c].z, isum0);
                    isum0 = d61_dp4a(w3, xa0[c].w, isum0);
                    int isum1 = d61_dp4a(w4, xa1[c].x, 0);
                    isum1 = d61_dp4a(w5, xa1[c].y, isum1);
                    isum1 = d61_dp4a(w6, xa1[c].z, isum1);
                    isum1 = d61_dp4a(w7, xa1[c].w, isum1);
                    acc[s][c] = __fmaf_rn(d61_i2f(isum0), __fmul_rn(db0, da[c]), acc[s][c]);
                    acc[s][c] = __fmaf_rn(d61_i2f(isum1), __fmul_rn(db1, da[c]), acc[s][c]);
                }
            }
        }
    } else if constexpr (TYPE == kTypeQ2_K) {
        const int ib = lane & 7;
        const int sb_off = lane >> 3;
        const int n128 = ib >> 2, sub = ib & 3;
        const unsigned sh = static_cast<unsigned>(2 * sub);
#pragma unroll 1
        for (int sb = sb_off; sb < nb; sb += 4) {
            const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib);
            const std::size_t q_off = blk_i * 32u;
            const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;
            int4 xa0[NC], xa1[NC];
            float da[NC];
            int qsum0[NC], qsum1[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const char* xc = xb + static_cast<std::size_t>(c) * cs;
                xa0[c] = d61_ld_i32x4(xc + q_off);
                xa1[c] = d61_ld_i32x4(xc + q_off + 16u);
                da[c] = d61_ld_f32(xc + d_off);
                int qs0 = d61_dp4a(0x01010101, xa0[c].x, 0);
                qs0 = d61_dp4a(0x01010101, xa0[c].y, qs0);
                qs0 = d61_dp4a(0x01010101, xa0[c].z, qs0);
                qsum0[c] = d61_dp4a(0x01010101, xa0[c].w, qs0);
                int qs1 = d61_dp4a(0x01010101, xa1[c].x, 0);
                qs1 = d61_dp4a(0x01010101, xa1[c].y, qs1);
                qs1 = d61_dp4a(0x01010101, xa1[c].z, qs1);
                qsum1[c] = d61_dp4a(0x01010101, xa1[c].w, qs1);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* blk = wa.row(s) + static_cast<std::size_t>(sb) * 84u;
                const unsigned sc16 = d61_ld_u16(blk + 2 * ib);
                const int sc0 = static_cast<int>(sc16 & 0x0Fu);
                const int m0  = static_cast<int>((sc16 >> 4) & 0x0Fu);
                const int sc1 = static_cast<int>((sc16 >> 8) & 0x0Fu);
                const int m1  = static_cast<int>(sc16 >> 12);
                const unsigned dm = d61_ld_u32_h(blk + 80);
                const float d = d61_h2f(dm);
                const float dmin = d61_h2f(dm >> 16);
                const char* q = blk + 16 + 32 * n128;
                const int w00 = static_cast<int>((d61_ld_u32_h(q) >> sh) & 0x03030303u);
                const int w01 = static_cast<int>((d61_ld_u32_h(q + 4) >> sh) & 0x03030303u);
                const int w02 = static_cast<int>((d61_ld_u32_h(q + 8) >> sh) & 0x03030303u);
                const int w03 = static_cast<int>((d61_ld_u32_h(q + 12) >> sh) & 0x03030303u);
                const int w10 = static_cast<int>((d61_ld_u32_h(q + 16) >> sh) & 0x03030303u);
                const int w11 = static_cast<int>((d61_ld_u32_h(q + 20) >> sh) & 0x03030303u);
                const int w12 = static_cast<int>((d61_ld_u32_h(q + 24) >> sh) & 0x03030303u);
                const int w13 = static_cast<int>((d61_ld_u32_h(q + 28) >> sh) & 0x03030303u);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int s0 = d61_dp4a(w00, xa0[c].x, 0);
                    s0 = d61_dp4a(w01, xa0[c].y, s0);
                    s0 = d61_dp4a(w02, xa0[c].z, s0);
                    s0 = d61_dp4a(w03, xa0[c].w, s0);
                    int s1 = d61_dp4a(w10, xa1[c].x, 0);
                    s1 = d61_dp4a(w11, xa1[c].y, s1);
                    s1 = d61_dp4a(w12, xa1[c].z, s1);
                    s1 = d61_dp4a(w13, xa1[c].w, s1);
                    acc[s][c] = __fmaf_rn(d61_i2f(s0 * sc0 + s1 * sc1), __fmul_rn(d, da[c]), acc[s][c]);
                    acc[s][c] = __fmaf_rn(-d61_i2f(qsum0[c] * m0 + qsum1[c] * m1), __fmul_rn(dmin, da[c]), acc[s][c]);
                }
            }
        }
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int ib = lane & 7;
        const int sb_off = lane >> 3;
        const int n128 = ib >> 2, sub = ib & 3;
        const unsigned qsh = static_cast<unsigned>(2 * sub);
        const unsigned hbit = static_cast<unsigned>(ib);
        const int sc_lo_off = (ib < 4) ? (96 + 2 * ib) : (96 + 2 * (ib - 4));
        const int sc_hi_off = 104 + 2 * (ib & 1);
        const unsigned hish = static_cast<unsigned>(2 * (ib >> 1));
#pragma unroll 1
        for (int sb = sb_off; sb < nb; sb += 4) {
            const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib);
            const std::size_t q_off = blk_i * 32u;
            const std::size_t d_off = static_cast<std::size_t>(n_in) + blk_i * 4u;
            int4 xa0[NC], xa1[NC];
            float da[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const char* xc = xb + static_cast<std::size_t>(c) * cs;
                xa0[c] = d61_ld_i32x4(xc + q_off);
                xa1[c] = d61_ld_i32x4(xc + q_off + 16u);
                da[c] = d61_ld_f32(xc + d_off);
            }
#pragma unroll 1
            for (int s = 0; s < S; ++s) {
                const char* blk = wa.row(s) + static_cast<std::size_t>(sb) * 110u;
                const unsigned lo16 = d61_ld_u16(blk + sc_lo_off);
                const unsigned hi16 = d61_ld_u16(blk + sc_hi_off);
                const unsigned lo0 = (ib < 4) ? (lo16 & 0x0Fu) : ((lo16 >> 4) & 0x0Fu);
                const unsigned lo1 = (ib < 4) ? ((lo16 >> 8) & 0x0Fu) : (lo16 >> 12);
                const unsigned hi0 = (hi16 >> hish) & 3u;
                const unsigned hi1 = ((hi16 >> 8) >> hish) & 3u;
                const int sc0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
                const int sc1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
                const float d_all = d61_h2f(d61_ld_u16(blk + 108));
                const char* q = blk + 32 + 32 * n128;
                const int w00 = static_cast<int>(((d61_ld_u32_h(q) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk) >> hbit) & 0x01010101u) * 0xFCu));
                const int w01 = static_cast<int>(((d61_ld_u32_h(q + 4) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 4) >> hbit) & 0x01010101u) * 0xFCu));
                const int w02 = static_cast<int>(((d61_ld_u32_h(q + 8) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 8) >> hbit) & 0x01010101u) * 0xFCu));
                const int w03 = static_cast<int>(((d61_ld_u32_h(q + 12) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 12) >> hbit) & 0x01010101u) * 0xFCu));
                int s0_c[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int s0 = d61_dp4a(w00, xa0[c].x, 0);
                    s0 = d61_dp4a(w01, xa0[c].y, s0);
                    s0 = d61_dp4a(w02, xa0[c].z, s0);
                    s0_c[c] = d61_dp4a(w03, xa0[c].w, s0);
                }
                const int w10 = static_cast<int>(((d61_ld_u32_h(q + 16) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 16) >> hbit) & 0x01010101u) * 0xFCu));
                const int w11 = static_cast<int>(((d61_ld_u32_h(q + 20) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 20) >> hbit) & 0x01010101u) * 0xFCu));
                const int w12 = static_cast<int>(((d61_ld_u32_h(q + 24) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 24) >> hbit) & 0x01010101u) * 0xFCu));
                const int w13 = static_cast<int>(((d61_ld_u32_h(q + 28) >> qsh) & 0x03030303u) | (((~d61_ld_u32_h(blk + 28) >> hbit) & 0x01010101u) * 0xFCu));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int s1 = d61_dp4a(w10, xa1[c].x, 0);
                    s1 = d61_dp4a(w11, xa1[c].y, s1);
                    s1 = d61_dp4a(w12, xa1[c].z, s1);
                    s1 = d61_dp4a(w13, xa1[c].w, s1);
                    acc[s][c] = __fmaf_rn(d61_i2f(s0_c[c] * sc0 + s1 * sc1), __fmul_rn(d_all, da[c]), acc[s][c]);
                }
            }
        }
    } else if constexpr (TYPE == kTypeQ4_K) {
        const int sbl = lane >> 3;
        const int hf = (lane >> 2) & 1;
        const int g = lane & 3;
        const unsigned sh = static_cast<unsigned>((g & 1) * 16);
        const bool hi = g >= 2;
#pragma unroll 1
        for (int sb0 = 0; sb0 < nb; sb0 += 4) {
            const int sb = sb0 + sbl;
            if (sb < nb) {
                const std::size_t blk = 8u * static_cast<std::size_t>(sb) + static_cast<std::size_t>(2 * g);
                int4 qa[NC], qb[NC];
                float2 ds[NC], ss[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const char* xc = xb + static_cast<std::size_t>(c) * cs;
                    qa[c] = d61_ld_i32x4(xc + 32u * blk + static_cast<std::size_t>(16 * hf));
                    qb[c] = d61_ld_i32x4(xc + 32u * blk + 32u + static_cast<std::size_t>(16 * hf));
                    ds[c] = __ldg(reinterpret_cast<const float2*>(xc + n_in + 4u * blk));
                    ss[c] = __ldg(reinterpret_cast<const float2*>(xc + n_in + dsz + 4u * blk));
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const char* p = wa.row(s) + static_cast<std::size_t>(sb) * 144u;
                    const unsigned dd = d61_ld_u32(p);
                    const unsigned w0 = d61_ld_u32(p + 4), w1 = d61_ld_u32(p + 8), w2 = d61_ld_u32(p + 12);
                    const unsigned a0 = w0 >> sh, a1 = w1 >> sh, a2 = w2 >> sh;
                    const float d = d61_h2f(dd), dmin = d61_h2f(dd >> 16);
                    const unsigned scp = hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
                    const unsigned mnp = hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
                    const float dsc0 = __fmul_rn(d, static_cast<float>(scp & 0xffu));
                    const float dsc1 = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
                    const float mm0 = (hf == 0) ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
                    const float mm1 = (hf == 0) ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
                    const char* q = p + 16 + 32 * g + 16 * hf;
                    const unsigned q0 = d61_ld_u32(q), q1 = d61_ld_u32(q + 4), q2 = d61_ld_u32(q + 8), q3 = d61_ld_u32(q + 12);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        int i0 = d61_dp4a(static_cast<int>(q0 & 0x0f0f0f0fu), qa[c].x, 0);
                        i0 = d61_dp4a(static_cast<int>(q1 & 0x0f0f0f0fu), qa[c].y, i0);
                        i0 = d61_dp4a(static_cast<int>(q2 & 0x0f0f0f0fu), qa[c].z, i0);
                        i0 = d61_dp4a(static_cast<int>(q3 & 0x0f0f0f0fu), qa[c].w, i0);
                        int i1 = d61_dp4a(static_cast<int>((q0 >> 4) & 0x0f0f0f0fu), qb[c].x, 0);
                        i1 = d61_dp4a(static_cast<int>((q1 >> 4) & 0x0f0f0f0fu), qb[c].y, i1);
                        i1 = d61_dp4a(static_cast<int>((q2 >> 4) & 0x0f0f0f0fu), qb[c].z, i1);
                        i1 = d61_dp4a(static_cast<int>((q3 >> 4) & 0x0f0f0f0fu), qb[c].w, i1);
                        float a = acc[s][c];
                        a = __fmaf_rn(d61_i2f(i0), __fmul_rn(dsc0, ds[c].x), a);
                        a = __fmaf_rn(-mm0, ss[c].x, a);
                        a = __fmaf_rn(d61_i2f(i1), __fmul_rn(dsc1, ds[c].y), a);
                        a = __fmaf_rn(-mm1, ss[c].y, a);
                        acc[s][c] = a;
                    }
                }
            }
        }
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int h = lane >> 4;
        const int n = (lane >> 3) & 1;
        const int u = lane & 7;
        const int sub16 = u >> 2;
#pragma unroll 1
        for (int sb0 = 0; sb0 < nb; sb0 += 2) {
            const int sb = sb0 + h;
            if (sb < nb) {
                const std::size_t b0 = 8u * static_cast<std::size_t>(sb) + static_cast<std::size_t>(4 * n);
                int a0[NC], a1[NC], a2[NC], a3[NC];
                float4 ds[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const char* xc = xb + static_cast<std::size_t>(c) * cs;
                    a0[c] = static_cast<int>(d61_ld_u32(xc + 32u * b0 + static_cast<std::size_t>(4 * u)));
                    a1[c] = static_cast<int>(d61_ld_u32(xc + 32u * (b0 + 1u) + static_cast<std::size_t>(4 * u)));
                    a2[c] = static_cast<int>(d61_ld_u32(xc + 32u * (b0 + 2u) + static_cast<std::size_t>(4 * u)));
                    a3[c] = static_cast<int>(d61_ld_u32(xc + 32u * (b0 + 3u) + static_cast<std::size_t>(4 * u)));
                    ds[c] = __ldg(reinterpret_cast<const float4*>(xc + n_in + 4u * b0));
                }
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const char* p = wa.row(s) + static_cast<std::size_t>(sb) * 210u;
                    const float d = d61_h2f(d61_ld_u16(p + 208));
                    const unsigned ql0 = d61_ld_u32_h(p + 64 * n + 4 * u);
                    const unsigned ql1 = d61_ld_u32_h(p + 64 * n + 32 + 4 * u);
                    const unsigned qh = d61_ld_u32_h(p + 128 + 32 * n + 4 * u);
                    const auto bias32 = [](unsigned x) -> int {
                        const unsigned mk = (~x) & 0x20202020u;
                        return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
                    };
                    const int w0 = bias32((ql0 & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
                    const int w1 = bias32((ql1 & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
                    const int w2 = bias32(((ql0 >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
                    const int w3 = bias32(((ql1 >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
                    const char* sc = p + 192 + 8 * n + sub16;
                    const float d0 = __fmul_rn(d, static_cast<float>(static_cast<signed char>(d61_ld_u8(sc))));
                    const float d1 = __fmul_rn(d, static_cast<float>(static_cast<signed char>(d61_ld_u8(sc + 2))));
                    const float d2 = __fmul_rn(d, static_cast<float>(static_cast<signed char>(d61_ld_u8(sc + 4))));
                    const float d3 = __fmul_rn(d, static_cast<float>(static_cast<signed char>(d61_ld_u8(sc + 6))));
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        float a = acc[s][c];
                        a = __fmaf_rn(d61_i2f(d61_dp4a(w0, a0[c], 0)), __fmul_rn(d0, ds[c].x), a);
                        a = __fmaf_rn(d61_i2f(d61_dp4a(w1, a1[c], 0)), __fmul_rn(d1, ds[c].y), a);
                        a = __fmaf_rn(d61_i2f(d61_dp4a(w2, a2[c], 0)), __fmul_rn(d2, ds[c].z), a);
                        a = __fmaf_rn(d61_i2f(d61_dp4a(w3, a3[c], 0)), __fmul_rn(d3, ds[c].w), a);
                        acc[s][c] = a;
                    }
                }
            }
        }
    }
}

template <int TYPE, int R, int NC>
__global__ void __launch_bounds__(128)
k_sm61_mmvq(const char* __restrict__ weights, std::size_t w_stride_bytes,
            const char* __restrict__ x_dec, std::size_t x_stride_bytes,
            float* __restrict__ y, int n_in, int n_out, int n_group,
            const std::int32_t* __restrict__ w_index) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) weights; (void) w_stride_bytes; (void) x_dec; (void) x_stride_bytes;
    (void) y; (void) n_in; (void) n_out; (void) n_group; (void) w_index;
    return;
#else
    __shared__ __align__(16) std::uint32_t s_grid[IqSmemLayout<TYPE>::kWords];
    static_assert(sizeof(s_grid) <= 48 * 1024, "SMEM codebook exceeds 48 KiB");

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grp = static_cast<int>(blockIdx.y);
    if (grp >= n_group) return;

    const int wi = (w_index != nullptr) ? __ldg(w_index + grp) : grp;
    if (wi < 0) return;

    d61_stage_grid<TYPE>(s_grid, tid, 128);

    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wid) * R;
    if (row0 >= n_out) return;

    const int nb = n_in / d61_block_elems(TYPE);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * static_cast<std::size_t>(d61_block_bytes(TYPE));
    const std::size_t dsz = row_dsz(n_in);
    const std::size_t cs = static_cast<std::size_t>(n_in) + 2u * dsz;

    const char* wbase = weights + static_cast<std::size_t>(wi) * w_stride_bytes + static_cast<std::size_t>(row0) * row_bytes;
    const char* xb = x_dec + static_cast<std::size_t>(grp) * x_stride_bytes;
    const int max_r = min(R - 1, n_out - 1 - row0);
    Sm61SingleRowAddr wa{wbase, row_bytes, max_r};

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    d61_row_dot<TYPE, NC, R>(wa, nb, xb, cs, n_in, dsz, lane, s_grid, acc);

    float* yg = y + static_cast<std::size_t>(grp) * static_cast<std::size_t>(NC) * static_cast<std::size_t>(n_out);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = row0 + r;
        if (gr < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float sum = d61_wsum(acc[r][c]);
                if (lane == 0) yg[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out) + gr] = sum;
            }
        }
    }
#endif
}

template <int TYPE, int NC>
__global__ void __launch_bounds__(128)
k_sm61_mmvq_pair(const char* __restrict__ w_gate, const char* __restrict__ w_up,
                 const char* __restrict__ x_dec, float* __restrict__ y_gate, float* __restrict__ y_up,
                 int n_in, int n_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) w_gate; (void) w_up; (void) x_dec; (void) y_gate; (void) y_up; (void) n_in; (void) n_out;
    return;
#else
    constexpr int R = 2;
    constexpr int S = 4;
    __shared__ __align__(16) std::uint32_t s_grid[IqSmemLayout<TYPE>::kWords];
    static_assert(sizeof(s_grid) <= 48 * 1024, "SMEM codebook exceeds 48 KiB");

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    d61_stage_grid<TYPE>(s_grid, tid, 128);

    const int row0 = (static_cast<int>(blockIdx.x) * 4 + wid) * R;
    if (row0 >= n_out) return;

    const int nb = n_in / d61_block_elems(TYPE);
    const std::size_t row_bytes = static_cast<std::size_t>(nb) * static_cast<std::size_t>(d61_block_bytes(TYPE));
    const std::size_t dsz = row_dsz(n_in);
    const std::size_t cs = static_cast<std::size_t>(n_in) + 2u * dsz;
    const int max_r = min(R - 1, n_out - 1 - row0);
    Sm61PairRowAddr<R> wa{
        w_gate + static_cast<std::size_t>(row0) * row_bytes,
        w_up + static_cast<std::size_t>(row0) * row_bytes,
        row_bytes,
        max_r};

    float acc[S][NC];
#pragma unroll
    for (int s = 0; s < S; ++s)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[s][c] = 0.0f;

    d61_row_dot<TYPE, NC, S>(wa, nb, x_dec, cs, n_in, dsz, lane, s_grid, acc);

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = row0 + r;
        if (gr < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float sg = d61_wsum(acc[r][c]);
                const float su = d61_wsum(acc[R + r][c]);
                if (lane == 0) {
                    y_gate[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out) + gr] = sg;
                    y_up[static_cast<std::size_t>(c) * static_cast<std::size_t>(n_out) + gr] = su;
                }
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256)
k_sm61_quant_dec_act(const float* __restrict__ x, char* __restrict__ out, int n_in, int nb, int ncols,
                     std::size_t row_sz, std::size_t dsz) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(ncols) * nb;
    if (i >= total) return;
    const long long c = i / nb;
    const int b = static_cast<int>(i - c * nb);
    float v[32];
    load32<false>(x + c * n_in + 32 * b, v);
    store_dec_block(out, i, nb, n_in, row_sz, dsz, v);
}

// ===============================================================================================================
// PART 2: sm_61 Head-Grouped G = 8 Shared-KV Split-K MLA Attention (CUDA-Graph Per-Query d_n_kv_q!)
// ===============================================================================================================

struct Sm61MlaDevArgs {
    const float* q_abs;
    const float* q_rope;
    std::int64_t qa_tok, qa_head;
    std::int64_t qr_tok, qr_head;
    const void* kv_cmpr;
    const void* k_pe;
    const std::int32_t* d_n_kv;
    const std::int32_t* d_n_kv_q;
    const std::int32_t* q_pos;
    const std::int32_t* kv_pos;
    const std::int32_t* sel_slots;
    const std::uint32_t* sel_mask;
    const float* sinks;
    float* part;
    float* pmd;
    float* latent_out;
    int n_head, n_tok, n_kv, n_kv_max, n_split;
    int causal_window, n_sel, mask_words, direct;
    float kq_scale;
};

__device__ __forceinline__ int mla61_live_n_kv(const Sm61MlaDevArgs& a, int t) {
    if (a.d_n_kv_q != nullptr) return min(__ldg(a.d_n_kv_q + t), a.n_kv_max);
    if (a.d_n_kv != nullptr) return min(__ldg(a.d_n_kv), a.n_kv_max);
    return min(a.n_kv, a.n_kv_max);
}

__device__ __forceinline__ int mla61_resolve_slot(const Sm61MlaDevArgs& a, int t, int nkv, int qpos,
                                                  int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel_slots != nullptr) {
        slot = __ldg(a.sel_slots + static_cast<std::int64_t>(t) * a.n_sel + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask != nullptr) {
        const std::uint32_t w = __ldg(a.sel_mask + static_cast<std::int64_t>(t) * a.mask_words + (slot >> 5));
        if (((w >> (slot & 31)) & 1u) == 0u) return -1;
    }
    if (a.kv_pos != nullptr) {
        const int kp = __ldg(a.kv_pos + slot);
        if (kp > qpos) return -1;
        if (a.causal_window > 0 && (qpos - kp) >= a.causal_window) return -1;
    } else if (a.q_pos != nullptr) {
        if (slot > qpos) return -1;
        if (a.causal_window > 0 && (qpos - slot) >= a.causal_window) return -1;
    }
    return slot;
}

__device__ __forceinline__ float mla61_final_mult(float m, float l, const float* sinks, int h) {
    if (sinks != nullptr) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == d61_neg_inf()) ? 0.0f : __expf(m - m2);
        const float den = l * f + __expf(sk - m2);
        return (den > 0.0f) ? (f / den) : 0.0f;
    }
    return (l > 0.0f) ? (1.0f / l) : 0.0f;
}

// Path A (Q8_0 & Q4_0): Fused Load+__dp4a Q.K + shared-KV SMEM P.V (3 barriers/tile, <= 16.5 KiB SMEM!)
template <int FMT>
struct SmemMlaDp4a {
    static constexpr int RT = 16;
    std::int8_t sq_q8[kMlaG][kMlaR];       // 4,096 B
    float sq_d[kMlaG][kMlaR / 32];         // 512 B
    float sq_pe[kMlaG][kMlaP];             // 2,048 B
    std::uint8_t sk_raw[RT][(FMT == kSm61MlaQ8_0) ? 512 : 256];  // 8,192 B (Q8_0) or 4,096 B (Q4_0)
    float sk_sc[RT][16];                   // 1,024 B
    float sc[kMlaG][RT];                   // 512 B
    alignas(16) float pr[RT][kMlaG];       // 512 B (16B-aligned for float4 broadcast loads!)
    float m_run[kMlaG];
    float l_run[kMlaG];
    float corr[kMlaG];
};

template <int FMT>
__global__ void __launch_bounds__(kMlaThreads)
k_sm61_mla_g8_dp4a(const Sm61MlaDevArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) a;
    return;
#else
    static_assert(FMT == kSm61MlaQ8_0 || FMT == kSm61MlaQ4_0, "dp4a MLA serves Q8_0 / Q4_0");
    constexpr int RT = SmemMlaDp4a<FMT>::RT;
    __shared__ __align__(16) SmemMlaDp4a<FMT> sm;
    static_assert(sizeof(SmemMlaDp4a<FMT>) <= 48 * 1024, "SmemMlaDp4a exceeds 48 KiB");

    const int t = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * kMlaG;
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int nkv = mla61_live_n_kv(a, t);
    const int end_idx = (a.sel_slots != nullptr) ? a.n_sel : nkv;
    const int per = (end_idx + a.n_split - 1) / a.n_split;
    const int begin = sp * per;
    const int end = min(end_idx, begin + per);

    if (begin >= end) {
        if (a.direct) {
            for (int g = 0; g < kMlaG; ++g) {
                const int h = h0 + g;
                const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
                float* out = a.latent_out + hi * kMlaR;
                out[2 * tid] = 0.0f;
                out[2 * tid + 1] = 0.0f;
            }
        } else if (tid < kMlaG) {
            const int h = h0 + tid;
            const std::int64_t pm = (static_cast<std::int64_t>(h * a.n_tok + t) * a.n_split + sp) * 2;
            a.pmd[pm] = d61_neg_inf();
            a.pmd[pm + 1] = 0.0f;
        }
        return;
    }

    // Quantize G = 8 query heads' absorbed vectors once into SMEM sq_q8 + sq_d, and load sq_pe (1 warp per head).
    {
        const int h = h0 + wid;
        const float* qa = a.q_abs + static_cast<std::int64_t>(h) * a.qa_head + static_cast<std::int64_t>(t) * a.qa_tok;
        const float* qr = a.q_rope + static_cast<std::int64_t>(t) * a.qr_tok + static_cast<std::int64_t>(h) * a.qr_head;
        for (int b = 0; b < 16; ++b) {
            const float v = __ldg(qa + b * 32 + lane);
            const float amax = d61_wmax(fabsf(v));
            const bool live = amax >= kActFlush;
            const float id = live ? (127.0f / amax) : 0.0f;
            float r = round_half_away_dev(__fmul_rn(v, id));
            r = fminf(127.0f, fmaxf(-127.0f, r));
            sm.sq_q8[wid][b * 32 + lane] = static_cast<std::int8_t>(static_cast<int>(r));
            if (lane == 0) sm.sq_d[wid][b] = live ? (amax / 127.0f) : 0.0f;
        }
        sm.sq_pe[wid][lane]      = __ldg(qr + lane);
        sm.sq_pe[wid][lane + 32] = __ldg(qr + lane + 32);
        if (lane == 0) {
            sm.m_run[wid] = d61_neg_inf();
            sm.l_run[wid] = 0.0f;
        }
    }
    __syncthreads();

    const int qpos = (a.q_pos != nullptr) ? __ldg(a.q_pos + t) : (nkv - 1);
    const std::uint8_t* kv_base = static_cast<const std::uint8_t*>(a.kv_cmpr);
    const __half* pe_base = static_cast<const __half*>(a.k_pe);
    constexpr std::size_t kRowB = (FMT == kSm61MlaQ8_0) ? 544u : 288u;
    const int blk_idx = lane >> 1;  // 0..15 (32-elem block)
    const int d_blk = tid >> 4;     // (2*tid) / 32 in [0..15]

    float o0[kMlaG], o1[kMlaG];
#pragma unroll
    for (int g = 0; g < kMlaG; ++g) { o0[g] = 0.0f; o1[g] = 0.0f; }

    for (int j0 = begin; j0 < end; j0 += RT) {
        const int nt = min(RT, end - j0);

        // 1+2 FUSED: Warp wid loads keys (wid, wid+8) ONCE, stages sk_raw/sk_sc to SMEM for P.V,
        // and immediately scores all G = 8 heads' Q.K directly from registers (zero SMEM re-reads, zero sk_pe SMEM!).
        for (int u = 0; u < 2; ++u) {
            const int jj = wid + 8 * u;
            if (jj >= nt) continue;
            const int pr = mla61_resolve_slot(a, t, nkv, qpos, j0 + jj, end);
            if (pr < 0) {
                if (lane < kMlaG) sm.sc[lane][jj] = d61_neg_inf();
                continue;
            }
            const std::uint8_t* row = kv_base + static_cast<std::size_t>(pr) * kRowB;
            int k0, k1, k2, k3;
            float sc_lane = 0.0f;
            if constexpr (FMT == kSm61MlaQ8_0) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + lane * 16));
                reinterpret_cast<uint4*>(sm.sk_raw[jj])[lane] = v;
                k0 = static_cast<int>(v.x);
                k1 = static_cast<int>(v.y);
                k2 = static_cast<int>(v.z);
                k3 = static_cast<int>(v.w);
                if (lane < 16) {
                    sc_lane = __half2float(__ldg(reinterpret_cast<const __half*>(row + 512) + lane));
                    sm.sk_sc[jj][lane] = sc_lane;
                }
            } else {
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(row + lane * 8));
                reinterpret_cast<uint2*>(sm.sk_raw[jj])[lane] = pk;
                auto unpack4 = [](std::uint32_t w16) -> int {
                    const std::uint32_t b0 = (w16 & 0x0Fu) - 8u;
                    const std::uint32_t b1 = ((w16 >> 4) & 0x0Fu) - 8u;
                    const std::uint32_t b2 = ((w16 >> 8) & 0x0Fu) - 8u;
                    const std::uint32_t b3 = ((w16 >> 12) & 0x0Fu) - 8u;
                    return static_cast<int>((b0 & 0xFFu) | ((b1 & 0xFFu) << 8) |
                                            ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24));
                };
                k0 = unpack4(pk.x & 0xFFFFu);
                k1 = unpack4(pk.x >> 16);
                k2 = unpack4(pk.y & 0xFFFFu);
                k3 = unpack4(pk.y >> 16);
                if (lane < 16) {
                    sc_lane = __half2float(__ldg(reinterpret_cast<const __half*>(row + 256) + lane));
                    sm.sk_sc[jj][lane] = sc_lane;
                }
            }
            const float ksc = __shfl_sync(0xFFFFFFFFu, sc_lane, blk_idx);
            const __half2 pe2 = __ldg(reinterpret_cast<const __half2*>(pe_base + static_cast<std::int64_t>(pr) * kMlaP) + lane);
            const float2 pe_f = __half22float2(pe2);

#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                const int4 qv = reinterpret_cast<const int4*>(sm.sq_q8[g])[lane];
                int dot = d61_dp4a(k0, qv.x, 0);
                dot = d61_dp4a(k1, qv.y, dot);
                dot = d61_dp4a(k2, qv.z, dot);
                dot = d61_dp4a(k3, qv.w, dot);
                float part_s = d61_i2f(dot) * (ksc * sm.sq_d[g][blk_idx]);
                part_s = fmaf(sm.sq_pe[g][2 * lane], pe_f.x, part_s);
                part_s = fmaf(sm.sq_pe[g][2 * lane + 1], pe_f.y, part_s);
                const float total_s = d61_wsum(part_s) * a.kq_scale;
                if (lane == 0) sm.sc[g][jj] = total_s;
            }
        }
        __syncthreads();  // Barrier 1/3: Q.K scores & sk_raw/sk_sc ready

        // 3. Online softmax: 1 warp per head (all 8 heads in parallel!)
        {
            const float s_val = (lane < nt) ? sm.sc[wid][lane] : d61_neg_inf();
            const float m_tile = d61_wmax(s_val);
            const float m_old = sm.m_run[wid];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == d61_neg_inf() || m_new == d61_neg_inf()) ? 1.0f : __expf(m_old - m_new);
            const float e = (lane < nt && s_val != d61_neg_inf() && m_new != d61_neg_inf()) ? __expf(s_val - m_new) : 0.0f;
            const float l_tile = d61_wsum(e);
            if (lane < RT) sm.pr[lane][wid] = e;
            if (lane == 0) {
                sm.corr[wid] = alpha;
                sm.m_run[wid] = m_new;
                sm.l_run[wid] = sm.l_run[wid] * alpha + l_tile;
            }
        }
        __syncthreads();  // Barrier 2/3: pr & corr ready

        // 4. P.V weighted sum: float4 pr broadcasts + LDS.U16 sk_raw, reading SMEM KV once across 8 heads!
#pragma unroll
        for (int g = 0; g < kMlaG; ++g) {
            const float c = sm.corr[g];
            o0[g] *= c;
            o1[g] *= c;
        }
        for (int jj = 0; jj < nt; ++jj) {
            const float4 p03 = *reinterpret_cast<const float4*>(&sm.pr[jj][0]);
            const float4 p47 = *reinterpret_cast<const float4*>(&sm.pr[jj][4]);
            if ((p03.x + p03.y + p03.z + p03.w + p47.x + p47.y + p47.z + p47.w) == 0.0f) continue;
            const float sc = sm.sk_sc[jj][d_blk];
            float v0, v1;
            if constexpr (FMT == kSm61MlaQ8_0) {
                const std::uint16_t pair = reinterpret_cast<const std::uint16_t*>(sm.sk_raw[jj])[tid];
                v0 = static_cast<float>(static_cast<std::int8_t>(pair & 0xFFu)) * sc;
                v1 = static_cast<float>(static_cast<std::int8_t>(pair >> 8)) * sc;
            } else {
                const std::uint8_t byte = sm.sk_raw[jj][tid];
                v0 = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * sc;
                v1 = static_cast<float>(static_cast<int>(byte >> 4) - 8) * sc;
            }
            o0[0] = fmaf(p03.x, v0, o0[0]); o1[0] = fmaf(p03.x, v1, o1[0]);
            o0[1] = fmaf(p03.y, v0, o0[1]); o1[1] = fmaf(p03.y, v1, o1[1]);
            o0[2] = fmaf(p03.z, v0, o0[2]); o1[2] = fmaf(p03.z, v1, o1[2]);
            o0[3] = fmaf(p03.w, v0, o0[3]); o1[3] = fmaf(p03.w, v1, o1[3]);
            o0[4] = fmaf(p47.x, v0, o0[4]); o1[4] = fmaf(p47.x, v1, o1[4]);
            o0[5] = fmaf(p47.y, v0, o0[5]); o1[5] = fmaf(p47.y, v1, o1[5]);
            o0[6] = fmaf(p47.z, v0, o0[6]); o1[6] = fmaf(p47.z, v1, o1[6]);
            o0[7] = fmaf(p47.w, v0, o0[7]); o1[7] = fmaf(p47.w, v1, o1[7]);
        }
        if (j0 + RT < end) __syncthreads();  // Barrier 3/3: before next tile overwrites sk_raw
    }

    // Store partials or direct normalized output
#pragma unroll
    for (int g = 0; g < kMlaG; ++g) {
        const int h = h0 + g;
        const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
        if (a.direct) {
            const float mult = mla61_final_mult(sm.m_run[g], sm.l_run[g], a.sinks, h);
            float* out = a.latent_out + hi * kMlaR;
            out[2 * tid] = o0[g] * mult;
            out[2 * tid + 1] = o1[g] * mult;
        } else {
            const std::int64_t bi = hi * a.n_split + sp;
            if (tid == 0) {
                a.pmd[bi * 2] = sm.m_run[g];
                a.pmd[bi * 2 + 1] = sm.l_run[g];
            }
            if (sm.m_run[g] != d61_neg_inf()) {
                float* out = a.part + bi * kMlaR;
                out[2 * tid] = o0[g];
                out[2 * tid + 1] = o1[g];
            }
        }
    }
#endif
}

// Path B (F16 & F32): Full-FP32 G = 8 Shared-KV Split-K MLA (8x global KV reuse, <= 39 KiB SMEM!)
template <int FMT>
struct SmemMlaFloat {
    static constexpr int RT = (FMT == kSm61MlaF16) ? 16 : 8;
    using KvElem = typename std::conditional<FMT == kSm61MlaF16, __half, float>::type;
    float sq[kMlaG][kMlaR + kMlaP];        // 18,432 B
    KvElem sk[RT][kMlaR + kMlaP];          // 18,432 B (F16 x 16 or F32 x 8)
    float sc[kMlaG][RT];                   // 512 B or 256 B
    float pr[RT][kMlaG];                   // 512 B or 256 B
    int srow[RT];
    int sany[RT];
    float m_run[kMlaG];
    float l_run[kMlaG];
    float corr[kMlaG];
};

template <int FMT>
__global__ void __launch_bounds__(kMlaThreads)
k_sm61_mla_g8_float(const Sm61MlaDevArgs a) {
    static_assert(FMT == kSm61MlaF16 || FMT == kSm61MlaF32, "float MLA serves F16 / F32");
    constexpr int RT = SmemMlaFloat<FMT>::RT;
    __shared__ __align__(16) SmemMlaFloat<FMT> sm;
    static_assert(sizeof(SmemMlaFloat<FMT>) <= 48 * 1024, "SmemMlaFloat exceeds 48 KiB");

    const int t = static_cast<int>(blockIdx.x);
    const int h0 = static_cast<int>(blockIdx.y) * kMlaG;
    const int sp = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int nkv = mla61_live_n_kv(a, t);
    const int end_idx = (a.sel_slots != nullptr) ? a.n_sel : nkv;
    const int per = (end_idx + a.n_split - 1) / a.n_split;
    const int begin = sp * per;
    const int end = min(end_idx, begin + per);

    if (begin >= end) {
        if (a.direct) {
            for (int g = 0; g < kMlaG; ++g) {
                const int h = h0 + g;
                const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
                float* out = a.latent_out + hi * kMlaR;
                out[2 * tid] = 0.0f;
                out[2 * tid + 1] = 0.0f;
            }
        } else if (tid < kMlaG) {
            const int h = h0 + tid;
            const std::int64_t pm = (static_cast<std::int64_t>(h * a.n_tok + t) * a.n_split + sp) * 2;
            a.pmd[pm] = d61_neg_inf();
            a.pmd[pm + 1] = 0.0f;
        }
        return;
    }

    // Load G = 8 query vectors into SMEM (1 warp per head)
    {
        const int h = h0 + wid;
        const float* qa = a.q_abs + static_cast<std::int64_t>(h) * a.qa_head + static_cast<std::int64_t>(t) * a.qa_tok;
        const float* qr = a.q_rope + static_cast<std::int64_t>(t) * a.qr_tok + static_cast<std::int64_t>(h) * a.qr_head;
        for (int d = lane; d < kMlaR; d += 32) sm.sq[wid][d] = __ldg(qa + d);
        for (int d = lane; d < kMlaP; d += 32) sm.sq[wid][kMlaR + d] = __ldg(qr + d);
        if (lane == 0) {
            sm.m_run[wid] = d61_neg_inf();
            sm.l_run[wid] = 0.0f;
        }
    }
    __syncthreads();

    const int qpos = (a.q_pos != nullptr) ? __ldg(a.q_pos + t) : (nkv - 1);
    using KvElem = typename SmemMlaFloat<FMT>::KvElem;
    const KvElem* lat_base = static_cast<const KvElem*>(a.kv_cmpr);
    const KvElem* pe_base = static_cast<const KvElem*>(a.k_pe);

    float o0[kMlaG], o1[kMlaG];
#pragma unroll
    for (int g = 0; g < kMlaG; ++g) { o0[g] = 0.0f; o1[g] = 0.0f; }

    constexpr int kKeysPerWarp = RT / 8;  // 2 for F16, 1 for F32
    for (int j0 = begin; j0 < end; j0 += RT) {
        const int nt = min(RT, end - j0);
        if (tid < RT) {
            sm.srow[tid] = (tid < nt) ? mla61_resolve_slot(a, t, nkv, qpos, j0 + tid, end) : -1;
        }
        __syncthreads();

        // 1. Stage RT keys into SMEM + compute Q.K for all 8 heads (1 key per warp-pass!)
        for (int u = 0; u < kKeysPerWarp; ++u) {
            const int jj = wid + 8 * u;
            if (jj >= nt) continue;
            const int pr = sm.srow[jj];
            if (pr < 0) {
                if (lane < kMlaG) sm.sc[lane][jj] = d61_neg_inf();
                continue;
            }
            const KvElem* klat = lat_base + static_cast<std::int64_t>(pr) * kMlaR;
            const KvElem* kpe  = pe_base + static_cast<std::int64_t>(pr) * kMlaP;
            float kv[18];  // 576 / 32 = 18 exact!
#pragma unroll
            for (int r = 0; r < 18; ++r) {
                const int d = lane + r * 32;
                const KvElem elem = (d < kMlaR) ? __ldg(klat + d) : __ldg(kpe + (d - kMlaR));
                sm.sk[jj][d] = elem;
                if constexpr (FMT == kSm61MlaF16) kv[r] = __half2float(elem);
                else kv[r] = elem;
            }
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                float dot = 0.0f;
#pragma unroll
                for (int r = 0; r < 18; ++r) {
                    dot = fmaf(sm.sq[g][lane + r * 32], kv[r], dot);
                }
                const float total_s = d61_wsum(dot) * a.kq_scale;
                if (lane == 0) sm.sc[g][jj] = total_s;
            }
        }
        __syncthreads();

        // 2. Online softmax (1 warp per head)
        {
            const float s_val = (lane < nt) ? sm.sc[wid][lane] : d61_neg_inf();
            const float m_tile = d61_wmax(s_val);
            const float m_old = sm.m_run[wid];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == d61_neg_inf() || m_new == d61_neg_inf()) ? 1.0f : __expf(m_old - m_new);
            const float e = (lane < nt && s_val != d61_neg_inf() && m_new != d61_neg_inf()) ? __expf(s_val - m_new) : 0.0f;
            const float l_tile = d61_wsum(e);
            if (lane < RT) sm.pr[lane][wid] = e;
            if (lane == 0) {
                sm.corr[wid] = alpha;
                sm.m_run[wid] = m_new;
                sm.l_run[wid] = sm.l_run[wid] * alpha + l_tile;
            }
        }
        __syncthreads();

        if (tid < nt) {
            int any = 0;
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) any |= (sm.pr[tid][g] != 0.0f);
            sm.sany[tid] = any;
        }
        __syncthreads();

        // 3. P.V weighted sum from SMEM sk[][]
#pragma unroll
        for (int g = 0; g < kMlaG; ++g) {
            const float c = sm.corr[g];
            o0[g] *= c;
            o1[g] *= c;
        }
        for (int jj = 0; jj < nt; ++jj) {
            if (!sm.sany[jj]) continue;
            float v0, v1;
            if constexpr (FMT == kSm61MlaF16) {
                const float2 fv = __half22float2(*reinterpret_cast<const __half2*>(&sm.sk[jj][2 * tid]));
                v0 = fv.x; v1 = fv.y;
            } else {
                const float2 fv = *reinterpret_cast<const float2*>(&sm.sk[jj][2 * tid]);
                v0 = fv.x; v1 = fv.y;
            }
#pragma unroll
            for (int g = 0; g < kMlaG; ++g) {
                const float p = sm.pr[jj][g];
                o0[g] = fmaf(p, v0, o0[g]);
                o1[g] = fmaf(p, v1, o1[g]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < kMlaG; ++g) {
        const int h = h0 + g;
        const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
        if (a.direct) {
            const float mult = mla61_final_mult(sm.m_run[g], sm.l_run[g], a.sinks, h);
            float* out = a.latent_out + hi * kMlaR;
            out[2 * tid] = o0[g] * mult;
            out[2 * tid + 1] = o1[g] * mult;
        } else {
            const std::int64_t bi = hi * a.n_split + sp;
            if (tid == 0) {
                a.pmd[bi * 2] = sm.m_run[g];
                a.pmd[bi * 2 + 1] = sm.l_run[g];
            }
            if (sm.m_run[g] != d61_neg_inf()) {
                float* out = a.part + bi * kMlaR;
                out[2 * tid] = o0[g];
                out[2 * tid + 1] = o1[g];
            }
        }
    }
}

__global__ void __launch_bounds__(kMlaThreads)
k_sm61_mla_merge(const float* __restrict__ part, const float* __restrict__ pmd,
                 const float* __restrict__ sinks, int kv_lora, int n_head, int n_tok,
                 int n_split, float* __restrict__ latent) {
    const int hi = static_cast<int>(blockIdx.x);
    if (hi >= n_head * n_tok) return;
    const int h = hi / n_tok;
    const float* pm = pmd + static_cast<std::int64_t>(hi) * n_split * 2;

    __shared__ float w_s[kMlaMaxSplit];
    __shared__ float inv_s;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (threadIdx.x < 32) {
        float m = (sinks != nullptr) ? __ldg(sinks + h) : d61_neg_inf();
        for (int s = lane; s < n_split; s += 32) m = fmaxf(m, pm[2 * s]);
        m = d61_wmax(m);
        float den = 0.0f;
        for (int s = lane; s < n_split; s += 32) {
            const float ms = pm[2 * s];
            const float w = (ms == d61_neg_inf() || m == d61_neg_inf()) ? 0.0f : __expf(ms - m);
            w_s[s] = w;
            den = fmaf(pm[2 * s + 1], w, den);
        }
        den = d61_wsum(den);
        if (lane == 0) {
            if (sinks != nullptr && m != d61_neg_inf()) den += __expf(__ldg(sinks + h) - m);
            inv_s = (den > 0.0f) ? (1.0f / den) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = inv_s;
    const std::int64_t base = static_cast<std::int64_t>(hi) * n_split * kv_lora;
    float* out = latent + static_cast<std::int64_t>(hi) * kv_lora;
    for (int d2 = static_cast<int>(threadIdx.x); d2 < kv_lora / 2; d2 += kMlaThreads) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int s = 0; s < n_split; ++s) {
            const float w = w_s[s];
            if (w == 0.0f) continue;
            const float2 v = reinterpret_cast<const float2*>(part + base + static_cast<std::int64_t>(s) * kv_lora)[d2];
            acc.x = fmaf(v.x, w, acc.x);
            acc.y = fmaf(v.y, w, acc.y);
        }
        reinterpret_cast<float2*>(out)[d2] = make_float2(acc.x * inv, acc.y * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side caps & dispatch helpers

bool icontains_d61(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    for (const char* p = hay; *p; ++p) {
        std::size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}

struct DevCapsD61 {
    bool init = false;
    int cc = 0;
    int sm_count = 0;
    bool ok = false;
};

DevCapsD61 query_caps_d61(int device) {
    static DevCapsD61 cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    DevCapsD61& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            c.sm_count = prop.multiProcessorCount;
            const bool turing_tc = (c.cc == 75) &&
                (icontains_d61(prop.name, "RTX 20") || icontains_d61(prop.name, "TITAN RTX") ||
                 icontains_d61(prop.name, "Quadro RTX") || icontains_d61(prop.name, "Tesla T"));
            c.ok = (c.cc == 61 || c.cc == 62) || (c.cc == 75 && !turing_tc);
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

template <int TYPE, int R>
bool launch_mmvq_r(const char* w, std::size_t ws, const char* x, std::size_t xs, float* y,
                   int n_in, int n_out, int n_group, int nc, const std::int32_t* w_idx, cudaStream_t st) {
    const unsigned gx = static_cast<unsigned>((n_out + 4 * R - 1) / (4 * R));
    const dim3 grid(gx, static_cast<unsigned>(n_group));
    switch (nc) {
        case 1: k_sm61_mmvq<TYPE, R, 1><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 2: k_sm61_mmvq<TYPE, R, 2><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 3: k_sm61_mmvq<TYPE, R, 3><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        case 4: k_sm61_mmvq<TYPE, R, 4><<<grid, 128, 0, st>>>(w, ws, x, xs, y, n_in, n_out, n_group, w_idx); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

template <int TYPE>
bool launch_mmvq_type(const char* w, std::size_t ws, const char* x, std::size_t xs, float* y,
                      int n_in, int n_out, int n_group, int nc, const std::int32_t* w_idx,
                      int r_pick, cudaStream_t st) {
    if (r_pick == 1) return launch_mmvq_r<TYPE, 1>(w, ws, x, xs, y, n_in, n_out, n_group, nc, w_idx, st);
    if (r_pick == 2) return launch_mmvq_r<TYPE, 2>(w, ws, x, xs, y, n_in, n_out, n_group, nc, w_idx, st);
    return launch_mmvq_r<TYPE, 4>(w, ws, x, xs, y, n_in, n_out, n_group, nc, w_idx, st);
}

template <int TYPE>
bool launch_mmvq_pair_type(const char* wg, const char* wu, const char* x, float* yg, float* yu,
                           int n_in, int n_out, int nc, cudaStream_t st) {
    const unsigned gx = static_cast<unsigned>((n_out + 7) / 8);
    switch (nc) {
        case 1: k_sm61_mmvq_pair<TYPE, 1><<<gx, 128, 0, st>>>(wg, wu, x, yg, yu, n_in, n_out); break;
        case 2: k_sm61_mmvq_pair<TYPE, 2><<<gx, 128, 0, st>>>(wg, wu, x, yg, yu, n_in, n_out); break;
        case 3: k_sm61_mmvq_pair<TYPE, 3><<<gx, 128, 0, st>>>(wg, wu, x, yg, yu, n_in, n_out); break;
        case 4: k_sm61_mmvq_pair<TYPE, 4><<<gx, 128, 0, st>>>(wg, wu, x, yg, yu, n_in, n_out); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool format_ok_d61(int fmt) {
    return fmt == kSm61MlaF32 || fmt == kSm61MlaF16 || fmt == kSm61MlaQ8_0 || fmt == kSm61MlaQ4_0;
}

bool validate_mla_d61(const Sm61MlaArgs& a, bool direct) {
    if (a.kv_lora != kMlaR || a.n_rot != kMlaP || a.n_head <= 0 || (a.n_head % kMlaG) != 0 || a.n_tok <= 0) return false;
    if (!format_ok_d61(a.kv_format)) return false;
    if (!a.q_absorbed || !a.q_pe || !a.kv_cmpr || !a.k_pe) return false;
    if (direct && !a.latent_out) return false;
    if (!direct && (!a.part || !a.pmd)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    if (cap <= 0 && (a.sel_slots == nullptr || a.n_sel <= 0)) return false;
    return true;
}

Sm61MlaDevArgs build_mla_dev_args(const Sm61MlaArgs& a, int ns, bool direct) {
    Sm61MlaDevArgs d{};
    d.q_abs = a.q_absorbed;
    d.q_rope = a.q_pe;
    d.qa_tok = (a.qa_tok > 0) ? a.qa_tok : kMlaR;
    d.qa_head = (a.qa_head > 0) ? a.qa_head : static_cast<std::int64_t>(a.n_tok) * kMlaR;
    d.qr_tok = (a.qr_tok > 0) ? a.qr_tok : static_cast<std::int64_t>(a.n_head) * kMlaP;
    d.qr_head = (a.qr_head > 0) ? a.qr_head : kMlaP;
    d.kv_cmpr = a.kv_cmpr;
    d.k_pe = a.k_pe;
    d.d_n_kv = a.d_n_kv;
    d.d_n_kv_q = a.d_n_kv_q;
    d.q_pos = a.q_pos;
    d.kv_pos = a.kv_pos;
    d.sel_slots = a.sel_slots;
    d.sel_mask = a.sel_mask;
    d.sinks = a.sinks;
    d.part = a.part;
    d.pmd = a.pmd;
    d.latent_out = a.latent_out;
    d.n_head = a.n_head;
    d.n_tok = a.n_tok;
    d.n_kv = (a.n_kv > 0) ? a.n_kv : a.n_kv_max;
    d.n_kv_max = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    d.n_split = ns;
    d.causal_window = a.causal_window;
    d.n_sel = a.n_sel;
    d.mask_words = a.mask_words;
    d.direct = direct ? 1 : 0;
    d.kq_scale = a.kq_scale;
    return d;
}

bool launch_mla_impl(const Sm61MlaArgs& a, bool direct, cudaStream_t st) {
    if (!validate_mla_d61(a, direct)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMlaMaxSplit)
                                   : sm61_mla_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const Sm61MlaDevArgs d = build_mla_dev_args(a, ns, direct);
    const dim3 grid(static_cast<unsigned>(d.n_tok),
                    static_cast<unsigned>(d.n_head / kMlaG),
                    static_cast<unsigned>(d.n_split));
    switch (a.kv_format) {
        case kSm61MlaQ8_0: k_sm61_mla_g8_dp4a<kSm61MlaQ8_0><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm61MlaQ4_0: k_sm61_mla_g8_dp4a<kSm61MlaQ4_0><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm61MlaF16:  k_sm61_mla_g8_float<kSm61MlaF16><<<grid, kMlaThreads, 0, st>>>(d); break;
        case kSm61MlaF32:  k_sm61_mla_g8_float<kSm61MlaF32><<<grid, kMlaThreads, 0, st>>>(d); break;
        default:           return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_mla_partial_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace

bool sm61_mmvq_device_supported(int device) {
    return query_caps_d61(device).ok;
}

bool sm61_mmvq_type_supported(int type) {
    return d61_block_bytes(type) > 0;
}

void sm61_quantize_decode_act(const float* x, void* out_dec, int n_in, int ncols, void* stream) {
    if (!x || !out_dec || n_in <= 0 || (n_in & 31) != 0 || ncols <= 0) return;
    const int nb = n_in / 32;
    const long long total = static_cast<long long>(ncols) * nb;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    k_sm61_quant_dec_act<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<char*>(out_dec), n_in, nb, ncols, act_row_size(n_in), row_dsz(n_in));
}

bool sm61_mmvq(int type, const void* weights, const void* x_dec, float* y,
               int n_in, int n_out, int ncols, void* stream, int r_override) {
    if (!sm61_mmvq_type_supported(type) || !weights || !x_dec || !y) return false;
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % d61_block_elems(type)) != 0) return false;
    const int r_pick = (r_override == 1 || r_override == 2 || r_override == 4) ? r_override : 4;
    const std::size_t cs = act_row_size(n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nc = std::min(4, ncols - c0);
        const char* xc = static_cast<const char*>(x_dec) + static_cast<std::size_t>(c0) * cs;
        float* yc = y + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out);
        bool ok = false;
        switch (type) {
            case kTypeIQ2_XXS: ok = launch_mmvq_type<kTypeIQ2_XXS>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeIQ2_S:   ok = launch_mmvq_type<kTypeIQ2_S>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeQ2_K:    ok = launch_mmvq_type<kTypeQ2_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeQ3_K:    ok = launch_mmvq_type<kTypeQ3_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeQ4_K:    ok = launch_mmvq_type<kTypeQ4_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeQ6_K:    ok = launch_mmvq_type<kTypeQ6_K>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            case kTypeQ8_0:    ok = launch_mmvq_type<kTypeQ8_0>(static_cast<const char*>(weights), 0, xc, 0, yc, n_in, n_out, 1, nc, nullptr, r_pick, st); break;
            default:           return false;
        }
        if (!ok) return false;
    }
    g_mmvq_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm61_mmvq_pair(int type, const void* w_gate, const void* w_up, const void* x_dec,
                    float* y_gate, float* y_up, int n_in, int n_out, int ncols, void* stream) {
    if (!sm61_mmvq_type_supported(type) || !w_gate || !w_up || !x_dec || !y_gate || !y_up) return false;
    if (n_in <= 0 || n_out <= 0 || ncols <= 0 || (n_in % d61_block_elems(type)) != 0) return false;
    const std::size_t cs = act_row_size(n_in);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nc = std::min(4, ncols - c0);
        const char* xc = static_cast<const char*>(x_dec) + static_cast<std::size_t>(c0) * cs;
        float* yg = y_gate + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out);
        float* yu = y_up + static_cast<std::size_t>(c0) * static_cast<std::size_t>(n_out);
        bool ok = false;
        switch (type) {
            case kTypeIQ2_XXS: ok = launch_mmvq_pair_type<kTypeIQ2_XXS>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeIQ2_S:   ok = launch_mmvq_pair_type<kTypeIQ2_S>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeQ2_K:    ok = launch_mmvq_pair_type<kTypeQ2_K>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeQ3_K:    ok = launch_mmvq_pair_type<kTypeQ3_K>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeQ4_K:    ok = launch_mmvq_pair_type<kTypeQ4_K>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeQ6_K:    ok = launch_mmvq_pair_type<kTypeQ6_K>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            case kTypeQ8_0:    ok = launch_mmvq_pair_type<kTypeQ8_0>(static_cast<const char*>(w_gate), static_cast<const char*>(w_up), xc, yg, yu, n_in, n_out, nc, st); break;
            default:           return false;
        }
        if (!ok) return false;
    }
    g_mmvq_pair_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm61_mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes,
                       const void* x_dec, std::size_t x_stride_bytes, float* y,
                       int n_in, int n_out, int n_group, int ncols,
                       const std::int32_t* w_index, void* stream) {
    if (!sm61_mmvq_type_supported(type) || !weights || !x_dec || !y) return false;
    if (n_in <= 0 || n_out <= 0 || n_group <= 0 || ncols < 1 || ncols > 4 || (n_in % d61_block_elems(type)) != 0) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (type) {
        case kTypeIQ2_XXS: ok = launch_mmvq_type<kTypeIQ2_XXS>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeIQ2_S:   ok = launch_mmvq_type<kTypeIQ2_S>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeQ2_K:    ok = launch_mmvq_type<kTypeQ2_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeQ3_K:    ok = launch_mmvq_type<kTypeQ3_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeQ4_K:    ok = launch_mmvq_type<kTypeQ4_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeQ6_K:    ok = launch_mmvq_type<kTypeQ6_K>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        case kTypeQ8_0:    ok = launch_mmvq_type<kTypeQ8_0>(static_cast<const char*>(weights), w_stride_bytes, static_cast<const char*>(x_dec), x_stride_bytes, y, n_in, n_out, n_group, ncols, w_index, 4, st); break;
        default:           return false;
    }
    if (ok) g_mmvq_grouped_launches.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool sm61_mla_supported(int kv_lora, int n_rot, int n_head, int kv_format, int device) {
    if (kv_lora != kMlaR || n_rot != kMlaP || n_head <= 0 || (n_head % kMlaG) != 0) return false;
    if (!format_ok_d61(kv_format)) return false;
    return query_caps_d61(device).ok;
}

int sm61_mla_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel, int device) {
    const DevCapsD61 c = query_caps_d61(device);
    const int sms = (c.sm_count > 0) ? c.sm_count : 28;
    const int eff_kv = (n_sel > 0) ? n_sel : max_kv;
    const int tiles = std::max(1, (eff_kv + 63) / 64);
    const int h_groups = std::max(1, n_head / kMlaG);
    const int base_blocks = std::max(1, n_tok) * h_groups;
    const int target_blocks = sms * 4;  // 2 waves x 2 CTAs/SM on GP102 (28-30 SMs)
    int ns = (target_blocks + base_blocks - 1) / base_blocks;
    if (eff_kv >= 65536) ns = std::max(ns, std::min(128, tiles));
    ns = std::max(1, std::min(ns, std::min(tiles, kMlaMaxSplit)));
    return ns;
}

bool sm61_mla_partials(const Sm61MlaArgs& a, void* stream) {
    return launch_mla_impl(a, false, static_cast<cudaStream_t>(stream));
}

bool sm61_mla_merge(const float* part, const float* pmd, const float* sinks,
                    int kv_lora, int n_head, int n_tok, int n_split,
                    float* latent_out, void* stream) {
    if (!part || !pmd || !latent_out || kv_lora <= 0 || (kv_lora & 1) != 0 ||
        n_head <= 0 || n_tok <= 0 || n_split <= 0 || n_split > kMlaMaxSplit) {
        return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    k_sm61_mla_merge<<<static_cast<unsigned>(n_head * n_tok), kMlaThreads, 0, st>>>(
        part, pmd, sinks, kv_lora, n_head, n_tok, n_split, latent_out);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_mla_merge_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool sm61_mla_run(const Sm61MlaArgs& a, void* stream) {
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMlaMaxSplit)
                                   : sm61_mla_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const auto st = static_cast<cudaStream_t>(stream);
    if (ns == 1) return launch_mla_impl(a, true, st);
    Sm61MlaArgs copy = a;
    copy.n_split = ns;
    if (!launch_mla_impl(copy, false, st)) return false;
    return sm61_mla_merge(a.part, a.pmd, a.sinks, a.kv_lora, a.n_head, a.n_tok, ns, a.latent_out, stream);
}

PascalSm61DecodeMlaStats pascal_sm61_decode_mla_stats() {
    PascalSm61DecodeMlaStats s;
    s.mmvq_launches = g_mmvq_launches.load(std::memory_order_relaxed);
    s.mmvq_pair_launches = g_mmvq_pair_launches.load(std::memory_order_relaxed);
    s.mmvq_grouped_launches = g_mmvq_grouped_launches.load(std::memory_order_relaxed);
    s.mla_partial_launches = g_mla_partial_launches.load(std::memory_order_relaxed);
    s.mla_merge_launches = g_mla_merge_launches.load(std::memory_order_relaxed);
    return s;
}

void pascal_sm61_decode_mla_reset_stats() {
    g_mmvq_launches.store(0, std::memory_order_relaxed);
    g_mmvq_pair_launches.store(0, std::memory_order_relaxed);
    g_mmvq_grouped_launches.store(0, std::memory_order_relaxed);
    g_mla_partial_launches.store(0, std::memory_order_relaxed);
    g_mla_merge_launches.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
