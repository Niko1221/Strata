// gfx906_qsa_pa.cuh - STRATA_GFX906_QSA_PA=1: gfx906 (wave64, INT8 KV) prompt QSA attention without per-chunk
// partial accumulators or a merge pass over 33 chunks.
//
// The decode path's chunk kernel writes G x HD partial values per (query, KV head, 64-cell chunk) to global
// scratch and a merge kernel folds them back: 33 x 2 x 8 x 256 floats per query.  Here:
//
//   e kernel  one wave per (query, KV head, 64-cell chunk): lane l = cell, reads its K row 32 dims at a time with
//             a double-buffered next-half prefetch, scores all 8 query heads against q read as uniform scalar
//             (constant address space) loads in 8-dim x 8-head blocks (64 SGPRs, one 32-byte load per head),
//             writes the chunk softmax probabilities e[key][head], the chunk (m, l) and the row's V byte offset;
//   w kernel  one wave per (query, KV head, head): M = max m_c, w_c = exp(m_c - M), den = sum w_c l_c;
//   v kernel  one wave per (query, KV head, split): 4 dims a lane (256 dims a wave), reads V as one uint32 per
//             key, scales e by w_c while staging a chunk into LDS, accumulates 8 keys at a time into the split's
//             partial numerator while prefetching the next group's first four keys;
//   merge     one 64-thread wave per (query, KV head, head): sums the splits' numerators (4 splits in flight),
//             divides by den, writes attn.
//
// Arithmetic follows the decode path: score = sum over 64-dim groups of (sum of code * q) * scale,
// e = expf(x - m_chunk), w = expf(m_chunk - M), out = sum_c w_c * sum_cells e * v / den.  Not bitwise equal to
// attn_chunk_kernel + attn_merge_kernel (score and den summation order, chunk order across splits).
//
// Included from qsa_decode_attn.cu after its cuda includes, inside namespace strata::kernels.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

namespace strata::kernels {
namespace gfx906_qsa_pa {

constexpr int kHD = 256;
constexpr int kG = 8;       // query heads per KV head (G == 8 geometry only)
constexpr int kKV = 2;      // KV heads
constexpr int kCH = 64;     // cells per softmax chunk (one wave)
constexpr int kNSC = 4;     // scales per row (kHD / KV_Q8_GROUP)
constexpr int kSimdSlots = 240;   // 60 CUs x 4 SIMDs (gfx906)

#define STRATA_QSA_CAS __attribute__((address_space(4)))
typedef float qsa_f4 __attribute__((ext_vector_type(4)));
typedef float qsa_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t qsa_u8 __attribute__((ext_vector_type(8)));
typedef uint32_t qsa_u16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float wave_max64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 64));
    return v;
}
__device__ __forceinline__ float wave_sum64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

// Scratch layout per query (floats, stride = qsa_decode_attn_scratch_floats(cap, s)):
//   e:     [kvh][key][head]         kKV * n_keys * kG
//   ml:    [kvh][head][chunk][2]    kKV * kG * n_chunks * 2      (m, l)
//   wd:    [kvh][chunk][head]       kKV * (n_chunks + 1) * kG    (chunk n_chunks = den)
//   rows:  [kvh][key] (int32)       kKV * n_keys                 (V row byte offset, 0 if masked)
//   part:  [kvh][split][head][dim]  kKV * S * kG * kHD
// Host computes the bases from n_keys, n_chunks and S.

// ---------------------------------------------------------------------------------------------------------------------
// e kernel: scores and chunk softmax
// ---------------------------------------------------------------------------------------------------------------------
template <int BW, bool FAST = false>
__global__ void __launch_bounds__(64 * BW) e_kernel(
    const float* __restrict__ q, const int8_t* __restrict__ k_q, const uint16_t* __restrict__ k_scale,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    float* __restrict__ e_base, float* __restrict__ ml_base, int32_t* __restrict__ row_base,
    int n_chunks, int n_keys, int cap, long long stride, float scale) {
    const int l = (int) (threadIdx.x & 63);
    const int wv = (int) (blockIdx.x * BW + (threadIdx.x >> 6));
    if (wv >= n_chunks) return;
    const int kvh = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int32_t* strow = steps + (long long) qi * kStepCount;
    const int n_ids = *(const STRATA_QSA_CAS int32_t*) (strow + kStepWidth);
    const int c0 = wv * kCH;
    const int cell = c0 + l;
    float* ml_kv = ml_base + (long long) qi * stride + (long long) kvh * kG * n_chunks * 2;
    const long long mstep = (long long) n_chunks * 2;
    if (c0 >= n_ids) {
        if (l == 0) {
#pragma unroll
            for (int h = 0; h < kG; ++h) {
                *reinterpret_cast<float2*>(ml_kv + h * mstep + wv * 2) = make_float2(-FLT_MAX, 0.0f);
            }
        }
        return;
    }
    long long row = -1;
    if (cell < n_ids) {
        const int32_t* idrow = ids + (long long) qi * cap;
        const int id = idrow[cell];
        const long long page = (long long) page_table[id >> 2];
        if (page >= 0) row = (page * kKV + kvh) * 4 + (id & 3);
    }
    int32_t* rows_kv = row_base + (long long) qi * stride + (long long) kvh * n_keys;
    rows_kv[cell] = row >= 0 ? (int32_t) (row * kHD) : 0;

    float tot[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) tot[h] = 0.0f;
    if (row >= 0) {
        const uint2 sraw = *reinterpret_cast<const uint2*>(k_scale + row * kNSC);
        const float sc[4] = {__half2float(__ushort_as_half((uint16_t) (sraw.x & 0xffffu))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.x >> 16))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.y & 0xffffu))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.y >> 16)))};
        const uint8_t* krow = reinterpret_cast<const uint8_t*>(k_q + row * kHD);
        const STRATA_QSA_CAS float* qp =
            (const STRATA_QSA_CAS float*) (q + ((long long) qi * (kKV * kG) + kvh * kG) * kHD);
        // 8 half-groups of 32 dims; the next half-group's two 16-byte K loads are issued before the current
        // half-group's FMAs so the global-load latency is hidden while VGPR stays low (5 waves/SIMD)
        uint32_t raw[2][8];
        {
            const uint4 r0 = *reinterpret_cast<const uint4*>(krow + 0);
            const uint4 r1 = *reinterpret_cast<const uint4*>(krow + 16);
            raw[0][0] = r0.x; raw[0][1] = r0.y; raw[0][2] = r0.z; raw[0][3] = r0.w;
            raw[0][4] = r1.x; raw[0][5] = r1.y; raw[0][6] = r1.z; raw[0][7] = r1.w;
        }
        qsa_f8 qb[kG];
        float grp[kG];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int h = 0; h < kG; ++h) grp[h] = 0.0f;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int nb = g * 2 + hf + 1;
                if (nb < 8) {
                    const int hbn = nb * 32;
                    const uint4 r0 = *reinterpret_cast<const uint4*>(krow + hbn + 0);
                    const uint4 r1 = *reinterpret_cast<const uint4*>(krow + hbn + 16);
                    raw[(hf + 1) & 1][0] = r0.x; raw[(hf + 1) & 1][1] = r0.y;
                    raw[(hf + 1) & 1][2] = r0.z; raw[(hf + 1) & 1][3] = r0.w;
                    raw[(hf + 1) & 1][4] = r1.x; raw[(hf + 1) & 1][5] = r1.y;
                    raw[(hf + 1) & 1][6] = r1.z; raw[(hf + 1) & 1][7] = r1.w;
                }
                const int hbase = g * 64 + hf * 32;
                // 8 dims x 8 heads of q per block (64 SGPRs), one 32-byte uniform load per head per block
#pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    const int off = hbase + sb * 8;
#pragma unroll
                    for (int h = 0; h < kG; ++h) qb[h] = *(const STRATA_QSA_CAS qsa_f8*) (qp + h * kHD + off);
                    // dim-outer: one int8 -> float conversion per dim, shared by the 8 heads' FMAs
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const int dj = sb * 8 + d;
                        const uint32_t dd = raw[hf & 1][dj >> 2];
                        const float kd = (float) (int8_t) (dd >> ((dj & 3) * 8));
#pragma unroll
                        for (int h = 0; h < kG; ++h) grp[h] = fmaf(kd, qb[h][d], grp[h]);
                    }
                    // keep the prefetch loads ahead of this block's FMAs (baseline schedule; FAST lets the
                    // scheduler pipeline across blocks)
                    if constexpr (!FAST) asm volatile("" ::: "memory");
                }
            }
#pragma unroll
            for (int h = 0; h < kG; ++h) tot[h] = fmaf(grp[h], sc[g], tot[h]);
        }
    }
    float* e_kv = e_base + (long long) qi * stride + (long long) kvh * n_keys * kG;
    const bool valid = row >= 0;
    float ev[kG];
    if constexpr (!FAST) {
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            const float x = valid ? tot[h] * scale : -FLT_MAX;
            const float mx = wave_max64(x);
            const float e = (valid && mx != -FLT_MAX) ? __expf(x - mx) : 0.0f;
            const float sum = wave_sum64(e);
            ev[h] = e;
            if (l == 0) *reinterpret_cast<float2*>(ml_kv + h * mstep + wv * 2) = make_float2(mx, sum);
        }
    } else {
        // interleave the 8 heads through the max and sum shuffle trees (same per-head arithmetic order,
        // hides shuffle latency; bit-identical to the sequential epilogue)
        float x[kG], mx[kG], sum[kG];
#pragma unroll
        for (int h = 0; h < kG; ++h) x[h] = valid ? tot[h] * scale : -FLT_MAX;
#pragma unroll
        for (int h = 0; h < kG; ++h) mx[h] = x[h];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1)
#pragma unroll
            for (int h = 0; h < kG; ++h) mx[h] = fmaxf(mx[h], __shfl_xor(mx[h], o, 64));
#pragma unroll
        for (int h = 0; h < kG; ++h) ev[h] = (valid && mx[h] != -FLT_MAX) ? __expf(x[h] - mx[h]) : 0.0f;
#pragma unroll
        for (int h = 0; h < kG; ++h) sum[h] = ev[h];
#pragma unroll
        for (int o = 32; o > 0; o >>= 1)
#pragma unroll
            for (int h = 0; h < kG; ++h) sum[h] += __shfl_xor(sum[h], o, 64);
#pragma unroll
        for (int h = 0; h < kG; ++h)
            if (l == 0) *reinterpret_cast<float2*>(ml_kv + h * mstep + wv * 2) = make_float2(mx[h], sum[h]);
    }
    float* ep = e_kv + (long long) cell * kG;
    *reinterpret_cast<float4*>(ep) = make_float4(ev[0], ev[1], ev[2], ev[3]);
    *reinterpret_cast<float4*>(ep + 4) = make_float4(ev[4], ev[5], ev[6], ev[7]);
}

// ---------------------------------------------------------------------------------------------------------------------
// q8 e path (STRATA_GFX906_QSA_PA_Q8=1): symmetric INT8 q per 64-dim group, transposed for 64-byte scalar
// loads, scores via V_DOT4_I32_I8 (non-bitwise: q quantization error ~1e-2 rms on the score).  One wave per
// (query, KV head, 64-cell chunk), 4 waves/SIMD (40-64 VGPR, 92-100 SGPR, no spills).
// ---------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(64) quantize_q8_kernel(const float* __restrict__ q, uint32_t* __restrict__ q8_words,
                                                         float* __restrict__ qscale, long long stride) {
    const int l = (int) threadIdx.x;
    const int h = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int d0 = l * 4;
    const float4 qv = *reinterpret_cast<const float4*>(q + ((long long) qi * (kKV * kG) + kvh * kG + h) * kHD + d0);
    float m = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor(m, o, 64));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    const float scale = m > 0.0f ? m / 127.0f : 0.0f;
    auto qc = [&](float v) -> uint32_t {
        if (m <= 0.0f) return 0u;
        int iv = __float2int_rn(v * inv);
        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        return (uint32_t) (uint8_t) (int8_t) iv;
    };
    const uint32_t word = qc(qv.x) | (qc(qv.y) << 8) | (qc(qv.z) << 16) | (qc(qv.w) << 24);
    const int hg = l >> 3;
    const int j = l & 7;
    const long long base = (long long) qi * stride;
    q8_words[base + (long long) kvh * (kG * kHD / 4) + hg * 64 + h * 8 + j] = word;
    if ((l & 15) == 0) qscale[base + (long long) kvh * (kG * kNSC) + (long long) h * kNSC + (l >> 4)] = scale;
}

template <int BW, int PFD = 3>
__global__ void __launch_bounds__(64 * BW) __attribute__((amdgpu_waves_per_eu(4, 4))) e_kernel_q8(
    const uint32_t* __restrict__ q8_words, const float* __restrict__ qscale,
    const int8_t* __restrict__ k_q, const uint16_t* __restrict__ k_scale,
    const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    float* __restrict__ e_base, float* __restrict__ ml_base, int32_t* __restrict__ row_base,
    int n_chunks, int n_keys, int cap, long long stride, float scale) {
    const int l = (int) (threadIdx.x & 63);
    const int wv = (int) (blockIdx.x * BW + (threadIdx.x >> 6));
    if (wv >= n_chunks) return;
    const int kvh = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int32_t* strow = steps + (long long) qi * kStepCount;
    const int n_ids = *(const STRATA_QSA_CAS int32_t*) (strow + kStepWidth);
    const int c0 = wv * kCH;
    const int cell = c0 + l;
    float* ml_kv = ml_base + (long long) qi * stride + (long long) kvh * kG * n_chunks * 2;
    const long long mstep = (long long) n_chunks * 2;
    if (c0 >= n_ids) {
        if (l == 0) {
#pragma unroll
            for (int h = 0; h < kG; ++h) *reinterpret_cast<float2*>(ml_kv + h * mstep + wv * 2) = make_float2(-FLT_MAX, 0.0f);
        }
        return;
    }
    long long row = -1;
    if (cell < n_ids) {
        const int32_t* idrow = ids + (long long) qi * cap;
        const int id = idrow[cell];
        const long long page = (long long) page_table[id >> 2];
        if (page >= 0) row = (page * kKV + kvh) * 4 + (id & 3);
    }
    int32_t* rows_kv = row_base + (long long) qi * stride + (long long) kvh * n_keys;
    rows_kv[cell] = row >= 0 ? (int32_t) (row * kHD) : 0;
    float tot[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) tot[h] = 0.0f;
    if (row >= 0) {
        const uint2 sraw = *reinterpret_cast<const uint2*>(k_scale + row * kNSC);
        const float sc[4] = {__half2float(__ushort_as_half((uint16_t) (sraw.x & 0xffffu))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.x >> 16))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.y & 0xffffu))),
                             __half2float(__ushort_as_half((uint16_t) (sraw.y >> 16)))};
        const uint8_t* krow = reinterpret_cast<const uint8_t*>(k_q + row * kHD);
        const STRATA_QSA_CAS uint32_t* qw_base =
            (const STRATA_QSA_CAS uint32_t*) (q8_words + (long long) qi * stride + (long long) kvh * (kG * kHD / 4));
        const STRATA_QSA_CAS float* qsp =
            (const STRATA_QSA_CAS float*) (qscale + (long long) qi * stride + (long long) kvh * (kG * kNSC));
        constexpr int R = PFD + 1;
        uint32_t raw[R][8];
#pragma unroll
        for (int p = 0; p < PFD; ++p) {
            const int hbn = p * 32;
            const uint4 r0 = *reinterpret_cast<const uint4*>(krow + hbn + 0);
            const uint4 r1 = *reinterpret_cast<const uint4*>(krow + hbn + 16);
            raw[p][0] = r0.x; raw[p][1] = r0.y; raw[p][2] = r0.z; raw[p][3] = r0.w;
            raw[p][4] = r1.x; raw[p][5] = r1.y; raw[p][6] = r1.z; raw[p][7] = r1.w;
        }
        int dot[kG];
#pragma unroll
        for (int h = 0; h < kG; ++h) dot[h] = 0;
#pragma unroll
        for (int hg = 0; hg < 8; ++hg) {
            const int nbg = hg + PFD;
            if (nbg < 8) {
                const int hbn = nbg * 32;
                const uint4 r0 = *reinterpret_cast<const uint4*>(krow + hbn + 0);
                const uint4 r1 = *reinterpret_cast<const uint4*>(krow + hbn + 16);
                uint32_t* rr = raw[nbg % R];
                rr[0] = r0.x; rr[1] = r0.y; rr[2] = r0.z; rr[3] = r0.w;
                rr[4] = r1.x; rr[5] = r1.y; rr[6] = r1.z; rr[7] = r1.w;
            }
            uint32_t qw[kG][8];
#pragma unroll
            for (int p = 0; p < kG / 2; ++p) {
                const qsa_u16 v = *(const STRATA_QSA_CAS qsa_u16*) (qw_base + hg * 64 + p * 16);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    qw[2 * p][j] = v[j];
                    qw[2 * p + 1][j] = v[8 + j];
                }
            }
            const uint32_t* kr = raw[hg % R];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t kw = kr[w];
#pragma unroll
                for (int h = 0; h < kG; ++h)
                    dot[h] = __builtin_amdgcn_sdot4((int) kw, (int) qw[h][w], dot[h], false);
            }
            if (hg & 1) {
                const int g = hg >> 1;
                float qs[kG];
#pragma unroll
                for (int h = 0; h < kG; ++h) qs[h] = qsp[h * kNSC + g];
#pragma unroll
                for (int h = 0; h < kG; ++h) {
                    tot[h] = fmaf((float) dot[h] * qs[h], sc[g], tot[h]);
                    dot[h] = 0;
                }
            }
        }
    }
    float* e_kv = e_base + (long long) qi * stride + (long long) kvh * n_keys * kG;
    const bool valid = row >= 0;
    float x[kG], mx[kG], sum[kG], ev[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) x[h] = valid ? tot[h] * scale : -FLT_MAX;
#pragma unroll
    for (int h = 0; h < kG; ++h) mx[h] = x[h];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1)
#pragma unroll
        for (int h = 0; h < kG; ++h) mx[h] = fmaxf(mx[h], __shfl_xor(mx[h], o, 64));
#pragma unroll
    for (int h = 0; h < kG; ++h) ev[h] = (valid && mx[h] != -FLT_MAX) ? __expf(x[h] - mx[h]) : 0.0f;
#pragma unroll
    for (int h = 0; h < kG; ++h) sum[h] = ev[h];
#pragma unroll
    for (int o = 32; o > 0; o >>= 1)
#pragma unroll
        for (int h = 0; h < kG; ++h) sum[h] += __shfl_xor(sum[h], o, 64);
#pragma unroll
    for (int h = 0; h < kG; ++h)
        if (l == 0) *reinterpret_cast<float2*>(ml_kv + h * mstep + wv * 2) = make_float2(mx[h], sum[h]);
    float* ep = e_kv + (long long) cell * kG;
    *reinterpret_cast<float4*>(ep) = make_float4(ev[0], ev[1], ev[2], ev[3]);
    *reinterpret_cast<float4*>(ep + 4) = make_float4(ev[4], ev[5], ev[6], ev[7]);
}

// ---------------------------------------------------------------------------------------------------------------------
// w kernel: global max, chunk weights, denominator (one wave per (query, KV head, head))
// ---------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(64) w_kernel(const float* __restrict__ ml_base, float* __restrict__ wd_base,
                                               int n_chunks, long long stride) {
    const int c = (int) threadIdx.x;
    const int row_id = (int) blockIdx.x;
    const int qi = row_id / (kKV * kG);
    const int hh = row_id - qi * (kKV * kG);
    const int kvh = hh / kG, h = hh - kvh * kG;
    const float* ml_row = ml_base + (long long) qi * stride + ((long long) kvh * kG + h) * n_chunks * 2;
    float m = -FLT_MAX, l = 0.0f;
    if (c < n_chunks) {
        m = ml_row[c * 2 + 0];
        l = ml_row[c * 2 + 1];
    }
    const float M = wave_max64(m);
    float w = 0.0f, wl = 0.0f;
    if (c < n_chunks && m != -FLT_MAX && M != -FLT_MAX) {
        w = __expf(m - M);
        wl = w * l;
    }
    const float den = wave_sum64(wl);
    float* wd_row = wd_base + (long long) qi * stride + (long long) kvh * (n_chunks + 1) * kG;
    if (c < n_chunks) wd_row[(long long) c * kG + h] = w;
    if (c == 0) wd_row[(long long) n_chunks * kG + h] = den;
}

// ---------------------------------------------------------------------------------------------------------------------
// v kernel: values, chunk fold, split partial numerator (one wave per (query, KV head, split))
// ---------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(64) v_kernel(
    const int8_t* __restrict__ v_q, const uint16_t* __restrict__ v_scale, const int32_t* __restrict__ rows_base,
    const float* __restrict__ e_base, const float* __restrict__ wd_base, float* __restrict__ part_base,
    const int32_t* __restrict__ steps, int n_chunks, int n_keys, long long stride, int n_splits) {
    const int sp = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int qi = (int) blockIdx.z;
    const int l = (int) threadIdx.x;
    const int d0 = 4 * l;
    const int grp = d0 >> 6;
    const int32_t* strow = steps + (long long) qi * kStepCount;
    const int n_ids = *(const STRATA_QSA_CAS int32_t*) (strow + kStepWidth);
    const int n_active = (n_ids + kCH - 1) / kCH;
    const int32_t* rows_kv = rows_base + (long long) qi * stride + (long long) kvh * n_keys;
    const float* e_kv = e_base + (long long) qi * stride + (long long) kvh * n_keys * kG;
    const float* wd_kv = wd_base + (long long) qi * stride + (long long) kvh * (n_chunks + 1) * kG;
    // keep the buffer bases uniform (scalar registers) and add a 32-bit per-lane offset, so each load can use
    // the scalar-base + 32-bit-vector-offset form instead of a 64-bit address add per key
    const uint8_t* vq_base = reinterpret_cast<const uint8_t*>(v_q);
    const uint8_t* vs_base = reinterpret_cast<const uint8_t*>(v_scale);
    const uint32_t d0_u = (uint32_t) d0;
    const uint32_t sc_lane = (uint32_t) (2 * grp);
    __shared__ int2 srow[kCH];
    __shared__ float se[kCH * kG];
    float num[kG][4];
#pragma unroll
    for (int h = 0; h < kG; ++h) {
        num[h][0] = num[h][1] = num[h][2] = num[h][3] = 0.0f;
    }
    for (int chunk = sp; chunk < n_active; chunk += n_splits) {
        const int c0 = chunk * kCH;
        const STRATA_QSA_CAS float* wp = (const STRATA_QSA_CAS float*) (wd_kv + (long long) chunk * kG);
        const qsa_f4 w0 = *(const STRATA_QSA_CAS qsa_f4*) (wp);
        const qsa_f4 w1 = *(const STRATA_QSA_CAS qsa_f4*) (wp + 4);
        const float wc[kG] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        {
            const int cell = c0 + l;
            const int qoff = rows_kv[cell];
            srow[l] = make_int2(qoff, qoff >> 5);
            const float4 e0 = *reinterpret_cast<const float4*>(e_kv + (long long) cell * kG);
            const float4 e1 = *reinterpret_cast<const float4*>(e_kv + (long long) cell * kG + 4);
            *reinterpret_cast<float4*>(se + l * kG) =
                make_float4(e0.x * wc[0], e0.y * wc[1], e0.z * wc[2], e0.w * wc[3]);
            *reinterpret_cast<float4*>(se + l * kG + 4) =
                make_float4(e1.x * wc[4], e1.y * wc[5], e1.z * wc[6], e1.w * wc[7]);
        }
        __syncthreads();
        // 8 keys of V per group; the next group's first four keys are prefetched a whole group ahead so the
        // first key's V load is never exposed at the top of a group (still 3 waves/SIMD)
        uint32_t pv[4], ps[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int2 r0 = srow[u];
            pv[u] = *reinterpret_cast<const uint32_t*>(vq_base + ((uint32_t) r0.x + d0_u));
            ps[u] = (uint32_t) *reinterpret_cast<const uint16_t*>(vs_base + ((uint32_t) r0.y + sc_lane));
        }
        // each key's 8 e values are double buffered so the next key's LDS reads are issued while the
        // current key's 32 FMAs run.
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            uint32_t vr[8], sc[8];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                vr[u] = pv[u];
                sc[u] = ps[u];
            }
#pragma unroll
            for (int u = 4; u < 8; ++u) {
                const int2 ro = srow[g * 8 + u];
                const uint32_t o_v = (uint32_t) ro.x + d0_u;
                const uint32_t o_s = (uint32_t) ro.y + sc_lane;
                vr[u] = *reinterpret_cast<const uint32_t*>(vq_base + o_v);
                sc[u] = (uint32_t) *reinterpret_cast<const uint16_t*>(vs_base + o_s);
            }
            if (g + 1 < 8) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int2 r0 = srow[(g + 1) * 8 + u];
                    pv[u] = *reinterpret_cast<const uint32_t*>(vq_base + ((uint32_t) r0.x + d0_u));
                    ps[u] = (uint32_t) *reinterpret_cast<const uint16_t*>(vs_base + ((uint32_t) r0.y + sc_lane));
                }
            }
            asm volatile("" ::: "memory");
            float4 ea = *reinterpret_cast<const float4*>(se + (g * 8) * kG);
            float4 eb = *reinterpret_cast<const float4*>(se + (g * 8) * kG + 4);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                float4 na, nb;
                if (u + 1 < 8) {
                    const int jn = g * 8 + u + 1;
                    na = *reinterpret_cast<const float4*>(se + jn * kG);
                    nb = *reinterpret_cast<const float4*>(se + jn * kG + 4);
                }
                const float vs = __half2float(__ushort_as_half((uint16_t) sc[u]));
                const float v0 = (float) (int8_t) vr[u] * vs;
                const float v1 = (float) (int8_t) (vr[u] >> 8) * vs;
                const float v2 = (float) (int8_t) (vr[u] >> 16) * vs;
                const float v3 = (float) (int8_t) (vr[u] >> 24) * vs;
                num[0][0] = fmaf(ea.x, v0, num[0][0]); num[0][1] = fmaf(ea.x, v1, num[0][1]);
                num[0][2] = fmaf(ea.x, v2, num[0][2]); num[0][3] = fmaf(ea.x, v3, num[0][3]);
                num[1][0] = fmaf(ea.y, v0, num[1][0]); num[1][1] = fmaf(ea.y, v1, num[1][1]);
                num[1][2] = fmaf(ea.y, v2, num[1][2]); num[1][3] = fmaf(ea.y, v3, num[1][3]);
                num[2][0] = fmaf(ea.z, v0, num[2][0]); num[2][1] = fmaf(ea.z, v1, num[2][1]);
                num[2][2] = fmaf(ea.z, v2, num[2][2]); num[2][3] = fmaf(ea.z, v3, num[2][3]);
                num[3][0] = fmaf(ea.w, v0, num[3][0]); num[3][1] = fmaf(ea.w, v1, num[3][1]);
                num[3][2] = fmaf(ea.w, v2, num[3][2]); num[3][3] = fmaf(ea.w, v3, num[3][3]);
                num[4][0] = fmaf(eb.x, v0, num[4][0]); num[4][1] = fmaf(eb.x, v1, num[4][1]);
                num[4][2] = fmaf(eb.x, v2, num[4][2]); num[4][3] = fmaf(eb.x, v3, num[4][3]);
                num[5][0] = fmaf(eb.y, v0, num[5][0]); num[5][1] = fmaf(eb.y, v1, num[5][1]);
                num[5][2] = fmaf(eb.y, v2, num[5][2]); num[5][3] = fmaf(eb.y, v3, num[5][3]);
                num[6][0] = fmaf(eb.z, v0, num[6][0]); num[6][1] = fmaf(eb.z, v1, num[6][1]);
                num[6][2] = fmaf(eb.z, v2, num[6][2]); num[6][3] = fmaf(eb.z, v3, num[6][3]);
                num[7][0] = fmaf(eb.w, v0, num[7][0]); num[7][1] = fmaf(eb.w, v1, num[7][1]);
                num[7][2] = fmaf(eb.w, v2, num[7][2]); num[7][3] = fmaf(eb.w, v3, num[7][3]);
                ea = na; eb = nb;
            }
        }
        __syncthreads();
    }
    float* po = part_base + (long long) qi * stride + ((long long) kvh * n_splits + sp) * kG * kHD + d0;
#pragma unroll
    for (int h = 0; h < kG; ++h) {
        *reinterpret_cast<float4*>(po + h * kHD) = make_float4(num[h][0], num[h][1], num[h][2], num[h][3]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// merge: sum the splits' numerators, divide by den, write attn (one 64-thread wave per (query, KV head, head);
// lane t handles 4 consecutive dims with 16-byte loads/stores)
// ---------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(64) merge_kernel(const float* __restrict__ part_base,
                                                   const float* __restrict__ wd_base, float* __restrict__ attn,
                                                   int n_chunks, long long stride, int n_splits) {
    const int w = (int) blockIdx.x;
    const int kvh = w >> 3;
    const int h = w & 7;
    const int qi = (int) blockIdx.y;
    const int d0 = (int) threadIdx.x * 4;
    const float* wd_kv = wd_base + (long long) qi * stride + (long long) kvh * (n_chunks + 1) * kG;
    const float* ps = part_base + (long long) qi * stride + (long long) kvh * n_splits * kG * kHD +
                      (long long) h * kHD + d0;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const long long pstep = (long long) kG * kHD;
    int s = 0;
    // four splits in flight at a time (ascending s order preserved so the sum is bit-identical)
    for (; s + 4 <= n_splits; s += 4) {
        const float4 v0 = *reinterpret_cast<const float4*>(ps + (long long) (s + 0) * pstep);
        const float4 v1 = *reinterpret_cast<const float4*>(ps + (long long) (s + 1) * pstep);
        const float4 v2 = *reinterpret_cast<const float4*>(ps + (long long) (s + 2) * pstep);
        const float4 v3 = *reinterpret_cast<const float4*>(ps + (long long) (s + 3) * pstep);
        acc.x += v0.x; acc.y += v0.y; acc.z += v0.z; acc.w += v0.w;
        acc.x += v1.x; acc.y += v1.y; acc.z += v1.z; acc.w += v1.w;
        acc.x += v2.x; acc.y += v2.y; acc.z += v2.z; acc.w += v2.w;
        acc.x += v3.x; acc.y += v3.y; acc.z += v3.z; acc.w += v3.w;
    }
    for (; s < n_splits; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(ps + (long long) s * pstep);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const float den = wd_kv[(long long) n_chunks * kG + h];
    float4 out;
    out.x = den > 0.0f ? acc.x / den : 0.0f;
    out.y = den > 0.0f ? acc.y / den : 0.0f;
    out.z = den > 0.0f ? acc.z / den : 0.0f;
    out.w = den > 0.0f ? acc.w / den : 0.0f;
    *reinterpret_cast<float4*>(attn + ((long long) qi * (kKV * kG) + kvh * kG + h) * kHD + d0) = out;
}

// ---------------------------------------------------------------------------------------------------------------------
// host launch (env-gated, geometry-gated)
// ---------------------------------------------------------------------------------------------------------------------
inline bool try_launch(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap,
                       const QsaShapes& s, float* scratch, float* attn, int64_t n_q, cudaStream_t st) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GFX906_QSA_PA");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (!on) return false;
    static const int min_nq = [] {
        const char* v = std::getenv("STRATA_GFX906_QSA_PA_MIN_NQ");
        return (v && v[0]) ? std::atoi(v) : 8;
    }();
    static const bool e_fast = [] {
        const char* v = std::getenv("STRATA_GFX906_QSA_PA_E_FAST");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    static const bool q8_env = [] {
        const char* v = std::getenv("STRATA_GFX906_QSA_PA_Q8");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (n_q < min_nq || n_q > 65535) return false;
    if (s.head_dim != kHD || s.n_head != kKV * kG || s.n_head_kv != kKV || s.page_size != 4) return false;
    if (!p.k_q || !p.v_q || !p.k_scale || !p.v_scale || !p.page_table) return false;
    if (p.k_pool || p.v_pool || p.k_q4 || p.v_q4) return false;
    if (qsa_pools_fp8(p)) return false;
    const int n_chunks = (int) ((cap + kCH - 1) / kCH);
    const int n_keys = n_chunks * kCH;
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const long long base_used = (long long) kKV * ((long long) n_keys * kG + (long long) kG * n_chunks * 2 +
                                                   (long long) (n_chunks + 1) * kG + n_keys);
    const long long part_one = (long long) kKV * kG * kHD;
    constexpr long long kQ8Words = (long long) kKV * kG * (kHD / 4);
    constexpr long long kQScaleFloats = (long long) kKV * kG * kNSC;
    // quantized-q path needs 64-byte alignment for the 64-byte scalar q loads; scratch stride is a multiple of
    // 16 floats (chunks * 4128 + 64) and base_used is a multiple of 16 floats, so both regions are 64-byte aligned.
    const bool use_q8 = q8_env && (stride % 16 == 0);
    long long part_off = base_used;
    long long q8_off = base_used;
    if (use_q8) {
        q8_off = (base_used + 15) & ~15LL;
        part_off = (q8_off + kQ8Words + kQScaleFloats + 15) & ~15LL;
    }
    if (stride - part_off < part_one) return false;
    const int max_splits = (int) std::min<long long>(32, (stride - part_off) / part_one);
    int best_s = 1;
    long long best_cost = 1LL << 60;
    // the v kernel runs 3 waves per SIMD (71 VGPR, 32 SGPR), so a round holds 3x the SIMD count in waves
    constexpr long long kVSlots = (long long) kSimdSlots * 3;
    for (int sp = 1; sp <= max_splits; ++sp) {
        const long long waves = n_q * kKV * sp;
        const long long rounds = (waves + kVSlots - 1) / kVSlots;
        const long long chunks_per_wave = (n_chunks + sp - 1) / sp;
        const long long cost = rounds * chunks_per_wave * 64 + (long long) sp * 8;
        if (cost < best_cost) {
            best_cost = cost;
            best_s = sp;
        }
    }
    const float scale = 1.0f / sqrtf((float) kHD);
    float* e_base = scratch;
    float* ml_base = e_base + (long long) kKV * n_keys * kG;
    float* wd_base = ml_base + (long long) kKV * kG * n_chunks * 2;
    int32_t* row_base = reinterpret_cast<int32_t*>(wd_base + (long long) kKV * (n_chunks + 1) * kG);
    float* part_base = reinterpret_cast<float*>(row_base + (long long) kKV * n_keys);
    if (use_q8) part_base = scratch + part_off;
    constexpr int BW = 3;
    const dim3 egrid((unsigned) ((n_chunks + BW - 1) / BW), (unsigned) kKV, (unsigned) n_q);
    if (use_q8) {
        uint32_t* q8_words = reinterpret_cast<uint32_t*>(scratch + q8_off);
        float* qscale = scratch + q8_off + kQ8Words;
        const dim3 qgrid((unsigned) kG, (unsigned) kKV, (unsigned) n_q);
        quantize_q8_kernel<<<qgrid, dim3(64), 0, st>>>(q, q8_words, qscale, stride);
        e_kernel_q8<BW><<<egrid, dim3(64 * BW), 0, st>>>(q8_words, qscale, p.k_q, p.k_scale, p.page_table, ids,
                                                        steps, e_base, ml_base, row_base, n_chunks, n_keys,
                                                        (int) cap, stride, scale);
    } else if (e_fast) {
        e_kernel<BW, true><<<egrid, dim3(64 * BW), 0, st>>>(q, p.k_q, p.k_scale, p.page_table, ids, steps, e_base,
                                                           ml_base, row_base, n_chunks, n_keys, (int) cap, stride,
                                                           scale);
    } else {
        e_kernel<BW, false><<<egrid, dim3(64 * BW), 0, st>>>(q, p.k_q, p.k_scale, p.page_table, ids, steps, e_base,
                                                            ml_base, row_base, n_chunks, n_keys, (int) cap, stride,
                                                            scale);
    }
    const unsigned wrows = (unsigned) (n_q * (kKV * kG));
    w_kernel<<<wrows, dim3(64), 0, st>>>(ml_base, wd_base, n_chunks, stride);
    const dim3 vgrid((unsigned) best_s, (unsigned) kKV, (unsigned) n_q);
    v_kernel<<<vgrid, dim3(64), 0, st>>>(p.v_q, p.v_scale, row_base, e_base, wd_base, part_base, steps, n_chunks,
                                         n_keys, stride, best_s);
    const dim3 mgrid((unsigned) (kKV * kG), (unsigned) n_q);
    merge_kernel<<<mgrid, dim3(64), 0, st>>>(part_base, wd_base, attn, n_chunks, stride, best_s);
    return true;
}

}  // namespace gfx906_qsa_pa
}  // namespace strata::kernels
