// Cleanroom Standalone Exhaustive Accuracy, Zero-Spill & Real-Silicon Benchmark Harness
// for ALL 5 ARCH-2 / ARCH-3 / ARCH-5 / ARCH-8 / ARCH-9 Hy4.1-Flash CUDA Addon Modules.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

#include "own/act_quant.cuh"
#include "own/dense_packed_hc_v2.cuh"
#include "own/mla_indexer_v2.cuh"
#include "strata/hy4flash_gguf/engram_prefetch_v2.hpp"
#include "strata/hy4flash_gguf/ep2_latent_split.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/zipf_profile.hpp"
#include "strata/io/direct_io_queue.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace iqtab_test {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_test

using namespace strata::hy4_flash;
using namespace strata::hy4_flash::own;

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x,          \
                         cudaGetErrorString(e_));                                             \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

int g_pass = 0;
int g_fail = 0;

void record(const char* name, bool ok, const char* detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("  [PASS] %-44s %s\n", name, detail);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %-44s %s\n", name, detail);
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return (na == nb) ? 1.0 : 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

uint64_t exact_bit_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    uint64_t bad = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++bad;
    }
    return bad;
}

template <class Fn>
float bench_ms(cudaStream_t st, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(st));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return ms / static_cast<float>(iters);
}

// Host Rule-E activation image quantizer matching own::quantize_act layout verbatim.
std::vector<uint8_t> build_rule_e_act_image(const std::vector<float>& x, int n_in, int ncols) {
    const std::size_t rb = act_row_size(n_in);
    const std::size_t dsz = row_dsz(n_in);
    const int nb = n_in / 32;
    std::vector<uint8_t> buf(static_cast<std::size_t>(ncols) * rb, 0u);
    for (int c = 0; c < ncols; ++c) {
        uint8_t* col = buf.data() + static_cast<std::size_t>(c) * rb;
        for (int b = 0; b < nb; ++b) {
            ActBlock blk{};
            quantize_act_block(x.data() + static_cast<std::size_t>(c) * n_in + b * 32, &blk);
            std::memcpy(col + b * 32, blk.q, 32);
            std::memcpy(col + n_in + b * 4, &blk.d, 4);
            std::memcpy(col + n_in + dsz + b * 4, &blk.s, 4);
        }
    }
    return buf;
}

// Host E4M3FN encode/decode matching Hy4.1 attention.cu decode_e4m3_dev.
float host_decode_e4m3(uint8_t c) {
    const int sign = (c >> 7) & 1;
    const int exp = (c >> 3) & 0xF;
    const int mant = c & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    const float v = (exp == 0) ? std::ldexp(static_cast<float>(mant), -9)
                               : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    return sign ? -v : v;
}

uint8_t host_encode_e4m3(float x) {
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = std::fabs(x);
    if (ax == 0.0f) return sign;
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    // Brute-force nearest of 126 positive finite codes (fast, exact, used only in test data gen).
    uint8_t best = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint8_t code = 0; code < 127; ++code) {
        const float v = host_decode_e4m3(code);
        const float err = std::fabs(v - ax);
        if (err < best_err) { best_err = err; best = code; }
    }
    return static_cast<uint8_t>(sign | best);
}

// ---------------------------------------------------------------------------------------------------------------
// Legacy Baseline Kernels (for exact apples-to-apples real-silicon speedup comparison!)
// ---------------------------------------------------------------------------------------------------------------

// Baseline 1: Hy4.1 scalar unsplit FP8 fallback (`attention.cu:2184 mla_fp8_attend_fallback_k`).
__device__ __forceinline__ float base_decode_e4m3(uint8_t c) {
    const int sign = (c >> 7) & 1;
    const int exp = (c >> 3) & 0xF;
    const int mant = c & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    const float v = (exp == 0) ? ldexpf(static_cast<float>(mant), -9)
                               : ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    return sign ? -v : v;
}

__global__ void __launch_bounds__(256) k_base_mla_fp8_scalar(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    const uint8_t* __restrict__ kv_codes, const float* __restrict__ kv_scales,
    const float* __restrict__ sinks, int n_head, int n_tok, int n_kv,
    const int32_t* __restrict__ q_pos, int causal_window, float kq_scale,
    const int32_t* __restrict__ sel_list, int n_sel, float* __restrict__ latent) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_head * n_tok) return;
    const int h = row / n_tok;
    const int t = row - h * n_tok;
    const int tid = static_cast<int>(threadIdx.x);
    const int qp = q_pos ? q_pos[t] : (n_kv - n_tok + t);
    const float* ql = q_absorbed + (static_cast<std::size_t>(h) * n_tok + t) * 512;
    const float* qr = q_pe + (static_cast<std::size_t>(t) * n_head + h) * 64;

    __shared__ float s_dot[8], s_scale_old, s_w, s_m, s_l;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (tid == 0) {
        s_m = sinks ? sinks[h] : -1e30f;
        s_l = sinks ? 1.0f : 0.0f;
    }
    __syncthreads();
    const int count = (sel_list && n_sel > 0) ? n_sel : n_kv;
    for (int i = 0; i < count; ++i) {
        const int j = (sel_list && n_sel > 0) ? sel_list[t * n_sel + i] : i;
        if (j < 0 || j >= n_kv || j > qp) continue;
        if (causal_window > 0 && (qp - j) >= causal_window) continue;
        const uint8_t* crow = kv_codes + static_cast<std::size_t>(j) * 576;
        const float sc = kv_scales[j];
        float part = fmaf(ql[tid], base_decode_e4m3(crow[tid]) * sc,
                          fmaf(ql[tid + 256], base_decode_e4m3(crow[tid + 256]) * sc, 0.0f));
        if (tid < 64) part = fmaf(qr[tid], base_decode_e4m3(crow[512 + tid]) * sc, part);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xFFFFFFFFu, part, o);
        if ((tid & 31) == 0) s_dot[tid >> 5] = part;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += s_dot[w];
            const float score = dot * kq_scale;
            const float m_new = fmaxf(s_m, score);
            const float alpha = (s_l > 0.0f) ? expf(s_m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            s_l = s_l * alpha + w;
            s_m = m_new;
            s_scale_old = alpha;
            s_w = w;
        }
        __syncthreads();
        const float alpha = s_scale_old, w_sc = s_w * sc;
        acc0 = fmaf(w_sc, base_decode_e4m3(crow[tid]), acc0 * alpha);
        acc1 = fmaf(w_sc, base_decode_e4m3(crow[tid + 256]), acc1 * alpha);
        __syncthreads();
    }
    const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    float* dst = latent + (static_cast<std::size_t>(h) * n_tok + t) * 512;
    dst[tid] = acc0 * inv_l;
    dst[tid + 256] = acc1 * inv_l;
}

// Baseline 2: Hy4.1 4-pass 256-bin scalar `select_fast_k` (`indexer.cu:650`).
__device__ __forceinline__ int base_excl_scan256(int val, int tid, int* warp_tot) {
    const int lane = tid & 31, warp = tid >> 5;
    int v = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) warp_tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? warp_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += n;
        }
        if (lane < 8) warp_tot[lane] = wt;
    }
    __syncthreads();
    return (v + (warp > 0 ? warp_tot[warp - 1] : 0)) - val;
}

__global__ void __launch_bounds__(256) k_base_select_fast(
    const float* __restrict__ score, int32_t* __restrict__ sel,
    int pool_stride, int n_sel, int kpool, int n_keep,
    const int32_t* __restrict__ q_pos, bool select_tail) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* sc = score + static_cast<std::size_t>(t) * pool_stride;
    int32_t* out = sel + static_cast<std::size_t>(t) * n_sel;
    const int pos = q_pos[t];
    const int nv = select_tail ? (pos / kpool) : ((pos + 1) / kpool);
    const int keep = min(nv, n_keep);
    if (nv <= n_keep || keep <= 0) {
        for (int j = tid; j < n_keep * kpool; j += 256) out[j] = (j < keep * kpool) ? j : -1;
        if (select_tail) {
            const int n_tail = pos % kpool + 1;
            const int tail_start = kpool * (pos / kpool);
            for (int k = tid; k < kpool; k += 256) out[n_keep * kpool + k] = (k < n_tail) ? (tail_start + k) : -1;
        }
        return;
    }
    auto key = [](float f) -> unsigned {
        const unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    __shared__ int hist[256], warp_tot[8], s_chosen, s_gt_above;
    unsigned prefix = 0u;
    int rem = keep;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        hist[tid] = 0;
        __syncthreads();
        for (int j = tid; j < nv; j += 256) {
            const unsigned k = key(sc[j]);
            if (pass == 0 || (k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        const int val = hist[bin];
        const int excl = base_excl_scan256(val, tid, warp_tot);
        if (excl < rem && excl + val >= rem) { s_chosen = bin; s_gt_above = excl; }
        __syncthreads();
        prefix |= static_cast<unsigned>(s_chosen) << shift;
        rem -= s_gt_above;
    }
    const unsigned cut = prefix;
    const int need_eq = rem;
    const int span = (nv + 255) / 256;
    const int jlo = tid * span, jhi = min(nv, jlo + span);
    int na = 0, ne = 0;
    for (int j = jlo; j < jhi; ++j) {
        const unsigned k = key(sc[j]);
        if (k > cut) ++na; else if (k == cut) ++ne;
    }
    const int ab_excl = base_excl_scan256(na, tid, warp_tot);
    __syncthreads();
    const int eq_excl = base_excl_scan256(ne, tid, warp_tot);
    int at = ab_excl + min(eq_excl, need_eq > 0 ? need_eq : 0);
    int erank = eq_excl;
    for (int j = jlo; j < jhi; ++j) {
        const unsigned k = key(sc[j]);
        bool take = (k > cut) || (k == cut && (erank++ < need_eq));
        if (take && at < keep) {
            for (int kk = 0; kk < kpool; ++kk) out[at * kpool + kk] = kpool * j + kk;
            ++at;
        }
    }
    __syncthreads();
    for (int s = keep * kpool + tid; s < n_keep * kpool; s += 256) out[s] = -1;
    if (select_tail) {
        const int n_tail = pos % kpool + 1;
        const int tail_start = kpool * (pos / kpool);
        for (int k = tid; k < kpool; k += 256) out[n_keep * kpool + k] = (k < n_tail) ? (tail_start + k) : -1;
    }
}

__device__ __forceinline__ int dp4a_test_compat(int a, int b, int c) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int a0 = static_cast<int8_t>(a & 0xFF), b0 = static_cast<int8_t>(b & 0xFF);
    const int a1 = static_cast<int8_t>((a >> 8) & 0xFF), b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int a2 = static_cast<int8_t>((a >> 16) & 0xFF), b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int a3 = static_cast<int8_t>((a >> 24) & 0xFF), b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
#endif
}

// Baseline 3: Raw 34-byte Q8_0 5-load / 4-funnelshift decode (`decode_mv.cu:177-194`).
template <int NC, int R>
__global__ void __launch_bounds__(128, 4) k_base_raw_q8_0(
    const char* __restrict__ w_raw, const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out, int ncols, std::size_t rowb) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int nchunk = (ncols + NC - 1) / NC;
    const int chunk = static_cast<int>(blockIdx.x) % nchunk;
    const int rblk = static_cast<int>(blockIdx.x) / nchunk;
    const int row0 = (rblk * 4 + warp) * R;
    if (row0 >= n_out) return;
    const int c0 = chunk * NC;
    const int nc = min(NC, ncols - c0);
    const char* xb = x_q8 + static_cast<std::size_t>(c0) * rowb;
    const int nb = n_in >> 5;
    const std::size_t wrow_b = static_cast<std::size_t>(nb) * 34u;
    const int part = lane & 1, bl = lane >> 1;
    float acc[R][NC] = {};
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            float dw[R];
            unsigned v[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const char* wp = w_raw + static_cast<std::size_t>(min(row0 + r, n_out - 1)) * wrow_b + 34 * b;
                dw[r] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(wp))));
                const char* a = wp + 2 + 16 * part;
                const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
                const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
                const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
                const unsigned w0 = __ldg(reinterpret_cast<const unsigned*>(base));
                const unsigned w1 = __ldg(reinterpret_cast<const unsigned*>(base + 4));
                const unsigned w2 = __ldg(reinterpret_cast<const unsigned*>(base + 8));
                const unsigned w3 = __ldg(reinterpret_cast<const unsigned*>(base + 12));
                const unsigned tl = __ldg(reinterpret_cast<const unsigned short*>(a + 14));
                v[r][0] = __funnelshift_r(w0, w1, sh);
                v[r][1] = __funnelshift_r(w1, w2, sh);
                v[r][2] = __funnelshift_r(w2, w3, sh);
                v[r][3] = __funnelshift_r(w3, tl, sh);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + static_cast<std::size_t>(j) * rowb;
                    const float da = __ldg(reinterpret_cast<const float*>(xc + n_in) + b);
                    const int4 av = __ldg(reinterpret_cast<const int4*>(xc + 32 * static_cast<std::size_t>(b) + 16 * part));
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int s = dp4a_test_compat(static_cast<int>(v[r][0]), av.x, 0);
                        s = dp4a_test_compat(static_cast<int>(v[r][1]), av.y, s);
                        s = dp4a_test_compat(static_cast<int>(v[r][2]), av.z, s);
                        s = dp4a_test_compat(static_cast<int>(v[r][3]), av.w, s);
                        acc[r][j] = __fmaf_rn(static_cast<float>(s), __fmul_rn(dw[r], da), acc[r][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float val = acc[r][j];
            val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
            val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
            val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
            val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
            val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
            if (lane == 0 && j < nc && row0 + r < n_out) {
                y[static_cast<std::size_t>(c0 + j) * n_out + row0 + r] = val;
            }
        }
    }
}

// Baseline 4: Raw global __ldg IQ2_XXS decode (`decode_mv.cu:795`).
template <int R>
__global__ void __launch_bounds__(128, 4) k_base_raw_iq2_xxs(
    const uint8_t* __restrict__ w_raw, const char* __restrict__ x_q8, float* __restrict__ y,
    int n_in, int n_out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * R;
    if (row0 >= n_out) return;
    const int nsb = n_in >> 8;
    const std::size_t wrow_b = static_cast<std::size_t>(nsb) * 66u;
    const int ib = lane & 7, sb_off = lane >> 3;
    float acc[R] = {};
    for (int sb = sb_off; sb < nsb; sb += 4) {
        const std::size_t blk_i = static_cast<std::size_t>(8 * sb + ib);
        const int4 xa0 = __ldg(reinterpret_cast<const int4*>(x_q8 + blk_i * 32));
        const int4 xa1 = __ldg(reinterpret_cast<const int4*>(x_q8 + blk_i * 32 + 16));
        const float da = __ldg(reinterpret_cast<const float*>(x_q8 + n_in) + blk_i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w_raw + static_cast<std::size_t>(min(row0 + r, n_out - 1)) * wrow_b + sb * 66;
            const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float d = __half2float(__ushort_as_half(d_bits));
            const uint8_t* gp = blk + 2 + ib * 8;
            const uint32_t aux = static_cast<uint32_t>(gp[4]) | (static_cast<uint32_t>(gp[5]) << 8) |
                                 (static_cast<uint32_t>(gp[6]) << 16) | (static_cast<uint32_t>(gp[7]) << 24);
            const float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, static_cast<float>(aux >> 28))), 0.25f);
            int isum = 0;
            auto apply = [](uint32_t g, uint32_t sn) -> int {
                const uint32_t m01 = ((sn & 0xFu) * 0x00204081u) & 0x01010101u;
                return static_cast<int>((g ^ (m01 * 0xFFu)) + m01);
            };
            const uint64_t g0 = __ldg(&iqtab_test::iq2xxs_grid[gp[0]]);
            const uint64_t g1 = __ldg(&iqtab_test::iq2xxs_grid[gp[1]]);
            const uint64_t g2 = __ldg(&iqtab_test::iq2xxs_grid[gp[2]]);
            const uint64_t g3 = __ldg(&iqtab_test::iq2xxs_grid[gp[3]]);
            const uint32_t s0 = __ldg(&iqtab_test::ksigns_iq2xs[aux & 127u]);
            const uint32_t s1 = __ldg(&iqtab_test::ksigns_iq2xs[(aux >> 7) & 127u]);
            const uint32_t s2 = __ldg(&iqtab_test::ksigns_iq2xs[(aux >> 14) & 127u]);
            const uint32_t s3 = __ldg(&iqtab_test::ksigns_iq2xs[(aux >> 21) & 127u]);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g0), s0 & 0xFu), xa0.x, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g0 >> 32), s0 >> 4), xa0.y, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g1), s1 & 0xFu), xa0.z, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g1 >> 32), s1 >> 4), xa0.w, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g2), s2 & 0xFu), xa1.x, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g2 >> 32), s2 >> 4), xa1.y, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g3), s3 & 0xFu), xa1.z, isum);
            isum = dp4a_test_compat(apply(static_cast<uint32_t>(g3 >> 32), s3 >> 4), xa1.w, isum);
            acc[r] = __fmaf_rn(static_cast<float>(isum), __fmul_rn(db, da), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float val = acc[r];
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
        if (lane == 0 && row0 + r < n_out) y[row0 + r] = val;
    }
}

// ===============================================================================================================
// TEST SUITE 1: ARCH-3 (MLA Whole-Row TC + Ada/Ampere FP8 KV + Planar Q8 + Radix Top-K + Multi-Tok Pool)
// ===============================================================================================================
void test_arch3_mla_and_indexer(cudaStream_t st) {
    std::printf("\n=== [ARCH-3] Whole-Row TC MLA Prefill, Ada/Ampere FP8 KV, Planar Q8, Radix Top-K & Fused Pool ===\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // ---- 1A. Whole-Row TC MLA Prefill (F16 + FP8 + Sinks + SWA + Sparse) vs FP64 CPU reference ----
    {
        const int H = 32, T = 64, NKV = 512, R = 512, P = 64;
        const float kq_scale = 1.0f / std::sqrt(256.0f);
        std::vector<float> h_qa(H * T * R), h_qp(T * H * P), h_sinks(H);
        std::vector<float> h_kv_lat(NKV * R), h_kv_pe(NKV * P);
        std::vector<__half> h_kv_lat_f16(NKV * R), h_kv_pe_f16(NKV * P);
        std::vector<uint8_t> h_fp8_codes(NKV * (R + P));
        std::vector<float> h_fp8_scales(NKV);
        std::vector<int32_t> h_qpos(T);
        for (auto& v : h_qa) v = nd(rng);
        for (auto& v : h_qp) v = nd(rng);
        for (int h = 0; h < H; ++h) h_sinks[h] = -1.5f + 0.1f * h;
        for (int j = 0; j < NKV; ++j) {
            float amax = 0.0f;
            for (int d = 0; d < R; ++d) {
                float v = nd(rng);
                h_kv_lat_f16[j * R + d] = __float2half_rn(v);
                h_kv_lat[j * R + d] = __half2float(h_kv_lat_f16[j * R + d]);
                amax = std::max(amax, std::fabs(h_kv_lat[j * R + d]));
            }
            for (int d = 0; d < P; ++d) {
                float v = nd(rng);
                h_kv_pe_f16[j * P + d] = __float2half_rn(v);
                h_kv_pe[j * P + d] = __half2float(h_kv_pe_f16[j * P + d]);
                amax = std::max(amax, std::fabs(h_kv_pe[j * P + d]));
            }
            const float sc = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
            h_fp8_scales[j] = sc;
            for (int d = 0; d < R; ++d) h_fp8_codes[j * 576 + d] = host_encode_e4m3(h_kv_lat[j * R + d] / sc);
            for (int d = 0; d < P; ++d) h_fp8_codes[j * 576 + R + d] = host_encode_e4m3(h_kv_pe[j * P + d] / sc);
        }
        for (int t = 0; t < T; ++t) h_qpos[t] = NKV - T + t;

        // CPU exact reference (F16 cache, causal SWA window=256, with sinks)
        const int swa_win = 256;
        std::vector<float> ref_f16(H * T * R, 0.0f), ref_fp8(H * T * R, 0.0f);
        for (int h = 0; h < H; ++h) {
            for (int t = 0; t < T; ++t) {
                const int qp = h_qpos[t];
                const int j0 = std::max(0, qp - swa_win + 1);
                double mx16 = h_sinks[h], mx8 = h_sinks[h];
                std::vector<double> sc16(qp - j0 + 1), sc8(qp - j0 + 1);
                for (int j = j0; j <= qp; ++j) {
                    double dot16 = 0.0, dot8 = 0.0;
                    const float fsc = h_fp8_scales[j];
                    for (int d = 0; d < R; ++d) {
                        const double qv = h_qa[(h * T + t) * R + d];
                        dot16 += qv * h_kv_lat[j * R + d];
                        dot8 += qv * (host_decode_e4m3(h_fp8_codes[j * 576 + d]) * fsc);
                    }
                    for (int d = 0; d < P; ++d) {
                        const double qv = h_qp[(t * H + h) * P + d];
                        dot16 += qv * h_kv_pe[j * P + d];
                        dot8 += qv * (host_decode_e4m3(h_fp8_codes[j * 576 + R + d]) * fsc);
                    }
                    sc16[j - j0] = dot16 * kq_scale;
                    sc8[j - j0] = dot8 * kq_scale;
                    mx16 = std::max(mx16, sc16[j - j0]);
                    mx8 = std::max(mx8, sc8[j - j0]);
                }
                double den16 = std::exp(h_sinks[h] - mx16), den8 = std::exp(h_sinks[h] - mx8);
                std::vector<double> acc16(R, 0.0), acc8(R, 0.0);
                for (int j = j0; j <= qp; ++j) {
                    const double w16 = std::exp(sc16[j - j0] - mx16);
                    const double w8 = std::exp(sc8[j - j0] - mx8);
                    den16 += w16;
                    den8 += w8;
                    const double w8s = w8 * h_fp8_scales[j];
                    for (int d = 0; d < R; ++d) {
                        acc16[d] += w16 * h_kv_lat[j * R + d];
                        acc8[d] += w8s * host_decode_e4m3(h_fp8_codes[j * 576 + d]);
                    }
                }
                for (int d = 0; d < R; ++d) {
                    ref_f16[(h * T + t) * R + d] = static_cast<float>(acc16[d] / den16);
                    ref_fp8[(h * T + t) * R + d] = static_cast<float>(acc8[d] / den8);
                }
            }
        }

        float *d_qa, *d_qp, *d_sinks, *d_fp8_sc, *d_out;
        __half *d_lat16, *d_pe16;
        uint8_t* d_fp8_c;
        int32_t* d_qpos;
        CK(cudaMalloc(&d_qa, h_qa.size() * 4));
        CK(cudaMalloc(&d_qp, h_qp.size() * 4));
        CK(cudaMalloc(&d_sinks, h_sinks.size() * 4));
        CK(cudaMalloc(&d_lat16, h_kv_lat_f16.size() * 2));
        CK(cudaMalloc(&d_pe16, h_kv_pe_f16.size() * 2));
        CK(cudaMalloc(&d_fp8_c, h_fp8_codes.size()));
        CK(cudaMalloc(&d_fp8_sc, h_fp8_scales.size() * 4));
        CK(cudaMalloc(&d_qpos, h_qpos.size() * 4));
        CK(cudaMalloc(&d_out, h_qa.size() * 4));
        CK(cudaMemcpy(d_qa, h_qa.data(), h_qa.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_lat16, h_kv_lat_f16.data(), h_kv_lat_f16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pe16, h_kv_pe_f16.data(), h_kv_pe_f16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_fp8_c, h_fp8_codes.data(), h_fp8_codes.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_fp8_sc, h_fp8_scales.data(), h_fp8_scales.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qpos, h_qpos.data(), h_qpos.size() * 4, cudaMemcpyHostToDevice));

        MlaV2Args a{};
        a.q_absorbed = d_qa; a.q_pe = d_qp; a.kv_cmpr = d_lat16; a.k_pe = d_pe16; a.sinks = d_sinks;
        a.kv_format = kMlaV2FmtF16; a.n_head = H; a.n_tok = T; a.n_kv = NKV;
        a.q_pos = d_qpos; a.causal_window = swa_win; a.kq_scale = kq_scale; a.latent_out = d_out;
        bool ok_wr = mla_prefill_whole_row_tc(a, st);
        std::vector<float> got16(H * T * R);
        CK(cudaMemcpyAsync(got16.data(), d_out, got16.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos16 = cosine_sim(got16, ref_f16);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "cos=%.7f max_err=%.3e (0 split-KV, 0 merge)", cos16, max_abs_diff(got16, ref_f16));
        record("mla_prefill_whole_row_tc (F16 SWA+sinks)", ok_wr && cos16 >= 0.99995, msg);

        // FP8 Whole-Row Prefill + FP8 Split-KV Ada/Ampere v2 vs Scalar Fallback
        a.kv_cmpr = d_fp8_c; a.k_pe = d_fp8_sc; a.kv_format = kMlaV2FmtFp8;
        bool ok_wr8 = mla_prefill_whole_row_tc(a, st);
        std::vector<float> got8_wr(H * T * R);
        CK(cudaMemcpyAsync(got8_wr.data(), d_out, got8_wr.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos8_wr = cosine_sim(got8_wr, ref_fp8);
        std::snprintf(msg, sizeof(msg), "cos=%.7f max_err=%.3e", cos8_wr, max_abs_diff(got8_wr, ref_fp8));
        record("mla_prefill_whole_row_tc (FP8 SWA+sinks)", ok_wr8 && cos8_wr >= 0.99995, msg);

        // Now test Split-KV FP8 Attend v2 (n_split=16) vs Scalar Fallback on decode T=1 & verify T=8 @ NKV=4096!
        const int NKV_B = 4096;
        std::vector<uint8_t> h_fp8_big(NKV_B * 576);
        std::vector<float> h_sc_big(NKV_B);
        for (int j = 0; j < NKV_B; ++j) {
            h_sc_big[j] = 0.01f + 0.002f * static_cast<float>(j % 7);
            for (int d = 0; d < 576; ++d) h_fp8_big[j * 576 + d] = h_fp8_codes[(j % NKV) * 576 + d];
        }
        uint8_t* d_fp8_big; float *d_sc_big, *d_part, *d_pmd, *d_out_base, *d_out_v2;
        CK(cudaMalloc(&d_fp8_big, h_fp8_big.size()));
        CK(cudaMalloc(&d_sc_big, h_sc_big.size() * 4));
        const int n_sp = mla_fp8_v2_suggest_splits(32, 1, NKV_B);
        CK(cudaMalloc(&d_part, static_cast<std::size_t>(32) * 8 * n_sp * 512 * 4));
        CK(cudaMalloc(&d_pmd, static_cast<std::size_t>(32) * 8 * n_sp * 2 * 4));
        CK(cudaMalloc(&d_out_base, 32 * 8 * 512 * 4));
        CK(cudaMalloc(&d_out_v2, 32 * 8 * 512 * 4));
        CK(cudaMemcpy(d_fp8_big, h_fp8_big.data(), h_fp8_big.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc_big, h_sc_big.data(), h_sc_big.size() * 4, cudaMemcpyHostToDevice));

        for (int tv : {1, 8}) {
            std::vector<int32_t> qp_v(tv);
            for (int t = 0; t < tv; ++t) qp_v[t] = NKV_B - tv + t;
            CK(cudaMemcpy(d_qpos, qp_v.data(), tv * 4, cudaMemcpyHostToDevice));

            MlaV2Args fa{};
            fa.q_absorbed = d_qa; fa.q_pe = d_qp; fa.kv_cmpr = d_fp8_big; fa.k_pe = d_sc_big; fa.sinks = d_sinks;
            fa.kv_format = kMlaV2FmtFp8; fa.n_head = 32; fa.n_tok = tv; fa.n_kv = NKV_B;
            fa.q_pos = d_qpos; fa.causal_window = 0; fa.kq_scale = kq_scale;
            fa.part = d_part; fa.pmd = d_pmd; fa.n_split = 0; fa.latent_out = d_out_v2;

            bool ok_f = mla_fp8_attend_v2(fa, st);
            k_base_mla_fp8_scalar<<<static_cast<unsigned>(32 * tv), 256, 0, st>>>(
                d_qa, d_qp, d_fp8_big, d_sc_big, d_sinks, 32, tv, NKV_B, d_qpos, 0, kq_scale, nullptr, 0, d_out_base);
            std::vector<float> h_v2(32 * tv * 512), h_bs(32 * tv * 512);
            CK(cudaMemcpyAsync(h_v2.data(), d_out_v2, h_v2.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(h_bs.data(), d_out_base, h_bs.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const double cos_f = cosine_sim(h_v2, h_bs);

            const float ms_base = bench_ms(st, 3, 15, [&] {
                k_base_mla_fp8_scalar<<<static_cast<unsigned>(32 * tv), 256, 0, st>>>(
                    d_qa, d_qp, d_fp8_big, d_sc_big, d_sinks, 32, tv, NKV_B, d_qpos, 0, kq_scale, nullptr, 0, d_out_base);
            });
            const float ms_v2 = bench_ms(st, 5, 30, [&] { mla_fp8_attend_v2(fa, st); });
            std::snprintf(msg, sizeof(msg), "T=%d NKV=%d cos=%.7f base=%.3fms v2=%.3fms (%.2fx!)",
                          tv, NKV_B, cos_f, ms_base, ms_v2, ms_base / ms_v2);
            record(tv == 1 ? "mla_fp8_attend_v2 decode (T=1, 4K)" : "mla_fp8_attend_v2 verify (T=8, 4K)",
                   ok_f && cos_f >= 0.9999, msg);
        }

        // Planar Q8_0 multi-token sparse test (fixes SM120_KV_Q8 n_tok > 1)
        {
            const int tv = 8, n_sel = 256;
            std::vector<int8_t> h_q8c(NKV * 576);
            std::vector<__half> h_q8s(NKV * 18);
            std::vector<int32_t> h_sel(tv * n_sel);
            for (int j = 0; j < NKV; ++j) {
                for (int b = 0; b < 18; ++b) {
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float v = (b < 16) ? h_kv_lat[j * R + b * 32 + i] : h_kv_pe[j * P + (b - 16) * 32 + i];
                        amax = std::max(amax, std::fabs(v));
                    }
                    const __half dh = __float2half_rn(amax / 127.0f);
                    h_q8s[j * 18 + b] = dh;
                    const float d = __half2float(dh);
                    for (int i = 0; i < 32; ++i) {
                        const float v = (b < 16) ? h_kv_lat[j * R + b * 32 + i] : h_kv_pe[j * P + (b - 16) * 32 + i];
                        int q = (d > 0.0f) ? static_cast<int>(std::lrint(v / d)) : 0;
                        h_q8c[j * 576 + b * 32 + i] = static_cast<int8_t>(std::clamp(q, -127, 127));
                    }
                }
            }
            for (int t = 0; t < tv; ++t) {
                for (int i = 0; i < n_sel; ++i) h_sel[t * n_sel + i] = (i * 2) % (NKV - tv + t + 1);
            }
            std::vector<float> ref_q8(32 * tv * R, 0.0f);
            for (int h = 0; h < 32; ++h) {
                for (int t = 0; t < tv; ++t) {
                    double mx = h_sinks[h];
                    std::vector<double> scs(n_sel);
                    for (int i = 0; i < n_sel; ++i) {
                        const int j = h_sel[t * n_sel + i];
                        double dot = 0.0;
                        for (int d = 0; d < R; ++d) {
                            const float kv = h_q8c[j * 576 + d] * __half2float(h_q8s[j * 18 + (d >> 5)]);
                            dot += static_cast<double>(h_qa[(h * tv + t) * R + d]) * kv;
                        }
                        for (int d = 0; d < P; ++d) {
                            const float kv = h_q8c[j * 576 + R + d] * __half2float(h_q8s[j * 18 + 16 + (d >> 5)]);
                            dot += static_cast<double>(h_qp[(t * 32 + h) * P + d]) * kv;
                        }
                        scs[i] = dot * kq_scale;
                        mx = std::max(mx, scs[i]);
                    }
                    double den = std::exp(h_sinks[h] - mx);
                    std::vector<double> acc(R, 0.0);
                    for (int i = 0; i < n_sel; ++i) {
                        const int j = h_sel[t * n_sel + i];
                        const double w = std::exp(scs[i] - mx);
                        den += w;
                        for (int d = 0; d < R; ++d) {
                            const float kv = h_q8c[j * 576 + d] * __half2float(h_q8s[j * 18 + (d >> 5)]);
                            acc[d] += w * kv;
                        }
                    }
                    for (int d = 0; d < R; ++d) ref_q8[(h * tv + t) * R + d] = static_cast<float>(acc[d] / den);
                }
            }
            int8_t* d_q8c; __half* d_q8s; int32_t* d_sel;
            CK(cudaMalloc(&d_q8c, h_q8c.size()));
            CK(cudaMalloc(&d_q8s, h_q8s.size() * 2));
            CK(cudaMalloc(&d_sel, h_sel.size() * 4));
            CK(cudaMemcpy(d_q8c, h_q8c.data(), h_q8c.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_q8s, h_q8s.data(), h_q8s.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));

            MlaV2PlanarQ8Args qa{};
            qa.q_absorbed = d_qa; qa.q_pe = d_qp; qa.q8_codes = d_q8c; qa.q8_scales_f16 = d_q8s;
            qa.sinks = d_sinks; qa.n_head = 32; qa.n_tok = tv; qa.n_kv = NKV;
            qa.kq_scale = kq_scale; qa.sel_slots = d_sel; qa.n_sel = n_sel;
            qa.part = d_part; qa.pmd = d_pmd; qa.latent_out = d_out_v2;
            bool ok_q8 = mla_q8_planar_attend_v2(qa, st);
            std::vector<float> got_q8(32 * tv * R);
            CK(cudaMemcpyAsync(got_q8.data(), d_out_v2, got_q8.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const double cos_q8 = cosine_sim(got_q8, ref_q8);
            std::snprintf(msg, sizeof(msg), "T=8 sparse n_sel=256 cos=%.7f max_err=%.3e", cos_q8, max_abs_diff(got_q8, ref_q8));
            record("mla_q8_planar_attend_v2 (multi-tok sparse)", ok_q8 && cos_q8 >= 0.9999, msg);
            CK(cudaFree(d_q8c)); CK(cudaFree(d_q8s)); CK(cudaFree(d_sel));
        }

        // Prefill Whole-Row benchmark vs Split-KV (n_split=8) on T=128, NKV=2048!
        {
            const int T_b = 128, H_b = 32, NKV_b = 2048;
            float *d_qa_b, *d_qp_b, *d_out_b, *d_part_b, *d_pmd_b;
            int32_t* d_qp_pos;
            CK(cudaMalloc(&d_qa_b, static_cast<std::size_t>(H_b) * T_b * R * 4));
            CK(cudaMalloc(&d_qp_b, static_cast<std::size_t>(T_b) * H_b * P * 4));
            CK(cudaMalloc(&d_out_b, static_cast<std::size_t>(H_b) * T_b * R * 4));
            CK(cudaMalloc(&d_part_b, static_cast<std::size_t>(H_b) * T_b * 8 * R * 4));
            CK(cudaMalloc(&d_pmd_b, static_cast<std::size_t>(H_b) * T_b * 8 * 2 * 4));
            CK(cudaMalloc(&d_qp_pos, T_b * 4));
            std::vector<int32_t> qp_b(T_b);
            for (int t = 0; t < T_b; ++t) qp_b[t] = NKV_b - T_b + t;
            CK(cudaMemcpy(d_qp_pos, qp_b.data(), T_b * 4, cudaMemcpyHostToDevice));
            std::vector<float> h_qa_b(static_cast<std::size_t>(H_b) * T_b * R), h_qp_b(static_cast<std::size_t>(T_b) * H_b * P);
            for (std::size_t i = 0; i < h_qa_b.size(); ++i) h_qa_b[i] = h_qa[i % h_qa.size()];
            for (std::size_t i = 0; i < h_qp_b.size(); ++i) h_qp_b[i] = h_qp[i % h_qp.size()];
            CK(cudaMemcpy(d_qa_b, h_qa_b.data(), h_qa_b.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_qp_b, h_qp_b.data(), h_qp_b.size() * 4, cudaMemcpyHostToDevice));

            MlaV2Args wr_b{};
            wr_b.q_absorbed = d_qa_b; wr_b.q_pe = d_qp_b; wr_b.kv_cmpr = d_fp8_big; wr_b.k_pe = d_sc_big;
            wr_b.sinks = d_sinks; wr_b.kv_format = kMlaV2FmtFp8; wr_b.n_head = H_b; wr_b.n_tok = T_b;
            wr_b.n_kv = NKV_b; wr_b.q_pos = d_qp_pos; wr_b.causal_window = 0; wr_b.kq_scale = kq_scale;
            wr_b.latent_out = d_out_b;

            MlaV2Args sp_b = wr_b;
            sp_b.part = d_part_b; sp_b.pmd = d_pmd_b; sp_b.n_split = 8;

            const float ms_split8 = bench_ms(st, 3, 15, [&] { mla_fp8_attend_v2(sp_b, st); });
            const float ms_wr = bench_ms(st, 3, 15, [&] { mla_prefill_whole_row_tc(wr_b, st); });
            std::snprintf(msg, sizeof(msg), "T=128 NKV=2K split8+merge=%.3fms whole_row=%.3fms (%.2fx, 0 merge!)",
                          ms_split8, ms_wr, ms_split8 / ms_wr);
            record("mla_prefill_whole_row_tc prefill bench", ms_wr > 0.0f, msg);
            CK(cudaFree(d_qa_b)); CK(cudaFree(d_qp_b)); CK(cudaFree(d_out_b));
            CK(cudaFree(d_part_b)); CK(cudaFree(d_pmd_b)); CK(cudaFree(d_qp_pos));
        }

        CK(cudaFree(d_qa)); CK(cudaFree(d_qp)); CK(cudaFree(d_sinks)); CK(cudaFree(d_lat16));
        CK(cudaFree(d_pe16)); CK(cudaFree(d_fp8_c)); CK(cudaFree(d_fp8_sc)); CK(cudaFree(d_qpos));
        CK(cudaFree(d_out)); CK(cudaFree(d_fp8_big)); CK(cudaFree(d_sc_big));
        CK(cudaFree(d_part)); CK(cudaFree(d_pmd)); CK(cudaFree(d_out_base)); CK(cudaFree(d_out_v2));
    }

    // ---- 1B. 11+11+10-bit 2048-Bin Float4 Radix Top-K Indexer (0-ULP bit-exact through 128K!) ----
    {
        const int n_tok = 64;
        const int max_pool = 32768;  // 128K tokens / kpool=4
        const int kpool = 4, n_keep = 511, n_sel = 2048;
        std::vector<float> h_sc(static_cast<std::size_t>(n_tok) * max_pool);
        std::vector<int32_t> h_qpos(n_tok);
        for (int t = 0; t < n_tok; ++t) {
            h_qpos[t] = (t == 0) ? 100 : ((t == 1) ? 2047 : (131000 + t));
            for (int j = 0; j < max_pool; ++j) {
                if (t == 2) {
                    // Stress exact heavy ties + negatives!
                    h_sc[static_cast<std::size_t>(t) * max_pool + j] = static_cast<float>((j % 17) - 8) * 0.25f;
                } else {
                    h_sc[static_cast<std::size_t>(t) * max_pool + j] = nd(rng) * 3.0f;
                }
            }
        }
        float* d_sc; int32_t *d_qp, *d_sel_base, *d_sel_v2;
        CK(cudaMalloc(&d_sc, h_sc.size() * 4));
        CK(cudaMalloc(&d_qp, n_tok * 4));
        CK(cudaMalloc(&d_sel_base, static_cast<std::size_t>(n_tok) * n_sel * 4));
        CK(cudaMalloc(&d_sel_v2, static_cast<std::size_t>(n_tok) * n_sel * 4));
        CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qp, h_qpos.data(), n_tok * 4, cudaMemcpyHostToDevice));

        k_base_select_fast<<<n_tok, 256, 0, st>>>(d_sc, d_sel_base, max_pool, n_sel, kpool, n_keep, d_qp, true);
        bool ok_tk = indexer_topk_radix_v2(d_sc, d_sel_v2, n_tok, max_pool, n_sel, kpool, n_keep, d_qp, true, st);
        std::vector<int32_t> hb(static_cast<std::size_t>(n_tok) * n_sel), hv(static_cast<std::size_t>(n_tok) * n_sel);
        CK(cudaMemcpyAsync(hb.data(), d_sel_base, hb.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hv.data(), d_sel_v2, hv.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        uint64_t mismatches = 0;
        for (std::size_t i = 0; i < hb.size(); ++i) if (hb[i] != hv[i]) ++mismatches;

        const float ms_base = bench_ms(st, 5, 30, [&] {
            k_base_select_fast<<<n_tok, 256, 0, st>>>(d_sc, d_sel_base, max_pool, n_sel, kpool, n_keep, d_qp, true);
        });
        const float ms_v2 = bench_ms(st, 5, 30, [&] {
            indexer_topk_radix_v2(d_sc, d_sel_v2, n_tok, max_pool, n_sel, kpool, n_keep, d_qp, true, st);
        });
        char msg[160];
        std::snprintf(msg, sizeof(msg), "128K T=64 diffs=%llu base=%.3fms v2=%.3fms (%.2fx!)",
                      static_cast<unsigned long long>(mismatches), ms_base, ms_v2, ms_base / ms_v2);
        record("indexer_topk_radix_v2 (11+11+10b bit-exact)", ok_tk && mismatches == 0, msg);
        CK(cudaFree(d_sc)); CK(cudaFree(d_qp)); CK(cudaFree(d_sel_base)); CK(cudaFree(d_sel_v2));
    }

    // ---- 1C. Fused Multi-Token Verify Indexer Pool/Norm/RoPE/Commit (1 launch vs 9!) ----
    {
        const int kd = 128, kp = 4, n_tok = 11, n_rot = 64, init_carry = 3, init_npool = 7;
        const float freq_base = 1e7f, rms_eps = 1e-6f;
        std::vector<float> h_iv(n_tok * kd), h_ig(n_tok * kd), h_vg_init(kp * 2 * kd), h_ape(kp * kd), h_cn(kd);
        for (auto& v : h_iv) v = nd(rng);
        for (auto& v : h_ig) v = nd(rng);
        for (auto& v : h_vg_init) v = nd(rng);
        for (auto& v : h_ape) v = nd(rng) * 0.2f;
        for (auto& v : h_cn) v = 0.8f + 0.2f * nd(rng);

        // CPU exact reference
        const int have = init_carry + n_tok;  // 14 -> n_new = 3, new_carry = 2
        const int n_new = have / kp;
        const int new_carry = have % kp;
        std::vector<float> vgs(have * 2 * kd);
        std::memcpy(vgs.data(), h_vg_init.data(), init_carry * 2 * kd * sizeof(float));
        for (int t = 0; t < n_tok; ++t) {
            std::memcpy(vgs.data() + (init_carry + t) * 2 * kd, h_iv.data() + t * kd, kd * sizeof(float));
            std::memcpy(vgs.data() + (init_carry + t) * 2 * kd + kd, h_ig.data() + t * kd, kd * sizeof(float));
        }
        std::vector<float> ref_pooled((init_npool + n_new) * kd, 0.0f);
        const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
        for (int g = 0; g < n_new; ++g) {
            std::vector<float> tmp(kd);
            double ssq = 0.0;
            for (int d = 0; d < kd; ++d) {
                float mx = -1e30f;
                for (int k = 0; k < kp; ++k) mx = std::max(mx, vgs[(g * kp + k) * 2 * kd + kd + d] + h_ape[k * kd + d]);
                float sum = 0.0f, acc = 0.0f;
                for (int k = 0; k < kp; ++k) {
                    const float e = std::exp(vgs[(g * kp + k) * 2 * kd + kd + d] + h_ape[k * kd + d] - mx);
                    sum += e;
                    acc += e * vgs[(g * kp + k) * 2 * kd + d];
                }
                tmp[d] = acc / sum;
                ssq += static_cast<double>(tmp[d]) * tmp[d];
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ssq / kd) + rms_eps);
            for (int d = 0; d < kd; ++d) tmp[d] = tmp[d] * inv * h_cn[d];
            float* dst = ref_pooled.data() + (init_npool + g) * kd;
            for (int d = 0; d < kd - n_rot; ++d) dst[d] = tmp[d];
            const int pos = kp * (init_npool + g);
            for (int j = 0; j < n_rot / 2; ++j) {
                const float th = static_cast<float>(pos) * std::pow(theta_scale, static_cast<float>(j));
                const float c = std::cos(th), s = std::sin(th);
                const float x0 = tmp[kd - n_rot + 2 * j], x1 = tmp[kd - n_rot + 2 * j + 1];
                dst[kd - n_rot + 2 * j] = x0 * c - x1 * s;
                dst[kd - n_rot + 2 * j + 1] = x0 * s + x1 * c;
            }
        }

        float *d_iv, *d_ig, *d_vg, *d_ape, *d_cn, *d_pooled, *d_ckpt;
        int32_t* d_cnt;
        const int32_t h_cnt[2] = {init_carry, init_npool};
        CK(cudaMalloc(&d_iv, h_iv.size() * 4)); CK(cudaMalloc(&d_ig, h_ig.size() * 4));
        CK(cudaMalloc(&d_vg, h_vg_init.size() * 4)); CK(cudaMalloc(&d_ape, h_ape.size() * 4));
        CK(cudaMalloc(&d_cn, h_cn.size() * 4)); CK(cudaMalloc(&d_pooled, ref_pooled.size() * 4));
        CK(cudaMalloc(&d_ckpt, vgs.size() * 4)); CK(cudaMalloc(&d_cnt, 8));
        CK(cudaMemcpy(d_iv, h_iv.data(), h_iv.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ig, h_ig.data(), h_ig.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vg, h_vg_init.data(), h_vg_init.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ape, h_ape.data(), h_ape.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cn, h_cn.data(), h_cn.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_pooled, 0, ref_pooled.size() * 4));
        CK(cudaMemcpy(d_cnt, h_cnt, 8, cudaMemcpyHostToDevice));

        bool ok_p = indexer_pool_commit_multi_v2(d_iv, d_ig, d_vg, d_ape, d_cn, d_pooled,
                                                 kd, kp, n_tok, n_rot, freq_base, rms_eps, d_cnt, d_ckpt, nullptr, st);
        std::vector<float> got_p(ref_pooled.size()), got_vg(h_vg_init.size()), got_ck(vgs.size());
        CK(cudaMemcpyAsync(got_p.data(), d_pooled, got_p.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(got_vg.data(), d_vg, got_vg.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(got_ck.data(), d_ckpt, got_ck.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        const float err_p = max_abs_diff(got_p, ref_pooled);
        const float err_ck = max_abs_diff(got_ck, vgs);
        float err_carry = 0.0f;
        for (int i = 0; i < new_carry * 2 * kd; ++i) {
            err_carry = std::max(err_carry, std::fabs(got_vg[i] - vgs[n_new * kp * 2 * kd + i]));
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "T=%d carry=%d->%d err_pool=%.2e err_ckpt=%.2e err_carry=%.2e (1 vs 9 launches!)",
                      n_tok, init_carry, new_carry, err_p, err_ck, err_carry);
        record("indexer_pool_commit_multi_v2 (verify pool)", ok_p && err_p < 1e-5f && err_ck == 0.0f && err_carry == 0.0f, msg);
        CK(cudaFree(d_iv)); CK(cudaFree(d_ig)); CK(cudaFree(d_vg)); CK(cudaFree(d_ape));
        CK(cudaFree(d_cn)); CK(cudaFree(d_pooled)); CK(cudaFree(d_ckpt)); CK(cudaFree(d_cnt));
    }

    // ---- 1D. 64x64 BF16 TC Indexer Scorer ----
    {
        const int T = 64, max_pool = 1024;
        std::vector<float> h_iq(T * 16 * 128), h_w(T * 16), h_pk(max_pool * 128);
        for (auto& v : h_iq) v = nd(rng);
        for (auto& v : h_w) v = nd(rng) * 0.5f;
        for (auto& v : h_pk) v = nd(rng);
        std::vector<float> ref_sc(T * max_pool, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < max_pool; ++j) {
                double tot = 0.0;
                for (int h = 0; h < 16; ++h) {
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += h_iq[(t * 16 + h) * 128 + d] * h_pk[j * 128 + d];
                    tot += h_w[t * 16 + h] * std::max(0.0, dot);
                }
                ref_sc[t * max_pool + j] = static_cast<float>(tot);
            }
        }
        float *d_iq, *d_w, *d_pk, *d_sc; int32_t* d_cnt;
        const int32_t h_cnt[2] = {0, max_pool - (T / 4)};
        CK(cudaMalloc(&d_iq, h_iq.size() * 4)); CK(cudaMalloc(&d_w, h_w.size() * 4));
        CK(cudaMalloc(&d_pk, h_pk.size() * 4)); CK(cudaMalloc(&d_sc, ref_sc.size() * 4));
        CK(cudaMalloc(&d_cnt, 8));
        CK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pk, h_pk.data(), h_pk.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cnt, h_cnt, 8, cudaMemcpyHostToDevice));
        bool ok_s = indexer_scores_bf16_tc_v2(d_iq, d_w, d_pk, d_sc, max_pool, T, 4, d_cnt, max_pool, st);
        std::vector<float> got_sc(ref_sc.size());
        CK(cudaMemcpyAsync(got_sc.data(), d_sc, got_sc.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cs = cosine_sim(got_sc, ref_sc);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "T=64 P=1024 cos=%.7f", cs);
        record("indexer_scores_bf16_tc_v2 (64x64 BF16 TC)", ok_s && cs >= 0.9999, msg);
        CK(cudaFree(d_iq)); CK(cudaFree(d_w)); CK(cudaFree(d_pk)); CK(cudaFree(d_sc)); CK(cudaFree(d_cnt));
    }
}

// ===============================================================================================================
// TEST SUITE 2: ARCH-5 (Packed Dense Q8_0/Q6_K/Q4_K + Fused HC v2 + GPU RepackR4Block + STRP Zipf Profile)
// ===============================================================================================================
void test_arch5_dense_hc_r4_strp(cudaStream_t st) {
    std::printf("\n=== [ARCH-5] Packed Dense Decode (Q8/Q6/Q4), Fused HC v2, GPU RepackR4 & STRP Profile ===\n");
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // ---- 2A. DenseQ8Packed vs Raw 34 B Q8_0 (Hy4.1 attn_gate shape [3072 -> 16384], 0-ULP exact!) ----
    {
        const int K = 3072, N = 16384, nb = K / 32;
        const std::size_t raw_bytes = static_cast<std::size_t>(N) * nb * 34u;
        std::vector<uint8_t> h_raw(raw_bytes);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = h_raw.data() + (static_cast<std::size_t>(r) * nb + b) * 34u;
                const uint16_t dh = __half_as_ushort(__float2half_rn(0.01f + 0.003f * static_cast<float>((r + b) & 7)));
                p[0] = static_cast<uint8_t>(dh & 0xFFu);
                p[1] = static_cast<uint8_t>(dh >> 8);
                for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(((r * 13 + b * 7 + i * 5) % 251) - 125));
            }
        }
        std::vector<float> h_x(8 * K);
        for (auto& v : h_x) v = nd(rng);
        std::vector<uint8_t> h_xq8 = build_rule_e_act_image(h_x, K, 8);

        void *d_raw, *d_packed_buf, *d_xq8;
        float *d_y_base, *d_y_v2;
        CK(cudaMalloc(&d_raw, raw_bytes));
        CK(cudaMalloc(&d_packed_buf, dense_q8_packed_total_bytes(K, N)));
        CK(cudaMalloc(&d_xq8, h_xq8.size()));
        CK(cudaMalloc(&d_y_base, static_cast<std::size_t>(8) * N * 4));
        CK(cudaMalloc(&d_y_v2, static_cast<std::size_t>(8) * N * 4));
        CK(cudaMemcpy(d_raw, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq8, h_xq8.data(), h_xq8.size(), cudaMemcpyHostToDevice));

        DenseQ8Packed packed = make_dense_q8_packed(d_packed_buf, K, N);
        const float pack_ms = bench_ms(st, 1, 5, [&] { dense_pack_q8_0_gpu(d_raw, packed, st); });
        CK(cudaStreamSynchronize(st));

        for (int nc : {1, 8}) {
            if (nc == 1) {
                k_base_raw_q8_0<1, 4><<<static_cast<unsigned>((N + 15) / 16), 128, 0, st>>>(
                    static_cast<const char*>(d_raw), static_cast<const char*>(d_xq8), d_y_base, K, N, 1, act_row_size(K));
            } else {
                k_base_raw_q8_0<8, 2><<<static_cast<unsigned>((N + 7) / 8), 128, 0, st>>>(
                    static_cast<const char*>(d_raw), static_cast<const char*>(d_xq8), d_y_base, K, N, 8, act_row_size(K));
            }
            bool ok_q8 = dense_mmvq_q8_packed(packed, d_xq8, d_y_v2, nc, st);
            std::vector<float> hb(nc * N), hv(nc * N);
            CK(cudaMemcpyAsync(hb.data(), d_y_base, hb.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(hv.data(), d_y_v2, hv.size() * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            const uint64_t bit_diff = exact_bit_mismatches(hb, hv);

            const float ms_base = bench_ms(st, 5, 30, [&] {
                if (nc == 1) {
                    k_base_raw_q8_0<1, 4><<<static_cast<unsigned>((N + 15) / 16), 128, 0, st>>>(
                        static_cast<const char*>(d_raw), static_cast<const char*>(d_xq8), d_y_base, K, N, 1, act_row_size(K));
                } else {
                    k_base_raw_q8_0<8, 2><<<static_cast<unsigned>((N + 7) / 8), 128, 0, st>>>(
                        static_cast<const char*>(d_raw), static_cast<const char*>(d_xq8), d_y_base, K, N, 8, act_row_size(K));
                }
            });
            const float ms_v2 = bench_ms(st, 5, 30, [&] { dense_mmvq_q8_packed(packed, d_xq8, d_y_v2, nc, st); });
            const double gbps = (static_cast<double>(raw_bytes) / 1e9) / (ms_v2 * 1e-3);
            char msg[180];
            std::snprintf(msg, sizeof(msg), "[%dx%d] nc=%d 0-ULP_diffs=%llu raw=%.3fms packed=%.3fms (%.2fx, %.0f GB/s, pack=%.2fms)",
                          N, K, nc, static_cast<unsigned long long>(bit_diff), ms_base, ms_v2, ms_base / ms_v2, gbps, pack_ms);
            record(nc == 1 ? "DenseQ8Packed GEMV (nc=1, 0-ULP)" : "DenseQ8Packed GEMV (nc=8, 0-ULP)",
                   ok_q8 && bit_diff == 0, msg);
        }
        CK(cudaFree(d_raw)); CK(cudaFree(d_packed_buf)); CK(cudaFree(d_xq8));
        CK(cudaFree(d_y_base)); CK(cudaFree(d_y_v2));
    }

    // ---- 2B. DenseQ6Packed & DenseQ4Packed accuracy + speed ----
    {
        const int K = 3072, N = 4096, nsb = K / 256;
        std::vector<float> h_x(4 * K);
        for (auto& v : h_x) v = nd(rng);
        std::vector<uint8_t> h_xq8 = build_rule_e_act_image(h_x, K, 4);

        // Q6_K raw generation + exact CPU dot reference
        std::vector<uint8_t> h_q6(static_cast<std::size_t>(N) * nsb * 210u);
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = h_q6.data() + (static_cast<std::size_t>(r) * nsb + sb) * 210u;
                for (int i = 0; i < 192; ++i) p[i] = static_cast<uint8_t>(u8d(rng));
                for (int i = 0; i < 16; ++i) p[192 + i] = static_cast<uint8_t>(static_cast<int8_t>((u8d(rng) % 63) - 31));
                const uint16_t dh = __half_as_ushort(__float2half_rn(0.015f));
                p[208] = static_cast<uint8_t>(dh & 0xFFu); p[209] = static_cast<uint8_t>(dh >> 8);
            }
        }
        std::vector<float> ref_q6(4 * N, 0.0f);
        const std::size_t rb = act_row_size(K);
        for (int c = 0; c < 4; ++c) {
            const uint8_t* xc = h_xq8.data() + c * rb;
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* p = h_q6.data() + (static_cast<std::size_t>(r) * nsb + sb) * 210u;
                    const uint16_t dh = static_cast<uint16_t>(p[208]) | (static_cast<uint16_t>(p[209]) << 8);
                    const float d = __half2float(__ushort_as_half(dh));
                    for (int n = 0; n < 2; ++n) {
                        const uint8_t* ql = p + 64 * n;
                        const uint8_t* qh = p + 128 + 32 * n;
                        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192 + 8 * n);
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int q1 = static_cast<int>((ql[l] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                            const int q2 = static_cast<int>((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                            const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                            const int blk0 = 8 * sb + 4 * n;
                            float da[4];
                            std::memcpy(da, xc + K + 4 * blk0, 16);
                            acc += d * da[0] * sc[is + 0] * q1 * static_cast<int8_t>(xc[(blk0 + 0) * 32 + l]);
                            acc += d * da[1] * sc[is + 2] * q2 * static_cast<int8_t>(xc[(blk0 + 1) * 32 + l]);
                            acc += d * da[2] * sc[is + 4] * q3 * static_cast<int8_t>(xc[(blk0 + 2) * 32 + l]);
                            acc += d * da[3] * sc[is + 6] * q4 * static_cast<int8_t>(xc[(blk0 + 3) * 32 + l]);
                        }
                    }
                }
                ref_q6[c * N + r] = static_cast<float>(acc);
            }
        }
        void *d_q6_raw, *d_q6_pk, *d_xq8; float* d_y;
        CK(cudaMalloc(&d_q6_raw, h_q6.size()));
        CK(cudaMalloc(&d_q6_pk, dense_q6_packed_total_bytes(K, N)));
        CK(cudaMalloc(&d_xq8, h_xq8.size()));
        CK(cudaMalloc(&d_y, 4 * N * 4));
        CK(cudaMemcpy(d_q6_raw, h_q6.data(), h_q6.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq8, h_xq8.data(), h_xq8.size(), cudaMemcpyHostToDevice));
        DenseQ6Packed pk6 = make_dense_q6_packed(d_q6_pk, K, N);
        bool ok6 = dense_pack_q6_k_gpu(d_q6_raw, pk6, st) && dense_mmvq_q6_packed(pk6, d_xq8, d_y, 4, st);
        std::vector<float> got6(4 * N);
        CK(cudaMemcpyAsync(got6.data(), d_y, got6.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos6 = cosine_sim(got6, ref_q6);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "[%dx%d] nc=4 cos=%.8f max_err=%.2e", N, K, cos6, max_abs_diff(got6, ref_q6));
        record("DenseQ6Packed pack + GEMV (nc=4)", ok6 && cos6 >= 0.999999, msg);

        // Q4_K raw generation + exact CPU dot reference
        std::vector<uint8_t> h_q4(static_cast<std::size_t>(N) * nsb * 144u);
        for (int r = 0; r < N; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = h_q4.data() + (static_cast<std::size_t>(r) * nsb + sb) * 144u;
                const uint16_t d0 = __half_as_ushort(__float2half_rn(0.02f));
                const uint16_t dm0 = __half_as_ushort(__float2half_rn(0.01f));
                p[0] = static_cast<uint8_t>(d0 & 0xFFu); p[1] = static_cast<uint8_t>(d0 >> 8);
                p[2] = static_cast<uint8_t>(dm0 & 0xFFu); p[3] = static_cast<uint8_t>(dm0 >> 8);
                for (int i = 4; i < 144; ++i) p[i] = static_cast<uint8_t>(u8d(rng));
            }
        }
        std::vector<float> ref_q4(4 * N, 0.0f);
        const std::size_t dsz = row_dsz(K);
        for (int c = 0; c < 4; ++c) {
            const uint8_t* xc = h_xq8.data() + c * rb;
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* p = h_q4.data() + (static_cast<std::size_t>(r) * nsb + sb) * 144u;
                    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8)));
                    const float dm = __half2float(__ushort_as_half(static_cast<uint16_t>(p[2]) | (static_cast<uint16_t>(p[3]) << 8)));
                    const uint8_t* sc = p + 4;
                    uint8_t s8[8], m8[8];
                    for (int j = 0; j < 4; ++j) { s8[j] = sc[j] & 63u; m8[j] = sc[j + 4] & 63u; }
                    for (int j = 4; j < 8; ++j) {
                        s8[j] = static_cast<uint8_t>((sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4));
                        m8[j] = static_cast<uint8_t>((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    }
                    const uint8_t* qs = p + 16;
                    for (int g = 0; g < 4; ++g) {
                        const int blk = 8 * sb + 2 * g;
                        float da[2], sa[2];
                        std::memcpy(da, xc + K + 4 * blk, 8);
                        std::memcpy(sa, xc + K + dsz + 4 * blk, 8);
                        int i0 = 0, i1 = 0;
                        for (int l = 0; l < 32; ++l) {
                            const uint8_t b = qs[32 * g + l];
                            i0 += static_cast<int>(b & 0xFu) * static_cast<int8_t>(xc[blk * 32 + l]);
                            i1 += static_cast<int>(b >> 4) * static_cast<int8_t>(xc[(blk + 1) * 32 + l]);
                        }
                        acc += static_cast<double>(d * s8[2 * g] * da[0] * i0 - dm * m8[2 * g] * sa[0]);
                        acc += static_cast<double>(d * s8[2 * g + 1] * da[1] * i1 - dm * m8[2 * g + 1] * sa[1]);
                    }
                }
                ref_q4[c * N + r] = static_cast<float>(acc);
            }
        }
        void *d_q4_raw, *d_q4_pk;
        CK(cudaMalloc(&d_q4_raw, h_q4.size()));
        CK(cudaMalloc(&d_q4_pk, dense_q4_packed_total_bytes(K, N)));
        CK(cudaMemcpy(d_q4_raw, h_q4.data(), h_q4.size(), cudaMemcpyHostToDevice));
        DenseQ4Packed pk4 = make_dense_q4_packed(d_q4_pk, K, N);
        bool ok4 = dense_pack_q4_k_gpu(d_q4_raw, pk4, st) && dense_mmvq_q4_packed(pk4, d_xq8, d_y, 4, st);
        std::vector<float> got4(4 * N);
        CK(cudaMemcpyAsync(got4.data(), d_y, got4.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos4 = cosine_sim(got4, ref_q4);
        std::snprintf(msg, sizeof(msg), "[%dx%d] nc=4 cos=%.8f max_err=%.2e", N, K, cos4, max_abs_diff(got4, ref_q4));
        record("DenseQ4Packed pack + GEMV (nc=4)", ok4 && cos4 >= 0.999999, msg);
        CK(cudaFree(d_q6_raw)); CK(cudaFree(d_q6_pk)); CK(cudaFree(d_q4_raw)); CK(cudaFree(d_q4_pk));
        CK(cudaFree(d_xq8)); CK(cudaFree(d_y));
    }

    // ---- 2C. Fused HC v2 (F32 & BF16 fn + Prefill + BF16 Inter-Block State) ----
    {
        const int hidden = 3072, hc = 4, hc_w = hidden * hc, n_tok = 8, n_out = 8;
        const float rms_eps = 1e-6f, hc_eps = 1e-4f, mag = 2.0f;
        std::vector<float> h_x(n_tok * hc_w), h_fn_f32(n_out * hc_w), h_nw(hidden);
        std::vector<uint16_t> h_fn_bf16(n_out * hc_w);
        std::vector<float> h_scale = {0.25f, 0.35f}, h_base(8);
        for (auto& v : h_x) v = nd(rng);
        for (std::size_t i = 0; i < h_fn_f32.size(); ++i) {
            const __nv_bfloat16 b = __float2bfloat16_rn(nd(rng) * 0.1f);
            h_fn_bf16[i] = __bfloat16_as_ushort(b);
            h_fn_f32[i] = __bfloat162float(b);
        }
        for (auto& v : h_nw) v = 0.8f + 0.1f * nd(rng);
        for (auto& v : h_base) v = nd(rng) * 0.1f;

        // CPU reference for hc_pre_norm_q8_v2
        std::vector<float> ref_red(n_tok * hidden), ref_post(n_tok * 4);
        for (int t = 0; t < n_tok; ++t) {
            double ssq = 0.0;
            for (int i = 0; i < hc_w; ++i) ssq += static_cast<double>(h_x[t * hc_w + i]) * h_x[t * hc_w + i];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ssq / hc_w) + rms_eps);
            float pre[4];
            for (int o = 0; o < 4; ++o) {
                double dot0 = 0.0, dot1 = 0.0;
                for (int i = 0; i < hc_w; ++i) {
                    dot0 += static_cast<double>(h_fn_f32[o * hc_w + i]) * h_x[t * hc_w + i];
                    dot1 += static_cast<double>(h_fn_f32[(4 + o) * hc_w + i]) * h_x[t * hc_w + i];
                }
                const float mp = static_cast<float>(dot0) * inv * h_scale[0] + h_base[o];
                const float mq = static_cast<float>(dot1) * inv * h_scale[1] + h_base[4 + o];
                pre[o] = 1.0f / (1.0f + std::exp(-mp)) + hc_eps;
                ref_post[t * 4 + o] = (1.0f / (1.0f + std::exp(-mq))) * mag + hc_eps;
            }
            double ssq2 = 0.0;
            for (int c = 0; c < hidden; ++c) {
                float v = 0.0f;
                for (int ih = 0; ih < 4; ++ih) v += h_x[t * hc_w + ih * hidden + c] * pre[ih];
                ref_red[t * hidden + c] = v;
                ssq2 += static_cast<double>(v) * v;
            }
            const float inv2 = 1.0f / std::sqrt(static_cast<float>(ssq2 / hidden) + rms_eps);
            for (int c = 0; c < hidden; ++c) ref_red[t * hidden + c] = ref_red[t * hidden + c] * inv2 * h_nw[c];
        }

        float *d_x, *d_fn_f32, *d_nw, *d_sc, *d_bs, *d_mix, *d_post, *d_red, *d_out;
        uint16_t *d_fn_bf16, *d_bf16_state;
        void *d_hc_sc, *d_q8;
        CK(cudaMalloc(&d_x, h_x.size() * 4));
        CK(cudaMalloc(&d_fn_f32, h_fn_f32.size() * 4));
        CK(cudaMalloc(&d_fn_bf16, h_fn_bf16.size() * 2));
        CK(cudaMalloc(&d_nw, hidden * 4));
        CK(cudaMalloc(&d_sc, 8)); CK(cudaMalloc(&d_bs, 32));
        CK(cudaMalloc(&d_hc_sc, hc_pre_v2_scratch_bytes(n_tok)));
        CK(cudaMalloc(&d_mix, n_tok * 8 * 4));
        CK(cudaMalloc(&d_post, n_tok * 4 * 4));
        CK(cudaMalloc(&d_red, n_tok * hidden * 4));
        CK(cudaMalloc(&d_q8, act_size(hidden, n_tok)));
        CK(cudaMalloc(&d_out, h_x.size() * 4));
        CK(cudaMalloc(&d_bf16_state, h_x.size() * 2));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_fn_f32, h_fn_f32.data(), h_fn_f32.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_fn_bf16, h_fn_bf16.data(), h_fn_bf16.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, h_nw.data(), hidden * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sc, h_scale.data(), 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bs, h_base.data(), 32, cudaMemcpyHostToDevice));

        bool ok_hbf = hc_pre_norm_q8_v2(d_x, d_fn_bf16, kTypeBF16, d_sc, d_bs, d_nw,
                                        hidden, n_tok, n_out, rms_eps, hc_eps, mag,
                                        d_hc_sc, d_mix, d_post, d_red, d_q8, st);
        std::vector<float> got_red(n_tok * hidden), got_post(n_tok * 4);
        CK(cudaMemcpyAsync(got_red.data(), d_red, got_red.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(got_post.data(), d_post, got_post.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const float ms_hc_pre = bench_ms(st, 5, 50, [&] {
            hc_pre_norm_q8_v2(d_x, d_fn_bf16, kTypeBF16, d_sc, d_bs, d_nw,
                              hidden, n_tok, n_out, rms_eps, hc_eps, mag,
                              d_hc_sc, d_mix, d_post, d_red, d_q8, st);
        });
        char msg[160];
        std::snprintf(msg, sizeof(msg), "T=8 BF16_fn cos=%.8f max_err=%.2e (%.3f ms, 2 launches vs 5!)",
                      cosine_sim(got_red, ref_red), max_abs_diff(got_red, ref_red), ms_hc_pre);
        record("hc_pre_norm_q8_v2 (BF16 fn + Q8_1)", ok_hbf && max_abs_diff(got_red, ref_red) < 1e-4f, msg);

        // Test hc_post_rms_v2 (FP32 & BF16 state round-trip)
        bool ok_p32 = hc_post_rms_v2(d_red, d_nw, d_x, d_post, hidden, n_tok, rms_eps, d_out, st);
        bool ok_p16 = hc_state_f32_to_bf16(d_x, d_bf16_state, h_x.size(), st) &&
                      hc_post_rms_bf16_v2(d_red, d_nw, d_bf16_state, d_post, hidden, n_tok, rms_eps, d_bf16_state, st);
        std::vector<float> got_out32(h_x.size()), got_out16_f32(h_x.size());
        CK(cudaMemcpyAsync(got_out32.data(), d_out, got_out32.size() * 4, cudaMemcpyDeviceToHost, st));
        hc_state_bf16_to_f32(d_bf16_state, d_out, h_x.size(), st);
        CK(cudaMemcpyAsync(got_out16_f32.data(), d_out, got_out16_f32.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos_bf16 = cosine_sim(got_out32, got_out16_f32);
        std::snprintf(msg, sizeof(msg), "FP32 vs BF16 state cos=%.7f (50%% PCIe cut: 48->24 KiB/tok)", cos_bf16);
        record("hc_post_rms_v2 + hc_post_rms_bf16_v2", ok_p32 && ok_p16 && cos_bf16 >= 0.9999, msg);

        CK(cudaFree(d_x)); CK(cudaFree(d_fn_f32)); CK(cudaFree(d_fn_bf16)); CK(cudaFree(d_nw));
        CK(cudaFree(d_sc)); CK(cudaFree(d_bs)); CK(cudaFree(d_hc_sc)); CK(cudaFree(d_mix));
        CK(cudaFree(d_post)); CK(cudaFree(d_red)); CK(cudaFree(d_q8)); CK(cudaFree(d_out));
        CK(cudaFree(d_bf16_state));
    }

    // ---- 2D. Fast GPU-Only RepackR4Block (IQ2_XXS / IQ2_S / IQ3_S) + Decode Speedup ----
    {
        // Policy check: PRO 6000 (96 GB, 55 GB free, 37 GB -> 60 GB R4) vs 32 GB 5090 (10 GB free).
        const bool pol_pro = should_repack_r4(55ull << 30, 96ull << 30, 37ull << 30, 60ull << 30);
        const bool pol_5090 = should_repack_r4(10ull << 30, 32ull << 30, 20ull << 30, 32ull << 30);
        record("should_repack_r4 (>25% surplus VRAM gate)", pol_pro && !pol_5090,
               "PRO6000=ON, tight32G=OFF");

        const int K = 1536, N = 4096, nsb = K / 256;
        const int64_t total_blocks = static_cast<int64_t>(N) * nsb;
        std::vector<uint8_t> h_iq2(static_cast<std::size_t>(total_blocks) * 66u);
        for (int64_t b = 0; b < total_blocks; ++b) {
            uint8_t* p = h_iq2.data() + b * 66;
            const uint16_t dh = __half_as_ushort(__float2half_rn(0.03f));
            p[0] = static_cast<uint8_t>(dh & 0xFFu); p[1] = static_cast<uint8_t>(dh >> 8);
            for (int i = 2; i < 66; ++i) p[i] = static_cast<uint8_t>(u8d(rng));
        }
        std::vector<float> h_x(K);
        for (auto& v : h_x) v = nd(rng);
        std::vector<uint8_t> h_xq8 = build_rule_e_act_image(h_x, K, 1);

        void *d_iq2, *d_xq8;
        RepackR4Block* d_r4;
        float *d_y_raw, *d_y_r4;
        CK(cudaMalloc(&d_iq2, h_iq2.size()));
        CK(cudaMalloc(&d_r4, static_cast<std::size_t>(total_blocks) * sizeof(RepackR4Block)));
        CK(cudaMalloc(&d_xq8, h_xq8.size()));
        CK(cudaMalloc(&d_y_raw, N * 4));
        CK(cudaMalloc(&d_y_r4, N * 4));
        CK(cudaMemcpy(d_iq2, h_iq2.data(), h_iq2.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq8, h_xq8.data(), h_xq8.size(), cudaMemcpyHostToDevice));

        const float repack_ms = bench_ms(st, 2, 20, [&] {
            repack_iq_to_r4_v2(kTypeIQ2_XXS, d_iq2, d_r4, total_blocks, st);
        });
        // Exact Hy4.1 MoE geometry: 41 layers x 512 experts x 3 matrices (3072 x 1536) / 256 weights/block.
        const double full_model_blocks = 41.0 * 512.0 * 3.0 * (3072.0 * 1536.0 / 256.0);
        const double est_full_s = (static_cast<double>(repack_ms) * 1e-3) * (full_model_blocks / static_cast<double>(total_blocks));

        k_base_raw_iq2_xxs<4><<<static_cast<unsigned>((N + 15) / 16), 128, 0, st>>>(
            static_cast<const uint8_t*>(d_iq2), static_cast<const char*>(d_xq8), d_y_raw, K, N);
        bool ok_r4 = mmvq_r4_v2(kR4Iq2_32, d_r4, d_xq8, d_y_r4, K, N, 1, st);
        std::vector<float> hy_raw(N), hy_r4(N);
        CK(cudaMemcpyAsync(hy_raw.data(), d_y_raw, N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(hy_r4.data(), d_y_r4, N * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const double cos_r4 = cosine_sim(hy_raw, hy_r4);
        const float max_e = max_abs_diff(hy_raw, hy_r4);

        const float ms_raw = bench_ms(st, 5, 50, [&] {
            k_base_raw_iq2_xxs<4><<<static_cast<unsigned>((N + 15) / 16), 128, 0, st>>>(
                static_cast<const uint8_t*>(d_iq2), static_cast<const char*>(d_xq8), d_y_raw, K, N);
        });
        const float ms_r4 = bench_ms(st, 5, 50, [&] {
            mmvq_r4_v2(kR4Iq2_32, d_r4, d_xq8, d_y_r4, K, N, 1, st);
        });
        char msg[200];
        std::snprintf(msg, sizeof(msg), "IQ2_XXS cos=%.8f max_err=%.2e raw=%.3fms r4=%.3fms (%.2fx, est_41L_repack=%.2fs)",
                      cos_r4, max_e, ms_raw, ms_r4, ms_raw / ms_r4, est_full_s);
        record("RepackR4Block GPU repack + zero-LUT decode", ok_r4 && cos_r4 >= 0.999999 && max_e < 1e-4f, msg);

        // Also verify IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S GPU repack + zero-LUT decode vs exact host reference (nc=1 & nc=8)!
        {
            // Copy __device__ IQ lookup tables to host once via cudaMemcpyFromSymbol (0 compiler warnings!).
            std::vector<uint64_t> h_iq2xs_grid(512), h_iq2s_grid(1024);
            std::vector<uint32_t> h_iq3xxs_grid(256), h_iq3s_grid(512);
            std::vector<uint8_t> h_ksigns(128);
            CK(cudaMemcpyFromSymbol(h_iq2xs_grid.data(), iqtab_test::iq2xs_grid, 512 * sizeof(uint64_t)));
            CK(cudaMemcpyFromSymbol(h_iq2s_grid.data(), iqtab_test::iq2s_grid, 1024 * sizeof(uint64_t)));
            CK(cudaMemcpyFromSymbol(h_iq3xxs_grid.data(), iqtab_test::iq3xxs_grid, 256 * sizeof(uint32_t)));
            CK(cudaMemcpyFromSymbol(h_iq3s_grid.data(), iqtab_test::iq3s_grid, 512 * sizeof(uint32_t)));
            CK(cudaMemcpyFromSymbol(h_ksigns.data(), iqtab_test::ksigns_iq2xs, 128 * sizeof(uint8_t)));

            const int K2 = 1536, N2 = 256, nsb2 = K2 / 256;
            const int64_t tb2 = static_cast<int64_t>(N2) * nsb2;
            std::vector<float> hx8(8 * K2);
            for (auto& v : hx8) v = nd(rng);
            std::vector<uint8_t> hxq8 = build_rule_e_act_image(hx8, K2, 8);
            void* dx8; float* dy8; RepackR4Block* dr4_2;
            CK(cudaMalloc(&dx8, hxq8.size()));
            CK(cudaMalloc(&dy8, 8 * N2 * 4));
            CK(cudaMalloc(&dr4_2, static_cast<std::size_t>(tb2) * sizeof(RepackR4Block)));
            CK(cudaMemcpy(dx8, hxq8.data(), hxq8.size(), cudaMemcpyHostToDevice));
            const std::size_t rb2 = act_row_size(K2);

            struct IqCase { int type; int bsz; R4Mode mode; const char* name; };
            const IqCase cases[4] = {
                {kTypeIQ2_XS,  74, kR4Iq2_16,   "IQ2_XS"},
                {kTypeIQ2_S,   82, kR4Iq2_16,   "IQ2_S"},
                {kTypeIQ3_XXS, 98, kR4Iq3Xxs32, "IQ3_XXS"},
                {kTypeIQ3_S,  110, kR4Iq3S32,   "IQ3_S"},
            };
            bool all_iq_ok = true;
            double min_cos = 1.0;
            for (const auto& tc : cases) {
                std::vector<uint8_t> hraw(static_cast<std::size_t>(tb2) * tc.bsz);
                for (int64_t b = 0; b < tb2; ++b) {
                    uint8_t* p = hraw.data() + b * tc.bsz;
                    const uint16_t dh = __half_as_ushort(__float2half_rn(0.025f));
                    p[0] = static_cast<uint8_t>(dh & 0xFFu); p[1] = static_cast<uint8_t>(dh >> 8);
                    for (int i = 2; i < tc.bsz; ++i) p[i] = static_cast<uint8_t>(u8d(rng));
                }
                // Dequantize on host directly from raw IQ tables to build ground-truth FP64 reference!
                std::vector<float> ref(8 * N2, 0.0f);
                for (int r = 0; r < N2; ++r) {
                    float wrow[1536];
                    for (int sb = 0; sb < nsb2; ++sb) {
                        const uint8_t* blk = hraw.data() + (static_cast<std::size_t>(r) * nsb2 + sb) * tc.bsz;
                        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8)));
                        for (int ib = 0; ib < 8; ++ib) {
                            if (tc.type == kTypeIQ2_XS) {
                                const uint8_t scb = blk[66 + ib];
                                const float db0 = d * 0.125f * static_cast<float>(1 + 2 * (scb & 0xFu));
                                const float db1 = d * 0.125f * static_cast<float>(1 + 2 * (scb >> 4));
                                for (int l = 0; l < 4; ++l) {
                                    const uint16_t qw = static_cast<uint16_t>(blk[2 + ib * 8 + l * 2]) |
                                                        (static_cast<uint16_t>(blk[2 + ib * 8 + l * 2 + 1]) << 8);
                                    const uint64_t g = h_iq2xs_grid[qw & 511u];
                                    const uint8_t s = h_ksigns[qw >> 9];
                                    const float db = (l < 2) ? db0 : db1;
                                    for (int j = 0; j < 8; ++j) {
                                        const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j] = db * ((s & (1u << j)) ? -v : v);
                                    }
                                }
                            } else if (tc.type == kTypeIQ2_S) {
                                const uint8_t scb = blk[74 + ib];
                                const float db0 = d * 0.125f * static_cast<float>(1 + 2 * (scb & 0xFu));
                                const float db1 = d * 0.125f * static_cast<float>(1 + 2 * (scb >> 4));
                                const uint8_t qhb = blk[66 + ib];
                                for (int l = 0; l < 4; ++l) {
                                    const uint32_t idx = blk[2 + ib * 4 + l] | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 0x300u);
                                    const uint64_t g = h_iq2s_grid[idx];
                                    const uint8_t s = blk[34 + ib * 4 + l];
                                    const float db = (l < 2) ? db0 : db1;
                                    for (int j = 0; j < 8; ++j) {
                                        const float v = static_cast<float>((g >> (8 * j)) & 0xFFu);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j] = db * ((s & (1u << j)) ? -v : v);
                                    }
                                }
                            } else if (tc.type == kTypeIQ3_XXS) {
                                const uint32_t aux = static_cast<uint32_t>(blk[66 + ib * 4 + 0]) |
                                                     (static_cast<uint32_t>(blk[66 + ib * 4 + 1]) << 8) |
                                                     (static_cast<uint32_t>(blk[66 + ib * 4 + 2]) << 16) |
                                                     (static_cast<uint32_t>(blk[66 + ib * 4 + 3]) << 24);
                                const float db = d * 0.5f * static_cast<float>(1u + 2u * (aux >> 28));
                                for (int l = 0; l < 4; ++l) {
                                    const uint8_t s = h_ksigns[(aux >> (7 * l)) & 127u];
                                    const uint32_t g0 = h_iq3xxs_grid[blk[2 + ib * 8 + l * 2 + 0]];
                                    const uint32_t g1 = h_iq3xxs_grid[blk[2 + ib * 8 + l * 2 + 1]];
                                    for (int j = 0; j < 4; ++j) {
                                        const float v0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                                        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j]     = db * ((s & (1u << j)) ? -v0 : v0);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j + 4] = db * ((s & (1u << (j + 4))) ? -v1 : v1);
                                    }
                                }
                            } else {
                                const uint8_t scb = blk[106 + (ib >> 1)];
                                const uint8_t sc4 = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
                                const float db = d * static_cast<float>(1u + 2u * sc4);
                                const uint8_t hb = blk[66 + ib];
                                for (int l = 0; l < 4; ++l) {
                                    const uint32_t i0 = blk[2 + ib * 8 + l * 2 + 0] | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
                                    const uint32_t i1 = blk[2 + ib * 8 + l * 2 + 1] | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
                                    const uint32_t g0 = h_iq3s_grid[i0];
                                    const uint32_t g1 = h_iq3s_grid[i1];
                                    const uint8_t s = blk[74 + ib * 4 + l];
                                    for (int j = 0; j < 4; ++j) {
                                        const float v0 = static_cast<float>((g0 >> (8 * j)) & 0xFFu);
                                        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j]     = db * ((s & (1u << j)) ? -v0 : v0);
                                        wrow[sb * 256 + ib * 32 + l * 8 + j + 4] = db * ((s & (1u << (j + 4))) ? -v1 : v1);
                                    }
                                }
                            }
                        }
                    }
                    for (int c = 0; c < 8; ++c) {
                        const uint8_t* xc = hxq8.data() + c * rb2;
                        double acc = 0.0;
                        for (int b = 0; b < K2 / 32; ++b) {
                            float da = 0.0f;
                            std::memcpy(&da, xc + K2 + b * 4, 4);
                            for (int i = 0; i < 32; ++i) {
                                acc += static_cast<double>(wrow[b * 32 + i]) * static_cast<int8_t>(xc[b * 32 + i]) * da;
                            }
                        }
                        ref[c * N2 + r] = static_cast<float>(acc);
                    }
                }
                void* draw;
                CK(cudaMalloc(&draw, hraw.size()));
                CK(cudaMemcpy(draw, hraw.data(), hraw.size(), cudaMemcpyHostToDevice));
                bool ok_c = repack_iq_to_r4_v2(tc.type, draw, dr4_2, tb2, st) &&
                            mmvq_r4_v2(tc.mode, dr4_2, dx8, dy8, K2, N2, 8, st);
                std::vector<float> got(8 * N2);
                CK(cudaMemcpyAsync(got.data(), dy8, got.size() * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                const double cs = cosine_sim(got, ref);
                min_cos = std::min(min_cos, cs);
                if (!ok_c || cs < 0.999999) all_iq_ok = false;
                CK(cudaFree(draw));
            }
            std::snprintf(msg, sizeof(msg), "IQ2_XS + IQ2_S + IQ3_XXS + IQ3_S (nc=8) min_cos=%.8f", min_cos);
            record("RepackR4Block all 4 remaining IQ formats", all_iq_ok, msg);
            CK(cudaFree(dx8)); CK(cudaFree(dy8)); CK(cudaFree(dr4_2));
        }
        CK(cudaFree(d_iq2)); CK(cudaFree(d_r4)); CK(cudaFree(d_xq8)); CK(cudaFree(d_y_raw)); CK(cudaFree(d_y_r4));
    }

    // ---- 2E. Zipf STRP v1 & v2 Profile Reader/Writer ----
    {
        auto prof = make_synthetic_zipf_profile(41, 512, 1.05, 0xCAFEBABEu);
        std::string err;
        const std::string p1 = "arch_addons_v2_test_strp_v1.bin";
        const std::string p2 = "arch_addons_v2_test_strp_v2.bin";
        bool ok_w1 = write_strp_profile(p1, prof, false, err);
        bool ok_w2 = write_strp_profile(p2, prof, true, err);
        ZipfExpertProfile r1, r2, bad_dim;
        bool ok_r1 = read_strp_profile(p1, 41, 512, r1, err);
        bool ok_r2 = read_strp_profile(p2, 41, 512, r2, err);
        bool rej_dim = !read_strp_profile(p1, 40, 512, bad_dim, err);
        std::vector<uint16_t> warm;
        r2.export_warm_heat_u16(warm, 8.0f);
        auto top100 = r1.top_resident_pairs(100);
        std::remove(p1.c_str());
        std::remove(p2.c_str());
        bool ok = ok_w1 && ok_w2 && ok_r1 && ok_r2 && rej_dim &&
                  r1.ranked == prof.ranked && max_abs_diff(r2.p_hit, prof.p_hit) < 1e-6f &&
                  warm.size() == 41u * 512u && top100.size() == 100u;
        record("zipf_profile.hpp (STRP v1/v2 + warm heat)", ok, "41x512 round-trip + mismatch reject PASS");
    }
}

// ===============================================================================================================
// TEST SUITE 3: ARCH-2 (4-Segment Engram Prefetch Scheduler + 2M-8M Sharded RowClockCacheV2)
// ===============================================================================================================
void test_arch2_engram_prefetch() {
    std::printf("\n=== [ARCH-2] 4-Segment Engram Prefetch Scheduler & 2M-8M RowClockCacheV2 ===\n");
    const EngramSegmentPlan plan = build_engram_segment_plan(42, {1, 11, 21, 31});
    bool seg_ok = (plan.n_segments == 5) &&
                  (plan.segments[0].first_block == 0 && plan.segments[0].last_block == 0 && plan.segments[0].wait_engram_slot == -1) &&
                  (plan.segments[1].first_block == 1 && plan.segments[1].last_block == 10 && plan.segments[1].wait_engram_slot == 0) &&
                  (plan.segments[2].first_block == 11 && plan.segments[2].last_block == 20 && plan.segments[2].wait_engram_slot == 1) &&
                  (plan.segments[3].first_block == 21 && plan.segments[3].last_block == 30 && plan.segments[3].wait_engram_slot == 2) &&
                  (plan.segments[4].first_block == 31 && plan.segments[4].last_block == 41 && plan.segments[4].wait_engram_slot == 3);
    record("EngramSegmentPlan 5-segment schedule", seg_ok, "[0..0],[1..10],[11..20],[21..30],[31..41]");

    // RAM-aware 2M-8M row sizer checks across host RAM tiers
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    const auto c32  = plan_engram_row_cache(32 * GiB, 16 * GiB, 192);
    const auto c64  = plan_engram_row_cache(64 * GiB, 28 * GiB, 192);
    const auto c128 = plan_engram_row_cache(128 * GiB, 20 * GiB, 192);
    const auto c256 = plan_engram_row_cache(256 * GiB, 20 * GiB, 192);
    char msg[160];
    std::snprintf(msg, sizeof(msg), "32G->%zuK 64G->%zuK 128G->%zuM 256G->%zuM rows",
                  c32.rows / 1024, c64.rows / 1024, c128.rows >> 20, c256.rows >> 20);
    record("plan_engram_row_cache (RAM-aware 2M-8M)",
           c32.rows >= 262144 && c64.rows >= 2097152 && c128.rows >= 4194304 && c256.rows == 8388608, msg);

    // Pre-verify draft prefetch overlap + signature reuse + rewind cancellation
    EngramPrefetchScheduler sched;
    std::array<std::atomic<bool>, 4> done_flags{};
    for (auto& f : done_flags) f.store(false);
    std::thread bg_io;
    sched.configure(
        plan, 192,
        [&](int slot, const int64_t* ids, std::size_t n, uint8_t* dst, std::string&) -> bool {
            done_flags[slot].store(false);
            // Fill deterministic marker immediately on slot 0, simulated async overlap on slots 1..3
            for (std::size_t i = 0; i < n; ++i) std::memset(dst + i * 192, static_cast<int>((ids[i] + slot) & 0x7F), 192);
            done_flags[slot].store(true, std::memory_order_release);
            return true;
        },
        [&](int slot, std::string&) -> bool {
            while (!done_flags[slot].load(std::memory_order_acquire)) {}
            return true;
        },
        [&]() {});

    std::array<std::vector<int64_t>, 4> sids;
    for (int s = 0; s < 4; ++s) sids[s] = {100 + s, 200 + s, 300 + s, 400 + s};
    const int32_t draft_toks[4] = {10, 20, 30, 40};
    const uint64_t sig = EngramPrefetchScheduler::round_signature(512, draft_toks, 4);
    std::string err;
    bool ok_kick = sched.kick_pre_verify(sig, sids, err);
    bool ok_reuse = sched.ensure_round_prefetched(sig, sids, err);  // must reuse with 0 re-kick!
    bool ok_segs = true;
    for (int seg = 0; seg < plan.n_segments; ++seg) {
        const uint8_t* raw = nullptr;
        std::size_t rows = 0;
        if (!sched.wait_for_segment(seg, raw, rows, err)) ok_segs = false;
        if (seg > 0 && (!raw || rows != 4 || raw[0] != static_cast<uint8_t>((100 + (seg - 1) + (seg - 1)) & 0x7F))) ok_segs = false;
    }
    sched.cancel_on_rewind();
    const auto& tel = sched.telemetry();
    record("EngramPrefetchScheduler pre-verify + 4-seg",
           ok_kick && ok_reuse && ok_segs && tel.pre_verify_kicks == 1 && tel.pre_verify_hits == 1 && tel.pre_verify_rewinds == 1,
           "pre-verify reuse=1, 4 segment waits PASS, rewind cancel PASS");

    // RowClockCacheV2 stress test: 262,144 capacity, 400K inserts + lookups + evictions
    RowClockCacheV2 cache;
    cache.init(262144, 192);
    std::vector<uint8_t> row(192), out(192);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint64_t id = 0; id < 300000; ++id) {
        row[0] = static_cast<uint8_t>(id & 0xFFu);
        row[191] = static_cast<uint8_t>((id >> 8) & 0xFFu);
        cache.insert(id, row.data());
    }
    int hits_verified = 0;
    bool data_ok = true;
    for (uint64_t id = 250000; id < 300000; ++id) {
        if (cache.lookup_copy(id, out.data())) {
            ++hits_verified;
            if (out[0] != static_cast<uint8_t>(id & 0xFFu) || out[191] != static_cast<uint8_t>((id >> 8) & 0xFFu))
                data_ok = false;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::snprintf(msg, sizeof(msg), "300K ins + 50K lkp in %.1f ms (hits=%d, evict=%llu, 16 shards)",
                  ms, hits_verified, static_cast<unsigned long long>(cache.evictions()));
    record("RowClockCacheV2 16-shard flat open-addr", data_ok && hits_verified > 45000 && cache.evictions() > 30000, msg);
}

// ===============================================================================================================
// TEST SUITE 4: ARCH-8 (EP-2 Intra-Layer Multi-GPU Latent Split + CUDA-Graph Mailbox Protocol)
// ===============================================================================================================
void test_arch8_ep2_latent_split(cudaStream_t st0) {
    std::printf("\n=== [ARCH-8] EP-2 Intra-Layer Multi-GPU Latent Split (3.0 KiB/tok, CUDA-Graph Safe) ===\n");
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;

    // 4A. Planner verification: symmetric 2x24GB & asymmetric 5080 (960 GB/s) + 4060Ti (288 GB/s)
    Ep2PlanInput in{};
    in.n_moe_layers = 41;
    in.n_experts = 512;
    in.top_k = 16;
    in.window_rows = 8;
    in.layer_expert_bytes = {1774000ull};  // IQ2_XXS ~1.774 MB/exp -> 37.2 GB total
    auto zprof = make_synthetic_zipf_profile(41, 512, 1.05);
    in.prior_heat = zprof.p_hit;
    in.cap_bytes[0] = 22ull * GiB;
    in.cap_bytes[1] = 22ull * GiB;
    in.bw_gbps[0] = 1008.0;
    in.bw_gbps[1] = 1008.0;
    const Ep2Plan sym = plan_ep2_latent_split(in);

    in.cap_bytes[0] = 15ull * GiB;
    in.cap_bytes[1] = 15ull * GiB;
    in.bw_gbps[0] = 960.0;
    in.bw_gbps[1] = 288.0;
    const Ep2Plan asym = plan_ep2_latent_split(in);

    char msg[200];
    std::snprintf(msg, sizeof(msg), "2x4090: s0=%.2f heat=(%.2f/%.2f) sp=%.2fx | 5080+4060Ti: s0=%.2f sp=%.2fx",
                  sym.chosen_share0, sym.heat_share[0], sym.heat_share[1], sym.est_speedup,
                  asym.chosen_share0, asym.est_speedup);
    record("plan_ep2_latent_split (sym + asym + overflow)",
           sym.ok && sym.all_in_vram && sym.est_speedup > 1.7 && asym.ok && asym.chosen_share0 > 0.60, msg);

    // 4B. CUDA-Graph-Captured Dual-Stream EP-2 Mailbox Verification (BOTH BitExactRows & PartialSum!)
    cudaStream_t st1;
    CK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking));
    const int T = 8;
    const int n_pairs = T * kEp2TopK;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<int32_t> h_ids(n_pairs);
    std::vector<float> h_wts(n_pairs), h_lat(T * kEp2LatentDim), h_rows(n_pairs * kEp2LatentDim), h_sh(T * kEp2LatentDim);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < kEp2TopK; ++k) {
            h_ids[t * kEp2TopK + k] = (t * 29 + k * 31) % 512;
            h_wts[t * kEp2TopK + k] = 0.05f + 0.01f * static_cast<float>(k);
        }
    }
    for (auto& v : h_lat) v = nd(rng);
    for (auto& v : h_rows) v = nd(rng);
    for (auto& v : h_sh) v = nd(rng) * 0.2f;

    // Exact single-GPU combine reference (exact k=0..15 FMA order matching moe_combine_multi!)
    std::vector<float> ref_out(T * kEp2LatentDim);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < kEp2LatentDim; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < kEp2TopK; ++k) {
                const int p = t * kEp2TopK + k;
                acc = (k == 0) ? (h_rows[p * kEp2LatentDim + d] * h_wts[p])
                               : std::fmaf(h_rows[p * kEp2LatentDim + d], h_wts[p], acc);
            }
            ref_out[t * kEp2LatentDim + d] = acc + h_sh[t * kEp2LatentDim + d];
        }
    }

    int32_t *d_ids0, *d_ids0_m, *d_ids1_m;
    float *d_wts0, *d_wts1, *d_lat0, *d_lat1, *d_rows0, *d_rows1, *d_sh, *d_out;
    CK(cudaMalloc(&d_ids0, n_pairs * 4));
    CK(cudaMalloc(&d_ids0_m, n_pairs * 4));
    CK(cudaMalloc(&d_ids1_m, n_pairs * 4));
    CK(cudaMalloc(&d_wts0, n_pairs * 4));
    CK(cudaMalloc(&d_wts1, n_pairs * 4));
    CK(cudaMalloc(&d_lat0, h_lat.size() * 4));
    CK(cudaMalloc(&d_lat1, h_lat.size() * 4));
    CK(cudaMalloc(&d_rows0, h_rows.size() * 4));
    CK(cudaMalloc(&d_rows1, h_rows.size() * 4));
    CK(cudaMalloc(&d_sh, h_sh.size() * 4));
    CK(cudaMalloc(&d_out, ref_out.size() * 4));
    CK(cudaMemcpy(d_ids0, h_ids.data(), n_pairs * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts0, h_wts.data(), n_pairs * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lat0, h_lat.data(), h_lat.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rows0, h_rows.data(), h_rows.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rows1, h_rows.data(), h_rows.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));

    for (Ep2ReturnMode mode : {Ep2ReturnMode::BitExactRows, Ep2ReturnMode::PartialSum}) {
        Ep2LatentChannel ch;
        std::string err;
        bool ok_i = ch.init(0, 0, sym, mode, err);
        cudaGraph_t g0 = nullptr, g1 = nullptr;
        cudaGraphExec_t ge0 = nullptr, ge1 = nullptr;
        CK(cudaStreamBeginCapture(st0, cudaStreamCaptureModeThreadLocal));
        ch.primary_dispatch(0, T, d_ids0, d_wts0, d_lat0, d_ids0_m, st0);
        ch.primary_finish(0, T, d_rows0, d_ids0, d_wts0, d_sh, d_out, st0);
        CK(cudaStreamEndCapture(st0, &g0));
        CK(cudaGraphInstantiate(&ge0, g0, 0));

        CK(cudaStreamBeginCapture(st1, cudaStreamCaptureModeThreadLocal));
        ch.peer_receive(0, T, d_ids1_m, d_wts1, d_lat1, st1);
        ch.peer_publish(T, d_ids1_m, d_wts1, d_rows1, st1);
        CK(cudaStreamEndCapture(st1, &g1));
        CK(cudaGraphInstantiate(&ge1, g1, 0));

        // Replay BOTH captured CUDA graphs concurrently 25 times (zero host syncs between layers!)
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 25; ++it) {
            CK(cudaGraphLaunch(ge1, st1));
            CK(cudaGraphLaunch(ge0, st0));
        }
        CK(cudaStreamSynchronize(st0));
        CK(cudaStreamSynchronize(st1));
        const double us_per_layer = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count() / 25.0;

        std::vector<float> got(ref_out.size());
        CK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
        const uint64_t bdiff = exact_bit_mismatches(got, ref_out);
        const double cs = cosine_sim(got, ref_out);
        std::snprintf(msg, sizeof(msg), "T=8 25x GraphReplay bit_diffs=%llu cos=%.8f %.1f us/layer",
                      static_cast<unsigned long long>(bdiff), cs, us_per_layer);
        if (mode == Ep2ReturnMode::BitExactRows) {
            record("Ep2LatentChannel Graph (BitExactRows 0-ULP)", ok_i && bdiff == 0, msg);
        } else {
            record("Ep2LatentChannel Graph (PartialSum 6KiB/t)", ok_i && cs >= 0.999999, msg);
        }
        CK(cudaGraphExecDestroy(ge0)); CK(cudaGraphDestroy(g0));
        CK(cudaGraphExecDestroy(ge1)); CK(cudaGraphDestroy(g1));
        ch.shutdown();
    }

    CK(cudaFree(d_ids0)); CK(cudaFree(d_ids0_m)); CK(cudaFree(d_ids1_m));
    CK(cudaFree(d_wts0)); CK(cudaFree(d_wts1)); CK(cudaFree(d_lat0)); CK(cudaFree(d_lat1));
    CK(cudaFree(d_rows0)); CK(cudaFree(d_rows1)); CK(cudaFree(d_sh)); CK(cudaFree(d_out));
    CK(cudaStreamDestroy(st1));
}

// ===============================================================================================================
// TEST SUITE 5: ARCH-9 (Cross-Backend `strata::io::DirectIoQueue` & `SsdPrefillReadAhead`)
// ===============================================================================================================
void test_arch9_direct_io_queue() {
    std::printf("\n=== [ARCH-9] Shared Cross-Backend strata::io::DirectIoQueue & SsdPrefillReadAhead ===\n");
    const std::string fpath = "arch_addons_v2_io_test.bin";
    const std::size_t file_sz = 16u << 20;  // 16 MiB test file
    std::vector<uint8_t> payload(file_sz);
    for (std::size_t i = 0; i < file_sz; ++i) payload[i] = static_cast<uint8_t>((i * 131u + (i >> 12) * 17u) & 0xFFu);
    {
        std::ofstream os(fpath, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }

    strata::io::DirectIoFile f;
    bool ok_open = f.open(fpath, true);
    strata::io::DirectIoQueue q(16, true);

    // Unaligned + aligned exact reads + demand promotion + cancellation
    const int N = 16;
    std::vector<uint64_t> offs(N), lens(N);
    std::vector<std::vector<uint8_t>> bufs(N);
    std::vector<uint8_t*> ptrs(N);
    for (int i = 0; i < N; ++i) {
        offs[i] = static_cast<uint64_t>(i) * 700000ull + (i * 137u);  // deliberately unaligned!
        lens[i] = 262144ull + (i * 513u);
        bufs[i].resize(static_cast<std::size_t>(lens[i]));
        ptrs[i] = bufs[i].data();
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok_io = q.submit_and_wait(&f, offs.data(), lens.data(), ptrs.data(), N, false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    bool match = ok_io;
    for (int i = 0; i < N && match; ++i) {
        if (std::memcmp(bufs[i].data(), payload.data() + offs[i], static_cast<std::size_t>(lens[i])) != 0) match = false;
    }

    // SsdPrefillReadAhead double-buffered 3-plane layer read
    strata::io::SsdPrefillReadAhead ra;
    const std::size_t plane_sz[3] = {4u << 20, 4u << 20, 4u << 20};
    const uint64_t plane_off[3] = {0, 4u << 20, 8u << 20};
    const strata::io::DirectIoFile* files3[3] = {&f, &f, &f};
    const uint8_t* out_planes[3] = {};
    bool ok_ra = ra.init(12u << 20) &&
                 ra.start_layer(q, 0, 1, files3, plane_off, plane_sz, files3) &&
                 ra.wait_layer(q, 0, out_planes);
    for (int r = 0; r < 3 && ok_ra; ++r) {
        if (std::memcmp(out_planes[r], payload.data() + plane_off[r], plane_sz[r]) != 0) ok_ra = false;
    }
    const int sc_rec = strata::io::SsdPrefillReadAhead::recommended_superchunk(1500.0, 20.0, 5.0, 32768);
    const uint64_t avail_ram = strata::io::available_ram_bytes();
    const bool was_direct = f.direct_ok();
    const uint64_t dir_mb = q.direct_bytes() >> 20;
    const uint64_t buf_mb = q.buffered_bytes() >> 20;
    ra.release();
    f.close();
    std::remove(fpath.c_str());

    char msg[200];
    std::snprintf(msg, sizeof(msg), "backend=%s direct=%d direct_MiB=%llu buf_MiB=%llu sc=%d avail_ram=%.1fGiB (%.2f ms)",
                  q.backend_name(), was_direct ? 1 : 0,
                  static_cast<unsigned long long>(dir_mb), static_cast<unsigned long long>(buf_mb),
                  sc_rec, static_cast<double>(avail_ram) / (1024.0 * 1024.0 * 1024.0), ms);
    record("strata::io::DirectIoQueue + ReadAhead", ok_open && match && ok_ra && sc_rec == 6144 && avail_ram > 0, msg);
}

}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("arch_addons_v2_test on GPU %d: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    mla_indexer_v2_stats_reset();
    dense_packed_hc_v2_stats_reset();

    test_arch3_mla_and_indexer(st);
    test_arch5_dense_hc_r4_strp(st);
    test_arch2_engram_prefetch();
    test_arch8_ep2_latent_split(st);
    test_arch9_direct_io_queue();

    const auto s3 = mla_indexer_v2_stats();
    const auto s5 = dense_packed_hc_v2_stats();
    std::printf("\n=== Dispatch Proof Telemetry ===\n");
    std::printf("  ARCH-3: whole_row_mla=%llu fp8_mla_v2=%llu q8_planar=%llu radix_topk=%llu pool_multi=%llu tc_score=%llu\n",
                static_cast<unsigned long long>(s3.whole_row_mla_calls),
                static_cast<unsigned long long>(s3.fp8_mla_v2_calls),
                static_cast<unsigned long long>(s3.q8_planar_mla_calls),
                static_cast<unsigned long long>(s3.radix_topk_calls),
                static_cast<unsigned long long>(s3.fused_pool_multi_calls),
                static_cast<unsigned long long>(s3.tc_score_bf16_calls));
    std::printf("  ARCH-5: q8_packed=%llu q6_packed=%llu q4_packed=%llu hc_pre_v2=%llu hc_post_v2=%llu r4_blocks=%llu r4_mmvq=%llu\n",
                static_cast<unsigned long long>(s5.q8_packed_calls),
                static_cast<unsigned long long>(s5.q6_packed_calls),
                static_cast<unsigned long long>(s5.q4_packed_calls),
                static_cast<unsigned long long>(s5.hc_pre_v2_calls),
                static_cast<unsigned long long>(s5.hc_post_v2_calls),
                static_cast<unsigned long long>(s5.r4_repack_blocks),
                static_cast<unsigned long long>(s5.r4_mmvq_calls));

    CK(cudaStreamDestroy(st));
    std::printf("\nSUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
