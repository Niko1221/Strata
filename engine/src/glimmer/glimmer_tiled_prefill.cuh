#pragma once
// engine/src/glimmer/glimmer_tiled_prefill.cuh
// Clean-room MIT Coalesced Prefill Dequantizers (NVFP4-LT, MXFP8, FP8-E4M3, FP16, BF16)
// directly from all 10 Zero-Extra-VRAM 16-Row In-Place MMA-Tiled Weight Layouts:
//   Q4_K, Q6_K, Q3_K, Q2_K, IQ4_XS, Q5_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS.
//
// Unlocks zero-overhead 16-row MMA-tiling across Blackwell (sm_120), Ada (sm_89),
// Ampere (sm_86/sm_80), and Turing (sm_75) without sacrificing FP8/MXFP8/NVFP4 prefill!
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors

#include "glimmer_mxfp8_prefill.cuh"
#include "glimmer_nvfp4_prefill.cuh"
#include "glimmer_tiled_iq_inplace.cuh"
#include "glimmer_tiled_sm86.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#include <cuda_fp4.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::glimmer::tiled_pf {

namespace detail {

using strata::glimmer::tiled86::Q4KTiledChunk;
using strata::glimmer::tiled86::Q6KTiledChunk;
using strata::glimmer::tiled86::Q3KTiledChunk;
using strata::glimmer::tiled86::Q2KTiledChunk;
using strata::glimmer::tiled86::IQ4XSTiledChunk;
using strata::glimmer::tiled86::detail::decode_k4_pair;
using strata::glimmer::tiled86::detail::q3k_get_sc_t86;
using strata::glimmer::tiled_ext::Q5KTiledChunk;
using strata::glimmer::tiled_ext::IQ3STiledChunk;
using strata::glimmer::tiled_ext::IQ3XXSTiledChunk;
using strata::glimmer::tiled_ext::IQ2STiledChunk;
using strata::glimmer::tiled_ext::IQ2XSTiledChunk;
using strata::glimmer::tiled_ext::detail::apply_sign4_i8x4;

// Decode 8 consecutive floats of row `r_in_tile` (0..15) in 16-row tile `wc` at lane `lane` (0..31):
//   subblock b = lane >> 2 (0..7, each 32 elements)
//   quarter  q = lane & 3  (0..3, 8 elements: 8*q .. 8*q + 7 inside subblock b -> col = 32*b + 8*q + 0..7)
// Note: 1 warp (32 lanes) decodes one full 256-element super-block in exact contiguous column order!
template <int KIND, typename ChunkT>
__device__ __forceinline__ void decode_tiled_8vals(
    const ChunkT& wc, int r, int lane, float (&v)[8]) {
    const int b = lane >> 2;       // 0..7 (32-element subblock)
    const int q = lane & 3;        // 0..3 (8-element group inside subblock b)
    const int half16 = q >> 1;     // 0 = elements 0..15, 1 = elements 16..31 of subblock b
    const int tig0 = (q & 1) * 2;  // 0 or 2 -> tig = tig0 (elems 0..3) and tig0+1 (elems 4..7)
    const int g = r & 7;
    const bool hi_row = (r >= 8);
    const int mma_lane0 = (g << 2) | tig0;
    const int mma_lane1 = mma_lane0 + 1;

    if constexpr (KIND == tiled86::kQ4K) {
        const uint4 mv = __ldg(&wc.meta[r]);
        const half2 dm = *reinterpret_cast<const half2*>(&mv.x);
        const float d = __low2float(dm), mn_d = -__high2float(dm);
        const int j = b >> 1;
        float sc_lo, mn_lo, sc_hi, mn_hi;
        decode_k4_pair(mv.y, mv.z, mv.w, j, sc_lo, mn_lo, sc_hi, mn_hi);
        const bool is_hi = (b & 1) != 0;
        const float dw = d * (is_hi ? sc_hi : sc_lo);
        const float mb = mn_d * (is_hi ? mn_hi : mn_lo);
        const uint4 qv0 = __ldg(&wc.qs[j][mma_lane0]);
        const uint4 qv1 = __ldg(&wc.qs[j][mma_lane1]);
        const uint32_t w0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t w1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t p0 = is_hi ? ((w0 >> 4) & 0x0F0F0F0Fu) : (w0 & 0x0F0F0F0Fu);
        const uint32_t p1 = is_hi ? ((w1 >> 4) & 0x0F0F0F0Fu) : (w1 & 0x0F0F0F0Fu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = fmaf(dw, static_cast<float>((p0 >> (8 * k)) & 0xFFu), mb);
            v[k + 4] = fmaf(dw, static_cast<float>((p1 >> (8 * k)) & 0xFFu), mb);
        }
    } else if constexpr (KIND == tiled86::kQ6K) {
        const float d = __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const int n = b >> 2;
        const int q_id = b & 3;
        const int p = q_id & 1;
        const int hi = q_id >> 1;
        const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
        const float dw = d * static_cast<float>(__ldg(&wc.sc[2 * b + half16][r]));
        const uint4 ql0 = __ldg(&wc.ql[2 * n + p][mma_lane0]);
        const uint4 ql1 = __ldg(&wc.ql[2 * n + p][mma_lane1]);
        const uint4 qh0 = __ldg(&wc.qh[n][mma_lane0]);
        const uint4 qh1 = __ldg(&wc.qh[n][mma_lane1]);
        const uint32_t lw0 = hi_row ? (half16 ? ql0.w : ql0.z) : (half16 ? ql0.y : ql0.x);
        const uint32_t lw1 = hi_row ? (half16 ? ql1.w : ql1.z) : (half16 ? ql1.y : ql1.x);
        const uint32_t hw0 = hi_row ? (half16 ? qh0.w : qh0.z) : (half16 ? qh0.y : qh0.x);
        const uint32_t hw1 = hi_row ? (half16 ? qh1.w : qh1.z) : (half16 ? qh1.y : qh1.x);
        const uint32_t a0 = (hi ? ((lw0 >> 4) & 0x0F0F0F0Fu) : (lw0 & 0x0F0F0F0Fu)) | (((hw0 >> qh_sh) & 0x03030303u) << 4);
        const uint32_t a1 = (hi ? ((lw1 >> 4) & 0x0F0F0F0Fu) : (lw1 & 0x0F0F0F0Fu)) | (((hw1 >> qh_sh) & 0x03030303u) << 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int>((a0 >> (8 * k)) & 0xFFu) - 32);
            v[k + 4] = dw * static_cast<float>(static_cast<int>((a1 >> (8 * k)) & 0xFFu) - 32);
        }
    } else if constexpr (KIND == tiled86::kQ3K) {
        const float d = __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const uint32_t s0 = __ldg(&wc.sc0[r]), s1 = __ldg(&wc.sc1[r]), s2 = __ldg(&wc.sc2[r]);
        const float dw = d * static_cast<float>(q3k_get_sc_t86(s0, s1, s2, 2 * b + half16));
        const int n = b >> 2, s = b & 3;
        const uint32_t hsh = static_cast<uint32_t>(b), qsh = static_cast<uint32_t>(2 * s);
        const uint4 hm0 = __ldg(&wc.hmask[mma_lane0]), hm1 = __ldg(&wc.hmask[mma_lane1]);
        const uint4 qv0 = __ldg(&wc.qs[n][mma_lane0]), qv1 = __ldg(&wc.qs[n][mma_lane1]);
        const uint32_t qw0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t qw1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t hw0 = hi_row ? (half16 ? hm0.w : hm0.z) : (half16 ? hm0.y : hm0.x);
        const uint32_t hw1 = hi_row ? (half16 ? hm1.w : hm1.z) : (half16 ? hm1.y : hm1.x);
        const uint32_t a0 = ((qw0 >> qsh) & 0x03030303u) | (((~((hw0 >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
        const uint32_t a1 = ((qw1 >> qsh) & 0x03030303u) | (((~((hw1 >> hsh) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int8_t>((a0 >> (8 * k)) & 0xFFu));
            v[k + 4] = dw * static_cast<float>(static_cast<int8_t>((a1 >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (KIND == tiled86::kQ2K) {
        const uint32_t dmu = __ldg(&wc.dm[r]);
        const half2 dm = *reinterpret_cast<const half2*>(&dmu);
        const float d = __low2float(dm), mn_d = -__high2float(dm);
        const uint4 scv = __ldg(&wc.sc[r]);
        const uint32_t sc_arr[4] = {scv.x, scv.y, scv.z, scv.w};
        const uint32_t sc_byte = (sc_arr[b >> 1] >> ((b & 1) * 16 + half16 * 8)) & 0xFFu;
        const float dw = d * static_cast<float>(sc_byte & 0xFu);
        const float mb = mn_d * static_cast<float>(sc_byte >> 4);
        const int n = b >> 2, s = b & 3;
        const uint32_t sh = static_cast<uint32_t>(2 * s);
        const uint4 qv0 = __ldg(&wc.qs[n][mma_lane0]), qv1 = __ldg(&wc.qs[n][mma_lane1]);
        const uint32_t qw0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t qw1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t a0 = (qw0 >> sh) & 0x03030303u;
        const uint32_t a1 = (qw1 >> sh) & 0x03030303u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = fmaf(dw, static_cast<float>((a0 >> (8 * k)) & 0xFFu), mb);
            v[k + 4] = fmaf(dw, static_cast<float>((a1 >> (8 * k)) & 0xFFu), mb);
        }
    } else if constexpr (KIND == tiled86::kIQ4XS) {
        static constexpr int8_t kIq4Lut[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const uint2 m = __ldg(&wc.meta[r]);
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(m.x & 0xFFFFu)));
        const uint32_t sh16 = m.x >> 16;
        const uint32_t sc_l = (m.y >> (4 * b)) & 0xFu;
        const uint32_t sc_h = (sh16 >> (2 * b)) & 0x3u;
        const float dw = d * static_cast<float>(static_cast<int>(sc_l | (sc_h << 4)) - 32);
        const int j = b >> 1;
        const uint4 qv0 = __ldg(&wc.qs[j][mma_lane0]), qv1 = __ldg(&wc.qs[j][mma_lane1]);
        const uint32_t w0 = hi_row ? ((b & 1) ? qv0.w : qv0.z) : ((b & 1) ? qv0.y : qv0.x);
        const uint32_t w1 = hi_row ? ((b & 1) ? qv1.w : qv1.z) : ((b & 1) ? qv1.y : qv1.x);
        const uint32_t n0 = half16 ? (w0 >> 16) : (w0 & 0xFFFFu);
        const uint32_t n1 = half16 ? (w1 >> 16) : (w1 & 0xFFFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(kIq4Lut[(n0 >> (4 * k)) & 0xFu]);
            v[k + 4] = dw * static_cast<float>(kIq4Lut[(n1 >> (4 * k)) & 0xFu]);
        }
    } else if constexpr (KIND == tiled_ext::kQ5K) {
        const uint4 mv = __ldg(&wc.meta[r]);
        const half2 dm = *reinterpret_cast<const half2*>(&mv.x);
        const float d = __low2float(dm), mn_d = -__high2float(dm);
        const int j = b >> 1;
        float sc_lo, mn_lo, sc_hi, mn_hi;
        decode_k4_pair(mv.y, mv.z, mv.w, j, sc_lo, mn_lo, sc_hi, mn_hi);
        const bool is_hi = (b & 1) != 0;
        const float dw = d * (is_hi ? sc_hi : sc_lo);
        const float mb = mn_d * (is_hi ? mn_hi : mn_lo);
        const uint32_t hsh = static_cast<uint32_t>(b);
        const uint4 qv0 = __ldg(&wc.qs[j][mma_lane0]), qv1 = __ldg(&wc.qs[j][mma_lane1]);
        const uint4 hv0 = __ldg(&wc.qh[mma_lane0]),    hv1 = __ldg(&wc.qh[mma_lane1]);
        const uint32_t w0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t w1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t hw0 = hi_row ? (half16 ? hv0.w : hv0.z) : (half16 ? hv0.y : hv0.x);
        const uint32_t hw1 = hi_row ? (half16 ? hv1.w : hv1.z) : (half16 ? hv1.y : hv1.x);
        const uint32_t p0 = (is_hi ? ((w0 >> 4) & 0x0F0F0F0Fu) : (w0 & 0x0F0F0F0Fu)) | (((hw0 >> hsh) & 0x01010101u) << 4);
        const uint32_t p1 = (is_hi ? ((w1 >> 4) & 0x0F0F0F0Fu) : (w1 & 0x0F0F0F0Fu)) | (((hw1 >> hsh) & 0x01010101u) << 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = fmaf(dw, static_cast<float>((p0 >> (8 * k)) & 0xFFu), mb);
            v[k + 4] = fmaf(dw, static_cast<float>((p1 >> (8 * k)) & 0xFFu), mb);
        }
    } else if constexpr (KIND == tiled_ext::kIQ3S) {
        const float d = __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const uint32_t sc = __ldg(&wc.scales[r]);
        const float dw = d * static_cast<float>(1u + 2u * ((sc >> (4 * b)) & 0xFu));
        const int n = b >> 2, s = b & 3;
        const uint32_t sh8 = static_cast<uint32_t>(8 * s);
        const uint2 qh = __ldg(&wc.qh[r]);
        const uint32_t hb = (((n == 0) ? qh.x : qh.y) >> sh8) & 0xFFu;
        const uint4 qv0 = __ldg(&wc.qs[n][mma_lane0]), qv1 = __ldg(&wc.qs[n][mma_lane1]);
        const uint4 sv0 = __ldg(&wc.signs[mma_lane0]), sv1 = __ldg(&wc.signs[mma_lane1]);
        const uint32_t qw0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t qw1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t sw0 = hi_row ? ((n == 0) ? sv0.z : sv0.w) : ((n == 0) ? sv0.x : sv0.y);
        const uint32_t sw1 = hi_row ? ((n == 0) ? sv1.z : sv1.w) : ((n == 0) ? sv1.x : sv1.y);
        const uint32_t idx0 = ((qw0 >> sh8) & 0xFFu) | ((hb << (8 - (half16 * 4 + tig0))) & 256u);
        const uint32_t idx1 = ((qw1 >> sh8) & 0xFFu) | ((hb << (8 - (half16 * 4 + tig0 + 1))) & 256u);
        const uint32_t sgn0 = ((sw0 >> sh8) >> (half16 * 4)) & 0xFu;
        const uint32_t sgn1 = ((sw1 >> sh8) >> (half16 * 4)) & 0xFu;
        const uint32_t a0 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx0]), sgn0);
        const uint32_t a1 = apply_sign4_i8x4(__ldg(&strata::nemochonk::iq::c_iq3s_grid[idx1]), sgn1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int8_t>((a0 >> (8 * k)) & 0xFFu));
            v[k + 4] = dw * static_cast<float>(static_cast<int8_t>((a1 >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (KIND == tiled_ext::kIQ3XXS) {
        const float d = 0.5f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const int n = b >> 2, s = b & 3;
        const uint32_t sh8 = static_cast<uint32_t>(8 * s);
        const uint4 sas_v = __ldg(&wc.sas[n][r]);
        const uint32_t sas_a[4] = {sas_v.x, sas_v.y, sas_v.z, sas_v.w};
        const uint32_t aux = sas_a[s];
        const float dw = d * static_cast<float>(1u + 2u * (aux >> 28));
        const uint8_t sb = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[(aux >> (7 * q)) & 127u]);
        const uint4 qv0 = __ldg(&wc.qs[n][mma_lane0]), qv1 = __ldg(&wc.qs[n][mma_lane1]);
        const uint32_t qw0 = hi_row ? (half16 ? qv0.w : qv0.z) : (half16 ? qv0.y : qv0.x);
        const uint32_t qw1 = hi_row ? (half16 ? qv1.w : qv1.z) : (half16 ? qv1.y : qv1.x);
        const uint32_t a0 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qw0 >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sb & 0xFu);
        const uint32_t a1 = apply_sign4_i8x4((__ldg(&strata::nemochonk::iq::c_iq3xxs_grid[(qw1 >> sh8) & 0xFFu]) >> 1) & 0x7F7F7F7Fu, sb >> 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int8_t>((a0 >> (8 * k)) & 0xFFu));
            v[k + 4] = dw * static_cast<float>(static_cast<int8_t>((a1 >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (KIND == tiled_ext::kIQ2S) {
        const float d = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const int n = b >> 2, s = b & 3;
        const uint32_t sh8 = static_cast<uint32_t>(8 * s);
        const uint2 sc = __ldg(&wc.scales[r]), qh = __ldg(&wc.qh[r]);
        const uint32_t sc_b = (((n == 0) ? sc.x : sc.y) >> sh8) & 0xFFu;
        const uint32_t qh_b = (((n == 0) ? qh.x : qh.y) >> sh8) & 0xFFu;
        const float dw = d * static_cast<float>(1u + 2u * (half16 ? (sc_b >> 4) : (sc_b & 0xFu)));
        const int mma_lane_q = (g << 2) | q; // l = q in 0..3 holds all 8 weights!
        const uint4 qv = __ldg(&wc.qs[n][mma_lane_q]);
        const uint32_t q_byte = ((hi_row ? qv.z : qv.x) >> sh8) & 0xFFu;
        const uint32_t sgn_b  = ((hi_row ? qv.w : qv.y) >> sh8) & 0xFFu;
        const uint32_t idx = q_byte | ((qh_b << (8 - 2 * q)) & 0x300u);
        const uint64_t gv = __ldg(&strata::nemochonk::iq::c_iq2s_grid[idx]);
        const uint32_t a0 = apply_sign4_i8x4(static_cast<uint32_t>(gv), sgn_b & 0xFu);
        const uint32_t a1 = apply_sign4_i8x4(static_cast<uint32_t>(gv >> 32), sgn_b >> 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int8_t>((a0 >> (8 * k)) & 0xFFu));
            v[k + 4] = dw * static_cast<float>(static_cast<int8_t>((a1 >> (8 * k)) & 0xFFu));
        }
    } else if constexpr (KIND == tiled_ext::kIQ2XS) {
        const float d = 0.125f * __half2float(__ushort_as_half(__ldg(&wc.d_f16[r])));
        const int n = b >> 2, s = b & 3;
        const uint32_t sh8 = static_cast<uint32_t>(8 * s);
        const uint2 sc = __ldg(&wc.scales[r]);
        const uint32_t sc_b = (((n == 0) ? sc.x : sc.y) >> sh8) & 0xFFu;
        const float dw = d * static_cast<float>(1u + 2u * (half16 ? (sc_b >> 4) : (sc_b & 0xFu)));
        const int mma_lane_q = (g << 2) | q;
        const uint4 qv = __ldg(&wc.qs[n][mma_lane_q]);
        const uint32_t pair_w = hi_row ? ((s < 2) ? qv.z : qv.w) : ((s < 2) ? qv.x : qv.y);
        const uint32_t qw = (pair_w >> ((s & 1) * 16)) & 0xFFFFu;
        const uint64_t gv = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[qw & 511u]);
        const uint32_t sgn_b = __ldg(&strata::nemochonk::iq::c_ksigns_iq2xs[qw >> 9]);
        const uint32_t a0 = apply_sign4_i8x4(static_cast<uint32_t>(gv), sgn_b & 0xFu);
        const uint32_t a1 = apply_sign4_i8x4(static_cast<uint32_t>(gv >> 32), sgn_b >> 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[k]     = dw * static_cast<float>(static_cast<int8_t>((a0 >> (8 * k)) & 0xFFu));
            v[k + 4] = dw * static_cast<float>(static_cast<int8_t>((a1 >> (8 * k)) & 0xFFu));
        }
    }
}

// ---- Emitter 1: Tiled -> FP16 / BF16 (1 warp = 1 row x 256 cols, 4 warps/CTA) ----
template <int KIND, typename ChunkT, typename DstT>
__global__ void __launch_bounds__(128) k_dequant_tiled_f16bf16(
    const ChunkT* __restrict__ weights, DstT* __restrict__ dst,
    int row0, int tile_n, int K) {
    const int chunks = K >> 8;
    const int warp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_local = warp_id / chunks;
    const int ch = warp_id % chunks;
    if (row_local >= tile_n) return;
    const int abs_row = row0 + row_local;
    const int tile_idx = abs_row >> 4;
    const int r_in_tile = abs_row & 15;
    float v[8];
    decode_tiled_8vals<KIND, ChunkT>(weights[static_cast<size_t>(tile_idx) * chunks + ch], r_in_tile, lane, v);
    DstT* out = dst + static_cast<size_t>(row_local) * static_cast<size_t>(K) + static_cast<size_t>(ch) * 256u + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if constexpr (sizeof(DstT) == 2 && !std::is_same<DstT, __nv_bfloat16>::value) {
            out[k] = __float2half(v[k]);
        } else {
            out[k] = __float2bfloat16(v[k]);
        }
    }
}

// ---- Emitter 2: Tiled -> FP8 E4M3 (Ada sm_89 / Blackwell sm_120, scaled by w_scale) ----
template <int KIND, typename ChunkT>
__global__ void __launch_bounds__(128) k_dequant_tiled_fp8_e4m3(
    const ChunkT* __restrict__ weights, __nv_fp8_e4m3* __restrict__ dst,
    int row0, int tile_n, int K, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int chunks = K >> 8;
    const int warp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_local = warp_id / chunks;
    const int ch = warp_id % chunks;
    if (row_local >= tile_n) return;
    const int abs_row = row0 + row_local;
    const int tile_idx = abs_row >> 4;
    const int r_in_tile = abs_row & 15;
    float v[8];
    decode_tiled_8vals<KIND, ChunkT>(weights[static_cast<size_t>(tile_idx) * chunks + ch], r_in_tile, lane, v);
    uint16_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = mxfp8::detail::cvt_e4m3x2_f32(v[2 * k] * w_scale, v[2 * k + 1] * w_scale);
    }
    uint2 out_u2 = make_uint2(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
                              static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16));
    *reinterpret_cast<uint2*>(dst + static_cast<size_t>(row_local) * static_cast<size_t>(K) +
                              static_cast<size_t>(ch) * 256u + lane * 8) = out_u2;
#else
    (void)weights; (void)dst; (void)row0; (void)tile_n; (void)K; (void)w_scale;
#endif
}

// ---- Emitter 3: Tiled -> Blackwell MXFP8 (E4M3 + swizzled VEC32_UE8M0) ----
template <int KIND, typename ChunkT>
__global__ void __launch_bounds__(128) k_dequant_tiled_mxfp8(
    const ChunkT* __restrict__ weights,
    uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sf,
    int row0, int tile_n, int rows_pad, int K, int kb32_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int chunks = K >> 8;
    const int warp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_local = warp_id / chunks;
    const int ch = warp_id % chunks;
    if (row_local >= rows_pad) return;
    if (row_local >= tile_n) {
        if ((lane & 3) == 0) {
            const int kb = ch * 8 + (lane >> 2);
            out_sf[mxfp8::detail::sf_swizzle_off(row_local, kb, kb32_pad)] = 0x7Fu;
        }
        return;
    }
    const int abs_row = row0 + row_local;
    const int tile_idx = abs_row >> 4;
    const int r_in_tile = abs_row & 15;
    float v[8];
    decode_tiled_8vals<KIND, ChunkT>(weights[static_cast<size_t>(tile_idx) * chunks + ch], r_in_tile, lane, v);

    // 4 lanes per 32-element MXFP8 scale block (lane & 3 = 0..3).
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, isfinite(v[k]) ? fabsf(v[k]) : 0.0f);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t ue8m0 = 1u;
    float inv = 0.0f;
    mxfp8::detail::amax_to_ue8m0(amax, ue8m0, inv);

    uint16_t p[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = mxfp8::detail::cvt_e4m3x2_f32(v[2 * k] * inv, v[2 * k + 1] * inv);
    }
    const uint2 out_u2 = make_uint2(static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16),
                                    static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16));
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row_local) * static_cast<size_t>(K) +
                              static_cast<size_t>(ch) * 256u + lane * 8) = out_u2;
    if ((lane & 3) == 0) {
        const int kb = ch * 8 + (lane >> 2);
        out_sf[mxfp8::detail::sf_swizzle_off(row_local, kb, kb32_pad)] = ue8m0;
    }
#else
    (void)weights; (void)out_fp8; (void)out_sf; (void)row0; (void)tile_n; (void)rows_pad; (void)K; (void)kb32_pad;
#endif
}

// ---- Emitter 4: Tiled -> Blackwell NVFP4-LT (contiguous E2M1 + swizzled VEC16_UE4M3, prescaled by 64.0f) ----
template <int KIND, typename ChunkT>
__global__ void __launch_bounds__(128) k_dequant_tiled_nvfp4_lt(
    const ChunkT* __restrict__ weights,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf,
    int row0, int tile_n, int rows_pad, int K, int kb16_pad) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    const int chunks = K >> 8;
    const int warp_id = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row_local = warp_id / chunks;
    const int ch = warp_id % chunks;
    if (row_local >= rows_pad) return;
    if (row_local >= tile_n) {
        if ((lane & 1) == 0) {
            const int kb16 = ch * 16 + (lane >> 1);
            out_sf[nvfp4lt::detail::sf_swizzle_off(row_local, kb16, kb16_pad)] = 0x00u;
        }
        return;
    }
    const int abs_row = row0 + row_local;
    const int tile_idx = abs_row >> 4;
    const int r_in_tile = abs_row & 15;
    float v[8];
    decode_tiled_8vals<KIND, ChunkT>(weights[static_cast<size_t>(tile_idx) * chunks + ch], r_in_tile, lane, v);

    // 2 lanes per 16-element NVFP4 scale block (lane & 1 = 0..1), prescaled by kGenericWeightScale (64.0f).
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = isfinite(v[k]) ? (v[k] * nvfp4lt::kGenericWeightScale) : 0.0f;
        v[k] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float s_sub = 0.0f;
    const uint8_t ue4m3 = nvfp4lt::detail::encode_ue4m3((amax > 0.0f) ? (amax * (1.0f / 6.0f)) : 0.0f, s_sub);
    const float inv = (s_sub > 0.0f && isfinite(s_sub)) ? (1.0f / s_sub) : 0.0f;

    const uint32_t packed = nvfp4lt::detail::pack8_f32_to_e2m1_u32(v, inv);
    *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(row_local) * static_cast<size_t>(K >> 1) +
                                 static_cast<size_t>(ch) * 128u + lane * 4) = packed;
    if ((lane & 1) == 0) {
        const int kb16 = ch * 16 + (lane >> 1);
        out_sf[nvfp4lt::detail::sf_swizzle_off(row_local, kb16, kb16_pad)] = ue4m3;
    }
#else
    (void)weights; (void)out_fp4; (void)out_sf; (void)row0; (void)tile_n; (void)rows_pad; (void)K; (void)kb16_pad;
#endif
}

template <typename Fn>
inline bool dispatch_any_tiled_kind(int kind, Fn&& fn) {
    switch (kind) {
    case tiled86::kQ4K:      return fn(std::integral_constant<int, tiled86::kQ4K>{},      static_cast<const Q4KTiledChunk*>(nullptr));
    case tiled86::kQ6K:      return fn(std::integral_constant<int, tiled86::kQ6K>{},      static_cast<const Q6KTiledChunk*>(nullptr));
    case tiled86::kQ3K:      return fn(std::integral_constant<int, tiled86::kQ3K>{},      static_cast<const Q3KTiledChunk*>(nullptr));
    case tiled86::kQ2K:      return fn(std::integral_constant<int, tiled86::kQ2K>{},      static_cast<const Q2KTiledChunk*>(nullptr));
    case tiled86::kIQ4XS:    return fn(std::integral_constant<int, tiled86::kIQ4XS>{},    static_cast<const IQ4XSTiledChunk*>(nullptr));
    case tiled_ext::kQ5K:    return fn(std::integral_constant<int, tiled_ext::kQ5K>{},    static_cast<const Q5KTiledChunk*>(nullptr));
    case tiled_ext::kIQ3S:   return fn(std::integral_constant<int, tiled_ext::kIQ3S>{},   static_cast<const IQ3STiledChunk*>(nullptr));
    case tiled_ext::kIQ3XXS: return fn(std::integral_constant<int, tiled_ext::kIQ3XXS>{}, static_cast<const IQ3XXSTiledChunk*>(nullptr));
    case tiled_ext::kIQ2S:   return fn(std::integral_constant<int, tiled_ext::kIQ2S>{},   static_cast<const IQ2STiledChunk*>(nullptr));
    case tiled_ext::kIQ2XS:  return fn(std::integral_constant<int, tiled_ext::kIQ2XS>{},  static_cast<const IQ2XSTiledChunk*>(nullptr));
    default: return false;
    }
}

} // namespace detail

// ---- Public Prefill Dequant & Tiled GEMM Wrappers ----

inline bool launch_dequant_any_tiled_fp16(
    int kind, const void* W, __half* dst, int row0, int tile_n, int K, cudaStream_t s) {
    if (tiled86::is_inplace_tiled(kind)) {
        return tiled86::launch_dequant_tiled_fp16(kind, W, dst, row0, tile_n, K, s);
    }
    if (!W || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(tile_n) * (K >> 8) + 3u) / 4u);
    return detail::dispatch_any_tiled_kind(kind, [&](auto kind_c, auto* ptr_tag) -> bool {
        using ChunkT = std::remove_const_t<std::remove_pointer_t<decltype(ptr_tag)>>;
        detail::k_dequant_tiled_f16bf16<kind_c.value, ChunkT, __half><<<blocks, 128, 0, s>>>(
            static_cast<const ChunkT*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    });
}

inline bool launch_dequant_any_tiled_bf16(
    int kind, const void* W, __nv_bfloat16* dst, int row0, int tile_n, int K, cudaStream_t s) {
    if (tiled86::is_inplace_tiled(kind)) {
        return tiled86::launch_dequant_tiled_bf16(kind, W, dst, row0, tile_n, K, s);
    }
    if (!W || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(tile_n) * (K >> 8) + 3u) / 4u);
    return detail::dispatch_any_tiled_kind(kind, [&](auto kind_c, auto* ptr_tag) -> bool {
        using ChunkT = std::remove_const_t<std::remove_pointer_t<decltype(ptr_tag)>>;
        detail::k_dequant_tiled_f16bf16<kind_c.value, ChunkT, __nv_bfloat16><<<blocks, 128, 0, s>>>(
            static_cast<const ChunkT*>(W), dst, row0, tile_n, K);
        return cudaGetLastError() == cudaSuccess;
    });
}

inline bool launch_dequant_any_tiled_fp8_e4m3(
    int kind, const void* W, __nv_fp8_e4m3* dst, int row0, int tile_n, int K, float w_scale, cudaStream_t s) {
    if (!W || !dst || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(tile_n) * (K >> 8) + 3u) / 4u);
    return detail::dispatch_any_tiled_kind(kind, [&](auto kind_c, auto* ptr_tag) -> bool {
        using ChunkT = std::remove_const_t<std::remove_pointer_t<decltype(ptr_tag)>>;
        detail::k_dequant_tiled_fp8_e4m3<kind_c.value, ChunkT><<<blocks, 128, 0, s>>>(
            static_cast<const ChunkT*>(W), dst, row0, tile_n, K, w_scale);
        return cudaGetLastError() == cudaSuccess;
    });
}

inline bool launch_dequant_any_tiled_mxfp8(
    int kind, const void* W, int row0, int tile_n, int K,
    uint8_t* out_fp8, uint8_t* out_sf, int kb32_pad, cudaStream_t s) {
    if (!W || !out_fp8 || !out_sf || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const int rows_pad = (tile_n + 127) & ~127;
    const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(rows_pad) * (K >> 8) + 3u) / 4u);
    return detail::dispatch_any_tiled_kind(kind, [&](auto kind_c, auto* ptr_tag) -> bool {
        using ChunkT = std::remove_const_t<std::remove_pointer_t<decltype(ptr_tag)>>;
        detail::k_dequant_tiled_mxfp8<kind_c.value, ChunkT><<<blocks, 128, 0, s>>>(
            static_cast<const ChunkT*>(W), out_fp8, out_sf, row0, tile_n, rows_pad, K, kb32_pad);
        return cudaGetLastError() == cudaSuccess;
    });
}

inline bool launch_dequant_any_tiled_nvfp4_lt(
    int kind, const void* W, int row0, int tile_n, int K,
    uint8_t* out_fp4, uint8_t* out_sf, int kb16_pad, cudaStream_t s) {
    if (!W || !out_fp4 || !out_sf || tile_n <= 0 || K <= 0 || (K & 255) != 0 || (row0 & 15) != 0) return false;
    const int rows_pad = (tile_n + 127) & ~127;
    const unsigned blocks = static_cast<unsigned>((static_cast<size_t>(rows_pad) * (K >> 8) + 3u) / 4u);
    return detail::dispatch_any_tiled_kind(kind, [&](auto kind_c, auto* ptr_tag) -> bool {
        using ChunkT = std::remove_const_t<std::remove_pointer_t<decltype(ptr_tag)>>;
        detail::k_dequant_tiled_nvfp4_lt<kind_c.value, ChunkT><<<blocks, 128, 0, s>>>(
            static_cast<const ChunkT*>(W), out_fp4, out_sf, row0, tile_n, rows_pad, K, kb16_pad);
        return cudaGetLastError() == cudaSuccess;
    });
}

// Blackwell cuBLASLt MXFP8 tiled GEMM directly from any 16-row in-place tiled weight buffer.
inline bool run_tiled_mxfp8_gemm(
    mxfp8::MxFp8PlanCache& cache, cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    int tiled_kind, const void* d_tiled,
    const uint8_t* a_fp8, const uint8_t* a_sf,
    float* y_f32, int T, int N, int K,
    uint8_t* tile_pool, size_t panel_bytes, cudaStream_t stream,
    size_t total_pool_bytes = 0u) {
#if GLIMMER_MXFP8_HAS_TOOLKIT
    if (!lt || !d_tiled || !a_fp8 || !a_sf || !y_f32 || !tile_pool) return false;
    if (T <= 0 || N <= 0 || K < 256 || (N & 15) != 0 || (K & 255) != 0) return false;
    const int nb = K >> 5;
    const int kb_pad = (nb + 3) & ~3;
    const int T_al = T & ~15;
    const int T_rem = T - T_al;
    const bool need_sf_repack = (T_rem > 0) && ((T_al & 127) != 0);
    const size_t tsf_bytes = need_sf_repack ? mxfp8::detail::align256(128u * static_cast<size_t>(kb_pad)) : 0u;
    const size_t eff_total_bytes = ((total_pool_bytes > 0u) ? total_pool_bytes : (2u * panel_bytes)) & ~static_cast<size_t>(255u);
    const size_t eff_panel_bytes = (eff_total_bytes >> 1) & ~static_cast<size_t>(255u);

    auto fits_budget = [&](int rows, size_t budget) -> bool {
        if (rows < 16 || (rows & 15) != 0) return false;
        const size_t fp8_b = mxfp8::detail::align256(static_cast<size_t>(rows) * static_cast<size_t>(K));
        const size_t sf_b = mxfp8::detail::align256(static_cast<size_t>((rows + 127) & ~127) * static_cast<size_t>(kb_pad));
        const size_t ty_b = (T_rem > 0) ? mxfp8::detail::align256(16u * static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return (fp8_b + sf_b + tsf_bytes + ty_b) <= budget;
    };

    int max_tile_rows = 0;
    bool single_shot = false;
    if (fits_budget(N, eff_total_bytes)) {
        max_tile_rows = N;
        single_shot = true;
    } else {
        const size_t per_row_est = static_cast<size_t>(K) + static_cast<size_t>(kb_pad) + (T_rem > 0 ? 16u * sizeof(float) : 0u);
        const size_t usable = (eff_panel_bytes > tsf_bytes + 1024u) ? (eff_panel_bytes - tsf_bytes - 1024u) : 0u;
        max_tile_rows = (per_row_est > 0u) ? static_cast<int>(usable / per_row_est) : 0;
        if (max_tile_rows >= N) max_tile_rows = N;
        else if (max_tile_rows >= 128) max_tile_rows &= ~127;
        else max_tile_rows &= ~15;
        while (max_tile_rows >= 16 && !fits_budget(max_tile_rows, eff_panel_bytes)) {
            max_tile_rows = (max_tile_rows > 128) ? ((max_tile_rows - 128) & ~127) : (max_tile_rows - 16);
        }
    }
    if (max_tile_rows < 16) return false;

    const uint8_t* direct_tail_sf =
        (T_rem > 0 && !need_sf_repack)
            ? (a_sf + static_cast<size_t>(T_al >> 7) * static_cast<size_t>(kb_pad >> 2) * 512u)
            : nullptr;

    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
        const int tile_n = (std::min)(max_tile_rows, N - row0);
        uint8_t* panel = single_shot ? tile_pool : (tile_pool + static_cast<size_t>(ti & 1) * eff_panel_bytes);
        const size_t fp8_b = mxfp8::detail::align256(static_cast<size_t>(tile_n) * static_cast<size_t>(K));
        const size_t sf_b = mxfp8::detail::align256(static_cast<size_t>((tile_n + 127) & ~127) * static_cast<size_t>(kb_pad));
        uint8_t* w_fp8 = panel;
        uint8_t* w_sf = panel + fp8_b;
        if (!launch_dequant_any_tiled_mxfp8(tiled_kind, d_tiled, row0, tile_n, K, w_fp8, w_sf, kb_pad, stream)) {
            return false;
        }
        if (T_al > 0) {
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp8, w_sf, a_fp8, a_sf,
                                  y_f32 + row0, T_al, tile_n, K, N, 1.0f, stream)) {
                return false;
            }
        }
        if (T_rem > 0) {
            uint8_t* tail_sf = nullptr;
            uint8_t* tail_y_raw = w_sf + sf_b;
            if (need_sf_repack) {
                tail_sf = w_sf + sf_b;
                tail_y_raw = tail_sf + tsf_bytes;
                const unsigned sf_blks = static_cast<unsigned>((std::min)(32, (128 * kb_pad + 255) / 256));
                mxfp8::detail::k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                    a_sf, tail_sf, T_al, T_rem, kb_pad);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            const uint8_t* eff_tail_sf = need_sf_repack ? tail_sf : direct_tail_sf;
            float* tail_y = reinterpret_cast<float*>(tail_y_raw);
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp8, w_sf,
                                  a_fp8 + static_cast<size_t>(T_al) * static_cast<size_t>(K),
                                  eff_tail_sf, tail_y, 16, tile_n, K, tile_n, 1.0f, stream)) {
                return false;
            }
            const dim3 tgrid(static_cast<unsigned>((tile_n + 255) / 256), static_cast<unsigned>(T_rem));
            mxfp8::detail::k_copy_tail_rows<<<tgrid, 256, 0, stream>>>(
                tail_y, y_f32 + static_cast<size_t>(T_al) * static_cast<size_t>(N) + row0, T_rem, tile_n, N);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    return true;
#else
    (void)cache; (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)tiled_kind; (void)d_tiled;
    (void)a_fp8; (void)a_sf; (void)y_f32; (void)T; (void)N; (void)K;
    (void)tile_pool; (void)panel_bytes; (void)stream; (void)total_pool_bytes;
    return false;
#endif
}

// Blackwell cuBLASLt NVFP4 tiled GEMM directly from any 16-row in-place tiled weight buffer.
inline bool run_tiled_nvfp4_gemm(
    nvfp4lt::NvFp4PlanCache& cache, cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    int tiled_kind, const void* d_tiled,
    const uint8_t* a_fp4, const uint8_t* a_sf,
    float* y_f32, int T, int N, int K,
    uint8_t* tile_pool, size_t panel_bytes, cudaStream_t stream,
    const float* d_act_scale = nullptr, size_t total_pool_bytes = 0u) {
#if GLIMMER_NVFP4LT_HAS_TOOLKIT
    if (!lt || !d_tiled || !a_fp4 || !a_sf || !y_f32 || !tile_pool) return false;
    if (T <= 0 || N <= 0 || K < 256 || (N & 15) != 0 || (K & 255) != 0) return false;
    const int kb16_pad = ((K >> 4) + 3) & ~3;
    const int T_al = T & ~15;
    const int T_rem = T - T_al;
    const bool need_sf_repack = (T_rem > 0) && ((T_al & 127) != 0);
    const size_t tsf_bytes = need_sf_repack ? nvfp4lt::detail::align256(128u * static_cast<size_t>(kb16_pad)) : 0u;
    const size_t eff_total_bytes = ((total_pool_bytes > 0u) ? total_pool_bytes : (2u * panel_bytes)) & ~static_cast<size_t>(255u);
    const size_t eff_panel_bytes = (eff_total_bytes >> 1) & ~static_cast<size_t>(255u);

    auto fits_budget = [&](int rows, size_t budget) -> bool {
        if (rows < 16 || (rows & 15) != 0) return false;
        const size_t fp4_b = nvfp4lt::detail::align256(static_cast<size_t>(rows) * static_cast<size_t>(K >> 1));
        const size_t sf_b = nvfp4lt::detail::align256(static_cast<size_t>((rows + 127) & ~127) * static_cast<size_t>(kb16_pad));
        const size_t ty_b = (T_rem > 0) ? nvfp4lt::detail::align256(16u * static_cast<size_t>(rows) * sizeof(float)) : 0u;
        return (fp4_b + sf_b + tsf_bytes + ty_b) <= budget;
    };

    int max_tile_rows = 0;
    bool single_shot = false;
    if (fits_budget(N, eff_total_bytes)) {
        max_tile_rows = N;
        single_shot = true;
    } else {
        const size_t per_row_est = static_cast<size_t>(K >> 1) + static_cast<size_t>(kb16_pad) + (T_rem > 0 ? 16u * sizeof(float) : 0u);
        const size_t usable = (eff_panel_bytes > tsf_bytes + 1024u) ? (eff_panel_bytes - tsf_bytes - 1024u) : 0u;
        max_tile_rows = (per_row_est > 0u) ? static_cast<int>(usable / per_row_est) : 0;
        if (max_tile_rows >= N) max_tile_rows = N;
        else if (max_tile_rows >= 128) max_tile_rows &= ~127;
        else max_tile_rows &= ~15;
        while (max_tile_rows >= 16 && !fits_budget(max_tile_rows, eff_panel_bytes)) {
            max_tile_rows = (max_tile_rows > 128) ? ((max_tile_rows - 128) & ~127) : (max_tile_rows - 16);
        }
    }
    if (max_tile_rows < 16) return false;

    const float alpha = 1.0f / nvfp4lt::kGenericWeightScale;
    const uint8_t* direct_tail_sf =
        (T_rem > 0 && !need_sf_repack)
            ? (a_sf + static_cast<size_t>(T_al >> 7) * static_cast<size_t>(kb16_pad >> 2) * 512u)
            : nullptr;

    for (int row0 = 0, ti = 0; row0 < N; row0 += max_tile_rows, ++ti) {
        const int tile_n = (std::min)(max_tile_rows, N - row0);
        uint8_t* panel = single_shot ? tile_pool : (tile_pool + static_cast<size_t>(ti & 1) * eff_panel_bytes);
        const size_t fp4_b = nvfp4lt::detail::align256(static_cast<size_t>(tile_n) * static_cast<size_t>(K >> 1));
        const size_t sf_b = nvfp4lt::detail::align256(static_cast<size_t>((tile_n + 127) & ~127) * static_cast<size_t>(kb16_pad));
        uint8_t* w_fp4 = panel;
        uint8_t* w_sf = panel + fp4_b;
        if (!launch_dequant_any_tiled_nvfp4_lt(tiled_kind, d_tiled, row0, tile_n, K, w_fp4, w_sf, kb16_pad, stream)) {
            return false;
        }
        if (T_al > 0) {
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4, w_sf, a_fp4, a_sf,
                                  y_f32 + row0, T_al, tile_n, K, N, alpha, stream)) {
                return false;
            }
        }
        if (T_rem > 0) {
            uint8_t* tail_sf = nullptr;
            uint8_t* tail_y_raw = w_sf + sf_b;
            if (need_sf_repack) {
                tail_sf = w_sf + sf_b;
                tail_y_raw = tail_sf + tsf_bytes;
                const unsigned sf_blks = static_cast<unsigned>((std::min)(32, (128 * kb16_pad + 255) / 256));
                nvfp4lt::detail::k_copy_sf_tail<<<sf_blks > 0u ? sf_blks : 1u, 256, 0, stream>>>(
                    a_sf, tail_sf, T_al, T_rem, kb16_pad);
                if (cudaGetLastError() != cudaSuccess) return false;
            }
            const uint8_t* eff_tail_sf = need_sf_repack ? tail_sf : direct_tail_sf;
            float* tail_y = reinterpret_cast<float*>(tail_y_raw);
            if (!cache.run_matmul(lt, lt_ws, lt_ws_bytes, w_fp4, w_sf,
                                  a_fp4 + static_cast<size_t>(T_al) * static_cast<size_t>(K >> 1),
                                  eff_tail_sf, tail_y, 16, tile_n, K, tile_n, alpha, stream)) {
                return false;
            }
            const dim3 tgrid(static_cast<unsigned>((tile_n + 255) / 256), static_cast<unsigned>(T_rem));
            nvfp4lt::detail::k_copy_tail_rows<<<tgrid, 256, 0, stream>>>(
                tail_y, y_f32 + static_cast<size_t>(T_al) * static_cast<size_t>(N) + row0, T_rem, tile_n, N);
            if (cudaGetLastError() != cudaSuccess) return false;
        }
    }
    if (d_act_scale != nullptr) {
        const int64_t total_y = static_cast<int64_t>(T) * static_cast<int64_t>(N);
        const int64_t items = (((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u) && ((total_y & 3) == 0))
                                  ? (total_y >> 2) : total_y;
        const unsigned sc_blks = static_cast<unsigned>((std::min<int64_t>)(256, (items + 255) / 256));
        nvfp4lt::detail::k_scale_f32_dev_fast<<<sc_blks > 0u ? sc_blks : 1u, 256, 0, stream>>>(
            y_f32, total_y, d_act_scale);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
#else
    (void)cache; (void)lt; (void)lt_ws; (void)lt_ws_bytes; (void)tiled_kind; (void)d_tiled;
    (void)a_fp4; (void)a_sf; (void)y_f32; (void)T; (void)N; (void)K;
    (void)tile_pool; (void)panel_bytes; (void)stream; (void)d_act_scale; (void)total_pool_bytes;
    return false;
#endif
}

} // namespace strata::glimmer::tiled_pf
