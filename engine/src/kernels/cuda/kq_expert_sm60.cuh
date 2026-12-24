// src/kernels/cuda/kq_expert_sm60.cuh - Pascal GP100 (sm_60) routed expert gate/up (Q4_K, Q5_K, Q6_K, IQ4_NL)
// and down (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL) kernels using full-rate 16-bit XMAD (mad.wide.s16) and
// zero-bank-conflict XOR-swizzled s16x2 shared-memory staging.  Opt-in with STRATA_KQ_EXPERT_SM60=1.
//
// Targets Qwen4-35B-A3B UD-Q4_K_XL (24x Q4_K/Q6_K + 16x Q5_K/Q5_K, n_embd=2048, n_ff=512),
// Qwen4-35B-A3B IQ4_NL MTP drafter (IQ4_NL/IQ4_NL), and Qwen3.8-Flash-Next UD-Q5_K_XL / UD-Q4_K_XL on Tesla P100:
// - Gate/up: fused gate + up + SwiGLU + q8_1 quantize in one launch, grid-stride over groups (works for both
//   resident VRAM experts and PCIe-streamed experts).
// - Down: Q4_K/Q5_K/Q6_K (reusing eval_kq_row with TPR=8 -> 1 quarter/lane for n_ff=512, <5 KB smem -> 6+ blks/SM),
//   IQ4_NL (PRMT LUT + XMAD, DTPR=4), and Q8_0 (padded s16x2 + XMAD, DTPR=4).
// - Integer dot products and min/offset sums match the stock CUDA reference bit-for-bit; only FP32 block
//   accumulation order differs (< 1e-6 rel L2).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "kq_sm60_common.cuh"

namespace kqexp60 {

using kqsm60::THREADS;
using kqsm60::Fmt;
using kqsm60::b32_swz_u4;
using kqsm60::b32_dp4a_swz_u4;
using kqsm60::dp4a_s8;
using kqsm60::q8_1_interleave_iq4;
using kqsm60::is_sm61_device;
using kqsm60::kq_kquant_dp4a_on;
using kqsm60::prmt;
using kqsm60::xmad2;
using kqsm60::xmad4;
using kqsm60::s8_even_to_s16x2;
using kqsm60::s8_odd_to_s16x2;
using kqsm60::load32_a16;
using kqsm60::load32_q6;
using kqsm60::load_blk18_qs;
using kqsm60::byte_of;
using kqsm60::scale_min;
using kqsm60::iq4nl_raw;
using kqsm60::iq4nl_unpack;

constexpr int RH = 32;           // 32 gate + 32 up rows per block (= 1 block_q8_1 output per entry)
constexpr int TPR = 8;           // 8 lanes per row -> 32 row-groups per block (matches RH = 32!)
constexpr int DTPR = 4;          // 4 lanes per row for Q8_0 / IQ4_NL down
constexpr int DRB = 128;         // 128 output rows per Q8_0 / IQ4_NL down CTA (2 passes of 64 rows)
constexpr int DRB_KQ = 64;       // 64 output rows per Q4_K / Q5_K / Q6_K down CTA (2 passes of 32 rows)
constexpr int D_U32_STRIDE = 80; // 32 int16 (64 B) + 16 B pad -> 20 banks -> 0 bank conflicts on uint4 LDS

template<int TG>
__device__ __forceinline__ int swz_u4_idx(int lb32, int i) {
    if constexpr (TG == 14) {
        const int grp4 = lb32 >> 2;
        return grp4 * 16 + (((lb32 & 3) * 4 + i) ^ (grp4 & 7));
    } else if constexpr (TG == 20 || TG == 23) {
        return b32_swz_u4(lb32, i);
    } else {
        const int lu = lb32 >> 1;
        return lu * 8 + (((lb32 & 1) * 4 + i) ^ (lu & 7));
    }
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_KQ_EXPERT_SM60");
        const bool yes = e && e[0] == '1' && e[1] == '\0';
        if (yes) std::fprintf(stderr, "strata kq expert sm60: Q4_K/Q5_K/Q6_K/IQ4_NL gate+up & Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL down on Pascal XMAD kernels (STRATA_KQ_EXPERT_SM60=1)\n");
        return yes;
    }();
    return v;
}

template<int TG> struct GuCfg;
template<> struct GuCfg<12> { static constexpr int BYTES = Fmt<12>::BYTES, NCM = 4, MIN_BLKS = 3; }; // Q4_K
template<> struct GuCfg<13> { static constexpr int BYTES = Fmt<13>::BYTES, NCM = 4, MIN_BLKS = 3; }; // Q5_K
template<> struct GuCfg<14> { static constexpr int BYTES = Fmt<14>::BYTES, NCM = 3, MIN_BLKS = 3; }; // Q6_K
template<> struct GuCfg<20> { static constexpr int BYTES = Fmt<20>::BYTES, NCM = 4, MIN_BLKS = 3; }; // IQ4_NL
template<> struct GuCfg<23> { static constexpr int BYTES = Fmt<23>::BYTES, NCM = 4, MIN_BLKS = 3; }; // IQ4_XS (sm61 port)

inline bool takes_gu(const NativeExpertLayout& L) {
    if (L.had_block > 0 || L.tail_off != 0 || L.n_ff % RH != 0) return false;
    if (L.gu_type == 20) {
        return L.n_embd % 32 == 0 && L.n_embd <= 4096 && L.up_off % 2 == 0 && L.gu_row % 2 == 0;
    }
    if (L.n_embd % 256 != 0 || L.n_embd > 4096) return false;
    if (L.gu_type == 13 || L.gu_type == 12) return L.up_off % 16 == 0 && L.gu_row % 16 == 0;
    if (L.gu_type == 23) return L.n_embd % 256 == 0 && L.up_off % 16 == 0 && L.gu_row % 16 == 0;
    if (L.gu_type == 14) return L.up_off % 2 == 0 && L.gu_row % 2 == 0;
    return false;
}

inline bool takes_down(const NativeExpertLayout& L) {
    if (L.had_block > 0 || L.tail_off != 0) return false;
    if (L.d_type == 8 || L.d_type == 20) {
        return L.n_ff % 32 == 0 && L.n_ff <= 4096 && L.d_row % 2 == 0 && L.down_off % 2 == 0;
    }
    if (L.d_type == 12 || L.d_type == 13) {
        return L.n_ff % 256 == 0 && L.n_ff <= 2048 && L.d_row % 16 == 0 && L.down_off % 16 == 0;
    }
    if (L.d_type == 14) {
        return L.n_ff % 256 == 0 && L.n_ff <= 2048 && L.d_row % 2 == 0 && L.down_off % 2 == 0;
    }
    if (L.d_type == 23) {
        return L.n_ff % 256 == 0 && L.n_ff <= 2048 && L.d_row % 16 == 0 && L.down_off % 16 == 0;
    }
    return false;
}

inline bool use_gu(const NativeExpertLayout& L) { return on() && takes_gu(L); }
inline bool use_down(const NativeExpertLayout& L) { return on() && takes_down(L); }

inline std::size_t gu_smem_bytes(int64_t n_embd, int gu_type) {
    const std::size_t nb32 = (std::size_t) (n_embd / 32);
    const std::size_t ncm = (gu_type == 14 && n_embd > 2048) ? 3u : 4u;
    const std::size_t act_b = ncm * nb32 * 64u;                  // 32 int16 = 64 B per q8_1 block (0 padding)
    const std::size_t sd_b  = ncm * nb32 * sizeof(__half);       // lossless fp16 scales from block_q8_1::ds.x
    const std::size_t ss_b  = (gu_type == 20 || gu_type == 23) ? 0u : (ncm * (gu_type == 14 ? 2u * nb32 : nb32) * sizeof(int16_t));
    const std::size_t tot   = act_b + sd_b + ss_b;
    const std::size_t min_res = ncm * (2u * RH) * sizeof(float);
    return tot > min_res ? tot : min_res;
}

inline std::size_t down_kq_smem_bytes(int64_t n_ff, int d_type) {
    const std::size_t nb32 = (std::size_t) (n_ff / 32);
    const std::size_t ncm = 4u;
    const std::size_t act_b = ncm * nb32 * 64u;
    const std::size_t sd_b  = ncm * nb32 * sizeof(__half);
    const std::size_t ss_b  = (d_type == 23) ? 0u : (ncm * (d_type == 14 ? 2u * nb32 : nb32) * sizeof(int16_t));
    return act_b + sd_b + ss_b;
}

// sm_61 DP4A IQ4_XS / IQ4_NL smem sizes (NCM=8, packed int8x4 = 32 B/block, non-aliasing res buffer after sd_h).
constexpr int NCM_DP4A = 8;

inline std::size_t gu_dp4a_smem_bytes(int64_t n_embd) {
    const std::size_t nb32 = (std::size_t) (n_embd / 32);
    const std::size_t act_b = std::size_t(NCM_DP4A) * nb32 * 32u;
    const std::size_t sd_b  = std::size_t(NCM_DP4A) * nb32 * sizeof(__half);
    const std::size_t res_off = (act_b + sd_b + 15u) & ~std::size_t(15u);
    const std::size_t res_b = std::size_t(NCM_DP4A) * (2u * RH) * sizeof(float);
    return res_off + res_b;
}

inline std::size_t down_dp4a_smem_bytes(int64_t n_ff) {
    const std::size_t nb32 = (std::size_t) (n_ff / 32);
    const std::size_t act_b = std::size_t(NCM_DP4A) * nb32 * 32u;
    const std::size_t sd_b  = std::size_t(NCM_DP4A) * nb32 * sizeof(__half);
    return act_b + sd_b;
}

// Q4_K (12) down DP4A smem: NCM=8, contiguous int8x4 (32 B/blk) + __half2 ds (4 B/blk, supplies d and d*sum(q8)).
inline std::size_t down_q4k_dp4a_smem_bytes(int64_t n_ff) {
    const std::size_t nb32 = (std::size_t) (n_ff / 32);
    const std::size_t act_b = std::size_t(NCM_DP4A) * nb32 * 32u;
    const std::size_t ds_b  = std::size_t(NCM_DP4A) * nb32 * sizeof(__half2);
    return act_b + ds_b;
}

inline std::size_t down_b32_smem_bytes(int64_t n_ff) {
    const std::size_t hb = (std::size_t) (n_ff / 32);
    return 4u * (hb * D_U32_STRIDE + hb * sizeof(float));
}

// Single-row multi-entry K-quant dot helper (Q4_K=12, Q5_K=13, Q6_K=14).
template<int TG, int NC, int NCM>
__device__ __forceinline__ void eval_kq_row(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                            const int16_t* ss16, int nb32, int nu, std::size_t col_u4,
                                            int ss_stride, int li, float (&out_acc)[NCM]) {
    constexpr int BYTES = GuCfg<TG>::BYTES;
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    for (int lu = li; lu < nu; lu += TPR) {
        const int lb = lu >> 2, q = lu & 3;
        const uint8_t* blk = row + std::size_t(lb) * BYTES;
        if constexpr (TG == 14) {   // Q6_K
            const int h = q >> 1, p = q & 1;
            uint32_t ql[8], qh[8];
            load32_q6(blk + 64 * h + 32 * p, ql);
            load32_q6(blk + 128 + 32 * h, qh);
            const int lb32a = 8 * lb + 4 * h + p, lb32b = lb32a + 2;
            const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 208))));
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h + 2 * p);
            const float dsa0 = d * float(__ldg(sc)),     dsa1 = d * float(__ldg(sc + 1));
            const float dsb0 = d * float(__ldg(sc + 4)), dsb1 = d * float(__ldg(sc + 5));
            const int sh_a = 2 * p, sh_b = 2 * p + 4;
            int s[NC];
            // Split i=0..1 and i=2..3 into two sequential passes sharing s[NC] so live register count stays <= 85 at NCM=4 (3 CTAs/SM, 0 spills).
#pragma unroll
            for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = (l0 & 0x000F000Fu)        | (((h0 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 8) & 0x000F000Fu) | (((h0 >> (sh_a + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = (l1 & 0x000F000Fu)        | (((h1 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 8) & 0x000F000Fu) | (((h1 >> (sh_a + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32a, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sd = __half2float(sd_h[j * nb32 + lb32a]);
                acc[j] = fmaf(sd * dsa0, float(s[j] - 32 * int(ss16[j * ss_stride + 2 * lb32a])), acc[j]);
                s[j] = 0;
            }
#pragma unroll
            for (int i = 2; i < 4; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = (l0 & 0x000F000Fu)        | (((h0 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 8) & 0x000F000Fu) | (((h0 >> (sh_a + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = (l1 & 0x000F000Fu)        | (((h1 >> sh_a)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 8) & 0x000F000Fu) | (((h1 >> (sh_a + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32a, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sd = __half2float(sd_h[j * nb32 + lb32a]);
                acc[j] = fmaf(sd * dsa1, float(s[j] - 32 * int(ss16[j * ss_stride + 2 * lb32a + 1])), acc[j]);
                s[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = ((l0 >> 4) & 0x000F000Fu)  | (((h0 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 12) & 0x000F000Fu) | (((h0 >> (sh_b + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = ((l1 >> 4) & 0x000F000Fu)  | (((h1 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 12) & 0x000F000Fu) | (((h1 >> (sh_b + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32b, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sd = __half2float(sd_h[j * nb32 + lb32b]);
                acc[j] = fmaf(sd * dsb0, float(s[j] - 32 * int(ss16[j * ss_stride + 2 * lb32b])), acc[j]);
                s[j] = 0;
            }
#pragma unroll
            for (int i = 2; i < 4; ++i) {
                const uint32_t l0 = ql[2 * i],     h0 = qh[2 * i];
                const uint32_t l1 = ql[2 * i + 1], h1 = qh[2 * i + 1];
                const uint32_t w0 = ((l0 >> 4) & 0x000F000Fu)  | (((h0 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w1 = ((l0 >> 12) & 0x000F000Fu) | (((h0 >> (sh_b + 8)) & 0x00030003u) << 4);
                const uint32_t w2 = ((l1 >> 4) & 0x000F000Fu)  | (((h1 >> sh_b)       & 0x00030003u) << 4);
                const uint32_t w3 = ((l1 >> 12) & 0x000F000Fu) | (((h1 >> (sh_b + 8)) & 0x00030003u) << 4);
                const int slot = swz_u4_idx<14>(lb32b, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sd = __half2float(sd_h[j * nb32 + lb32b]);
                acc[j] = fmaf(sd * dsb1, float(s[j] - 32 * int(ss16[j * ss_stride + 2 * lb32b + 1])), acc[j]);
            }
        } else {   // Q5_K (13) or Q4_K (12)
            const int4 hd = __ldg(reinterpret_cast<const int4*>(blk));
            uint32_t qs[8];
            load32_a16(blk + (TG == 13 ? 48 : 16) + 32 * q, qs);
            uint32_t qh[8];
            if constexpr (TG == 13) load32_a16(blk + 16, qh);
            const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
            const int sh_a = 2 * q, sh_b = 2 * q + 1;
            const uint32_t sc3[3] = {uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w)};
            int sca, ma, scb, mb;
            scale_min(sc3, 2 * q, sca, ma);
            scale_min(sc3, 2 * q + 1, scb, mb);
            const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
            const float da = dm.x * float(sca), mma = dm.y * float(ma);
            const float db = dm.x * float(scb), mmb = dm.y * float(mb);

            int sa[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) sa[j] = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w0, w1, w2, w3;
                if constexpr (TG == 13) {
                    w0 = (qs[2 * i] & 0x000F000Fu)        | (((qh[2 * i] >> sh_a)       & 0x00010001u) << 4);
                    w1 = ((qs[2 * i] >> 8) & 0x000F000Fu) | (((qh[2 * i] >> (sh_a + 8)) & 0x00010001u) << 4);
                    w2 = (qs[2 * i + 1] & 0x000F000Fu)        | (((qh[2 * i + 1] >> sh_a)       & 0x00010001u) << 4);
                    w3 = ((qs[2 * i + 1] >> 8) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_a + 8)) & 0x00010001u) << 4);
                } else {
                    w0 = qs[2 * i] & 0x000F000Fu;
                    w1 = (qs[2 * i] >> 8) & 0x000F000Fu;
                    w2 = qs[2 * i + 1] & 0x000F000Fu;
                    w3 = (qs[2 * i + 1] >> 8) & 0x000F000Fu;
                }
                const int slot = swz_u4_idx<TG>(lb32a, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float va = fmaf(da, float(sa[j]), -mma * float(ss16[j * ss_stride + lb32a]));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32a]), va, acc[j]);
                sa[j] = 0;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w0, w1, w2, w3;
                if constexpr (TG == 13) {
                    w0 = ((qs[2 * i] >> 4) & 0x000F000Fu)  | (((qh[2 * i] >> sh_b)       & 0x00010001u) << 4);
                    w1 = ((qs[2 * i] >> 12) & 0x000F000Fu) | (((qh[2 * i] >> (sh_b + 8)) & 0x00010001u) << 4);
                    w2 = ((qs[2 * i + 1] >> 4) & 0x000F000Fu)  | (((qh[2 * i + 1] >> sh_b)       & 0x00010001u) << 4);
                    w3 = ((qs[2 * i + 1] >> 12) & 0x000F000Fu) | (((qh[2 * i + 1] >> (sh_b + 8)) & 0x00010001u) << 4);
                } else {
                    w0 = (qs[2 * i] >> 4) & 0x000F000Fu;
                    w1 = (qs[2 * i] >> 12) & 0x000F000Fu;
                    w2 = (qs[2 * i + 1] >> 4) & 0x000F000Fu;
                    w3 = (qs[2 * i + 1] >> 12) & 0x000F000Fu;
                }
                const int slot = swz_u4_idx<TG>(lb32b, i);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const uint4 xv = sx_u4[std::size_t(j) * col_u4 + slot];
                    sa[j] = xmad4(w0, w1, w2, w3, xv, sa[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float vb = fmaf(db, float(sa[j]), -mmb * float(ss16[j * ss_stride + lb32b]));
                acc[j] = fmaf(__half2float(sd_h[j * nb32 + lb32b]), vb, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

// Single-row multi-entry IQ4_NL (20) dot helper (TPR=8 lanes per row, XOR-swizzled s16x2 smem).
template<int NC, int NCM>
__device__ __forceinline__ void eval_iq4nl_row(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                               int nb32, std::size_t col_u4, int li, float (&out_acc)[NCM]) {
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    for (int lb = li; lb < nb32; lb += TPR) {
        const uint8_t* blk = row + std::size_t(lb) * 18;
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        uint32_t q4v[4];
        load_blk18_qs(blk, q4v);
        uint32_t al[4], ah[4], bl[4], bh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            iq4nl_unpack(q4v[i], al[i], ah[i], bl[i], bh[i]);
        }
        const int u0 = swz_u4_idx<20>(lb, 0), u1 = swz_u4_idx<20>(lb, 1);
        const int u2 = swz_u4_idx<20>(lb, 2), u3 = swz_u4_idx<20>(lb, 3);
        int s[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) s[j] = 0;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
            s[j] = xmad4(al[0], ah[0], al[1], ah[1], col_p[u0], s[j]);
            s[j] = xmad4(al[2], ah[2], al[3], ah[3], col_p[u1], s[j]);
            s[j] = xmad4(bl[0], bh[0], bl[1], bh[1], col_p[u2], s[j]);
            s[j] = xmad4(bl[2], bh[2], bl[3], bh[3], col_p[u3], s[j]);
            acc[j] = fmaf(d * __half2float(sd_h[j * nb32 + lb]), float(s[j]), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

// Single-row multi-entry IQ4_XS (23) dot helper (sm61 port): 136 B blocks of 256 weights (8 sub-blocks of 32).
// Lane li owns sub-block li of every 256-block; nibble expansion and activation pairing mirror eval_iq4nl_row,
// scale = d * ((scales_l nibble | scales_h 2 bits) - 32) per sub-block (same identity as the dense IQ4_XS eval).
template<int NC, int NCM>
__device__ __forceinline__ void eval_iqxs_row(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                              int nb32, std::size_t col_u4, int li, float (&out_acc)[NCM]) {
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    const int nb256 = nb32 >> 3;
    const int s = li;   // this lane's sub-block within each 256-block
    for (int b = 0; b < nb256; ++b) {
        const int lb32 = 8 * b + s;
        const uint8_t* blk = row + std::size_t(b) * 136;
        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
        const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
        const uint32_t sh = hdr.x >> 16;
        const int ls = int(((hdr.y >> (8 * (s >> 1) + 4 * (s & 1))) & 0xFu) | (((sh >> (2 * s)) & 3u) << 4)) - 32;
        const float dsc = d * float(ls);
        uint32_t al[4], ah[4], bl[4], bh[4];
        const uint2* qp = reinterpret_cast<const uint2*>(blk + 8 + s * 16);
        const uint2 qa = __ldg(qp);
        const uint2 qb = __ldg(qp + 1);
        iq4nl_unpack(qa.x, al[0], ah[0], bl[0], bh[0]);
        iq4nl_unpack(qa.y, al[1], ah[1], bl[1], bh[1]);
        iq4nl_unpack(qb.x, al[2], ah[2], bl[2], bh[2]);
        iq4nl_unpack(qb.y, al[3], ah[3], bl[3], bh[3]);
        const int u0 = swz_u4_idx<23>(lb32, 0), u1 = swz_u4_idx<23>(lb32, 1);
        const int u2 = swz_u4_idx<23>(lb32, 2), u3 = swz_u4_idx<23>(lb32, 3);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
            int sv = 0;
            sv = xmad4(al[0], ah[0], al[1], ah[1], col_p[u0], sv);
            sv = xmad4(al[2], ah[2], al[3], ah[3], col_p[u1], sv);
            sv = xmad4(bl[0], bh[0], bl[1], bh[1], col_p[u2], sv);
            sv = xmad4(bl[2], bh[2], bl[3], bh[3], col_p[u3], sv);
            acc[j] = fmaf(dsc * __half2float(sd_h[j * nb32 + lb32]), float(sv), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

// Fused gate + up + SwiGLU + q8_1 kernel for Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20).
// Grid-stride over groups supports both VRAM-resident and PCIe-streamed calls.
template<int TG, bool FUSED, int NCM = GuCfg<TG>::NCM>
__global__ void __launch_bounds__(THREADS, GuCfg<TG>::MIN_BLKS)
gu_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
               const int32_t* __restrict__ grp_start,
               const int32_t* __restrict__ n_groups,
               const int32_t* __restrict__ ent_tok,
               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
               block_q8_1* __restrict__ hq, float* __restrict__ gate,
               float* __restrict__ up) {
    extern __shared__ uint4 kqe_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int li = tid & (TPR - 1), rl = tid / TPR;   // rl in 0..31 (= RH), li in 0..7 (= TPR)
    const int n_embd = int(L.n_embd), nb32 = n_embd / 32, nu = n_embd / 64;
    const int hb = int(L.n_ff / 32);
    const int r0 = int(blockIdx.x) * RH;

    uint4* sx_u4 = kqe_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 4u;
    __half* sd_h = reinterpret_cast<__half*>(sx_u4 + std::size_t(NCM) * col_u4);
    int16_t* ss16 = reinterpret_cast<int16_t*>(sd_h + std::size_t(NCM) * nb32);
    const int ss_stride = (TG == 14) ? (2 * nb32) : nb32;

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* row_gate = blob + std::size_t(r0 + rl) * L.gu_row;
        const uint8_t* row_up   = blob + L.up_off + std::size_t(r0 + rl) * L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = min(NCM, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * nb32; idx += THREADS) {
                const int j = idx / nb32, lb32 = idx % nb32;
                const block_q8_1* xb = xq + std::size_t(ent_tok[c0 + j]) * nb32 + lb32;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
                uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                    const uint32_t e0s = s8_even_to_s16x2(v0), o0s = s8_odd_to_s16x2(v0);
                    const uint32_t e1s = s8_even_to_s16x2(v1), o1s = s8_odd_to_s16x2(v1);
                    dst_col[swz_u4_idx<TG>(lb32, i)] = make_uint4(e0s, o0s, e1s, o1s);
                    if constexpr (TG != 20 && TG != 23) {
                        const int s8 = xmad2(0x00010001u, e0s, xmad2(0x00010001u, o0s,
                                       xmad2(0x00010001u, e1s, xmad2(0x00010001u, o1s, 0))));
                        if (i < 2) s0 += s8; else s1 += s8;
                    }
                }
                sd_h[j * nb32 + lb32] = __low2half(xb->ds);
                if constexpr (TG == 14) {
                    ss16[j * ss_stride + 2 * lb32]     = int16_t(s0);
                    ss16[j * ss_stride + 2 * lb32 + 1] = int16_t(s1);
                } else if constexpr (TG != 20 && TG != 23) {
                    ss16[j * ss_stride + lb32] = int16_t(s0 + s1);
                }
            }
            __syncthreads();

            float g_res[NCM], u_res[NCM];
            if constexpr (TG == 23) {
                switch (cn) {
                    case 1:
                        eval_iqxs_row<1, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iqxs_row<1, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    case 2:
                        eval_iqxs_row<2, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iqxs_row<2, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    case 3:
                        eval_iqxs_row<3, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iqxs_row<3, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    default:
                        eval_iqxs_row<4, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iqxs_row<4, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                }
            } else if constexpr (TG == 20) {
                switch (cn) {
                    case 1:
                        eval_iq4nl_row<1, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iq4nl_row<1, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    case 2:
                        eval_iq4nl_row<2, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iq4nl_row<2, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    case 3:
                        eval_iq4nl_row<3, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iq4nl_row<3, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                    default:
                        eval_iq4nl_row<4, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, g_res);
                        eval_iq4nl_row<4, NCM>(row_up,   sx_u4, sd_h, nb32, col_u4, li, u_res);
                        break;
                }
            } else {
                switch (cn) {
                    case 1:
                        eval_kq_row<TG, 1, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                        eval_kq_row<TG, 1, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                        break;
                    case 2:
                        eval_kq_row<TG, 2, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                        eval_kq_row<TG, 2, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                        break;
                    case 3:
                        eval_kq_row<TG, 3, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                        eval_kq_row<TG, 3, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                        break;
                    default:
                        if constexpr (NCM >= 4) {
                            eval_kq_row<TG, 4, NCM>(row_gate, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, g_res);
                            eval_kq_row<TG, 4, NCM>(row_up,   sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, u_res);
                        }
                        break;
                }
            }

            __syncthreads();
            float* res = reinterpret_cast<float*>(kqe_smem);
            if (li == 0) {
#pragma unroll
                for (int j = 0; j < NCM; ++j) {
                    if (j < cn) {
                        res[j * (2 * RH) + rl]      = g_res[j];
                        res[j * (2 * RH) + RH + rl] = u_res[j];
                    }
                }
            }
            __syncthreads();
            if (warp < cn) {
                const float gg = res[warp * (2 * RH) + lane];
                const float uu = res[warp * (2 * RH) + RH + lane];
                if constexpr (FUSED) {
                    const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float dq = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, dq, amax);
                    block_q8_1* y = hq + std::size_t(c0 + warp) * hb + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(dq, sum);
                } else {
                    gate[std::size_t(c0 + warp) * L.n_ff + r0 + lane] = gg;
                    up[std::size_t(c0 + warp) * L.n_ff + r0 + lane]   = uu;
                }
            }
        }
    }
}

// ---- sm_61 native DP4A IQ4_XS (23) & IQ4_NL (20) expert kernels (NCM=8, 32 B/blk interleaved smem, 0 inner prmts) ----
template<int NC, int NCM>
__device__ __forceinline__ void eval_iqxs_row_dp4a(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                                   int nb32, std::size_t col_u4, int li, float (&out_acc)[NCM]) {
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    const int nb256 = nb32 >> 3;
    const int s = li;
    for (int b = 0; b < nb256; ++b) {
        const int lb32 = 8 * b + s;
        const uint8_t* blk = row + std::size_t(b) * 136;
        const uint2 hdr = __ldg(reinterpret_cast<const uint2*>(blk));
        const float d = __half2float(__ushort_as_half(uint16_t(hdr.x & 0xFFFFu)));
        const uint32_t sh = hdr.x >> 16;
        const int ls = int(((hdr.y >> (8 * (s >> 1) + 4 * (s & 1))) & 0xFu) | (((sh >> (2 * s)) & 3u) << 4)) - 32;
        const float dsc = d * float(ls);
        const uint2* qp = reinterpret_cast<const uint2*>(blk + 8 + s * 16);
        const uint2 qa = __ldg(qp);
        const uint2 qb = __ldg(qp + 1);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        iq4nl_raw(qa.x, w0, w1);
        iq4nl_raw(qa.y, w2, w3);
        iq4nl_raw(qb.x, w4, w5);
        iq4nl_raw(qb.y, w6, w7);
        const int u0 = b32_dp4a_swz_u4(lb32, 0), u1 = b32_dp4a_swz_u4(lb32, 1);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
            const uint4 x0 = col_p[u0];
            const uint4 x1 = col_p[u1];
            int sv = 0;
            sv = dp4a_s8(w0, x0.x, sv);
            sv = dp4a_s8(w1, x0.y, sv);
            sv = dp4a_s8(w2, x0.z, sv);
            sv = dp4a_s8(w3, x0.w, sv);
            sv = dp4a_s8(w4, x1.x, sv);
            sv = dp4a_s8(w5, x1.y, sv);
            sv = dp4a_s8(w6, x1.z, sv);
            sv = dp4a_s8(w7, x1.w, sv);
            acc[j] = fmaf(dsc * __half2float(sd_h[j * nb32 + lb32]), float(sv), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

template<int NC, int NCM>
__device__ __forceinline__ void eval_iq4nl_row_dp4a(const uint8_t* row, const uint4* sx_u4, const __half* sd_h,
                                                    int nb32, std::size_t col_u4, int li, float (&out_acc)[NCM]) {
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    for (int lb = li; lb < nb32; lb += TPR) {
        const uint8_t* blk = row + std::size_t(lb) * 18;
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        uint32_t q4v[4];
        load_blk18_qs(blk, q4v);
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        iq4nl_raw(q4v[0], w0, w1);
        iq4nl_raw(q4v[1], w2, w3);
        iq4nl_raw(q4v[2], w4, w5);
        iq4nl_raw(q4v[3], w6, w7);
        const int u0 = b32_dp4a_swz_u4(lb, 0), u1 = b32_dp4a_swz_u4(lb, 1);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
            const uint4 x0 = col_p[u0];
            const uint4 x1 = col_p[u1];
            int sv = 0;
            sv = dp4a_s8(w0, x0.x, sv);
            sv = dp4a_s8(w1, x0.y, sv);
            sv = dp4a_s8(w2, x0.z, sv);
            sv = dp4a_s8(w3, x0.w, sv);
            sv = dp4a_s8(w4, x1.x, sv);
            sv = dp4a_s8(w5, x1.y, sv);
            sv = dp4a_s8(w6, x1.z, sv);
            sv = dp4a_s8(w7, x1.w, sv);
            acc[j] = fmaf(d * __half2float(sd_h[j * nb32 + lb]), float(sv), acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

template<int TG, bool FUSED, int NCM = NCM_DP4A>
__global__ void __launch_bounds__(THREADS, 3)
gu_kernel_dp4a_iq4(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ ent_tok,
                   const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                   block_q8_1* __restrict__ hq, float* __restrict__ gate,
                   float* __restrict__ up) {
    extern __shared__ uint4 kqe_dp4a_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int li = tid & (TPR - 1), rl = tid / TPR;
    const int n_embd = int(L.n_embd), nb32 = n_embd / 32;
    const int hb = int(L.n_ff / 32);
    const int r0 = int(blockIdx.x) * RH;

    uint4* sx_u4 = kqe_dp4a_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 2u;
    __half* sd_h = reinterpret_cast<__half*>(sx_u4 + std::size_t(NCM) * col_u4);
    const std::size_t act_b = std::size_t(NCM) * col_u4 * sizeof(uint4);
    const std::size_t sd_b  = std::size_t(NCM) * nb32 * sizeof(__half);
    const std::size_t res_off = (act_b + sd_b + 15u) & ~std::size_t(15u);
    float* res = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(kqe_dp4a_smem) + res_off);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const uint8_t* row_gate = blob + std::size_t(r0 + rl) * L.gu_row;
        const uint8_t* row_up   = blob + L.up_off + std::size_t(r0 + rl) * L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = min(NCM, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * nb32; idx += THREADS) {
                const int j = idx / nb32, lb32 = idx % nb32;
                const block_q8_1* xb = xq + std::size_t(ent_tok[c0 + j]) * nb32 + lb32;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xb->qs);
                uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
                uint4 q0, q1;
                q8_1_interleave_iq4(src, q0, q1);
                dst_col[b32_dp4a_swz_u4(lb32, 0)] = q0;
                dst_col[b32_dp4a_swz_u4(lb32, 1)] = q1;
                sd_h[j * nb32 + lb32] = __low2half(xb->ds);
            }
            __syncthreads();

            // Reuse one tmp_res[NCM] buffer for gate then up (saves 8 live regs across up eval);
            // res does not alias sx_u4 -> no sync needed before writing res!
            float tmp_res[NCM];
            auto run_eval = [&](auto ntc) {
                constexpr int NC = decltype(ntc)::value;
                if constexpr (TG == 23) eval_iqxs_row_dp4a<NC, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, tmp_res);
                else                    eval_iq4nl_row_dp4a<NC, NCM>(row_gate, sx_u4, sd_h, nb32, col_u4, li, tmp_res);
                if (li == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) res[j * (2 * RH) + rl] = tmp_res[j];
                }
                if constexpr (TG == 23) eval_iqxs_row_dp4a<NC, NCM>(row_up, sx_u4, sd_h, nb32, col_u4, li, tmp_res);
                else                    eval_iq4nl_row_dp4a<NC, NCM>(row_up, sx_u4, sd_h, nb32, col_u4, li, tmp_res);
                if (li == 0) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) res[j * (2 * RH) + RH + rl] = tmp_res[j];
                }
            };
            switch (cn) {
                case 1: run_eval(std::integral_constant<int, 1>{}); break;
                case 2: run_eval(std::integral_constant<int, 2>{}); break;
                case 3: run_eval(std::integral_constant<int, 3>{}); break;
                case 4: run_eval(std::integral_constant<int, 4>{}); break;
                case 5: run_eval(std::integral_constant<int, 5>{}); break;
                case 6: run_eval(std::integral_constant<int, 6>{}); break;
                case 7: run_eval(std::integral_constant<int, 7>{}); break;
                default: run_eval(std::integral_constant<int, 8>{}); break;
            }

            __syncthreads();
            if (warp < cn) {
                const float gg = res[warp * (2 * RH) + lane];
                const float uu = res[warp * (2 * RH) + RH + lane];
                if constexpr (FUSED) {
                    const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float dq = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, dq, amax);
                    block_q8_1* y = hq + std::size_t(c0 + warp) * hb + blockIdx.x;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(dq, sum);
                } else {
                    gate[std::size_t(c0 + warp) * L.n_ff + r0 + lane] = gg;
                    up[std::size_t(c0 + warp) * L.n_ff + r0 + lane]   = uu;
                }
            }
        }
    }
}

template<bool FUSED>
inline void launch_gu(const NativeExpertLayout& L, long long grid_groups, cudaStream_t s,
                      const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* xq,
                      block_q8_1* hq, float* gate = nullptr, float* up = nullptr) {
    const dim3 grid(unsigned(L.n_ff / RH), unsigned(grid_groups));
    if (is_sm61_device() && (L.gu_type == 23 || L.gu_type == 20)) {
        const std::size_t sh = gu_dp4a_smem_bytes(L.n_embd);
        if (sh <= 48u * 1024u) {
            if (L.gu_type == 23) gu_kernel_dp4a_iq4<23, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else                 gu_kernel_dp4a_iq4<20, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            return;
        }
    }
    const std::size_t sh = gu_smem_bytes(L.n_embd, L.gu_type);
    switch (L.gu_type) {
        case 13: gu_kernel_xmad<13, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
        case 14:
            if (L.n_embd <= 2048) gu_kernel_xmad<14, FUSED, 4><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            else                  gu_kernel_xmad<14, FUSED, 3><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up);
            break;
        case 20: gu_kernel_xmad<20, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
        case 23: gu_kernel_xmad<23, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
        default: gu_kernel_xmad<12, FUSED><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, hq, gate, up); break;
    }
}

// K-quant (Q4_K=12, Q5_K=13, Q6_K=14) down projection: reuses eval_kq_row with TPR=8, DRB_KQ=64 (2 passes of 32 rows).
// For n_ff=512 (Qwen4-35B-A3B), each lane handles exactly 1 quarter of 64 values (0 loop overhead) and smem is 4.5 KB -> 6+ blks/SM!
template<int TD>
__global__ void __launch_bounds__(THREADS, 4)
down_kq_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
                    const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups,
                    const int32_t* __restrict__ ent_dst,
                    const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                    float* __restrict__ out) {
    constexpr int NCM = 4;
    constexpr int RPP = THREADS / TPR;   // 32 rows per pass, 2 passes = DRB_KQ = 64 rows
    extern __shared__ uint4 kqe_dkq_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int li = tid & (TPR - 1), rl = tid / TPR;
    const int n_ff = int(L.n_ff), nb32 = n_ff / 32, nu = n_ff / 64, nrow = int(L.n_embd);

    uint4* sx_u4 = kqe_dkq_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 4u;
    __half* sd_h = reinterpret_cast<__half*>(sx_u4 + std::size_t(NCM) * col_u4);
    int16_t* ss16 = reinterpret_cast<int16_t*>(sd_h + std::size_t(NCM) * nb32);
    const int ss_stride = (TD == 14) ? (2 * nb32) : nb32;

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = min(NCM, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * nb32; idx += THREADS) {
                const int j = idx / nb32, lb32 = idx % nb32;
                const block_q8_1* hx = hq + std::size_t(c0 + j) * nb32 + lb32;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
                uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                    const uint32_t e0s = s8_even_to_s16x2(v0), o0s = s8_odd_to_s16x2(v0);
                    const uint32_t e1s = s8_even_to_s16x2(v1), o1s = s8_odd_to_s16x2(v1);
                    dst_col[swz_u4_idx<TD>(lb32, i)] = make_uint4(e0s, o0s, e1s, o1s);
                    if constexpr (TD != 23) {
                        const int s8 = xmad2(0x00010001u, e0s, xmad2(0x00010001u, o0s,
                                       xmad2(0x00010001u, e1s, xmad2(0x00010001u, o1s, 0))));
                        if (i < 2) s0 += s8; else s1 += s8;
                    }
                }
                sd_h[j * nb32 + lb32] = __low2half(hx->ds);
                if constexpr (TD == 14) {
                    ss16[j * ss_stride + 2 * lb32]     = int16_t(s0);
                    ss16[j * ss_stride + 2 * lb32 + 1] = int16_t(s1);
                } else if constexpr (TD != 23) {
                    ss16[j * ss_stride + lb32] = int16_t(s0 + s1);
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < DRB_KQ / RPP; ++p) {
                const int r = int(blockIdx.x) * DRB_KQ + p * RPP + rl;
                const bool live = r < nrow;
                const uint8_t* row = blob + std::size_t(live ? r : 0) * L.d_row;
                float res[NCM];
                if constexpr (TD == 23) {
                    switch (cn) {
                        case 1: eval_iqxs_row<1, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res); break;
                        case 2: eval_iqxs_row<2, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res); break;
                        case 3: eval_iqxs_row<3, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res); break;
                        default: eval_iqxs_row<4, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res); break;
                    }
                } else {
                    switch (cn) {
                        case 1: eval_kq_row<TD, 1, NCM>(row, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, res); break;
                        case 2: eval_kq_row<TD, 2, NCM>(row, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, res); break;
                        case 3: eval_kq_row<TD, 3, NCM>(row, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, res); break;
                        default: eval_kq_row<TD, 4, NCM>(row, sx_u4, sd_h, ss16, nb32, nu, col_u4, ss_stride, li, res); break;
                    }
                }
                if (li == 0 && live) {
#pragma unroll
                    for (int j = 0; j < NCM; ++j)
                        if (j < cn) out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = res[j];
                }
            }
        }
    }
}

// Q8_0 (8) and IQ4_NL (20) down projections: padded s16x2 staging + full-rate XMAD, DTPR=4, DRB=128.
template<int TD>
__global__ void __launch_bounds__(THREADS, 4)
down_b32_kernel_xmad(const unsigned long long* __restrict__ grp_ptr,
                     const int32_t* __restrict__ grp_start,
                     const int32_t* __restrict__ n_groups,
                     const int32_t* __restrict__ ent_dst,
                     const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                     float* __restrict__ out) {
    constexpr int NCMAX = 4;
    constexpr int RPP = THREADS / DTPR;   // 64 rows per pass, 2 passes = DRB = 128 rows
    extern __shared__ int4 kqe_down_smem[];
    uint8_t* sx_base = reinterpret_cast<uint8_t*>(kqe_down_smem);

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int n_ff = int(L.n_ff), hb = n_ff / 32, nrow = int(L.n_embd);
    const std::size_t col_stride = std::size_t(hb) * D_U32_STRIDE;
    float* sd = reinterpret_cast<float*>(sx_base + std::size_t(NCMAX) * col_stride);
    const int li = tid & (DTPR - 1), rl = tid / DTPR;

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCMAX) {
            const int cn = min(NCMAX, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * hb; idx += THREADS) {
                const int j = idx / hb, b = idx % hb;
                const block_q8_1* hx = hq + std::size_t(c0 + j) * hb + b;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
                uint4* dst4 = reinterpret_cast<uint4*>(sx_base + std::size_t(j) * col_stride + std::size_t(b) * D_U32_STRIDE);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t v0 = src[2 * i], v1 = src[2 * i + 1];
                    dst4[i] = make_uint4(s8_even_to_s16x2(v0), s8_odd_to_s16x2(v0),
                                         s8_even_to_s16x2(v1), s8_odd_to_s16x2(v1));
                }
                sd[j * hb + b] = __low2float(hx->ds);
            }
            __syncthreads();

            auto pass = [&](auto ntc) {
                constexpr int NC = decltype(ntc)::value;
#pragma unroll 1
                for (int p = 0; p < DRB / RPP; ++p) {
                    const int r = int(blockIdx.x) * DRB + p * RPP + rl;
                    const bool live = r < nrow;
                    const uint8_t* row = blob + std::size_t(live ? r : 0) * L.d_row;
                    float acc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

                    for (int u = li; u < hb; u += DTPR) {
                        const int u_off = u * D_U32_STRIDE;
                        int s[NC];
#pragma unroll
                        for (int j = 0; j < NC; ++j) s[j] = 0;
                        float d;
                        if constexpr (TD == 20) {   // IQ4_NL: d(2B) + qs[16B]
                            const uint8_t* blk = row + std::size_t(u) * 18;
                            d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
                            uint32_t q4v[4];
                            load_blk18_qs(blk, q4v);
                            uint32_t al[4], ah[4], bl[4], bh[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                iq4nl_unpack(q4v[i], al[i], ah[i], bl[i], bh[i]);
                            }
#pragma unroll
                            for (int j = 0; j < NC; ++j) {
                                const uint4* xv = reinterpret_cast<const uint4*>(sx_base + std::size_t(j) * col_stride + u_off);
                                s[j] = xmad4(al[0], ah[0], al[1], ah[1], xv[0], s[j]);
                                s[j] = xmad4(al[2], ah[2], al[3], ah[3], xv[1], s[j]);
                                s[j] = xmad4(bl[0], bh[0], bl[1], bh[1], xv[2], s[j]);
                                s[j] = xmad4(bl[2], bh[2], bl[3], bh[3], xv[3], s[j]);
                            }
                        } else {   // Q8_0: d(2B) + qs[32B]
                            const uint8_t* blk = row + std::size_t(u) * 34;
                            const uintptr_t pa = reinterpret_cast<uintptr_t>(blk + 2);
                            const uint32_t* pq = reinterpret_cast<const uint32_t*>(pa & ~uintptr_t(3));
                            const uint32_t sh = (uint32_t(pa) & 2u) * 8u;
                            uint32_t prev = __ldg(pq);
                            const uint16_t d_bits = sh ? uint16_t(prev & 0xFFFFu) : __ldg(reinterpret_cast<const uint16_t*>(blk));
                            d = __half2float(__ushort_as_half(d_bits));
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t n0 = __ldg(pq + 2 * i + 1);
                                const uint32_t v0 = __funnelshift_r(prev, n0, sh);
                                const uint32_t n1 = (i < 3) ? __ldg(pq + 2 * i + 2)
                                                            : (sh ? uint32_t(__ldg(reinterpret_cast<const uint16_t*>(blk + 32))) : 0u);
                                const uint32_t v1 = __funnelshift_r(n0, n1, sh);
                                prev = n1;
                                const uint32_t w0 = s8_even_to_s16x2(v0), w1 = s8_odd_to_s16x2(v0);
                                const uint32_t w2 = s8_even_to_s16x2(v1), w3 = s8_odd_to_s16x2(v1);
                                const int off = u_off + i * 16;
#pragma unroll
                                for (int j = 0; j < NC; ++j) {
                                    const uint4 xv = *reinterpret_cast<const uint4*>(sx_base + std::size_t(j) * col_stride + off);
                                    s[j] = xmad4(w0, w1, w2, w3, xv, s[j]);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NC; ++j) acc[j] = fmaf(d * sd[j * hb + u], float(s[j]), acc[j]);
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        float v = acc[j];
#pragma unroll
                        for (int o = DTPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, DTPR);
                        if (li == 0 && live) out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = v;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
}

template<int TD, int NCM = NCM_DP4A>
__global__ void __launch_bounds__(THREADS, 3)
down_iq4_kernel_dp4a(const unsigned long long* __restrict__ grp_ptr,
                     const int32_t* __restrict__ grp_start,
                     const int32_t* __restrict__ n_groups,
                     const int32_t* __restrict__ ent_dst,
                     const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                     float* __restrict__ out) {
    constexpr int RPP = THREADS / TPR;   // 32 rows per pass, 2 passes = DRB_KQ = 64 rows
    extern __shared__ uint4 kqe_ddp4a_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int li = tid & (TPR - 1), rl = tid / TPR;
    const int n_ff = int(L.n_ff), nb32 = n_ff / 32, nrow = int(L.n_embd);

    uint4* sx_u4 = kqe_ddp4a_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 2u;
    __half* sd_h = reinterpret_cast<__half*>(sx_u4 + std::size_t(NCM) * col_u4);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = min(NCM, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * nb32; idx += THREADS) {
                const int j = idx / nb32, lb32 = idx % nb32;
                const block_q8_1* hx = hq + std::size_t(c0 + j) * nb32 + lb32;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
                uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
                uint4 q0, q1;
                q8_1_interleave_iq4(src, q0, q1);
                dst_col[b32_dp4a_swz_u4(lb32, 0)] = q0;
                dst_col[b32_dp4a_swz_u4(lb32, 1)] = q1;
                sd_h[j * nb32 + lb32] = __low2half(hx->ds);
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < DRB_KQ / RPP; ++p) {
                const int r = int(blockIdx.x) * DRB_KQ + p * RPP + rl;
                const bool live = r < nrow;
                const uint8_t* row = blob + std::size_t(live ? r : 0) * L.d_row;
                float res[NCM];
                auto run_eval = [&](auto ntc) {
                    constexpr int NC = decltype(ntc)::value;
                    if constexpr (TD == 23) eval_iqxs_row_dp4a<NC, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res);
                    else                    eval_iq4nl_row_dp4a<NC, NCM>(row, sx_u4, sd_h, nb32, col_u4, li, res);
                };
                switch (cn) {
                    case 1: run_eval(std::integral_constant<int, 1>{}); break;
                    case 2: run_eval(std::integral_constant<int, 2>{}); break;
                    case 3: run_eval(std::integral_constant<int, 3>{}); break;
                    case 4: run_eval(std::integral_constant<int, 4>{}); break;
                    case 5: run_eval(std::integral_constant<int, 5>{}); break;
                    case 6: run_eval(std::integral_constant<int, 6>{}); break;
                    case 7: run_eval(std::integral_constant<int, 7>{}); break;
                    default: run_eval(std::integral_constant<int, 8>{}); break;
                }
                if (li == 0 && live) {
#pragma unroll
                    for (int j = 0; j < NCM; ++j)
                        if (j < cn) out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = res[j];
                }
            }
        }
    }
}

// sm_61 native DP4A Q4_K (12) expert down projection (NCM=8, 16B-aligned 144B blocks, min via block_q8_1::ds.y).
// Target <= 72 regs, 0 spills, >= 3 CTAs/SM (smem 4.5 KB @ n_ff=512, 18.0 KB @ n_ff=2048 <= 30,720 B).
template<int NC, int NCM>
__device__ __forceinline__ void eval_q4k_row_dp4a(const uint8_t* row, const uint4* sx_u4, const __half2* ds_h,
                                                  int nb32, int nu, std::size_t col_u4, int li, float (&out_acc)[NCM]) {
    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;

    for (int lu = li; lu < nu; lu += TPR) {
        const int lb = lu >> 2, q = lu & 3;
        const uint8_t* blk = row + std::size_t(lb) * 144;
        // takes_down enforces n_ff % 256 == 0, d_row % 16 == 0, down_off % 16 == 0; 144 % 16 == 0 -> blk is 16B-aligned.
        const int4 hd = __ldg(reinterpret_cast<const int4*>(blk));
        uint32_t qs[8];
        load32_a16(blk + 16 + 32 * q, qs);
        const int lb32a = 8 * lb + 2 * q, lb32b = lb32a + 1;
        const uint32_t sc3[3] = {uint32_t(hd.y), uint32_t(hd.z), uint32_t(hd.w)};
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&hd.x));
        int sca, ma;
        scale_min(sc3, 2 * q, sca, ma);
        const float da = dm.x * float(sca), mma = dm.y * float(ma);

        // Unpack low nibbles [0..15] once before columns loop (codes fit in positive signed int8).
        {
            const uint32_t w0 = qs[0] & 0x0F0F0F0Fu, w1 = qs[1] & 0x0F0F0F0Fu;
            const uint32_t w2 = qs[2] & 0x0F0F0F0Fu, w3 = qs[3] & 0x0F0F0F0Fu;
            const uint32_t w4 = qs[4] & 0x0F0F0F0Fu, w5 = qs[5] & 0x0F0F0F0Fu;
            const uint32_t w6 = qs[6] & 0x0F0F0F0Fu, w7 = qs[7] & 0x0F0F0F0Fu;
            const int ua0 = b32_dp4a_swz_u4(lb32a, 0), ua1 = b32_dp4a_swz_u4(lb32a, 1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
                int sv = 0;
                {
                    const uint4 x0 = col_p[ua0];
                    sv = dp4a_s8(w0, x0.x, sv); sv = dp4a_s8(w1, x0.y, sv);
                    sv = dp4a_s8(w2, x0.z, sv); sv = dp4a_s8(w3, x0.w, sv);
                }
                {
                    const uint4 x1 = col_p[ua1];
                    sv = dp4a_s8(w4, x1.x, sv); sv = dp4a_s8(w5, x1.y, sv);
                    sv = dp4a_s8(w6, x1.z, sv); sv = dp4a_s8(w7, x1.w, sv);
                }
                const float2 ds = __half22float2(ds_h[j * nb32 + lb32a]);
                acc[j] = fmaf(da * ds.x, float(sv), fmaf(-mma, ds.y, acc[j]));
            }
        }

        // Unpack high nibbles [0..15] in-place into qs[] once before columns loop (saves 8 live regs).
        int scb, mb;
        scale_min(sc3, 2 * q + 1, scb, mb);
        const float db = dm.x * float(scb), mmb = dm.y * float(mb);
#pragma unroll
        for (int k = 0; k < 8; ++k) qs[k] = (qs[k] >> 4) & 0x0F0F0F0Fu;
        const int ub0 = b32_dp4a_swz_u4(lb32b, 0), ub1 = b32_dp4a_swz_u4(lb32b, 1);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const uint4* col_p = sx_u4 + std::size_t(j) * col_u4;
            int sv = 0;
            {
                const uint4 x0 = col_p[ub0];
                sv = dp4a_s8(qs[0], x0.x, sv); sv = dp4a_s8(qs[1], x0.y, sv);
                sv = dp4a_s8(qs[2], x0.z, sv); sv = dp4a_s8(qs[3], x0.w, sv);
            }
            {
                const uint4 x1 = col_p[ub1];
                sv = dp4a_s8(qs[4], x1.x, sv); sv = dp4a_s8(qs[5], x1.y, sv);
                sv = dp4a_s8(qs[6], x1.z, sv); sv = dp4a_s8(qs[7], x1.w, sv);
            }
            const float2 ds = __half22float2(ds_h[j * nb32 + lb32b]);
            acc[j] = fmaf(db * ds.x, float(sv), fmaf(-mmb, ds.y, acc[j]));
        }
    }
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        out_acc[j] = v;
    }
}

template<int TD, int NCM = NCM_DP4A>
__global__ void __launch_bounds__(THREADS, 2)
down_kq_kernel_dp4a(const unsigned long long* __restrict__ grp_ptr,
                    const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups,
                    const int32_t* __restrict__ ent_dst,
                    const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                    float* __restrict__ out) {
    static_assert(TD == 12, "down_kq_kernel_dp4a currently implements Q4_K (12)");
    constexpr int RPP = THREADS / TPR;   // 32 rows per pass, 2 passes = DRB_KQ = 64 rows
    extern __shared__ uint4 kqe_dq4k_smem[];

    const int ng = *n_groups;
    const int tid = int(threadIdx.x);
    const int li = tid & (TPR - 1), rl = tid / TPR;
    const int n_ff = int(L.n_ff), nb32 = n_ff / 32, nu = n_ff / 64, nrow = int(L.n_embd);

    uint4* sx_u4 = kqe_dq4k_smem;
    const std::size_t col_u4 = std::size_t(nb32) * 2u;
    __half2* ds_h = reinterpret_cast<__half2*>(sx_u4 + std::size_t(NCM) * col_u4);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];

        for (int c0 = e0; c0 < e1; c0 += NCM) {
            const int cn = min(NCM, e1 - c0);
            __syncthreads();
            for (int idx = tid; idx < cn * nb32; idx += THREADS) {
                const int j = idx / nb32, lb32 = idx % nb32;
                const block_q8_1* hx = hq + std::size_t(c0 + j) * nb32 + lb32;
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hx->qs);
                uint4* dst_col = sx_u4 + std::size_t(j) * col_u4;
                dst_col[b32_dp4a_swz_u4(lb32, 0)] = make_uint4(src[0], src[1], src[2], src[3]);
                dst_col[b32_dp4a_swz_u4(lb32, 1)] = make_uint4(src[4], src[5], src[6], src[7]);
                ds_h[j * nb32 + lb32] = hx->ds;
            }
            __syncthreads();

#pragma unroll 1
            for (int p = 0; p < DRB_KQ / RPP; ++p) {
                const int r = int(blockIdx.x) * DRB_KQ + p * RPP + rl;
                const bool live = r < nrow;
                const uint8_t* row = blob + std::size_t(live ? r : 0) * L.d_row;
                float res[NCM];
                auto run_eval = [&](auto ntc) {
                    constexpr int NC = decltype(ntc)::value;
                    eval_q4k_row_dp4a<NC, NCM>(row, sx_u4, ds_h, nb32, nu, col_u4, li, res);
                    if (li == 0 && live) {
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            out[std::size_t(ent_dst[c0 + j]) * L.n_embd + r] = res[j];
                    }
                };
                switch (cn) {
                    case 1: run_eval(std::integral_constant<int, 1>{}); break;
                    case 2: run_eval(std::integral_constant<int, 2>{}); break;
                    case 3: run_eval(std::integral_constant<int, 3>{}); break;
                    case 4: run_eval(std::integral_constant<int, 4>{}); break;
                    case 5: run_eval(std::integral_constant<int, 5>{}); break;
                    case 6: run_eval(std::integral_constant<int, 6>{}); break;
                    case 7: run_eval(std::integral_constant<int, 7>{}); break;
                    default: run_eval(std::integral_constant<int, 8>{}); break;
                }
            }
        }
    }
}

inline void launch_down(const NativeExpertLayout& L, long long grid_groups, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_dst,
                        const block_q8_1* hq, float* out) {
    if (is_sm61_device() && (L.d_type == 23 || L.d_type == 20)) {
        const std::size_t sh = down_dp4a_smem_bytes(L.n_ff);
        if (sh <= 48u * 1024u) {
            const dim3 grid(unsigned((L.n_embd + DRB_KQ - 1) / DRB_KQ), unsigned(grid_groups));
            if (L.d_type == 23) down_iq4_kernel_dp4a<23><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else                down_iq4_kernel_dp4a<20><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
    }
    if (is_sm61_device() && kq_kquant_dp4a_on() && L.d_type == 12) {
        const std::size_t sh = down_q4k_dp4a_smem_bytes(L.n_ff);
        if (sh <= 30720u) {
            const dim3 grid(unsigned((L.n_embd + DRB_KQ - 1) / DRB_KQ), unsigned(grid_groups));
            down_kq_kernel_dp4a<12><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
    }
    if (L.d_type == 12 || L.d_type == 13 || L.d_type == 14 || L.d_type == 23) {
        const dim3 grid(unsigned((L.n_embd + DRB_KQ - 1) / DRB_KQ), unsigned(grid_groups));
        const std::size_t sh = down_kq_smem_bytes(L.n_ff, L.d_type);
        switch (L.d_type) {
            case 13: down_kq_kernel_xmad<13><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
            case 14: down_kq_kernel_xmad<14><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
            case 23: down_kq_kernel_xmad<23><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
            default: down_kq_kernel_xmad<12><<<grid, THREADS, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        }
    } else if (L.d_type == 20) {
        const dim3 grid(unsigned((L.n_embd + DRB - 1) / DRB), unsigned(grid_groups));
        down_b32_kernel_xmad<20><<<grid, THREADS, down_b32_smem_bytes(L.n_ff), s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        const dim3 grid(unsigned((L.n_embd + DRB - 1) / DRB), unsigned(grid_groups));
        down_b32_kernel_xmad<8><<<grid, THREADS, down_b32_smem_bytes(L.n_ff), s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}

}  // namespace kqexp60
