// src/q4lite/q4_bw.hpp - Per-device NVIDIA Blackwell (sm_120 / sm_120a) guard, SKU table,
// granular feature switches, and Blackwell PTX/L2 primitives for strata-q4-lite.
//
// ALL Blackwell optimizations are OFF by default behind STRATA_BW_Q4=1:
//   - STRATA_BW_Q4 unset or 0: 100% unchanged stock 0.1.75.1 code path on every card.
//   - STRATA_BW_Q4=1 STRATA_BW_Q4_EXACT=1: exact/lossless mode (100% bit-identical greedy
//     output vs STRATA_BW_Q4=0 on the same prompts).
//   - STRATA_BW_Q4=1 (without _EXACT=1): fast mode (lossless + approved fast paths).
//   - Granular kill switches: STRATA_BW_Q4_<SUB>=0/1 (WAVE, ACT_Q8, S8F, VHEAD, PDL, L2,
//     ELASTIC, LRU, PF_I8, CUBLASLT, GDN_BF16, GDN_WY, QSA_256K, QSA_FP8, SEALKV, MTP_Q8,
//     MTP_TREE, BATCH_GRAPH).
//   - Per-CUDA-device matching: requires sm_120 (major == 12 && minor == 0, NOT sm_121) AND
//     explicitly verified SKU (RTX PRO 6000, RTX 5090, RTX 5080, RTX 5070 Ti; desktop only,
//     non-Laptop), or STRATA_BW_Q4_ALLOW_UNPROVEN_SM120=1 for dev testing on other sm_120 SKUs.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::q4lite::bw {

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

enum class BwSku : uint8_t {
    None = 0,
    RtxPro6000 = 1,
    Rtx5090 = 2,
    Rtx5080 = 3,
    Rtx5070Ti = 4,
    UnprovenSm120 = 5,
};

struct BwDeviceProfile {
    bool enabled = false;        // true iff STRATA_BW_Q4=1 AND this CUDA device passed strict guard
    bool exact = false;          // true iff STRATA_BW_Q4_EXACT=1
    BwSku sku = BwSku::None;
    const char* sku_name = "none";
    int device = -1;
    int sm_count = 0;
    uint64_t vram_bytes = 0;
    uint32_t l2_bytes = 0;
    uint32_t l2_persist_pin_bytes = 0;
    int persistent_gemm_ctas = 0;      // Exact 2 * sm_count (376 / 340 / 168 / 140)
    int gdn_wy_tiles_per_head = 2;     // 6 (PRO 6000 -> 192 CTAs), 5 (5090 -> 160), 3 (5080/5070Ti -> 96)
    int gdn_tc_ntl = 2;                // Power-of-2 NTL for q4_gdn_tc (4 -> 128 CTAs, 8 -> 256 CTAs)
    int prefill_chunk_tokens = 1024;
    int verify_tree_width = 16;
    int batch_max_slots = 64;
    bool allow_qp_full = false;        // true on 96 GB PRO 6000 where full packed S8_K fits easily
};

inline bool env_flag_set(const char* name, bool dflt) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return dflt;
    return e[0] != '0' && e[0] != 'f' && e[0] != 'F' && e[0] != 'n' && e[0] != 'N';
}

inline int env_int_val(const char* name, int dflt) {
    const char* e = std::getenv(name);
    return (e && e[0]) ? std::atoi(e) : dflt;
}

inline bool str_icontains(const char* haystack, const char* needle) {
    if (!haystack || !needle || !needle[0]) return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = haystack; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i]) {
            char a = p[i];
            char b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

// Per-CUDA-device query (cached per device id 0..63). Safe to call from multi-GPU processes.
inline const BwDeviceProfile& device_profile(int dev) {
    static BwDeviceProfile kOff{};
#if defined(STRATA_USE_HIP)
    (void)dev;
    return kOff;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return kOff;
    }
    if (dev < 0 || dev >= 64) return kOff;

    static std::mutex mu;
    static bool inited[64] = {};
    static BwDeviceProfile profiles[64];

    if (!inited[dev]) {
        std::lock_guard<std::mutex> lk(mu);
        if (!inited[dev]) {
            BwDeviceProfile p{};
            p.device = dev;
            const bool req = env_flag_set("STRATA_BW_Q4", false);
            const bool exact = env_flag_set("STRATA_BW_Q4_EXACT", false);
            p.exact = exact;

            if (req) {
                cudaDeviceProp dp{};
                if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) {
                    const int maj = dp.major;
                    const int minr = dp.minor;
                    const int sms = dp.multiProcessorCount;
                    const uint64_t vram = static_cast<uint64_t>(dp.totalGlobalMem);
                    const uint32_t l2 = static_cast<uint32_t>(dp.l2CacheSize);
                    const bool is_laptop = str_icontains(dp.name, "Laptop") || str_icontains(dp.name, "Mobile") || str_icontains(dp.name, "Max-Q");
                    const bool is_sm120 = (maj == 12 && minr == 0);   // Strictly sm_120, NOT sm_121!

                    BwSku matched = BwSku::None;
                    if (is_sm120 && !is_laptop) {
                        if (str_icontains(dp.name, "PRO 6000") && sms >= 176 && sms <= 192 && vram >= 80ULL * kGiB) {
                            matched = BwSku::RtxPro6000;
                        } else if (str_icontains(dp.name, "5090") && sms >= 168 && sms <= 172 && vram >= 28ULL * kGiB && vram <= 36ULL * kGiB) {
                            matched = BwSku::Rtx5090;
                        } else if (str_icontains(dp.name, "5080") && sms >= 82 && sms <= 86 && vram >= 14ULL * kGiB && vram <= 18ULL * kGiB) {
                            matched = BwSku::Rtx5080;
                        } else if (str_icontains(dp.name, "5070 Ti") && sms >= 68 && sms <= 72 && vram >= 14ULL * kGiB && vram <= 18ULL * kGiB) {
                            matched = BwSku::Rtx5070Ti;
                        } else if (env_flag_set("STRATA_BW_Q4_ALLOW_UNPROVEN_SM120", false)) {
                            matched = BwSku::UnprovenSm120;
                        }
                    } else if (is_sm120 && env_flag_set("STRATA_BW_Q4_ALLOW_UNPROVEN_SM120", false)) {
                        matched = BwSku::UnprovenSm120;
                    }

                    if (matched != BwSku::None) {
                        p.enabled = true;
                        p.sku = matched;
                        p.sm_count = sms;
                        p.vram_bytes = vram;
                        p.l2_bytes = l2;
                        p.persistent_gemm_ctas = 2 * sms;
                        p.verify_tree_width = 16;
                        p.batch_max_slots = 64;

                        switch (matched) {
                            case BwSku::RtxPro6000:
                                p.sku_name = "RTX PRO 6000 Blackwell";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(96u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 6;   // 6 * 32 = 192 CTAs
                                p.gdn_tc_ntl = 8;              // 8 * 32 = 256 CTAs (or 4 -> 128)
                                p.prefill_chunk_tokens = 4096;
                                p.allow_qp_full = true;
                                break;
                            case BwSku::Rtx5090:
                                p.sku_name = "GeForce RTX 5090";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(72u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 5;   // 5 * 32 = 160 CTAs
                                p.gdn_tc_ntl = 4;              // 4 * 32 = 128 CTAs
                                p.prefill_chunk_tokens = 2048;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx5080:
                                p.sku_name = "GeForce RTX 5080";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(48u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 3;   // 3 * 32 = 96 CTAs
                                p.gdn_tc_ntl = 4;              // 4 * 32 = 128 CTAs
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx5070Ti:
                                p.sku_name = "GeForce RTX 5070 Ti";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(36u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 3;   // 3 * 32 = 96 CTAs
                                p.gdn_tc_ntl = 4;
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::UnprovenSm120:
                                p.sku_name = "Unproven Blackwell sm_120";
                                p.l2_persist_pin_bytes = (l2 * 3u) / 4u;
                                p.gdn_wy_tiles_per_head = sms >= 150 ? 5 : 3;
                                p.gdn_tc_ntl = sms >= 128 ? 4 : 2;
                                p.prefill_chunk_tokens = vram >= 28ULL * kGiB ? 2048 : 1024;
                                p.allow_qp_full = vram >= 80ULL * kGiB;
                                break;
                            default:
                                break;
                        }
                        if (p.l2_persist_pin_bytes == 0 && l2 > 0) p.l2_persist_pin_bytes = l2 / 2u;
                        std::fprintf(stderr,
                            "q4lite bw: STRATA_BW_Q4=1 active (%s mode) on device %d: %s (%s, sm_%d%d, %d SMs, %.1f GiB, L2 %.0f MiB, wave=%d CTAs)\n",
                            exact ? "EXACT" : "FAST", dev, p.sku_name, dp.name, maj, minr, sms,
                            static_cast<double>(vram) / static_cast<double>(kGiB),
                            static_cast<double>(l2) / static_cast<double>(kMiB),
                            p.persistent_gemm_ctas);
                    } else {
                        std::fprintf(stderr,
                            "q4lite bw: STRATA_BW_Q4=1 refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB): unsupported card, running stock path\n",
                            dev, dp.name, maj, minr, sms, static_cast<double>(vram) / static_cast<double>(kGiB));
                    }
                } else {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "q4lite bw: STRATA_BW_Q4=1 refused on device %d (cudaGetDeviceProperties failed): running stock path\n", dev);
                }
            }
            profiles[dev] = p;
            inited[dev] = true;
        }
    }
    return profiles[dev];
#endif
}

inline bool enabled(int dev = -1) { return device_profile(dev).enabled; }
inline bool exact_mode(int dev = -1) { const auto& p = device_profile(dev); return p.enabled && p.exact; }
inline bool fast_mode(int dev = -1) { const auto& p = device_profile(dev); return p.enabled && !p.exact; }

// Granular per-feature helpers:
//   - Lossless features default ON in BOTH exact and fast modes (kill switch STRATA_BW_Q4_<SUB>=0).
//   - Fast-only features default ON in fast mode ONLY and OFF in exact mode (unless explicitly overridden).
inline bool sub_lossless_on(int dev, const char* env_name, bool default_on = true) {
    if (!enabled(dev)) return false;
    return env_flag_set(env_name, default_on);
}

inline bool sub_fast_on(int dev, const char* env_name, bool default_in_fast = true) {
    const auto& p = device_profile(dev);
    if (!p.enabled) return false;
    if (p.exact) return false;   // NEVER run non-bit-exact paths when STRATA_BW_Q4_EXACT=1!
    return env_flag_set(env_name, default_in_fast);
}

// Stage 1 switches
inline bool vhead_on(int dev = -1)     { return sub_lossless_on(dev, "STRATA_BW_Q4_VHEAD", true); }
inline bool vhead_forced(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_VHEAD", false); }
inline bool pdl_on(int dev = -1)       { return sub_lossless_on(dev, "STRATA_BW_Q4_PDL", true); }
inline bool l2_on(int dev = -1)        { return sub_lossless_on(dev, "STRATA_BW_Q4_L2", true); }
inline bool elastic_on(int dev = -1)   { return sub_lossless_on(dev, "STRATA_BW_Q4_ELASTIC", true); }
inline bool lru_on(int dev = -1)       { return sub_fast_on(dev, "STRATA_BW_Q4_LRU", true); }         // FAST only so EXACT N=1 and N=64 stay 100% identical on partial-VRAM!
inline bool wave_exact_on(int dev = -1){ return sub_lossless_on(dev, "STRATA_BW_Q4_WAVE", true); }   // bit-exact grid sizing (e.g. k_fused)
inline bool wave_fast_on(int dev = -1) { return sub_fast_on(dev, "STRATA_BW_Q4_WAVE", true); }       // dense_gemm nz/tn wave sizing
inline bool act_q8_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_ACT_Q8", true); }     // Q8Blk __dp4a routed MoE decode
inline bool s8f_on(int dev = -1)       { return sub_fast_on(dev, "STRATA_BW_Q4_S8F", true); }        // remove gdn.qkv/gdn.z from s8f_skip + N=1..16 fused HC4 S8F

// Stage 2 switches (prefill TC, WY GDN, 256K QSA, SealKV)
// NOTE: PF_I8 (2-stage cp.async + 0x4B400000 exact I2F + qp reuse) and GDN_WY (<=49 KiB compact SMEM
//       with exact NP=3 FP16x3 arithmetic) are 0.0 ULP bit-identical to stock -> ON in BOTH EXACT and FAST!
inline bool pf_i8_bw_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_PF_I8", true); }  // 2-stage cp.async + exact 0x4B400000 I2F + qp reuse
inline bool cublaslt_on(int dev = -1)  { return sub_fast_on(dev, "STRATA_BW_Q4_CUBLASLT", true); }   // dlopen libcublasLt FP8 dense trunk prefill (FAST only)
inline bool gdn_wy_on(int dev = -1)    { return sub_lossless_on(dev, "STRATA_BW_Q4_GDN_WY", true); } // <=49 KiB SMEM (2 CTAs/SM) + 192/160/96 WY CTAs (NP=3 exact!)
inline bool gdn_bf16_on(int dev = -1)  { return sub_fast_on(dev, "STRATA_BW_Q4_GDN_BF16", true); }    // 1-pass FP16 TC GDN scan in FAST (3x fewer MMAs, verified 0 KL drift in #891; kill: =0)
inline bool qsa_256k_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_QSA_256K", true); } // TK_PER_MAX=66 register top-k
inline bool qsa_fp8_on(int dev = -1)   { return sub_fast_on(dev, "STRATA_BW_Q4_QSA_FP8", false); }    // opt-in FP8 E4M3 two-pass scorer (TC qsa_block_scores_tc wins <=64K!)
inline bool sealkv_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_SEALKV", true); }     // Seal4 / Seal2 KV codec

// Stage 3 switches (Zero-Doorbell MTP/Tree, graphed C32/C64)
// NOTE: Speculative drafter quantization (Q8_G64 trunk + Q4_G64 shortlist head) is 100% lossless for
//       greedy target verification -> ON in BOTH EXACT and FAST!
inline bool mtp_q8_on(int dev = -1)    { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_Q8", true); } // Q8_G64 MTP trunk + Q4_G64 shortlist draft head
inline bool mtp_tree_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_TREE", true); } // 1-graph verify+commit + Zero-Doorbell MTP/Tree16
inline bool batch_graph_on(int dev = -1){ return sub_lossless_on(dev, "STRATA_BW_Q4_BATCH_GRAPH", true); } // single-stream batched GDN/QSA + bucketed C8..C64 graphs

// Stage 5B / 6 switches (100% Strata-native Blackwell sm_120 kernels)
inline bool gdn_split_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_GDN_SPLIT", true); } // 8-way split-CTA GDN decode/verify/commit (256 CTAs, bitwise identical)
inline bool qsa_tc_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_QSA_TC", false); }       // Opt-in GQA-16 TC QSA prompt attention (stock attn is 7 ms faster on PRO 6000 & 0 KL drift!)
inline bool lt_i8_on(int dev = -1)     { return sub_fast_on(dev, "STRATA_BW_Q4_LT_I8", false); }        // Opt-in global-scale cublasLt INT8 (lossless FP16 cublasLt passes KL with ~600+ TFLOPS!)
inline bool mtp_bpe_on(int dev = -1)   { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_BPE", true); }   // 49,472-row BPE-frequency + special-token Q4_G64 MTP draft head (~51 MiB, lossless)
inline bool pf_ns1_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_PF_NS1", false); }       // Opt-in 1-slice INT8 TC activations on S4_K MoE (NS=2 keeps Golden KL +4.9% PASS & PAR C64 64/64!)
inline bool win_group_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_WIN_GROUP", false); } // Opt-in grouped MoE for N=2..16 (moe_gu saturates 170-188 SMs far better for small N!)

// Stage 7/8 switches (fused HC prefill, adaptive MTP spec boost, 16GB host-expert prefill staging)
inline bool hc_prefill_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_HC_PF", true); }     // Fused prefill HC4 (bit-exact norm+rot/act+rot in EXACT; zero-u/zero-hn FP16 TC in FAST)
inline bool spec_boost_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_SPEC_BOOST", false) && !sub_lossless_on(dev, "STRATA_BW_Q4_FIXED_SPEC", false); } // Opt-in adaptive MTP K=4 (default OFF: K=2 is faster & 100% IDENTICAL)
inline bool host_stage_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_HOST_STAGE", true); } // H2D DMA staging of host-overflow MoE experts during prefill (16GB cards, bitwise identical)

// Stage 9 switches (1,000+ tok/s C1: native DFlash2, m=16 Hybrid Tree verify, m16n8k32 verify dense/MoE, Zero-Doorbell WHILE graph)
inline bool df2_on(int dev = -1)        { return sub_lossless_on(dev, "STRATA_BW_Q4_DF2", true); }        // Native DFlash2 sm_120 drafter reusing q4_vhead_bw
inline bool tree16_on(int dev = -1)     { return sub_lossless_on(dev, "STRATA_BW_Q4_TREE16", false); }    // Opt-in m=16 Hybrid Tree (default off, matching Engine A; --tree 16 or STRATA_BW_Q4_TREE16=1 enables)
inline bool adapt_tree_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_ADAPT_TREE", true); } // Adaptive Tree width (N=8 uncertain prose vs N=16 chained/suffix)
inline bool win_tc_on(int dev = -1)     { return sub_lossless_on(dev, "STRATA_BW_Q4_WIN_TC", true); }     // m16n8k32 INT8 TC N=2..16 verify (dense trunk + expert-dedup MoE)
inline bool cond_loop_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_COND_LOOP", false); } // Opt-in fixed-N Zero-Doorbell WHILE loop (default off to allow adaptive N=8/16!)
inline bool df2_chain_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_DF2_CHAIN", false); } // Opt-in 2-block chained DFlash2 (default off: avoids unconditional 2nd block cost)
inline bool wide_win_on(int dev = -1)   { return sub_lossless_on(dev, "STRATA_BW_Q4_WIDE_WIN", true) && device_profile(dev).vram_bytes >= 24ULL * kGiB; } // Wide-32/64 linear suffix verify (24+ GiB cards; 0 extra VRAM on 16 GB RTX 5080)
inline int  win_tc_ns(int dev = -1) {
    const int ov = env_int_val("STRATA_BW_Q4_WIN_NS", 0);
    if (ov >= 1 && ov <= 3) return ov;
    return exact_mode(dev) ? 3 : 1;   // NS=3 (23-bit exact mantissa) in EXACT=1, NS=1 in FAST
}

// =====================================================================================================================
// Blackwell sm_120 / sm_120a Host + Device Primitives
// =====================================================================================================================

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP)

// Exact IEEE-754 integer-to-float conversion for all x in [-4194304, +4194304] ([-2^22, +2^22]):
// Bypasses GeForce sm_120's quarter-rate I2F.F32.S32 with 0.0 ULP error.
__host__ __device__ __forceinline__ float i32_to_f32_fast_0x4B400000(int32_t x) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(static_cast<uint32_t>(x + 0x4B400000)) - 12582912.0f;
#else
    const uint32_t biased = static_cast<uint32_t>(x + 0x4B400000);
    float f;
    std::memcpy(&f, &biased, sizeof(f));
    return f - 12582912.0f;
#endif
}

// Branchless 3-prmt.b32 register codebook lookup of 4 4-bit indices (in low nibbles of each byte)
// against any 16-byte signed int8 table (lut[0..3]) with 0 SMEM bank conflicts.
__device__ __forceinline__ uint32_t prmt_lut16_s8x4(uint32_t idx_bytes_0_to_15, const uint32_t lut[4]) {
    const uint32_t sel_lo = ((idx_bytes_0_to_15 & 0x07u) << 0) |
                            (((idx_bytes_0_to_15 >> 8) & 0x07u) << 4) |
                            (((idx_bytes_0_to_15 >> 16) & 0x07u) << 8) |
                            (((idx_bytes_0_to_15 >> 24) & 0x07u) << 12);
    const uint32_t lo8 = __byte_perm(lut[0], lut[1], sel_lo);
    const uint32_t hi8 = __byte_perm(lut[2], lut[3], sel_lo);
    const uint32_t hi_flag = (idx_bytes_0_to_15 >> 3) & 0x01010101u;
    const uint32_t mux_sel = (0x00u + ((hi_flag & 0xFFu) ? 4u : 0u)) |
                             ((0x01u + (((hi_flag >> 8) & 0xFFu) ? 4u : 0u)) << 4) |
                             ((0x02u + (((hi_flag >> 16) & 0xFFu) ? 4u : 0u)) << 8) |
                             ((0x03u + (((hi_flag >> 24) & 0xFFu) ? 4u : 0u)) << 12);
    return __byte_perm(lo8, hi8, mux_sel);
}

// Compiler-proof PDL pre-wait: forces ptxas to issue preloaded weight loads BEFORE griddepcontrol.wait.
__device__ __forceinline__ uint32_t pdl_wait_fenced(uint32_t preloaded_weight_word) {
    uint32_t keep = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+r"(keep) : "r"(preloaded_weight_word));
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
    (void)preloaded_weight_word;
#endif
    return keep;
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Streamed 16B load with L2 evict-first hint (CUDA 13.4+ PTX policy; __ldcs fallback on CUDA 12.6-13.3).
__device__ __forceinline__ uint4 ld_global_evict_first_v4(const void* ptr) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr), "l"(policy));
#elif defined(__CUDA_ARCH__)
    out = __ldcs(reinterpret_cast<const uint4*>(ptr));
#else
    std::memcpy(&out, ptr, sizeof(out));
#endif
    return out;
}

// INT8 Tensor Core m16n8k32 (sm_80..sm_120)
__device__ __forceinline__ void sm120_mma_s8_m16n8k32(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void)a; (void)b;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
#endif
}

// Genuine Blackwell sm_120a block-scaled NVFP4 m16n8k64 (active when compiled with 120a-real)
__device__ __forceinline__ void sm120a_mma_mxf4nvf4_m16n8k64(
    float (&d)[4], const uint32_t (&a_e2m1)[4], const uint32_t (&b_e2m1)[2], const float (&c)[4],
    uint32_t sfa_ue4m3x4, uint32_t sfb_ue4m3x4) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a_e2m1[0]), "r"(a_e2m1[1]), "r"(a_e2m1[2]), "r"(a_e2m1[3]),
          "r"(b_e2m1[0]), "r"(b_e2m1[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa_ue4m3x4), "r"(sfb_ue4m3x4));
#else
    (void)a_e2m1; (void)b_e2m1; (void)sfa_ue4m3x4; (void)sfb_ue4m3x4;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
#endif
}

#endif  // defined(__CUDACC__) && !defined(STRATA_USE_HIP)

// Pin hot GDN state / KV / drafter region in Blackwell's 48/72/96 MB L2 cache via cudaAccessPolicyWindow.
// Pure caching hint (0.0 ULP change -> safe in both EXACT and FAST modes).
inline cudaError_t configure_blackwell_l2_window(cudaStream_t stream, void* base_ptr, size_t num_bytes, int dev = -1) {
#if defined(STRATA_USE_HIP)
    (void)stream; (void)base_ptr; (void)num_bytes; (void)dev;
    return cudaSuccess;
#else
    const BwDeviceProfile& prof = device_profile(dev);
    if (!prof.enabled || !base_ptr || num_bytes == 0 || prof.l2_persist_pin_bytes == 0) return cudaSuccess;
    const size_t pin_bytes = std::min(num_bytes, static_cast<size_t>(prof.l2_persist_pin_bytes));
    cudaError_t err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return err;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) (void)cudaGetLastError();
    return err;
#endif
}

}  // namespace strata::q4lite::bw
