// src/q4lite/q4_bw.hpp - Per-device multi-gen NVIDIA (Volta sm_70 / Turing sm_75 / Ampere sm_80,sm_86 /
// Ada sm_89 / Hopper sm_90 / Blackwell sm_120,sm_120a) guard, SKU table, granular feature switches,
// and PTX/L2 primitives for strata-q4-lite.
//
// ALL optimizations are OFF by default behind STRATA_BW_Q4=1 or STRATA_NV_Q4=1:
//   - Both STRATA_BW_Q4 and STRATA_NV_Q4 unset/0: 100% unchanged stock 0.1.75.1 code path on every card.
//   - STRATA_BW_Q4_EXACT=1 or STRATA_NV_Q4_EXACT=1: exact/lossless mode (100% bit-identical greedy
//     output vs switch off on the same prompts).
//   - STRATA_BW_Q4=1 / STRATA_NV_Q4=1 (without _EXACT=1): fast mode (lossless + approved fast paths).
//   - Granular kill switches: STRATA_BW_Q4_<SUB>=0/1 (WAVE, ACT_Q8, S8F, VHEAD, PDL, L2,
//     ELASTIC, LRU, PF_I8, CUBLASLT, GDN_BF16, GDN_WY, QSA_256K, QSA_FP8, SEALKV, MTP_Q8,
//     MTP_TREE, BATCH_GRAPH, etc.).
//   - Per-CUDA-device matching: verifies compute capability, SKU name, SM count, and VRAM size
//     (desktop/datacenter only, non-Laptop; strictly excludes sm_121), or
//     STRATA_BW_Q4_ALLOW_UNPROVEN_SM120=1 for dev testing on other sm_120 SKUs.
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
    // Blackwell (sm_120)
    RtxPro6000 = 1,
    Rtx5090 = 2,
    Rtx5080 = 3,
    Rtx5070Ti = 4,
    UnprovenSm120 = 5,
    // Hopper (sm_90)
    HopperH100 = 6,
    // Ada Lovelace (sm_89)
    Rtx6000Ada = 7,
    Rtx4090 = 8,
    Rtx4080 = 9,
    Rtx4070Class = 10,
    // Ampere (sm_80 / sm_86)
    AmpereA100 = 11,
    RtxA6000 = 12,
    Rtx3090Class = 13,
    Rtx3080_3060Class = 14,
    Rtx3070Class = 15,
    // Turing (sm_75)
    TuringRtx20Class = 16,
    // Volta (sm_70)
    VoltaV100 = 17,
#ifdef STRATA_RTX30_CUDA
    // Opt-in Ampere sm_86 workstation / entry profiles (STRATA_RTX30_Q4=1)
    RtxA4000Class = 18,
    Rtx3050_3060_8GClass = 19,
#endif  // STRATA_RTX30_CUDA
};

struct BwDeviceProfile {
#ifdef STRATA_RTX30_CUDA
    bool enabled = false;        // true iff (STRATA_BW_Q4=1 || STRATA_NV_Q4=1 || STRATA_RTX30_Q4=1) AND this CUDA device passed strict guard
    bool exact = false;          // true iff *_EXACT=1
    bool rtx30_optin = false;    // true iff activated via STRATA_RTX30_Q4 / STRATA_RTX30_Q4_EXACT on sm_86
#else  // not STRATA_RTX30_CUDA: the base text
    bool enabled = false;        // true iff (STRATA_BW_Q4=1 || STRATA_NV_Q4=1) AND this CUDA device passed strict guard
    bool exact = false;          // true iff STRATA_BW_Q4_EXACT=1 || STRATA_NV_Q4_EXACT=1
#endif  // STRATA_RTX30_CUDA
    BwSku sku = BwSku::None;
    const char* sku_name = "none";
    int device = -1;
    int cc_major = 0;
    int cc_minor = 0;
    bool has_tc_sm80 = false;    // sm_80+: m16n8k32 INT8 TC, m16n8k16 BF16/FP16 TC, ldmatrix, cp.async
    bool has_pdl_sm90 = false;   // sm_90+: griddepcontrol PDL
    int sm_count = 0;
    uint64_t vram_bytes = 0;
    uint32_t l2_bytes = 0;
    uint32_t l2_persist_pin_bytes = 0;
    int persistent_gemm_ctas = 0;      // Exact 2 * sm_count
    int gdn_wy_tiles_per_head = 2;     // WY tiles per head tuned to SM count
    int gdn_tc_ntl = 2;                // Power-of-2 NTL for q4_gdn_tc (1, 2, 4, or 8)
    int prefill_chunk_tokens = 1024;
    int verify_tree_width = 16;
    int batch_max_slots = 64;
    bool allow_qp_full = false;        // true on >=48 GB cards where full packed S8_K fits easily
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
#elif !defined(Q4LITE_BW_Q4_ENABLED)
    // REVIEW-NV M6: a build without -DQ4LITE_BW_Q4=ON (the CMake default, and the CUDA 12 packages as of 0.1.76) cannot turn the
    // NVIDIA paths on: the switch is ignored with one line and every card runs the stock 0.1.75.1 path.
    (void)dev;
    static std::once_flag said;
    std::call_once(said, [] {
#ifdef STRATA_RTX30_CUDA
        if (env_flag_set("STRATA_BW_Q4", false) || env_flag_set("STRATA_NV_Q4", false) ||
            env_flag_set("STRATA_RTX30_Q4", false) || env_flag_set("STRATA_RTX30_Q4_EXACT", false))
            std::fprintf(stderr, "q4lite nv: STRATA_NV_Q4/STRATA_BW_Q4/STRATA_RTX30_Q4 ignored: this strata-q4-lite was built without -DQ4LITE_BW_Q4=ON; running stock path\n");
#else  // not STRATA_RTX30_CUDA: the base text
        if (env_flag_set("STRATA_BW_Q4", false) || env_flag_set("STRATA_NV_Q4", false))
            std::fprintf(stderr, "q4lite nv: STRATA_NV_Q4/STRATA_BW_Q4 ignored: this strata-q4-lite was built without -DQ4LITE_BW_Q4=ON; running stock path\n");
#endif  // STRATA_RTX30_CUDA
    });
    return kOff;
#else
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) return kOff;
    }
    if (dev < 0 || dev >= 64) return kOff;

    static std::mutex mu;
    static std::atomic<bool> inited[64] = {};   // atomic: the unlocked first check of the double-checked init (REVIEW-NV S8)
    static BwDeviceProfile profiles[64];

    if (!inited[dev]) {
        std::lock_guard<std::mutex> lk(mu);
        if (!inited[dev]) {
            BwDeviceProfile p{};
            p.device = dev;
#ifdef STRATA_RTX30_CUDA
            const bool nv_req = env_flag_set("STRATA_BW_Q4", false) || env_flag_set("STRATA_NV_Q4", false);
            const char* rtx_q = std::getenv("STRATA_RTX30_Q4");
            const char* rtx_ex = std::getenv("STRATA_RTX30_Q4_EXACT");
            int rtx30_mode = 0;   // 0 = off, 1 = exact, 2 = fast
            if (rtx_q && rtx_q[0]) {
                if (env_flag_set("STRATA_RTX30_Q4", false))
                    rtx30_mode = (rtx_ex && rtx_ex[0] && env_flag_set("STRATA_RTX30_Q4_EXACT", false)) ? 1 : 2;
            } else if (rtx_ex && rtx_ex[0] && env_flag_set("STRATA_RTX30_Q4_EXACT", false)) {
                rtx30_mode = 1;
            }
            const bool req = nv_req || (rtx30_mode > 0);
            const bool exact = env_flag_set("STRATA_BW_Q4_EXACT", false) || env_flag_set("STRATA_NV_Q4_EXACT", false) || (rtx30_mode == 1);
#else  // not STRATA_RTX30_CUDA: the base text
            const bool req = env_flag_set("STRATA_BW_Q4", false) || env_flag_set("STRATA_NV_Q4", false);
            const bool exact = env_flag_set("STRATA_BW_Q4_EXACT", false) || env_flag_set("STRATA_NV_Q4_EXACT", false);
#endif  // STRATA_RTX30_CUDA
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
                    const bool is_sm90  = (maj == 9  && minr == 0);
                    const bool is_sm89  = (maj == 8  && minr == 9);
                    const bool is_sm86  = (maj == 8  && minr == 6);
                    const bool is_sm80  = (maj == 8  && minr == 0);
                    const bool is_sm75  = (maj == 7  && minr == 5);
                    const bool is_sm70  = (maj == 7  && minr == 0);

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
                    } else if (is_sm90 && !is_laptop) {
                        if ((str_icontains(dp.name, "H100") || str_icontains(dp.name, "H200")) && sms >= 110 && sms <= 136 && vram >= 72ULL * kGiB) {
                            matched = BwSku::HopperH100;
                        }
                    } else if (is_sm89 && !is_laptop) {
                        if ((str_icontains(dp.name, "6000 Ada") || str_icontains(dp.name, "L40")) && sms >= 136 && sms <= 146 && vram >= 44ULL * kGiB) {
                            matched = BwSku::Rtx6000Ada;
                        } else if (str_icontains(dp.name, "4090") && sms >= 112 && sms <= 132 && vram >= 22ULL * kGiB && vram <= 28ULL * kGiB) {
                            matched = BwSku::Rtx4090;
                        } else if (str_icontains(dp.name, "4080") && sms >= 72 && sms <= 84 && vram >= 14ULL * kGiB && vram <= 18ULL * kGiB) {
                            matched = BwSku::Rtx4080;
                        } else if ((str_icontains(dp.name, "4070 Ti") && sms >= 58 && sms <= 70 && vram >= 11ULL * kGiB && vram <= 18ULL * kGiB) ||
                                   (str_icontains(dp.name, "4070") && sms >= 44 && sms <= 60 && vram >= 11ULL * kGiB && vram <= 18ULL * kGiB) ||
                                   (str_icontains(dp.name, "4060 Ti") && sms >= 32 && sms <= 38 && vram >= 14ULL * kGiB && vram <= 18ULL * kGiB)) {
                            matched = BwSku::Rtx4070Class;
                        }
                    } else if (is_sm80 && !is_laptop) {
                        if (str_icontains(dp.name, "A100") && sms >= 100 && sms <= 112 && vram >= 36ULL * kGiB) {
                            matched = BwSku::AmpereA100;
                        }
                    } else if (is_sm86 && !is_laptop) {
                        if (str_icontains(dp.name, "A6000") && sms >= 80 && sms <= 88 && vram >= 44ULL * kGiB) {
                            matched = BwSku::RtxA6000;
                        } else if (((str_icontains(dp.name, "3090") && sms >= 80 && sms <= 86) ||
                                    (str_icontains(dp.name, "A5000") && sms >= 60 && sms <= 68)) &&
                                   vram >= 22ULL * kGiB && vram <= 28ULL * kGiB) {
                            matched = BwSku::Rtx3090Class;
                        } else if ((str_icontains(dp.name, "3080 Ti") && sms >= 76 && sms <= 84 && vram >= 11ULL * kGiB && vram <= 14ULL * kGiB) ||
                                   (str_icontains(dp.name, "3080") && sms >= 64 && sms <= 74 && vram >= 9ULL * kGiB && vram <= 14ULL * kGiB) ||
                                   (str_icontains(dp.name, "3060") && !str_icontains(dp.name, "3060 Ti") && sms >= 26 && sms <= 32 && vram >= 11ULL * kGiB && vram <= 14ULL * kGiB)) {
                            matched = BwSku::Rtx3080_3060Class;
                        } else if ((str_icontains(dp.name, "3070") || str_icontains(dp.name, "3060 Ti")) && sms >= 36 && sms <= 50 && vram >= 7ULL * kGiB && vram <= 10ULL * kGiB) {
                            matched = BwSku::Rtx3070Class;
#ifdef STRATA_RTX30_CUDA
                        } else if (rtx30_mode > 0 && str_icontains(dp.name, "A4000") && sms >= 44 && sms <= 52 && vram >= 14ULL * kGiB && vram <= 18ULL * kGiB) {
                            matched = BwSku::RtxA4000Class;
                        } else if (rtx30_mode > 0 &&
                                   ((str_icontains(dp.name, "3050") && sms >= 14 && sms <= 24 && vram >= 5ULL * kGiB && vram <= 9ULL * kGiB) ||
                                    (str_icontains(dp.name, "3060") && !str_icontains(dp.name, "3060 Ti") && sms >= 26 && sms <= 32 && vram >= 7ULL * kGiB && vram <= 11ULL * kGiB))) {
                            matched = BwSku::Rtx3050_3060_8GClass;
#endif  // STRATA_RTX30_CUDA
                        }
                    } else if (is_sm75 && !is_laptop) {
                        if ((str_icontains(dp.name, "2080 Ti") && sms >= 64 && sms <= 72 && vram >= 10ULL * kGiB && vram <= 13ULL * kGiB) ||
                            (str_icontains(dp.name, "2080") && sms >= 44 && sms <= 52 && vram >= 7ULL * kGiB && vram <= 10ULL * kGiB) ||
                            (str_icontains(dp.name, "2070") && sms >= 34 && sms <= 44 && vram >= 7ULL * kGiB && vram <= 10ULL * kGiB) ||
                            (str_icontains(dp.name, "2060") && sms >= 28 && sms <= 38 && vram >= 5ULL * kGiB && vram <= 13ULL * kGiB) ||
                            ((str_icontains(dp.name, "RTX 6000") || str_icontains(dp.name, "RTX 8000") ||
                              str_icontains(dp.name, "RTX 5000") || str_icontains(dp.name, "T4")) &&
                             sms >= 38 && sms <= 76 && vram >= 14ULL * kGiB && vram <= 50ULL * kGiB)) {
                            matched = BwSku::TuringRtx20Class;
                        }
                    } else if (is_sm70 && !is_laptop) {
                        if (str_icontains(dp.name, "V100") && sms >= 76 && sms <= 84 && vram >= 14ULL * kGiB && vram <= 36ULL * kGiB) {
                            matched = BwSku::VoltaV100;
                        }
                    }

#ifdef STRATA_RTX30_CUDA
                    if (matched != BwSku::None && (!nv_req && rtx30_mode > 0 && !is_sm86)) {
                        matched = BwSku::None;
                    }
#endif  // STRATA_RTX30_CUDA
                    if (matched != BwSku::None) {
                        p.enabled = true;
#ifdef STRATA_RTX30_CUDA
                        p.rtx30_optin = (rtx30_mode > 0 && is_sm86);
#endif  // STRATA_RTX30_CUDA
                        p.sku = matched;
                        p.cc_major = maj;
                        p.cc_minor = minr;
                        p.has_tc_sm80 = (maj >= 8);
                        p.has_pdl_sm90 = (maj >= 9);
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
                                p.gdn_tc_ntl = 8;              // 8 * 32 = 256 CTAs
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
                            case BwSku::HopperH100:
                                p.sku_name = "NVIDIA Hopper H100/H200";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(48u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 4;
                                p.gdn_tc_ntl = 4;
                                p.prefill_chunk_tokens = 4096;
                                p.allow_qp_full = true;
                                break;
                            case BwSku::Rtx6000Ada:
                                p.sku_name = "NVIDIA RTX 6000 Ada / L40";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(72u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 5;   // 5 * 32 = 160 CTAs (142 SMs)
                                p.gdn_tc_ntl = 4;              // 4 * 32 = 128 CTAs
                                p.prefill_chunk_tokens = 2048;
                                p.allow_qp_full = true;
                                break;
                            case BwSku::Rtx4090:
                                p.sku_name = "GeForce RTX 4090";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(54u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 4;   // 4 * 32 = 128 CTAs (128 SMs)
                                p.gdn_tc_ntl = 2;              // 2 * 32 = 64 CTAs (2x less k/q/T/P traffic; optimal on 4090)
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx4080:
                                p.sku_name = "GeForce RTX 4080";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(48u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 3;   // 3 * 32 = 96 CTAs (76-80 SMs)
                                p.gdn_tc_ntl = 2;              // 2 * 32 = 64 CTAs
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx4070Class:
                                p.sku_name = "GeForce RTX 4070/4060 Ti Ada";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(32u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 2;   // 2 * 32 = 64 CTAs (34-66 SMs)
                                p.gdn_tc_ntl = (sms >= 56) ? 2 : 1;
                                p.prefill_chunk_tokens = (vram >= 14ULL * kGiB) ? 1024 : 512;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::AmpereA100:
                                p.sku_name = "NVIDIA A100 Ampere";
                                p.l2_persist_pin_bytes = std::min<uint32_t>(30u * 1048576u, (l2 * 3u) / 4u);
                                p.gdn_wy_tiles_per_head = 4;
                                p.gdn_tc_ntl = 4;
                                p.prefill_chunk_tokens = 2048;
                                p.allow_qp_full = (vram >= 44ULL * kGiB);
                                break;
                            case BwSku::RtxA6000:
                                p.sku_name = "NVIDIA RTX A6000 Ampere";
                                p.l2_persist_pin_bytes = 0u;   // 6 MiB L2: keep L2 fully dynamic for activations & KV
                                p.gdn_wy_tiles_per_head = 3;   // 96 CTAs (84 SMs)
                                p.gdn_tc_ntl = 2;              // 64 CTAs
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = true;
                                break;
                            case BwSku::Rtx3090Class:
                                p.sku_name = "GeForce RTX 3090 / A5000";
                                p.l2_persist_pin_bytes = 0u;   // 6 MiB L2: do not pin 60 MiB GDN state in 6 MiB L2!
                                p.gdn_wy_tiles_per_head = (sms >= 80) ? 3 : 2;
                                p.gdn_tc_ntl = 2;              // 64 CTAs (64-84 SMs)
                                p.prefill_chunk_tokens = 1024;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx3080_3060Class:
                                p.sku_name = "GeForce RTX 3080/3060 Ampere";
                                p.l2_persist_pin_bytes = 0u;   // 3-6 MiB L2: keep dynamic
                                p.gdn_wy_tiles_per_head = (sms >= 64) ? 2 : 1;
                                p.gdn_tc_ntl = (sms >= 64) ? 2 : 1;
                                p.prefill_chunk_tokens = (sms >= 64) ? 512 : 256;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx3070Class:
                                p.sku_name = "GeForce RTX 3070/3060 Ti Ampere";
                                p.l2_persist_pin_bytes = 0u;   // 4 MiB L2: keep dynamic
                                p.gdn_wy_tiles_per_head = 2;
                                p.gdn_tc_ntl = 1;
                                p.prefill_chunk_tokens = 256;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::TuringRtx20Class:
                                p.sku_name = "NVIDIA Turing RTX 20 / T4";
                                p.l2_persist_pin_bytes = 0u;
                                p.gdn_wy_tiles_per_head = 2;
                                p.gdn_tc_ntl = 1;
                                p.prefill_chunk_tokens = (vram >= 20ULL * kGiB) ? 1024 : 256;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::VoltaV100:
                                p.sku_name = "NVIDIA Volta Tesla V100";
                                p.l2_persist_pin_bytes = 0u;
                                p.gdn_wy_tiles_per_head = 2;
                                p.gdn_tc_ntl = 1;
                                p.prefill_chunk_tokens = (vram >= 20ULL * kGiB) ? 1024 : 512;
                                p.allow_qp_full = false;
                                break;
#ifdef STRATA_RTX30_CUDA
                            case BwSku::RtxA4000Class:
                                p.sku_name = "NVIDIA RTX A4000 Ampere (opt-in)";
                                p.l2_persist_pin_bytes = 0u;   // 4 MiB L2: keep dynamic
                                p.gdn_wy_tiles_per_head = 2;   // 64 CTAs (48 SMs)
                                p.gdn_tc_ntl = 2;
                                p.prefill_chunk_tokens = 512;
                                p.allow_qp_full = false;
                                break;
                            case BwSku::Rtx3050_3060_8GClass:
                                p.sku_name = "GeForce RTX 3050 / 3060 8GB Ampere (opt-in)";
                                p.l2_persist_pin_bytes = 0u;   // 2-3 MiB L2: keep dynamic
                                p.gdn_wy_tiles_per_head = 1;   // conservative scratch & CTA grid
                                p.gdn_tc_ntl = 1;
                                p.prefill_chunk_tokens = 256;
                                p.allow_qp_full = false;
                                break;
#endif  // STRATA_RTX30_CUDA
                            default:
                                break;
                        }
                        // Hardware-clamp persisting L2 window to device limits so cudaDeviceSetLimit never fails
                        if (p.l2_persist_pin_bytes > 0) {
                            if (dp.persistingL2CacheMaxSize > 0) {
                                p.l2_persist_pin_bytes = std::min<uint32_t>(p.l2_persist_pin_bytes, static_cast<uint32_t>(dp.persistingL2CacheMaxSize));
                            } else {
                                p.l2_persist_pin_bytes = 0;
                            }
                            if (dp.accessPolicyMaxWindowSize > 0) {
                                p.l2_persist_pin_bytes = std::min<uint32_t>(p.l2_persist_pin_bytes, static_cast<uint32_t>(dp.accessPolicyMaxWindowSize));
                            }
                        }
                        std::fprintf(stderr,
                            "q4lite nv: STRATA_NV_Q4/STRATA_BW_Q4=1 active (%s mode) on device %d: %s (%s, sm_%d%d, %d SMs, %.1f GiB, L2 %.0f MiB, pin %.0f MiB, tc80=%d, wave=%d CTAs)\n",
                            exact ? "EXACT" : "FAST", dev, p.sku_name, dp.name, maj, minr, sms,
                            static_cast<double>(vram) / static_cast<double>(kGiB),
                            static_cast<double>(l2) / static_cast<double>(kMiB),
                            static_cast<double>(p.l2_persist_pin_bytes) / static_cast<double>(kMiB),
                            p.has_tc_sm80 ? 1 : 0,
                            p.persistent_gemm_ctas);
                    } else {
                        std::fprintf(stderr,
                            "q4lite nv: STRATA_NV_Q4/STRATA_BW_Q4=1 refused on device %d (%s, sm_%d%d, %d SMs, %.1f GiB): unsupported card, running stock path\n",
                            dev, dp.name, maj, minr, sms, static_cast<double>(vram) / static_cast<double>(kGiB));
                    }
                } else {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "q4lite nv: STRATA_NV_Q4/STRATA_BW_Q4=1 refused on device %d (cudaGetDeviceProperties failed): running stock path\n", dev);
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
    if (p.exact) return false;   // NEVER run non-bit-exact paths when STRATA_BW_Q4_EXACT=1 / STRATA_NV_Q4_EXACT=1!
    return env_flag_set(env_name, default_in_fast);
}

// Stage 1 switches
inline bool vhead_on(int dev = -1)     { return sub_lossless_on(dev, "STRATA_BW_Q4_VHEAD", device_profile(dev).sku != BwSku::VoltaV100); }
inline bool vhead_forced(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_VHEAD", false); }
inline bool pdl_on(int dev = -1)       { return device_profile(dev).has_pdl_sm90 && sub_lossless_on(dev, "STRATA_BW_Q4_PDL", true); }
inline bool l2_on(int dev = -1)        { return device_profile(dev).l2_persist_pin_bytes > 0 && sub_lossless_on(dev, "STRATA_BW_Q4_L2", true); }
inline bool elastic_on(int dev = -1)   { return sub_lossless_on(dev, "STRATA_BW_Q4_ELASTIC", true); }
inline bool lru_on(int dev = -1)       { return sub_fast_on(dev, "STRATA_BW_Q4_LRU", true); }         // FAST only so EXACT N=1 and N=64 stay 100% identical on partial-VRAM!
inline bool wave_exact_on(int dev = -1){ return sub_lossless_on(dev, "STRATA_BW_Q4_WAVE", device_profile(dev).sku != BwSku::VoltaV100); }   // bit-exact grid sizing (e.g. k_fused)
inline bool wave_fast_on(int dev = -1) { return sub_fast_on(dev, "STRATA_BW_Q4_WAVE", device_profile(dev).sku != BwSku::VoltaV100); }       // dense_gemm nz/tn wave sizing
inline bool act_q8_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_ACT_Q8", true); }     // Q8Blk __dp4a routed MoE decode
inline bool s8f_on(int dev = -1)       { return sub_fast_on(dev, "STRATA_BW_Q4_S8F", device_profile(dev).sku != BwSku::VoltaV100); }        // remove gdn.qkv/gdn.z from s8f_skip + N=1..16 fused HC4 S8F

// Stage 2 switches (prefill TC, WY GDN, 256K QSA, SealKV)
// NOTE: PF_I8 (2-stage cp.async + 0x4B400000 exact I2F + qp reuse) and GDN_WY (<=49 KiB compact SMEM
//       with exact NP=3 FP16x3 arithmetic) are 0.0 ULP bit-identical to stock -> ON in BOTH EXACT and FAST on sm_80+!
inline bool pf_i8_bw_on(int dev = -1)  { return device_profile(dev).has_tc_sm80 && sub_lossless_on(dev, "STRATA_BW_Q4_PF_I8", true); }  // 2-stage cp.async + exact 0x4B400000 I2F + qp reuse
inline bool cublaslt_on(int dev = -1)  { return sub_fast_on(dev, "STRATA_BW_Q4_CUBLASLT", device_profile(dev).sku != BwSku::VoltaV100); }   // dlopen libcublasLt FP16->FP32 dense trunk prefill (FAST; opt-in on V100 so default FAST passes 4/4 Golden)
inline bool gdn_wy_on(int dev = -1)    { return device_profile(dev).has_tc_sm80 && sub_lossless_on(dev, "STRATA_BW_Q4_GDN_WY", true); } // <=49 KiB SMEM + SM-tuned WY CTAs (NP=3 exact!)
inline bool gdn_bf16_on(int dev = -1)  { const auto& p = device_profile(dev); return p.has_tc_sm80 && sub_fast_on(dev, "STRATA_BW_Q4_GDN_BF16", p.vram_bytes >= 14ULL * kGiB); }    // 1-pass FP16 TC GDN scan in FAST (>=14 GiB default; opt-in on <=12 GiB so Ultra FAST passes 4/4 Golden)
inline bool qsa_256k_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_QSA_256K", true); } // TK_PER_MAX=66 register top-k
inline bool qsa_fp8_on(int dev = -1)   { return device_profile(dev).has_tc_sm80 && sub_fast_on(dev, "STRATA_BW_Q4_QSA_FP8", false); }    // opt-in FP8 E4M3 two-pass scorer (TC qsa_block_scores_tc wins <=64K!)
inline bool sealkv_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_SEALKV", device_profile(dev).sku != BwSku::VoltaV100); }     // Seal4 / Seal2 KV codec

// Stage 3 switches (Zero-Doorbell MTP/Tree, graphed C32/C64)
// NOTE: Speculative drafter quantization (Q8_G64 trunk + Q4_G64 shortlist head) is 100% lossless for
//       greedy target verification -> ON in BOTH EXACT and FAST!
inline bool mtp_q8_on(int dev = -1)    { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_Q8", true); } // Q8_G64 MTP trunk + Q4_G64 shortlist draft head
inline bool mtp_tree_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_TREE", true); } // 1-graph verify+commit + Zero-Doorbell MTP/Tree16
inline bool batch_graph_on(int dev = -1){ return sub_lossless_on(dev, "STRATA_BW_Q4_BATCH_GRAPH", true); } // single-stream batched GDN/QSA + bucketed C8..C64 graphs

// Stage 5B / 6 switches (100% Strata-native kernels)
inline bool gdn_split_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_GDN_SPLIT", device_profile(dev).sku != BwSku::VoltaV100); } // 16-way split-CTA GDN decode/verify/commit (bitwise identical)
inline bool qsa_tc_on(int dev = -1)    { return device_profile(dev).has_tc_sm80 && sub_fast_on(dev, "STRATA_BW_Q4_QSA_TC", false); }       // Opt-in GQA-16 TC QSA prompt attention (sm_80+)
inline bool lt_i8_on(int dev = -1)     { return sub_fast_on(dev, "STRATA_BW_Q4_LT_I8", false); }        // Opt-in global-scale cublasLt INT8 (lossless FP16 cublasLt passes KL!)
inline bool mtp_bpe_on(int dev = -1)   { return sub_lossless_on(dev, "STRATA_BW_Q4_MTP_BPE", true); }   // 49,472-row BPE-frequency + special-token Q4_G64 MTP draft head (~51 MiB, lossless)
inline bool pf_ns1_on(int dev = -1)    { return sub_fast_on(dev, "STRATA_BW_Q4_PF_NS1", false); }       // Opt-in 1-slice INT8 TC activations on S4_K MoE (NS=2 keeps Golden KL PASS & PAR C64 64/64!)
inline bool win_group_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_WIN_GROUP", false); } // Opt-in grouped MoE for N=2..16

// Stage 7/8 switches (fused HC prefill, adaptive MTP spec boost, partial-VRAM host-expert prefill staging)
inline bool hc_prefill_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_HC_PF", true); }     // Fused prefill HC4 (bit-exact norm+rot/act+rot in EXACT; zero-u/zero-hn FP16 TC in FAST on sm_80+)
inline bool spec_boost_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_SPEC_BOOST", false) && !sub_lossless_on(dev, "STRATA_BW_Q4_FIXED_SPEC", false); } // Opt-in adaptive MTP K=4 (default OFF: K=2 is faster & 100% IDENTICAL)
inline bool host_stage_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_HOST_STAGE", true); } // H2D DMA staging of host-overflow MoE experts during prefill (partial-VRAM cards, bitwise identical)
#ifdef STRATA_RTX30_CUDA
inline int  rtx30_stage_nbuf_override() { return env_int_val("STRATA_RTX30_Q4_STAGE_NBUF", -1); }   // -1 = auto, 0/1/2 explicit
inline int  rtx30_stage_mib_override()  { return env_int_val("STRATA_RTX30_Q4_STAGE_MIB", 0); }     // 0 = auto, 32/64/96 explicit
#endif  // STRATA_RTX30_CUDA

// Stage 9 switches (1,000+ tok/s C1: native DFlash2, m=16 Hybrid Tree verify, m16n8k32 verify dense/MoE, Zero-Doorbell WHILE graph)
inline bool df2_on(int dev = -1) {
    const auto& p = device_profile(dev);
    const bool arch_ok = (p.cc_major >= 7);   // sm_70+ Volta/Turing/Ampere/Ada/Hopper/Blackwell
    return arch_ok && sub_lossless_on(dev, "STRATA_BW_Q4_DF2", true);
}
inline bool tree16_on(int dev = -1)     { return sub_lossless_on(dev, "STRATA_BW_Q4_TREE16", false); }    // Opt-in m=16 Hybrid Tree (default off, matching Engine A; --tree 16 or STRATA_BW_Q4_TREE16=1 enables)
inline bool adapt_tree_on(int dev = -1) { return sub_lossless_on(dev, "STRATA_BW_Q4_ADAPT_TREE", true); } // Adaptive Tree width (N=8 uncertain prose vs N=16 chained/suffix)
inline bool win_tc_on(int dev = -1)     {
    const auto& p = device_profile(dev);
    if (!p.has_tc_sm80) return false;
    // On Blackwell sm_120 (Ultra.strata), NS=3 m16n8k32 verify stays ON in both EXACT and FAST.
    // On pre-Blackwell sm_80/86/89/90, keep m16n8k32 verify in FAST mode only so EXACT stays
    // 0.0-ULP bit-identical to Plain N=1 across Compact (S1.5/S2_E8P), Balanced, and Ultra!
    return (p.cc_major >= 12) ? sub_lossless_on(dev, "STRATA_BW_Q4_WIN_TC", true)
                              : sub_fast_on(dev, "STRATA_BW_Q4_WIN_TC", true);
}
inline int  win_tc_min_n(int dev = -1)  {
    (void)dev;
    // Across sm_80..sm_120, N=2..3 (MTP K=2) is faster and 0-ULP bit-exact on 1-launch gemv_sk + k_fused
    // than 16-col m16n8k32 TC verify; N >= 4 (DFlash2 N=8, Tree16, Wide-32/64) uses m16n8k32 verify.
    return 4;
}
inline bool cond_loop_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_COND_LOOP", false); } // Opt-in fixed-N Zero-Doorbell WHILE loop (default off to allow adaptive N=8/16!)
inline bool df2_chain_on(int dev = -1)  { return sub_lossless_on(dev, "STRATA_BW_Q4_DF2_CHAIN", false); } // Opt-in 2-block chained DFlash2 (default off: avoids unconditional 2nd block cost)
inline bool wide_win_on(int dev = -1)   {
    const auto& p = device_profile(dev);
    if (!p.has_tc_sm80 || p.vram_bytes < 22ULL * kGiB) return false;
    return (p.cc_major >= 12) ? sub_lossless_on(dev, "STRATA_BW_Q4_WIDE_WIN", true)
                              : sub_fast_on(dev, "STRATA_BW_Q4_WIDE_WIN", true);
} // Wide-32/64 linear suffix verify (>=24 GB sm_80+ cards when VRAM headroom >= 512 MiB; 0 extra VRAM on 16 GB cards)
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
