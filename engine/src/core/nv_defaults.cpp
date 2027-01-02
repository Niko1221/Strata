// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/nv_arch_class.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/sm120_series.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/start_fast.hpp"
#endif
#include "strata/prefill/fused_tile_rule.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::core {

namespace {
bool off(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}

constexpr bool is_hip_build() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    return true;
#else
    return false;
#endif
}

bool icontains(const char* hay, const char* needle) {
    if (hay == nullptr || needle == nullptr || needle[0] == '\0') return false;
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int cc = strata::cc_of(major, minor);
    if (vram_bytes == 0) return false;
    if ((cc / 10) == 12) return vram_bytes <= kAdaptFetchMaxVramBytes;
    if (cc == 86 || cc == 89) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

bool sm75_tensor_core_card(const char* name) {
    // Allowlist only: an unknown sm_75 name keeps the pre-0.2.34 path rather than take a table measured on RTX 20.
    return icontains(name, "RTX 20") || icontains(name, "TITAN RTX") || icontains(name, "Quadro RTX") ||
           icontains(name, "Tesla T");
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    return nv_default_env(major, minor, defaults026, main_vram_bytes, 0, true, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version) {
    return nv_default_env(major, minor, defaults026, main_vram_bytes, cudart_version, true, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version, bool sm75_tensor_cores, int main_sm_count) {
    std::vector<std::pair<std::string, std::string>> t;
    constexpr uint64_t kVheadMinVramBytes = 22ull << 30;
    const NvArchClass ac = classify_nv_arch(major, minor, main_sm_count);
    if (ac == NvArchClass::AmpereDc) {
        // Ampere datacenter (NVIDIA A100 / A30 / CMP 170HX, sm_80).
        if (off("STRATA_SM80_PERF") || defaults026) return t;
        t = {
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_ATTN_DAILY", "1"},
            {"STRATA_GR_UP75", "1"},
            {"STRATA_GU_SWIGLU", "1"},
            {"STRATA_QSA_ROWS", "1"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PF_FUSED_KQD", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
            {"STRATA_PF_GEMM_W8A8", "1"},
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (ac == NvArchClass::Ampere) {
        if (off("STRATA_SM86_PERF")) return t;
        t = {
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_CPU_IQ_ALL_EXACT1", "1"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_ATTN_DAILY", "1"},
            {"STRATA_GR_UP75", "1"},
            {"STRATA_GU_SWIGLU", "1"},
            {"STRATA_QSA_ROWS", "1"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (!defaults026) {
            t.push_back({"STRATA_KQP_CUDA", "1"});
            t.push_back({"STRATA_KQP_CUDA_FAST", "1"});
            t.push_back({"STRATA_HC_BF16TC", "1"});
            t.push_back({"STRATA_K256_CPASYNC", "1"});
            // #10804: STRATA_PF_GEMM_W8A8=1 breaks 128K deep-context needle recall on sm_86 (4/5 vs 5/5); keep opt-in only.
            t.push_back({"STRATA_PF_FUSE_COMBINE_WRITE", "1"});
            t.push_back({"STRATA_PF_FUSE_INJECT", "1"});
            t.push_back({"STRATA_PA_I8_TR", "1"});
            t.push_back({"STRATA_DQ_FAST", "1"});
            t.push_back({"STRATA_Q8_V70", "1"});
            t.push_back({"STRATA_MMVQ_IL_86Q", "1"});
            t.push_back({"STRATA_ATTN_PF", "1"});
            t.push_back({"STRATA_UC_SWZ", "1"});
            // D2 (v0.2.45): cost-aware adaptive MTP window (+2.6..+9.8% measured on Ampere sm_86).
            t.push_back({"STRATA_SPEC_COST", "1"});
#if defined(_WIN32)
            // R3: bring Windows CUDA >=64-SM cards (RTX 3080/3090/A6000) to Linux GDN_TC parity (+4.4..+5.7%, R2 20/20 needles).
            if (main_sm_count >= 64) {
                t.push_back({"STRATA_GDN_TC", "1"});
                t.push_back({"STRATA_GDN_CONVL2", "2"});
            }
#endif
            if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
#ifdef STRATA_Q4_LITE
            // #12062 (B4): calibrated DFlash2 Tree-16 (+20.6% on RTX 3090 sm_86, lossless parity).
            // Scoped to >= 20 GiB Ampere/Ada (sm_120 Blackwell stays on native BW_DEEP_SPEC linear DFlash2).
            if (main_vram_bytes >= (20ull << 30)) t.push_back({"STRATA_DF2_TREE16_CAL", "1"});
#endif
#if defined(STRATA_RTX30_CUDA) && defined(STRATA_Q4_LITE)
            // STRATA_RTX30_Q4's exact mode: the same text, 3% to 6% more tokens/s on an RTX 3090.  Measured on Qwen4 only, not
            // below 20 GiB: "auto" checks each card, so a smaller second card keeps the stock path.
            // A STRATA_RTX30_Q4 of the user wins: 0 is off, 1 is the fast mode.
            if (main_vram_bytes >= (20ull << 30) && std::getenv("STRATA_RTX30_Q4") == nullptr) t.push_back({"STRATA_RTX30_Q4_EXACT", "auto"});
#endif
        }
        if (!defaults026 && adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
#ifdef STRATA_RTX30_CUDA
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes ||
                 (!defaults026 && main_vram_bytes > kAdaptFetchLowVramBytes &&
                  strata::core::rtx30_q4_request().mode == 2 &&
                  strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_DEVHITS", true))) {
            t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
        }
#else  // not STRATA_RTX30_CUDA: the base text
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
#endif  // STRATA_RTX30_CUDA
    } else if (ac == NvArchClass::Ada) {
        // RTX 40 / Ada Lovelace (sm_89: RTX 4090 / 4080 / 4070 / 4060 / L40S / RTX 6000 Ada).
        if (off("STRATA_SM89_PERF") || defaults026) return t;
        t = {
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_ATTN_DAILY", "1"},
            {"STRATA_GR_UP75", "1"},
            {"STRATA_GU_SWIGLU", "1"},
            {"STRATA_QSA_ROWS", "1"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_PREFILL_CPU_SHARE_MAX", "6144"},
            {"STRATA_KQP_CUDA", "1"},
            {"STRATA_KQP_CUDA_FAST", "1"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
#if !defined(STRATA_Q4_LITE)
            // T17 / #12457: on Qwen4 (q4_lite) Ada sm_89, STRATA_PF_GEMM_W8A8=1 drops prompt top-1 to 90%
            // (KL mean 0.03310, max 0.39568 on RTX 4090 Compact; 95% / 0.17620 on RTX 4060 #12457) for only
            // ~4-8% prefill delta; keep opt-in on q4_lite (matching sm_86/GB10) while leaving flash_next untouched.
            {"STRATA_PF_GEMM_W8A8", "1"},
#endif
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_AD102_QSA", "1"},
            {"STRATA_AD102_OPT", "1"},
            {"STRATA_NV8211", "1"},
            // D2 (v0.2.45): cost-aware adaptive MTP window (+1.3% s3, +5.3% vs s4_cost0) & 2-tier draft vocab (+4.3..+5.4%, 0 MiB VRAM) on sm_89 Ada.
            {"STRATA_SPEC_COST", "1"},
            {"STRATA_MTP_2TIER_VOCAB", "1"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
#ifdef STRATA_Q4_LITE
        // #12062 (B4): calibrated DFlash2 Tree-16 (+17.3% on RTX 4090 sm_89, lossless parity).
        if (main_vram_bytes >= (20ull << 30)) t.push_back({"STRATA_DF2_TREE16_CAL", "1"});
        // v0.2.48 Ada (sm_89) 0-ULP speed wave (RTX 4090 ABBA, 100% bit-exact):
        t.push_back({"STRATA_DF2_SM89_GEMM", "1"});
        if (main_sm_count >= 114) t.push_back({"STRATA_AD102_B6_EXTRA", "1"});
        t.push_back({"STRATA_PF_FUSED_TILE", "32"});
        t.push_back({"STRATA_PLE_BATCH_FUSED", "1"});
        t.push_back({"STRATA_IQ4NL_GATHER_VECTOR", "1"});
        t.push_back({"STRATA_GDN_AB_KBURST", "1"});
#endif
#if defined(_WIN32)
        // R3: bring Windows CUDA >=64-SM Ada cards (RTX 4080/4090/L40S; excludes <64-SM 4060/4070) to Linux GDN_TC parity.
        if (main_sm_count >= 64) {
            t.push_back({"STRATA_GDN_TC", "1"});
            t.push_back({"STRATA_GDN_CONVL2", "2"});
        }
#endif
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (ac == NvArchClass::Hopper) {
        // Hopper datacenter (NVIDIA H100 / H200 / GH200, sm_90).
        if (off("STRATA_SM90_PERF") || defaults026) return t;
        t = {
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PF_FUSED_KQD", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
            {"STRATA_PF_GEMM_W8A8", "1"},
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
#ifndef STRATA_Q4_LITE
            t.push_back({"STRATA_Q4_D_PDL", "1"});
#endif
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (ac == NvArchClass::BwDc) {
        // Datacenter Blackwell (NVIDIA B200 / B300 / GB200, sm_100 / sm_103).
        if (off("STRATA_SM100_PERF") || defaults026) return t;
        t = {
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
            {"STRATA_PF_GEMM_W8A8", "1"},
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
#ifndef STRATA_Q4_LITE
            t.push_back({"STRATA_Q4_D_PDL", "1"});
#endif
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes >= kVheadMinVramBytes) t.push_back({"STRATA_VHEAD_BITPLANE", "1"});
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (ac == NvArchClass::BwBig || ac == NvArchClass::BwSmall) {
        // RTX 50 / PRO Blackwell (sm_120): strict separation between BW_BIG (>= 160 SMs: 5090 / PRO 6000)
        // and BW_SMALL (< 160 SMs: 5080 / 5070 Ti / 5070 / 5060 Ti / PRO 5000).
        if (off("STRATA_SM120_PERF") || defaults026) return t;
        const bool bw_big = (ac == NvArchClass::BwBig);
        t = {
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_PREFILL_NVFP4", "w4a4"},
            {"STRATA_KQP_CUDA", "1"},
            {"STRATA_KQP_CUDA_FAST", "1"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
            {"STRATA_PF_GEMM_W8A8", "1"},
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_NV8211", "1"},
            {"STRATA_HC_Q8_FAST", "2"},
            {"STRATA_MMVQ_WIDE_EXACT", "1"},
            // D2 (v0.2.45): cost-aware adaptive MTP window (+2.6..+9.8%) & 2-tier draft vocab (+2.4..+3.6%) on sm_120.
            {"STRATA_SPEC_COST", "1"},
            {"STRATA_MTP_2TIER_VOCAB", "1"},
        };
        if (bw_big && main_vram_bytes > kAdaptFetchMaxVramBytes) {
            // BW_BIG (RTX 5090 / RTX PRO 6000, >= 160 SMs, > 16 GiB): Golden-36-verified MXFP8 prefill + fused combine-write + PDL.
            t.push_back({"STRATA_PF_MXFP8", "1"});
            t.push_back({"STRATA_PF_MXFP8_MOE", "1"});
            t.push_back({"STRATA_PF_MXFP8_IQD", "1"});
            t.push_back({"STRATA_PF_R16", "1"});
            t.push_back({"STRATA_PF_FUSE_INJECT", "1"});
            t.push_back({"STRATA_PF_MXFP8_HCDOWN", "1"});
            t.push_back({"STRATA_PF_DM16", "1"});
            t.push_back({"STRATA_PF_FUSE_COMBINE_WRITE", "1"});
            t.push_back({"STRATA_DF_PDL", "1"});
            // Full-VRAM BW_BIG without --expert-profile: raise owned prefill chunk from 2048 to 8192 (headroom-checked, >= 4 GiB kept free).
            t.push_back({"STRATA_PF_OWN_CHUNK", "8192"});
            // v0.2.45 (#11014) RTX 5090 silicon-verified 0-ULP winners (128/128 bit-exact, net-faster prefill + decode):
            t.push_back({"STRATA_HC_BF16TC_PDL", "1"});
#ifdef STRATA_Q4_LITE
            // F15: fix live reader env var names (STRATA_HC_BF16TC_NG4, STRATA_PF_PRUNE_L39) and remove dead STRATA_PF_GDN_PIPE.
            t.push_back({"STRATA_HC_BF16TC_NG4", "1"});
            // v0.2.45 PRO 6000 Blackwell BW_BIG silicon-verified 0-ULP winner (+1.65% Plain TG, +1.25% DFlash-2 TG, 64/64 exact):
            t.push_back({"STRATA_HC_BF16TC_SM120", "1"});
            t.push_back({"STRATA_PF_PRUNE_L39", "1"});
#else
            t.push_back({"STRATA_HC_BF16TC_NG", "4"});
            // v0.2.45 PRO 6000 Blackwell BW_BIG silicon-verified 0-ULP winner (+1.65% Plain TG, +1.25% DFlash-2 TG, 64/64 exact):
            t.push_back({"STRATA_HC_BF16TC_SM120", "1"});
            t.push_back({"STRATA_PF_GDN_PIPE", "1"});
            t.push_back({"STRATA_PF_PRUNE_39", "1"});
#endif
            // CUDA 13.0 sm_120 (170 SMs): double-stage fused GDN conv+scan (strictly guarded by qualify_schedule).
            if (cudart_version >= 13000) t.push_back({"STRATA_PF_GDN_DOUBLE_STAGE", "1"});
        } else if (!bw_big) {
            // BW_SMALL (RTX 5080 / 5070 Ti / 5070 / 5060 Ti / PRO 5000, < 160 SMs): strictly separate from BW_BIG.
            // R3 RTX 5080 silicon-verified (+3.6..+4.3% at 4K/16K on Q3_K_XXS and UD-IQ4_XS, lower KL vs FP16, 0 extra VRAM);
            // PF_MXFP8 / PF_MXFP8_MOE stay OFF on BW_SMALL (slower at 4K + 3 GiB VRAM cost on 16 GB cards).
            t.push_back({"STRATA_PF_R16", "1"});
            t.push_back({"STRATA_PF_FUSE_COMBINE_WRITE", "1"});
            t.push_back({"STRATA_PF_FUSE_INJECT", "1"});
        }
#if defined(_WIN32)
        // R3: bring Windows CUDA >=64-SM Blackwell cards (RTX 5070 Ti/5080/5090/PRO 5000/6000) to Linux GDN_TC parity.
        if (main_sm_count >= 64) {
            t.push_back({"STRATA_GDN_TC", "1"});
            t.push_back({"STRATA_GDN_CONVL2", "2"});
        }
#endif
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
#ifndef STRATA_Q4_LITE
            t.push_back({"STRATA_Q4_D_PDL", "1"});
#endif
            t.push_back({"STRATA_SMALL_UNR", "3"});
            if (main_vram_bytes > kAdaptFetchMaxVramBytes || nv8211_main_card_flag() != 0) {
                t.push_back({"STRATA_GRAPH_PRIO", "1"});
                t.push_back({"STRATA_LFUSE_PAIR", "0"});
                t.push_back({"STRATA_BATCH_SIDE_MIXER", "1"});
                t.push_back({"STRATA_BATCH_QSA_STREAM_OPT", "1"});
                t.push_back({"STRATA_BATCH_SLOT_RUNS", "1"});
            }
        }
#endif
        if (strata::df_ple_default(cudart_version, is_hip_build(), major, minor)) {
            t.push_back({"STRATA_DF_PLE", "1"});
        }
        // Blackwell sm_120: direct Q8_0/Q6_K/Q5_K LM head beats STRATA_VHEAD_BITPLANE=1 across T=1, 3, 8
        // (+1.4% to +3.1% greedy, 100% bit-exact) and keeps 286 MiB of VRAM free; keep bit-plane opt-in on sm_120.
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (ac == NvArchClass::Turing) {
        // Turing with FP16/INT8 tensor cores (RTX 20 / TITAN RTX / Quadro RTX / Tesla T; sm_75, excludes GTX 16).
        // R4: #9285 fused IMMA downs (+16% @ 4K / +5.4% @ 16K vs FP16 TC and +38..+40% vs int8 on UD-IQ3_XXS, lower KL);
        // Q2_K/Q3_K stay on HMMA_GROUPED FP16 TC (EXPERT_I8_KQUANTS=2 measured 2.2x slower at 16K on RTX 2080 Ti).
        if (!sm75_tensor_cores || off("STRATA_SM75_PERF") || defaults026) return t;
        t = {
            {"STRATA_BF16_TC", "1"},
            {"STRATA_SELECT_SIMT", "1"},
            {"STRATA_PA_V2T", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_Q8_V70", "1"},
            {"STRATA_HMMA_GROUPED", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_PF_FUSED", "1"},
            {"STRATA_PF_FUSED_SM75", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
        };
#ifdef STRATA_Q4_OPT
        // #9116 (Q4-26): 13 parity-verified decode/prefill switches for Qwen4 on RTX 20 / Quadro RTX (sm_75).
        // Guarded under STRATA_Q4_OPT so Qwen3.8-Flash-Next stays untouched.
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_ADAPT_LAG", "2"});
            t.push_back({"STRATA_CPU_IQ_ALL_EXACT1", "1"});
            t.push_back({"STRATA_SIDE_MIXER", "2"});
            t.push_back({"STRATA_ATTN_DAILY", "1"});
            t.push_back({"STRATA_GR_UP75", "1"});
            t.push_back({"STRATA_GU_SWIGLU", "1"});
            t.push_back({"STRATA_QSA_ROWS", "1"});
            t.push_back({"STRATA_DEQUANT_SIDE", "1"});
            t.push_back({"STRATA_LFUSE", "1"});
            t.push_back({"STRATA_PLE_COMPACT", "1"});
            t.push_back({"STRATA_PLE_COPY_STREAM", "1"});
            t.push_back({"STRATA_HC_UPMIX", "1"});
            t.push_back({"STRATA_Q80_ROWS1", "1"});
        }
#endif
    } else if (ac == NvArchClass::Volta) {
        // Volta (Tesla V100 / Titan V / Quadro GV100, sm_70).
        if (off("STRATA_SM70_PERF") || defaults026) return t;
        t = {
            {"STRATA_ADAPT_OVERLAP", "1"},
            {"STRATA_SM70_TABLE", "1"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_TSUM", "1"},
            {"STRATA_SMALL_UNR", "3"},
            {"STRATA_GR_NORM_FAST", "1"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_ARGMAX_ROWS_SM70", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_GDN_SPLIT", "1"},
            {"STRATA_SH_STREAM", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_NO_MMVQ_ROWS2", "1"},
            {"STRATA_CPU_IQ_ALL_EXACT1", "1"},
            {"STRATA_GR_Q8_DOWN_MODE", "2"},
            {"STRATA_GR_Q8_UP_COLS", "16"},
            {"STRATA_GR_Q8_UP_MODE", "2"},
            {"STRATA_SCORES_HALVE", "1"},
            {"STRATA_SCORES_THREAD", "1"},
            {"STRATA_TOPK_SAMPLE", "1"},
            {"STRATA_SELECT_LONG", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_HMMA_GROUPED", "1"},
        };
    } else if (ac == NvArchClass::PascalGp100) {
        if (off("STRATA_SM60_PERF")) return t;
        t = {
            {"STRATA_ADAPT_NOWAIT", "1"},
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_FUSE_WAIT", "2"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_FUSE_DECODE", "1"},
            {"STRATA_GR_UP75", "1"},
        };
        if (!defaults026) {
            t.push_back({"STRATA_Q8_SM60_EXACT", "1"});
            t.push_back({"STRATA_PASCAL_DP4A", "1"});
        }
    } else if (ac == NvArchClass::PascalGp102) {
        // Pascal GP102/GP104/GP106 (Tesla P40 / GTX 1080 Ti / 1070 / 1060, sm_61 with hardware __dp4a).
        if (off("STRATA_SM61_PERF") || off("STRATA_SM60_PERF") || defaults026) return t;
        t = {
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_B6_MMVQ_ROWS", "1"},
            {"STRATA_GR_UP75", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PASCAL_DP4A", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_EXPERT_I8_KQUANTS", "2"},
        };
    } else if (ac == NvArchClass::Gb10) {
        // GB10 (NVIDIA DGX Spark, 48 SMs, unified memory, sm_121): strictly separate from BW_BIG/BW_SMALL.
        // U5 + R5: tile-3 int8 experts (bit-exact +2%) and fused KQ downs (Q4_K/Q5_K/Q6_K + R5c IQ3_S/Q4_K, IQ4_XS/Q5_K).
        // EXPERT_I8_KQUANTS=2 and PF_GEMM_W8A8=1 stay opt-in (FP16 TC beat dp4a at 16K on Blackwell without KQP; R2 KL gate on W8A8).
        if (off("STRATA_SM121_PERF") || defaults026) return t;
        t = {
            {"STRATA_PF_FUSED", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PF_FUSED_KQD", "1"},
            {"STRATA_I8_TM", "3"},
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_SPEC_COST", "1"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PREFILL_NVFP4", "w4a4"},
            {"STRATA_HC_BF16TC", "1"},
            {"STRATA_K256_CPASYNC", "1"},
            {"STRATA_PA_I8_TR", "1"},
            {"STRATA_DQ_FAST", "1"},
            {"STRATA_Q6_PACKED", "1"},
            {"STRATA_Q45_PACKED", "1"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
#ifndef STRATA_Q4_LITE
            t.push_back({"STRATA_Q4_D_PDL", "1"});
#endif
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    }
    return t;
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
// STRATA_SM120_FILL=1 (default ON on sm_120 in Qwen4 CUDA builds; STRATA_SM120_FILL=0 turns it off):
// one switch for the "fill the card" kernels and launch orders on RTX 50 cards.  Each class has its own list,
// measured on that class; nothing is taken over from one to the other: 160 and more shader units (measured on an
// RTX 5090), 48 and fewer (measured on an RTX 5070).  Between 49 and 159 SMs (RTX 5070 Ti / 5080 / PRO 5000)
// nothing was measured, so only the conservative host-side parts are enabled there.  Any user-set switch wins.
static void apply_fill_set(NvArchClass ac, int sms) {
    const char* env = std::getenv("STRATA_SM120_FILL");
    if (env != nullptr && env[0] == '0') return;   // explicit disable escape hatch
    const bool is_sm120 = (ac == NvArchClass::BwBig || ac == NvArchClass::BwSmall);
    const bool explicit_on = (env != nullptr && env[0] == '1');
    if (!explicit_on) {
        if (!is_sm120 || off("STRATA_SM120_PERF") || strata::qwen_defaults_026()) return;
    }
    auto put_if_unset = [](const char* k, const char* v) -> bool {
        if (std::getenv(k) != nullptr) return false;
#if defined(_WIN32)
        _putenv_s(k, v);
#else
        setenv(k, v, 0);
#endif
        return true;
    };
    // Host-side / early switches (applied before any conversation cache / PLE / decode loop reads them)
    const std::pair<const char*, const char*> early_list[] = {
        {"STRATA_START_FAST", "1"},
        {"STRATA_START_MERGE", "0"},
        {"STRATA_PLE_FAST", "1"},
        {"STRATA_COPY_FAST", "1"},
    };
    for (const auto& kv : early_list) (void) put_if_unset(kv.first, kv.second);
    start_park_defaults();
    std::vector<std::pair<const char*, const char*>> t;
    if (ac == NvArchClass::BwBig && sms >= 160)
        t = {
            {"STRATA_Q8X", "1"},
            {"STRATA_L2_LOADER", "8"},
            {"STRATA_GATE_LOW", "1"},
            {"STRATA_LATE_Z", "1"},
            {"STRATA_EXPERT_FAST", "1"},
            {"STRATA_PP_TWIN", "20"},
            {"STRATA_HC_FAST", "4"},
            {"STRATA_HC_WIDE", "3"},
            {"STRATA_HC_TRIGGER", "early"},
            {"STRATA_QSA_ATTN_FUSE", "1"},
            {"STRATA_QSA_INDEX_FUSE", "1"},
            {"STRATA_ROUTER_FUSE", "1"},
            {"STRATA_SPARSE_PDL_EARLY", "1"},
            {"STRATA_EXPERT_WIDE", "1"},
            {"STRATA_DENSE_WIDE", "1"},
            {"STRATA_DENSE_WIDE_FORM", "1"},
            {"STRATA_L2_LOADER_WIDE", "1"},
            {"STRATA_DRAFT_FUSE", "1"},
            {"STRATA_CHATS", "1"},
        };
    else if (ac == NvArchClass::BwSmall && ((sms >= 36 && sms <= 48) || (explicit_on && sms > 0 && sms <= 48)))
        t = {
            {"STRATA_HC_FAST", "3"},
            {"STRATA_HC_WIDE", "2"},
            {"STRATA_HC_TRIGGER", "early"},
            {"STRATA_QSA_ATTN_FUSE", "1"},
            {"STRATA_QSA_INDEX_FUSE", "1"},
            {"STRATA_DENSE_WIDE", "1"},
            {"STRATA_DRAFT_FUSE", "1"},
        };
    int n = 0;
    std::string names;
    for (const auto& kv : t) {
        if (!put_if_unset(kv.first, kv.second)) continue;
        names += std::string(n++ ? " " : "") + (kv.first + 7) + "=" + kv.second;
    }
    if (t.empty())
        std::fprintf(stderr, "strata: STRATA_SM120_FILL=1: no measured list for this card (%d shader units; STRATA_SM120_FILL=0 turns it off): only what runs on the processor is on\n", sms);
    else
        std::fprintf(stderr, "strata: STRATA_SM120_FILL=1: %d switches for this class of cards (%d shader units; STRATA_SM120_FILL=0 turns them off; a switch you set is kept): %s\n", n, sms, names.c_str());
}
#endif

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes, int cudart_version, bool sm75_tensor_cores, int main_sm_count) {
    const NvArchClass ac = classify_nv_arch(major, minor, main_sm_count);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    apply_fill_set(ac, main_sm_count);
#endif
    std::vector<std::string> set;
    bool fetch_set = false, split_set = false;
#ifdef STRATA_Q4_LITE
    bool spec_cost_set = false;
#endif
    for (const auto& kv : nv_default_env(major, minor, strata::qwen_defaults_026(), main_vram_bytes, cudart_version, sm75_tensor_cores, main_sm_count)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
        if (kv.first == "STRATA_ADAPT_FETCH") fetch_set = true;
        if (kv.first == "STRATA_GDN_SPLIT") split_set = true;
#ifdef STRATA_Q4_LITE
        if (kv.first == "STRATA_SPEC_COST") spec_cost_set = true;
#endif
    }
    adapt_fetch_default_flag() = fetch_set;
    gdn_split_default_flag() = split_set;
#ifdef STRATA_Q4_LITE
    spec_cost_default_flag() = spec_cost_set;
#endif
    if (!set.empty()) {
        const char* arch_label = nv_arch_class_name(ac);
        const char* perf_env   = ac == NvArchClass::AmpereDc ? "STRATA_SM80_PERF"
                               : ac == NvArchClass::Ampere ? "STRATA_SM86_PERF"
                               : ac == NvArchClass::Ada ? "STRATA_SM89_PERF"
                               : ac == NvArchClass::Hopper ? "STRATA_SM90_PERF"
                               : ac == NvArchClass::BwDc ? "STRATA_SM100_PERF"
                               : ac == NvArchClass::Gb10 ? "STRATA_SM121_PERF"
                               : (ac == NvArchClass::BwBig || ac == NvArchClass::BwSmall) ? "STRATA_SM120_PERF"
                               : ac == NvArchClass::Turing ? "STRATA_SM75_PERF"
                               : ac == NvArchClass::Volta ? "STRATA_SM70_PERF"
                               : ac == NvArchClass::PascalGp102 ? "STRATA_SM61_PERF"
                               : "STRATA_SM60_PERF";
        const bool has_026     = ac != NvArchClass::Ampere && ac != NvArchClass::PascalGp100;
        const bool non_exact   = ac == NvArchClass::BwDc || ac == NvArchClass::Gb10 || ac == NvArchClass::Turing ||
                                 ac == NvArchClass::BwBig || ac == NvArchClass::BwSmall || ac == NvArchClass::Ada ||
                                 ac == NvArchClass::Ampere || fetch_set;
        std::fprintf(stderr, "strata: %s: %zu %sspeed switches on by default (%s=0 turns them off%s; a switch you set is kept%s): ",
                     arch_label, set.size(), non_exact ? "" : "exact ",
                     perf_env, has_026 ? ", as does STRATA_DEFAULTS=026" : "",
                     fetch_set ? "; ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0 turns it off" : "");
        for (size_t i = 0; i < set.size(); ++i) std::fprintf(stderr, "%s%s", i ? " " : "", set[i].c_str() + 7);
        std::fprintf(stderr, "\n");
    }
    return set;
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor) {
    return nv_kq_default_env(min_major, min_minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_kq_default_env(int min_major, int min_minor, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (defaults026) return t;
    if (strata::cc_of(min_major, min_minor) / 10 < 8) return t;   // Volta / Turing / Pascal: not measured, keep the FP16 prompt path
    const char* sw = std::getenv("STRATA_NV_KQ_DEFAULT");
    if (sw != nullptr && sw[0] == '0') return t;
    if (!kNvKqDefaultOn && !(sw != nullptr && sw[0] == '1')) return t;
    t.push_back({"STRATA_MMQ_KQ", "1"});
    (void) min_minor;
    return t;
}

bool nv_kq_fused_here(int major, int minor, int sms) {
    namespace ft = strata::prefill::fused_tile;
    if (ft::pf_env(std::getenv("STRATA_PF_FUSED")) == 0) return false;
    const ft::Card c{strata::sm120_default(major, minor), strata::is_sm121(major, minor), sms, ft::s86_class(major, minor, off("STRATA_PF_FUSED_SM86"))};
    return ft::kq_takes(ft::pf_env(std::getenv("STRATA_PF_FUSED_KQ")), c, ft::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40")));
}

std::string nv_kq_default_line(bool fused_here) {
    return nv_kq_default_line(fused_here, true);
}

std::string nv_kq_default_line(bool fused_here, bool mmq_built) {
    if (!mmq_built) {   // a build without MMQ: Strata's own kernels read every K-quant layer
        if (fused_here)
            return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels "
                   "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); the 'prompt kernels' line below gives the counts";
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own int8 kernels (this engine has no MMQ kernels)";
    }
    if (fused_here)
        return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels where they cover the layer "
               "(Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) and on llama.cpp's MMQ kernels for the rest (STRATA_PF_FUSED_KQ=0 gives all of them back to MMQ)";
    return "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels "
           "(STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)";
}

bool nv_kq_expert_type(int ggml_type) {
    // ggml type ids: Q5_1 = 7, Q4_K = 12, Q5_K = 13, Q6_K = 14 (the cases of prefill::mmq::supported() behind kq_ok())
    return ggml_type == 7 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14;
}

bool nv_kq_line_wanted(const std::vector<std::pair<int, int>>& layer_gate_up_down_types) {
    for (const auto& l : layer_gate_up_down_types)
        if (nv_kq_expert_type(l.first) || nv_kq_expert_type(l.second)) return true;
    return false;
}

std::vector<std::string> apply_nv_kq_default(int min_major, int min_minor, bool fused_here, bool say) {
    std::vector<std::string> set;
    for (const auto& kv : nv_kq_default_env(min_major, min_minor)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (say && !set.empty())   // the engine passes say = false and prints the line after the expert layout is loaded, only for a set with K-quant experts (nv_kq_line_wanted)
        std::fprintf(stderr, "%s\n", nv_kq_default_line(fused_here).c_str());
    return set;
}

void apply_spec_adapt_default(int major, int minor) {
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    // sm_86 only: the P100 (sm_60) gained 4-16% on JSON/code/chat/tool calls but lost 3% on the 4K agent transcript (5/5 pairs), so there it stays opt-in
    // Owner round 9 (2026-10-22): on the z440 A4000s the 5-pair A/B against 0.2.2 was 0.995 (code 0.996, json 1.019, tool 0.973,
    // agent 0.991) and the 3060 was length-confounded, so the earlier +9..17% did not reproduce: opt-in (STRATA_SPEC_ADAPT_SM86=1)
    // until a clean A/B shows it.
    const bool sm86 = mj == 8 && mn == 6;
    if (!sm86) return;
    if (const char* v = std::getenv("STRATA_SPEC_ADAPT_SM86"); v == nullptr || v[0] != '1') return;
    if (off("STRATA_SM86_PERF")) return;
    const std::pair<const char*, const char*> kv[2] = {{"STRATA_SPEC_ADAPT_EVERY", "2"}, {"STRATA_SPEC_ADAPT_WARM", "200"}};
    for (const auto& p : kv) {
        if (std::getenv(p.first) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(p.first, p.second);
#else
        setenv(p.first, p.second, 0);
#endif
    }
}

}  // namespace strata::core
