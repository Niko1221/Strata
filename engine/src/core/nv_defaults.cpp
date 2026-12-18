// src/core/nv_defaults.cpp - see include/strata/core/nv_defaults.hpp.
#include "strata/core/nv_defaults.hpp"
#include "strata/kernels/sm86_blackwell_compat.hpp"

#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/sm120_series.hpp"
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
}  // namespace

bool adapt_fetch_default_card(int major, int minor, uint64_t vram_bytes) {
    const int cc = strata::cc_of(major, minor);
    if (vram_bytes == 0) return false;
    if ((cc / 10) == 12) return vram_bytes <= kAdaptFetchMaxVramBytes;
    if (cc == 86 || cc == 89) return vram_bytes <= kAdaptFetchLowVramBytes;
    return false;
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor) {
    return nv_default_env(major, minor, strata::qwen_defaults_026());
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026) {
    return nv_default_env(major, minor, defaults026, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes) {
    return nv_default_env(major, minor, defaults026, main_vram_bytes, 0);
}

std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor, bool defaults026, uint64_t main_vram_bytes, int cudart_version) {
    std::vector<std::pair<std::string, std::string>> t;
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    if (mj == 8 && mn == 0) {
        // Ampere datacenter (NVIDIA A100 / A30 / CMP 170HX, sm_80).  Active when STRATA_SM80_PERF=1 or STRATA_Q4_ARCH=1; STRATA_SM80_PERF=0 and STRATA_DEFAULTS=026 leave it out.
        if (!q4_arch_flag("STRATA_SM80_PERF") || defaults026) return t;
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
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 8 && mn == 6) {
        if (off("STRATA_SM86_PERF")) return t;
        t = {
            // 148-nv, RTX 3060 + RTX A4000 (IQ3_XXS, default flags, 8 pairs): the stack +9.6% / +14.6% (8/8 each), identity gate IDENTICAL.
            // Each is in because removing it from the full stack cost speed on a card (drop-one, 4 rounds) and saved none on the other.
            // Repeatable output (0.2.15, option 2 of phaseA-tests/par/RESULTS-REPEAT.md (d)): STRATA_ADAPT_NOWAIT=1 is no longer a default here.
            // With it, a verify window ran a swapped-in expert on the GPU or the CPU by its copy's timing, and two starts of the same request
            // differed (RTX A6000, fixed draft table: 7 of 24 requests identical; without it 24 of 24 in 3 of 3 starts).  Its cost there:
            // decode 0.988 [0.969, 1.002] over 3 pairs.  It was in the stack for "A4000 -6.3 points when removed (with ADAPT_LAG), 3060 -0.8";
            // ADAPT_LAG=2 stays, so the copies still get two windows to land.  STRATA_ADAPT_NOWAIT=1 brings it back.
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_CPU_IQ_ALL_EXACT1", "1"},   // A4000 -3.3, 3060 -0.6
            {"STRATA_SIDE_MIXER", "2"},          // A4000 -1.2, 3060 -2.3
            {"STRATA_ATTN_DAILY", "1"},          // -1.2, -1.3
            {"STRATA_GR_UP75", "1"},             // -0.9, -1.8
            {"STRATA_GU_SWIGLU", "1"},           // -0.8, -1.4
            {"STRATA_QSA_ROWS", "1"},            // -0.5, -1.2
            {"STRATA_B6_MMVQ_ROWS", "1"},        // A4000 0, 3060 -1.7
            // 0.2.19 sm_86 (RTX 3090 24 GB / A4000 16 GB): bit-exact pipeline/PLE fusions + fused K-quant prompt
            // kernels. (#6583: STRATA_QFUSE=1 stays opt-in on sm_86 — it overrides STRATA_GR_UP75=1 and disables
            // 1-token self_commit, regressing sm_86 partial-VRAM decode by ~5%. STRATA_HC_Q8=1 also stays opt-in.)
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            // 0.2.20 sm_86 consumer parity (RTX 3070 8 GB / 3060 12 GB): exact kernels matching sm_89/sm_120
            {"STRATA_HC_UPMIX", "1"},
            {"STRATA_Q80_ROWS1", "1"},
            {"STRATA_EXP_MODE", "8"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
        };
#ifdef STRATA_Q4_OPT
        // Qwen4-35B-A3B (the q4_lite build only; alesha-pro/Strata qwen4-opt 0d42d69f1a, RTX 3090: decode 165.6 -> 181.4 tok/s, pp8192 1638 -> 3006).  These stay opt-in
        // on the other shapes: STRATA_QFUSE (#6583: it disabled the one-token self-commit, which the q4_lite build now keeps - verify.cpp g_qfuse_no_self_commit).
        // The fork's STRATA_Q8_INPLACE(_MIN_OUT) / STRATA_Q8_SM60_BPS defaults are NOT taken: on a 3090 with UD-IQ4_XS (Q4-OPT, 36-probe golden, K=256) they changed
        // decode by -0.4% / +0.5% (plain 180.2 vs 180.9, MTP 263.7 vs 265.1), prefill by +2%, and raised the KL against BF16 from 0.0207 to 0.0217 (+5%): the dense Q8_0 GEMVs
        // round in another order (NVIDIA_V100.md).  They stay opt-in.  STRATA_Q4_OPT=0 leaves the two defaults below out.
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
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
    } else if (mj == 8 && mn == 9) {
        // RTX 40 / Ada Lovelace (compute capability 8.9: RTX 4090 / 4080 / 4070 / RTX 6000 Ada).
        // #6462 measured the sm_86 bit-exact set (+6%, KL 0.00000) and CPU share 32/6144 (-26% 3K follow-up TTFT) on RTX 4090.
        // #6431: STRATA_L2_PF=1 stays opt-in (regressed PCIe-streaming decode by 8-12% on partial-VRAM cards).
        // #6583: STRATA_QFUSE=1 stays opt-in alongside STRATA_GR_UP75=1 (overrides GR_UP75 and disables 1-token self_commit,
        // regressing partial-VRAM decode by ~5%).
        // STRATA_SM89_PERF=0 and STRATA_DEFAULTS=026 leave it out.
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
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled() && q4_arch_enabled()) {
            t.push_back({"STRATA_QFUSE", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 9 && mn == 0) {
        // Hopper datacenter (NVIDIA H100 / H200 / GH200, sm_90).  Active when STRATA_SM90_PERF=1 or STRATA_Q4_ARCH=1; STRATA_SM90_PERF=0 and STRATA_DEFAULTS=026 leave it out.
        if (!q4_arch_flag("STRATA_SM90_PERF") || defaults026) return t;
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
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_Q4_D_PDL", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 10 && (mn == 0 || mn == 3)) {
        // Datacenter Blackwell (NVIDIA B200 / B300 / GB200, sm_100 / sm_103).  Active when STRATA_SM100_PERF=1 or STRATA_Q4_ARCH=1; STRATA_SM100_PERF=0 and STRATA_DEFAULTS=026 leave it out.
        if (!q4_arch_flag("STRATA_SM100_PERF") || defaults026) return t;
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
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled()) {
            t.push_back({"STRATA_Q4_D_PDL", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 12 && mn == 0) {
        // RTX 50 / PRO Blackwell (compute capability 12.0; a gfx12 HIP card reports 12.0 too, but this table is applied by the CUDA build only).  STRATA_SM120_PERF=0 and STRATA_DEFAULTS=026 leave it out.
        if (off("STRATA_SM120_PERF") || defaults026) return t;
        t = {
            // the hyper-connection read's fused up projection + mix (gr_upmix), chunks of 33+ tokens.  BW-13 (RTX 5090, UD-Q4_K_XL): BASE-05 identity 27 of 27 (9 prompts, 3 cold starts, up to
            // 31,817 tokens) against the baseline of the released engine; STRATA_HC_UPMIX_CHECK on an 8K prompt: mixed rel RMS 0, max |diff| 0 (the fused kernel is the default pair's bits).
            // STRATA_HC_UPMIX=0 is the way back.  (phaseA-tests/bw/RESULTS-BW-A.md)
            {"STRATA_HC_UPMIX", "1"},
            // #6431: STRATA_L2_PF=1 stays opt-in on sm_120 (regressed NVFP4 batch decode on 2x RTX 5090, IQ3_S on 4x RTX 5080,
            // and 1x RTX 5090 IQ3_S by 8-12% when enabled by default).
            // the one-row-per-block Q8_0 dense kernel (each row keeps its own partial sums: the two-row kernel's bits)
            {"STRATA_Q80_ROWS1", "1"},
            // the grouped native experts' mode-8 layout (the GB10 / P100 / P40 default; exact against the CUDA layout on UD-Q4_K_XL)
            {"STRATA_EXP_MODE", "8"},
            // 0.2.19 sm_120 (RTX 5090 / RTX PRO 5000 Blackwell): exact overlap/PLE/quant fusions (0.000 pts on 11,121-tok
            // force_check) + fused K-quant prompt kernels + wide CPU prefill share + native sm_120a mxf4nvf4 NVFP4 prefill.
            {"STRATA_SIDE_MIXER", "2"},
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PF_FUSED_KQ", "1"},
            {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
            {"STRATA_PREFILL_NVFP4", "w4a4"},
        };
#ifdef STRATA_Q4_OPT
        // Qwen4-35B-A3B (q4_lite build only, RTX 5090 sm_120): keep the forked shared-expert stream low-priority
        // in the captured verify graph (STRATA_GRAPH_PRIO=1) and launch gate/up separately (STRATA_LFUSE_PAIR=0)
        // so sh_cs_ does not saturate SMs against concurrent MoE kernels; bitwise identical by construction.
        // STRATA_Q4_OPT=0, STRATA_SM120_PERF=0, STRATA_DEFAULTS=026, or explicit env vars override these.
        if (strata::core::q4_opt_enabled() && nv8211_main_card_flag() != 0) {   // REVIEW-NV M4: a #8211 addition, opt-in (strata/core/nv8211.hpp)
            t.push_back({"STRATA_GRAPH_PRIO", "1"});
            t.push_back({"STRATA_LFUSE_PAIR", "0"});
            // Unlock batch mixer overlap (GDN/QSA side streams), multi-slot QSA stream opt, and contiguous slot runs.
            t.push_back({"STRATA_BATCH_SIDE_MIXER", "1"});
            t.push_back({"STRATA_BATCH_QSA_STREAM_OPT", "1"});
            t.push_back({"STRATA_BATCH_SLOT_RUNS", "1"});
        }
        if (strata::core::q4_opt_enabled() && q4_arch_enabled()) {
            t.push_back({"STRATA_Q4_D_PDL", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        // CUDA 13.0+ bit-exact windowed PLE post-ops + history snapshot on verify layer 1 (STRATA_DF_PLE=0 turns it off).
        if (strata::df_ple_default(cudart_version, is_hip_build(), major, minor) && nv8211_main_card_flag() != 0) {
            t.push_back({"STRATA_DF_PLE", "1"});
        }
        // 0.2.17 (owner yes 11-19), a card of 16 GiB or less: the PCIe share also fills the expert cache (not bit-exact: CPU and GPU round differently; the tier is not deterministic).
        // BW-9 (2x RTX 5060 Ti 16 GB, UD-Q4_K_XL, DFlash2 spec 6, tail skip OFF, product flags, 3 paired rounds; phaseA-tests/bw/RESULTS-BW-F.md): decode +4 to +43% by kind (medians 1.087 to 1.325, 3 of 3 rounds up),
        // expert cache hit rate 54.4 -> 62.0%, forced-token KL against the FP16 prompt path 0.948 [0.830, 1.063] of the default's (PASS), prompts level except json 169 at +3 to +5%.  Applies to a one-card run only
        // (the engine turns it off, with a line, for a layer split, helper cards, --batch and the other cases of the DETAILS.md row).  STRATA_ADAPT_FETCH=0 is the way back.
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    } else if (mj == 7 && (mn == 0 || mn == 2)) {
        // Volta (Tesla V100 / Titan V / Quadro GV100, sm_70): 21 validated bit-exact switches measured on locked-clock
        // dual V100-SXM2-16GB (200 W / 1020 MHz and 300 W / 1530 MHz SM / 877 MHz MEM; identical sha and needle checks).
        // STRATA_SM70_PERF=0 and STRATA_DEFAULTS=026 leave the table out.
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
        };
    } else if (mj == 6 && mn == 0) {
        if (off("STRATA_SM60_PERF")) return t;
        t = {
            // 148-nv, Tesla P100 (IQ3_XXS, default flags, 8 pairs): the stack +17.8% (8/8), identity gate IDENTICAL.
            {"STRATA_ADAPT_NOWAIT", "1"},        // -10 points when removed (with ADAPT_LAG)
            {"STRATA_ADAPT_LAG", "2"},
            {"STRATA_SIDE_MIXER", "2"},          // -1.8
            {"STRATA_FUSE_WAIT", "2"},           // -1.6
            {"STRATA_B6_MMVQ_ROWS", "1"},        // -1.3
            {"STRATA_FUSE_DECODE", "1"},         // -1.3
            {"STRATA_GR_UP75", "1"},             // -1.2
        };
    } else if (mj == 12 && mn == 1) {
        // GB10 (NVIDIA DGX Spark, 48 SMs, unified memory): only what was measured on that part goes in.  New in 0.2.7.1, so
        // STRATA_DEFAULTS=026 (the master switch of everything since 0.2.6) leaves the table out, like STRATA_SM121_PERF=0.
        if (off("STRATA_SM121_PERF") || defaults026) return t;
        t = {
            // the fused IQ prompt kernels.  IQ3_S, 64K context, fresh 4K/16K/32K prompts at T=0, 3 paired rounds against
            // the same tree without it: prompt 1.139 / 1.149 / 1.121, decode unchanged; 5 of 5 greedy answers byte-
            // identical with it on and off (docs/DGX_SPARK_LINUX.md; HANDOVER §6.2).  It rounds differently from MMQ,
            // so it is a default with an off switch, like the sm_86 table.
            {"STRATA_PF_FUSED", "1"},
            // the same fused prompt kernels for the K-quant experts of Unsloth's UD-Q4_K_XL files (Q4_K / Q5_K gate/up, Q5_1 / Q8_0 down) instead of llama.cpp's MMQ.
            // UD-Q4_K_XL (Flash-Next), expert cache budget 12000 (15,283 of 24,576 experts resident, so the box keeps over 16 GiB of its 121 GiB free), two starts a pair,
            // against the FP16 prompt path's text, 48 real-text prompts (24 at 2,048 and 24 at 4,096 tokens, 256 forced tokens each, 12,288 positions): forced-token
            // KL kq / MMQ 0.895 [0.808, 0.989] (0.864 [0.756, 0.976] at 2K, 0.928 [0.791, 1.088] at 4K), top-1 against the FP16 path's 96.31% / 95.74%, the same
            // text twice byte for byte on both sides (repeat floor 0); prompt speed kq / MMQ, 10 interleaved pairs, median of the per-round ratios 1.10 / 1.26 / 1.18 / 1.53 at 2K / 4K / 8K / 20K (faster in 7 / 8 / 8 / 9 of 10; the rounds scatter 0.5 to 2.0)
            // (phaseA-tests/par/RESULTS-SPARK-KQ.md).  STRATA_PF_FUSED_KQ=0 is the way back (a switch you set is kept); it is off with the rest of the table by STRATA_SM121_PERF=0.
            {"STRATA_PF_FUSED_KQ", "1"},
            // the hyper-connection read's fused up projection + mix (gr_upmix).  Measured on IQ3_S against the unfused read:
            // decode 1.054x [1.007, 1.089], prompt unchanged, and 24 of 24 greedy answers byte-identical (the parity test
            // src/prefill/gr_upmix_parity.cu covers it upstream).  The HC read is ~13% of a decode round here, which is
            // why a fusion on it moves the number at all.
            {"STRATA_HC_UPMIX", "1"},
            // Run the mixer's input-only QSA/GDN work on graph branches.  With the grouped experts' mode 8 selected,
            // fixed-work IQ3_S decode measured +6.68% paired median and +6.67% geometric mean over 8 balanced pairs
            // (AB +11.60%, BA +6.68%, identical 512-token output and verifier work).  The branch changes no arithmetic.
            {"STRATA_SIDE_MIXER", "2"},
            // the cost-aware MTP window: pick the verify window from what a draft costs against what it has been paying.
            // Measured on IQ3_S: decode 1.047x [1.019, 1.079], prompt unchanged, 24 of 24 greedy answers byte-identical.
            // It only changes which drafts are attempted, and every draft is verified, so the answers cannot drift.
            {"STRATA_SPEC_COST", "1"},
            // 0.2.19 sm_121 (DGX Spark GB10 Blackwell): bit-exact pipeline/PLE/quant fusions + native sm_121a mxf4nvf4
            // NVFP4 prefill (STRATA_SM121_PERF=0 or per-switch =0 turns off).
            {"STRATA_DEQUANT_SIDE", "1"},
            {"STRATA_QFUSE", "1"},
            {"STRATA_LFUSE", "1"},
            {"STRATA_PLE_COMPACT", "1"},
            {"STRATA_PLE_COPY_STREAM", "1"},
            {"STRATA_PREFILL_NVFP4", "w4a4"},
        };
#ifdef STRATA_Q4_OPT
        if (strata::core::q4_opt_enabled() && q4_arch_enabled()) {
            t.push_back({"STRATA_Q4_D_PDL", "1"});
            t.push_back({"STRATA_SMALL_UNR", "3"});
        }
#endif
        // a 12.1 part reports its unified memory, far above 16 GiB, so ADAPT_FETCH stays off and on-device verify hit planning turns on
        if (adapt_fetch_default_card(major, minor, main_vram_bytes)) t.push_back({"STRATA_ADAPT_FETCH", "2"});
        else if (main_vram_bytes > kAdaptFetchMaxVramBytes) t.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
    }
    return t;
}

std::vector<std::string> apply_nv_defaults(int major, int minor, uint64_t main_vram_bytes, int cudart_version) {
    const int cc = strata::cc_of(major, minor);
    const int mj = cc / 10, mn = cc % 10;
    std::vector<std::string> set;
    bool fetch_set = false, split_set = false;
    for (const auto& kv : nv_default_env(major, minor, strata::qwen_defaults_026(), main_vram_bytes, cudart_version)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;   // the user's setting wins, whatever it is
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
        if (kv.first == "STRATA_ADAPT_FETCH") fetch_set = true;
        if (kv.first == "STRATA_GDN_SPLIT") split_set = true;
    }
    adapt_fetch_default_flag() = fetch_set;
    gdn_split_default_flag() = split_set;
    if (!set.empty()) {
        const bool sm80 = mj == 8 && mn == 0;
        const bool sm86 = mj == 8 && mn == 6;
        const bool sm89 = mj == 8 && mn == 9;
        const bool sm90 = mj == 9 && mn == 0;
        const bool sm100 = mj == 10 && (mn == 0 || mn == 3);
        const bool sm121 = mj == 12 && mn == 1;
        // sm_86 / sm_89 / sm_70 / sm_60: bit-exact switches.  sm_121 / sm_100: the fused prompt path and the FP4-activation NVFP4 prompt round differently from the
        // paths they replace (24 of 24 greedy answers were identical on the Spark; no KL run), so the line does not say "exact".
        const bool sm120 = mj == 12 && mn == 0;
        const bool sm70 = mj == 7 && (mn == 0 || mn == 2);
        const char* arch_label = sm80 ? "sm_80 (Ampere)" : sm86 ? "sm_86 (Ampere)" : sm89 ? "sm_89 (Ada)" : sm90 ? "sm_90 (Hopper)"
                               : sm100 ? "sm_100 (Blackwell)" : sm121 ? "sm_121 (GB10)" : sm120 ? "sm_120 (Blackwell)" : sm70 ? "sm_70 (Volta)" : "sm_60 (Pascal)";
        const char* perf_env   = sm80 ? "STRATA_SM80_PERF" : sm86 ? "STRATA_SM86_PERF" : sm89 ? "STRATA_SM89_PERF" : sm90 ? "STRATA_SM90_PERF"
                               : sm100 ? "STRATA_SM100_PERF" : sm121 ? "STRATA_SM121_PERF" : sm120 ? "STRATA_SM120_PERF" : sm70 ? "STRATA_SM70_PERF" : "STRATA_SM60_PERF";
        const bool has_026     = sm80 || sm89 || sm90 || sm100 || sm121 || sm120 || sm70;
        // ADAPT_FETCH (a card of 16 GiB or less) is not bit-exact either: the line then says so and names its own way back
        std::fprintf(stderr, "strata: %s: %zu %sspeed switches on by default (%s=0 turns them off%s; a switch you set is kept%s): ",
                     arch_label, set.size(), sm100 || sm121 || fetch_set ? "" : "exact ",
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


std::vector<std::pair<std::string, std::string>> nv_mixed_default_env(
    const std::vector<std::pair<int, int>>& ccs, bool defaults026, uint64_t total_vram_bytes) {
    std::vector<std::pair<std::string, std::string>> out;
    if (ccs.empty() || defaults026) return out;
    // Start from the first card's table (vram=0 so single-card fetch/hits rules are decided from aggregate VRAM below)
    auto base = nv_default_env(ccs[0].first, ccs[0].second, false, 0);
    if (base.empty()) return out;
    bool all_ampere_plus = true;
    for (const auto& cc : ccs) {
        if (strata::cc_of(cc.first, cc.second) < 80) all_ampere_plus = false;
    }
    for (size_t i = 1; i < ccs.size(); ++i) {
        const auto other = nv_default_env(ccs[i].first, ccs[i].second, false, 0);
        std::vector<std::pair<std::string, std::string>> next;
        for (const auto& kv : base) {
            // Exclude switches that diverge across architectures (sm_86 #6583 QFUSE, sm_120-only NVFP4)
            // and CPU-share overrides that bottleneck low-core CPUs (e.g. 6C Ryzen 5 4500) during prefill.
            if (kv.first == "STRATA_QFUSE" || kv.first == "STRATA_PREFILL_NVFP4" ||
                kv.first == "STRATA_PREFILL_CPU_SHARE_NT") continue;
            for (const auto& okv : other) {
                if (okv.first == kv.first && okv.second == kv.second) {
                    next.push_back(kv);
                    break;
                }
            }
        }
        base.swap(next);
    }
    out.swap(base);
    auto has_key = [&](const char* k) {
        for (const auto& kv : out) if (kv.first == k) return true;
        return false;
    };
    if (all_ampere_plus && !out.empty()) {
        if (!has_key("STRATA_ADAPT_LAG")) out.push_back({"STRATA_ADAPT_LAG", "2"});
        // STRATA_PHOTON_KV is on by default (owner decision 2026-12-19); =0 turns it off (8 kernels/layer can regress short/medium-ctx decode & prefill).
        // STRATA_VERIFY_DEVICE_HITS=1 keeps expert hit dispatch on-device (zero host round-trips).
        // Enable automatically on mixed-arch Ampere+/Blackwell rigs with >= 24 GiB aggregate VRAM
        // (e.g., RTX 5060 Ti 16GB + RTX 3080 10GB = 25.9 GiB) where Q4 Lite 100% VRAM layer-split
        // residency eliminates partial-VRAM PCIe streaming.
        constexpr uint64_t kMixedDeviceHitsMinVram = 24ull * 1024ull * 1024ull * 1024ull;
        bool all_device_hits_ok = true;
        for (const auto& cc : ccs) {
            if (strata::kernels::sm86_compat::classify_blackwell_compat(
                    cc.first, cc.second, strata::kernels::sm86_compat::BlackwellFeature::VerifyDeviceHits) !=
                strata::kernels::sm86_compat::CompatPath::NativeBlackwell) {
                all_device_hits_ok = false;
            }
        }
        if (all_device_hits_ok && total_vram_bytes >= kMixedDeviceHitsMinVram && !has_key("STRATA_VERIFY_DEVICE_HITS")) {
            out.push_back({"STRATA_VERIFY_DEVICE_HITS", "1"});
        }
    }
    return out;
}

std::vector<std::string> apply_nv_mixed_defaults(
    const std::vector<std::pair<int, int>>& ccs, uint64_t total_vram_bytes) {
    std::vector<std::string> set;
    for (const auto& kv : nv_mixed_default_env(ccs, strata::qwen_defaults_026(), total_vram_bytes)) {
        if (std::getenv(kv.first.c_str()) != nullptr) continue;
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
#endif
        set.push_back(kv.first);
    }
    if (!set.empty()) {
        std::fprintf(stderr, "strata: mixed-arch CUDA (%zu GPUs, %.1f GiB total): applied %zu shared bit-exact defaults\n",
                     ccs.size(), (double) total_vram_bytes / (1024.0 * 1024.0 * 1024.0), set.size());
    }
    return set;
}

}  // namespace strata::core
