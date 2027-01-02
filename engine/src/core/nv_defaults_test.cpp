// src/core/nv_defaults_test.cpp - the NVIDIA per-architecture default tables (no GPU needed): the sm_121 (GB10, DGX Spark) table, its
// two off switches, and that no other card's table changed.
#include "strata/core/emulate.hpp"
#include "strata/core/lookup_default.hpp"
#include "strata/core/nv_arch_class.hpp"
#include "strata/core/nv_chunk.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static const std::string* find(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return &kv.second;
    return nullptr;
}

int main() {
    using namespace strata::core;
    unset("STRATA_SM121_PERF");
    unset("STRATA_SM100_PERF");
    unset("STRATA_SM90_PERF");
    unset("STRATA_SM89_PERF");
    unset("STRATA_SM86_PERF");
    unset("STRATA_SM80_PERF");
    unset("STRATA_SM70_PERF");
    unset("STRATA_SM75_PERF");
    unset("STRATA_SM60_PERF");
    unset("STRATA_SM61_PERF");
    unset("STRATA_EMULATE_CC");
    unset("STRATA_Q4_OPT");
    // Unified 12-class NVIDIA ArchClass separation checks
    CHECK(classify_nv_arch(12, 0, 188) == NvArchClass::BwBig);
    CHECK(classify_nv_arch(12, 0, 170) == NvArchClass::BwBig);
    CHECK(classify_nv_arch(12, 0, 84)  == NvArchClass::BwSmall);
    CHECK(classify_nv_arch(12, 0, 110) == NvArchClass::BwSmall);
    CHECK(classify_nv_arch(12, 1, 48)  == NvArchClass::Gb10);
    CHECK(classify_nv_arch(10, 0, 148) == NvArchClass::BwDc);
    CHECK(classify_nv_arch(9, 0, 132)  == NvArchClass::Hopper);
    CHECK(classify_nv_arch(8, 9, 128)  == NvArchClass::Ada);
    CHECK(classify_nv_arch(8, 0, 108)  == NvArchClass::AmpereDc);
    CHECK(classify_nv_arch(8, 6, 82)   == NvArchClass::Ampere);
    CHECK(classify_nv_arch(7, 5, 68)   == NvArchClass::Turing);
    CHECK(classify_nv_arch(7, 0, 80)   == NvArchClass::Volta);
    CHECK(classify_nv_arch(6, 0, 56)   == NvArchClass::PascalGp100);
    CHECK(classify_nv_arch(6, 1, 30)   == NvArchClass::PascalGp102);

    const bool q4 = strata::core::q4_opt_enabled();
    const size_t q4n = q4 ? 2 : 0;
#ifdef STRATA_Q4_LITE
    const size_t q4n_nodpdl = q4 ? 1 : 0;
#ifdef STRATA_Q4_OPT
    const size_t kSm120Base = 24 + (q4 ? 6 : 0);
#else
    const size_t kSm120Base = 24;
#endif
#else
    const size_t q4n_nodpdl = q4n;
#ifdef STRATA_Q4_OPT
    const size_t kSm120Base = 24 + (q4 ? 7 : 0);
#else
    const size_t kSm120Base = 24;
#endif
#endif
    // GB10 (12.1): unified 0.2.45 U5/R5 defaults (strictly separate from BW_BIG/BW_SMALL)
    {
        const auto t = nv_default_env(12, 1, false);
        CHECK(t.size() == 19 + q4n_nodpdl);
        CHECK(find(t, "STRATA_PF_FUSED") && *find(t, "STRATA_PF_FUSED") == "1");
        CHECK(find(t, "STRATA_PF_FUSED_KQ") && *find(t, "STRATA_PF_FUSED_KQ") == "1");
        CHECK(find(t, "STRATA_PF_FUSED_KQD") && *find(t, "STRATA_PF_FUSED_KQD") == "1");
        CHECK(find(t, "STRATA_I8_TM") && *find(t, "STRATA_I8_TM") == "3");
        CHECK(!find(t, "STRATA_EXPERT_I8_KQUANTS"));   // Blackwell FP16 TC beats dp4a at 16K; opt-in only
        CHECK(!find(t, "STRATA_PF_GEMM_W8A8"));        // R2 KL gate: opt-in only on GB10
        CHECK(find(t, "STRATA_PREFILL_NVFP4") && *find(t, "STRATA_PREFILL_NVFP4") == "w4a4");
        CHECK(find(t, "STRATA_HC_UPMIX") && *find(t, "STRATA_HC_UPMIX") == "1");
        CHECK(find(t, "STRATA_SIDE_MIXER") && *find(t, "STRATA_SIDE_MIXER") == "2");
        CHECK(find(t, "STRATA_SPEC_COST") && *find(t, "STRATA_SPEC_COST") == "1");
        CHECK(find(t, "STRATA_DEQUANT_SIDE") && *find(t, "STRATA_DEQUANT_SIDE") == "1");
        CHECK(find(t, "STRATA_QFUSE") && *find(t, "STRATA_QFUSE") == "1");
        CHECK(find(t, "STRATA_LFUSE") && *find(t, "STRATA_LFUSE") == "1");
        CHECK(find(t, "STRATA_PLE_COMPACT") && *find(t, "STRATA_PLE_COMPACT") == "1");
        CHECK(find(t, "STRATA_PLE_COPY_STREAM") && *find(t, "STRATA_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "STRATA_HC_BF16TC") && *find(t, "STRATA_HC_BF16TC") == "1");
        CHECK(find(t, "STRATA_Q6_PACKED") && *find(t, "STRATA_Q6_PACKED") == "1");
        CHECK(!find(t, "STRATA_HC_Q8"));
        // Strict GB10 vs BW_BIG/BW_SMALL separation: Spark keeps MXFP8/KQP_CUDA off while BW_BIG/BW_SMALL keep I8_TM off.
        CHECK(!find(t, "STRATA_PF_MXFP8") && !find(t, "STRATA_KQP_CUDA"));
        const auto t128 = nv_default_env(12, 1, false, 128ull << 30, 13000, true, 48);
        CHECK(find(t128, "STRATA_VERIFY_DEVICE_HITS") && *find(t128, "STRATA_VERIFY_DEVICE_HITS") == "1");
        CHECK(find(t128, "STRATA_I8_TM") && *find(t128, "STRATA_I8_TM") == "3");
        CHECK(find(t128, "STRATA_PF_FUSED_KQD") && *find(t128, "STRATA_PF_FUSED_KQD") == "1");
        CHECK(!find(t128, "STRATA_EXPERT_I8_KQUANTS") && !find(t128, "STRATA_PF_GEMM_W8A8"));
        CHECK(!find(t128, "STRATA_ADAPT_FETCH"));
    }
    CHECK(nv_default_env(12, 1, true).empty());
    put("STRATA_SM121_PERF", "0");
    CHECK(nv_default_env(12, 1, false).empty());
    put("STRATA_SM121_PERF", "1");
    CHECK(nv_default_env(12, 1, false).size() == 19 + q4n_nodpdl);
    unset("STRATA_SM121_PERF");
    // STRATA_PREFILL_NVFP4 resolution in builds without MMQ: w4a4 routes to fp4_tc where available and degrades to w4a8 (never FP16 cuBLAS) elsewhere
    {
        using strata::prefill::Nvfp4PrefillPath;
        using strata::prefill::nvfp4_fused_covers;
        using strata::prefill::resolve_nvfp4_prefill_path;
        bool deg = true;
        CHECK(resolve_nvfp4_prefill_path(nullptr, false, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("", true, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a8", true, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", true, false, &deg) == Nvfp4PrefillPath::FusedW4A4 && !deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", false, false, &deg) == Nvfp4PrefillPath::FusedW4A8 && deg);
        CHECK(resolve_nvfp4_prefill_path("w4a4", false, true, &deg) == Nvfp4PrefillPath::LegacyMmqOrF16 && !deg);
        CHECK(resolve_nvfp4_prefill_path("fp16", true, false, &deg) == Nvfp4PrefillPath::LegacyMmqOrF16 && !deg);
        CHECK(nvfp4_fused_covers("w4a4", true, false));
        CHECK(nvfp4_fused_covers("w4a4", false, false));
        CHECK(!nvfp4_fused_covers("fp16", true, false));
    }
    // sm_120 (RTX 50 / PRO Blackwell): BW-13/BW-G (minus opt-in L2_PF per #6431) + 0.2.19 exact overlap/PLE/quant fusions, fused K-quant prefill, wide CPU share, native mxf4nvf4; STRATA_DEFAULTS=026 and STRATA_SM120_PERF=0 leave it out
    {
        unset("STRATA_SM120_PERF");
        const auto t = nv_default_env(12, 0, false);
        CHECK(t.size() == kSm120Base && find(t, "STRATA_HC_UPMIX") && *find(t, "STRATA_HC_UPMIX") == "1");
        CHECK(!find(t, "STRATA_L2_PF"));                                                   // #6431: opt-in on sm_120
        CHECK(find(t, "STRATA_Q80_ROWS1") && *find(t, "STRATA_Q80_ROWS1") == "1");
        CHECK(find(t, "STRATA_EXP_MODE") && *find(t, "STRATA_EXP_MODE") == "8");
        CHECK(find(t, "STRATA_SIDE_MIXER") && *find(t, "STRATA_SIDE_MIXER") == "2");
        CHECK(find(t, "STRATA_DEQUANT_SIDE") && *find(t, "STRATA_DEQUANT_SIDE") == "1");
        CHECK(find(t, "STRATA_QFUSE") && *find(t, "STRATA_QFUSE") == "1");
        CHECK(find(t, "STRATA_LFUSE") && *find(t, "STRATA_LFUSE") == "1");
        CHECK(find(t, "STRATA_PLE_COMPACT") && *find(t, "STRATA_PLE_COMPACT") == "1");
        CHECK(find(t, "STRATA_PLE_COPY_STREAM") && *find(t, "STRATA_PLE_COPY_STREAM") == "1");
        CHECK(find(t, "STRATA_PF_FUSED_KQ") && *find(t, "STRATA_PF_FUSED_KQ") == "1");
        CHECK(!find(t, "STRATA_HC_Q8"));
        CHECK(find(t, "STRATA_HC_Q8_FAST") && *find(t, "STRATA_HC_Q8_FAST") == "2");
        CHECK(find(t, "STRATA_MMVQ_WIDE_EXACT") && *find(t, "STRATA_MMVQ_WIDE_EXACT") == "1");
        CHECK(find(t, "STRATA_SPEC_COST") && *find(t, "STRATA_SPEC_COST") == "1");
        CHECK(find(t, "STRATA_MTP_2TIER_VOCAB") && *find(t, "STRATA_MTP_2TIER_VOCAB") == "1");
        CHECK(find(t, "STRATA_PREFILL_CPU_SHARE_NT") && *find(t, "STRATA_PREFILL_CPU_SHARE_NT") == "32");
        CHECK(find(t, "STRATA_PREFILL_NVFP4") && *find(t, "STRATA_PREFILL_NVFP4") == "w4a4");
        CHECK(!find(t, "STRATA_VERIFY_DEVICE_HITS") && !find(t, "STRATA_ADAPT_FETCH"));
        // <= 16 GiB gets ADAPT_FETCH=2; > 16 GiB (RTX 5090 32 GB / RTX PRO 5000) gets VERIFY_DEVICE_HITS=1 + big extras
        const auto t16 = nv_default_env(12, 0, false, 16ull << 30);
        CHECK(find(t16, "STRATA_ADAPT_FETCH") && *find(t16, "STRATA_ADAPT_FETCH") == "2");
        CHECK(!find(t16, "STRATA_VERIFY_DEVICE_HITS"));
        const auto t32 = nv_default_env(12, 0, false, 32ull << 30);
        CHECK(find(t32, "STRATA_VERIFY_DEVICE_HITS") && *find(t32, "STRATA_VERIFY_DEVICE_HITS") == "1");
        CHECK(!find(t32, "STRATA_ADAPT_FETCH"));
#ifdef STRATA_Q4_OPT
        CHECK(find(t32, "STRATA_GRAPH_PRIO") && *find(t32, "STRATA_GRAPH_PRIO") == "1");
        CHECK(find(t32, "STRATA_LFUSE_PAIR") && *find(t32, "STRATA_LFUSE_PAIR") == "0");
        CHECK(find(t32, "STRATA_BATCH_SIDE_MIXER") && *find(t32, "STRATA_BATCH_SIDE_MIXER") == "1");
        CHECK(find(t32, "STRATA_BATCH_QSA_STREAM_OPT") && *find(t32, "STRATA_BATCH_QSA_STREAM_OPT") == "1");
        CHECK(find(t32, "STRATA_BATCH_SLOT_RUNS") && *find(t32, "STRATA_BATCH_SLOT_RUNS") == "1");
#else
        CHECK(!find(t32, "STRATA_GRAPH_PRIO") && !find(t32, "STRATA_LFUSE_PAIR"));
        CHECK(!find(t32, "STRATA_BATCH_SIDE_MIXER") && !find(t32, "STRATA_BATCH_QSA_STREAM_OPT") && !find(t32, "STRATA_BATCH_SLOT_RUNS"));
#endif
        CHECK(nv_default_env(12, 0, true).empty());
        put("STRATA_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false).empty());
        put("STRATA_SM120_PERF", "1");
        CHECK(nv_default_env(12, 0, false).size() == kSm120Base);
        // BW_BIG vs BW_SMALL separation: RTX 5080 (84 SMs) gets R3 BW_SMALL winners (PF_R16 + FUSE_COMBINE_WRITE + FUSE_INJECT)
        // without BW_BIG-only MXFP8/PDL/OWN_CHUNK entries.
        const auto t_small = nv_default_env(12, 0, false, 16ull << 30, 13000, true, 84);
        CHECK(find(t_small, "STRATA_PF_R16") && *find(t_small, "STRATA_PF_R16") == "1");
        CHECK(find(t_small, "STRATA_PF_FUSE_COMBINE_WRITE") && *find(t_small, "STRATA_PF_FUSE_COMBINE_WRITE") == "1");
        CHECK(find(t_small, "STRATA_PF_FUSE_INJECT") && *find(t_small, "STRATA_PF_FUSE_INJECT") == "1");
        CHECK(!find(t_small, "STRATA_PF_MXFP8") && !find(t_small, "STRATA_PF_MXFP8_MOE") && !find(t_small, "STRATA_DF_PDL") &&
              !find(t_small, "STRATA_HC_BF16TC_PDL") && !find(t_small, "STRATA_HC_BF16TC_SM120") && !find(t_small, "STRATA_PF_GDN_PIPE"));
#if defined(_WIN32)
        CHECK(find(t_small, "STRATA_GDN_TC") && *find(t_small, "STRATA_GDN_TC") == "1");
        CHECK(find(t_small, "STRATA_GDN_CONVL2") && *find(t_small, "STRATA_GDN_CONVL2") == "2");
        const auto t_small48 = nv_default_env(12, 0, false, 12ull << 30, 13000, true, 48);
        CHECK(!find(t_small48, "STRATA_GDN_TC") && !find(t_small48, "STRATA_GDN_CONVL2"));
#endif
        CHECK(find(t32, "STRATA_HC_BF16TC_PDL") && *find(t32, "STRATA_HC_BF16TC_PDL") == "1");
#ifdef STRATA_Q4_LITE
        CHECK(find(t32, "STRATA_HC_BF16TC_NG4") && *find(t32, "STRATA_HC_BF16TC_NG4") == "1");
        CHECK(find(t32, "STRATA_HC_BF16TC_SM120") && *find(t32, "STRATA_HC_BF16TC_SM120") == "1");
        CHECK(!find(t32, "STRATA_PF_GDN_PIPE") && !find(t32, "STRATA_Q4_D_PDL"));
        CHECK(find(t32, "STRATA_PF_PRUNE_L39") && *find(t32, "STRATA_PF_PRUNE_L39") == "1");
#else
        CHECK(find(t32, "STRATA_HC_BF16TC_NG") && *find(t32, "STRATA_HC_BF16TC_NG") == "4");
        CHECK(find(t32, "STRATA_HC_BF16TC_SM120") && *find(t32, "STRATA_HC_BF16TC_SM120") == "1");
        CHECK(find(t32, "STRATA_PF_GDN_PIPE") && *find(t32, "STRATA_PF_GDN_PIPE") == "1");
        CHECK(find(t32, "STRATA_PF_PRUNE_39") && *find(t32, "STRATA_PF_PRUNE_39") == "1");
#endif
        CHECK(!find(t_small, "STRATA_PF_OWN_CHUNK") && !find(t_small, "STRATA_PF_GDN_DOUBLE_STAGE"));
        const auto t_big_12 = nv_default_env(12, 0, false, 32ull << 30, 12080, true, 170);
        CHECK(find(t_big_12, "STRATA_PF_OWN_CHUNK") && *find(t_big_12, "STRATA_PF_OWN_CHUNK") == "8192");
        CHECK(!find(t_big_12, "STRATA_PF_GDN_DOUBLE_STAGE"));
        const auto t_big = nv_default_env(12, 0, false, 32ull << 30, 13000, true, 170);
        CHECK(find(t_big, "STRATA_PF_MXFP8") && *find(t_big, "STRATA_PF_MXFP8") == "1");
        CHECK(find(t_big, "STRATA_PF_FUSE_COMBINE_WRITE") && *find(t_big, "STRATA_PF_FUSE_COMBINE_WRITE") == "1");
        CHECK(find(t_big, "STRATA_DF_PDL") && *find(t_big, "STRATA_DF_PDL") == "1");
        CHECK(find(t_big, "STRATA_PF_OWN_CHUNK") && *find(t_big, "STRATA_PF_OWN_CHUNK") == "8192");
        CHECK(find(t_big, "STRATA_PF_GDN_DOUBLE_STAGE") && *find(t_big, "STRATA_PF_GDN_DOUBLE_STAGE") == "1");
        unset("STRATA_SM120_PERF");
    }
    // sm_89 (RTX 40 / Ada Lovelace)
    {
        unset("STRATA_SM89_PERF");
        const auto t = nv_default_env(8, 9, false);
#ifdef STRATA_Q4_LITE
        const size_t ada_base = 33;   // 28 (T17 / #12457: W8A8 opt-in on q4_lite Ada) + 5 unconditional v0.2.48 Ada speed switches
        CHECK(!find(t, "STRATA_PF_GEMM_W8A8"));
        CHECK(find(t, "STRATA_DF2_SM89_GEMM") && *find(t, "STRATA_DF2_SM89_GEMM") == "1");
        CHECK(find(t, "STRATA_PF_FUSED_TILE") && *find(t, "STRATA_PF_FUSED_TILE") == "32");
        CHECK(find(t, "STRATA_PLE_BATCH_FUSED") && *find(t, "STRATA_PLE_BATCH_FUSED") == "1");
        CHECK(find(t, "STRATA_IQ4NL_GATHER_VECTOR") && *find(t, "STRATA_IQ4NL_GATHER_VECTOR") == "1");
        CHECK(find(t, "STRATA_GDN_AB_KBURST") && *find(t, "STRATA_GDN_AB_KBURST") == "1");
#else
        const size_t ada_base = 29;
        CHECK(find(t, "STRATA_PF_GEMM_W8A8") && *find(t, "STRATA_PF_GEMM_W8A8") == "1");
#endif
        CHECK(t.size() == ada_base + q4n && find(t, "STRATA_HC_UPMIX") && *find(t, "STRATA_HC_UPMIX") == "1");
        CHECK(find(t, "STRATA_ADAPT_LAG") && *find(t, "STRATA_ADAPT_LAG") == "2");
        CHECK(find(t, "STRATA_ATTN_DAILY") && *find(t, "STRATA_ATTN_DAILY") == "1");
        CHECK(find(t, "STRATA_PREFILL_CPU_SHARE_MAX") && *find(t, "STRATA_PREFILL_CPU_SHARE_MAX") == "6144");
        CHECK(find(t, "STRATA_PF_FUSED_KQ") && *find(t, "STRATA_PF_FUSED_KQ") == "1");
        CHECK(find(t, "STRATA_AD102_QSA") && *find(t, "STRATA_AD102_QSA") == "1");
        CHECK(find(t, "STRATA_KQP_CUDA") && *find(t, "STRATA_KQP_CUDA") == "1");
        CHECK(find(t, "STRATA_SPEC_COST") && *find(t, "STRATA_SPEC_COST") == "1");
        CHECK(find(t, "STRATA_MTP_2TIER_VOCAB") && *find(t, "STRATA_MTP_2TIER_VOCAB") == "1");
        CHECK(!find(t, "STRATA_L2_PF"));
        CHECK(!find(t, "STRATA_HC_Q8"));
        CHECK(!find(t, "STRATA_VERIFY_DEVICE_HITS"));
        const auto t12 = nv_default_env(8, 9, false, 12ull << 30);
        CHECK(t12.size() == ada_base + 1 + q4n && find(t12, "STRATA_ADAPT_FETCH") && *find(t12, "STRATA_ADAPT_FETCH") == "2");
        CHECK(!find(t12, "STRATA_VERIFY_DEVICE_HITS") && !find(t12, "STRATA_VHEAD_BITPLANE"));
        const auto t24 = nv_default_env(8, 9, false, 24ull << 30);
#ifdef STRATA_Q4_LITE
        CHECK(t24.size() == ada_base + 3 + q4n && find(t24, "STRATA_VERIFY_DEVICE_HITS") && find(t24, "STRATA_VHEAD_BITPLANE") &&
              find(t24, "STRATA_DF2_TREE16_CAL") && *find(t24, "STRATA_DF2_TREE16_CAL") == "1");
        CHECK(!find(t12, "STRATA_DF2_TREE16_CAL"));
#else
        CHECK(t24.size() == ada_base + 2 + q4n && find(t24, "STRATA_VERIFY_DEVICE_HITS") && find(t24, "STRATA_VHEAD_BITPLANE"));
#endif
        CHECK(!find(t24, "STRATA_ADAPT_FETCH"));
        CHECK(nv_default_env(8, 9, true).empty());
        put("STRATA_SM89_PERF", "0");
        CHECK(nv_default_env(8, 9, false).empty());
        unset("STRATA_SM89_PERF");
    }
    // sm_70 (Volta): 21 validated bit-exact switches + DQ_FAST + HMMA_GROUPED
    {
        unset("STRATA_SM70_PERF");
        const auto t = nv_default_env(7, 0, false);
        CHECK(t.size() == 23);
        CHECK(find(t, "STRATA_ADAPT_OVERLAP") && *find(t, "STRATA_ADAPT_OVERLAP") == "1");
        CHECK(find(t, "STRATA_SM70_TABLE") && *find(t, "STRATA_SM70_TABLE") == "1");
        CHECK(find(t, "STRATA_SELECT_LONG") && *find(t, "STRATA_SELECT_LONG") == "1");
        CHECK(find(t, "STRATA_HMMA_GROUPED") && *find(t, "STRATA_HMMA_GROUPED") == "1");
        CHECK(!find(t, "STRATA_EXPERT_I8_KQUANTS"));
        CHECK(nv_default_env(7, 0, true).empty());
        put("STRATA_SM70_PERF", "0");
        CHECK(nv_default_env(7, 0, false).empty());
        put("STRATA_SM70_PERF", "1");
        CHECK(nv_default_env(7, 0, false).size() == 23);
        unset("STRATA_SM70_PERF");
    }
    // #6747: every architecture's default table against the window limits of the build.  STRATA_GDN_SPLIT=1 (the sm_70 table) holds
    // kVerifyMaxT rows and has no batched commit; the 8-row build's default lookup window is 12.  The pair ended the V100 engine on the first
    // request ("gdn_step_norm_multi: invalid arguments").  For every raw compute capability, card size, STRATA_DEFAULTS and build width,
    // the settled configuration (table + lookup default + gdn_split_window_fix) must not pair the split with a wider window.
    {
        CHECK(find(nv_default_env(7, 0, false), "STRATA_GDN_SPLIT") != nullptr);       // the case this is about: sm_70 sets it
        unset("STRATA_SM70_PERF"); unset("STRATA_SM75_PERF"); unset("STRATA_SM80_PERF"); unset("STRATA_SM86_PERF"); unset("STRATA_SM89_PERF"); unset("STRATA_SM90_PERF"); unset("STRATA_SM100_PERF"); unset("STRATA_SM120_PERF"); unset("STRATA_SM121_PERF"); unset("STRATA_SM60_PERF");
        const int ccs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {10, 0}, {12, 0}, {12, 1}};
        const uint64_t vrams[] = {0, 8ull << 30, 12ull << 30, 16ull << 30, 24ull << 30, 32ull << 30};
        int cases = 0, splits = 0;
        for (const auto& cc : ccs)
            for (const uint64_t vram : vrams)
                for (const bool d026 : {false, true})
                    for (const int vmax : {8, 12, 16}) {
                        const auto t = nv_default_env(cc[0], cc[1], d026, vram);
                        const std::string* gs = find(t, "STRATA_GDN_SPLIT");
                        LookupDefaultIn ld;
                        ld.narrow_window = vmax == 8, ld.serve = true, ld.suffix_draft = true, ld.spec_at_least_2 = true;
                        const int lookup = default_lookup_max_t(ld);
                        const bool split = gs != nullptr && *gs == "1";
                        const auto fix = gdn_split_window_fix(split, true, lookup, vmax);
                        const bool split_after = split && !fix.drop_default_split;
                        CHECK(!(split_after && fix.lookup_max_t > vmax));
                        CHECK(fix.lookup_max_t == lookup);                           // the table's switch yields to the wide window, not the reverse
                        ++cases;
                        if (split && lookup > vmax) {
                            CHECK(fix.drop_default_split);
                            ++splits;
                        }
                    }
        CHECK(cases == 11 * 6 * 2 * 3);
        CHECK(splits > 0);                                                           // sm_70, 8-row build: the dropped case exists
        // the user's own STRATA_GDN_SPLIT=1 is kept and the window is clamped instead
        const auto u = gdn_split_window_fix(true, false, 12, 8);
        CHECK(!u.drop_default_split && u.lookup_max_t == 8);
        // a window that fits, or no split: nothing changes
        const auto f1 = gdn_split_window_fix(true, true, 8, 8), f2 = gdn_split_window_fix(false, false, 12, 8), f3 = gdn_split_window_fix(true, true, 0, 8);
        CHECK(!f1.drop_default_split && f1.lookup_max_t == 8 && !f2.drop_default_split && f2.lookup_max_t == 12 && !f3.drop_default_split && f3.lookup_max_t == 0);
        // A4: the 16-row build also gets the 12-row default lookup window and keeps the split (12 <= 16)
        {
            LookupDefaultIn ld;
            ld.narrow_window = false, ld.serve = true, ld.suffix_draft = true, ld.spec_at_least_2 = true;
            CHECK(default_lookup_max_t(ld) == 12);
            CHECK(!gdn_split_window_fix(true, true, 12, 16).drop_default_split);
        }
    }
    // nbald/volta-forever remapping: 7.5 -> 7.0 when active, other architectures untouched
    CHECK(strata::cc_of(7, 5, false) == 75);
    CHECK(strata::cc_of(7, 5, true) == 70);
    CHECK(strata::cc_of(7, 0, true) == 70);
    CHECK(strata::cc_of(8, 6, true) == 86);
    CHECK(strata::cc_of(12, 0, true) == 120);
    // sm_80, sm_90, sm_100, and sm_61 are populated by default (R4 EXPERT_I8_KQUANTS=2 on sm_61 only; R5 PF_FUSED_KQD=1 on sm_80/sm_90); STRATA_DEFAULTS=026 and STRATA_SM*_PERF=0 leave them out
    {
        const auto t80 = nv_default_env(8, 0, false), t90 = nv_default_env(9, 0, false), t100 = nv_default_env(10, 0, false), t61 = nv_default_env(6, 1, false);
        CHECK(t80.size() == 22 + q4n && find(t80, "STRATA_HC_UPMIX") && find(t80, "STRATA_PF_FUSED_KQ") &&
              find(t80, "STRATA_PF_FUSED_KQD") && *find(t80, "STRATA_PF_FUSED_KQD") == "1" &&
              !find(t80, "STRATA_EXPERT_I8_KQUANTS"));
        CHECK(t90.size() == 17 + q4n_nodpdl && find(t90, "STRATA_HC_UPMIX") && find(t90, "STRATA_QFUSE") &&
              find(t90, "STRATA_PF_FUSED_KQ") && *find(t90, "STRATA_PF_FUSED_KQ") == "1" &&
              find(t90, "STRATA_PF_FUSED_KQD") && *find(t90, "STRATA_PF_FUSED_KQD") == "1" &&
              !find(t90, "STRATA_EXPERT_I8_KQUANTS"));
        CHECK(t100.size() == 16 + q4n_nodpdl && find(t100, "STRATA_HC_UPMIX") && !find(t100, "STRATA_PREFILL_NVFP4"));
        CHECK(t61.size() == 11 && find(t61, "STRATA_PASCAL_DP4A") && *find(t61, "STRATA_PASCAL_DP4A") == "1" &&
              find(t61, "STRATA_EXPERT_I8_KQUANTS") && *find(t61, "STRATA_EXPERT_I8_KQUANTS") == "2");
        CHECK(!find(nv_default_env(6, 0, false), "STRATA_EXPERT_I8_KQUANTS"));   // P100 lacks dp4a: stays off
#ifdef STRATA_Q4_LITE
        CHECK(!find(t90, "STRATA_Q4_D_PDL") && !find(t100, "STRATA_Q4_D_PDL"));
#else
        CHECK((find(t90, "STRATA_Q4_D_PDL") != nullptr) == q4 && (find(t100, "STRATA_Q4_D_PDL") != nullptr) == q4);
#endif
        CHECK(nv_default_env(8, 0, true).empty() && nv_default_env(9, 0, true).empty() && nv_default_env(10, 0, true).empty() && nv_default_env(6, 1, true).empty());
        put("STRATA_SM80_PERF", "0"); put("STRATA_SM90_PERF", "0"); put("STRATA_SM100_PERF", "0"); put("STRATA_SM61_PERF", "0");
        CHECK(nv_default_env(8, 0, false).empty() && nv_default_env(9, 0, false).empty() && nv_default_env(10, 0, false).empty() && nv_default_env(6, 1, false).empty());
        unset("STRATA_SM80_PERF"); unset("STRATA_SM90_PERF"); unset("STRATA_SM100_PERF"); unset("STRATA_SM61_PERF");
    }
    {
        CHECK(sm75_tensor_core_card("NVIDIA GeForce RTX 2060 SUPER"));
        CHECK(sm75_tensor_core_card("NVIDIA GeForce RTX 2080 Ti"));
        CHECK(sm75_tensor_core_card("NVIDIA TITAN RTX"));
        CHECK(sm75_tensor_core_card("Quadro RTX 6000"));
        CHECK(sm75_tensor_core_card("Tesla T4"));
        CHECK(sm75_tensor_core_card("nvidia geforce rtx 2060"));
        CHECK(!sm75_tensor_core_card("NVIDIA GeForce GTX 1660 Ti"));
        CHECK(!sm75_tensor_core_card("NVIDIA GeForce GTX 1650"));
        CHECK(!sm75_tensor_core_card("NVIDIA GeForce GTX 1630"));
        CHECK(!sm75_tensor_core_card("NVIDIA Quadro T1000"));
        CHECK(!sm75_tensor_core_card("NVIDIA Quadro T2000"));
        CHECK(!sm75_tensor_core_card("NVIDIA T400"));
        CHECK(!sm75_tensor_core_card("NVIDIA T600"));
        CHECK(!sm75_tensor_core_card("NVIDIA T1200 Laptop GPU"));
        CHECK(!sm75_tensor_core_card("NVIDIA GeForce MX450"));
        CHECK(!sm75_tensor_core_card(nullptr));
        CHECK(!sm75_tensor_core_card(""));
        const auto t75 = nv_default_env(7, 5, false, 0, 0, true);
#ifdef STRATA_Q4_OPT
        const size_t kSm75Base = 10 + (q4 ? 13 : 0);
#else
        const size_t kSm75Base = 10;
#endif
        CHECK(t75.size() == kSm75Base);
        CHECK(find(t75, "STRATA_BF16_TC") && *find(t75, "STRATA_BF16_TC") == "1");
        CHECK(find(t75, "STRATA_SELECT_SIMT") && *find(t75, "STRATA_SELECT_SIMT") == "1");
        CHECK(find(t75, "STRATA_PA_V2T") && *find(t75, "STRATA_PA_V2T") == "1");
        CHECK(find(t75, "STRATA_HMMA_GROUPED") && *find(t75, "STRATA_HMMA_GROUPED") == "1");
        CHECK(find(t75, "STRATA_EXP_MODE") && *find(t75, "STRATA_EXP_MODE") == "8");
        CHECK(find(t75, "STRATA_PF_FUSED") && *find(t75, "STRATA_PF_FUSED") == "1");
        CHECK(find(t75, "STRATA_PF_FUSED_SM75") && *find(t75, "STRATA_PF_FUSED_SM75") == "1");
        CHECK(find(t75, "STRATA_PF_FUSED_KQ") && *find(t75, "STRATA_PF_FUSED_KQ") == "1");
        CHECK(!find(t75, "STRATA_EXPERT_I8_KQUANTS"));
#ifdef STRATA_Q4_OPT
        CHECK((find(t75, "STRATA_GR_UP75") != nullptr) == q4);
        CHECK((find(t75, "STRATA_HC_UPMIX") != nullptr) == q4);
        CHECK((find(t75, "STRATA_DEQUANT_SIDE") != nullptr) == q4);
        CHECK((find(t75, "STRATA_PLE_COMPACT") != nullptr) == q4);
        CHECK((find(t75, "STRATA_Q80_ROWS1") != nullptr) == q4);
#else
        CHECK(!find(t75, "STRATA_GR_UP75") && !find(t75, "STRATA_HC_UPMIX"));
#endif
        CHECK(nv_default_env(7, 5, false, 0, 0, false).empty());
        CHECK(nv_default_env(7, 5, true, 0, 0, true).empty());
        put("STRATA_SM75_PERF", "0");
        CHECK(nv_default_env(7, 5, false, 0, 0, true).empty());
        unset("STRATA_SM75_PERF");
    }
    {
        const auto a = nv_default_env(8, 6, false), b = nv_default_env(8, 6, true);
        CHECK(!a.empty() && !b.empty() && a.size() > b.size());
        const auto p = nv_default_env(6, 0, false), q = nv_default_env(6, 0, true);
        CHECK(!p.empty() && !q.empty() && p.size() > q.size());
        CHECK(!find(a, "STRATA_PF_FUSED") && !find(p, "STRATA_PF_FUSED"));
        CHECK(!find(a, "STRATA_RTX30_Q4") && !find(b, "STRATA_RTX30_Q4"));
        CHECK(find(a, "STRATA_PF_FUSE_COMBINE_WRITE") && *find(a, "STRATA_PF_FUSE_COMBINE_WRITE") == "1");
        CHECK(find(a, "STRATA_PF_FUSE_INJECT") && *find(a, "STRATA_PF_FUSE_INJECT") == "1");
        CHECK(find(a, "STRATA_SPEC_COST") && *find(a, "STRATA_SPEC_COST") == "1");
        CHECK(!find(b, "STRATA_PF_FUSE_COMBINE_WRITE") && !find(b, "STRATA_PF_FUSE_INJECT") && !find(b, "STRATA_SPEC_COST"));
#if defined(_WIN32)
        const auto a82 = nv_default_env(8, 6, false, 24ull << 30, 12080, true, 82);
        const auto a28 = nv_default_env(8, 6, false, 12ull << 30, 12080, true, 28);
        CHECK(find(a82, "STRATA_GDN_TC") && *find(a82, "STRATA_GDN_TC") == "1");
        CHECK(find(a82, "STRATA_GDN_CONVL2") && *find(a82, "STRATA_GDN_CONVL2") == "2");
        CHECK(!find(a28, "STRATA_GDN_TC") && !find(a28, "STRATA_GDN_CONVL2"));
#endif
        CHECK(!find(a, "STRATA_ADAPT_NOWAIT"));
        CHECK(find(a, "STRATA_ADAPT_LAG") && *find(a, "STRATA_ADAPT_LAG") == "2");
        CHECK(find(a, "STRATA_GR_UP75") && *find(a, "STRATA_GR_UP75") == "1");
#ifdef STRATA_Q4_OPT
        CHECK(find(a, "STRATA_QFUSE") && *find(a, "STRATA_QFUSE") == "1");
#else
        CHECK(!find(a, "STRATA_QFUSE"));
#endif
        CHECK(find(p, "STRATA_ADAPT_NOWAIT") && *find(p, "STRATA_ADAPT_NOWAIT") == "1");
        CHECK(find(p, "STRATA_ADAPT_LAG") && *find(p, "STRATA_ADAPT_LAG") == "2");
        CHECK(find(p, "STRATA_PASCAL_DP4A") && !find(q, "STRATA_PASCAL_DP4A"));
        const auto a12 = nv_default_env(8, 6, false, 12ull << 30);
        const auto a16 = nv_default_env(8, 6, false, 16ull << 30);
        const auto a24 = nv_default_env(8, 6, false, 24ull << 30);
        CHECK(find(a12, "STRATA_ADAPT_FETCH") && *find(a12, "STRATA_ADAPT_FETCH") == "2");
        CHECK(!find(nv_default_env(8, 6, true, 12ull << 30), "STRATA_ADAPT_FETCH"));
        CHECK(!find(a16, "STRATA_VERIFY_DEVICE_HITS") && !find(a16, "STRATA_ADAPT_FETCH"));
        CHECK(find(a24, "STRATA_VERIFY_DEVICE_HITS") && *find(a24, "STRATA_VERIFY_DEVICE_HITS") == "1");
        CHECK(find(a24, "STRATA_VHEAD_BITPLANE") && *find(a24, "STRATA_VHEAD_BITPLANE") == "1");
#if defined(STRATA_RTX30_CUDA) && defined(STRATA_Q4_LITE)
        // 20 GiB and more: STRATA_RTX30_Q4's exact mode, unless the user sets the switch
        CHECK(find(a24, "STRATA_RTX30_Q4_EXACT") && *find(a24, "STRATA_RTX30_Q4_EXACT") == "auto");
        CHECK(!find(a12, "STRATA_RTX30_Q4_EXACT") && !find(a16, "STRATA_RTX30_Q4_EXACT"));
        for (const char* v : {"0", "1"}) {
            put("STRATA_RTX30_Q4", v);
            CHECK(!find(nv_default_env(8, 6, false, 24ull << 30), "STRATA_RTX30_Q4_EXACT"));
        }
        unset("STRATA_RTX30_Q4");
#endif
#ifdef STRATA_Q4_LITE
        CHECK(find(a24, "STRATA_DF2_TREE16_CAL") && *find(a24, "STRATA_DF2_TREE16_CAL") == "1");
        CHECK(!find(a16, "STRATA_DF2_TREE16_CAL"));
        CHECK(!find(nv_default_env(12, 0, false, 32ull << 30), "STRATA_DF2_TREE16_CAL"));
#endif
    }
    // round 0212: STRATA_MMQ_KQ=1 is a default for compute capability 8.0+ (owner yes 11-03), with its own off switches
    unset("STRATA_NV_KQ_DEFAULT");
    CHECK(kNvKqDefaultOn);
    for (int major : {8, 9, 10, 12}) CHECK(nv_kq_default_env(major, 0, false).size() == 1);   // on without any switch
    put("STRATA_NV_KQ_DEFAULT", "1");
    for (int major : {8, 9, 10, 12}) {
        const auto k = nv_kq_default_env(major, 0, false);
        CHECK(k.size() == 1 && find(k, "STRATA_MMQ_KQ") && *find(k, "STRATA_MMQ_KQ") == "1");
    }
    CHECK(nv_kq_default_env(7, 5, false).empty());     // Turing / Volta / Pascal keep the FP16 prompt path
    CHECK(nv_kq_default_env(6, 0, false).empty());
    CHECK(nv_kq_default_env(12, 0, true).empty());     // STRATA_DEFAULTS=026
    put("STRATA_NV_KQ_DEFAULT", "0");
    CHECK(nv_kq_default_env(12, 0, false).empty());    // its own off switch
    unset("STRATA_NV_KQ_DEFAULT");
    // the start-up line of that default: the earlier line byte for byte where Strata's own kernels do not read the K-quant experts, one that says what happens where they do
    CHECK(nv_kq_default_line(false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on llama.cpp's MMQ kernels (STRATA_MMQ_KQ=0 or STRATA_NV_KQ_DEFAULT=0 turns it off)");
    CHECK(nv_kq_default_line(true) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels where they cover the layer (Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down) "
          "and on llama.cpp's MMQ kernels for the rest (STRATA_PF_FUSED_KQ=0 gives all of them back to MMQ)");
    CHECK(nv_kq_default_line(true, true) == nv_kq_default_line(true) && nv_kq_default_line(false, true) == nv_kq_default_line(false));
    // a build without MMQ names no MMQ kernel it does not have
    CHECK(nv_kq_default_line(true, false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own kernels (Q4_K and Q5_K gate/up with a Q5_1 or Q8_0 down); "
          "the 'prompt kernels' line below gives the counts");
    CHECK(nv_kq_default_line(false, false) ==
          "strata: a model with K-quant experts (Unsloth UD-Q4/Q5/Q6_K_XL) reads its prompt on Strata's own int8 kernels (this engine has no MMQ kernels)");
    {   // the line is printed only for a loaded set that has K-quant experts (ggml types: IQ2_XS 17, IQ3_S 21, IQ4_NL 20, IQ2_S 22, Q8_0 8, Q5_1 7, Q4_K 12, Q5_K 13, Q6_K 14)
        CHECK(nv_kq_expert_type(12) && nv_kq_expert_type(13) && nv_kq_expert_type(14) && nv_kq_expert_type(7));
        CHECK(!nv_kq_expert_type(8) && !nv_kq_expert_type(17) && !nv_kq_expert_type(21) && !nv_kq_expert_type(20) && !nv_kq_expert_type(22) && !nv_kq_expert_type(-1) && !nv_kq_expert_type(0));
        CHECK(!nv_kq_line_wanted({}));                                                                   // nothing loaded
        CHECK(!nv_kq_line_wanted({{21, 20}, {21, 20}, {22, 20}, {17, 20}}));                              // IQ3_S / IQ2_S / IQ2_XS with IQ4_NL down: no line
        CHECK(!nv_kq_line_wanted({{21, 8}, {17, 8}}));                                                   // Q8_0 down only: the switch decides nothing there
        CHECK(nv_kq_line_wanted({{12, 7}}));                                                             // UD-Q4_K_XL: Q4_K gate/up, Q5_1 down
        CHECK(nv_kq_line_wanted({{21, 20}, {13, 8}, {21, 20}}));                                         // one Q5_K layer among i-quant ones is enough
        CHECK(nv_kq_line_wanted({{12, 14}}));                                                            // Q6_K down
        CHECK(nv_kq_line_wanted({{21, 7}}));                                                             // only a Q5_1 down (i-quant gate/up): the switch decides that product, so the line stands
        CHECK(nv_kq_line_wanted({{21, 20}, {21, 7}}));
        // apply_nv_kq_default is not called here: its two-argument path reads strata::qwen_defaults_026(), which caches STRATA_DEFAULTS at its first call,
        // and the one-argument check at the end of main needs that first call to see STRATA_DEFAULTS=026.
    }
    {   // which cards: fused_tile::kq_takes with the engine's switches (raw compute capability, SM count)
        unset("STRATA_PF_FUSED"); unset("STRATA_PF_FUSED_KQ"); unset("STRATA_PF_FUSED_SM40"); unset("STRATA_PF_FUSED_SM86"); 
        CHECK(nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(8, 6, 80) && nv_kq_fused_here(12, 0, 110) && nv_kq_fused_here(12, 0, 80));   // RTX A6000, RTX PRO 5000 class
        CHECK(nv_kq_fused_here(8, 0, 108) && nv_kq_fused_here(8, 9, 128));                                                                  // the sm_86 class
        CHECK(nv_kq_fused_here(8, 6, 48) && nv_kq_fused_here(12, 0, 48));                                                                   // 40-79 SMs: the staged launches
        CHECK(!nv_kq_fused_here(8, 6, 39) && !nv_kq_fused_here(12, 1, 48) && !nv_kq_fused_here(7, 5, 68) && !nv_kq_fused_here(8, 7, 16) && !nv_kq_fused_here(9, 0, 132));   // under 40 SMs, GB10, Turing, Orin, Hopper
        put("STRATA_PF_FUSED_SM40", "0");
        CHECK(!nv_kq_fused_here(8, 6, 48) && nv_kq_fused_here(8, 6, 84));
        unset("STRATA_PF_FUSED_SM40");
        put("STRATA_PF_FUSED_KQ", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && !nv_kq_fused_here(12, 0, 110));                                                                // the way back
        put("STRATA_PF_FUSED_KQ", "1");
        CHECK(nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(12, 1, 48) && nv_kq_fused_here(7, 5, 68));                                      // the opt-in: every card
        put("STRATA_PF_FUSED", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && !nv_kq_fused_here(12, 1, 48));                                                                 // STRATA_PF_FUSED=0: every fused kernel off
        unset("STRATA_PF_FUSED"); unset("STRATA_PF_FUSED_KQ");
        put("STRATA_PF_FUSED_SM86", "0");
        CHECK(!nv_kq_fused_here(8, 6, 84) && nv_kq_fused_here(12, 0, 110));                                                                 // the sm_86 class diagnostic switch
        unset("STRATA_PF_FUSED_SM86");
    }
    // the other tables are unchanged by it
    CHECK(nv_default_env(12, 0, false).size() == kSm120Base);   // sm_120 default stack (#6431: L2_PF opt-in)
    // round 0212: the NVIDIA prompt-chunk ceiling of a bare `--prefill auto` (nv_chunk.hpp)
    CHECK(nv_chunk_ceiling(nullptr, false) == 32768);
    CHECK(nv_chunk_ceiling("1", false) == 32768);
    CHECK(nv_chunk_ceiling("16", false) == 16384);
    CHECK(nv_chunk_ceiling("0", false) == 0);          // STRATA_NV_CHUNK=0 keeps 8192
    CHECK(nv_chunk_ceiling(nullptr, true) == 0);       // STRATA_DEFAULTS=026 keeps 8192
    CHECK(nv_chunk_ceiling("16", true) == 0);
    CHECK(nv_chunk_card_ok(7, 0));                                                    // Volta (V100): measured, takes the raise
    CHECK(!nv_chunk_card_ok(7, 5));                                                   // Turing: not measured, keeps 8192
    CHECK(!nv_chunk_card_ok(6, 0) && !nv_chunk_card_ok(6, 1) && !nv_chunk_card_ok(6, 2));   // Pascal: not measured, keeps 8192
    CHECK(!nv_chunk_card_ok(5, 2) && !nv_chunk_card_ok(0, 0));
    CHECK(nv_chunk_card_ok(8, 0) && nv_chunk_card_ok(8, 6) && nv_chunk_card_ok(9, 0) && nv_chunk_card_ok(12, 0));
    CHECK(nv_chunk_step_down(32768) == 16384 && nv_chunk_step_down(16384) == 8192 && nv_chunk_step_down(8192) == 8192);
    // #5199: <= 16.5 GiB cards keep bare --prefill auto at 8192 unless STRATA_NV_CHUNK is set explicitly; > 16.5 GiB keeps 32768
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 8ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 12ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 16ull << 30) == 0);
    CHECK(nv_chunk_ceiling_for_vram("16", false, 16ull << 30) == 16384);
    CHECK(nv_chunk_ceiling_for_vram("1", false, 16ull << 30) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 24ull << 30) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, false, 0) == 32768);
    CHECK(nv_chunk_ceiling_for_vram(nullptr, true, 24ull << 30) == 0);
    // the VRAM the rule reads: the smallest card, or the main card alone with --peer-device (no split, no helper cache).
    // Card pairs on both sides of the 16.5 GiB line, in both orders, and the line itself.
    {
        const uint64_t g = 1ull << 30, m = 1ull << 20;
        const uint64_t line = 16 * g + 512 * m;   // <= this keeps 8192 (#5199)
        struct Pair { uint64_t main, peer; int64_t peer_top, split_top; };
        const Pair pairs[] = {
            {24 * g, 16 * g, 32768, 0},       // large main, small peer: the main card decides
            {32 * g, 12 * g, 32768, 0},
            {48 * g, 8 * g, 32768, 0},
            {80 * g, 24 * g, 32768, 32768},   // both large: unchanged
            {16 * g, 24 * g, 0, 0},           // small main, large peer: still 8192
            {12 * g, 32 * g, 0, 0},
            {12 * g, 8 * g, 0, 0},            // both small: unchanged
            {line, 24 * g, 0, 0},             // main exactly on the line: 8192
            {line + m, 8 * g, 32768, 0},      // just above it: the raise
        };
        for (const Pair& p : pairs) {
            const uint64_t v[2] = {p.main, p.peer};
            const uint64_t lo = p.main < p.peer ? p.main : p.peer;
            CHECK(nv_chunk_vram_basis(v, 2, 0, true) == p.main);    // --peer-device: the main card
            CHECK(nv_chunk_vram_basis(v, 2, 0, false) == lo);       // layer split / helper caches: the smallest, as before
            CHECK(nv_chunk_vram_basis(v, 2, 1, true) == p.peer);    // STRATA_PRIMARY_DEVICE=1: device 1 is the main card
            CHECK(nv_chunk_ceiling_for_vram(nullptr, false, nv_chunk_vram_basis(v, 2, 0, true)) == p.peer_top);
            CHECK(nv_chunk_ceiling_for_vram(nullptr, false, nv_chunk_vram_basis(v, 2, 0, false)) == p.split_top);
            CHECK(nv_chunk_ceiling_for_vram("16", false, nv_chunk_vram_basis(v, 2, 0, false)) == 16384);   // an explicit STRATA_NV_CHUNK wins
        }
        const uint64_t three[3] = {24 * g, 12 * g, 16 * g};          // three cards (helper caches): the smallest
        CHECK(nv_chunk_vram_basis(three, 3, 0, false) == 12 * g);
        CHECK(nv_chunk_vram_basis(three, 3, 0, true) == 24 * g);
        const uint64_t one[1] = {16 * g};
        CHECK(nv_chunk_vram_basis(one, 1, 0, false) == 16 * g && nv_chunk_vram_basis(one, 1, 0, true) == 16 * g);
        const uint64_t unk[2] = {0, 16 * g};
        CHECK(nv_chunk_vram_basis(unk, 2, 0, true) == 16 * g);     // main card unknown: the old rule
        CHECK(nv_chunk_vram_basis(unk, 2, 5, true) == 16 * g);     // primary index out of range: the old rule
        CHECK(nv_chunk_vram_basis(unk, 0, 0, true) == 0);
    }
    // the one-argument form reads STRATA_DEFAULTS
    put("STRATA_DEFAULTS", "026");
    CHECK(nv_default_env(12, 1).empty());
    unset("STRATA_DEFAULTS");
    // sm_120: STRATA_DF_PLE=1 is gated cleanly on CUDA 13.0+ (cudart_version >= 13000)
    {
#ifdef STRATA_Q4_LITE
        const size_t kSm120PleBase = kSm120Base + 14;  // F15: dead STRATA_PF_GDN_PIPE removed
#else
        const size_t kSm120PleBase = kSm120Base + 15;  // +9 BW_BIG MXFP8/PDL + STRATA_PF_OWN_CHUNK + 4 #11014 0-ULP winners + STRATA_HC_BF16TC_SM120 on > 16 GiB (32 GiB)
#endif
        unset("STRATA_DF_PLE");
        const auto t0 = nv_default_env(12, 0, false, 32ull << 30, 0);
        CHECK(t0.size() == kSm120PleBase + 1 && !find(t0, "STRATA_DF_PLE") && !find(t0, "STRATA_PF_GDN_DOUBLE_STAGE") && !find(t0, "STRATA_VHEAD_BITPLANE"));
        const auto t128 = nv_default_env(12, 0, false, 32ull << 30, 12080);
        CHECK(t128.size() == kSm120PleBase + 1 && !find(t128, "STRATA_DF_PLE") && !find(t128, "STRATA_PF_GDN_DOUBLE_STAGE") && !find(t128, "STRATA_VHEAD_BITPLANE"));
        const auto t130 = nv_default_env(12, 0, false, 32ull << 30, 13000);
        CHECK(t130.size() == kSm120PleBase + 3 && find(t130, "STRATA_DF_PLE") && *find(t130, "STRATA_DF_PLE") == "1" &&
              find(t130, "STRATA_PF_GDN_DOUBLE_STAGE") && *find(t130, "STRATA_PF_GDN_DOUBLE_STAGE") == "1" && !find(t130, "STRATA_VHEAD_BITPLANE"));
        const auto t121 = nv_default_env(12, 1, false, 128ull << 30, 13000);
        CHECK(!find(t121, "STRATA_DF_PLE"));
        put("STRATA_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false, 32ull << 30, 13000).empty());
        unset("STRATA_SM120_PERF");
        CHECK(nv_default_env(12, 0, true, 32ull << 30, 13000).empty());
    }
#if defined(STRATA_Q4_LITE) && defined(STRATA_ENGINE_SRC_DIR)
    // F15 CI gate: every env var emitted by nv_default_env() across all architectures MUST have a live reader
    // in engine/src or engine/include (zero dead or misspelled env var names allowed).
    {
        namespace fs = std::filesystem;
        std::set<std::string> emitted;
        const int ccs[][2] = {{6, 0}, {6, 1}, {7, 0}, {7, 5}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {10, 0}, {12, 0}, {12, 1}};
        const uint64_t vrams[] = {0, 12ull << 30, 24ull << 30, 32ull << 30, 128ull << 30};
        const int sms[] = {0, 48, 84, 170};
        for (const auto& cc : ccs)
            for (const uint64_t vram : vrams)
                for (const int cu : {0, 13000})
                    for (const int sm : sms)
                        for (const auto& kv : nv_default_env(cc[0], cc[1], false, vram, cu, true, sm))
                            emitted.insert(kv.first);
        CHECK(!emitted.empty());
        std::set<std::string> missing = emitted;
        const fs::path root(STRATA_ENGINE_SRC_DIR);
        if (fs::exists(root / "src") && fs::exists(root / "include")) {
            for (const char* sub : {"src", "include"}) {
                for (const auto& ent : fs::recursive_directory_iterator(root / sub)) {
                    if (!ent.is_regular_file()) continue;
                    const std::string ext = ent.path().extension().string();
                    if (ext != ".cpp" && ext != ".cu" && ext != ".cuh" && ext != ".hpp" && ext != ".h") continue;
                    const std::string fname = ent.path().filename().string();
                    if (fname == "nv_defaults.cpp" || fname == "nv_defaults_test.cpp" ||
                        fname == "adapt_fetch_default_test.cpp") continue;
                    std::ifstream ifs(ent.path(), std::ios::binary);
                    if (!ifs) continue;
                    std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                    for (auto it = missing.begin(); it != missing.end();) {
                        const std::string needle = "\"" + *it + "\"";
                        if (body.find(needle) != std::string::npos) it = missing.erase(it);
                        else ++it;
                    }
                    if (missing.empty()) break;
                }
            }
            for (const std::string& dead : missing)
                std::printf("FAIL F15: nv_defaults.cpp emits env var with 0 live readers: %s\n", dead.c_str());
            CHECK(missing.empty());
        }
    }
#endif
    if (fails == 0) std::printf("nv_defaults_test: ok\n");
    return fails == 0 ? 0 : 1;
}
