// src/core/adapt_fetch_default_test.cpp - STRATA_ADAPT_FETCH=2 as the default of a compute capability 12.x card with at most 16 GiB of memory
// (0.2.17, owner yes 11-19; BW-9 in phaseA-tests/bw/RESULTS-BW-F.md): which cards, the off switches, the user's own value, the start-up flag.
// No GPU needed.  Its own program (not nv_defaults_test) because apply_nv_defaults reads strata::qwen_defaults_026(), which caches
// STRATA_DEFAULTS at its first call; this test never sets it.
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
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

static const char* val(const char* k) { return std::getenv(k); }
static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t)
        if (kv.first == k) return kv.second == v;
    return false;
}
static bool lacks(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t)
        if (kv.first == k) return false;
    return true;
}
static bool in(const std::vector<std::string>& v, const char* k) {
    for (const auto& s : v)
        if (s == k) return true;
    return false;
}

int main() {
    using namespace strata::core;
    const uint64_t GiB = 1ull << 30;
    unset("STRATA_SM120_PERF"); unset("STRATA_SM121_PERF"); unset("STRATA_SM100_PERF"); unset("STRATA_SM90_PERF"); unset("STRATA_SM89_PERF"); unset("STRATA_SM86_PERF"); unset("STRATA_SM80_PERF"); unset("STRATA_SM70_PERF"); unset("STRATA_SM60_PERF");
    unset("STRATA_DEFAULTS"); unset("STRATA_EMULATE_CC"); unset("STRATA_ADAPT_FETCH"); unset("STRATA_Q4_OPT"); unset("STRATA_Q4_ARCH");

    // the card rule: compute capability 12.x, 0 < memory <= 16 GiB
    CHECK(kAdaptFetchMaxVramBytes == 16 * GiB);
    CHECK(adapt_fetch_default_card(12, 0, 12 * GiB));                    // RTX 5070 12 GB (the owner PC)
    CHECK(adapt_fetch_default_card(12, 0, 16 * GiB - (1ull << 20)));     // RTX 5060 Ti / 5070 Ti / 5080 16 GB: about 15.9 GiB reported
    CHECK(adapt_fetch_default_card(12, 0, 16 * GiB));                    // exactly 16 GiB
    CHECK(adapt_fetch_default_card(12, 0, 8 * GiB));                     // RTX 5060 8 GB, laptop parts
    CHECK(adapt_fetch_default_card(12, 0, 5 * GiB));
    CHECK(adapt_fetch_default_card(12, 1, 16 * GiB));                    // 12.x, the rule does not look at the minor
    CHECK(!adapt_fetch_default_card(12, 0, 16 * GiB + 1));               // over 16 GiB
    CHECK(!adapt_fetch_default_card(12, 0, 24 * GiB));                   // RTX PRO 4000 24 GB
    CHECK(!adapt_fetch_default_card(12, 0, 32 * GiB));                   // RTX 5090
    CHECK(!adapt_fetch_default_card(12, 0, 72 * GiB));                   // RTX PRO 5000 72 GB
    CHECK(!adapt_fetch_default_card(12, 1, 121 * GiB));                  // GB10, unified memory
    CHECK(!adapt_fetch_default_card(12, 0, 0));                          // memory unknown: no
    CHECK(adapt_fetch_default_card(8, 6, 8 * GiB));                      // RTX 3070 8 GB (Track 6A)
    CHECK(adapt_fetch_default_card(8, 6, 12 * GiB));                     // RTX 3060 12 GB (Track 6A)
    CHECK(!adapt_fetch_default_card(8, 6, 16 * GiB));                    // RTX A4000 16 GB (> 13 GiB)
    CHECK(adapt_fetch_default_card(8, 9, 8 * GiB));                      // RTX 4060 8 GB (Track 6A)
    CHECK(adapt_fetch_default_card(8, 9, 12 * GiB));                     // RTX 4070 / 4070 Ti 12 GB (Track 6A)
    CHECK(!adapt_fetch_default_card(8, 9, 16 * GiB));                    // RTX 4080 16 GB (> 13 GiB)
    CHECK(!adapt_fetch_default_card(9, 0, 16 * GiB));
    CHECK(!adapt_fetch_default_card(10, 0, 16 * GiB));
    CHECK(!adapt_fetch_default_card(6, 0, 16 * GiB));                    // P100 16 GB

    auto unset_sm120 = [] {
        for (const char* k : {
                 "STRATA_ADAPT_FETCH", "STRATA_VERIFY_DEVICE_HITS", "STRATA_L2_PF", "STRATA_HC_UPMIX",
                 "STRATA_Q80_ROWS1", "STRATA_EXP_MODE", "STRATA_SIDE_MIXER", "STRATA_DEQUANT_SIDE",
                 "STRATA_QFUSE", "STRATA_LFUSE", "STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM",
                 "STRATA_PF_FUSED_KQ", "STRATA_HC_Q8", "STRATA_PREFILL_CPU_SHARE_NT", "STRATA_PREFILL_NVFP4",
                 "STRATA_KQP_CUDA", "STRATA_KQP_CUDA_FAST", "STRATA_HC_BF16TC", "STRATA_K256_CPASYNC",
                 "STRATA_PF_GEMM_W8A8", "STRATA_PA_I8_TR", "STRATA_DQ_FAST", "STRATA_NV8211",
                 "STRATA_HC_Q8_FAST", "STRATA_MMVQ_WIDE_EXACT",
                 "STRATA_Q4_D_PDL", "STRATA_SMALL_UNR", "STRATA_VHEAD_BITPLANE",
                 "STRATA_GRAPH_PRIO", "STRATA_LFUSE_PAIR", "STRATA_BATCH_SIDE_MIXER", "STRATA_BATCH_QSA_STREAM_OPT",
                 "STRATA_BATCH_SLOT_RUNS", "STRATA_DF_PLE",
                 "STRATA_PF_MXFP8", "STRATA_PF_MXFP8_MOE", "STRATA_PF_MXFP8_IQD", "STRATA_PF_R16",
                 "STRATA_PF_FUSE_INJECT", "STRATA_PF_MXFP8_HCDOWN", "STRATA_PF_DM16", "STRATA_PF_FUSE_COMBINE_WRITE",
                 "STRATA_DF_PDL", "STRATA_PF_OWN_CHUNK",
                 "STRATA_HC_BF16TC_PDL", "STRATA_HC_BF16TC_NG", "STRATA_HC_BF16TC_NG4", "STRATA_HC_BF16TC_SM120", "STRATA_PF_GDN_PIPE", "STRATA_PF_PRUNE_39", "STRATA_PF_PRUNE_L39",
                 "STRATA_PF_GDN_DOUBLE_STAGE", "STRATA_SPEC_COST", "STRATA_MTP_2TIER_VOCAB"}) {
            unset(k);
        }
    };

#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_OPT
    constexpr size_t kSm120Base = 30;      // F15: dead STRATA_Q4_D_PDL removed
    constexpr size_t kSm120BigExtra = 14;  // F15: dead STRATA_PF_GDN_PIPE removed
    constexpr size_t kSm121Base = 20;      // F15: dead STRATA_Q4_D_PDL removed
#else
    constexpr size_t kSm120Base = 24;
    constexpr size_t kSm120BigExtra = 14;
    constexpr size_t kSm121Base = 19;
#endif
#else
#ifdef STRATA_Q4_OPT
    constexpr size_t kSm120Base = 31;      // 24 base (+HC_Q8_FAST=2, MMVQ_WIDE_EXACT=1, SPEC_COST=1, MTP_2TIER_VOCAB=1) + Q4_D_PDL + SMALL_UNR + 5 nv8211_main_card_flag defaults
    constexpr size_t kSm120BigExtra = 15;  // 9 BW_BIG MXFP8/PDL entries + STRATA_PF_OWN_CHUNK + 4 #11014 winners + STRATA_HC_BF16TC_SM120 on > 16 GiB / BW_BIG (cudart=0)
    constexpr size_t kSm121Base = 21;      // 19 base (incl. U5/R5: PF_FUSED_KQD, I8_TM) + Q4_D_PDL + SMALL_UNR
#else
    constexpr size_t kSm120Base = 24;
    constexpr size_t kSm120BigExtra = 15;  // 9 BW_BIG MXFP8/PDL entries + STRATA_PF_OWN_CHUNK + 4 #11014 winners + STRATA_HC_BF16TC_SM120 on > 16 GiB / BW_BIG (cudart=0)
    constexpr size_t kSm121Base = 19;
#endif
#endif
    // the table: the sm_120 entries (kSm120Base), + ADAPT_FETCH for <= 16 GiB or + VERIFY_DEVICE_HITS + kSm120BigExtra for > 16 GiB
    {
        const auto t = nv_default_env(12, 0, false, 12 * GiB);
        CHECK(t.size() == kSm120Base + 1 && has(t, "STRATA_ADAPT_FETCH", "2") && has(t, "STRATA_HC_UPMIX", "1") && has(t, "STRATA_EXP_MODE", "8"));
        CHECK(nv_default_env(12, 0, false, 16 * GiB).size() == kSm120Base + 1);
        CHECK(nv_default_env(12, 0, false, 32 * GiB).size() == kSm120Base + kSm120BigExtra + 1 &&
              has(nv_default_env(12, 0, false, 32 * GiB), "STRATA_VERIFY_DEVICE_HITS", "1") &&
              lacks(nv_default_env(12, 0, false, 32 * GiB), "STRATA_VHEAD_BITPLANE") &&
              lacks(nv_default_env(12, 0, false, 32 * GiB), "STRATA_ADAPT_FETCH"));
        CHECK(nv_default_env(12, 0, false, 0).size() == kSm120Base);      // no memory given: the base sm_120 table
        CHECK(nv_default_env(12, 0, false).size() == kSm120Base);
        CHECK(nv_default_env(12, 0, true, 12 * GiB).empty());           // STRATA_DEFAULTS=026
        put("STRATA_SM120_PERF", "0");
        CHECK(nv_default_env(12, 0, false, 12 * GiB).empty());          // STRATA_SM120_PERF=0 leaves the whole table out, the switch with it
        unset("STRATA_SM120_PERF");
        CHECK(nv_default_env(12, 1, false, 12 * GiB).size() == kSm121Base + 1);     // a 12.1 part: base + ADAPT_FETCH when <= 16 GiB
        CHECK(nv_default_env(12, 1, false, 121 * GiB).size() == kSm121Base + 1 &&
              has(nv_default_env(12, 1, false, 121 * GiB), "STRATA_VERIFY_DEVICE_HITS", "1") &&
              lacks(nv_default_env(12, 1, false, 121 * GiB), "STRATA_ADAPT_FETCH"));
    }
    // sm_86 & sm_89 <= 13 GiB get ADAPT_FETCH=2; > 13 GiB and older/DC architectures do not
    CHECK(has(nv_default_env(8, 6, false, 12 * GiB), "STRATA_ADAPT_FETCH", "2"));
    CHECK(lacks(nv_default_env(8, 6, false, 12 * GiB), "STRATA_PF_GEMM_W8A8"));   // #10804: opt-in only on sm_86
    CHECK(lacks(nv_default_env(8, 6, false, 24 * GiB), "STRATA_PF_GEMM_W8A8"));   // #10804: opt-in only on sm_86
    CHECK(has(nv_default_env(8, 9, false, 12 * GiB), "STRATA_ADAPT_FETCH", "2"));
    CHECK(lacks(nv_default_env(8, 6, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(8, 9, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(7, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(6, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(8, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(9, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(lacks(nv_default_env(10, 0, false, 16 * GiB), "STRATA_ADAPT_FETCH"));
    CHECK(has(nv_default_env(10, 0, false, 32 * GiB), "STRATA_VERIFY_DEVICE_HITS", "1"));

    // apply_nv_defaults: sets the environment where the user has not
    {
        unset_sm120();
        const auto set = apply_nv_defaults(12, 0, 12 * GiB);
        CHECK(in(set, "STRATA_ADAPT_FETCH") && set.size() == kSm120Base + 1);
        const char* v = val("STRATA_ADAPT_FETCH");
        CHECK(v != nullptr && std::string(v) == "2");
        CHECK(adapt_fetch_is_default());
    }
    {   // a card over 16 GiB: base + kSm120BigExtra + VERIFY_DEVICE_HITS, ADAPT_FETCH stays unset, the flag is false
        unset_sm120();
        const auto set = apply_nv_defaults(12, 0, 32 * GiB);
        CHECK(!in(set, "STRATA_ADAPT_FETCH") && in(set, "STRATA_VERIFY_DEVICE_HITS") && !in(set, "STRATA_VHEAD_BITPLANE") &&
              set.size() == kSm120Base + kSm120BigExtra + 1);
        CHECK(val("STRATA_ADAPT_FETCH") == nullptr);
        CHECK(!adapt_fetch_is_default());
    }
    {   // the user's own value wins, 0 included (the way back), and then the flag is false: the value is not the default's
        for (const char* mine : {"0", "1", "2"}) {
            unset_sm120();
            put("STRATA_ADAPT_FETCH", mine);
            const auto set = apply_nv_defaults(12, 0, 12 * GiB);
            CHECK(!in(set, "STRATA_ADAPT_FETCH") && set.size() == kSm120Base);
            const char* v = val("STRATA_ADAPT_FETCH");
            CHECK(v != nullptr && std::string(v) == mine);
            CHECK(!adapt_fetch_is_default());
        }
        unset_sm120();
    }
    {   // STRATA_SM120_PERF=0: nothing of the table is set, so no switch either
        unset_sm120();
        put("STRATA_SM120_PERF", "0");
        const auto set = apply_nv_defaults(12, 0, 12 * GiB);
        CHECK(set.empty() && val("STRATA_ADAPT_FETCH") == nullptr && !adapt_fetch_is_default());
        unset("STRATA_SM120_PERF");
    }
    {   // sm_86 with 12 GiB gets ADAPT_FETCH=2 (Track 6A); 16 GiB sm_86 does not
        unset_sm120();
        const auto set12 = apply_nv_defaults(8, 6, 12 * GiB);
        CHECK(in(set12, "STRATA_ADAPT_FETCH") && val("STRATA_ADAPT_FETCH") != nullptr &&
              std::string(val("STRATA_ADAPT_FETCH")) == "2" && adapt_fetch_is_default());
        unset_sm120();
        const auto set16 = apply_nv_defaults(8, 6, 16 * GiB);
        CHECK(!in(set16, "STRATA_ADAPT_FETCH") && val("STRATA_ADAPT_FETCH") == nullptr && !adapt_fetch_is_default());
    }
    {   // no memory given (the two-argument call of the other callers): base sm_120 table
        unset_sm120();
        const auto set = apply_nv_defaults(12, 0);
        CHECK(set.size() == kSm120Base && val("STRATA_ADAPT_FETCH") == nullptr && !adapt_fetch_is_default());
    }
    {   // sm_120 CUDA 13.0+ enables STRATA_DF_PLE=1 unless user set it
        unset_sm120();
        const auto s128 = apply_nv_defaults(12, 0, 32 * GiB, 12080);
        CHECK(!in(s128, "STRATA_DF_PLE") && s128.size() == kSm120Base + kSm120BigExtra + 1 && val("STRATA_DF_PLE") == nullptr);
        unset_sm120();
        const auto s130 = apply_nv_defaults(12, 0, 32 * GiB, 13000);
        CHECK(in(s130, "STRATA_DF_PLE") && in(s130, "STRATA_PF_GDN_DOUBLE_STAGE") && s130.size() == kSm120Base + kSm120BigExtra + 3 && val("STRATA_DF_PLE") != nullptr &&
              std::string(val("STRATA_DF_PLE")) == "1");
        unset_sm120();
        put("STRATA_DF_PLE", "0");
        const auto s_user = apply_nv_defaults(12, 0, 32 * GiB, 13000);
        CHECK(!in(s_user, "STRATA_DF_PLE") && in(s_user, "STRATA_PF_GDN_DOUBLE_STAGE") && s_user.size() == kSm120Base + kSm120BigExtra + 2 && val("STRATA_DF_PLE") != nullptr &&
              std::string(val("STRATA_DF_PLE")) == "0");
    }
    unset_sm120();
    if (fails == 0) std::printf("adapt_fetch_default_test: ok\n");
    return fails == 0 ? 0 : 1;
}
