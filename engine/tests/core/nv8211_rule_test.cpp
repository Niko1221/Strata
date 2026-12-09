// Host test of the #8211 card rule (strata/core/nv8211.hpp) and Tier-1 / Tier-2 CUDA default tables (nv_defaults.cpp):
// SKU table, default Tier-1 ON for sm_120/sm_86/sm_89 (OFF for sm_75/sm_80/HIP), individual =0 overrides,
// STRATA_PERF_DEFAULTS=0 legacy rollback, and STRATA_TIER2_FAST=1 umbrella preset.
#include "strata/core/nv8211.hpp"
#include "strata/core/nv_defaults.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

using strata::Sm120Sku;
using strata::nv8211_card;
using strata::nv8211_rule;
using strata::sm120_sku;
using strata::core::apply_nv_defaults;
using strata::core::nv_default_env;
using strata::core::nv_perf_preset_name;

namespace {

void unset_env(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

void put_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

const std::string* find_kv(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t) {
        if (kv.first == k) return &kv.second;
    }
    return nullptr;
}

bool has_kv(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    const std::string* got = find_kv(t, k);
    return got != nullptr && *got == v;
}

bool in_vec(const std::vector<std::string>& v, const char* k) {
    for (const auto& s : v) {
        if (s == k) return true;
    }
    return false;
}

void check_no_duplicates(const std::vector<std::pair<std::string, std::string>>& t) {
    std::set<std::string> seen;
    for (const auto& kv : t) {
        assert(seen.insert(kv.first).second);
    }
}

void unset_all_test_env() {
    for (const char* k : {
             "STRATA_PERF_DEFAULTS", "STRATA_TIER2_FAST", "STRATA_DEFAULTS", "STRATA_NV8211", "STRATA_EMULATE_CC",
             "STRATA_Q4_OPT", "STRATA_SM120_PERF", "STRATA_SM120_5070", "STRATA_SM120_UNMEASURED", "STRATA_SM121_PERF",
             "STRATA_SM89_PERF", "STRATA_SM86_PERF", "STRATA_SM70_PERF", "STRATA_SM60_PERF",
             "STRATA_ADAPT_FETCH", "STRATA_VERIFY_DEVICE_HITS", "STRATA_ADAPT_LAG", "STRATA_CPU_IQ_ALL_EXACT1",
             "STRATA_SIDE_MIXER", "STRATA_ATTN_DAILY", "STRATA_GR_UP75", "STRATA_GU_SWIGLU", "STRATA_QSA_ROWS",
             "STRATA_B6_MMVQ_ROWS", "STRATA_DEQUANT_SIDE", "STRATA_QFUSE", "STRATA_LFUSE", "STRATA_SMALL_UNR",
             "STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM", "STRATA_PF_FUSED_KQ", "STRATA_HC_UPMIX",
             "STRATA_Q80_ROWS1", "STRATA_EXP_MODE", "STRATA_PREFILL_CPU_SHARE_NT", "STRATA_PREFILL_CPU_SHARE_MAX",
             "STRATA_PREFILL_NVFP4", "STRATA_GRAPH_PRIO", "STRATA_LFUSE_PAIR", "STRATA_BATCH_SIDE_MIXER",
             "STRATA_BATCH_QSA_STREAM_OPT", "STRATA_BATCH_SLOT_RUNS", "STRATA_DF_PLE",
             "STRATA_GR_DOWN_NOSPILL", "STRATA_GDN_W64_PIPE", "STRATA_GDN_BV8", "STRATA_DF2_OVERLAP_CTX",
             "STRATA_DF2_KV_FUSE", "STRATA_DF2_SM120_GEMM", "STRATA_DF2_ATTN_SPLIT", "STRATA_HC_Q8_UP_FAST",
             "STRATA_IQ3_SH9", "STRATA_ROUTER_FUSED", "STRATA_KV_STREAM_FAST", "STRATA_KV_HOST_LAZY",
             "STRATA_PF_MXFP8", "STRATA_PF_MXFP8_MIN_N", "STRATA_PF_MXFP8_HCDOWN", "STRATA_PF_FUSE_INJECT",
             "STRATA_PF_SG_DOT", "STRATA_PF_MXFP8_MOE", "STRATA_PF_MXFP8_IQD", "STRATA_PF_MXFP8_N512",
             "STRATA_PF_OWN_CHUNK", "STRATA_PF_R16", "STRATA_PF_DM16", "STRATA_PROMPT_ATTN_P2",
             "STRATA_GDN_TC_NP", "STRATA_QSA_SPLIT_ATTN", "STRATA_DENSE_I8_TC_MIN_T",
             "STRATA_DENSE_I8_TC_Q8_ONLY", "STRATA_HC_Q8_Q4", "STRATA_GDN_TC_ANY_SMS"}) {
        unset_env(k);
    }
}

}  // namespace

int main() {
    const double GiB = 1073741824.0;
    const uint64_t GiBu = 1ull << 30;
    unset_all_test_env();

    // 1. SKU classes
    assert(sm120_sku(12, 0, "NVIDIA RTX PRO 6000 Blackwell Server Edition", 188, 95.6 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5090", 170, 31.4 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5080", 84, 15.5 * GiB, false) == Sm120Sku::MeasuredDesktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5070", 48, 11.9 * GiB, false) == Sm120Sku::Rtx5070Desktop);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5070 Ti", 70, 15.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5090 Laptop GPU", 82, 23.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(12, 0, "NVIDIA GeForce RTX 5060 Ti", 36, 15.5 * GiB, false) == Sm120Sku::Unmeasured);
    assert(sm120_sku(8, 6, "NVIDIA GeForce RTX 3090", 82, 23.6 * GiB, false) == Sm120Sku::NotSm120);

    const auto M = Sm120Sku::MeasuredDesktop, F = Sm120Sku::Rtx5070Desktop, U = Sm120Sku::Unmeasured, X = Sm120Sku::NotSm120;

    // 2. Default Tier-1 ON in nv8211_rule: sm_120 MeasuredDesktop, sm_86, sm_89 ON; sm_75, sm_80, sm_70, sm_60, sm_121, unmeasured sm_120 OFF
    assert(nv8211_rule(false, 120, M, nullptr, nullptr, nullptr, nullptr));
    assert(nv8211_rule(false, 86, X, nullptr, nullptr, nullptr, nullptr));
    assert(nv8211_rule(false, 89, X, nullptr, nullptr, nullptr, nullptr));
    assert(nv8211_rule(false, 120, M, "", "", "", ""));
    assert(nv8211_rule(false, 86, X, "", "", "", ""));
    assert(nv8211_rule(false, 89, X, "", "", "", ""));
    assert(!nv8211_rule(false, 120, F, nullptr, nullptr, nullptr, nullptr));
    assert(!nv8211_rule(false, 120, U, nullptr, nullptr, nullptr, nullptr));
    for (int cc : {60, 61, 70, 75, 80, 90, 121}) {
        assert(!nv8211_rule(false, cc, X, nullptr, nullptr, nullptr, nullptr));
        assert(!nv8211_rule(false, cc, X, "", "", "", ""));
    }

    // 3. STRATA_PERF_DEFAULTS=0 and STRATA_DEFAULTS=026 revert nv8211_rule cleanly to legacy opt-in on every card
    for (int cc : {60, 61, 70, 75, 80, 86, 89, 90, 120, 121}) {
        assert(!nv8211_rule(false, cc, cc == 120 ? M : X, nullptr, nullptr, nullptr, nullptr, "0", false));
        assert(!nv8211_rule(false, cc, cc == 120 ? M : X, nullptr, nullptr, nullptr, nullptr, nullptr, true));
    }

    // 4. HIP never
    assert(!nv8211_rule(true, 120, M, "1", "1", "1", "1", "1", false));
    assert(!nv8211_rule(true, 86, X, nullptr, nullptr, nullptr, nullptr, "1", false));
    assert(!nv8211_rule(true, 89, X, nullptr, nullptr, nullptr, nullptr, "1", false));

    // 5. STRATA_NV8211=1 enables every card (even under STRATA_PERF_DEFAULTS=0); =0 disables every card (even under default Tier-1)
    for (int cc : {60, 75, 80, 86, 89, 120, 121}) {
        assert(nv8211_rule(false, cc, cc == 120 ? U : X, "1", nullptr, nullptr, nullptr, "0", false));
    }
    assert(!nv8211_rule(false, 120, M, "0", "1", "1", "1", "1", false));
    assert(!nv8211_rule(false, 86, X, "0", nullptr, nullptr, nullptr, "1", false));
    assert(!nv8211_rule(false, 89, X, "0", nullptr, nullptr, nullptr, "1", false));

    // 6. Explicit architecture switch =0 overrides defaults and STRATA_NV8211=1; =1 overrides STRATA_PERF_DEFAULTS=0
    assert(!nv8211_rule(false, 120, M, nullptr, "0", nullptr, nullptr, "1", false));
    assert(!nv8211_rule(false, 86, X, "1", "0", nullptr, nullptr, "1", false));
    assert(!nv8211_rule(false, 89, X, nullptr, "0", nullptr, nullptr, "1", false));
    assert(nv8211_rule(false, 120, M, nullptr, "1", nullptr, nullptr, "0", false));
    assert(nv8211_rule(false, 86, X, nullptr, "1", nullptr, nullptr, "0", false));
    assert(nv8211_rule(false, 89, X, nullptr, "1", nullptr, nullptr, "0", false));
    assert(!nv8211_rule(false, 120, F, nullptr, "1", nullptr, nullptr, "0", false));
    assert(!nv8211_rule(false, 120, U, nullptr, "1", nullptr, nullptr, "0", false));
    assert(nv8211_rule(false, 120, F, nullptr, nullptr, "1", nullptr, "0", false));
    assert(!nv8211_rule(false, 120, U, nullptr, nullptr, "1", nullptr, "0", false));
    assert(nv8211_rule(false, 120, U, nullptr, nullptr, nullptr, "1", "0", false));
    assert(nv8211_rule(false, 120, F, nullptr, nullptr, nullptr, "1", "0", false));
    assert(!nv8211_rule(false, 120, F, nullptr, "0", "1", nullptr, "0", false));

    // 7. nv8211_card reads STRATA_PERF_DEFAULTS from environment
    unset_all_test_env();
    assert(nv8211_card(false, 12, 0, "NVIDIA GeForce RTX 5090", 170, 31.4 * GiB, false));
    assert(nv8211_card(false, 8, 6, "NVIDIA GeForce RTX 3090", 82, 23.6 * GiB, false));
    assert(nv8211_card(false, 8, 9, "NVIDIA GeForce RTX 4060 Ti", 34, 15.6 * GiB, false));
    assert(!nv8211_card(false, 7, 5, "NVIDIA GeForce RTX 2080 Ti", 68, 11.0 * GiB, false));
    assert(!nv8211_card(false, 8, 0, "NVIDIA A100-SXM4-80GB", 108, 79.0 * GiB, false));
    put_env("STRATA_PERF_DEFAULTS", "0");
    assert(!nv8211_card(false, 12, 0, "NVIDIA GeForce RTX 5090", 170, 31.4 * GiB, false));
    assert(!nv8211_card(false, 8, 6, "NVIDIA GeForce RTX 3090", 82, 23.6 * GiB, false));
    assert(!nv8211_card(false, 8, 9, "NVIDIA GeForce RTX 4060 Ti", 34, 15.6 * GiB, false));
    unset_all_test_env();

    // 8. Default Tier-1 0-ULP nv_default_env tables: sm_120, sm_86, sm_89 ON; sm_75, sm_80 OFF; ZERO Tier-2 switches by default
    {
        assert(std::strcmp(nv_perf_preset_name(12, 0, false), "tier1-0ulp") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 6, false), "tier1-0ulp") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 9, false), "tier1-0ulp") == 0);
        assert(std::strcmp(nv_perf_preset_name(7, 5, false), "legacy") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 0, false), "legacy") == 0);

        const auto t120 = nv_default_env(12, 0, false, 32 * GiBu, 13000);
        check_no_duplicates(t120);
        assert(has_kv(t120, "STRATA_SM120_PERF", "1"));
        assert(has_kv(t120, "STRATA_QSA_ROWS", "1"));
        assert(has_kv(t120, "STRATA_GR_DOWN_NOSPILL", "1"));
        assert(has_kv(t120, "STRATA_GDN_W64_PIPE", "12"));
        assert(has_kv(t120, "STRATA_GDN_BV8", "1"));
        assert(has_kv(t120, "STRATA_DF2_OVERLAP_CTX", "1"));
        assert(has_kv(t120, "STRATA_DF2_KV_FUSE", "1"));
        assert(has_kv(t120, "STRATA_DF2_SM120_GEMM", "1"));
        assert(has_kv(t120, "STRATA_DF2_ATTN_SPLIT", "1"));
        assert(has_kv(t120, "STRATA_HC_Q8_UP_FAST", "1"));
        assert(has_kv(t120, "STRATA_IQ3_SH9", "1"));
        assert(has_kv(t120, "STRATA_ROUTER_FUSED", "1"));
        assert(has_kv(t120, "STRATA_PLE_COMPACT", "1"));
        assert(has_kv(t120, "STRATA_PLE_COPY_STREAM", "1"));
        assert(has_kv(t120, "STRATA_KV_STREAM_FAST", "1"));
#if defined(__linux__)
        assert(has_kv(t120, "STRATA_KV_HOST_LAZY", "1"));
#else
        assert(!find_kv(t120, "STRATA_KV_HOST_LAZY"));
#endif
        // Reduced-precision Tier-2 switches MUST stay OFF by default
        for (const char* t2k : {
                 "STRATA_PF_MXFP8", "STRATA_PF_MXFP8_MIN_N", "STRATA_PF_MXFP8_HCDOWN", "STRATA_PF_FUSE_INJECT",
                 "STRATA_PF_SG_DOT", "STRATA_PF_MXFP8_MOE", "STRATA_PF_MXFP8_IQD", "STRATA_PF_MXFP8_N512",
                 "STRATA_PF_OWN_CHUNK", "STRATA_PF_R16", "STRATA_PF_DM16", "STRATA_PROMPT_ATTN_P2",
                 "STRATA_GDN_TC_NP", "STRATA_QSA_SPLIT_ATTN", "STRATA_DENSE_I8_TC_MIN_T",
                 "STRATA_DENSE_I8_TC_Q8_ONLY", "STRATA_HC_Q8_Q4"}) {
            assert(!find_kv(t120, t2k));
        }

        const auto t86 = nv_default_env(8, 6, false, 24 * GiBu, 13000);
        check_no_duplicates(t86);
        assert(has_kv(t86, "STRATA_SM86_PERF", "1"));
        assert(has_kv(t86, "STRATA_QSA_ROWS", "1"));
        assert(has_kv(t86, "STRATA_GDN_W64_PIPE", "12"));
        assert(has_kv(t86, "STRATA_DF2_OVERLAP_CTX", "1"));
        assert(has_kv(t86, "STRATA_DF2_KV_FUSE", "1"));
        assert(has_kv(t86, "STRATA_IQ3_SH9", "1"));
        assert(has_kv(t86, "STRATA_ROUTER_FUSED", "1"));
        assert(has_kv(t86, "STRATA_PLE_COMPACT", "1"));
        assert(has_kv(t86, "STRATA_PLE_COPY_STREAM", "1"));
        assert(has_kv(t86, "STRATA_KV_STREAM_FAST", "1"));
#if defined(__linux__)
        assert(has_kv(t86, "STRATA_KV_HOST_LAZY", "1"));
#else
        assert(!find_kv(t86, "STRATA_KV_HOST_LAZY"));
#endif
        // sm_120-only and Tier-2 switches MUST NEVER be enabled on sm_86
        for (const char* no86 : {
                 "STRATA_DF2_SM120_GEMM", "STRATA_HC_Q8_UP_FAST", "STRATA_GR_DOWN_NOSPILL", "STRATA_GDN_BV8",
                 "STRATA_DF2_ATTN_SPLIT", "STRATA_PF_MXFP8", "STRATA_PF_R16", "STRATA_HC_Q8_Q4", "STRATA_GDN_TC_ANY_SMS"}) {
            assert(!find_kv(t86, no86));
        }

        const auto t89 = nv_default_env(8, 9, false, 16 * GiBu, 13000);
        check_no_duplicates(t89);
        assert(has_kv(t89, "STRATA_SM89_PERF", "1"));
        assert(has_kv(t89, "STRATA_QSA_ROWS", "1"));
        assert(has_kv(t89, "STRATA_GDN_W64_PIPE", "12"));
        assert(has_kv(t89, "STRATA_DF2_OVERLAP_CTX", "1"));
        assert(has_kv(t89, "STRATA_DF2_KV_FUSE", "1"));
        assert(has_kv(t89, "STRATA_IQ3_SH9", "1"));
        assert(has_kv(t89, "STRATA_ROUTER_FUSED", "1"));
        assert(has_kv(t89, "STRATA_PLE_COMPACT", "1"));
        assert(has_kv(t89, "STRATA_PLE_COPY_STREAM", "1"));
        assert(has_kv(t89, "STRATA_KV_STREAM_FAST", "1"));
#if defined(__linux__)
        assert(has_kv(t89, "STRATA_KV_HOST_LAZY", "1"));
#else
        assert(!find_kv(t89, "STRATA_KV_HOST_LAZY"));
#endif
        for (const char* no89 : {
                 "STRATA_DF2_SM120_GEMM", "STRATA_HC_Q8_UP_FAST", "STRATA_GR_DOWN_NOSPILL", "STRATA_GDN_BV8",
                 "STRATA_DF2_ATTN_SPLIT", "STRATA_PF_MXFP8", "STRATA_PF_R16", "STRATA_HC_Q8_Q4", "STRATA_GDN_TC_ANY_SMS"}) {
            assert(!find_kv(t89, no89));
        }

        // Untested arches (sm_75, sm_80) stay conservative (empty)
        assert(nv_default_env(7, 5, false, 11 * GiBu, 13000).empty());
        assert(nv_default_env(8, 0, false, 80 * GiBu, 13000).empty());
    }

    // 9. Explicit individual =0 overrides beat Tier-1 defaults in apply_nv_defaults
    {
        unset_all_test_env();
        put_env("STRATA_DF2_OVERLAP_CTX", "0");
        put_env("STRATA_ROUTER_FUSED", "0");
        put_env("STRATA_GDN_W64_PIPE", "0");
        put_env("STRATA_QSA_ROWS", "0");
        const auto set = apply_nv_defaults(12, 0, 32 * GiBu, 13000);
        assert(!in_vec(set, "STRATA_DF2_OVERLAP_CTX"));
        assert(!in_vec(set, "STRATA_ROUTER_FUSED"));
        assert(!in_vec(set, "STRATA_GDN_W64_PIPE"));
        assert(!in_vec(set, "STRATA_QSA_ROWS"));
        assert(std::string(std::getenv("STRATA_DF2_OVERLAP_CTX")) == "0");
        assert(std::string(std::getenv("STRATA_ROUTER_FUSED")) == "0");
        assert(std::string(std::getenv("STRATA_GDN_W64_PIPE")) == "0");
        assert(std::string(std::getenv("STRATA_QSA_ROWS")) == "0");
        assert(in_vec(set, "STRATA_GR_DOWN_NOSPILL") && std::string(std::getenv("STRATA_GR_DOWN_NOSPILL")) == "1");
        assert(in_vec(set, "STRATA_IQ3_SH9") && std::string(std::getenv("STRATA_IQ3_SH9")) == "1");
        assert(in_vec(set, "STRATA_DF2_KV_FUSE") && std::string(std::getenv("STRATA_DF2_KV_FUSE")) == "1");
        assert(std::getenv("STRATA_PF_MXFP8") == nullptr);
        assert(std::getenv("STRATA_HC_Q8_Q4") == nullptr);
        unset_all_test_env();
    }

    // 10. STRATA_PERF_DEFAULTS=0 reverts cleanly to legacy origin/main defaults
    {
        unset_all_test_env();
        put_env("STRATA_PERF_DEFAULTS", "0");
        assert(std::strcmp(nv_perf_preset_name(12, 0, false), "legacy") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 6, false), "legacy") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 9, false), "legacy") == 0);

        const auto leg120 = nv_default_env(12, 0, false, 32 * GiBu, 13000);
        assert(has_kv(leg120, "STRATA_HC_UPMIX", "1"));
        assert(has_kv(leg120, "STRATA_PLE_COMPACT", "1"));
        assert(has_kv(leg120, "STRATA_VERIFY_DEVICE_HITS", "1"));
        for (const char* off120 : {
                 "STRATA_SM120_PERF", "STRATA_QSA_ROWS", "STRATA_GR_DOWN_NOSPILL", "STRATA_GDN_W64_PIPE",
                 "STRATA_GDN_BV8", "STRATA_DF2_OVERLAP_CTX", "STRATA_DF2_KV_FUSE", "STRATA_DF2_SM120_GEMM",
                 "STRATA_DF2_ATTN_SPLIT", "STRATA_HC_Q8_UP_FAST", "STRATA_IQ3_SH9", "STRATA_ROUTER_FUSED",
                 "STRATA_KV_STREAM_FAST", "STRATA_KV_HOST_LAZY", "STRATA_GRAPH_PRIO", "STRATA_DF_PLE",
                 "STRATA_PF_MXFP8", "STRATA_HC_Q8_Q4"}) {
            assert(!find_kv(leg120, off120));
        }

        const auto leg86 = nv_default_env(8, 6, false, 24 * GiBu, 13000);
        assert(has_kv(leg86, "STRATA_QSA_ROWS", "1"));   // legacy sm_86 table already had QSA_ROWS
        for (const char* off86 : {
                 "STRATA_SM86_PERF", "STRATA_GDN_W64_PIPE", "STRATA_DF2_OVERLAP_CTX", "STRATA_DF2_KV_FUSE",
                 "STRATA_IQ3_SH9", "STRATA_ROUTER_FUSED", "STRATA_KV_STREAM_FAST", "STRATA_KV_HOST_LAZY"}) {
            assert(!find_kv(leg86, off86));
        }

        const auto leg89 = nv_default_env(8, 9, false, 16 * GiBu, 13000);
        assert(has_kv(leg89, "STRATA_QSA_ROWS", "1"));   // legacy sm_89 table already had QSA_ROWS
        for (const char* off89 : {
                 "STRATA_SM89_PERF", "STRATA_GDN_W64_PIPE", "STRATA_DF2_OVERLAP_CTX", "STRATA_DF2_KV_FUSE",
                 "STRATA_IQ3_SH9", "STRATA_ROUTER_FUSED", "STRATA_KV_STREAM_FAST", "STRATA_KV_HOST_LAZY"}) {
            assert(!find_kv(leg89, off89));
        }
        unset_all_test_env();
    }

    // 11. STRATA_TIER2_FAST=1 expands Tier-2 bundle (with STRATA_DENSE_I8_TC_Q8_ONLY=1) and honors individual =0 overrides
    {
        unset_all_test_env();
        put_env("STRATA_TIER2_FAST", "1");
        assert(std::strcmp(nv_perf_preset_name(12, 0, false), "tier2-fast") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 6, false), "tier2-fast") == 0);
        assert(std::strcmp(nv_perf_preset_name(8, 9, false), "tier2-fast") == 0);
        assert(std::strcmp(nv_perf_preset_name(7, 5, false), "legacy") == 0);
        assert(nv_default_env(7, 5, false, 11 * GiBu, 13000).empty());
        assert(nv_default_env(8, 0, false, 80 * GiBu, 13000).empty());

        const auto t2_120 = nv_default_env(12, 0, false, 32 * GiBu, 13000);
        check_no_duplicates(t2_120);
        assert(has_kv(t2_120, "STRATA_PF_MXFP8", "1"));
        assert(has_kv(t2_120, "STRATA_PF_MXFP8_MIN_N", "512"));
        assert(has_kv(t2_120, "STRATA_PF_MXFP8_HCDOWN", "1"));
        assert(has_kv(t2_120, "STRATA_PF_FUSE_INJECT", "1"));
        assert(has_kv(t2_120, "STRATA_PF_SG_DOT", "1"));
        assert(has_kv(t2_120, "STRATA_PF_MXFP8_MOE", "1"));
        assert(has_kv(t2_120, "STRATA_PF_MXFP8_IQD", "1"));
        assert(has_kv(t2_120, "STRATA_PF_MXFP8_N512", "1"));
        assert(has_kv(t2_120, "STRATA_PF_OWN_CHUNK", "1"));
        assert(has_kv(t2_120, "STRATA_PF_R16", "1"));
        assert(has_kv(t2_120, "STRATA_PF_DM16", "1"));
        assert(has_kv(t2_120, "STRATA_PROMPT_ATTN_P2", "3"));
        assert(has_kv(t2_120, "STRATA_GDN_TC_NP", "1"));
        assert(!find_kv(t2_120, "STRATA_QSA_SPLIT_ATTN"));   // stays manual opt-in (GSQ-RCO-IQ3_XXS tool-calling regression)
        assert(has_kv(t2_120, "STRATA_DENSE_I8_TC_MIN_T", "5"));
        assert(has_kv(t2_120, "STRATA_DENSE_I8_TC_Q8_ONLY", "1"));
        assert(has_kv(t2_120, "STRATA_HC_Q8_Q4", "1"));
        // Tier-1 switches also remain active under STRATA_TIER2_FAST=1
        assert(has_kv(t2_120, "STRATA_DF2_OVERLAP_CTX", "1"));
        assert(has_kv(t2_120, "STRATA_IQ3_SH9", "1"));

        const auto t2_86 = nv_default_env(8, 6, false, 24 * GiBu, 13000);
        check_no_duplicates(t2_86);
        assert(has_kv(t2_86, "STRATA_PF_R16", "1"));
        assert(has_kv(t2_86, "STRATA_PF_DM16", "1"));
        assert(has_kv(t2_86, "STRATA_PROMPT_ATTN_P2", "3"));
        assert(has_kv(t2_86, "STRATA_GDN_TC_NP", "1"));
        assert(!find_kv(t2_86, "STRATA_QSA_SPLIT_ATTN"));
        assert(has_kv(t2_86, "STRATA_DENSE_I8_TC_MIN_T", "5"));
        assert(has_kv(t2_86, "STRATA_DENSE_I8_TC_Q8_ONLY", "1"));
        assert(!find_kv(t2_86, "STRATA_PF_MXFP8"));
        assert(!find_kv(t2_86, "STRATA_HC_Q8_Q4"));
        assert(!find_kv(t2_86, "STRATA_GDN_TC_ANY_SMS"));

        const auto t2_89 = nv_default_env(8, 9, false, 16 * GiBu, 13000);
        check_no_duplicates(t2_89);
        assert(has_kv(t2_89, "STRATA_PF_R16", "1"));
        assert(has_kv(t2_89, "STRATA_PF_DM16", "1"));
        assert(has_kv(t2_89, "STRATA_PROMPT_ATTN_P2", "3"));
        assert(has_kv(t2_89, "STRATA_GDN_TC_NP", "1"));
        assert(!find_kv(t2_89, "STRATA_QSA_SPLIT_ATTN"));
        assert(has_kv(t2_89, "STRATA_DENSE_I8_TC_MIN_T", "5"));
        assert(has_kv(t2_89, "STRATA_DENSE_I8_TC_Q8_ONLY", "1"));
        assert(has_kv(t2_89, "STRATA_GDN_TC_ANY_SMS", "1"));
        assert(!find_kv(t2_89, "STRATA_PF_MXFP8"));
        assert(!find_kv(t2_89, "STRATA_HC_Q8_Q4"));

        // Individual =0 and manual =1 overrides beat STRATA_TIER2_FAST=1
        put_env("STRATA_HC_Q8_Q4", "0");
        put_env("STRATA_PF_MXFP8", "0");
        put_env("STRATA_DENSE_I8_TC_Q8_ONLY", "0");
        put_env("STRATA_QSA_SPLIT_ATTN", "1");
        const auto set = apply_nv_defaults(12, 0, 32 * GiBu, 13000);
        assert(!in_vec(set, "STRATA_HC_Q8_Q4") && std::string(std::getenv("STRATA_HC_Q8_Q4")) == "0");
        assert(!in_vec(set, "STRATA_PF_MXFP8") && std::string(std::getenv("STRATA_PF_MXFP8")) == "0");
        assert(!in_vec(set, "STRATA_DENSE_I8_TC_Q8_ONLY") && std::string(std::getenv("STRATA_DENSE_I8_TC_Q8_ONLY")) == "0");
        assert(!in_vec(set, "STRATA_QSA_SPLIT_ATTN") && std::string(std::getenv("STRATA_QSA_SPLIT_ATTN")) == "1");
        assert(in_vec(set, "STRATA_PF_R16") && std::string(std::getenv("STRATA_PF_R16")) == "1");
        assert(in_vec(set, "STRATA_PF_DM16") && std::string(std::getenv("STRATA_PF_DM16")) == "1");
        assert(in_vec(set, "STRATA_PROMPT_ATTN_P2") && std::string(std::getenv("STRATA_PROMPT_ATTN_P2")) == "3");
        assert(in_vec(set, "STRATA_DENSE_I8_TC_MIN_T") && std::string(std::getenv("STRATA_DENSE_I8_TC_MIN_T")) == "5");
        assert(in_vec(set, "STRATA_PF_MXFP8_MOE") && std::string(std::getenv("STRATA_PF_MXFP8_MOE")) == "1");
        unset_all_test_env();
    }

    std::printf("nv8211_rule_test: ok\n");
    return 0;
}
