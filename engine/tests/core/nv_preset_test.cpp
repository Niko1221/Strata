// Exercise the q4_lite CUDA policy on a host, without loading a model or querying a GPU.
#include "strata/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::core;

static void env(const char* key, const char* value = nullptr) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1);
    else unsetenv(key);
#endif
}

static int failures;
#define CHECK(expr) do { if (!(expr)) { std::printf("FAIL line %d: %s\n", __LINE__, #expr); ++failures; } } while (0)

int main(int argc, char**) {
    // q4_opt_enabled caches its first read. Run the disabled case in a separate process.
    const bool disabled = argc > 1;
    env("STRATA_Q4_OPT", disabled ? "0" : "1");
    for (const char* key : {"STRATA_DEFAULTS", "STRATA_EMULATE_CC", "STRATA_Q4_ARCH", "STRATA_Q4_ARCH_EXACT",
                            "STRATA_EXACT", "STRATA_SM86_PERF", "STRATA_SM89_PERF", "STRATA_SM120_PERF",
                            "STRATA_GDN_W64_PIPE", "STRATA_PF_DM16", "STRATA_PF_R16", "STRATA_IQ3_SH9"})
        env(key);

    for (int cc : {80, 86, 89, 90, 100, 120, 121}) {
        const auto table = [cc](bool old = false) { return nv_default_env(cc / 10, cc % 10, old, 24ull << 30); };
        env("STRATA_PERF_DEFAULTS");
        env("STRATA_TIER2_FAST");
        const auto base = table(), old = table(true);
        auto perf = base;
        if (!disabled && (cc == 86 || cc == 89 || cc == 120)) {
            perf.insert(perf.end(), {{"STRATA_GDN_W64_PIPE", "12"}, {"STRATA_DF2_KV_FUSE", "1"},
                                     {"STRATA_IQ3_SH9", "1"}, {"STRATA_ROUTER_FUSED", "1"}});
            if (cc == 120) perf.emplace_back("STRATA_HC_Q8_UP_FAST", "1");
        }
        auto fast = perf;
        if (perf != base) fast.insert(fast.end(), {{"STRATA_PF_R16", "1"}, {"STRATA_PF_DM16", "1"}});

        env("STRATA_PERF_DEFAULTS", "1");
        CHECK(table() == perf);
        env("STRATA_TIER2_FAST", "1");
        CHECK(table() == fast);
        CHECK(table(true) == old);
        env("STRATA_PERF_DEFAULTS", "0");
        CHECK(table() == base);
        env("STRATA_PERF_DEFAULTS");
        CHECK(table() == fast);
        for (const char* key : {"STRATA_EXACT", "STRATA_Q4_ARCH_EXACT"}) {
            env(key, "1");
            CHECK(table() == base);
            env("STRATA_PERF_DEFAULTS", "1");
            CHECK(table() == perf);
            env("STRATA_PERF_DEFAULTS");
            env(key);
        }
        if (cc == 86 || cc == 89 || cc == 120) {
            const char* key = cc == 86 ? "STRATA_SM86_PERF" : cc == 89 ? "STRATA_SM89_PERF" : "STRATA_SM120_PERF";
            env(key, "0");
            CHECK(table().empty());
            env(key);
        }
        env("STRATA_TIER2_FAST", "10");
        CHECK(table() == base);
        env("STRATA_PERF_DEFAULTS", "yes");
        CHECK(table() == base);
    }
    env("STRATA_PERF_DEFAULTS");
    env("STRATA_TIER2_FAST", "1");
    env("STRATA_GDN_W64_PIPE", "4");
    env("STRATA_PF_DM16", "0");
    apply_nv_defaults(8, 6);
    const auto value = [](const char* key) {
        const char* v = std::getenv(key);
        return std::string(v ? v : "");
    };
    CHECK(value("STRATA_GDN_W64_PIPE") == "4");
    CHECK(value("STRATA_PF_DM16") == "0");
    CHECK(value("STRATA_PF_R16") == (disabled ? "" : "1"));
    CHECK(value("STRATA_IQ3_SH9") == (disabled ? "" : "1"));
    CHECK(apply_nv_defaults(8, 6).empty());
    return failures ? 1 : 0;
}
