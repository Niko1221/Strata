// src/core/gfx12_extra_test.cpp - the gfx12 extra defaults (gfx12_extra.hpp) and their off switches (no GPU needed).
#include "strata/core/arch_defaults.hpp"
#include "strata/core/gfx12_chunk.hpp"
#include "strata/core/gfx12_extra.hpp"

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
static bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t) if (kv.first == k && kv.second == v) return true;
    return false;
}

int main() {
    using namespace strata::core;
    unset("STRATA_GFX12_DEFAULTS");
    unset("STRATA_DEFAULTS");
    unset("STRATA_HEAD_MIX_MULTI");
    // the exact extra: gfx12 only
    CHECK(has(gfx12_exact_extra_env("gfx1201"), "STRATA_HEAD_MIX_MULTI", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1200:xnack-"), "STRATA_HEAD_MIX_MULTI", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "gfx1010", "", "gfx12010"}) CHECK(gfx12_exact_extra_env(other).empty());
    CHECK(gfx12_exact_extra_env(nullptr).empty());
    // the off switches
    put("STRATA_GFX12_DEFAULTS", "0");
    CHECK(gfx12_exact_extra_env("gfx1201").empty());
    unset("STRATA_GFX12_DEFAULTS");
    CHECK(gfx12_exact_extra_env("gfx1201", true).empty());     // STRATA_DEFAULTS=026
    CHECK(!gfx12_exact_extra_env("gfx1201", false).empty());
    // apply: sets it, keeps a value the user set, does nothing off gfx12 or with the switch off
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") != nullptr && std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "1");
    unset("STRATA_HEAD_MIX_MULTI");
    put("STRATA_HEAD_MIX_MULTI", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_HEAD_MIX_MULTI")) == "0");
    unset("STRATA_HEAD_MIX_MULTI");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_HEAD_MIX_MULTI") == nullptr);
    // the value-changing default (separate commit): gfx12 only, the same off switches, and the user's own setting wins
    unset("STRATA_GFX12_DEFAULTS"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_SELECT_WMMA", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_SELECT_ALT_MIN_TOKENS", "28672"));
    CHECK(gfx12_value_changing_env("gfx1201", true).empty());
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(gfx12_value_changing_env(other, false).empty());
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") != nullptr && std::string(std::getenv("STRATA_SELECT_WMMA")) == "1");
    CHECK(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") != nullptr && std::string(std::getenv("STRATA_SELECT_ALT_MIN_TOKENS")) == "28672");
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_SELECT_WMMA", "0");   // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_SELECT_WMMA")) == "0");
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr);
    // STRATA_MMQ_KQ (the K-quant experts' prompt products on MMQ): Linux gfx12 only, the same off switches, the user's own value wins
    unset("STRATA_GFX12_DEFAULTS"); unset("STRATA_DEFAULTS"); unset("STRATA_MMQ_KQ");
#if defined(_WIN32)
    CHECK(!has(gfx12_value_changing_env("gfx1201", false), "STRATA_MMQ_KQ", "1"));
#else
    CHECK(has(gfx12_value_changing_env("gfx1201", false), "STRATA_MMQ_KQ", "1"));
    CHECK(has(gfx12_value_changing_env("gfx1200:xnack-", false), "STRATA_MMQ_KQ", "1"));
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) CHECK(!has(gfx12_value_changing_env(other, false), "STRATA_MMQ_KQ", "1"));
    CHECK(!has(gfx12_value_changing_env("gfx1201", true), "STRATA_MMQ_KQ", "1"));     // STRATA_DEFAULTS=026
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") != nullptr && std::string(std::getenv("STRATA_MMQ_KQ")) == "1");
    unset("STRATA_MMQ_KQ"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_MMQ_KQ", "0");                                                           // the off switch
    apply_arch_defaults("gfx1201", false);
    CHECK(std::string(std::getenv("STRATA_MMQ_KQ")) == "0");
    unset("STRATA_MMQ_KQ"); unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    apply_arch_defaults("gfx1030", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_MMQ_KQ") == nullptr);
    unset("STRATA_GFX12_DEFAULTS");
#endif
    unset("STRATA_SELECT_WMMA"); unset("STRATA_SELECT_ALT_MIN_TOKENS");
    put("STRATA_GFX12_DEFAULTS", "0");
    apply_arch_defaults("gfx1201", false);
    CHECK(std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_ALT_MIN_TOKENS") == nullptr);
    // the gfx12 prompt-chunk ceiling of a bare --prefill auto (gfx12_chunk.hpp): 32768 by default, 16384 with STRATA_GFX12_CHUNK=16, none with =0,
    // and the RAM guard steps 32768 -> 16384 -> 8192
    CHECK(gfx12_chunk_ceiling(nullptr) == 32768);
    CHECK(gfx12_chunk_ceiling("1") == 32768);
    CHECK(gfx12_chunk_ceiling("16") == 16384);
    CHECK(gfx12_chunk_ceiling("0") == 0);
    CHECK(gfx12_chunk_step_down(32768) == 16384);
    CHECK(gfx12_chunk_step_down(16384) == 8192);
    CHECK(gfx12_chunk_step_down(12288) == 8192);
    // #6687: STRATA_PREFILL_RAM_RESERVE_MIB override and resident vs non-resident defaults
    CHECK(prefill_ram_reserve_mib(nullptr, true) == 6144);
    CHECK(prefill_ram_reserve_mib(nullptr, false) == 3072);
    CHECK(prefill_ram_reserve_mib("2048", true) == 2048);
    CHECK(prefill_ram_reserve_mib("0", false) == 0);
    CHECK(prefill_ram_reserve_mib("-100", false) == 3072);
    CHECK(prefill_ram_reserve_mib("bad", true) == 6144);
    // #6687: without pinned experts the guard counts half of the extra loan (measured 0.46 GiB and 3.95 GiB against 11.3 and 9.4 GiB counted); pinned: all of it
    CHECK(prefill_loan_ram_mib(9371, false) == 4685);
    CHECK(prefill_loan_ram_mib(9371, true) == 9371);
    CHECK(prefill_loan_ram_mib(0, false) == 0);
    CHECK(prefill_loan_ram_mib(1, false) == 0);
    // the report's host (7,830 MiB available, 0 MiB pinned, reserve 3,072): 32768 needs 4,685 + 3,072 = 7,757 and fits; with the old full count 12,443 it stepped down twice
    CHECK(7830 >= prefill_loan_ram_mib(9371, false) + prefill_ram_reserve_mib(nullptr, false));
    CHECK(7830 < 9371 + prefill_ram_reserve_mib(nullptr, false));
    // Linux gfx12 exact decode extras (STRATA_ROUTE_WIN always; STRATA_Q8_PACKED only >= 22 GiB VRAM) and parallel batch-slot stack (batch_slots >= 2)
    unset("STRATA_GFX12_DEFAULTS"); unset("STRATA_DEFAULTS");
    unset("STRATA_ROUTE_WIN"); unset("STRATA_Q8_PACKED");
    constexpr uint64_t k16GiB = 16ull << 30;
    constexpr uint64_t k24GiB = 24ull << 30;
    constexpr uint64_t k32GiB = 32ull << 30;
    CHECK(has(gfx12_exact_extra_env("gfx1201", false, true, k32GiB), "STRATA_ROUTE_WIN", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201", false, true, k32GiB), "STRATA_Q8_PACKED", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201", false, true, k24GiB), "STRATA_Q8_PACKED", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1200", false, true, k16GiB), "STRATA_ROUTE_WIN", "1"));
    CHECK(!has(gfx12_exact_extra_env("gfx1200", false, true, k16GiB), "STRATA_Q8_PACKED", "1"));
    CHECK(has(gfx12_exact_extra_env("gfx1201", false, true, 0), "STRATA_ROUTE_WIN", "1"));
    CHECK(!has(gfx12_exact_extra_env("gfx1201", false, true, 0), "STRATA_Q8_PACKED", "1"));
    CHECK(!has(gfx12_exact_extra_env("gfx1201", false, false, k32GiB), "STRATA_ROUTE_WIN", "1"));
    CHECK(!has(gfx12_exact_extra_env("gfx1201", false, false, k32GiB), "STRATA_Q8_PACKED", "1"));
    CHECK(gfx12_exact_extra_env("gfx1201", true, true, k32GiB).empty());
    CHECK(gfx12_parallel_env("gfx1201", 4, false, true).size() == 9);
    CHECK(gfx12_parallel_env("gfx1200:sramecc-:xnack-", 2, false, true).size() == 9);
    CHECK(gfx12_parallel_env("gfx1201", 1, false, true).empty());
    CHECK(gfx12_parallel_env("gfx1201", 0, false, true).empty());
    CHECK(gfx12_parallel_env("gfx1201", 4, false, false).empty());
    CHECK(gfx12_parallel_env("gfx1201", 4, true, true).empty());
    for (const char* other : {"gfx1100", "gfx1151", "gfx1030", "gfx906", "", "gfx12010"}) {
        CHECK(gfx12_parallel_env(other, 4, false, true).empty());
    }
    put("STRATA_GFX12_DEFAULTS", "0");
    CHECK(gfx12_parallel_env("gfx1201", 4, false, true).empty());
    unset("STRATA_GFX12_DEFAULTS");
#if !defined(_WIN32)
    for (const auto& kv : gfx12_parallel_env("gfx1201", 4, false, true)) unset(kv.first.c_str());
    put("STRATA_ROUTE_WIN", "0");
    put("STRATA_CKPT_POOL", "0");
    apply_arch_defaults("gfx1201", false, 4, true, k32GiB);
    CHECK(std::string(std::getenv("STRATA_ROUTE_WIN")) == "0");
    CHECK(std::getenv("STRATA_Q8_PACKED") != nullptr && std::string(std::getenv("STRATA_Q8_PACKED")) == "1");
    CHECK(std::string(std::getenv("STRATA_CKPT_POOL")) == "0");
    CHECK(std::getenv("STRATA_QSA_SLOTS") != nullptr && std::string(std::getenv("STRATA_QSA_SLOTS")) == "1");
    CHECK(std::getenv("STRATA_BATCH_SELF_COMMIT") != nullptr && std::string(std::getenv("STRATA_BATCH_SELF_COMMIT")) == "1");
    unset("STRATA_ROUTE_WIN"); unset("STRATA_Q8_PACKED");
    for (const auto& kv : gfx12_parallel_env("gfx1201", 4, false, true)) unset(kv.first.c_str());
    apply_arch_defaults("gfx1200", false, 4, true, k16GiB);
    CHECK(std::getenv("STRATA_ROUTE_WIN") != nullptr && std::string(std::getenv("STRATA_ROUTE_WIN")) == "1");
    CHECK(std::getenv("STRATA_Q8_PACKED") == nullptr);
    CHECK(std::getenv("STRATA_QSA_SLOTS") != nullptr && std::string(std::getenv("STRATA_QSA_SLOTS")) == "1");
    unset("STRATA_ROUTE_WIN"); unset("STRATA_Q8_PACKED");
    for (const auto& kv : gfx12_parallel_env("gfx1201", 4, false, true)) unset(kv.first.c_str());
    apply_arch_defaults("gfx1201", false, 1, true, k32GiB);
    CHECK(std::getenv("STRATA_QSA_SLOTS") == nullptr);
    unset("STRATA_ROUTE_WIN"); unset("STRATA_Q8_PACKED");
#endif
    if (fails == 0) std::printf("gfx12_extra_test: OK\n");
    return fails == 0 ? 0 : 1;
}
