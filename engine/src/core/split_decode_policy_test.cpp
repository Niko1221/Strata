// src/core/split_decode_policy_test.cpp - CPU unit tests for opt-in multi-GPU layer-split decode gates.
#include "strata/core/split_decode_policy.hpp"

#include <cstdio>

namespace {
int g_fails = 0;
#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            ++g_fails;                                                                          \
        }                                                                                       \
    } while (0)
}  // namespace

int main() {
    using namespace strata::core;

    // Default path stays off when opt-in env vars are unset or 0.
    CHECK(!split_commit_async_allowed(true, false, 0, false, nullptr, nullptr));
    CHECK(!split_commit_async_allowed(true, false, 0, false, "0", nullptr));
    CHECK(split_commit_async_allowed(true, false, 0, false, "1", nullptr));
    // STRATA_COMMIT_SYNC always overrides.
    CHECK(!split_commit_async_allowed(true, false, 0, false, "1", "1"));
    CHECK(!split_commit_async_allowed(true, false, 0, false, "1", ""));
    // Guards: single GPU, same-device split, pipelined windows, cyclic loop split.
    CHECK(!split_commit_async_allowed(false, false, 0, false, "1", nullptr));
    CHECK(!split_commit_async_allowed(true, true, 0, false, "1", nullptr));
    CHECK(!split_commit_async_allowed(true, false, 2, false, "1", nullptr));
    CHECK(!split_commit_async_allowed(true, false, 0, true, "1", nullptr));

    SplitDeviceHitsConfig base{};
    base.multi_gpu = true;
    base.all_stages_have_cache = true;
    base.all_stages_pcie_zero = true;

    // Default path stays off unless both opt-in flags are set.
    CHECK(!split_device_hits_env_on(nullptr, nullptr));
    CHECK(!split_device_hits_env_on(nullptr, "1"));
    CHECK(!split_device_hits_env_on("1", nullptr));
    CHECK(!split_device_hits_env_on("1", "0"));
    CHECK(!split_device_hits_env_on("0", "1"));
    CHECK(split_device_hits_env_on("1", "1"));

    CHECK(!split_device_hits_allowed(base, nullptr, "1"));
    CHECK(split_device_hits_allowed(base, "1", "1"));

    auto check_blocked = [&](auto mut) {
        SplitDeviceHitsConfig c = base;
        mut(c);
        CHECK(!split_device_hits_allowed(c, "1", "1"));
    };
    check_blocked([](auto& c) { c.multi_gpu = false; });
    check_blocked([](auto& c) { c.all_stages_have_cache = false; });
    check_blocked([](auto& c) { c.spec_split = true; });
    check_blocked([](auto& c) { c.peer = true; });
    check_blocked([](auto& c) { c.remote_opt = true; });
    check_blocked([](auto& c) { c.remote_count = 1; });
    check_blocked([](auto& c) { c.adapt_async = true; });
    check_blocked([](auto& c) { c.pipeline_windows = 2; });
    check_blocked([](auto& c) { c.batch = 2; });
    check_blocked([](auto& c) { c.adapt_overlap = true; });
    check_blocked([](auto& c) { c.cyclic = true; });
    check_blocked([](auto& c) { c.pcie_auto = true; });
    check_blocked([](auto& c) { c.all_stages_pcie_zero = false; });
    check_blocked([](auto& c) { c.fs_swap = true; });
    check_blocked([](auto& c) { c.pcie_balance = true; });

    if (g_fails == 0) std::printf("split_decode_policy_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
