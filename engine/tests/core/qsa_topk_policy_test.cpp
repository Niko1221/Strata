// Host-only checks for the verifier's graph selection. qsa_topk_parity checks the device's selected ids.
#include "strata/core/qsa_topk_policy.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
void check(bool value, const char* description) {
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
}  // namespace

int main() {
    check(qsa_split_device(8, 9, 0) && qsa_split_device(8, 9, 128), "Ada does not need an SM count");
    check(qsa_split_device(8, 6, 68), "68-SM Ampere");
    check(!qsa_split_device(8, 6, 0) && !qsa_split_device(8, 6, 67) && !qsa_split_device(8, 6, 69),
          "other or unknown Ampere SM counts");
    check(!qsa_split_device(8, 0, 68) && !qsa_split_device(7, 6, 68) && !qsa_split_device(9, 0, 68),
          "the SM count alone does not qualify a device");

    constexpr int64_t capacity = 131072;
    const char* invalid[] = {nullptr, "", "0", "-1", "1024k", " 65536", "131073", "9223372036854775808"};
    for (const char* value : invalid)
        check(qsa_split_threshold(value, capacity, nullptr, nullptr, false) == 0, "unset or invalid threshold");
    check(qsa_split_threshold("131072", capacity, nullptr, nullptr, false) == capacity, "threshold at capacity");
    check(qsa_split_threshold("65536", capacity, "0", nullptr, false) == 0, "split pinned off");
    check(qsa_split_threshold("65536", capacity, "1", nullptr, false) == 0, "split pinned on");
    check(qsa_split_threshold("65536", capacity, nullptr, "1", false) == 0, "reference kernel wins");
    check(qsa_split_threshold("65536", capacity, nullptr, nullptr, true) == 0, "long select wins");

    const int64_t at = qsa_split_threshold("65536", capacity, nullptr, nullptr, false);
    check(at == 65536, "valid threshold");
    check(!qsa_use_split_graph(0, capacity - 1, 1), "off by default");
    check(!qsa_use_split_graph(at, at - 17, 16), "last cell below threshold");
    check(qsa_use_split_graph(at, at - 16, 16), "16 rows reach threshold exactly");
    check(!qsa_use_split_graph(at, at - 16, 17), "17 rows keep the original graph above threshold");
    check(qsa_use_split_graph(at, capacity - 1, 1), "single-row decode above threshold");
    check(!qsa_use_split_graph(at, 0, 1), "return to a short context");
    check(!qsa_use_split_graph(at, capacity - 8, 8, true), "tree verification uses the original graph");
    check(!qsa_use_split_graph(at, capacity, 0), "empty window");
    check(qsa_use_split_graph(49152, 999992, 8), "million-cell decode");
    check(!qsa_use_split_graph(49152, 999983, 17), "wide window stays ordinary even if recorded in groups");
    using strata::kernels::qsa_split_capacity;
    check(!qsa_split_capacity(16383) && qsa_split_capacity(16384), "minimum split capacity");
    check(qsa_split_capacity(1048576) && !qsa_split_capacity(1048577), "split scratch capacity");
    std::puts("qsa_topk_policy_test: PASS");
    return 0;
}
