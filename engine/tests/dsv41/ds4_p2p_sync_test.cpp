#include "ds4_p2p_sync.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::sync;
    CHECK(seq_reached(10u, 10u), "exact seq reached");
    CHECK(seq_reached(11u, 10u), "newer seq reached");
    CHECK(!seq_reached(9u, 10u), "older seq not reached");
    CHECK(seq_reached(0u, 0xffffffffu), "u32 wrap-around forward");
    CHECK(!seq_reached(0xffffffffu, 0u), "u32 wrap-around backward");

    CHECK(ptx_rel_acq_supported(70, false, false), "SM70 CUDA uses PTX release/acquire");
    CHECK(ptx_rel_acq_supported(90, false, false), "SM90 CUDA uses PTX release/acquire");
    CHECK(!ptx_rel_acq_supported(61, false, false), "SM61 Pascal falls back to __threadfence_system");
    CHECK(!ptx_rel_acq_supported(70, true, false), "HIP falls back to __threadfence_system");
    CHECK(!ptx_rel_acq_supported(70, false, true), "Metal falls back to __threadfence_system");

    if (g_fail == 0) {
        std::printf("ds4_p2p_sync_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
