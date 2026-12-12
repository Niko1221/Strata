#include "strata/core/doorbell_res.hpp"
#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

}  // namespace

int main() {
    using strata::core::doorbell_res_ptr;
    const int32_t table[4] = {0, 1, -1, 2};
    for (const int32_t* base : {static_cast<const int32_t*>(nullptr), table}) {
        for (bool loop_on : {false, true}) {
            for (int pass : {-1, 0, 1, 2, 3}) {
                for (bool fetch_admit_active : {false, true}) {
                    const int32_t* got = doorbell_res_ptr(base, loop_on, pass, fetch_admit_active);
                    const bool force_publish = loop_on && pass > 0 && fetch_admit_active;
                    const int32_t* want = force_publish ? nullptr : base;
                    check(got == want, "doorbell_res_ptr mismatch");
                }
            }
        }
    }
    if (g_failures == 0) std::puts("doorbell_res_test: ok");
    return g_failures ? 1 : 0;
}
