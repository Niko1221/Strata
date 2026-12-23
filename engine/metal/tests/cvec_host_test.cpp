// metal/tests/cvec_host_test.cpp - host-side unit test for Metal control-vector state (src/engine/cvec.cpp).
// Uses an NDEBUG-safe CHECK macro so all assertions execute in Release builds as well.
#include "strata/kernels/cvec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace strata::metal_engine {
void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr);
uint64_t metal_cvec_gen();
}  // namespace strata::metal_engine

static int g_checks = 0;
#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "cvec_host_test FAILED at line %d: %s\n", __LINE__, #expr);        \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

int main() {
    using namespace strata::kernels;
    std::string err;
    constexpr int L = 48, N = 2560, HC = 4;
    std::vector<float> d((size_t) L * N, 0.0f), s((size_t) L, 0.0f);
    for (int l = 4; l <= 44; ++l) {
        d[(size_t) l * N] = 1.0f;
        s[(size_t) l] = 1.0f;
    }

    CHECK(!cvec().loaded());
    CHECK(!cvec_enabled());
    // Reject bad table sizes, invalid mode, invalid range, non-finite scale
    CHECK(!cvec_upload({}, s, 0, 4, 44, N, HC, err));
    CHECK(!cvec_upload(d, s, 2, 4, 44, N, HC, err));
    CHECK(!cvec_upload(d, s, 0, 0, 44, N, HC, err));
    {
        auto bad_s = s;
        bad_s[10] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!cvec_upload(d, bad_s, 0, 4, 44, N, HC, err));
    }

    CHECK(cvec_upload(d, s, 0, 4, 44, N, HC, err));
    const uint64_t g1 = strata::metal_engine::metal_cvec_gen();
    CHECK(g1 == 1);
    CHECK(cvec().loaded());
    CHECK(cvec_enabled());
    CHECK(cvec_replicate(err));
    for (int l = 0; l < L; ++l) CHECK(cvec().covers(l) == (l >= 4 && l <= 44));

    const float *dir = nullptr, *scale = nullptr;
    const int* on = nullptr;
    CHECK(cvec_tables(&dir, &scale, &on) && *on == 1 && dir[4 * N] == 1.0f && scale[44] == 1.0f);

    // Mirror to simulated unified-memory GPU buffers and toggle enable
    int gpu_on = 0;
    std::vector<float> gpu_s((size_t) L, 0.0f);
    strata::metal_engine::metal_cvec_bind(&gpu_on, gpu_s.data());
    CHECK(gpu_on == 1 && gpu_s[4] == 1.0f && gpu_s[0] == 0.0f);
    cvec_set_enabled(false);
    CHECK(!*on && !cvec_enabled() && gpu_on == 0);
    cvec_set_enabled(true);
    CHECK(*on && cvec_enabled() && gpu_on == 1);

    // Replacement upload (required by cvec_parity) bumps generation and updates tables
    std::vector<float> d2((size_t) L * N, 0.0f), s2((size_t) L, 0.0f);
    d2[8 * N + 3] = 2.5f;
    s2[8] = 1.0f;
    CHECK(cvec_upload(d2, s2, 1, 8, 8, N, HC, err));
    CHECK(strata::metal_engine::metal_cvec_gen() == g1 + 1);
    CHECK(cvec().mode == 1 && cvec().covers(8) && !cvec().covers(4));
    CHECK(gpu_on == 1 && gpu_s[8] == 1.0f && gpu_s[4] == 0.0f);

    strata::metal_engine::metal_cvec_bind(nullptr, nullptr);
    std::printf("cvec_host_test: %d checks PASSED\n", g_checks);
    return 0;
}
