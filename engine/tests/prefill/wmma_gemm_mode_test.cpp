// tests/prefill/wmma_gemm_mode_test.cpp - STRATA_WMMA_GEMM modes (include/strata/prefill/wmma_gemm_mode.hpp): the value text to the mode, and which prompt
// lengths take the WMMA GEMM in each.  Unset, empty and "0" must stay Off and every other text except "auto" must stay On for every T (the behaviour before
// "auto" existed).  Header-only, no GPU.
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#include "strata/prefill/wmma_gemm_mode.hpp"

using strata::prefill::WmmaGemmMode;
using strata::prefill::wmma_gemm_mode_from_env;
using strata::prefill::wmma_gemm_takes;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    // the text of the variable
    CHECK(wmma_gemm_mode_from_env(nullptr) == WmmaGemmMode::Off);
    CHECK(wmma_gemm_mode_from_env("") == WmmaGemmMode::Off);
    CHECK(wmma_gemm_mode_from_env("0") == WmmaGemmMode::Off);
    CHECK(wmma_gemm_mode_from_env("1") == WmmaGemmMode::On);
    CHECK(wmma_gemm_mode_from_env("yes") == WmmaGemmMode::On);
    CHECK(wmma_gemm_mode_from_env("01") == WmmaGemmMode::Off);   // first character '0': off, as the old test v[0] != '0'
    CHECK(wmma_gemm_mode_from_env("auto") == WmmaGemmMode::Auto);
    CHECK(wmma_gemm_mode_from_env("AUTO") == WmmaGemmMode::On);   // only the exact text "auto" is the new mode
    CHECK(wmma_gemm_mode_from_env("auto ") == WmmaGemmMode::On);

    // Off and On do not depend on T; the previous rule was exactly this (wmma_on)
    for (int64_t T : std::initializer_list<int64_t>{1, 15, 16, 255, 256, 257, 512, 4096, 65536, (int64_t) 1 << 30}) {
        CHECK(!wmma_gemm_takes(WmmaGemmMode::Off, T));
        CHECK(wmma_gemm_takes(WmmaGemmMode::On, T));
    }
    // Auto: T <= 256 only, both sides of the limit
    CHECK(wmma_gemm_takes(WmmaGemmMode::Auto, 16));
    CHECK(wmma_gemm_takes(WmmaGemmMode::Auto, 255));
    CHECK(wmma_gemm_takes(WmmaGemmMode::Auto, 256));
    CHECK(!wmma_gemm_takes(WmmaGemmMode::Auto, 257));
    CHECK(!wmma_gemm_takes(WmmaGemmMode::Auto, 4096));
    CHECK(!wmma_gemm_takes(WmmaGemmMode::Auto, (int64_t) 1 << 30));

    if (failed) { std::fprintf(stderr, "%d failed\n", failed); return 1; }
    std::printf("wmma_gemm_mode_test: ok\n");
    return 0;
}
