#include "strata/kernels/hc_q8_fast_mode.hpp"

using strata::kernels::hc_q8_fast_rows;
static_assert(hc_q8_fast_rows(0, 1, 320, 8) == 1); // upstream T=1 default
static_assert(hc_q8_fast_rows(0, 4, 256, 8) == 4); // upstream multi-row default
static_assert(hc_q8_fast_rows(1, 4, 256, 8) == 1);
static_assert(hc_q8_fast_rows(2, 4, 320, 8) == 2);
static_assert(hc_q8_fast_rows(4, 1, 256, 8) == 4);
static_assert(hc_q8_fast_rows(3, 1, 256, 8) == 4);
static_assert(hc_q8_fast_rows(2, 4, 24, 8) == 4); // unsupported grouping falls back
int main() {}
