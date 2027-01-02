#include "ds4_vec_router.hpp"

#include <cstdio>

static int g_fail = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_fail; } \
} while (0)

int main() {
    using namespace strata::ds4::vec;
    alignas(16) float buf_a[16] = {};
    alignas(16) float buf_b[16] = {};
    alignas(16) float buf_c[16] = {};
    const float* mis = buf_a + 1;

    CHECK(can_use_f4_1d(5120, buf_a, buf_b, buf_c), "aligned 5120 swiglu uses float4");
    CHECK(!can_use_f4_1d(5122, buf_a, buf_b, buf_c), "non-multiple-of-4 falls back to scalar");
    CHECK(!can_use_f4_1d(5120, mis, buf_b, buf_c), "unaligned pointer falls back to scalar");

    CHECK(can_use_hc_post_f4(4, 5120, buf_a, buf_b, buf_c), "hc==4 dim==5120 uses hc_post_f4_hc4");
    CHECK(!can_use_hc_post_f4(2, 5120, buf_a, buf_b, buf_c), "hc!=4 falls back to scalar");
    CHECK(can_use_hc_mean_f4(4, 5120, 5120, buf_a, buf_b), "hc==4 aligned uses hc_mean_f4_hc4");
    CHECK(!can_use_hc_mean_f4(4, 5120, 5122, buf_a, buf_b), "misaligned out_stride falls back");

    CHECK(can_use_mx_combine_f4(5120, 5120, 5120, buf_a, buf_b, buf_c, buf_a), "aligned mx_combine uses float4");
    CHECK(can_use_mx_combine_f4(5120, 5120, 0, buf_a, buf_b, nullptr, nullptr), "null optional ptrs still allow float4");
    CHECK(!can_use_mx_combine_f4(5120, 5120, 5122, buf_a, buf_b, buf_c, nullptr), "misaligned cpu_stride falls back");
    CHECK(!can_use_mx_combine_f4(5120, 5120, 5120, buf_a, buf_b, nullptr, mis), "misaligned sh_out falls back");

    CHECK(can_use_route_warp384(384, 8, 64), "DeepSeek-V4.1 trunk (384, 8) uses route_warp384");
    CHECK(can_use_route_warp384(128, 3, 1), "DSpark drafter (128, 3) uses route_warp384");
    CHECK(!can_use_route_warp384(512, 8, 1), "n>384 falls back to route_kernel");
    CHECK(!can_use_route_warp384(384, 9, 1), "k>8 falls back to route_kernel");

    if (g_fail == 0) {
        std::printf("ds4_vec_router_test: ALL PASS\n");
        return 0;
    }
    return 1;
}
