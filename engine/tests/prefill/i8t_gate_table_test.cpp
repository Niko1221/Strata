// Host-only table test for the tile-6 gate (strata::kernels::i8t_allowed / i8t_takes), PR-1 "Fallback selection" row.
// One row = (card, gu type, d type, shape, build, env) -> selected path.  No GPU, no model, no env mutation.
// Only sm_86 + a measured format pair (i8t_pair: IQ4_XS / Q4_K, Q4_K / Q4_K, Q4_K / Q6_K, Q4_K / Q5_K, Q5_K / Q6_K, IQ3_S / Q4_K, Q6_K / Q6_K) + 2048 x 512 + the q4_lite build ever selects tile 6;
// STRATA_I8_MMA=0 wins, STRATA_I8_TM=6 forces it only where allowed, every other row keeps the stock tiles.  The down projection takes tile 6
// with its gate/up (i8t_down_takes) on every measured pair.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "strata/kernels/i8_expert_rule.hpp"

using namespace strata::kernels;

namespace {

struct Row {
    const char* cc;       // device compute capability, or "HIP" (HIP is never sm_86)
    int gu;               // gate/up type
    int d;                // down type
    std::int64_t embd, ff;
    bool q4_opt;          // the q4_lite build with STRATA_Q4_OPT enabled
    int mma;              // STRATA_I8_MMA state: -1 unset, 0 off, 1 on
    int tm;               // STRATA_I8_TM request: 0 none, 4 other tile, 6 tile 6
    std::int64_t avg;     // entries an expert on average
    bool expect_tile6;
};

const Row rows[] = {
    // the measured configuration: default from kI8tMinAvg entries, switches only within it
    {"8.6", 23, 12, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 23, 12, 2048, 512, true, -1, 0, kI8tMinAvg - 1, false},
    {"8.6", 23, 12, 2048, 512, true, 1, 0, kI8tMinAvg, true},   // =1 is the default where allowed, not a force
    {"8.6", 23, 12, 2048, 512, true, 0, 0, 4096, false},
    {"8.6", 23, 12, 2048, 512, true, 0, 6, 4096, false},
    {"8.6", 23, 12, 2048, 512, true, -1, 6, 1, true},
    {"8.6", 23, 12, 2048, 512, true, -1, 4, 4096, false},
    // other cards, including other sm_80+ cards and HIP: never, opt-in included
    {"8.0", 23, 12, 2048, 512, true, -1, 0, 4096, false},
    {"8.0", 23, 12, 2048, 512, true, 1, 0, 4096, false},
    {"8.0", 23, 12, 2048, 512, true, -1, 6, 4096, false},
    {"8.9", 23, 12, 2048, 512, true, 1, 6, 4096, false},
    {"12.0", 23, 12, 2048, 512, true, 1, 6, 4096, false},
    {"7.5", 23, 12, 2048, 512, true, 1, 6, 4096, false},
    {"6.0", 23, 12, 2048, 512, true, 1, 6, 4096, false},
    {"HIP", 23, 12, 2048, 512, true, 1, 6, 4096, false},
    // ggml-org Q4_K_M: Q4_K / Q4_K and Q4_K / Q6_K, the measured configuration as above
    {"8.6", 12, 12, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 12, 14, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 12, 14, 2048, 512, true, 0, 0, 4096, false},
    {"8.6", 12, 14, 2048, 512, true, -1, 0, kI8tMinAvg - 1, false},
    {"8.0", 12, 12, 2048, 512, true, 1, 6, 4096, false},
    {"HIP", 12, 14, 2048, 512, true, 1, 6, 4096, false},
    {"8.6", 12, 14, 2048, 512, false, 1, 6, 4096, false},
    // Unsloth UD-Q4_K_XL: Q4_K / Q5_K and Q5_K / Q6_K (and Q4_K / Q6_K above)
    {"8.6", 12, 13, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 13, 14, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 13, 14, 2048, 512, true, 0, 0, 4096, false},
    {"8.9", 13, 14, 2048, 512, true, 1, 6, 4096, false},
    // Unsloth UD-Q3_K_XL: IQ3_S / Q4_K (and IQ4_XS / Q4_K above)
    {"8.6", 21, 12, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 21, 12, 2048, 512, true, 0, 0, 4096, false},
    {"8.0", 21, 12, 2048, 512, true, 1, 6, 4096, false},
    // Unsloth UD-Q5_K_XL: Q6_K / Q6_K (and Q5_K / Q6_K above)
    {"8.6", 14, 14, 2048, 512, true, -1, 0, kI8tMinAvg, true},
    {"8.6", 14, 14, 2048, 512, true, 0, 0, 4096, false},
    {"HIP", 14, 14, 2048, 512, true, 1, 6, 4096, false},
    // other formats and shapes: never, opt-in included
    {"8.6", 13, 13, 2048, 512, true, 1, 6, 4096, false},   // Q5_K / Q5_K (no such layer measured)
    {"8.6", 14, 12, 2048, 512, true, 1, 6, 4096, false},   // Q6_K / Q4_K (no such layer measured)
    {"8.6", 23, 8, 2048, 512, true, 1, 6, 4096, false},    // Q8_0 down
    {"8.6", 21, 20, 2048, 512, true, 1, 6, 4096, false},   // IQ3_S / IQ4_NL
    {"8.6", 18, 12, 2048, 512, true, 1, 6, 4096, false},   // IQ3_XXS / Q4_K (not measured)
    {"8.6", 23, 12, 2560, 640, true, 1, 6, 4096, false},   // Flash-Next's shape
    {"8.6", 23, 12, 2048, 768, true, 1, 6, 4096, false},
    // another build, or STRATA_Q4_OPT=0 at run time: never
    {"8.6", 23, 12, 2048, 512, false, -1, 0, 4096, false},
    {"8.6", 23, 12, 2048, 512, false, 1, 6, 4096, false},
};

const char* mma_name(int v) { return v < 0 ? "unset" : v == 0 ? "0" : "1"; }
const char* tm_name(int v) { return v == 0 ? "unset" : v == 6 ? "6" : "4"; }

}  // namespace

int main() {
    int failed = 0;
    std::printf("| cc | gu | d | shape | build | env | selected |\n");
    std::printf("|---|---:|---:|---|---|---|---|\n");
    for (const Row& r : rows) {
        const bool sm86 = std::strcmp(r.cc, "8.6") == 0;
        const bool allowed = i8t_allowed(sm86, r.gu, r.d, r.embd, r.ff, r.q4_opt);
        const bool tile6 = allowed && i8t_takes(allowed, r.mma, r.tm, r.avg);
        if (tile6 != r.expect_tile6) {
            std::fprintf(stderr, "FAIL %s/%d/%d/%ldx%ld/q4_opt=%d/mma=%s/tm=%s/avg=%ld: got %d, want %d\n",
                         r.cc, r.gu, r.d, static_cast<long>(r.embd), static_cast<long>(r.ff), r.q4_opt ? 1 : 0,
                         mma_name(r.mma), tm_name(r.tm), static_cast<long>(r.avg), tile6 ? 1 : 0, r.expect_tile6 ? 1 : 0);
            ++failed;
        }
        std::printf("| %s | %d | %d | %ldx%ld | %s | I8_MMA=%s I8_TM=%s avg=%ld | %s |\n",
                    r.cc, r.gu, r.d, static_cast<long>(r.embd), static_cast<long>(r.ff),
                    r.q4_opt ? "q4_lite" : "other", mma_name(r.mma), tm_name(r.tm), static_cast<long>(r.avg),
                    tile6 ? "tile 6" : "stock");
    }
    // the down projection rides with its gate/up on every measured pair
    const int dpairs[][2] = {{23, 12}, {12, 12}, {12, 14}, {12, 13}, {13, 14}, {21, 12}, {14, 14}};
    for (const auto& p : dpairs)
        if (!i8t_down_takes(p[0], p[1])) {
            std::fprintf(stderr, "FAIL i8t_down_takes(%d, %d) = 0\n", p[0], p[1]);
            ++failed;
        }
    if (failed) {
        std::fprintf(stderr, "i8t_gate_table_test: %d row(s) failed\n", failed);
        return 1;
    }
    std::printf("i8t_gate_table_test: %zu rows passed\n", sizeof(rows) / sizeof(rows[0]));
    return 0;
}
