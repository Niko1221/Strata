// Cleanroom host unit test for ds4_marks YOCO inner-cost & marks_inside() sacrifice cap (zero GPU required).
//
// Compile & run standalone:
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Iengine/src/dsv41 engine/tests/dsv41/ds4_marks_test.cpp -o ds4_marks_test && ./ds4_marks_test

#include "ds4_marks.hpp"

#include <cstdio>
#include <vector>

namespace {

using namespace strata::ds4;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

static int test_marks_inside_yoco_cap() {
    // DeepSeek-V4.1-Flash exact YOCO horizon: yl=20, nl=40, win=128 -> yoco_keep = 20*127 + 128 = 2668.
    constexpr int kKeep = 2668;

    // 1. Large-VRAM GPU with auto-grown chunk=32768 must reject folding shared=2548 into a 28K or 22K cold prompt.
    const int c_28k_shared = yoco_inner_cost(28688, {2548}, kKeep);
    CHECK(c_28k_shared == 28688 - 2548 - kKeep, "28K cold with shared=2548 sacrifices 23472 YOCO rows");
    CHECK(!marks_inside_cost_ok(c_28k_shared, 32768), "chunk=32768 rejects folding shared=2548 on 28K prompt");

    const int c_28k_shared_tail = yoco_inner_cost(28688, {2548, 26500, 27500}, kKeep);
    CHECK(c_28k_shared_tail == 26500 - 2548 - kKeep, "shared + tail marks cost equals inner gap minus keep");
    CHECK(!marks_inside_cost_ok(c_28k_shared_tail, 32768), "chunk=32768 rejects shared+tail on 28K prompt");

    const int c_22k_shared = yoco_inner_cost(22399, {2548}, kKeep);
    CHECK(c_22k_shared == 22399 - 2548 - kKeep, "22.4K cold with shared=2548 sacrifices 17183 YOCO rows");
    CHECK(!marks_inside_cost_ok(c_22k_shared, 32768), "chunk=32768 rejects folding shared=2548 on 22.4K prompt");

    // 2. Tail-only marks within the final yoco_keep (2668) tokens sacrifice 0 YOCO rows and fold cleanly.
    CHECK(yoco_inner_cost(28688, {26500, 27500}, kKeep) == 0, "tail-only marks sacrifice 0 YOCO rows");
    CHECK(marks_inside_cost_ok(0, 32768), "zero-cost tail marks fold on chunk=32768");

    // 3. Short prompt (8K with shared=2548 -> cost 2784 <= 4096) folds cleanly without splitting feed().
    const int c_8k = yoco_inner_cost(8000, {2548}, kKeep);
    CHECK(c_8k == 8000 - 2548 - kKeep && marks_inside_cost_ok(c_8k, 32768), "8K prompt folds cleanly");

    // 4. Exact 4096 / 4097 cap boundary on large chunks (16384, 32768).
    CHECK(marks_inside_cost_ok(kMarksInsideMaxYocoCost, 32768), "4096 exact cap accepted on chunk=32768");
    CHECK(!marks_inside_cost_ok(kMarksInsideMaxYocoCost + 1, 32768), "4097 rejected on chunk=32768");
    CHECK(marks_inside_cost_ok(4096, 16384) && !marks_inside_cost_ok(4097, 16384), "chunk=16384 caps at 4096");

    // 5. Parity preserved when chunk <= 4096 (smaller GPUs keep exact chunk cap).
    CHECK(marks_inside_cost_ok(1024, 1024) && !marks_inside_cost_ok(1025, 1024), "chunk=1024 parity");
    CHECK(marks_inside_cost_ok(2048, 2048) && !marks_inside_cost_ok(2049, 2048), "chunk=2048 parity");
    CHECK(marks_inside_cost_ok(4096, 4096) && !marks_inside_cost_ok(4097, 4096), "chunk=4096 parity");

    // 6. Edge / invalid inputs.
    CHECK(yoco_inner_cost(28688, {}, kKeep) == 0, "empty rel has 0 cost");
    CHECK(yoco_inner_cost(28688, {2548}, 0) == 0, "yoco_keep=0 has 0 cost");
    CHECK(yoco_inner_cost(10000, {6309}, kKeep) == 0, "skip=1023 < yoco_min=1024 ignored");
    CHECK(yoco_inner_cost(10000, {6308}, kKeep) == 1024, "skip=1024 == yoco_min counted");
    CHECK(!marks_inside_cost_ok(0, 0) && !marks_inside_cost_ok(-1, 4096), "invalid chunk/cost rejected");
    return 0;
}

}  // namespace

int main() {
    if (test_marks_inside_yoco_cap() != 0) return 1;
    std::printf("ds4_marks_test: PASSED\n");
    return 0;
}
