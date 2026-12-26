// Cleanroom host unit test for opt-in YOCO early-half periodic checkpoint planning & 0-ULP boundary guards.
//
// Compile & run standalone:
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Iengine/src/dsv41 engine/tests/dsv41/ds4_yoco_ckpt_test.cpp -o ds4_yoco_ckpt_test && ./ds4_yoco_ckpt_test

#include "ds4_model.hpp"

#include <cstdint>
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

static int test_yoco_early_ckpt() {
    // DeepSeek-V4.1-Flash exact 0-ULP horizon: yl=20, nl=40, win=128 -> keep = 20*127 + 128 = 2668.
    constexpr int64_t kKeep = 2668;

    // 1. Receptive-field guard: reject 40960 when new_total=42500 (only 1540 < 2668+1 rows left) -> pick 32768.
    const std::vector<int64_t> ecks = {8192, 16384, 24576, 32768, 40960};
    CHECK(latest_early_point(ecks, 42000, 60000, 42500, kKeep) == 3, "picks 32768, rejects 40960");
    CHECK(latest_early_point(ecks, 42000, 60000, 44000, kKeep) == 4, "picks 40960 when suffix >= keep+1");

    // 2. Exact ck[1] boundary: new_total - p == keep rejected; keep + 1 accepted for 0-ULP ck[1] + final logits.
    const std::vector<int64_t> one = {10000};
    CHECK(latest_early_point(one, 10000, 20000, 12668, kKeep) == -1, "new_total - p == keep rejected");
    CHECK(latest_early_point(one, 10000, 20000, 12669, kKeep) == 0, "new_total - p == keep+1 accepted");

    // 3. Respects state_pos, ignores <= 0 positions, and returns -1 when keep == 0.
    CHECK(latest_early_point({0, -1, 8192, 16384}, 20000, 10000, 25000, kKeep) == 2, "clamps to state_pos");
    CHECK(latest_early_point({0, -1}, 20000, 20000, 25000, kKeep) == -1, "ignores non-positive positions");
    CHECK(latest_early_point(one, 10000, 20000, 25000, 0) == -1, "keep=0 disables early restore");

    // 4. Chunk capture planning: 64K across 16 x 4096 chunks with stride=8192 -> odd chunks [1,3,...,15].
    std::vector<int64_t> p0(16);
    std::vector<int> T(16, 4096);
    for (int k = 0; k < 16; ++k) p0[(size_t) k] = (int64_t) k * 4096;
    const std::vector<int> caps = plan_yoco_chunk_captures(p0, T, 8192, {});
    CHECK(caps.size() == 8 && caps.front() == 1 && caps.back() == 15, "64K stride=8192 -> 8 captures");
    for (size_t i = 0; i < caps.size(); ++i) CHECK(caps[i] == (int) (2 * i + 1), "exact odd chunk indices");

    // Continuation avoids clumping and duplicates against existing early checkpoints.
    const std::vector<int> caps_cont =
        plan_yoco_chunk_captures({16384, 20480, 24576, 28672}, {4096, 4096, 4096, 4096}, 8192, {8192, 16384});
    CHECK(caps_cont.size() == 2 && caps_cont[0] == 1 && caps_cont[1] == 3, "continuation captures 24576 and 32768");
    CHECK(plan_yoco_chunk_captures({0}, {1000}, 8192, {}).empty(), "short prompt zero captures");
    CHECK(plan_yoco_chunk_captures(p0, T, 0, {}).empty(), "stride=0 disabled");

    // 5. Filter full-checkpoint marks before `from + yoco_keep` after an early restore.
    const std::vector<MarkAt> raw = {{32768, true}, {34000, false}, {35435, false}, {35436, false}, {40000, false}};
    const std::vector<MarkAt> kept = filter_marks_after_early_restore(raw, 32768, kKeep);
    CHECK(kept.size() == 2 && kept[0].pos == 35436 && kept[1].pos == 40000, "drops marks < from + yoco_keep");

    // 6. INT64_MAX yoco_keep overflow guard & bounded eck thinning.
    CHECK(latest_early_point(one, 10000, 20000, 25000, INT64_MAX) == -1, "INT64_MAX keep does not overflow");
    std::vector<int64_t> dense;
    for (int i = 1; i <= 8; ++i) dense.push_back((int64_t) i * 8192);
    while (dense.size() > 4) dense.erase(dense.begin() + (long) early_check_victim(dense));
    CHECK(dense.size() == 4 && dense.back() == 65536 && dense.front() == 16384, "thins dense spacing, preserves latest");
    return 0;
}

}  // namespace

int main() {
    if (test_yoco_early_ckpt() != 0) return 1;
    std::printf("ds4_yoco_ckpt_test: PASSED\n");
    return 0;
}
