// Cleanroom host unit test for pure-RAM slot helpers (RawBuf, rollback save skip, partial pick).
//
// Compile & run standalone:
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
//     -Iengine/src/dsv41 engine/tests/dsv41/ds4_slot_zdr_test.cpp -o ds4_slot_zdr_test && ./ds4_slot_zdr_test

#include "ds4_slotmeta.hpp"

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

static int test_slot_zdr_helpers() {
    // 1. RawBuf uninitialized overwrite & shrink/grow semantics.
    slotmeta::RawBuf buf;
    CHECK(buf.size() == 0 && buf.data() == nullptr, "initial empty");
    buf.resize_for_overwrite(4096);
    CHECK(buf.size() == 4096 && buf.data() != nullptr, "alloc 4K");
    const uint8_t* ptr4k = buf.data();
    for (size_t i = 0; i < 4096; ++i) buf.data()[i] = (uint8_t) (i & 0xffu);
    buf.resize_for_overwrite(1024);   // shrink retains existing allocation without realloc
    CHECK(buf.size() == 1024 && buf.data() == ptr4k && buf.data()[1023] == 0xffu, "shrink keeps buffer");
    buf.resize_for_overwrite(8192);
    CHECK(buf.size() == 8192 && buf.data() != nullptr, "grow 8K");
    buf.resize_for_overwrite(0);
    CHECK(buf.size() == 0, "resize to 0");

    // 2. Redundant rollback slot_put() skip policy (should_save_before_restore).
    const size_t smin = 1024;
    CHECK(!slotmeta::should_save_before_restore(true, 512, -1, smin), "tiny state never saved");
    CHECK(!slotmeta::should_save_before_restore(false, 80000, 79999, smin), "delta=1 rollback skips save");
    CHECK(!slotmeta::should_save_before_restore(false, 80000, 78977, smin), "discard 1023 < slot_min skips");
    CHECK(slotmeta::should_save_before_restore(false, 80000, 78976, smin), "discard 1024 == slot_min saves");
    CHECK(slotmeta::should_save_before_restore(false, 80000, 2500, smin), "shared-mark branch saves conv");
    CHECK(slotmeta::should_save_before_restore(true, 80000, 79999, smin), "switching slot/prefix always saves");
    CHECK(slotmeta::should_save_before_restore(false, 80000, -1, smin), "full reset (rs=-1) always saves");

    // 3. Partial checkpoint pick for slot_load(..., upto).
    std::vector<int32_t> s0(5000);
    for (int i = 0; i < 5000; ++i) s0[(size_t) i] = i + 10;
    std::vector<int64_t> cks0 = {4000, 2000};
    std::vector<int> prompt(4500);
    for (int i = 0; i < 4500; ++i) prompt[(size_t) i] = i < 4200 ? (i + 10) : (i + 9999);
    std::vector<slotmeta::Cand> cands = {{&s0, &cks0}};
    size_t len = 0;
    CHECK(slotmeta::pick(cands, prompt, 1000, &len) == 0 && len == 4000, "pick partial checkpoint 4000");
    CHECK(slotmeta::pick(cands, prompt, 4000, &len) == SIZE_MAX && len == 0, "pick respects floor");
    return 0;
}

}  // namespace

int main() {
    if (test_slot_zdr_helpers() != 0) return 1;
    std::printf("ds4_slot_zdr_test: PASSED\n");
    return 0;
}
