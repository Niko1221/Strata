// Cleanroom host unit test for pure-RAM slot helpers (RawBuf, rollback save skip, partial pick).
#include "ds4_slotmeta.hpp"
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
using namespace strata::ds4;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); return 1; } } while (0)

static int test_slot_zdr_helpers() {
    slotmeta::RawBuf buf;
    CHECK(buf.size() == 0 && buf.data() == nullptr, "initial empty");
    CHECK(buf.resize_for_overwrite(4096) && buf.size() == 4096 && buf.data() != nullptr, "alloc 4K");
    const uint8_t* ptr4k = buf.data();
    for (size_t i = 0; i < 4096; ++i) buf.data()[i] = (uint8_t) (i & 0xffu);
    CHECK(buf.resize_for_overwrite(1024) && buf.size() == 1024 && buf.data() == ptr4k && buf.data()[1023] == 0xffu, "shrink");
    CHECK(buf.resize_for_overwrite(8192) && buf.size() == 8192 && buf.data() != nullptr, "grow 8K");
    CHECK(buf.resize_for_overwrite(0) && buf.size() == 0, "resize to 0");

    const size_t smin = 1024;
    CHECK(!slotmeta::should_save_before_restore(true, 512, -1, smin), "tiny state");
    CHECK(!slotmeta::should_save_before_restore(false, 80000, 79999, smin), "delta=1 skip");
    CHECK(!slotmeta::should_save_before_restore(false, 80000, 78977, smin), "discard 1023 skip");
    CHECK(slotmeta::should_save_before_restore(false, 80000, 78976, smin), "discard 1024 save");
    CHECK(slotmeta::should_save_before_restore(false, 80000, 2500, smin), "shared-mark branch save");
    CHECK(slotmeta::should_save_before_restore(true, 80000, 79999, smin), "switching always saves");
    CHECK(slotmeta::should_save_before_restore(false, 80000, -1, smin), "full reset saves");

    std::vector<int32_t> s0(5000);
    for (int i = 0; i < 5000; ++i) s0[(size_t) i] = i + 10;
    std::vector<int64_t> cks0 = {4000, 2000};
    std::vector<int> prompt(4500);
    for (int i = 0; i < 4500; ++i) prompt[(size_t) i] = i < 4200 ? (i + 10) : (i + 9999);
    std::vector<slotmeta::Cand> cands = {{&s0, &cks0}};
    size_t len = 0;
    CHECK(slotmeta::pick(cands, prompt, 1000, &len) == 0 && len == 4000, "pick partial 4000");
    CHECK(slotmeta::pick(cands, prompt, 4000, &len) == SIZE_MAX && len == 0, "pick respects floor");
    return 0;
}
}  // namespace

int main() {
    if (test_slot_zdr_helpers() != 0) return 1;
    std::printf("ds4_slot_zdr_test: PASSED\n");
    return 0;
}
