// tests/core/release_resident_arena_test.cpp - host-only tests for STRATA_RELEASE_RESIDENT_ARENA policy and fail-safe release sequence.
#include "strata/core/release_resident_arena.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct MockOps {
    bool sync_ok = true;
    bool free_ok = true;
    void* fail_unreg_ptr = nullptr;
    int syncs = 0;
    int clears = 0;
    int frees = 0;
    int unlocks = 0;
    int alias_releases = 0;
    int unmaps = 0;
    std::vector<void*> reg_starts;
    std::vector<void*> unreg_calls;

    bool sync_device() { ++syncs; return sync_ok; }
    void clear_last_error() { ++clears; }
    bool free_host(void*) { ++frees; return free_ok; }
    bool unregister(void* p) { unreg_calls.push_back(p); return p != fail_unreg_ptr; }
    void erase_reg_starts(const std::vector<void*>& removed) {
        for (void* p : removed) {
            auto it = std::find(reg_starts.begin(), reg_starts.end(), p);
            if (it != reg_starts.end()) reg_starts.erase(it);
        }
    }
    void unlock_resident(void*, uint64_t) { ++unlocks; }
    void clear_alias_claims() { ++alias_releases; }
    void unmap(void*, uint64_t) { ++unmaps; }
};

void test_policy() {
    using strata::core::can_release_resident_arena;
    using strata::core::parse_release_resident_arena_flag;
    check(!parse_release_resident_arena_flag(nullptr), "env null -> off");
    check(!parse_release_resident_arena_flag(""), "env empty -> off");
    check(!parse_release_resident_arena_flag("0"), "env 0 -> off");
    check(!parse_release_resident_arena_flag("true"), "env true -> off");
    check(!parse_release_resident_arena_flag("10"), "env 10 -> off");
    check(parse_release_resident_arena_flag("1"), "env 1 -> on");
    check(can_release_resident_arena(true, true, 10240, 10240, false), "all conditions met -> allow");
    check(!can_release_resident_arena(false, true, 10240, 10240, false), "flag off -> keep");
    check(!can_release_resident_arena(true, false, 10240, 10240, false), "not arena_src -> keep");
    check(!can_release_resident_arena(true, true, 10239, 10240, false), "partial residency -> keep");
    check(!can_release_resident_arena(true, true, 0, 0, false), "zero experts -> keep");
    check(!can_release_resident_arena(true, true, 10240, 10240, true), "can evict or read host -> keep");
}

void test_release_state_machine() {
    using strata::core::ArenaReleaseState;
    using strata::core::release_pinned_arena_ops;
    uint8_t dummy[4096]{};
    uint64_t freed = 0;

    // 1. Sync failure aborts with zero unregister/unlock/unmap and preserves state.
    {
        std::vector<uint64_t> slices{0, 1024, 2048};
        ArenaReleaseState s{dummy, dummy, 4096, 4096, 512, 3072, 1024, 3, false, false, nullptr, nullptr, &slices};
        MockOps ops;
        ops.sync_ok = false;
        ops.reg_starts = {dummy, dummy + 1024, dummy + 2048};
        check(!release_pinned_arena_ops(s, ops, freed), "sync fail returns false");
        check(freed == 0 && s.base == dummy && ops.clears == 1, "sync fail keeps base and clears error");
        check(ops.unreg_calls.empty() && ops.unlocks == 0 && ops.unmaps == 0 && ops.reg_starts.size() == 3,
              "sync fail performs no unregister, unlock, or unmap");
    }

    // 2. Mid-loop by_need unregister failure erases only succeeded prefix and skips unmap.
    {
        std::vector<std::pair<uint64_t, uint64_t>> pins{{0, 512}, {1024, 512}, {2048, 512}};
        std::vector<std::pair<uint64_t, uint64_t>> locks{{512, 512}};
        ArenaReleaseState s{dummy, dummy, 4096, 4096, 0, 1536, 0, 0, false, true, &pins, &locks, nullptr};
        MockOps ops;
        ops.fail_unreg_ptr = dummy + 1024;
        ops.reg_starts = {dummy, dummy + 1024, dummy + 2048};
        check(!release_pinned_arena_ops(s, ops, freed), "by_need mid-loop fail returns false");
        check(freed == 0 && s.base == dummy && ops.clears == 1, "by_need fail keeps base and clears error");
        check(pins.size() == 2 && pins[0].first == 1024 && pins[1].first == 2048, "by_need erases succeeded prefix only");
        check(ops.reg_starts.size() == 2 && ops.reg_starts[0] == dummy + 1024, "g_reg_starts drops succeeded prefix only");
        check(ops.unlocks == 0 && ops.unmaps == 0, "by_need fail skips unlock and unmap");
        ops.fail_unreg_ptr = nullptr;
        check(release_pinned_arena_ops(s, ops, freed), "by_need retry succeeds");
        check(freed == 4096 && s.base == nullptr && ops.unmaps == 1 && ops.reg_starts.empty() && pins.empty(),
              "by_need retry unmaps once and clears state");
    }

    // 3. Mid-loop slice unregister failure preserves remaining slice_starts, then retry is clean.
    {
        std::vector<uint64_t> slices{0, 1024, 2048};
        ArenaReleaseState s{dummy, dummy, 4096, 4096, 1024, 3072, 1024, 3, false, false, nullptr, nullptr, &slices};
        MockOps ops;
        ops.fail_unreg_ptr = dummy + 2048;
        ops.reg_starts = {dummy, dummy + 1024, dummy + 2048};
        check(!release_pinned_arena_ops(s, ops, freed), "slice mid-loop fail returns false");
        check(slices.size() == 1 && slices[0] == 2048 && ops.reg_starts.size() == 1, "slice erases succeeded prefix");
        check(ops.unlocks == 0 && ops.unmaps == 0, "slice fail skips unlock and unmap");
    }

    // 4. registered_bytes == 0 skips sync and unregister but still unlocks and unmaps.
    {
        ArenaReleaseState s{dummy, nullptr, 0, 4096, 4096, 0, 0, 0, false, false, nullptr, nullptr, nullptr};
        MockOps ops;
        check(release_pinned_arena_ops(s, ops, freed), "unregistered arena releases cleanly");
        check(freed == 4096 && ops.syncs == 0 && ops.unreg_calls.empty(), "registered_bytes == 0 skips sync and unregister");
        check(ops.unlocks == 1 && ops.unmaps == 1, "registered_bytes == 0 still unlocks and unmaps");
        check(!release_pinned_arena_ops(s, ops, freed) && freed == 0 && ops.unmaps == 1, "double release is idempotent");
    }

    // 5. PinnedByCuda free failure keeps base; success clears base and avoids double free.
    {
        ArenaReleaseState s{dummy, nullptr, 0, 2048, 0, 2048, 0, 0, true, false, nullptr, nullptr, nullptr};
        MockOps ops;
        ops.free_ok = false;
        check(!release_pinned_arena_ops(s, ops, freed) && s.base == dummy && ops.clears == 1, "cudaFreeHost fail keeps base");
        ops.free_ok = true;
        check(release_pinned_arena_ops(s, ops, freed) && freed == 2048 && s.base == nullptr && ops.frees == 2,
              "cudaFreeHost retry succeeds and clears base");
        check(!release_pinned_arena_ops(s, ops, freed) && ops.frees == 2, "PinnedByCuda double release is idempotent");
    }
}

}  // namespace

int main() {
    test_policy();
    test_release_state_machine();
    std::printf("release_resident_arena_test: %d checks passed, %d failed\n", g_checks - g_failures, g_failures);
    return g_failures == 0 ? 0 : 1;
}
