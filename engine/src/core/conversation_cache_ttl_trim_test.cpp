// Standalone unit tests for opt-in ConversationCache idle TTL and throttled HeapTrimTracker.
#include "strata/core/conversation_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

class MockPoolBudget final : public strata::core::SegmentPoolBudget {
public:
    size_t idle_bytes() const override { return idle; }
    size_t shrink(size_t want) override {
        ++shrink_calls;
        last_shrink_want = want;
        const size_t given = want < idle ? want : idle;
        idle -= given;
        return given;
    }
    size_t idle = 0;
    size_t shrink_calls = 0;
    size_t last_shrink_want = 0;
};

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

strata::core::SavedConversation make_entry(int32_t seed, size_t payload_bytes, int64_t ts_ns, bool pinned = false) {
    strata::core::SavedConversation s;
    s.live.ids = {seed, seed + 1, seed + 2};
    s.live.gdn.resize(payload_bytes, static_cast<uint8_t>(seed & 0xff));
    s.last_used_ns = ts_ns;
    if (pinned) {
        strata::core::ConversationCheckpoint cp;
        cp.ids = {seed};
        cp.pinned = true;
        s.checkpoints.push_back(std::move(cp));
    }
    return s;
}

void test_env_parsers() {
    using strata::core::parse_conv_cache_nonneg_env_i64;
    check(parse_conv_cache_nonneg_env_i64(nullptr, 100) == 0, "null env parses to 0");
    check(parse_conv_cache_nonneg_env_i64("", 100) == 0, "empty env parses to 0");
    check(parse_conv_cache_nonneg_env_i64("0", 100) == 0, "0 env parses to 0");
    check(parse_conv_cache_nonneg_env_i64("-5", 100) == 0, "negative env parses to 0");
    check(parse_conv_cache_nonneg_env_i64("12x", 100) == 0, "trailing garbage env parses to 0");
    check(parse_conv_cache_nonneg_env_i64("42", 100) == 42, "valid env parses exact value");
    check(parse_conv_cache_nonneg_env_i64("999", 100) == 100, "large env clamps to max");
}

void test_heap_trim_tracker() {
    strata::core::HeapTrimTracker off(0, 5000LL * 1000000LL);
    int calls = 0;
    auto fn = [&] { ++calls; };
    check(!off.note_freed(size_t{1} << 30, 1000, fn) && calls == 0, "threshold=0 never trims");

    strata::core::HeapTrimTracker tr(1024, 5000LL * 1000000LL);
    check(!tr.note_freed(600, 1000, fn) && calls == 0, "below threshold accumulates without trimming");
    check(tr.pending_freed_bytes() == 600, "pending freed tracks cumulative bytes");
    check(tr.note_freed(500, 2000, fn) && calls == 1, "crossing threshold triggers first trim");
    check(tr.pending_freed_bytes() == 0 && tr.trim_count() == 1, "trim resets pending and increments count");
    check(!tr.note_freed(2048, 2000 + 4999LL * 1000000LL, fn) && calls == 1, "interval throttles early re-trim");
    check(tr.note_freed(1, 2000 + 5000LL * 1000000LL, fn) && calls == 2, "elapsed interval permits next trim");
    check(!tr.note_freed(2048, 1000, fn) && calls == 2, "backward clock stays throttled instead of bypassing interval");

    // Signed subtraction overflow guard: negative last_trim_ns_ followed by near-INT64_MAX now_ns.
    strata::core::HeapTrimTracker edge(1024, 5000LL * 1000000LL);
    int edge_calls = 0;
    auto edge_fn = [&] { ++edge_calls; };
    check(edge.note_freed(2048, -10, edge_fn) && edge_calls == 1, "negative initial timestamp trims");
    check(edge.note_freed(2048, std::numeric_limits<int64_t>::max() - 5, edge_fn) && edge_calls == 2,
          "wide negative-to-INT64_MAX timestamp delta avoids signed overflow");
}

void test_ttl_expiration() {
    constexpr int64_t kSec = 1000000000LL;
    strata::core::ConversationCache cache(size_t{64} << 20, 8);

    check(cache.put(make_entry(1, 4096, 10 * kSec)), "put stale entry");
    check(cache.put(make_entry(2, 4096, 10 * kSec, /*pinned=*/true)), "put pinned stale entry");
    check(cache.put(make_entry(3, 4096, 10 * kSec)), "put guarded stale entry");
    check(cache.put(make_entry(4, 4096, 10 * kSec)), "put touched entry");
    check(cache.put(make_entry(5, 4096, 100 * kSec)), "put fresh entry");

    const uint64_t guarded_serial = cache.best(std::vector<int32_t>{3, 4, 5, 99}, {}, true).serial;
    const uint64_t touched_serial = cache.best(std::vector<int32_t>{4, 5, 6, 99}, {}, true).serial;
    check(guarded_serial != 0 && touched_serial != 0 && guarded_serial != touched_serial,
          "lookup locates distinct guarded and touched serials");
    cache.guard(guarded_serial);
    cache.touch_serial(touched_serial, 95 * kSec);

    size_t freed = 123;
    check(!cache.has_expired(0, 120 * kSec), "has_expired false when ttl=0");
    check(!cache.has_expired(60, 65 * kSec), "has_expired false before any entry reaches ttl");
    check(cache.has_expired(60, 120 * kSec), "has_expired true when unpinned unguarded entry expired");
    check(cache.prune_expired(0, &freed, 120 * kSec) == 0 && freed == 0 && cache.size() == 5,
          "ttl=0 disables expiration");

    MockPoolBudget pool;
    pool.idle = 1 << 20;
    cache.set_pool(&pool);
    check(cache.prune_expired(60, &freed, 120 * kSec) == 1 && freed >= 4096,
          "only unpinned unguarded stale entry expires");
    check(pool.shrink_calls == 1 && pool.last_shrink_want == freed,
          "prune_expired shrinks attached SegmentPoolBudget by freed bytes");
    check(!cache.has_expired(60, 120 * kSec), "has_expired false when only pinned/guarded/fresh entries remain");
    check(cache.size() == 4, "4 entries survive TTL sweep");
    check(cache.find(guarded_serial) != nullptr, "guarded entry survives TTL sweep");
    check(cache.find(touched_serial) != nullptr, "touched entry survives TTL sweep");
    check(cache.best(std::vector<int32_t>{1, 2, 3, 99}, {}, true).tokens == 0, "expired entry no longer matches");
    check(cache.best(std::vector<int32_t>{2, 3, 4, 99}, {}, true).tokens == 3, "pinned entry still matches");
    check(cache.prune_expired(60, &freed, 5 * kSec) == 0 && freed == 0, "non-monotonic clock never underflows");
    cache.unguard();
    check(cache.has_expired(60, 120 * kSec), "has_expired true once stale guarded entry is unguarded");
    check(cache.prune_expired(60, &freed, 120 * kSec) == 1 && cache.size() == 3,
          "previously guarded stale entry expires once unguarded");
    check(pool.shrink_calls == 2, "second expiration shrinks attached pool again");
    check(cache.prune_expired(2592000LL * 2, &freed, 120 * kSec) == 0, "huge ttl_s caps safely without overflow");

    // Re-put after restore skip with last_used_ns reset refreshes timestamp so it does not immediately expire.
    const auto idx = cache.best(std::vector<int32_t>{5, 6, 7, 99}, {}, true).index;
    auto taken = cache.take(idx);
    taken.last_used_ns = 0;
    const int64_t before_reput = strata::core::conversation_cache_steady_ns();
    check(cache.put(std::move(taken)), "re-put entry after resetting last_used_ns");
    const uint64_t re_serial = cache.best(std::vector<int32_t>{5, 6, 7, 99}, {}, true).serial;
    const auto* re_entry = cache.find(re_serial);
    check(re_entry != nullptr && re_entry->last_used_ns > 0 && re_entry->last_used_ns >= before_reput,
          "re-put stamps fresh steady_clock timestamp");
}

void test_make_room_and_superseded_trim() {
    strata::core::ConversationCache cache(12000, 4);
    cache.configure_heap_trim(2048, 0);
    check(cache.heap_trim_count() == 0, "trim count starts at 0");
    check(cache.put(make_entry(10, 4096, 1)), "put entry 10");
    check(cache.put(make_entry(20, 4096, 2)), "put entry 20");
    check(cache.put(make_entry(30, 4096, 3)), "put entry 30 evicts entry 10 and trims");
    check(cache.heap_trim_count() >= 1, "make_room eviction notifies HeapTrimTracker");

    const uint64_t trims_before = cache.heap_trim_count();
    auto ext = make_entry(20, 4096, 4);
    ext.live.ids = {20, 21, 22, 23};
    check(cache.drop_superseded(ext.live.ids, {}, {}, true) == 1, "drop_superseded drops extended prefix");
    check(cache.heap_trim_count() > trims_before, "drop_superseded notifies HeapTrimTracker");

    // With an evict sink (e.g. SSD BackgroundWriter), victims stay alive in the sink so make_room must not trim yet.
    strata::core::ConversationCache sink_cache(12000, 4);
    sink_cache.configure_heap_trim(2048, 0);
    std::vector<strata::core::SavedConversation> held_by_sink;
    sink_cache.set_evict_sink([&](strata::core::SavedConversation&& v) { held_by_sink.push_back(std::move(v)); });
    check(sink_cache.put(make_entry(40, 4096, 1)), "sink_cache put 40");
    check(sink_cache.put(make_entry(50, 4096, 2)), "sink_cache put 50");
    check(sink_cache.put(make_entry(60, 4096, 3)), "sink_cache put 60 evicts 40 to sink");
    check(held_by_sink.size() == 1 && sink_cache.heap_trim_count() == 0,
          "make_room does not trigger HeapTrimTracker while evict sink retains victim");
}

}  // namespace

int main() {
    test_env_parsers();
    test_heap_trim_tracker();
    test_ttl_expiration();
    test_make_room_and_superseded_trim();
    std::printf("conversation_cache_ttl_trim_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
