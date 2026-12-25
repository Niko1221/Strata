// ConversationCache::put publishes an image as one transaction (upstream PR #5530, aktalascloud/strata-legacy-gpu d2fb1b9e4c).
// Every allocation of a put() is failed in turn (the nth one after the cache holds `before` entries); a put that throws must leave
// the cache as it was (size, bytes) and the caller's image whole, and a retry must then park it under a serial that find()
// answers.  `before` runs past 64 so that the serials deque needs a new block inside a put (64 uint64_t per libstdc++ block):
// that is the allocation that left entries_ one longer than serials_ before the fix.  Header-only, CPU.
#include "strata/core/conversation_cache.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

static std::atomic<long> fail_n{0};
void* operator new(std::size_t n) {
    if (fail_n.load() > 0 && fail_n.fetch_sub(1) == 1) {
        fail_n = 0;
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using strata::core::ConversationCache;
using strata::core::SavedConversation;

static SavedConversation make_image(int key) {
    SavedConversation s;
    s.live.ids = {key, key + 1};
    s.live.gdn.resize(64, 7);
    s.cvec = true;
    return s;
}

static void check_eviction(bool ok, const char* scenario, int before, int nth, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s (before=%d nth=%d): %s\n", scenario, before, nth, why);
    std::exit(9);
}

static void test_eviction() {
    enum class Limit { slots, bytes, replacement };
    for (const auto limit : {Limit::slots, Limit::bytes, Limit::replacement}) {
        const char* scenario = limit == Limit::slots ? "slots" : limit == Limit::bytes ? "bytes" : "replacement";
        int cases = 0, failures = 0;
        const auto oldest = make_image(100);
        for (int before = 1; before <= 140; ++before) {
            for (int nth = 1; nth <= 8; ++nth) {
                const auto require = [&](bool ok, const char* why) {
                    check_eviction(ok, scenario, before, nth, why);
                };
                const size_t budget = limit == Limit::bytes ? before * oldest.bytes() : 1 << 24;
                const size_t slots = limit == Limit::slots ? before : 256;
                ConversationCache cache(budget, slots);
                for (int i = 0; i < before; ++i) {
                    auto entry = make_image(100 + i * 10);
                    require(cache.put(std::move(entry)), "setup put refused");
                }
                int sink_calls = 0;
                bool sink_matches = true;
                cache.set_evict_sink([&](SavedConversation&& victim) {
                    ++sink_calls;
                    sink_matches &= victim.live.ids == oldest.live.ids;
                });

                auto incoming = make_image(limit == Limit::replacement ? 100 : 99999);
                if (limit == Limit::replacement) incoming.live.ids.push_back(102);
                incoming.live.gdn.front() = 42;
                const auto ids = incoming.live.ids;
                const auto gdn = incoming.live.gdn;
                const size_t bytes = incoming.bytes(), old_bytes = cache.bytes();
                bool accepted = false, caught = false;
                fail_n = nth;
                try {
                    accepted = cache.put(std::move(incoming));
                } catch (const std::bad_alloc&) {
                    caught = true;
                }
                fail_n = 0;
                ++cases;
                if (caught) {
                    ++failures;
                    require(incoming.live.ids == ids && incoming.live.gdn == gdn,
                            "incoming image changed in a throwing put");
                    require(cache.size() == static_cast<size_t>(before) && cache.bytes() == old_bytes && sink_calls == 0,
                            "throwing put removed a cached image or notified the spill sink");
                    require(cache.evictions() == 0 && cache.superseded() == 0, "throwing put changed counters");
                    for (int i = 0; i < before; ++i) {
                        const auto* entry = cache.find(static_cast<uint64_t>(i + 1));
                        const auto original = make_image(100 + i * 10);
                        require(entry && entry->live.ids == original.live.ids && entry->live.gdn == original.live.gdn,
                                "throwing put changed an old image or serial");
                    }
                    accepted = cache.put(std::move(incoming));
                }
                require(accepted, "put or retry refused");
                require(cache.find(1) == nullptr && sink_matches && sink_calls == (limit == Limit::replacement ? 0 : 1),
                        "wrong removal or spill order on success");
                require(cache.evictions() == (limit == Limit::replacement ? 0u : 1u) &&
                        cache.superseded() == (limit == Limit::replacement ? 1u : 0u), "wrong removal counters");
                require(cache.size() == static_cast<size_t>(before) && cache.bytes() == old_bytes - oldest.bytes() + bytes,
                        "wrong size or byte count on success");
                auto request = ids;
                request.push_back(8);
                const auto hit = cache.best(request, {}, true);
                const auto serial = static_cast<uint64_t>(before + 1);
                const auto* parked = cache.find(serial);
                require(hit.serial == serial && parked && parked->live.ids == ids && parked->live.gdn == gdn,
                        "incoming image was not published under the next serial");
            }
        }
        check_eviction(failures != 0, scenario, 0, 0, "no allocation failure was injected");
        std::printf("conversation cache %s: %d cases, %d injected failures, all preserved: PASS\n",
                    scenario, cases, failures);
    }
}

int main() {
    int failures = 0, cases = 0;
    for (int before = 0; before < 140; ++before)   // past 64 and 128: the serials deque grows a block inside the put
        for (int nth = 1; nth <= 8; ++nth) {
            ConversationCache c(1 << 24, 256);
            for (int i = 0; i < before; ++i) {
                auto s = make_image(100 + i * 10);
                if (!c.put(std::move(s))) { std::printf("FAIL: setup put %d refused\n", i); return 2; }
            }
            auto image = make_image(99999);
            const auto ids = image.live.ids;
            const size_t bytes = image.bytes(), old_bytes = c.bytes();
            bool caught = false;
            fail_n = nth;
            try {
                if (!c.put(std::move(image))) { fail_n = 0; std::printf("FAIL: put refused (before=%d nth=%d)\n", before, nth); return 3; }
            } catch (const std::bad_alloc&) {
                caught = true;
            }
            fail_n = 0;
            ++cases;
            if (caught) {
                ++failures;
                const bool intact = c.size() == (size_t) before && c.bytes() == old_bytes && image.live.ids == ids &&
                                    image.live.gdn.size() == 64;
                if (!intact) {
                    std::printf("FAIL: the cache or the image changed after an allocation failure (before=%d nth=%d: size %zu, "
                                "want %d)\n", before, nth, c.size(), before);
                    return 1;
                }
                if (!c.put(std::move(image))) { std::printf("FAIL: the retry was refused (before=%d nth=%d)\n", before, nth); return 4; }
            }
            if (c.size() != (size_t) before + 1 || c.bytes() != old_bytes + bytes) {
                std::printf("FAIL: size/bytes after the put (before=%d nth=%d)\n", before, nth);
                return 5;
            }
            auto q = ids;
            q.push_back(8);
            const auto m = c.best(q, {}, true);
            const SavedConversation* found = m.serial != 0 ? c.find(m.serial) : nullptr;
            if (m.tokens != 2 || found == nullptr || found->live.ids != ids) {
                std::printf("FAIL: the parked image is not found by its serial (before=%d nth=%d)\n", before, nth);
                return 6;
            }
            // every earlier entry still answers under its own serial (entries_ and serials_ in step)
            for (int i = 0; i < before; ++i) {
                const std::vector<int32_t> p = {100 + i * 10, 100 + i * 10 + 1, 8};
                const auto e = c.best(p, {}, true);
                const SavedConversation* f = e.serial != 0 ? c.find(e.serial) : nullptr;
                if (e.tokens != 2 || f == nullptr || f->live.ids[0] != 100 + i * 10) {
                    std::printf("FAIL: entry %d is not found by its serial (before=%d nth=%d)\n", i, before, nth);
                    return 8;
                }
            }
        }
    if (failures == 0) {
        std::printf("FAIL: no allocation failure was injected into a put\n");
        return 7;
    }
    std::printf("conversation cache publication: %d cases, %d injected failures, all consistent: PASS\n", cases, failures);
    test_eviction();
    return 0;
}
