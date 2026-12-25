// CPU-only tests for the streaming restore's RAM ladder (spec 2026-12-18-session-streaming-design.md
// §3 and the plan's task 4): the boundary of the admit decision with the STREAMING composition
// (the bounded peak the reader asks, not the whole-image parse), the reclaim cascade running AT
// MOST ONCE per restore (a demoted v3 candidate re-asks the bounded need; the cascade must not run
// twice), and the refusal's wording marking the path.  The telemetry is injected — pressure comes
// from the script, never from exhausting the host (session_save_reclaim_test's pattern).
//
// The "no pool write on refusal" leg (the mark is never captured when the admission refuses) is
// structural — the reader asks before any parse, so no layer callback fires (conversation_file_test
// and conversation_append_test pin it: "the refusal is the admission's, before any parse") — and
// the handler's wiring of this ladder is the moko battery's.
#include "strata/core/session_stream.hpp"

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/session_save_reclaim.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

ConversationCheckpoint checkpoint(size_t n) {
    ConversationCheckpoint c;
    c.ids.assign(n, 42);
    c.imgs = {{1, 99}};
    c.gdn.assign(64, 1);
    c.ple = {2};
    c.tails = {3};
    c.dead = {4};
    c.block_pos = {5};
    c.used = n;
    return c;
}

// The reclaim fixture (session_save_reclaim_test's shape): parked conversations the cascade may
// drop, and a chain whose deepest checkpoints it may cut.
void park(ConversationCache& cache, int tokens, int salt) {
    SavedConversation c;
    c.live = checkpoint((size_t) tokens);
    c.checkpoints.push_back(checkpoint((size_t)(tokens - 1)));
    c.live.ids[0] = salt;   // distinct histories, so put() keeps them
    c.checkpoints[0].ids[0] = salt;
    check(cache.put(std::move(c)), "fixture parked");
}

// A scripted sampler: one reading per call, in order (the last repeats).
struct Script {
    std::vector<std::optional<HostMemoryReading>> readings;
    size_t calls = 0;
    std::function<std::optional<HostMemoryReading>()> fn() {
        return [this] {
            const auto r = readings.empty() ? std::optional<HostMemoryReading>{}
                                            : readings[std::min(calls, readings.size() - 1)];
            ++calls;
            return r;
        };
    }
};
HostMemoryReading reading(uint64_t available) {
    HostMemoryReading r;
    r.available = available;
    return r;
}
}  // namespace

int main() {
    const uint64_t need = 100 << 20;
    const uint64_t floor = 10 << 20;
    ConversationCache cache(1u << 20, 10);
    park(cache, 300, 1);
    park(cache, 250, 2);
    std::vector<ConversationCheckpoint> chain{checkpoint(100), checkpoint(200), checkpoint(300)};
    int64_t tail = 300;

    // ---- (a) the boundary, with the streaming composition --------------------------------------
    {
        bool reclaimed = false;
        Script hi;
        hi.readings = {reading(need + floor)};   // exactly what the bounded need plus floor asks
        std::string why;
        check(session_read_admit(need, floor, false, true, reclaimed, chain, cache, tail, hi.fn(), {}, why),
              "admit: exactly need+floor admits");
        check(reclaimed == false && why.empty(), "admit: the clean path reclaims nothing and says nothing");

        Script lo;
        lo.readings = {reading(need + floor - 1)};   // one byte below
        std::string why2;
        check(!session_read_admit(need, floor, false, true, reclaimed, chain, cache, tail, lo.fn(), {}, why2),
              "admit: one byte below refuses");
        check(why2.find("streaming staging") != std::string::npos && why2.find("MiB needed") != std::string::npos,
              "admit: the refusal marks the streaming path");
    }

    // ---- (b) the reclaim cascade runs AT MOST ONCE per restore ----------------------------------
    {
        bool reclaimed = false;
        // The scripted probe serves the reclaim's internal probes AND the ladder's final re-probe
        // (the handler binds available_host_bytes for both): 0 until the cascade has evicted
        // `sufficient_after` steps, then enough for the need.
        int probes = 0;
        const int sufficient_after = 2;
        auto probe = [&probes, sufficient_after]() -> std::optional<uint64_t> {
            return probes++ >= sufficient_after ? std::optional<uint64_t>(need + floor)
                                                : std::optional<uint64_t>(0);
        };
        Script first;
        first.readings = {reading(need >> 1)};   // the ladder's own first probe: low
        std::vector<ConversationCheckpoint> chain2{checkpoint(100), checkpoint(200), checkpoint(300)};
        std::string why;
        check(session_read_admit(need, floor, true, true, reclaimed, chain2, cache, tail, first.fn(), probe, why),
              "reclaim: freeing enough admits the second probe");
        check(reclaimed, "reclaim: the cascade ran");
        check(probes > sufficient_after && (chain2.size() < 3 || cache.size() < 2),
              "reclaim: the internal ladder probed and something was actually freed");

        // the demoted candidate re-asks: the first probe runs again, the cascade does NOT
        Script second;
        second.readings = {reading(need >> 1)};
        std::string why2;
        check(!session_read_admit(need, floor, true, true, reclaimed, chain2, cache, tail, second.fn(), probe, why2),
              "reclaim: the cascade does not run twice");
        check(why2.find("streaming staging") != std::string::npos,
              "reclaim: the second refusal still marks the path");

        // but a first probe that succeeds on its own still admits (the re-ask is not poisoned)
        Script ok;
        ok.readings = {reading(need + floor)};
        std::string why3;
        check(session_read_admit(need, floor, true, true, reclaimed, chain2, cache, tail, ok.fn(), probe, why3),
              "reclaim: a later attempt admits on its own probe");
    }

    // ---- the whole-image wording stays byte-identical (the parity oracle's line) ----------------
    {
        bool reclaimed = false;
        Script lo;
        lo.readings = {reading(50ull << 20)};   // below need+floor: refused, and the wording shows it
        std::string why;
        check(!session_read_admit(need, floor, false, false, reclaimed, chain, cache, tail, lo.fn(), {}, why),
              "wording: the whole-image refusal");
        check(why == "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
                         std::to_string(floor >> 20) + " MiB needed, 50 MiB available, source " +
                         memory_source_name(MemorySource::meminfo) + ")",
              "wording: the whole-image line is today's exact shape");
        check(why.find("streaming") == std::string::npos, "wording: the whole-image line carries no suffix");
    }

    // ---- unknown telemetry fails closed (the admit function's rule, through the ladder) ---------
    {
        bool reclaimed = false;
        Script none;   // no readings: nullopt
        std::string why;
        check(!session_read_admit(need, floor, false, true, reclaimed, chain, cache, tail, none.fn(), {}, why),
              "telemetry: unknown refuses");
        check(why.find("RAM telemetry unavailable") != std::string::npos,
              "telemetry: the refusal says the telemetry is unavailable");
    }

    std::printf("session_stream_admit_test: %d checks passed\n", checks);
    return 0;
}
