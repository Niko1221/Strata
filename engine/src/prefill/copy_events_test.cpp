// Host test for include/strata/prefill/copy_events.hpp (#4005): the copied-event rules of the streamed prompt walk.
#include "strata/prefill/copy_events.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::prefill;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

// STRATA_PREFILL_STAGED_SPARSE_EV: compute()'s batches over a staged layer written out the way the walk runs them, and the
// entry each batch waits on (its last staged entry).  staged_batch_events must mark exactly those.
static std::vector<char> staged_by_walk(const std::vector<bool>& st, size_t max_batch, int group) {
    std::vector<char> need(st.size(), 0);
    size_t b0 = 0;
    std::vector<size_t> slots;
    for (size_t j = 0; j < st.size(); ++j) {
        if (st[j]) slots.push_back(j);
        if (j + 1 - b0 < max_batch && (int) slots.size() < group && j + 1 < st.size()) continue;
        if (!slots.empty()) need[slots.back()] = 1;
        slots.clear();
        b0 = j + 1;
    }
    return need;
}
static std::vector<char> staged_events(const std::vector<bool>& st, size_t max_batch, int group) {
    std::vector<char> need;
    staged_batch_events(st.size(), max_batch, group, [&](size_t j) { return (bool) st[j]; }, need);
    return need;
}

int main() {
    check(copy_event_every_from(0) == 1 && copy_event_every_from(1) == 1 && copy_event_every_from(-5) == 1, "unset / 0 / 1 / negative: every entry");
    check(copy_event_every_from(2) == 2 && copy_event_every_from(16) == 16 && copy_event_every_from(64) == 64, "2..64 as given");
    check(copy_event_every_from(65) == 64 && copy_event_every_from(100000) == 64, "above 64 is 64");

    // default: every entry records (the walk then waits on copied[slot], as before the switch)
    for (size_t total : {1u, 2u, 7u, 100u})
        for (size_t i = 0; i < total; ++i) check(copy_event_due(i, total, 1), "every == 1 records every entry");

    // sparse: the walk's issuer/consumer as a model.  The issuer records per copy_event_due (and, when it must wait for
    // the consumer, the entry before the one it is about to issue); the consumer for entry k waits on
    // copy_event_entry(k, recorded, ...).  Every wait must name a recorded entry at or after k, and the ring must
    // never need an event that a later entry has overwritten.
    std::srand(4005);
    for (int every : {2, 3, 5, 16, 64})
        for (int ring : {2, 4, 8, 96})
            for (size_t total : {1u, 5u, 33u, 300u}) {
                std::vector<long long> rec_of((size_t) ring, -1);
                size_t recorded = 0, issued = 0, consumed = 0;
                long long last_rec = -1;
                bool ok = true;
                auto record = [&](size_t i) {
                    if (rec_of[i % (size_t) ring] >= 0 && (size_t) rec_of[i % (size_t) ring] >= consumed) ok = false;   // overwrote a live event
                    rec_of[i % (size_t) ring] = (long long) i;
                    recorded = i + 1;
                    last_rec = (long long) i;
                };
                auto cover = [&](size_t idx) { if (idx > 0 && last_rec < (long long) idx - 1) record(idx - 1); };
                size_t guard = 0;
                while (consumed < total && ok && ++guard < 100000) {
                    const bool can_issue = issued < total && issued < consumed + (size_t) ring;
                    const bool can_consume = consumed < issued;
                    const bool pick_issue = can_issue && (!can_consume || std::rand() % 2);
                    if (pick_issue) {
                        const size_t idx = issued;
                        if (std::rand() % 4 == 0) cover(idx);   // the issuer had to wait (ring full or stager)
                        if (copy_event_due(idx, total, every)) record(idx);
                        ++issued;
                    } else if (can_consume) {
                        if (issued == total || true) {
                            // a consumer needs recorded > k; when the issuer is blocked it has covered what it issued
                            if (recorded <= consumed) {
                                if (issued < total && !(issued < consumed + (size_t) ring)) cover(issued);
                                if (issued == total) cover(issued);
                            }
                            if (recorded <= consumed) { continue; }   // would spin until the issuer records
                            const size_t r = copy_event_entry(consumed, recorded, [&](size_t e) { return rec_of[e % (size_t) ring] == (long long) e; });
                            if (r < consumed || r >= recorded || rec_of[r % (size_t) ring] != (long long) r) ok = false;
                            ++consumed;
                        }
                    } else {
                        break;
                    }
                }
                char what[128];
                std::snprintf(what, sizeof what, "sparse every=%d ring=%d total=%zu: every wait names a live recorded entry", every, ring, total);
                check(ok && consumed == total, what);
            }

    // copy_wait_dedupe_ok: skipping the copy stream's wait on a slot's release event must never leave a slot's refill
    // without a wait on a record at or after the flush that released it.  Two walks of random length with random group
    // sizes (1..group), the issuer and the consumer interleaved at random.  A "record" is a counter tick of the event.
    auto simulate = [&](int ring, int group, bool original_rule, unsigned seed) -> bool {
        std::srand(seed);
        std::vector<int> used_of((size_t) ring);
        std::vector<long long> rec_time((size_t) ring, 0), last_flush((size_t) ring, 0);
        for (int i = 0; i < ring; ++i) used_of[(size_t) i] = i;
        long long tick = 0;
        for (int walk = 0; walk < 3; ++walk) {
            const size_t n = (size_t) ring * (size_t) (2 + std::rand() % 3) + (size_t) (std::rand() % (ring + 1));
            std::vector<size_t> group_end;   // the last entry of each group, in order
            for (size_t s = 0; s < n;) {
                size_t len = (size_t) (1 + std::rand() % group);
                if (s + len > n) len = n - s;
                s += len;
                group_end.push_back(s - 1);
            }
            size_t issued = 0, consumed = 0, g = 0;
            const int issue_pct = std::vector<int>{50, 90, 99}[(size_t) (std::rand() % 3)];   // how far ahead the issuer runs
            int prev_rel = -1;
            long long prev_cap = 0;
            std::vector<bool> live((size_t) ring, walk > 0);   // the first walk starts with empty slots
            size_t guard = 0;
            while (consumed < n && ++guard < 1000000) {
                const bool can_issue = issued < n && issued < consumed + (size_t) ring;
                const bool can_flush = g < group_end.size() && group_end[g] < issued;
                if (can_issue && (!can_flush || std::rand() % 100 < issue_pct)) {
                    const size_t idx = issued++;
                    const int sl = (int) (idx % (size_t) ring);
                    if (live[(size_t) sl]) {
                        const int rel = used_of[(size_t) sl];
                        const bool skip = original_rule ? (idx >= (size_t) ring && rel == prev_rel)
                                                        : copy_wait_dedupe_ok(idx, ring, group, rel, prev_rel);
                        const long long cap = skip ? prev_cap : rec_time[(size_t) rel];
                        if (cap < last_flush[(size_t) sl]) return false;   // the refill would not wait for its release
                        prev_cap = cap;
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    live[(size_t) sl] = true;
                } else if (can_flush) {
                    size_t first = consumed;
                    const size_t last = group_end[g++];
                    const int rel = (int) (last % (size_t) ring);
                    rec_time[(size_t) rel] = ++tick;
                    for (size_t e = first; e <= last; ++e) {
                        used_of[e % (size_t) ring] = rel;
                        last_flush[e % (size_t) ring] = tick;
                    }
                    consumed = last + 1;
                } else {
                    return false;   // stuck: the model is wrong
                }
            }
        }
        return true;
    };
    for (int ring : {17, 18, 24, 32, 96, 1024})
        for (unsigned seed = 1; seed <= 300; ++seed) {
            char what[96];
            std::snprintf(what, sizeof what, "dedupe never skips a needed wait (ring %d, seed %u)", ring, seed);
            if (!simulate(ring, 16, false, seed)) { check(false, what); break; }
        }
    {
        bool rule_ok = true;   // the rule refuses a ring that a group can fill
        for (size_t idx : {20u, 1000u}) rule_ok = rule_ok && !copy_wait_dedupe_ok(idx, 16, 16, 3, 3);
        check(rule_ok, "a ring of one group never dedupes");
        check(!copy_wait_dedupe_ok(32, 32, 16, 3, 3) && copy_wait_dedupe_ok(33, 32, 16, 3, 3), "the first round never dedupes");
        check(!copy_wait_dedupe_ok(40, 32, 16, 3, 4) && !copy_wait_dedupe_ok(40, 32, 16, 3, -1), "different events or none: wait");
        // the control: the PR's first rule (idx >= ring) is caught by this model
        bool caught = false;
        for (int ring : {17, 18, 20, 24, 32}) for (unsigned seed = 1; seed <= 600 && !caught; ++seed) caught = !simulate(ring, 16, true, seed);
        check(caught, "the model finds the stale-event race in the rule 'idx >= ring'");
    }

    // STRATA_PREFILL_STAGED_SPARSE_EV (staged_batch_events): the staged walk's batches close at max_batch entries, at
    // `group` staged entries or at the layer's end, and wait on their last staged entry
    {
        std::vector<bool> st(40, true);
        const auto need = staged_events(st, 128, 16);
        int n = 0;
        for (char c : need) n += c;
        check(n == 3 && need[15] && need[31] && need[39], "all staged: the 16th, the 32nd and the last");
    }
    {
        bool none = true;
        for (char c : staged_events(std::vector<bool>(50, false), 128, 16)) none = none && c == 0;
        check(none, "all resident: no event");
        check(staged_events({}, 128, 16).empty(), "empty layer");
    }
    {
        std::vector<bool> st(40);
        for (size_t j = 0; j < st.size(); ++j) st[j] = j % 2 == 0;
        const auto need = staged_events(st, 128, 16);
        check(need[30] && !need[15] && need[38], "resident entries do not count toward the group");
    }
    check(staged_events({true, true, false, false, true, false, false, false, false, true}, 4, 16) ==
              std::vector<char>({0, 1, 0, 0, 1, 0, 0, 0, 0, 1}),
          "a batch closed by max_batch waits on its last staged entry");
    check(staged_events({true, true, false, false, false}, 2, 16) == std::vector<char>({0, 1, 0, 0, 0}),
          "a last batch with nothing staged waits on nothing");
    {
        unsigned s = 12345;
        bool same = true;
        for (int it = 0; it < 2000 && same; ++it) {
            s = s * 1103515245u + 12345u;
            const size_t n = (s >> 8) % 300, mb = 1 + (s >> 4) % 140;
            const int group = 1 + (int) ((s >> 12) % 20);
            std::vector<bool> st(n);
            for (size_t j = 0; j < n; ++j) {
                s = s * 1103515245u + 12345u;
                st[j] = ((s >> 16) % 4) != 0;
            }
            same = staged_events(st, mb, group) == staged_by_walk(st, mb, group);
        }
        check(same, "staged_batch_events matches the walk on 2,000 random layers");
    }

    if (g_fail == 0) std::printf("copy_events_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
