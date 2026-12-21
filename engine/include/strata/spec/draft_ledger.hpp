#pragma once

#include "strata/spec/linear_draft_plan.hpp"
#include <cstdio>

namespace strata::spec::linear {

struct Totals {
    long long emitted = 0, steps = 0, rows = 0, offered = 0, accepted = 0;
    long long tried[max_rows - 1]{}, taken[max_rows - 1]{};
    bool invalid = false;

    void observe(int count, int keep) {
        if (count > max_rows || keep < 1 || keep > count) {
            invalid = true;
            return;
        }
        ++steps;
        rows += count;
        offered += count - 1;
        accepted += keep - 1;
        // Count all offered depths even when an earlier rejection cuts the prefix short.
        for (int i = 1; i < count; ++i) {
            ++tried[i - 1];
            taken[i - 1] += i < keep;
        }
    }

    void report(const char* source, int slot, bool gen = false) const {
        if (invalid) {
            std::fprintf(stderr, "strata ledger: invalid prefix length\n");
            return;
        }
        if (!steps) return;
        const auto delta = emitted - steps - accepted;
        std::fprintf(stderr, "strata ledger: slot=%d kind=%s emitted=%lld selected=%lld state=%s\n", slot,
                     gen ? "gen" : "bgen", emitted, steps + accepted, offered ? "active" : "no_proposals");
        // GEN may emit its first token with the last prompt row, outside speculative decoding.
        if (delta != 0 && !(gen && delta == 1)) {
            std::fprintf(stderr, "strata ledger: selected rows differ from emissions\n");
            return;
        }
        std::fprintf(stderr, "strata linear: source=%s slot=%d steps=%lld rows=%lld offered=%lld accepted=%lld by_depth=",
                     source, slot, steps, rows, offered, accepted);
        for (int i = 0; i < max_rows - 1 && tried[i]; ++i)
            std::fprintf(stderr, "%s%lld/%lld", i ? "," : "", taken[i], tried[i]);
        std::fputc('\n', stderr);
    }
};

struct Request {
    Totals totals{};
    std::uint64_t generation = 0;

    void start(std::uint64_t next, const char* source, int slot) {
        if (next == generation) return;
        totals.report(source, slot);
        totals = {};
        generation = next;
    }
};

} // namespace strata::spec::linear
