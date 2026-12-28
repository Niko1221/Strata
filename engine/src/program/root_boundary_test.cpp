#include "strata/program/root_boundary.hpp"

#include <cstdio>
#include <initializer_list>
#include <utility>
#include <vector>

int main() {
    using strata::program::root_checkpoint_boundaries;
    constexpr int64_t turn = 248045, sys = 8678, user = 846, asst = 74455;
    int checks = 0;
    // <|im_start|> role ... at each position given, filler 7 elsewhere
    auto prompt = [&](int64_t n, std::initializer_list<std::pair<int64_t, int64_t>> turns) {
        std::vector<int64_t> ids(std::size_t(n), 7);
        for (const auto& [at, role] : turns) {
            ids[std::size_t(at)] = turn;
            ids[std::size_t(at + 1)] = role;
        }
        return ids;
    };
    auto check = [&](const std::vector<int64_t>& ids, int64_t last, int64_t min, int64_t first, int64_t system_end,
                     int64_t read_start = 0) {
        ++checks;
        const auto r = root_checkpoint_boundaries(ids, last, turn, min, read_start);
        if (r.first != first || r.system_end != system_end) {
            std::printf("check %d: first %lld (want %lld), system_end %lld (want %lld)\n", checks, (long long) r.first,
                        (long long) first, (long long) r.system_end, (long long) system_end);
            return false;
        }
        return true;
    };
    bool ok = true;
    // Flash-Next: one merged system turn, then the user turn: the root as before, nothing else
    ok &= check(prompt(5000, {{0, sys}, {3000, user}, {4990, asst}}), 4990, 2048, 3000, -1);
    ok &= check(prompt(5000, {{0, sys}, {1500, user}, {4990, asst}}), 4990, 2048, -1, -1);
    // Qwen4 without tools: a 10-token header turn, the client's system prompt as the second system turn
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, 4400);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 1024, -1, 1240);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 2048, -1, -1);
    // Qwen4 with tools: the header turn holds the tools (first qualifies) and the system prompt follows: both
    ok &= check(prompt(40000, {{0, sys}, {20000, sys}, {35000, user}, {39990, asst}}), 39990, 2048, 20000, 35000);
    // several system turns in a row, then the user
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, sys}, {6000, user}, {8990, asst}}), 8990, 2048, -1, 6000);
    // a later system turn (after a user turn) is not part of the run
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, user}, {5000, sys}, {8990, asst}}), 8990, 2048, -1, 3000);
    // the system run reaches the new turn's header: no boundary to share
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    // no turn token at 0 (a BOS first): the first boundary only
    ok &= check(prompt(5000, {{1, sys}, {11, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, -1);
    // a short system prompt after a long tools header (45 tools + "Be brief."): the header only, the system prompt's
    // end would add 8 tokens; the end counts from the header's checkpoint, so the gap has to reach the threshold
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, 4815, -1);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5839, user}, {8990, asst}}), 8990, 1024, 4815, 5839);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5838, user}, {8990, asst}}), 8990, 1024, 4815, -1);
    // a read resumed from the header's checkpoint (same tools, new system prompt): no root; the system prompt's end
    // counts from where the read starts
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, -1, -1, 4815);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, 6000, 4815);
    // a read resumed past the system prompt's end (a later checkpoint of the same chat): nothing
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, -1, 7000);
    // no boundary before the last turn, bad arguments, an empty prompt
    ok &= check(prompt(5000, {{0, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 0, -1, -1);
    ok &= check({}, 0, 2048, -1, -1);
    {
        ++checks;
        const auto r = root_checkpoint_boundaries(prompt(5000, {{0, sys}, {3000, user}}), 5000, -1, 2048, 0);
        ok &= r.first == -1 && r.system_end == -1 && r.system_run == -1;
    }
    {
        // the end of the system prompt is known (its checkpoint is kept) also where the read needs no cut for it
        const auto run = [&](const std::vector<int64_t>& ids, int64_t start) {
            ++checks;
            return root_checkpoint_boundaries(ids, 8990, turn, 1024, start).system_run;
        };
        const auto tools = prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}});
        ok &= run(tools, 0) == 6000 && run(tools, 7000) == 6000;
        ok &= run(prompt(9000, {{0, sys}, {6000, user}, {8990, asst}}), 0) == -1;   // one system turn: the root itself
    }
    {
        // a system prompt is split from the second request on; an interrupted read of one request is not a second one
        strata::program::SeenPrefixes seen;
        const auto a = prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}});
        auto b = a;
        b[100] += 1;                           // another system prompt of the same length
        auto c = a;
        c[4500] += 1;                          // the same system prompt, another question
        const auto expect = [&](bool got, bool want, const char* what) {
            ++checks;
            if (got != want) std::printf("SeenPrefixes: %s: got %d\n", what, int(got));
            ok &= got == want;
        };
        expect(seen.split(a, 4400, false), false, "first request");
        expect(seen.split(a, 4400, true), false, "its own resumed read");
        expect(seen.split(b, 4400, false), false, "another system prompt");
        expect(seen.split(a, 4399, false), false, "another length");
        expect(seen.split(c, 4400, false), true, "second request");
        expect(seen.split(c, 4400, true), true, "the second request's resumed read");
        seen.used(a, 4400);
        expect(seen.split(a, 4400, false), true, "its used checkpoint was lost");
        expect(seen.split(a, 0, false) || seen.split(a, 5001, false), false, "bad lengths");
        for (int i = 0; i < int(strata::program::SeenPrefixes::kKeep); ++i) {
            auto d = a;
            d[200] += 1 + i;
            seen.split(d, 4400, false);
        }
        expect(seen.split(a, 4400, false), false, "forgotten after kKeep others");
    }
    {
        // two clients that take turns lose each other's checkpoint before it is used: fewer and fewer reads are split
        strata::program::SeenPrefixes seen;
        const auto a = prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}});
        auto b = a;
        b[100] += 1;
        for (const auto& p : {a, b}) {
            std::vector<int> at;
            for (int i = 1; i <= 64; ++i)
                if (seen.split(p, 4400, false)) at.push_back(i);
            ++checks;
            const bool good = at == std::vector<int>{2, 6, 14, 30, 46, 62};
            if (!good) std::printf("SeenPrefixes: lost checkpoints: %zu splits\n", at.size());
            ok &= good;
        }
        seen.used(a, 4400);                    // one that is used ends the waiting
        ++checks;
        ok &= seen.split(a, 4400, false) && !seen.split(a, 4400, false);
        seen.used(b, 4399);                    // not this prefix
        ++checks;
        ok &= !seen.split(b, 4400, false);
    }
    if (!ok) return 1;
    std::printf("root_boundary_test OK (%d checks)\n", checks);
}
