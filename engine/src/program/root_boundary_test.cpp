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
    auto check = [&](const std::vector<int64_t>& ids, int64_t last, int64_t min, int64_t first, int64_t system_end) {
        ++checks;
        const auto r = root_checkpoint_boundaries(ids, last, turn, min);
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
    // no boundary before the last turn, bad arguments, an empty prompt
    ok &= check(prompt(5000, {{0, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 0, -1, -1);
    ok &= check({}, 0, 2048, -1, -1);
    {
        ++checks;
        const auto r = root_checkpoint_boundaries(prompt(5000, {{0, sys}, {3000, user}}), 5000, -1, 2048);
        ok &= r.first == -1 && r.system_end == -1;
    }
    if (!ok) return 1;
    std::printf("root_boundary_test OK (%d checks)\n", checks);
}
