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
                     int64_t read_from = 0, bool from0 = true) {
        ++checks;
        const auto r = root_checkpoint_boundaries(ids, last, turn, min, read_from, from0);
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
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, -1, -1, 4815, false);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, 6000, 4815, false);
    // a read resumed past the system prompt's end (a later checkpoint of the same chat): nothing
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, -1, 7000, false);
    // a parked read that had started at token 0 (from0) and resumes past the header: the root, as before
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, 4815, 6000, 4900, true);
    // no boundary before the last turn, bad arguments, an empty prompt
    ok &= check(prompt(5000, {{0, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 0, -1, -1);
    ok &= check({}, 0, 2048, -1, -1);
    {
        ++checks;
        const auto r = root_checkpoint_boundaries(prompt(5000, {{0, sys}, {3000, user}}), 5000, -1, 2048, 0, true);
        ok &= r.first == -1 && r.system_end == -1;
    }
    if (!ok) return 1;
    std::printf("root_boundary_test OK (%d checks)\n", checks);
}
