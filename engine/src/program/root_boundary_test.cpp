#include "strata/program/root_boundary.hpp"

#include <cstdio>
#include <initializer_list>
#include <utility>
#include <vector>

int main() {
    using strata::program::root_checkpoint_boundaries;
    constexpr int64_t turn = 248045, sys = 8678, user = 846, asst = 74455;
    int checks = 0;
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
    ok &= check(prompt(5000, {{0, sys}, {3000, user}, {4990, asst}}), 4990, 2048, 3000, -1);
    ok &= check(prompt(5000, {{0, sys}, {1500, user}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, 4400);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 1024, -1, 1240);
    ok &= check(prompt(1700, {{0, sys}, {10, sys}, {1240, user}, {1690, asst}}), 1690, 2048, -1, -1);
    ok &= check(prompt(40000, {{0, sys}, {20000, sys}, {35000, user}, {39990, asst}}), 39990, 2048, 20000, 35000);
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, sys}, {6000, user}, {8990, asst}}), 8990, 2048, -1, 6000);
    ok &= check(prompt(9000, {{0, sys}, {10, sys}, {3000, user}, {5000, sys}, {8990, asst}}), 8990, 2048, -1, 3000);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{1, sys}, {11, sys}, {4400, user}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, 4815, -1);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5839, user}, {8990, asst}}), 8990, 1024, 4815, 5839);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {5838, user}, {8990, asst}}), 8990, 1024, 4815, -1);
    ok &= check(prompt(6000, {{0, sys}, {4815, sys}, {4823, user}, {5990, asst}}), 5990, 1024, -1, -1, 4815);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, 6000, 4815);
    ok &= check(prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}}), 8990, 1024, -1, -1, 7000);
    ok &= check(prompt(5000, {{0, sys}, {4990, asst}}), 4990, 2048, -1, -1);
    ok &= check(prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}}), 4990, 0, -1, -1);
    ok &= check({}, 0, 2048, -1, -1);
    {
        ++checks;
        const auto r = root_checkpoint_boundaries(prompt(5000, {{0, sys}, {3000, user}}), 5000, -1, 2048, 0);
        ok &= r.first == -1 && r.system_end == -1 && r.system_run == -1;
    }
    {
        const auto run = [&](const std::vector<int64_t>& ids, int64_t start) {
            ++checks;
            return root_checkpoint_boundaries(ids, 8990, turn, 1024, start).system_run;
        };
        const auto tools = prompt(9000, {{0, sys}, {4815, sys}, {6000, user}, {8990, asst}});
        ok &= run(tools, 0) == 6000 && run(tools, 7000) == 6000;
        ok &= run(prompt(9000, {{0, sys}, {6000, user}, {8990, asst}}), 0) == -1;
    }
    {
        strata::program::SeenPrefixes seen;
        const auto a = prompt(5000, {{0, sys}, {10, sys}, {4400, user}, {4990, asst}});
        auto b = a;
        b[100] += 1;
        auto c = a;
        c[4500] += 1;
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
        seen.used(a, 4400);
        ++checks;
        ok &= seen.split(a, 4400, false) && !seen.split(a, 4400, false);
        seen.used(b, 4399);
        ++checks;
        ok &= !seen.split(b, 4400, false);
    }
    {
        strata::program::SeenPrefixes seen;
        const auto a = prompt(12000, {{0, sys}, {11856, user}, {11990, asst}});
        auto b = a;
        b[11900] += 1;  // a different question
        auto other = a;
        other[100] += 1;
        auto check = [&](const auto& ids, int64_t start, bool resumed, int64_t expected) {
            ++checks;
            const auto at = strata::program::short_streamed_root(seen, ids, 11856, start, resumed);
            if (at != expected) std::printf("short root: expected %lld, got %lld\n",
                                             (long long) expected, (long long) at);
            ok &= at == expected;
        };
        check(a, 0, false, -1);
        check(a, 4096, true, -1);
        check(other, 0, false, -1);
        check(b, 0, false, 11856);
        check(b, 4096, true, 11856);
        check(b, 11856, false, -1);
        check(a, 0, false, 11856);
        check(other, 1200, false, -1);
        check(other, 11900, true, -1);
    }
    if (!ok) return 1;
    std::printf("root_boundary_test OK (%d checks)\n", checks);
}
