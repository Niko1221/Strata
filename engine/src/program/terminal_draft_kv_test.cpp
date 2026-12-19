#include "strata/core/serve_stop_bound.hpp"
#include "strata/program/draft_kv_plan.hpp"

#include <array>
#include <cstdio>

namespace {
using strata::program::draft_kv::finish_serial_window;
using strata::program::draft_kv::TerminalResult;

bool check_window(int remaining, int eog, int expected_kept, std::array<int, 6> expected) {
    // Three verified outputs match the following inputs. The fourth rejects its speculative successor.
    const std::array<int, 5> inputs{1, 2, 3, 4, 5};
    const std::array<int, 5> outputs{2, 3, 4, 9, 6};
    const std::array<int, 5> target_residual{10, 20, 30, 40, 50};
    int accepted = 1;
    while (accepted < (int) inputs.size() && inputs[accepted] == outputs[accepted - 1]) ++accepted;
    const int kept = strata::core::serve_stop_bound(accepted, remaining, outputs.data(), [=](int id) { return id == eog; });

    // Cell zero represents the unchanged prefix. The speculative values used different source residuals.
    std::array<int, 6> kv{100, 102, 203, 304, 405, 506};
    int calls = 0;
    const auto result = finish_serial_window(true, false, kept, true, [&](int rows) {
        ++calls;
        if (rows != expected_kept) return false;
        for (int i = 0; i < rows; ++i) kv[i + 1] = target_residual[i] + outputs[i];
        return true;
    });
    return result == TerminalResult::ready && calls == 1 && kv == expected;
}
}  // namespace

int main() {
    if (!check_window(5, 3, 2, {100, 12, 23, 304, 405, 506}) ||
        !check_window(3, -1, 3, {100, 12, 23, 34, 405, 506})) {
        std::fputs("EOG and length catch-up must replace retained draft K/V and stop before the rejected suffix\n", stderr);
        return 1;
    }

    int calls = 0;
    auto projection = [&](int) { ++calls; return false; };
    if (finish_serial_window(true, false, 1, true, projection) != TerminalResult::ready ||
        finish_serial_window(false, false, 2, true, projection) != TerminalResult::ready ||
        finish_serial_window(true, true, 3, true, projection) != TerminalResult::ready ||
        finish_serial_window(true, false, 2, false, projection) != TerminalResult::needs_replay ||
        calls != 0) {
        std::fputs("skip catch-up without reusable rows, for merged prompts or for an unsupported mode\n", stderr);
        return 1;
    }
    if (finish_serial_window(true, false, 2, true, projection) != TerminalResult::failed || calls != 1) {
        std::fputs("a failed projection must prevent publication\n", stderr);
        return 1;
    }
    return 0;
}
