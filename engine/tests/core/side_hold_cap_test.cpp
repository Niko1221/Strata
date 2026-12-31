// Unit tests for dynamic in-place side-request hold prefix planner (#12460). No GPU, no model.
#include "strata/program/side_hold_cap.hpp"

#include <cstdio>
#include <cstring>

namespace {
int g_pass = 0, g_fail = 0;
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)
}  // namespace

int main() {
    using namespace strata::program::side_hold;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // 1. Issue #12460 exact case: 157K live chat, 3629-tok side prompt + 2048 max_new -> dynamically holds 5760 tokens!
    {
        PlanInput in{};
        in.live_tokens = 157568;
        in.side_prompt_tokens = 3629;
        in.side_max_new = 2048;
        in.max_cells = 262144;
        in.bytes_per_cell_total = 28 * 1024;   // ~28 KiB/tok -> ~110 MiB at 4096
        in.fixed_state_bytes = 64 * MiB;
        in.avail_ram = 8 * GiB;
        in.ram_floor_bytes = 512 * MiB;
        const auto r = plan_side_hold(in);
        CHECK(r.hold);
        CHECK(r.save_upto == 5760);
        CHECK(in.side_prompt_tokens + in.side_max_new <= r.save_upto - kSafetyMarginTokens);
    }

    // 2. @beck-8 case: 75K live chat, 2407-tok side prompt + 4096 max_new -> dynamically holds 6592 tokens!
    {
        PlanInput in{};
        in.live_tokens = 75266;
        in.side_prompt_tokens = 2407;
        in.side_max_new = 4096;
        in.max_cells = 1048576;
        in.bytes_per_cell_total = 28 * 1024;
        in.fixed_state_bytes = 64 * MiB;
        in.avail_ram = 16 * GiB;
        in.ram_floor_bytes = 512 * MiB;
        const auto r = plan_side_hold(in);
        CHECK(r.hold);
        CHECK(r.save_upto == 6592);
    }

    // 3. Short side request (500 + 512) keeps lean 4096 prefix!
    {
        PlanInput in{};
        in.live_tokens = 100000;
        in.side_prompt_tokens = 500;
        in.side_max_new = 512;
        in.max_cells = 131072;
        in.bytes_per_cell_total = 28 * 1024;
        in.fixed_state_bytes = 64 * MiB;
        in.avail_ram = 4 * GiB;
        in.ram_floor_bytes = 512 * MiB;
        const auto r = plan_side_hold(in);
        CHECK(r.hold && r.save_upto == 4096);
    }

    // 4. Explicit --conversation-cache-side-prefix 32768 allows 20K side request on 100K live chat.
    {
        PlanInput in{};
        in.live_tokens = 100000;
        in.side_prompt_tokens = 12000;
        in.side_max_new = 8000;
        in.max_cells = 131072;
        in.configured_cap = 32768;
        in.bytes_per_cell_total = 28 * 1024;
        in.fixed_state_bytes = 64 * MiB;
        in.avail_ram = 16 * GiB;
        in.ram_floor_bytes = 512 * MiB;
        const auto r = plan_side_hold(in);
        CHECK(r.hold && r.save_upto == 20032);
    }

    // 5. Tight RAM refuses large prefix cleanly instead of OOMing.
    {
        PlanInput in{};
        in.live_tokens = 100000;
        in.side_prompt_tokens = 8000;
        in.side_max_new = 4096;
        in.max_cells = 131072;
        in.bytes_per_cell_total = 28 * 1024;
        in.fixed_state_bytes = 64 * MiB;
        in.avail_ram = 600 * MiB;
        in.ram_floor_bytes = 512 * MiB;
        const auto r = plan_side_hold(in);
        CHECK(!r.hold && std::strcmp(r.reason, "ram_short") == 0);
    }

    // 6. Unbounded or >cap side request falls back to normal park (F10 safety invariant).
    {
        PlanInput in{};
        in.live_tokens = 100000;
        in.side_prompt_tokens = 10000;
        in.side_max_new = 10000;
        in.max_cells = 131072;
        in.avail_ram = 32 * GiB;
        const auto r = plan_side_hold(in);
        CHECK(!r.hold && std::strcmp(r.reason, "exceeds_cap") == 0);
    }

    std::printf("side_hold_cap_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
