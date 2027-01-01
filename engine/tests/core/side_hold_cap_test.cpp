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

    // 7. #12875: cvec mismatch (0 -> 1 and 1 -> 0) stays eligible in both q4_lite and legacy builds.
    {
        auto base = [](bool q4_lite) {
            EligibilityInput e{};
            e.enabled = true;
            e.single_stage = true;
            e.prompt_cache = 4;
            e.live_ok = true;
            e.live_tokens = 5887;
            e.prompt_tokens = 36;
            e.max_new = 64;
            e.q4_lite = q4_lite;
            return e;
        };
        for (const bool q4 : {true, false}) {
            for (const bool from_cvec : {false, true}) {
                for (const bool to_cvec : {false, true}) {
                    EligibilityInput e = base(q4);
                    e.cvec_cached = from_cvec;
                    e.want_cvec = to_cvec;
                    CHECK(can_side_hold(e));
                }
            }
            // Loop key mismatch stays blocked.
            { EligibilityInput e = base(q4); e.cvec_cached = false; e.want_cvec = true; e.loop_match = false; CHECK(!can_side_hold(e)); }
            // Shared safety invariants stay blocked even with cvec match or mismatch.
            { EligibilityInput e = base(q4); e.enabled = false; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.single_stage = false; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.tp2_active = true; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.batch = 1; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.prompt_cache = 0; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.has_req_imgs = true; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.has_live_imgs = true; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.live_ok = false; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.live_tokens = kDefaultMinPrefix - 1; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.from_live = true; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.resume = 1; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.slot_source = 0; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(q4); e.shared_kv = true; CHECK(!can_side_hold(e)); }
        }
        // q4_lite-specific guards.
        { EligibilityInput e = base(true); e.swapped_parked = true; CHECK(!can_side_hold(e)); }
        { EligibilityInput e = base(true); e.max_new = 0; CHECK(!can_side_hold(e)); }
        { EligibilityInput e = base(true); e.has_incoming = true; e.cvec_cached = false; e.want_cvec = true; CHECK(can_side_hold(e)); }
        { EligibilityInput e = base(true); e.borrow = true; e.cvec_cached = false; e.want_cvec = true; CHECK(can_side_hold(e)); }
        // Legacy (#else) guards.
        { EligibilityInput e = base(false); e.has_incoming = true; CHECK(!can_side_hold(e)); }
        { EligibilityInput e = base(false); e.borrow = true; CHECK(!can_side_hold(e)); }
        { EligibilityInput e = base(false); e.prompt_tokens = kDefaultMinPrefix; CHECK(!can_side_hold(e)); }
        // Non-q4_lite mixed-cvec must fit inside the fixed 4064-token hold (prompt_tokens + max_new <= 4064).
        for (const bool from_cvec : {false, true}) {
            const bool to_cvec = !from_cvec;
            // Reviewer case: 60K live chat, 36-tok side prompt, max_new=8192.
            {
                EligibilityInput e = base(false);
                e.live_tokens = 60000; e.prompt_tokens = 36; e.max_new = 8192;
                e.cvec_cached = from_cvec; e.want_cvec = to_cvec;
                CHECK(!can_side_hold(e));
                e.q4_lite = true;
                CHECK(can_side_hold(e));
            }
            // Exact boundary: 36 + 4028 == 4064 allowed; 36 + 4029 == 4065 blocked.
            { EligibilityInput e = base(false); e.prompt_tokens = 36; e.max_new = 4028; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(can_side_hold(e)); }
            { EligibilityInput e = base(false); e.prompt_tokens = 36; e.max_new = 4029; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(!can_side_hold(e)); }
            // Prompt past 4064, unbounded max_new, and overflow blocked.
            { EligibilityInput e = base(false); e.prompt_tokens = 4070; e.max_new = 1; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(false); e.prompt_tokens = 36; e.max_new = 0; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(false); e.prompt_tokens = 36; e.max_new = -1; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(!can_side_hold(e)); }
            { EligibilityInput e = base(false); e.prompt_tokens = 36; e.max_new = INT64_MAX; e.cvec_cached = from_cvec; e.want_cvec = to_cvec; CHECK(!can_side_hold(e)); }
        }
        // Q4 planner still sizes the same 60K/36/8192 request to 8320 tokens.
        {
            PlanInput in{};
            in.live_tokens = 60000; in.side_prompt_tokens = 36; in.side_max_new = 8192;
            in.max_cells = 131072; in.avail_ram = 16 * GiB;
            const auto r = plan_side_hold(in);
            CHECK(r.hold && r.save_upto == 8320);
        }
        // Same-mode non-q4_lite keeps existing behavior unchanged.
        for (const bool same : {false, true}) {
            EligibilityInput e = base(false);
            e.live_tokens = 60000; e.prompt_tokens = 36; e.max_new = 8192;
            e.cvec_cached = same; e.want_cvec = same;
            CHECK(can_side_hold(e));
        }
    }

    std::printf("side_hold_cap_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
