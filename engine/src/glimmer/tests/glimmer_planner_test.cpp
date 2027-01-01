// SPDX-License-Identifier: MIT
// Pure-host regression test for glimmer_planner.hpp:
//   - GL-04: monotonic prefill_chunk selection across 12/16/24/32 GB NVIDIA & AMD Win/Linux
//   - #11064: Windows RDNA2/3/3.5/4 WDDM chunk caps and 512 step-down
//   - #11809: multi-slot (2..15) chunk scaling up to kGlimmerSlotPiece=1024
//   - #12364: SWA ring sizing, swa_kv_override, swa_window, plan_glimmer_buffers rollback protection
//   - #12760 / #11621: CLI work reserve floor & headless reserve override
#undef NDEBUG
#include "../glimmer_planner.hpp"

#include <cassert>
#include <climits>
#include <cstdio>
#include <cstdlib>

using namespace strata::glimmer;

namespace {

GlimmerPlacementRequest make_rdna_req(GlimmerArchClass arch, uint64_t vram_gib, bool is_windows) {
    GlimmerPlacementRequest req{};
    req.n_gpus = 1;
    req.is_windows = is_windows;
    req.arch_override = arch;
    req.vram_bytes[0] = vram_gib * kGiB;
    req.host_ram_available_bytes = 48ull * kGiB;
    req.total_active_bytes = 12ull * kGiB + 512ull * kMiB;
    req.draft_bytes = 1536ull * kMiB;
    req.selector_bytes = 512ull * kMiB;
    req.requested_ctx = 131072;
    req.requested_parallel = 1;
    req.kv_override = GlimmerKvFormat::Q8_0;
    return req;
}

void check_eq(const char* name, int got, int want) {
    if (got != want) {
        std::fprintf(stderr, "[FAIL] %s: got=%d, want=%d\n", name, got, want);
        std::exit(1);
    }
    std::printf("[PASS] %s: %d\n", name, got);
}

void check_ge(const char* name, int got, int min_want) {
    if (got < min_want) {
        std::fprintf(stderr, "[FAIL] %s: got=%d, want>=%d\n", name, got, min_want);
        std::exit(1);
    }
    std::printf("[PASS] %s: %d (>= %d)\n", name, got, min_want);
}

} // namespace

int main() {
    // 1. #11064: Windows RDNA WDDM chunk caps & step-down.
    check_eq("win_rdna3_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna3, 24, true)).prefill_chunk, 512);
    check_eq("win_rdna35_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna35, 24, true)).prefill_chunk, 512);
    check_eq("win_rdna4_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna4, 24, true)).prefill_chunk, 1024);
    check_eq("win_rdna2_24gb", plan_glimmer_placement(make_rdna_req(GlimmerArchClass::Rdna2, 24, true)).prefill_chunk, 256);
    {
        // Tight RDNA4 Windows card: 1024 exceeds usable headroom, cleanly steps down to 512.
        auto tight_r4 = make_rdna_req(GlimmerArchClass::Rdna4, 18, true);
        tight_r4.total_active_bytes = 13ull * kGiB;
        check_eq("win_rdna4_tight_steps_to_512", plan_glimmer_placement(tight_r4).prefill_chunk, 512);
    }

    // 2. GL-04: Monotonic 16 GB BwSmall (RTX 5060 Ti) chunk scaling across IQ3_XXS / IQ2_XS / 32K / 128K.
    {
        GlimmerPlacementRequest r{};
        r.n_gpus = 1;
        r.is_windows = false;
        r.sm_major = 12; r.sm_minor = 0; r.sm_count = 36;
        r.vram_bytes[0] = 16ull * kGiB;
        r.host_ram_available_bytes = 64ull * kGiB;
        r.total_active_bytes = 12ull * kGiB; // IQ3_XXS 30B
        r.draft_bytes = 1536ull * kMiB;
        r.selector_bytes = 512ull * kMiB;
        r.requested_parallel = 1;
        r.kv_override = GlimmerKvFormat::Q8_0;
        r.swa_kv_override = GlimmerKvFormat::Q8_0;

        r.requested_ctx = 131072;
        const auto p128 = plan_glimmer_placement(r);
        check_ge("bwsmall_16gb_iq3xxs_128k_q8", p128.prefill_chunk, 512);

        r.requested_ctx = 32768;
        const auto p32 = plan_glimmer_placement(r);
        check_ge("bwsmall_16gb_iq3xxs_32k_q8", p32.prefill_chunk, 1024);

        // Verify strict monotonicity as VRAM increases from 14 GiB -> 24 GiB on BwSmall (caps at 2048) vs BwBig (4096).
        int prev_chunk = 0;
        for (uint64_t gib : {14ull, 16ull, 18ull, 20ull, 24ull}) {
            r.vram_bytes[0] = gib * kGiB;
            const int c = plan_glimmer_placement(r).prefill_chunk;
            assert(c >= prev_chunk);
            prev_chunk = c;
        }
        check_eq("bwsmall_max_chunk_cap_2048", prev_chunk, 2048);
        r.sm_count = 170; // BwBig (RTX 5090 / PRO 6000) keeps 4096
        r.vram_bytes[0] = 32ull * kGiB;
        check_eq("bwbig_max_chunk_4096", plan_glimmer_placement(r).prefill_chunk, 4096);
        std::printf("[PASS] bwsmall_vs_bwbig_monotonic_chunk_ladder (bwsmall=%d, bwbig=4096)\n", prev_chunk);
    }

    // 3. #11809: Multi-slot (2..15) scales up to kGlimmerSlotPiece=1024 when VRAM fits.
    {
        GlimmerPlacementRequest r{};
        r.n_gpus = 1;
        r.sm_major = 12; r.sm_minor = 0; r.sm_count = 170;
        r.vram_bytes[0] = 32ull * kGiB;
        r.host_ram_available_bytes = 64ull * kGiB;
        r.total_active_bytes = 17ull * kGiB;
        r.draft_policy = GlimmerDraftPolicy::Off;
        r.requested_ctx = 32768;
        r.requested_parallel = 4;
        r.kv_override = GlimmerKvFormat::Q4_1;
        const auto p4 = plan_glimmer_placement(r);
        check_eq("multislot_4_32gb_chunk_1024", p4.prefill_chunk, kGlimmerSlotPiece);
        check_eq("multislot_4_swa_ring", p4.swa_ring_tokens, kGlimmerSwaWindow + kGlimmerSlotPiece);
    }

    // 4. #12364: SWA format override, buffer budgeting, and rollback never causing avoidable spill/KV demotion.
    {
        GlimmerPlacementRequest req{};
        req.vram_bytes[0] = 32ull * kGiB;
        req.total_active_bytes = 20ull * kGiB;
        req.host_ram_available_bytes = 64ull * kGiB;
        req.requested_ctx = 32768;
        req.requested_parallel = 64;
        req.draft_policy = GlimmerDraftPolicy::Off;
        const auto automatic = plan_glimmer_placement(req);
        assert(automatic.swa_kv_format == GlimmerKvFormat::Q8_0);
        req.swa_kv_override = GlimmerKvFormat::Fp16;
        assert(plan_glimmer_placement(req).swa_kv_format == GlimmerKvFormat::Fp16);

        for (auto fmt : {GlimmerKvFormat::Fp16, GlimmerKvFormat::Q8_0}) {
            const unsigned bytes_per_row = fmt == GlimmerKvFormat::Fp16 ? 2 * 128 * 2 : 8 * 34;
            for (int slots : {1, 2, 4, 5, 15, 16, 32, 64}) {
                req.requested_parallel = slots;
                for (int chunk : {64, 256, 1024, 4096, 8192}) {
                    const auto plan = plan_glimmer_buffers(req, chunk, GlimmerKvFormat::Q4_1, fmt, false);
                    const int writes = (slots >= 16) ? std::min(chunk, 64) : chunk;
                    assert(plan.parallel == slots && plan.ctx == 32768 && plan.prefill_chunk == chunk);
                    assert(plan.swa_ring_tokens == 2048 + writes && plan.swa_kv_format == fmt);
                    assert(plan.swa_kv_bytes == 2ull * bytes_per_row * 39 * slots * (2048 + writes));
                }
            }
        }
        req.requested_parallel = 4;
        auto buffers = [&] {
            return plan_glimmer_buffers(req, 256, GlimmerKvFormat::Q4_1, GlimmerKvFormat::Fp16, true);
        };
        assert(buffers().swa_rollback && buffers().swa_ring_tokens == 4096);

        bool crossed = false;
        for (int mib = 20000; mib <= 28000 && !crossed; mib += 32) {
            req.vram_bytes[0] = static_cast<uint64_t>(mib) * kMiB;
            auto extra = req;
            extra.kv_override = GlimmerKvFormat::Q4_1;
            extra.effective_chunk = 256;
            extra.reserve_rollback = true;
            const auto compact = buffers();
            const auto forced = plan_glimmer_placement(extra);
            if ((forced.total_cpu_ffn_bytes > 0 || forced.kv_resident_layers < compact.kv_resident_layers) &&
                compact.total_cpu_ffn_bytes == 0 && !compact.swa_rollback) {
                assert(compact.swa_ring_tokens == 2304);
                crossed = true;
            }
        }
        assert(crossed);

        req.vram_bytes[0] = 12ull * kGiB;
        const auto tight = buffers();
        assert(tight.total_cpu_ffn_bytes > 0 && !tight.swa_rollback && tight.swa_ring_tokens == 2304);

        req.swa_window = 1024;
        assert(buffers().swa_ring_tokens == 1280);
        for (int window : {0, 32768, INT_MAX}) {
            req.swa_window = window;
            assert(plan_glimmer_placement(req).swa_ring_tokens == 32768);
            assert(buffers().swa_ring_tokens == 32768);
        }
        req.requested_ctx = 512;
        req.swa_window = 2048;
        assert(plan_glimmer_placement(req).swa_ring_tokens == 512);
        assert(buffers().swa_ring_tokens == 512);
        std::printf("[PASS] swa_buffer_budgeting_and_rollback (#12364)\n");
    }

    // 5. #12760 & #11621: CLI --vram-reserve-mib floor vs headless exact reserve override.
    {
        GlimmerPlacementRequest r{};
        r.n_gpus = 1;
        r.is_windows = true;
        r.vram_bytes[0] = 16ull * kGiB;
        r.host_ram_available_bytes = 64ull * kGiB;
        r.total_active_bytes = 12ull * kGiB;
        r.draft_policy = GlimmerDraftPolicy::Off;
        r.requested_ctx = 32768;

        const auto base = plan_glimmer_placement(r);
        assert(base.vram_safety_reserve_bytes == 1280ull * kMiB);

        // Floor mode (--vram-reserve-mib): smaller value cannot lower OS safety reserve.
        r.vram_reserve_override_bytes = 512ull * kMiB;
        r.vram_reserve_is_floor = true;
        assert(plan_glimmer_placement(r).vram_safety_reserve_bytes == 1280ull * kMiB);

        // Floor mode: larger "Leave room for my work" reserve (4 GiB) reduces usable VRAM accordingly.
        r.vram_reserve_override_bytes = 4096ull * kMiB;
        r.vram_reserve_is_floor = true;
        const auto work = plan_glimmer_placement(r);
        assert(work.vram_safety_reserve_bytes == 4096ull * kMiB);
        assert(work.usable_vram_bytes[0] == 12ull * kGiB);
        assert(work.usable_vram_bytes[0] < base.usable_vram_bytes[0]);

        // Exact headless override mode (GLIMMER_VRAM_RESERVE_MIB=256 on Linux V100, #11621).
        r.is_windows = false;
        r.vram_reserve_override_bytes = 256ull * kMiB;
        r.vram_reserve_is_floor = false;
        const auto headless = plan_glimmer_placement(r);
        assert(headless.vram_safety_reserve_bytes == 256ull * kMiB);
        assert(headless.usable_vram_bytes[0] == 16ull * kGiB - 256ull * kMiB);
        std::printf("[PASS] vram_reserve_floor_and_headless_override (#12760/#11621)\n");
    }

    std::printf("glimmer_planner_test: ALL PASSED\n");
    return 0;
}
