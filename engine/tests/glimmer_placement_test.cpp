// Host-only coverage of the SWA buffers actually used by the Glimmer engines.
#undef NDEBUG
#include "glimmer_planner.hpp"

#include <cassert>
#include <climits>
#include <cstdio>

using namespace strata::glimmer;

int main() {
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

    // K and V each store 2 heads of 128 values per SWA layer.
    // One Q8 block stores 32 values and a two-byte scale.
    for (auto fmt : {GlimmerKvFormat::Fp16, GlimmerKvFormat::Q8_0}) {
        const unsigned bytes_per_row = fmt == GlimmerKvFormat::Fp16 ? 2 * 128 * 2 : 8 * 34;
        for (int slots : {1, 2, 4, 5, 15, 16, 32, 64}) {
            req.requested_parallel = slots;
            for (int chunk : {64, 256, 4096, 8192}) {
                const auto plan = plan_glimmer_buffers(req, chunk, GlimmerKvFormat::Q4_1, fmt, false);
                const int writes = slots == 1 ? chunk : (slots >= 16 || chunk == 64 ? 64 : 256);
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
    // Find a budget where the optional history alone would force a spill.
    bool crossed = false;
    for (int mib = 18000; mib <= 26000 && !crossed; mib += 32) {
        req.vram_bytes[0] = mib * kMiB;
        auto extra = req;
        extra.kv_override = GlimmerKvFormat::Q4_1;
        extra.effective_chunk = 256;
        extra.reserve_rollback = true;
        const auto compact = buffers();
        if (plan_glimmer_placement(extra).total_cpu_ffn_bytes && !compact.total_cpu_ffn_bytes) {
            assert(!compact.swa_rollback && compact.swa_ring_tokens == 2304);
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
    std::puts("Glimmer SWA placement passed");
}
