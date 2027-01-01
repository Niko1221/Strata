// Dedicated host-only regression & execution-planning tests for NemoChonk ncx.
// Keeps #11742's test_ncx_batch.cpp untouched and independently testable.
#undef NDEBUG
#include "strata/core/serve_stop_bound.hpp"
#include "ncx_batch_plan.hpp"
#include "ncx_plan_json.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

constexpr int NCX_MAX_SLOTS = 4, VOCAB = 128;
static double clock_s = 0;
static double now_s() { return clock_s; }

struct Engine {
    int mapped[NCX_MAX_SLOTS]{}, high_water[NCX_MAX_SLOTS]{};
    std::atomic<uint64_t>* interrupt = nullptr;
    uint64_t interrupt_seq = 0;
    int batch_slots = NCX_MAX_SLOTS, pos = 0, prefill_slot = 0, Tmax = 512, max_ctx = 2048;
    int borrowed = 0, budget = 1 << 20, pp_max = 0;
    std::vector<int> prefill_widths;
    struct { uint64_t hits = 0, misses = 0; } tier;
    std::function<bool(int)> reclaim_idle;
    std::function<void()> on_decode;
    bool pp_on = false;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{}, unavailable = -1;
    float d_logits[NCX_MAX_SLOTS * VOCAB]{};
    bool batch_decode = false, decoded = false;
    std::vector<int> history[NCX_MAX_SLOTS], widths;
    int resets[NCX_MAX_SLOTS]{}, forwarded[NCX_MAX_SLOTS]{};

    void trim_slot(int i, int keep = 0, bool = true) { mapped[i] = std::min(mapped[i], keep); }
    bool ensure_kv_for(int n, int i) {
        if (i == unavailable || n > max_ctx) return false;
        for (;;) {
            int needed = std::max(n, mapped[i]);
            for (int j = 0; j < batch_slots; ++j) if (j != i) needed += mapped[j];
            if (needed <= budget) break;
            if (!reclaim_idle || !reclaim_idle(i)) return false;
        }
        mapped[i] = std::max(mapped[i], n);
        high_water[i] = std::max(high_water[i], mapped[i]);
        return true;
    }
    void clear_slot(int i) { history[i].clear(); ++resets[i]; }
    int pp_begin(int n, int tmax) {
        assert(!pp_on && mapped[prefill_slot] >= pos + n);
        pp_on = true;
        return borrowed = std::max(n, tmax);
    }
    void pp_end() { assert(pp_on); pp_on = false; borrowed = 0; }
    void forward(const int* ids, int n) {
        assert(n > 0 && n <= (pp_on ? borrowed : Tmax));
        assert(!batch_decode || !pp_on);
        tier.hits += n;
        ++tier.misses;
        decoded = batch_decode;
        if (batch_decode) widths.push_back(n);
        else prefill_widths.push_back(n);
        for (int r = 0; r < n; ++r) {
            const int i = batch_decode ? row_slot[r] : prefill_slot;
            assert((int)history[i].size() == (batch_decode ? row_pos[r] : pos + r));
            assert((int)history[i].size() < mapped[i]);
            ++forwarded[i];
            history[i].push_back(ids[r]);
        }
        pos += n;
        if (batch_decode && on_decode) on_decode();
        if (!batch_decode && interrupt) {
            interrupt->store(interrupt_seq);
            interrupt = nullptr;
        }
    }
    void logits(int, int n) {
        for (int r = 0; r < n; ++r) {
            const auto& seq = history[decoded ? row_slot[r] : prefill_slot];
            d_logits[r * VOCAB] = (float)(seq.back() + 1);
        }
    }
    void argmax_rows(int n, int* tokens) const {
        for (int i = 0; i < n; ++i) tokens[i] = argmax_row0(i);
    }
    int argmax_row0(int row) const { return (int)d_logits[row * VOCAB]; }
};

struct NcxCkpt {
    std::vector<int> toks, state;
};
static void ncx_ckpt_save(Engine& e, NcxCkpt& c, int i) { c.state = e.history[i]; }
static void ncx_ckpt_restore(Engine& e, const NcxCkpt& c, bool, int i) {
    e.history[i] = c.state;
    e.pos = (int)c.state.size();
}
static int ncx_sample_gpu_ptr(Engine&, const float* row, std::vector<float>&, float, float, float, int,
                              std::mt19937_64& rng) {
    return (int)*row + (int)(rng() % 3);
}
struct NcxBatchSampler {
    void prepare(Engine&, int, float, float, float, int) {}
    int sample_row(Engine& e, int r, std::vector<float>& row, float temp, float top_p, float min_p,
                   int top_k, std::mt19937_64& rng) {
        return ncx_sample_gpu_ptr(e, e.d_logits + r * VOCAB, row, temp, top_p, min_p, top_k, rng);
    }
};

#include "ncx_batch.inc"

static int g_failures = 0;
static void check(bool cond, const char* name) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", name);
        ++g_failures;
    } else {
        std::fprintf(stderr, "PASS: %s\n", name);
    }
}

// T-P5-01: Exclusive GEN discard on an active slot must not leave running/active desynchronized.
static void test_tp5_01_exclusive_discard_active_slot() {
    Engine e;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, pause[NCX_MAX_SLOTS]{}, stop{0};
    NcxBatch b(e, scratch, cancel, pause);
    uint64_t seq = 0;
    b.admit(0, ++seq, stop, {10, 11}, 4, 0, 1, 0, 0, std::mt19937_64(1), {}, true);
    check(b.slots[0].active && b.running == 1, "T-P5-01 setup: slot 0 active");
    check(!b.prepare_exclusive_slot0() && b.slots[0].active && b.running == 1,
          "T-P5-01: prepare_exclusive_slot0 refuses while batch slots are active");
    b.park_slot(0);
    b.discard(0);
    check(!b.slots[0].active && b.running == 0, "T-P5-01: discard clears active flag and decrements running");
    check(b.prepare_exclusive_slot0(), "T-P5-01: prepare_exclusive_slot0 succeeds once batch is idle");
}

// N-1: Tight VRAM with all other slots parked mid-prefill must reclaim LRU parked slot rather than deadlock.
static void test_n1_parked_slot_reclaim_deadlock() {
    Engine e;
    e.budget = 1600;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, pause[NCX_MAX_SLOTS]{}, stop{0};
    NcxBatch b(e, scratch, cancel, pause);
    int parks = 0;
    b.conv_park = [&](int, const std::vector<int>&, const NcxCkpt&, int, uint64_t) { ++parks; };
    uint64_t seq = 0;
    std::vector<int> longp(800, 31);
    for (int i = 0; i < 3; ++i) {
        e.interrupt = &pause[i];
        e.interrupt_seq = seq + 1;
        b.admit(i, ++seq, stop, longp, 2, 0, 1, 0, 0, std::mt19937_64(10 + i), {}, true);
    }
    check(b.slots[0].parked && b.slots[1].parked && b.slots[2].parked &&
              e.mapped[0] == 512 && e.mapped[1] == 512 && e.mapped[2] == 512,
          "N-1 setup: slots 0..2 parked at 512 each (1536/1600)");
    std::vector<int> shortp(128, 73);
    b.admit(3, ++seq, stop, shortp, 1, 0, 1, 0, 0, std::mt19937_64(99), {}, true);
    check(e.history[3] == shortp && b.slots[3].last == 74,
          "N-1: slot 3 admits cleanly by reclaiming LRU parked slot");
    check(!b.slots[0].parked && b.slots[0].prefix.empty() && e.mapped[0] == 0,
          "N-1: LRU parked slot 0 evicted cleanly");
    check(b.slots[1].parked && b.slots[2].parked && parks == 0,
          "N-1: newer parked slots preserved and partial prefill never parked to RAM");
}

// N-2: Pre-cancelled admit() on a slot holding a prior cached conversation must preserve it (or park it).
static void test_n2_precancelled_admit_preserves_cache() {
    Engine e;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, pause[NCX_MAX_SLOTS]{}, stop{0};
    NcxBatch b(e, scratch, cancel, pause);
    int parks = 0;
    b.conv_park = [&](int, const std::vector<int>&, const NcxCkpt&, int, uint64_t) { ++parks; };
    uint64_t seq = 0;
    std::vector<int> prior(20, 44);
    b.admit(0, ++seq, stop, prior, 1, 0, 1, 0, 0, std::mt19937_64(7), {}, true);
    check(b.slots[0].prefix == prior && e.mapped[0] == 20 && !b.slots[0].active,
          "N-2 setup: slot 0 holds cached prior conversation");

    // Pre-cancel the incoming admission before admit() runs.
    cancel[0].store(seq + 1);
    e.high_water[0] = 20;
    b.admit(0, ++seq, stop, std::vector<int>(50, 91), 4, 0, 1, 0, 0, std::mt19937_64(8), {}, true);
    const bool preserved_vram = (b.slots[0].prefix == prior && e.history[0] == prior && e.mapped[0] == 20);
    const bool preserved_ram = (parks == 1);
    check((preserved_vram || preserved_ram) && !b.slots[0].active && !b.slots[0].reading &&
              b.slots[0].emitted == 0 && e.high_water[0] == 20,
          "N-2: pre-cancelled admit preserves prior cached conversation without silent loss");

    // Verify follow-up turn reuses prior cache when preserved in VRAM.
    if (preserved_vram) {
        std::vector<int> next_turn = prior;
        next_turn.push_back(55);
        const int fwd_before = e.forwarded[0];
        b.admit(0, ++seq, stop, next_turn, 1, 0, 1, 0, 0, std::mt19937_64(9), {}, true);
        check(e.history[0] == next_turn && e.forwarded[0] - fwd_before == 1 && b.slots[0].last == 56,
              "N-2: follow-up turn reuses intact cached prefix with 1 new token");
    }

    // Verify pre-cancelled resume of a parked partial read still discards the partial read cleanly.
    b.discard(1);
    std::vector<int> longp(800, 33);
    e.interrupt = &pause[1];
    e.interrupt_seq = seq + 1;
    b.admit(1, ++seq, stop, longp, 2, 0, 1, 0, 0, std::mt19937_64(10), {}, true);
    check(b.slots[1].parked && e.mapped[1] == 512, "N-2 parked setup: slot 1 parked at 512");
    cancel[1].store(seq + 1);
    b.admit(1, ++seq, stop, longp, 2, 0, 1, 0, 0, std::mt19937_64(11), {}, true);
    check(!b.slots[1].parked && b.slots[1].prefix.empty() && e.mapped[1] == 0,
          "N-2 parked: pre-cancelled parked resume discards partial KV cleanly");

    // N-2 TOCTOU (ADV-1): cancellation arrives after admit() entry during conv_find().
    // Prior cached conversation on slot 0 must stay completely intact (prefix, KV, s.cache).
    {
        std::vector<int> saved_prefix = b.slots[0].prefix;
        const int saved_mapped = e.mapped[0];
        const int parks_before = parks;
        b.conv_restore = [](int, uint64_t, int) { return 0; };
        b.conv_find = [&](const std::vector<int>&) -> decltype(b)::ConvMatch {
            cancel[0].store(seq + 1);
            return {};
        };
        b.admit(0, ++seq, stop, std::vector<int>(50, 88), 4, 0, 1, 0, 0, std::mt19937_64(12), {}, true);
        check(b.slots[0].prefix == saved_prefix && e.mapped[0] == saved_mapped &&
                  b.slots[0].cache && !b.slots[0].reading && !b.slots[0].active && parks == parks_before,
              "N-2 TOCTOU: mid-conv_find cancellation preserves prior cached prefix, KV, and cache bit");
        b.conv_find = nullptr;
        b.conv_restore = nullptr;
    }
}

// N-3 & N-4: Mid-prefill step() reclaim re-entrancy and mixed greedy+sampled batch with inactive slot-0/slot-2 holes.
static void test_n3_n4_reentrancy_and_mixed_sampling() {
    Engine e;
    std::vector<float> scratch;
    std::atomic<uint64_t> cancel[NCX_MAX_SLOTS]{}, pause[NCX_MAX_SLOTS]{}, stop{0};
    NcxBatch b(e, scratch, cancel, pause);
    uint64_t seq = 0;

    // N-4: Slots 0..3 admitted, cancel 0 and 2, run slot 1 greedy and slot 3 sampled.
    b.admit(0, ++seq, stop, {10}, 4, 0.f, 1, 0, 0, std::mt19937_64(1), {}, true);
    b.admit(1, ++seq, stop, {20}, 4, 0.f, 1, 0, 0, std::mt19937_64(2), {}, true);
    b.admit(2, ++seq, stop, {30}, 4, 0.7f, 0.9f, 0, 0, std::mt19937_64(3), {}, true);
    b.admit(3, ++seq, stop, {80}, 4, 0.7f, 0.9f, 0, 0, std::mt19937_64(4), {}, true);
    cancel[0].store(seq);
    cancel[2].store(seq);
    b.step();
    check(e.widths.back() == 2 && !b.slots[0].active && !b.slots[2].active &&
              b.slots[1].last == 22 && b.slots[3].last >= 82 && b.slots[3].last <= 84,
          "N-4: mixed greedy+sampled compaction with inactive slot 0/2 holes");

    // N-3: Mid-prefill step() triggers reclaim_idle on idle cached slot 2 while slot 0 reads and slot 1 decodes.
    for (int i = 0; i < NCX_MAX_SLOTS; ++i) b.discard(i);
    e.budget = 1 << 20;
    b.admit(2, ++seq, stop, std::vector<int>(40, 15), 1, 0.f, 1, 0, 0, std::mt19937_64(5), {}, true); // idle cached (40)
    b.admit(1, ++seq, stop, {50}, 6, 0.f, 1, 0, 0, std::mt19937_64(6), {}, true);                    // active decoder (1)
    // Budget fits slot 2 (40) + slot 1 (1) + chunk 1 of slot 0 (512) = 553;
    // mid-prefill step() growing slot 1 to 2 needs 554 > 553 -> evicts slot 2,
    // leaving room for chunk 2 of slot 0 (540 + 2 = 542 <= 553)!
    e.budget = 553;
    std::vector<int> p0(540, 21);
    p0.back() = 25;
    b.admit(0, ++seq, stop, p0, 1, 0.f, 1, 0, 0, std::mt19937_64(7), {}, true);
    check(e.history[0] == p0 && b.slots[0].last == 26 && b.slots[1].last == 52 &&
              e.mapped[2] == 0 && b.slots[2].prefix.empty(),
          "N-3: mid-prefill step() reclaim evicts idle slot 2 without corrupting slot 0 or slot 1");
}

// P1 + P2: Full-context peak KV (VMM granule rounding + KV_HEADROOM + sm120_idx),
// un-shrinkable nscratch floor, capped logits_rows, and Checkpoint II post-allocation verification.
static void test_p1_p2_peak_kv_nscratch_and_post_alloc() {
    using namespace strata::execution;
    constexpr int total = strata::models::nemochonk::kDescriptor.moe.moe_layers *
                          strata::models::nemochonk::kDescriptor.moe.num_experts;
    constexpr uint32_t slab = 3355443u;  // ~3.2 MiB max slab
    constexpr double gib = 1073741824.0;
    const ExecutionBudget bud{512, 12ull << 30, 11ull << 30};

    // T-P1-01: Historical 8 GiB / 4x 131,072 BF16 boundary case (5.0 GiB KV + 128 MiB headroom).
    const auto kv_hist = ncx::estimate_kv_memory(4, 131072, ncx::KvFormatId::bf16,
                                                 ncx::KvLayoutId::interleaved, ncx::KvStorageMode::elastic_vmm);
    check(kv_hist.raw_kv_bytes == (5ull << 30), "T-P1-01: 4x131072 BF16 raw KV == exact 5.0 GiB");
    check(kv_hist.peak_growth_bytes == (5ull << 30) + (128ull << 20),
          "T-P1-01: peak elastic KV growth includes 128 MiB KV_HEADROOM");
    const int hist_startup = ncx::pool_capacity(2.0, slab, total);
    const int hist_scratch = ncx::pool_scratch_slots(hist_startup);
    const int hist_ctx = ncx::pool_capacity(2.0 - kv_hist.peak_growth_bytes / gib, slab, hist_startup);
    check(hist_startup > 600 && hist_ctx == 0, "T-P1-01: startup >600 slots vs 0 at full context");
    const auto r_hist = ncx::build_plan(4, {512, 8ull << 30, 7ull << 30}, {total, false, hist_ctx, hist_scratch},
                                        ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
    check(!r_hist && std::strcmp(r_hist.rejection.code, "kv_full_context_breaches_expert_pool_floor") == 0,
          "T-P1-01: builder rejects 8 GiB 4x131K BF16 boundary with structured code");

    // T-P2-01 (formerly RED on 604165437!): startup neq=960 -> permanent nscratch=120.
    // slots_at_context=32 (< 120 + 8) MUST reject; 127 rejects; 128 admits!
    const int ns_960 = ncx::pool_scratch_slots(960);
    check(ns_960 == 120, "T-P2-01: pool_scratch_slots(960) == 120");
    const auto r_ns_32 = ncx::build_plan(4, bud, {total, false, 32, ns_960},
                                         ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
    const auto r_ns_127 = ncx::build_plan(4, bud, {total, false, 127, ns_960},
                                          ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
    const auto r_ns_128 = ncx::build_plan(4, bud, {total, false, 128, ns_960},
                                          ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
    check(!r_ns_32 && !r_ns_127 && bool(r_ns_128) && r_ns_128.decode_rows == 4,
          "T-P2-01: permanent nscratch=120 rejects 32 and 127, admits exact boundary 128");

    // T-P1-05 (formerly RED on 604165437!): VMM 2 MiB granule rounding + KV_HEADROOM + sm120_idx + capped logits_rows.
    const auto kv_gran = ncx::estimate_kv_memory(4, 16640, ncx::KvFormatId::bf16,
                                                 ncx::KvLayoutId::interleaved, ncx::KvStorageMode::elastic_vmm);
    check(kv_gran.vmm_rounding_bytes > (180ull << 20),
          "T-P1-05: ctx=16640 x4 captures >180 MiB 2 MiB VMM granule rounding overhead");
    const int gran_slots = ncx::pool_capacity(760.0 / 1024.0 - (double)kv_gran.peak_growth_bytes / gib, slab, total);
    check(gran_slots == 0, "T-P1-05: 760 MiB avail leaves 0 slots once granule rounding + headroom included");
    const auto kv_idx = ncx::estimate_kv_memory(4, 131072, ncx::KvFormatId::bf16,
                                                ncx::KvLayoutId::interleaved, ncx::KvStorageMode::elastic_vmm, true);
    check(kv_idx.sm120_idx_bytes == (1ull << 30), "T-P1-05: NCX_SM120_IDX adds exact 1.0 GiB at 4x131072");
    check(ncx::logits_rows(512, false, ncx::effective_vram_gib(24.0, 16.0) >= 20.0) == 8,
          "T-P1-05: capped 24->16 GiB uses 8 logit rows consistently across plan and load");

    // T-P1-02 / E-3: Post-allocation POOL fit change (startup 1584 slots >= 8, but pool_bytes < kv_peak).
    ncx::PostAllocFacts pa_pool{};
    pa_pool.planned_full = false;
    pa_pool.actual_full = false;
    pa_pool.kv_storage = ncx::KvStorageMode::elastic_vmm;
    pa_pool.pool_elastic = true;
    pa_pool.actual_pool_bytes = static_cast<uint64_t>(4.95 * gib);
    pa_pool.actual_nslots = 1584;
    pa_pool.actual_nscratch = 128;
    pa_pool.slot_bytes = slab;
    pa_pool.kv_peak_growth_bytes = (5ull << 30) + (128ull << 20);
    const auto chk_pool_fail = ncx::verify_post_alloc(pa_pool);
    check(!chk_pool_fail.ok, "T-P1-02 / E-3: post-alloc POOL rejects when pool_bytes < kv_peak_growth");
    // Exact boundary: pool_bytes = kv_peak + (128 + 8) * slab -> passes; -1 byte -> rejects!
    pa_pool.actual_pool_bytes = pa_pool.kv_peak_growth_bytes + static_cast<uint64_t>(128 + 8) * slab;
    check(ncx::verify_post_alloc(pa_pool).ok, "T-P1-02 / E-3: post-alloc POOL admits exact nscratch+8 boundary");
    pa_pool.actual_pool_bytes -= 1;
    check(!ncx::verify_post_alloc(pa_pool).ok, "T-P1-02 / E-3: post-alloc POOL rejects 1 byte below nscratch+8");

    // T-P1-03: Post-allocation FULL + growing KV insufficient free VRAM.
    ncx::PostAllocFacts pa_full{};
    pa_full.planned_full = true;
    pa_full.actual_full = true;
    pa_full.kv_storage = ncx::KvStorageMode::elastic_vmm;
    pa_full.free_bytes_after_experts = 512ull << 20;
    pa_full.kv_peak_growth_bytes = (1280ull << 20) + (128ull << 20);
    check(!ncx::verify_post_alloc(pa_full).ok, "T-P1-03: post-alloc FULL rejects insufficient free VRAM for growing KV");
    pa_full.free_bytes_after_experts = pa_full.kv_peak_growth_bytes;
    check(ncx::verify_post_alloc(pa_full).ok, "T-P1-03: post-alloc FULL admits when free VRAM covers peak growing KV");

    // T-P1-04: Static cudaMalloc pool fallback when PoolArena VMM fails.
    ncx::PostAllocFacts pa_static = pa_pool;
    pa_static.pool_elastic = false;
    pa_static.actual_nslots = 16;
    pa_static.actual_nscratch = 8;
    pa_static.kv_peak_growth_bytes = 2ull << 30;
    pa_static.free_bytes_after_experts = (2ull << 30) + (64ull << 20);  // < kv_peak + 128 MiB static extra
    check(!ncx::verify_post_alloc(pa_static).ok, "T-P1-04: static pool fallback rejects insufficient free kv_hold");
    pa_static.free_bytes_after_experts = (2ull << 30) + (128ull << 20);
    check(ncx::verify_post_alloc(pa_static).ok, "T-P1-04: static pool fallback admits full kv_hold + 8 hot slots");
}

// E-1, P3, P4, P7, P8, P9, P10, P11: CLI / KV format / storage / Warm-Keep / backend / multi-GPU contracts.
static void test_cli_kv_formats_storage_and_contracts() {
    using strata::execution::Backend;

    // E-1: --gpu-total-gib in serve mode must reject (never silently ignored).
    ncx::CliPlanRequest r{};
    r.is_serve_cmd = true;
    r.plan_total_gib = 8.0;
    r.slots = 4;
    r.ctx = 131072;
    r.tmax = 512;
    auto v = ncx::validate_cli_request(r);
    check(!v.ok && std::strcmp(v.rejection.code, "invalid_argument") == 0,
          "E-1: serve rejects plan-only --gpu-total-gib");

    // P4: Serial 52 GiB 131K auto preserves fixed KV (never silently overridden to growing KV).
    r = {};
    r.is_plan_cmd = true;
    r.slots = 1;
    r.ctx = 131072;
    r.tmax = 512;
    r.budget_gib = 52.0;
    r.kv_grow_cli = -1;
    v = ncx::validate_cli_request(r);
    check(v.ok && v.storage == ncx::KvStorageMode::fixed_vram,
          "T-P4-01: serial 52 GiB 131K auto resolves fixed_vram (no silent elastic override)");
    r.budget_gib = 16.0;
    v = ncx::validate_cli_request(r);
    check(v.ok && v.storage == ncx::KvStorageMode::elastic_vmm,
          "T-P4-01: serial 16 GiB 131K auto resolves elastic_vmm");

    // P4: Serial host-streamed KV admitted; concurrent host-streamed or fixed KV rejected.
    r.kv_resident_cli = 8192;
    v = ncx::validate_cli_request(r);
    check(v.ok && v.storage == ncx::KvStorageMode::host_stream,
          "T-P4-01: serial --kv-resident 8192 resolves host_stream");
    r.slots = 2;
    v = ncx::validate_cli_request(r);
    check(!v.ok && std::strcmp(v.rejection.code, "kv_growth_required") == 0,
          "T-P4-01: --parallel 2 with --kv-resident rejected");
    r.kv_resident_cli = 0;
    r.kv_grow_cli = 0;
    v = ncx::validate_cli_request(r);
    check(!v.ok && std::strcmp(v.rejection.code, "kv_growth_required") == 0,
          "T-P4-01: --parallel 2 with --no-kv-grow rejected");

    // P3: Q8_0 / Q4_0 / FP8 KV formats & SM120 planar / host-stream / non-SM120 fail-closed checks.
    const auto kv_q8 = ncx::estimate_kv_memory(4, 131072, ncx::KvFormatId::q8_0,
                                               ncx::KvLayoutId::interleaved, ncx::KvStorageMode::elastic_vmm);
    const auto kv_q4 = ncx::estimate_kv_memory(4, 131072, ncx::KvFormatId::q4_0,
                                               ncx::KvLayoutId::interleaved, ncx::KvStorageMode::elastic_vmm);
    const auto kv_fp8 = ncx::estimate_kv_memory(4, 131072, ncx::KvFormatId::fp8,
                                                ncx::KvLayoutId::sm120_planar, ncx::KvStorageMode::elastic_vmm);
    check(kv_q8.raw_kv_bytes < (5ull << 30) && kv_q4.raw_kv_bytes < kv_q8.raw_kv_bytes &&
              kv_fp8.raw_kv_bytes == 4ull * 8ull * 131072ull * 776ull,
          "T-P3-01: Q8_0, Q4_0, and FP8 planar byte sizing exact");
    const auto bp_bf16 = ncx::build_plan(4, {512, 16ull << 30, 12ull << 30}, {14336, false, 200, 120},
                                         ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
    const auto bp_q8 = ncx::build_plan(4, {512, 16ull << 30, 12ull << 30}, {14336, false, 200, 120},
                                       ncx::KvFormatId::q8_0, ncx::KvStorageMode::elastic_vmm);
    const auto bp_q4 = ncx::build_plan(4, {512, 16ull << 30, 12ull << 30}, {14336, false, 200, 120},
                                       ncx::KvFormatId::q4_0, ncx::KvStorageMode::elastic_vmm);
    const auto bp_fp8 = ncx::build_plan(4, {512, 16ull << 30, 12ull << 30}, {14336, false, 200, 120},
                                        ncx::KvFormatId::fp8, ncx::KvStorageMode::elastic_vmm);
    check(bool(bp_bf16) && bool(bp_q8) && bool(bp_q4) && bool(bp_fp8) &&
              bp_bf16.build.plan.runtime_policy.kv_format() == strata::memory::KvFormat::Bf16 &&
              bp_q8.build.plan.runtime_policy.kv_format() == strata::memory::KvFormat::Q8_0 &&
              bp_q4.build.plan.runtime_policy.kv_format() == strata::memory::KvFormat::Q4_0 &&
              bp_fp8.build.plan.runtime_policy.kv_format() == strata::memory::KvFormat::Fp8 &&
              bp_bf16.build.plan.execution.verify_rows == 4 &&
              bp_q4.build.plan.execution.decode_rows == 4,
          "T-P3-01: concrete KvFormat (Bf16, Int8, Q4_0, Fp8) survives EngineBuilder composition intact");
    // Verify EngineBuilder rejects mismatched concrete KvFormat (Q4_0 plan vs Int8 capability).
    {
        strata::execution::ExecutionRequest bad_req{};
        bad_req.backend = strata::execution::Backend::cuda;
        bad_req.sequences = 4;
        bad_req.kv = strata::memory::KvFormat::Q4_0;
        const auto caps_int8 = ncx::text_capabilities(true, true, ncx::KvFormatId::q8_0);
        const auto rej_sched = strata::execution::resolve_execution(caps_int8, bad_req, 4);
        check(!rej_sched, "T-P3-01: resolve_execution rejects Q4_0 request against Int8 capability");
    }

    r = {};
    r.is_serve_cmd = true;
    r.slots = 1;
    r.ctx = 32768;
    r.tmax = 512;
    r.kv_format = ncx::KvFormatId::fp8;
    r.kv_layout = ncx::KvLayoutId::sm120_planar;
    r.sm_version = 86;
    r.sm120_ready = false;
    v = ncx::validate_cli_request(r);
    check(!v.ok && std::strcmp(v.rejection.code, "kv_format_unsupported") == 0,
          "T-P3-01: FP8 on sm_86 rejects fail-closed (no silent Q8_0 downgrade)");
    r.sm_version = 120;
    r.sm120_ready = true;
    r.kv_resident_cli = 8192;
    v = ncx::validate_cli_request(r);
    check(!v.ok && std::strcmp(v.rejection.code, "kv_format_unsupported") == 0,
          "T-P3-01: FP8 + --kv-resident rejects fail-closed");
    r.kv_resident_cli = 0;
    v = ncx::validate_cli_request(r);
    check(v.ok, "T-P3-01: FP8 planar on sm_120 without host-stream admits");

    // P7, P8, P9, P10, P11 explicit structured rejections + Warm-Keep growing-KV guard.
    r = {};
    r.is_plan_cmd = true;
    r.has_vision = true;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "vision_unsupported_in_engine_builder") == 0,
          "T-P8-01: vision rejected with structured code");
    check(!ncx::warm_keep_vision_safe(true, 2048ull << 20, 870ull << 20, 1408ull << 20),
          "T-P8-01: Warm-Keep refuses when free VRAM would steal unmapped growing KV");
    check(ncx::warm_keep_vision_safe(true, 3400ull << 20, 870ull << 20, 1408ull << 20),
          "T-P8-01: Warm-Keep allows when free VRAM covers ViT + 1 GiB + unmapped growing KV");

    r = {};
    r.is_plan_cmd = true;
    r.has_predict = true;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "drafter_unsupported_in_engine_builder") == 0,
          "T-P7-01: --predict rejected with structured drafter code");

    r = {};
    r.is_serve_cmd = true;
    r.no_split_k = true;
    r.sm_version = 75;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "invalid_argument") == 0,
          "T-P9-01: NCX_PREFILL_NO_SPLIT_K on sm_75 rejected at plan time");
    r.no_split_k = false;
    r.sm_version = 120;
    r.sm120_ready = true;
    r.kv_format = ncx::KvFormatId::q4_0;
    r.require_bitwise = true;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "kv_format_unsupported") == 0,
          "T-P9-01: bitwise contract rejects Q4_0 KV");

    r = {};
    r.is_plan_cmd = true;
    r.backend = Backend::hip;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "backend_unsupported") == 0,
          "T-P10-01: HIP rejected through EngineBuilder CLI validator");

    r.is_plan_cmd = true;
    r.backend = Backend::cuda;
    r.has_peer = true;
    check(std::strcmp(ncx::validate_cli_request(r).rejection.code, "backend_unsupported") == 0,
          "T-P11-01: peer/multi-GPU rejected through EngineBuilder CLI validator");

    // NCX-1 & NCX-5b: exercise static_vram_bytes + host_pinned_bytes and verify
    // vmm_reserved_bytes >= raw_kv_bytes across all 4 KV formats x both layouts (incl. fp8 interleaved).
    {
        const auto hs = ncx::estimate_kv_memory(1, 131072, ncx::KvFormatId::bf16, ncx::KvLayoutId::interleaved,
                                                ncx::KvStorageMode::host_stream, false, 8192, true);
        const auto bf16_rb = static_cast<uint64_t>(ncx::kv_row_bytes_for(ncx::KvFormatId::bf16));
        check(hs.static_vram_bytes > 0 && hs.host_pinned_bytes == 8ull * 131072ull * 2ull * bf16_rb,
              "NCX-1: host_stream populates both static_vram_bytes and host_pinned_bytes");
        bool all_vmm_ge_raw = true;
        for (auto fmt : {ncx::KvFormatId::bf16, ncx::KvFormatId::q8_0, ncx::KvFormatId::q4_0, ncx::KvFormatId::fp8}) {
            for (auto lay : {ncx::KvLayoutId::interleaved, ncx::KvLayoutId::sm120_planar}) {
                const auto e = ncx::estimate_kv_memory(4, 131072, fmt, lay, ncx::KvStorageMode::elastic_vmm, false);
                if (e.vmm_reserved_bytes < e.raw_kv_bytes) all_vmm_ge_raw = false;
            }
        }
        check(all_vmm_ge_raw,
              "NCX-5b: vmm_reserved_bytes >= raw_kv_bytes across all 4 KV formats and both layouts (incl. FP8 interleaved)");
    }

    // NCX-2: serial 12 GiB @ 262K resolves identically for both plan and serve (elastic_vmm, not hijacked to host_stream).
    {
        ncx::CliPlanRequest rp{};
        rp.is_plan_cmd = true;
        rp.slots = 1;
        rp.ctx = 262144;
        rp.budget_gib = 12.0;
        ncx::CliPlanRequest rs = rp;
        rs.is_plan_cmd = false;
        rs.is_serve_cmd = true;
        const auto res_p = ncx::validate_cli_request(rp);
        const auto res_s = ncx::validate_cli_request(rs);
        check(res_p.ok && res_s.ok && res_p.storage == ncx::KvStorageMode::elastic_vmm &&
              res_s.storage == ncx::KvStorageMode::elastic_vmm,
              "NCX-2: plan and serve resolve identical elastic_vmm storage on 12 GiB @ 262K");
    }

    // NCX-3: invalid --kv value fails closed; --kv-resident >= --ctx or --ctx <= 4096 fails closed.
    {
        ncx::CliPlanRequest rbad{};
        rbad.is_plan_cmd = true;
        rbad.kv_arg_invalid = true;
        const auto rkv = ncx::validate_cli_request(rbad);
        check(!rkv.ok && std::strcmp(rkv.rejection.code, "kv_format_unsupported") == 0,
              "NCX-3: invalid --kv argument fails closed with kv_format_unsupported");

        ncx::CliPlanRequest rres{};
        rres.is_plan_cmd = true;
        rres.ctx = 8192;
        rres.kv_resident_cli = 16384;
        check(!ncx::validate_cli_request(rres).ok,
              "NCX-3: --kv-resident 16384 >= --ctx 8192 rejected fail-closed");

        rres.ctx = 4096;
        rres.kv_resident_cli = 2048;
        check(!ncx::validate_cli_request(rres).ok,
              "NCX-3: --kv-resident with --ctx <= 4096 rejected fail-closed");
    }
}

static ncx::EngineProbeV1Input make_feasible_24g_probe() {
    ncx::EngineProbeV1Input pr{};
    pr.backend = "cuda";
    pr.engine_version = "0.2.35-ncx";
    pr.feasible = true;
    pr.model_pack = "NemoChonk-Nano-95B-A7B-Ultra.strata";
    pr.context_tokens = 131072;
    pr.requested_sequences = 4;
    pr.kv_format = ncx::KvFormatId::bf16;
    pr.has_kv_grow = true;
    pr.kv_grow = true;
    pr.has_prefill_chunk = true;
    pr.prefill_chunk = 512;
    pr.vision_mode = "off";
    pr.drafter = "none";
    pr.has_gpu_total_gib = true;
    pr.gpu_total_gib = 24.0;
    pr.resident_conversations = 4;
    pr.max_resident_safe = 4;
    pr.effective_decode_width = 4;
    pr.min_decode_rows = 1;
    pr.verification_rows = 4;
    pr.split_windows = false;
    pr.private_state_isolated = true;
    pr.cancel_supported = true;
    pr.quality_mode = "bounded";
    pr.has_max_safe_tokens = true;
    pr.max_safe_tokens = 131072;
    pr.limiting_factor = "none";
    pr.kv_placement_known = true;
    pr.kv_storage = ncx::KvStorageMode::elastic_vmm;
    pr.has_kv_mib = true;
    pr.total_mib_at_ctx = 5248.0;
    pr.per_slot_mib_at_ctx = 1312.0;
    pr.kv_growth_safe = true;
    pr.has_expert_metrics = true;
    pr.full_vram = false;
    pr.total_experts = 14336;
    pr.vram_slots_at_idle = 960;
    pr.vram_slots_at_full_ctx = 640;
    pr.unshrinkable_scratch_slots = 120;
    pr.floor_slots_required = 128;
    pr.vram_resident_pct = 100.0 * 640.0 / 14336.0;
    pr.experts_vram_mib = 15360.0;
    pr.experts_ram_mib = 20480.0;
    pr.experts_ssd_mib = 0.0;
    pr.has_prefill_metrics = true;
    pr.chunk_tokens = 512;
    pr.effective_window_tokens = 512;
    pr.scratch_vram_mib = 768.0;
    pr.logits_rows = 64;
    pr.chunk_cap_reason = "batch_prefill_rows_cap";
    pr.has_vram_metrics = true;
    pr.usable_budget_mib = 24576.0;
    pr.has_free_vram_probe = true;
    pr.free_vram_at_probe_mib = 23800.0;
    pr.external_vram_used_mib = 776.0;
    pr.safety_reserve_mib = 384.0;
    pr.context_overhead_mib = 798.72;
    pr.trunk_mib = 3584.0;
    pr.state_mib = 512.0;
    pr.state_per_slot_mib = 128.0;
    pr.sm120_idx_cache_mib = 0.0;
    pr.vmm_granule_rounding_mib = 0.0;
    pr.has_cuda_graph_pool = true;
    pr.cuda_graph_pool_mib = 0.0;
    pr.init_peak_mib = 21022.72;
    pr.steady_idle_mib = 21022.72;
    pr.kv_at_0pct_mib = 0.0;
    pr.kv_at_50pct_mib = 2624.0;
    pr.kv_at_100pct_mib = 5248.0;
    pr.prefill_scratch_peak_mib = 768.0;
    pr.vision_encode_peak_mib = 0.0;
    pr.worst_case_total_peak_mib = 21150.72;
    pr.headroom_at_peak_mib = 3041.28;
    pr.legacy.present = true;
    pr.legacy.context_gib = 0.78;
    pr.legacy.trunk_gib = 3.5;
    pr.legacy.state_gib = 0.5;
    pr.legacy.kv_max_gib = 5.0;
    pr.legacy.kv_elastic = true;
    pr.legacy.scratch_gib = 0.75;
    pr.legacy.experts_gib = 15.0;
    pr.legacy.full = false;
    pr.legacy.pool_slots = 960;
    pr.legacy.slots_at_context = 640;
    pr.legacy.scratch_slots = 120;
    pr.legacy.planned_start_vram_gib = 20.53;
    pr.legacy.budget_gib = 24.0;
    return pr;
}

static ncx::EngineProbeV1Input make_infeasible_8g_probe() {
    auto pr = make_feasible_24g_probe();
    pr.feasible = false;
    pr.rejection = {"kv_full_context_breaches_expert_pool_floor",
                    "NCX needs at least eight usable hot expert slots above permanent scratch at full context",
                    "experts"};
    pr.gpu_total_gib = 8.0;
    pr.resident_conversations = 0;
    pr.max_resident_safe = 0;
    pr.effective_decode_width = 0;
    pr.min_decode_rows = 0;
    pr.verification_rows = 0;
    pr.max_safe_tokens = 0;
    pr.limiting_factor = "expert_pool_floor";
    pr.kv_growth_safe = false;
    pr.vram_slots_at_idle = 668;
    pr.vram_slots_at_full_ctx = 0;
    pr.unshrinkable_scratch_slots = 83;
    pr.floor_slots_required = 91;
    pr.vram_resident_pct = 0.0;
    pr.experts_vram_mib = 2400.0;
    pr.usable_budget_mib = 8192.0;
    pr.has_free_vram_probe = false;
    pr.worst_case_total_peak_mib = 10900.0;
    pr.headroom_at_peak_mib = -3092.0;
    pr.legacy.pool_slots = 668;
    pr.legacy.slots_at_context = 0;
    pr.legacy.scratch_slots = 83;
    pr.legacy.budget_gib = 8.0;
    return pr;
}

static ncx::EngineProbeV1Input make_infeasible_vision_probe() {
    ncx::EngineProbeV1Input pr{};
    pr.backend = "cuda";
    pr.engine_version = "0.2.35-ncx";
    pr.feasible = false;
    pr.rejection = {"vision_unsupported_in_engine_builder",
                    "NCX --engine-builder does not yet certify vision workloads",
                    "vision"};
    pr.model_pack = "NemoChonk-Nano-95B-A7B-Ultra.strata";
    pr.context_tokens = 32768;
    pr.requested_sequences = 1;
    pr.kv_format = ncx::KvFormatId::bf16;
    pr.vision_mode = "gpu";
    pr.vision_resolved_mode = "rejected";
    pr.vision_rejection_reason = pr.rejection.message;
    pr.drafter = "none";
    pr.limiting_factor = "vision_headroom";
    pr.kv_placement_known = false;
    return pr;
}

static void test_plan_json_v1_contract() {
    const std::string j_ok = ncx::format_engine_probe_v1_json(make_feasible_24g_probe());
    check(j_ok.find("\"schema\":\"strata-engine-plan\"") != std::string::npos &&
          j_ok.find("\"schema_version\":1") != std::string::npos &&
          j_ok.find("\"feasible\":true") != std::string::npos &&
          j_ok.find("\"rejection\":null") != std::string::npos &&
          j_ok.find("\"unshrinkable_scratch_slots\":120") != std::string::npos &&
          j_ok.find("\"sm120_idx_cache_mib\":0.000") != std::string::npos &&
          j_ok.find("\"vmm_granule_rounding_mib\":0.000") != std::string::npos &&
          j_ok.find("\"state_per_slot_mib\":128.000") != std::string::npos &&
          j_ok.find("\"legacy_ncx_fields\":{") != std::string::npos,
          "C3-JSON: feasible 24 GiB elastic probe emits all required v1 keys");

    const std::string j_8g = ncx::format_engine_probe_v1_json(make_infeasible_8g_probe());
    check(j_8g.find("\"feasible\":false") != std::string::npos &&
          j_8g.find("\"code\":\"kv_full_context_breaches_expert_pool_floor\"") != std::string::npos &&
          j_8g.find("\"limiting_factor\":\"expert_pool_floor\"") != std::string::npos &&
          j_8g.find("\"vram_slots_at_full_ctx\":0") != std::string::npos &&
          j_8g.find("\"unshrinkable_scratch_slots\":83") != std::string::npos,
          "C3-JSON: infeasible 8 GiB 4x131K probe emits structured rejection + expert metrics");

    const std::string j_vis = ncx::format_engine_probe_v1_json(make_infeasible_vision_probe());
    check(j_vis.find("\"feasible\":false") != std::string::npos &&
          j_vis.find("\"code\":\"vision_unsupported_in_engine_builder\"") != std::string::npos &&
          j_vis.find("\"resolved_mode\":\"rejected\"") != std::string::npos &&
          j_vis.find("\"legacy_ncx_fields\":null") != std::string::npos,
          "C3-JSON: pre-pack vision rejection emits valid structured JSON");

    // Escaping, NaN/Inf sanitization, and unknown rejection code fail-closed normalization.
    auto pr_edge = make_infeasible_vision_probe();
    pr_edge.model_pack = "dir\\pack\"name\nline2\t\x01";
    pr_edge.rejection = {"bogus_unknown_code", "bad \"quote\" \\ path\n", "test"};
    pr_edge.has_vram_metrics = true;
    pr_edge.usable_budget_mib = std::numeric_limits<double>::quiet_NaN();
    pr_edge.headroom_at_peak_mib = std::numeric_limits<double>::infinity();
    const std::string j_edge = ncx::format_engine_probe_v1_json(pr_edge);
    check(j_edge.find("\"code\":\"engine_probe_failed\"") != std::string::npos &&
          j_edge.find("\\\"quote\\\"") != std::string::npos &&
          j_edge.find("\\u0001") != std::string::npos &&
          j_edge.find("nan") == std::string::npos && j_edge.find("NaN") == std::string::npos &&
          j_edge.find("inf") == std::string::npos && j_edge.find("Inf") == std::string::npos &&
          j_edge.find("\"usable_budget_mib\":null") != std::string::npos,
          "C3-JSON: special chars escaped, NaN/Inf sanitized to null, unknown code normalized");
}

// ============================================================================
// Wave 4 P0 (NCX-LIVE-1): Shared pre-load feasibility gate, hardware-limit
// separation, exit-code separation, and boundary sweeps across VRAM/ctx/KV/parallel
// ============================================================================
static void test_wave4_preload_boundaries() {
    // 1. Exit code separation: builder rejection -> exit 2; genuine I/O error -> exit 1; ok -> exit 0.
    check(ncx::load_failure_exit_code(ncx::LoadFailureKind::none) == 0 &&
          ncx::load_failure_exit_code(ncx::LoadFailureKind::io_or_pack_error) == 1 &&
          ncx::load_failure_exit_code(ncx::LoadFailureKind::builder_rejected) == 2,
          "W4-P0: exit codes keep builder rejections (2) distinct from genuine I/O failures (1)");

    // 2. Requested limits vs discovered hardware limits (Stage 1 upper bound vs Stage 2 live free).
    {
        ncx::PreloadHardwareLimits offline_8g{};
        offline_8g.declared_gpu_total_gib = 8.0;
        offline_8g.has_device_props = true;
        offline_8g.device_total_gib = 31.4;
        check(!ncx::needs_live_free_probe(false, offline_8g) &&
              std::fabs(ncx::resolve_effective_budget_gib(offline_8g, false) - 8.0) < 1e-9,
              "W4-P0: offline plan --gpu-total-gib 8 uses declared limit without live probe");

        ncx::PreloadHardwareLimits serve_cap8{};
        serve_cap8.requested_vram_cap_gib = 8.0;
        serve_cap8.has_device_props = true;
        serve_cap8.device_total_gib = 31.4;
        serve_cap8.has_live_free_probe = true;
        serve_cap8.live_free_plus_ctx_gib = 30.8;
        check(ncx::needs_live_free_probe(true, serve_cap8) &&
              std::fabs(ncx::resolve_effective_budget_gib(serve_cap8, false) - 8.0) < 1e-9 &&
              std::fabs(ncx::resolve_effective_budget_gib(serve_cap8, true) - 8.0) < 1e-9,
              "W4-P0: serve --vram-gib 8 caps 31.4 GiB card to 8.0 GiB in Stage 1 (no CUDA context)");

        // Discovered physical limit (8 GiB card) overrides larger requested cap (24 GiB).
        ncx::PreloadHardwareLimits small_card{};
        small_card.requested_vram_cap_gib = 24.0;
        small_card.has_device_props = true;
        small_card.device_total_gib = 8.0;
        check(std::fabs(ncx::resolve_effective_budget_gib(small_card, false) - 8.0) < 1e-9,
              "W4-P0: discovered 8 GiB physical GPU caps larger --vram-gib 24 request");

        // Competing GPU pressure: Stage 1 sees 24 GiB cap (feasible), Stage 2 sees 6.78 GiB free (infeasible).
        ncx::PreloadHardwareLimits busy_gpu{};
        busy_gpu.requested_vram_cap_gib = 24.0;
        busy_gpu.has_device_props = true;
        busy_gpu.device_total_gib = 31.4;
        busy_gpu.has_live_free_probe = true;
        busy_gpu.live_free_plus_ctx_gib = 6.78;
        check(std::fabs(ncx::resolve_effective_budget_gib(busy_gpu, false) - 24.0) < 1e-9 &&
              std::fabs(ncx::resolve_effective_budget_gib(busy_gpu, true) - 6.78) < 1e-9,
              "W4-P0: Stage 1 uses 24 GiB upper bound, Stage 2 enforces 6.78 GiB live free VRAM");
    }

    // 3. Invalid --vram-gib / --gpu-total-gib values fail closed under --engine-builder.
    {
        ncx::CliPlanRequest bad_cap{};
        bad_cap.is_serve_cmd = true;
        bad_cap.slots = 4;
        bad_cap.ctx = 131072;
        bad_cap.tmax = 512;
        bad_cap.vram_cap_invalid = true;
        const auto rc1 = ncx::validate_cli_request(bad_cap);
        check(!rc1.ok && std::strcmp(rc1.rejection.code, "invalid_argument") == 0,
              "W4-P0: non-finite/non-positive --vram-gib fails closed with invalid_argument");

        ncx::CliPlanRequest bad_tot{};
        bad_tot.is_plan_cmd = true;
        bad_tot.slots = 4;
        bad_tot.ctx = 131072;
        bad_tot.tmax = 512;
        bad_tot.plan_total_invalid = true;
        const auto rc2 = ncx::validate_cli_request(bad_tot);
        check(!rc2.ok && std::strcmp(rc2.rejection.code, "invalid_argument") == 0,
              "W4-P0: non-finite/non-positive --gpu-total-gib fails closed with invalid_argument");
    }

    // 4. Exact recorded Ultra.strata negative & positive boundaries (plan == serve identical decision).
    // Ultra pack metrics from live RTX 5090 plan probe: fixed ~5.79 GiB (ctx 0.78 + trunk 4.33 + state 0.106 + scratch 0.473),
    // total experts = 14336 (~42.2 GiB total, max slab ~3.2 MiB).
    constexpr double kUltraFixed4 = 5.689;
    constexpr double kUltraExpTotal = 42.21;
    constexpr uint32_t kUltraSlab = 3355443u;  // ~3.2 MiB
    constexpr int kUltraExperts = 14336;
    constexpr double kGib = 1073741824.0;

    auto kv_growth_gib = [&](int slots, int ctx, ncx::KvFormatId fmt, ncx::KvStorageMode mode) {
        const auto est = ncx::estimate_kv_memory(slots, ctx, fmt, ncx::KvLayoutId::interleaved, mode, false, 0, true);
        return static_cast<double>(est.peak_growth_bytes) / kGib;
    };

    // Negative boundary (recorded W3 serve & plan): 8 GiB, 4x131072 BF16 elastic -> exit 2, identical rejection code.
    for (double res_gib : {0.375, 2.0}) {
        const double g_bf16 = kv_growth_gib(4, 131072, ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
        const auto neg = ncx::evaluate_preload_feasibility(
            4, 512, 8.0, kUltraFixed4, res_gib, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, g_bf16);
        check(!neg && neg.failure == ncx::LoadFailureKind::builder_rejected &&
              ncx::load_failure_exit_code(neg.failure) == 2 &&
              neg.placement.slots_at_context == 0 &&
              std::strcmp(neg.outcome.rejection.code, "kv_full_context_breaches_expert_pool_floor") == 0,
              "W4-P0: 8 GiB 4x131K BF16 rejects pre-load with exit 2 and kv_full_context_breaches_expert_pool_floor");
    }

    // Positive recorded 5-phase NVML workload: 31.4 GiB RTX 5090, 4x16384 BF16 elastic -> feasible, decode_rows=4.
    {
        const double g_16k = kv_growth_gib(4, 16384, ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
        const auto pos = ncx::evaluate_preload_feasibility(
            4, 512, 31.4, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, g_16k);
        check(bool(pos) && pos.failure == ncx::LoadFailureKind::none &&
              pos.outcome.decode_rows == 4 && !pos.placement.full &&
              pos.placement.slots_at_context >= pos.placement.scratch_slots + ncx::min_expert_pool_slots,
              "W4-P0: 31.4 GiB 4x16384 BF16 passes pre-load feasibility with 4 decode rows");
    }

    // Stage 1 passes (24 GiB cap) -> Stage 2 rejects under live GPU pressure (6.78 GiB free).
    {
        const double g_bf16 = kv_growth_gib(4, 131072, ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
        const auto st1 = ncx::evaluate_preload_feasibility(
            4, 512, 24.0, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, g_bf16);
        const auto st2 = ncx::evaluate_preload_feasibility(
            4, 512, 6.78, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, g_bf16);
        check(bool(st1) && !st2 && st2.failure == ncx::LoadFailureKind::builder_rejected &&
              std::strcmp(st2.outcome.rejection.code, "kv_full_context_breaches_expert_pool_floor") == 0,
              "W4-P0: Stage 1 passes 24 GiB cap, Stage 2 rejects 6.78 GiB live pressure pre-Section-1");
    }

    // Full-VRAM 96 GiB card admits FULL resident placement across 4x131K BF16.
    {
        const double g_bf16 = kv_growth_gib(4, 131072, ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
        const auto full96 = ncx::evaluate_preload_feasibility(
            4, 512, 96.0, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, g_bf16);
        check(bool(full96) && full96.placement.full && full96.outcome.build.plan.all_resident,
              "W4-P0: 96 GiB 4x131K BF16 admits FULL resident expert placement");
    }

    // Serial 8 GiB host-streamed KV fits, while parallel 2..4 host-stream rejects with kv_growth_required.
    {
        const auto hs1 = ncx::evaluate_preload_feasibility(
            1, 512, 8.0, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::host_stream, 0.0);
        const auto hs2 = ncx::evaluate_preload_feasibility(
            2, 512, 8.0, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
            ncx::KvFormatId::bf16, ncx::KvStorageMode::host_stream, 0.0);
        check(bool(hs1) && !hs2 && hs2.failure == ncx::LoadFailureKind::builder_rejected &&
              std::strcmp(hs2.outcome.rejection.code, "kv_growth_required") == 0,
              "W4-P0: host_stream serial admits on 8 GiB while parallel rejects with kv_growth_required");
    }

    // 5. Monotonicity sweep across VRAM budgets, contexts, all 4 KV formats, and parallelism 1..4.
    const double budgets[] = {4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 31.4, 64.0};
    const int ctxs[] = {4096, 16384, 65536, 131072, 262144};
    const ncx::KvFormatId fmts[] = {ncx::KvFormatId::bf16, ncx::KvFormatId::q8_0, ncx::KvFormatId::q4_0, ncx::KvFormatId::fp8};
    bool mono_ok = true;
    int total_grid = 0, rejected_grid = 0, feasible_grid = 0;
    for (ncx::KvFormatId fmt : fmts) {
        for (int slots = 1; slots <= 4; ++slots) {
            for (int ctx : ctxs) {
                const double g = kv_growth_gib(slots, ctx, fmt, ncx::KvStorageMode::elastic_vmm);
                bool prev_ok = false;
                for (double bud : budgets) {
                    const auto r = ncx::evaluate_preload_feasibility(
                        slots, 512, bud, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
                        fmt, ncx::KvStorageMode::elastic_vmm, g);
                    ++total_grid;
                    if (r) {
                        ++feasible_grid;
                        if (r.outcome.build.plan.runtime_policy.kv_format() != ncx::to_strata_kv_format(fmt)) mono_ok = false;
                    } else {
                        ++rejected_grid;
                        if (prev_ok) mono_ok = false;  // increasing VRAM budget must never turn feasible -> infeasible
                        if (r.failure != ncx::LoadFailureKind::builder_rejected || !r.outcome.rejection) mono_ok = false;
                    }
                    prev_ok = bool(r);
                }
            }
        }
    }
    check(mono_ok && total_grid == 640 && rejected_grid > 0 && feasible_grid > 0,
          "W4-P0: 640-point VRAM/ctx/KV-format/parallelism boundary sweep monotonic with 100% concrete KvFormat & exit 2");

    // 6. NCX-W4-1: GB10 sm_121 is NOT sm_120a capable; rejects FP8, sm120 planar, and sm120 idx pre-load.
    {
        check(ncx::is_sm120a_capable(120) && !ncx::is_sm120a_capable(121) && !ncx::is_sm120a_capable(89),
              "NCX-W4-1: is_sm120a_capable strictly requires sm_120 (excludes GB10 sm_121)");
        ncx::CliPlanRequest gb10_fp8{};
        gb10_fp8.is_serve_cmd = true;
        gb10_fp8.slots = 1;
        gb10_fp8.ctx = 16384;
        gb10_fp8.tmax = 512;
        gb10_fp8.budget_gib = 96.0;
        gb10_fp8.sm_version = 121;
        gb10_fp8.sm120_ready = ncx::is_sm120a_capable(121);
        gb10_fp8.kv_format = ncx::KvFormatId::fp8;
        gb10_fp8.kv_layout = ncx::KvLayoutId::sm120_planar;
        const auto r_gb10_fp8 = ncx::validate_cli_request(gb10_fp8);
        check(!r_gb10_fp8.ok && std::strcmp(r_gb10_fp8.rejection.code, "kv_format_unsupported") == 0,
              "NCX-W4-1: GB10 sm_121 rejects --kv fp8 before Section 1 read");

        ncx::CliPlanRequest gb10_idx = gb10_fp8;
        gb10_idx.kv_format = ncx::KvFormatId::bf16;
        gb10_idx.kv_layout = ncx::KvLayoutId::interleaved;
        gb10_idx.sm120_idx_on = true;
        const auto r_gb10_idx = ncx::validate_cli_request(gb10_idx);
        check(!r_gb10_idx.ok && std::strcmp(r_gb10_idx.rejection.code, "kv_format_unsupported") == 0,
              "NCX-W4-1: GB10 sm_121 rejects NCX_SM120_IDX=1 before Section 1 read");

        ncx::CliPlanRequest gb10_pl = gb10_fp8;
        gb10_pl.kv_format = ncx::KvFormatId::q8_0;
        gb10_pl.kv_layout = ncx::KvLayoutId::sm120_planar;
        const auto r_gb10_pl = ncx::validate_cli_request(gb10_pl);
        check(!r_gb10_pl.ok && std::strcmp(r_gb10_pl.rejection.code, "kv_format_unsupported") == 0,
              "NCX-W4-1: GB10 sm_121 rejects NCX_SM120_KV=1 planar before Section 1 read");
    }

    // 7. NCX-W4-2: IEEE-754 NaN / +/-Inf / negative parameters fail closed everywhere (zero fail-open).
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();
        check(ncx::pool_capacity(qnan, kUltraSlab, kUltraExperts) == 0 &&
              ncx::pool_capacity(pinf, kUltraSlab, kUltraExperts) == 0 &&
              ncx::pool_capacity(ninf, kUltraSlab, kUltraExperts) == 0 &&
              !ncx::full_fits(qnan, 10.0, 0.0) && !ncx::full_fits(100.0, qnan, 0.0) &&
              !ncx::full_fits(100.0, 10.0, qnan) && !ncx::full_fits(pinf, 10.0, 0.0),
              "NCX-W4-2: pool_capacity and full_fits reject NaN and +/-Inf fail-closed");

        for (double bad : {qnan, pinf, ninf, -1.0}) {
            const auto r_res = ncx::evaluate_preload_feasibility(
                4, 512, 24.0, kUltraFixed4, bad, kUltraExpTotal, kUltraSlab, kUltraExperts,
                ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, 5.125);
            const auto r_kv = ncx::evaluate_preload_feasibility(
                4, 512, 24.0, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
                ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, bad);
            const auto r_fix = ncx::evaluate_preload_feasibility(
                4, 512, 24.0, bad, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
                ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, 5.125);
            const auto r_bud = ncx::evaluate_preload_feasibility(
                4, 512, bad, kUltraFixed4, 0.375, kUltraExpTotal, kUltraSlab, kUltraExperts,
                ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm, 5.125);
            check(!r_res && !r_kv && !r_fix && !r_bud &&
                  r_res.failure == ncx::LoadFailureKind::builder_rejected &&
                  r_kv.failure == ncx::LoadFailureKind::builder_rejected &&
                  r_res.placement.startup_slots == 0 && r_kv.placement.startup_slots == 0,
                  "NCX-W4-2: evaluate_preload_feasibility fails closed on NaN/+Inf/-Inf/negative inputs");
        }

        ncx::CliPlanRequest bad_res{};
        bad_res.is_serve_cmd = true;
        bad_res.slots = 4;
        bad_res.ctx = 131072;
        bad_res.tmax = 512;
        bad_res.reserve_mib_invalid = true;
        const auto rc_res = ncx::validate_cli_request(bad_res);
        check(!rc_res.ok && std::strcmp(rc_res.rejection.code, "invalid_argument") == 0,
              "NCX-W4-2: invalid --vram-reserve-mib/--vram-reserve fails closed with invalid_argument");
    }

    // 8. v0.2.48 feature boundaries: --head-lora (#12536) and multi-GPU (--layer-split / --tp 2) fail closed under --engine-builder.
    {
        ncx::CliPlanRequest lora_req{};
        lora_req.is_serve_cmd = true;
        lora_req.slots = 1;
        lora_req.ctx = 16384;
        lora_req.tmax = 512;
        lora_req.budget_gib = 31.4;
        lora_req.has_head_lora = true;
        const auto r_lora = ncx::validate_cli_request(lora_req);
        check(!r_lora.ok && std::strcmp(r_lora.rejection.code, "invalid_argument") == 0,
              "v0.2.48: --head-lora fails closed under --engine-builder");

        ncx::CliPlanRequest tp_req{};
        tp_req.is_serve_cmd = true;
        tp_req.slots = 1;
        tp_req.ctx = 16384;
        tp_req.tmax = 512;
        tp_req.budget_gib = 31.4;
        tp_req.has_peer = true;  // covers --peer-*, --layer-split, and --tp 2
        const auto r_tp = ncx::validate_cli_request(tp_req);
        check(!r_tp.ok && std::strcmp(r_tp.rejection.code, "backend_unsupported") == 0,
              "v0.2.48: multi-GPU (--peer-*/--layer-split/--tp 2) fails closed under --engine-builder");

        // NCX-EF-1: verify every v0.2.48 multi-GPU CLI combination triggers has_multi_gpu_request,
        // including --gpu-ids 0,1 without --gpus/--tp, --split-vram-gib, --tp-staged, --split-device, --tp-device;
        // while single-GPU (--gpus 1 / --gpu-ids 0 / --tp 1) stays allowed.
        ncx::MultiGpuRequestFlags single_ok{};
        single_ok.req_gpu_count = 1;
        single_ok.gpus_arg = 1;
        single_ok.tp_arg = 1;
        check(!ncx::has_multi_gpu_request(single_ok),
              "NCX-EF-1: single-GPU (--gpus 1 --gpu-ids 0 --tp 1) stays allowed");

        ncx::MultiGpuRequestFlags gpu_ids_01{};
        gpu_ids_01.req_gpu_count = 2;  // --gpu-ids 0,1 with gpus_arg=-1, tp_arg=-1, peer_dev_arg=-1
        check(ncx::has_multi_gpu_request(gpu_ids_01),
              "NCX-EF-1: --gpu-ids 0,1 without --gpus/--tp triggers multi-GPU rejection");

        ncx::MultiGpuRequestFlags split_vram{};
        split_vram.split_vram_gib = 16.0;
        ncx::MultiGpuRequestFlags tp_staged{};
        tp_staged.tp_staged_arg = true;
        ncx::MultiGpuRequestFlags split_dev{};
        split_dev.split_dev_explicit = true;
        ncx::MultiGpuRequestFlags tp_dev{};
        tp_dev.tp_dev_explicit = true;
        check(ncx::has_multi_gpu_request(split_vram) &&
              ncx::has_multi_gpu_request(tp_staged) &&
              ncx::has_multi_gpu_request(split_dev) &&
              ncx::has_multi_gpu_request(tp_dev),
              "NCX-EF-1: --split-vram-gib, --tp-staged, --split-device, --tp-device fail closed");
    }

    // Unified Checkpoint II: ncx::verify_post_alloc(BuiltExecutionPlan, ...) routes
    // pre-load plan vs post-alloc facts through strata::execution::reconcile_allocation().
    {
        const strata::execution::ExecutionBudget eb{512, 30ull << 30, 24ull << 30};
        const ncx::ExpertPlacement pool_ep{14336, false, 640, 120};
        const auto plan_pool = ncx::build_plan(4, eb, pool_ep, ncx::KvFormatId::bf16, ncx::KvStorageMode::elastic_vmm);
        check(static_cast<bool>(plan_pool) && plan_pool.build.plan.min_expert_pool_slots == ncx::min_expert_pool_slots,
              "P5-CKPT2: pool BuiltExecutionPlan carries >=8 hot-slot floor");

        ncx::PostAllocFacts f{};
        f.planned_full = false;
        f.actual_full = false;
        f.kv_storage = ncx::KvStorageMode::elastic_vmm;
        f.pool_elastic = true;
        f.slot_bytes = 256u << 10;
        f.actual_nslots = 960;
        f.actual_nscratch = 120;
        f.actual_pool_bytes = 960ull * f.slot_bytes;
        f.kv_peak_growth_bytes = 320ull * f.slot_bytes;

        check(ncx::verify_post_alloc(plan_pool.build.plan, f, 4, 4, ncx::KvFormatId::bf16, true).ok,
              "P5-CKPT2: matching post-alloc facts pass unified reconcile_allocation(BuiltExecutionPlan)");

        const auto bad_kv = ncx::verify_post_alloc(plan_pool.build.plan, f, 4, 4, ncx::KvFormatId::q4_0, true);
        check(!bad_kv.ok && std::strcmp(bad_kv.rejection.code, "kv_format_unsupported") == 0,
              "P5-CKPT2: silent BF16->Q4_0 KV substitution rejected via BuiltExecutionPlan");

        const auto bad_grow = ncx::verify_post_alloc(plan_pool.build.plan, f, 4, 4, ncx::KvFormatId::bf16, false);
        check(!bad_grow.ok && std::strcmp(bad_grow.rejection.code, "kv_growth_required") == 0,
              "P5-CKPT2: silent loss of elastic KV growth rejected via BuiltExecutionPlan");

        const auto bad_width = ncx::verify_post_alloc(plan_pool.build.plan, f, 2, 2, ncx::KvFormatId::bf16, true);
        check(!bad_width.ok && std::strcmp(bad_width.rejection.code, "schedule_mismatch") == 0,
              "P5-CKPT2: silent batch-slot truncation rejected via BuiltExecutionPlan");

        const ncx::ExpertPlacement full_ep{14336, true, 0, 0};
        const auto plan_full = ncx::build_plan(1, eb, full_ep, ncx::KvFormatId::fp8, ncx::KvStorageMode::fixed_vram);
        check(static_cast<bool>(plan_full) && plan_full.build.plan.all_resident,
              "P5-CKPT2: FULL resident FP8 plan builds cleanly");
        ncx::PostAllocFacts f_full{};
        f_full.planned_full = true;
        f_full.actual_full = true;
        f_full.kv_storage = ncx::KvStorageMode::fixed_vram;
        check(ncx::verify_post_alloc(plan_full.build.plan, f_full, 1, 1, ncx::KvFormatId::fp8, false).ok,
              "P5-CKPT2: FULL FP8 post-alloc reconciles");
        const auto bad_fp8 = ncx::verify_post_alloc(plan_full.build.plan, f_full, 1, 1, ncx::KvFormatId::q8_0, false);
        check(!bad_fp8.ok && std::strcmp(bad_fp8.rejection.code, "kv_format_unsupported") == 0,
              "P5-CKPT2: silent FP8->Q8_0 downgrade rejected via BuiltExecutionPlan");
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--dump-probe-json") == 0) {
        if (std::strcmp(argv[2], "feasible_24g") == 0) {
            std::printf("%s\n", ncx::format_engine_probe_v1_json(make_feasible_24g_probe()).c_str());
            return 0;
        }
        if (std::strcmp(argv[2], "infeasible_8g") == 0) {
            std::printf("%s\n", ncx::format_engine_probe_v1_json(make_infeasible_8g_probe()).c_str());
            return 0;
        }
        if (std::strcmp(argv[2], "infeasible_vision") == 0) {
            std::printf("%s\n", ncx::format_engine_probe_v1_json(make_infeasible_vision_probe()).c_str());
            return 0;
        }
        return 2;
    }
    test_tp5_01_exclusive_discard_active_slot();
    test_n1_parked_slot_reclaim_deadlock();
    test_n2_precancelled_admit_preserves_cache();
    test_n3_n4_reentrancy_and_mixed_sampling();
    test_p1_p2_peak_kv_nscratch_and_post_alloc();
    test_cli_kv_formats_storage_and_contracts();
    test_plan_json_v1_contract();
    test_wave4_preload_boundaries();
    std::fprintf(stderr, "Summary: %d failures\n", g_failures);
    return g_failures ? 1 : 0;
}
