// src/core/mtp_shared_idx_trim_test.cpp - CPU layout-consistency & VRAM-savings tests for MTP shared-KV idx_pooled trim.
//
// Verifies:
//   1. Exact layout invariant `qsa_state_init_used_bytes <= qsa_state_bytes` across ALL 16 combinations of
//      (external_kv_pool, idx_pooled_enabled, slim/kQsaRingNoIndexer, e12_decode) plus kv_arena_ == nullptr fallback.
//   2. Exact VRAM savings vs v6 (ring=-1, external_idx_pool=false, enable_idx_pool=true) across:
//        - B=8  x 256K (9 drafters,  286,720 cells): >= 288.0 MiB state_arena + 35.0 MiB kv_arena = 323.0 MiB
//        - B=16 x 256K (17 drafters, 327,680 cells): >= 544.0 MiB state_arena + 40.0 MiB kv_arena = 584.0 MiB
//        - B=32 x 128K (33 drafters, 327,680 cells): >= 528.0 MiB state_arena + 40.0 MiB kv_arena = 568.0 MiB
//   3. Negative controls catching under-allocation (external_idx_pool=true when idx_pooled_enabled=false)
//      and dead-space over-allocation (v6 bug: external_idx_pool=false when idx_pooled_enabled=true).
#include "strata/core/mtp_slim.hpp"
#include "strata/core/shared_idx_pool_contract.hpp"

#include <cstdint>
#include <cstdio>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint64_t align_up16(uint64_t n) { return (n + 15ull) & ~15ull; }
uint64_t align_up256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct LayoutCfg {
    int64_t max_cells = 262144;
    int64_t page_size = 4;
    int64_t idx_block = 4;
    int64_t idx_dim = 128;
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t ring_cells = -1;
    bool external_kv_pool = true;
    bool with_page_table = true;
    bool external_idx_pool = false;
    bool arena_idx_pooled_enabled = false;
    bool slim = false;
    bool e12_enabled = false;
    bool e12_host = false;
};

// Exact mirror of layer.cpp::qsa_state_bytes (non-VMM, no RoPE, INT8 KV format).
uint64_t model_qsa_state_bytes(const LayoutCfg& c) {
    const QsaKvPlan p = resolve_qsa_kv_plan(c.max_cells, c.page_size, c.idx_block, 0, 4096,
                                            c.ring_cells, false, false, c.slim);
    const bool shared_idx = c.external_kv_pool && c.external_idx_pool && p.mode == 0 &&
                            c.ring_cells <= 0 && p.pooled_rows > 2;
    uint64_t n = 0;
    if (!c.external_kv_pool) {
        const uint64_t kv_cell_bytes = (uint64_t) c.n_head_kv * ((uint64_t) c.head_dim * 2 +
                                       (uint64_t) (c.head_dim / 64) * 4);
        n += (uint64_t) p.slots * (uint64_t) c.page_size * kv_cell_bytes + 64 + 4 * 16;
    }
    if (c.with_page_table) n += (uint64_t) p.pages * 4;
    n += (uint64_t) (c.idx_block - 1) * (uint64_t) c.idx_dim * 4;
    n += (uint64_t) c.idx_dim * 4;
    const bool e12_on = !shared_idx && c.e12_enabled && c.ring_cells == 0 && p.pooled_rows > 2 && c.idx_dim == 128;
    const bool e12_h = e12_on && c.e12_host;
    if (!shared_idx && !e12_h) n += (uint64_t) p.pooled_rows * (uint64_t) c.idx_dim * 4;
    if (e12_on) {
        n += (uint64_t) p.pooled_rows * (uint64_t) c.idx_dim * 2 + 128;
        n += (uint64_t) p.pooled_rows * 4 + 16;
    }
    n += 16;   // block_pos
    n += 32 + 16;  // step + attention_status
    n += (uint64_t) c.n_head * 4;
    return align_up16(n) + 256;
}

// Exact mirror of layer.cpp::qsa_state_init cursor consumption.
uint64_t model_qsa_state_init_used(const LayoutCfg& c) {
    const QsaKvPlan p = resolve_qsa_kv_plan(c.max_cells, c.page_size, c.idx_block, 0, 4096,
                                            c.ring_cells, false, false, c.slim);
    const bool use_shared = c.external_kv_pool && p.mode == 0;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        used = align_up16(used) + bytes;
    };
    if (!use_shared) {
        const uint64_t rows = (uint64_t) p.slots * (uint64_t) c.n_head_kv * (uint64_t) c.page_size;
        take(rows * (uint64_t) c.head_dim);
        take(rows * (uint64_t) c.head_dim);
        take(rows * (uint64_t) (c.head_dim / 64) * 2);
        take(rows * (uint64_t) (c.head_dim / 64) * 2);
    }
    if (c.with_page_table) take((uint64_t) p.pages * 4);
    take((uint64_t) (c.idx_block - 1) * (uint64_t) c.idx_dim * 4);
    take((uint64_t) c.idx_dim * 4);
    const bool shared_idx = use_shared && c.arena_idx_pooled_enabled && c.ring_cells <= 0 && p.pooled_rows > 2;
    const bool e12_on = !shared_idx && c.e12_enabled && c.ring_cells == 0 && p.pooled_rows > 2 && c.idx_dim == 128;
    const bool e12_h = e12_on && c.e12_host;
    if (!shared_idx && !e12_h) take((uint64_t) p.pooled_rows * (uint64_t) c.idx_dim * 4);
    if (e12_on) {
        used += 128;
        take((uint64_t) p.pooled_rows * (uint64_t) c.idx_dim * 2);
        take((uint64_t) p.pooled_rows * 4);
    }
    take(4);       // block_pos
    take(32);      // step
    take(4);       // attention_status
    take((uint64_t) c.n_head * 4);
    return used;
}

void test_all_16_layout_combinations() {
    std::printf("1. layout consistency (used <= sb) across all 16 combinations + kv_arena == nullptr fallback\n");
    for (int ext_kv = 0; ext_kv <= 1; ++ext_kv) {
        for (int idx_pool_en = 0; idx_pool_en <= 1; ++idx_pool_en) {
            for (int slim = 0; slim <= 1; ++slim) {
                for (int e12 = 0; e12 <= 1; ++e12) {
                    LayoutCfg c{};
                    c.external_kv_pool = (ext_kv != 0);
                    c.slim = (slim != 0);
                    c.e12_enabled = (e12 != 0);
                    c.ring_cells = c.external_kv_pool ? mtp_slim_ring_fallback_arg(c.slim)
                                                      : mtp_slim_ring_arg(c.slim, 0, c.max_cells, 8);
                    // With our fix: arena_idx_pooled_enabled = (!slim && idx_pool_en), and external_idx_pool matches it!
                    c.arena_idx_pooled_enabled = c.external_kv_pool && !c.slim && (idx_pool_en != 0);
                    c.external_idx_pool = c.arena_idx_pooled_enabled;
                    const uint64_t sb = model_qsa_state_bytes(c);
                    const uint64_t used = model_qsa_state_init_used(c);
                    check(used <= sb, "qsa_state_init_used <= qsa_state_bytes");
                    // Also check slack is strictly bounded (< 512 B, i.e., zero 16/32 MiB dead waste!).
                    check(sb - used < 512ull, "no dead multi-MiB slack in state_arena_");
                }
            }
        }
    }
}

void test_exact_vram_savings() {
    std::printf("2. exact VRAM savings table (v6 vs mtp-shared-idx-trim)\n");
    struct Case {
        const char* name;
        int64_t drafters;
        int64_t max_cells;
        int64_t shared_cells;
        double min_state_mib;
        double min_total_mib;
    };
    const Case cases[] = {
        {"B=8  x 256K",  9, 262144, 286720, 288.0, 323.0},
        {"B=16 x 256K", 17, 262144, 327680, 544.0, 584.0},
        {"B=32 x 128K", 33, 131072, 327680, 528.0, 568.0},
    };
    for (const Case& tc : cases) {
        // v6 buggy path: ring=-1, external_idx_pool=false, enable_idx_pool=true (with SHARED_IDX_POOL=1 & SLIM=1).
        LayoutCfg v6{};
        v6.max_cells = tc.max_cells;
        v6.ring_cells = -1;
        v6.external_kv_pool = true;
        v6.external_idx_pool = false;
        v6.arena_idx_pooled_enabled = true;
        v6.slim = true;
        const uint64_t v6_sb = model_qsa_state_bytes(v6);
        const uint64_t v6_arena_idx = align_up256((uint64_t) ((tc.shared_cells + 3) / 4) * 512ull);

        // Fixed path (SLIM=1, SHARED_IDX_POOL=1): ring=kQsaRingNoIndexer, enable_idx_pool=false -> 0 B kv_arena idx + 2 rows state_arena!
        LayoutCfg fix{};
        fix.max_cells = tc.max_cells;
        fix.ring_cells = mtp_slim_ring_fallback_arg(true);
        fix.external_kv_pool = true;
        fix.external_idx_pool = false;
        fix.arena_idx_pooled_enabled = false;
        fix.slim = true;
        const uint64_t fix_sb = model_qsa_state_bytes(fix);
        const uint64_t fix_used = model_qsa_state_init_used(fix);
        check(fix_used <= fix_sb, "fixed slim+shared used <= sb");

        const double state_saved_mib = (double) ((v6_sb - fix_sb) * (uint64_t) tc.drafters) / 1048576.0;
        const double arena_saved_mib = (double) v6_arena_idx / 1048576.0;
        const double total_saved_mib = state_saved_mib + arena_saved_mib;
        std::printf("   [%s | %2lld drafters | %6lld cells] state_arena: +%.1f MiB | kv_arena idx: +%.1f MiB | TOTAL: +%.1f MiB\n",
                    tc.name, (long long) tc.drafters, (long long) tc.shared_cells,
                    state_saved_mib, arena_saved_mib, total_saved_mib);
        check(state_saved_mib >= tc.min_state_mib - 0.05, "state_arena savings meet target");
        check(total_saved_mib >= tc.min_total_mib - 0.05, "total savings meet target");

        // Also check SLIM=0 + SHARED_IDX_POOL=1 still saves full state_arena dead waste!
        LayoutCfg noslim = v6;
        noslim.slim = false;
        noslim.external_idx_pool = true;
        const uint64_t noslim_sb = model_qsa_state_bytes(noslim);
        const uint64_t noslim_used = model_qsa_state_init_used(noslim);
        check(noslim_used <= noslim_sb, "non-slim shared_idx used <= sb");
        const double noslim_saved = (double) ((v6_sb - noslim_sb) * (uint64_t) tc.drafters) / 1048576.0;
        check(noslim_saved >= tc.min_state_mib, "non-slim shared_idx still saves full state_arena waste");
    }
}

void test_negative_controls() {
    std::printf("3. negative controls (under-allocation & v6 dead-waste detectors)\n");
    // Neg-1: Passing external_idx_pool=true when arena_idx_pooled_enabled=false MUST under-allocate!
    LayoutCfg bad_under{};
    bad_under.max_cells = 262144;
    bad_under.ring_cells = -1;
    bad_under.external_kv_pool = true;
    bad_under.external_idx_pool = true;
    bad_under.arena_idx_pooled_enabled = false;
    bad_under.slim = false;
    check(model_qsa_state_init_used(bad_under) > model_qsa_state_bytes(bad_under),
          "neg1 detects under-allocation when external_idx_pool mismatches arena");

    // Neg-2: v6 bug (external_idx_pool=false when arena_idx_pooled_enabled=true) leaves > 32 MiB dead slack!
    LayoutCfg bad_v6{};
    bad_v6.max_cells = 262144;
    bad_v6.ring_cells = -1;
    bad_v6.external_kv_pool = true;
    bad_v6.external_idx_pool = false;
    bad_v6.arena_idx_pooled_enabled = true;
    bad_v6.slim = false;
    check(model_qsa_state_bytes(bad_v6) - model_qsa_state_init_used(bad_v6) >= (32ull << 20),
          "neg2 detects >= 32 MiB/slot dead slack in v6");
}

}  // namespace

int main() {
    test_all_16_layout_combinations();
    test_exact_vram_savings();
    test_negative_controls();
    if (g_fails != 0) {
        std::fprintf(stderr, "mtp_shared_idx_trim_test: FAILED (%d/%d checks failed)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("mtp_shared_idx_trim_test: ALL PASS (%d/%d checks)\n", g_checks, g_checks);
    return 0;
}
