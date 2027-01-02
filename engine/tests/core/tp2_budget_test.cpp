#include "strata/core/auto_cache.hpp"
#include "strata/core/tp2_comm.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::core;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}
constexpr int64_t MiB = 1ll << 20;
constexpr uint64_t uMiB = 1ull << 20;

ModelGeometry make_q4_lite_full() {
    ModelGeometry g{};
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;
    g.ssm_value_dim = 128 * 32;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    return g;
}
}  // namespace

int main() {
    const ModelGeometry g_tp = make_tp2_geometry(make_q4_lite_full());

    // 1. tp2_prefill_cap_chunk: serve caps at 4096, one-shot CLI caps at 512, non-positive stays 0.
    check(tp2_prefill_cap_chunk(0, true) == 0, "serve chunk 0 stays 0");
    check(tp2_prefill_cap_chunk(-512, true) == 0, "negative chunk stays 0");
    check(tp2_prefill_cap_chunk(256, true) == 256, "serve chunk 256 preserved");
    check(tp2_prefill_cap_chunk(2048, true) == 2048, "serve chunk 2048 preserved");
    check(tp2_prefill_cap_chunk(4096, true) == 4096, "serve chunk 4096 preserved");
    check(tp2_prefill_cap_chunk(8192, true) == 4096, "serve chunk 8192 caps at 4096");
    check(tp2_prefill_cap_chunk(4096, false) == 512, "CLI chunk 4096 caps at 512");
    check(tp2_prefill_cap_chunk(256, false) == 256, "CLI chunk 256 preserved");

    // 2. Context-dependent and blob-dependent exact workspace pricing.
    const Tp2PrefillBudgetSpec sp_163k{163840, 1855000, true, true, false};
    const Tp2PrefillBudgetSpec sp_256k{262144, 1855000, true, true, false};
    const Tp2PrefillBudgetSpec sp_1m{1048576, 1855000, true, true, false};
    const Tp2PrefillBudgetSpec sp_1m_no_stg_fused{1048576, 1855000, false, false, false};
    const Tp2PrefillBudgetSpec sp_1m_q8blob{1048576, 4000000, true, true, false};
    const Tp2PrefillBudgetSpec sp_163k_q4s{163840, 1855000, true, true, true};

    check(tp2_prefill_est_mib(g_tp, 0, sp_163k) == 0, "est(0) == 0");

    // Verify Astra's exact 1M context lower bounds (513 / 1012 / 1677 MiB before staging/fused)
    // and that our estimate with staging + fused + 32 MiB margin covers them cleanly.
    const uint64_t b1m_512 = tp2_prefill_workspace_bytes(g_tp, 512, sp_1m_no_stg_fused);
    const uint64_t b1m_2048 = tp2_prefill_workspace_bytes(g_tp, 2048, sp_1m_no_stg_fused);
    const uint64_t b1m_4096 = tp2_prefill_workspace_bytes(g_tp, 4096, sp_1m_no_stg_fused);
    check((b1m_512 >> 20) >= 513 && (b1m_512 >> 20) <= 520, "1M w/o stg/fused chunk 512 ~= 513 MiB");
    check((b1m_2048 >> 20) >= 1012 && (b1m_2048 >> 20) <= 1020, "1M w/o stg/fused chunk 2048 ~= 1012 MiB");
    check((b1m_4096 >> 20) >= 1677 && (b1m_4096 >> 20) <= 1685, "1M w/o stg/fused chunk 4096 ~= 1677 MiB");

    // With staging + fused + 32 MiB margin at 1M context: must exceed raw allocations.
    check(tp2_prefill_est_mib(g_tp, 512, sp_1m) >= 575, "1M est(512) includes 256 MiB sel_scores + stg + fused");
    check(tp2_prefill_est_mib(g_tp, 2048, sp_1m) >= 1085, "1M est(2048) includes 256 MiB sel_scores + stg + fused");
    check(tp2_prefill_est_mib(g_tp, 4096, sp_1m) >= 1765, "1M est(4096) includes 256 MiB sel_scores + stg + fused");

    // Context scaling: 1M > 256K > 163K by ~216 MiB (256 * (262146 - 40962) * 4 B).
    const int64_t d_ctx = tp2_prefill_est_mib(g_tp, 2048, sp_1m) - tp2_prefill_est_mib(g_tp, 2048, sp_163k);
    check(d_ctx >= 215 && d_ctx <= 217, "1M vs 163K sel_scores delta is ~216 MiB");
    check(tp2_prefill_est_mib(g_tp, 2048, sp_256k) > tp2_prefill_est_mib(g_tp, 2048, sp_163k),
          "256K est > 163K est");

    // Blob scaling: 16 * (4.0M - 1.855M) ~= +33 MiB.
    const int64_t d_blob = tp2_prefill_est_mib(g_tp, 2048, sp_1m_q8blob) - tp2_prefill_est_mib(g_tp, 2048, sp_1m);
    check(d_blob >= 32 && d_blob <= 34, "larger max_blob raises 16-slot staging estimate");

    // Q4S adds 48 KiB/tok (+96 MiB at 2048).
    const int64_t d_q4s = tp2_prefill_est_mib(g_tp, 2048, sp_163k_q4s) - tp2_prefill_est_mib(g_tp, 2048, sp_163k);
    check(d_q4s == 96, "Q4S adds 96 MiB at chunk 2048");

    // Small chunks shrink sel_batch (< 256) and attn_batch (< 128) at 1M context!
    check(tp2_prefill_est_mib(g_tp, 128, sp_1m) < tp2_prefill_est_mib(g_tp, 256, sp_1m) - 150,
          "1M chunk 128 halves 256 MiB sel_scores");
    check(tp2_prefill_est_mib(g_tp, 64, sp_1m) < tp2_prefill_est_mib(g_tp, 128, sp_1m) - 80,
          "1M chunk 64 quarters 256 MiB sel_scores");

    // 3. Rank 1 keep_extra_mib scales with context and includes kTp2CacheAlignMib so 1M never under-reserves on rank 1.
    const int64_t k1_163k = tp2_rank1_keep_extra_mib(g_tp, 2048, true, sp_163k, kLateAllocMib);
    const int64_t k1_1m = tp2_rank1_keep_extra_mib(g_tp, 2048, true, sp_1m, kLateAllocMib);
    check(k1_163k >= tp2_prefill_est_mib(g_tp, 512, sp_163k) + kLateAllocMib + kTp2CacheAlignMib,
          "rank1 keep_extra at 163K covers min chunk + late + cache align");
    check(k1_1m >= tp2_prefill_est_mib(g_tp, 512, sp_1m) + kLateAllocMib + kTp2CacheAlignMib && k1_1m > 830,
          "rank1 keep_extra at 1M covers 1M sel_scores + late + cache align (>830 MiB)");

    // 4. tp2_pred_rank1_free_mib matches keep1 = reserve + keep1_extra_mib.
    check(tp2_pred_rank1_free_mib(10214 * uMiB, 8141 * uMiB, 256, k1_163k) == 2073,
          "rank1 all-fit leaves exact surplus");
    check(tp2_pred_rank1_free_mib(10580 * uMiB, 9980 * uMiB, 512, k1_163k) == 512 + k1_163k,
          "rank1 spilling stops at reserve + keep1_extra_mib");

    // 5. tp2_prefill_fit_chunk: ZERO slack, NEVER bypasses fit checks on floor; steps down to 256/128/64 or fails closed (0).
    // 5a. Normal 163K TITAN Xp: 2048 keeps 2048, 4096 keeps 4096 with zero slack.
    check(tp2_prefill_fit_chunk(g_tp, 2048, sp_163k, 1562, 690, 2073, 512) == 2048,
          "163K TITAN Xp --prefill 2048 keeps 2048");
    check(tp2_prefill_fit_chunk(g_tp, 4096, sp_163k, 2242, 690, 2073, 512) == 4096,
          "163K TITAN Xp --prefill 4096 keeps 4096");
    // 5b. 256K TITAN Xp zero-slack boundary: 1 MiB short steps 2048 -> 1024; with kTp2CacheAlignMib pad keeps 2048.
    const int64_t est_256k_2k = tp2_prefill_est_mib(g_tp, 2048, sp_256k);
    check(tp2_prefill_fit_chunk(g_tp, 2048, sp_256k, est_256k_2k + 690 - 1, 690, 1900, 512) == 1024,
          "256K 1 MiB below est(2048)+keep0 steps down to 1024 (zero slack)");
    check(tp2_prefill_fit_chunk(g_tp, 2048, sp_256k, est_256k_2k + 690 + kTp2CacheAlignMib - 2, 690, 1900, 512) == 2048,
          "256K with kTp2CacheAlignMib pad survives 2 MiB CUDA slab rounding and keeps 2048");
    // 5c. 1M tight card: chunk 512 needs 578 + 690 = 1268 MiB; with 1000 MiB free it MUST step down to 64.
    const int64_t fit_1m_tight = tp2_prefill_fit_chunk(g_tp, 4096, sp_1m, 1000, 690, 1500, 512);
    check(fit_1m_tight == 64, "1M tight rank0 (1000 MiB vs 690 keep) steps down to 64");
    // 5d. Astra's boundary probe (zero slack): chunk 64 at 1M costs 221 MiB, so 847 MiB free vs 690 keep
    // (need 911 MiB) MUST be rejected on rank 0, and exact -1 MiB boundary MUST be rejected on BOTH ranks!
    const int64_t est_1m_64 = tp2_prefill_est_mib(g_tp, 64, sp_1m);
    check(est_1m_64 == 221, "1M chunk 64 conservative estimate is 221 MiB");
    check(tp2_prefill_fit_chunk(g_tp, 4096, sp_1m, 847, 690, 2000, 512) == 0,
          "Astra probe: 1M chunk 64 with 847 MiB free vs 690 keep rejected (zero slack)");
    check(tp2_prefill_fit_chunk(g_tp, 64, sp_1m, est_1m_64 + 690 - 1, 690, 2000, 512) == 0,
          "rank0 1 MiB below est(64)+keep0 rejected");
    check(tp2_prefill_fit_chunk(g_tp, 64, sp_1m, est_1m_64 + 690, 690, 2000, 512) == 64,
          "rank0 exact est(64)+keep0 accepted");
    check(tp2_prefill_fit_chunk(g_tp, 64, sp_1m, 2000, 690, est_1m_64 + 512 - 1, 512) == 0,
          "rank1 1 MiB below est(64)+keep1 rejected");
    check(tp2_prefill_fit_chunk(g_tp, 64, sp_1m, 2000, 690, est_1m_64 + 512, 512) == 64,
          "rank1 exact est(64)+keep1 accepted");
    // 5e. Impossible VRAM fails closed on either rank and free0 == 0 is not unconstrained.
    check(tp2_prefill_fit_chunk(g_tp, 4096, sp_1m, 500, 690, 1500, 512) == 0,
          "rank0 below minimum headroom fails closed (returns 0)");
    check(tp2_prefill_fit_chunk(g_tp, 4096, sp_1m, 2000, 690, 400, 512) == 0,
          "rank1 below minimum headroom fails closed (returns 0)");
    check(tp2_prefill_fit_chunk(g_tp, 4096, sp_1m, 0, 690, 2000, 512) == 0,
          "free0 == 0 fails closed (not treated as unconstrained)");
    // 5f. Pre-cache unconstrained rank0 (free0_mib = -1) still constrains on rank1!
    const Tp2PrefillBudgetSpec sp_dino{131072, 2300000, true, true, false};
    const int64_t k1_dino = tp2_rank1_keep_extra_mib(g_tp, 4096, true, sp_dino, kLateAllocMib);
    const int64_t dino_pred_f1 = tp2_pred_rank1_free_mib(10580 * uMiB, 9980 * uMiB, 512, k1_dino);
    const int64_t dino_planned = tp2_prefill_fit_chunk(g_tp, 4096, sp_dino, -1, 0, dino_pred_f1, 512 + kLateAllocMib);
    check(dino_planned == 512, "Dino 2x 1080 Ti caps planned chunk to 512");

    // 6. End-to-end auto_cache_slots regression: Dino-case and normal 256K wins preserved.
    const int64_t blob = 1643000;
    const int64_t free0_b = 9277 * MiB;
    const int64_t reserve_fixed = (256 + 178) * MiB;
    const AutoCacheSlots old_2048 = auto_cache_slots(free0_b, reserve_fixed + (160 + (2048 * 680) / 1024) * MiB, blob, 1, kLateAllocMib);
    const AutoCacheSlots new_2048 = auto_cache_slots(free0_b, reserve_fixed + tp2_prefill_est_mib(g_tp, 2048, sp_256k) * MiB, blob, 1, kLateAllocMib);
    check(new_2048.slots > old_2048.slots + 350, "256K --prefill 2048 gains >350 GPU0 expert slots");

    const AutoCacheSlots old_4096 = auto_cache_slots(free0_b, reserve_fixed + (160 + (4096 * 680) / 1024) * MiB, blob, 1, kLateAllocMib);
    const AutoCacheSlots new_4096 = auto_cache_slots(free0_b, reserve_fixed + tp2_prefill_est_mib(g_tp, 4096, sp_256k) * MiB, blob, 1, kLateAllocMib);
    check(new_4096.slots > old_4096.slots + 800, "256K --prefill 4096 gains >800 GPU0 expert slots");

    const int64_t dino_free0_b = 7480 * MiB;
    const int64_t dino_base = (512 + 7) * MiB;
    const int64_t dino_blob = 2044723;
    const AutoCacheSlots dino_old = auto_cache_slots(dino_free0_b, dino_base + 2880 * MiB, dino_blob, 1, kLateAllocMib);
    const AutoCacheSlots dino_new = auto_cache_slots(
        dino_free0_b, dino_base + tp2_prefill_est_mib(g_tp, dino_planned, sp_dino) * MiB, dino_blob, 1, kLateAllocMib);
    check(dino_new.slots > dino_old.slots + 1200, "Dino 2x 1080 Ti still gains >1200 GPU0 expert slots");

    std::printf("tp2_budget_test: %d checks passed\n", checks);
    return 0;
}
