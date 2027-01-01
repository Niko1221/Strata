// tests/core/kve3_auto_test.cpp - CPU unit tests for STRATA_KV_EXPERT_BALANCE=1 (KVE3-AUTO).
//
// Validates:
//   1. Strict default-off env parsing (only exact "1" activates).
//   2. Batched QSA stream_opt 4096-cliff floor invariants across ntok=1..8, cap=2048..4096, page_size=1/4/16,
//      DFlash2/wide multi-row slot floors, and explicit --kv-resident lift (4096 -> 8192 under --batch-mtp when =1;
//      untouched when =0, solo, multi-GPU spill-walk, non-serve, split_same, or Metal).
//   3. Exact KV bytes-per-cell-per-layer (FP16/INT8/K8V4/Q4_0) and host UVA KV RAM sizing.
//   4. Calibrated 16 GB / 24 GB / 32 GB x 32K / 64K / 128K / 256K B=8 scenarios (both 9-session stock & 8-session direct-slot).
//   5. Low host-RAM & unknown host-RAM fail-closed fallback (never risks OS OOM).
//   6. Eligibility guards (Metal, multi-GPU, non-serve, split_same, batch<2, explicit expert_cache, kv_grow, vram_elastic, small context).
//   7. Overflow / adversarial numeric bounds (saturated uint64 arithmetic, cap=INT64_MAX & ps=1, huge reserves, zero/negative shapes).

#include "strata/program/kve3_auto.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

namespace kve3 = strata::program::kve3_auto;

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (cond) {                                                                                   \
            ++g_pass;                                                                                 \
        } else {                                                                                      \
            ++g_fail;                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
        }                                                                                             \
    } while (0)

// Exact session_bytes model for 40-layer Q4-lite (10 QSA + 30 GDN, 2 KV heads, head_dim=256, n_rot=64):
// RoPE cos+sin tables are allocated ONCE per session on the primary QSA layer (session.cpp:75, layer.cpp:844).
uint64_t mock_q4lite_session_bytes(int64_t max_context, int64_t kv_res_cells, bool int8 = true) {
    const int64_t n_qsa = 10;
    const int64_t ps = 4;
    const uint64_t bpc = kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, int8);
    const int64_t pages = (max_context + ps - 1) / ps;
    int64_t slots = pages;
    int mode = 0;
    if (kv_res_cells > 0) {
        const int64_t r = ((std::max)(kv_res_cells, int64_t{4096}) + ps - 1) / ps;
        if (r < pages) {
            mode = 1;
            slots = r;
        }
    }
    const uint64_t kv_pool = (uint64_t) n_qsa * ((uint64_t) slots * (uint64_t) ps * bpc + 128ull);
    const uint64_t idx_pooled = (uint64_t) n_qsa * (uint64_t) (max_context / 4 + 2) * 128ull * 4ull;
    // Primary QSA layer only: max_context * (n_rot/2) * 4 * 2 = max_context * 256 B (16 MiB @ 64K, 32 MiB @ 128K).
    const uint64_t rope = (uint64_t) max_context * 256ull;
    const uint64_t gdn_and_misc = 71ull << 20;
    const uint64_t map_bytes = mode == 1 ? ((uint64_t) n_qsa * (uint64_t) slots * 16ull) : 0ull;
    return kv_pool + idx_pooled + rope + gdn_and_misc + map_bytes;
}

kve3::Kve3PlanInput make_q4lite_base(uint64_t total_vram_gib, int64_t max_context, int n_kv_sessions,
                                     uint64_t avail_ram_gib) {
    kve3::Kve3PlanInput in{};
    in.balance_on = true;
    in.is_metal = false;
    in.single_gpu = true;
    in.serve = true;
    in.split_same = false;
    in.auto_cache = true;
    in.kv_grow_on = false;
    in.vram_elastic = false;
    in.batch = 8;
    in.n_kv_sessions = n_kv_sessions;
    in.batch_mtp = true;
    in.ntok_per_slot = 2;
    in.asked_kv_resident = 0;
    in.max_context = max_context;
    in.selection_cap = 2051;
    in.page_size = 4;
    in.n_qsa_layers = 10;
    const uint64_t total_b = total_vram_gib << 30;
    const uint64_t dense_trunk = (2600ull << 20);
    in.free_vram_before_sessions = total_b > dense_trunk ? (total_b - dense_trunk) : 0;
    in.non_session_fixed_vram = (3050ull << 20);
    in.total_experts = 10240;
    in.avg_expert_blob = 2088960ull;
    in.experts_all_bytes = (uint64_t) in.total_experts * in.avg_expert_blob;
    in.host_mem_known = true;
    in.avail_host_ram = avail_ram_gib << 30;
    const uint64_t bpc = kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, true);
    in.kv_host_bytes_per_session = kve3::host_kv_bytes_per_session(10, max_context, 4, bpc);
    in.later_host_bytes = in.experts_all_bytes;
    in.host_ram_reserve_bytes = 8ull << 30;
    return in;
}

void test_env_parser() {
    CHECK(!kve3::parse_env(nullptr));
    CHECK(!kve3::parse_env(""));
    CHECK(!kve3::parse_env("0"));
    CHECK(!kve3::parse_env("2"));
    CHECK(!kve3::parse_env("10"));
    CHECK(!kve3::parse_env("11"));
    CHECK(!kve3::parse_env("true"));
    CHECK(!kve3::parse_env("1 "));
    CHECK(!kve3::parse_env(" 1"));
    CHECK(kve3::parse_env("1"));
}

void test_4096_cliff_and_stream_opt_floor() {
    const int64_t caps[] = {2048, 2051, 2052, 4096};
    const int64_t pss[] = {1, 4, 16};
    for (int64_t cap : caps) {
        for (int64_t ps : pss) {
            const int64_t max_pages_per_q = (cap + ps - 1) / ps + 1;
            for (int ntok = 1; ntok <= 8; ++ntok) {
                for (int bm = 0; bm <= 1; ++bm) {
                    const int64_t cells = kve3::min_stream_opt_cells(bm != 0, ntok, cap, ps);
                    const int64_t slots = (cells + ps - 1) / ps;
                    const bool multi_tok = (bm != 0) || (ntok >= 2);
                    const int eff_ntok = multi_tok ? (std::max)(2, ntok) : 1;
                    const int64_t verify_min_slots = (std::max)((int64_t) eff_ntok * max_pages_per_q, int64_t{1024});
                    CHECK(slots >= verify_min_slots);
                    CHECK(cells % ps == 0);
                    if (multi_tok) CHECK(cells >= 8192);
                    else CHECK(cells >= 4096);
                }
            }
        }
    }

    CHECK(kve3::min_stream_opt_cells(true, 2, 2051, 4) == 8192);
    CHECK(kve3::min_stream_opt_cells(true, 4, 2051, 4) == 8224);
    CHECK(kve3::min_stream_opt_cells(true, 8, 2051, 4) == 16448);
    CHECK(kve3::min_stream_opt_cells(false, 1, 2051, 4) == 4096);
    // Multi-row ntok_per_slot >= 2 lifts floor even if batch_mtp bool is false (defensive DFlash2/wide check).
    CHECK(kve3::min_stream_opt_cells(false, 4, 2051, 4) == 8224);
    CHECK(kve3::min_stream_opt_cells(false, 8, 2051, 4) == 16448);

    CHECK(kve3::clamp_explicit_kv_resident(false, 4096, 131072, true, 2, 2051, 4) == 4096);
    CHECK(kve3::clamp_explicit_kv_resident(true, 4096, 131072, true, 2, 2051, 4) == 8192);
    CHECK(kve3::clamp_explicit_kv_resident(true, 8192, 131072, true, 2, 2051, 4) == 8192);
    CHECK(kve3::clamp_explicit_kv_resident(true, 8192, 131072, true, 4, 2051, 4) == 8224);
    CHECK(kve3::clamp_explicit_kv_resident(true, 8192, 131072, true, 8, 2051, 4) == 16448);
    CHECK(kve3::clamp_explicit_kv_resident(true, 16384, 131072, true, 2, 2051, 4) == 16384);
    CHECK(kve3::clamp_explicit_kv_resident(true, 4096, 8192, true, 2, 2051, 4) == 4096);
}

void test_kv_bytes_calibration() {
    CHECK(kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, false) == 2048ull);
    CHECK(kve3::kv_bytes_per_cell_per_layer(2, 256, false, false, true)  == 1056ull);
    CHECK(kve3::kv_bytes_per_cell_per_layer(2, 256, false, true,  false) == 816ull);
    CHECK(kve3::kv_bytes_per_cell_per_layer(2, 256, true,  false, false) == 576ull);
    CHECK(kve3::kv_bytes_per_cell_per_layer(0, 256, false, false, true)  == 0ull);

    const uint64_t s128 = kve3::host_kv_bytes_per_session(10, 131072, 4, 1056ull);
    CHECK(s128 == 10ull * (131072ull * 1056ull + 64ull));
    const double gib8 = (double) (8ull * s128) / 1073741824.0;
    CHECK(gib8 > 10.30 && gib8 < 10.33);

    // Cross-check single-session VRAM against calibrated 40-layer Q4-lite telemetry (64K ~827 MiB, 128K ~1583 MiB).
    const double mib64 = (double) mock_q4lite_session_bytes(65536, 0) / 1048576.0;
    const double mib128 = (double) mock_q4lite_session_bytes(131072, 0) / 1048576.0;
    CHECK(mib64 >= 820.0 && mib64 <= 835.0);
    CHECK(mib128 >= 1575.0 && mib128 <= 1595.0);
}

void test_32gb_24gb_16gb_matrix() {
    // 1. 32 GB @ 32K B=8 (8s direct-slot): already AR=1 -> stays kv_resident=0!
    {
        auto in = make_q4lite_base(32, 32768, 8, 96);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(32768, w); });
        CHECK(r.chosen_kv_resident == 0);
        CHECK(!r.auto_enabled && r.hits_all_resident);
        CHECK(std::strcmp(r.reason, "already_all_resident") == 0);
        CHECK(r.full_kv_expert_slots == 10240 && r.chosen_expert_slots == 10240);
    }

    // 2. 32 GB @ 64K B=8 (9s stock): selects 32768 (largest AR=1 window)!
    {
        auto in = make_q4lite_base(32, 65536, 9, 96);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(65536, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
        CHECK(r.chosen_kv_resident == 32768);
        CHECK(r.full_kv_expert_slots < 10240 && r.chosen_expert_slots == 10240);
        CHECK(r.vram_saved_bytes > (2ull << 30));
        CHECK(std::strcmp(r.reason, "ar1_target") == 0);
    }

    // 3. 32 GB @ 128K B=8 (8s direct-slot & 9s stock): crosses 10,240/10,240 AR=1!
    for (int ns : {8, 9}) {
        auto in = make_q4lite_base(32, 131072, ns, 96);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
        CHECK(r.chosen_kv_resident >= 8192 && r.chosen_kv_resident <= 32768);
        CHECK(r.full_kv_expert_slots < 8000);
        CHECK(r.chosen_expert_slots == 10240);
        CHECK(r.vram_saved_bytes > (7ull << 30));
        CHECK(std::strcmp(r.reason, "ar1_target") == 0);
    }

    // 4a. 32 GB @ 256K B=8 (8s direct-slot): severe residency cliff -> 10,240/10,240 AR=1!
    {
        auto in = make_q4lite_base(32, 262144, 8, 128);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(262144, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
        CHECK(r.full_kv_expert_slots < 2000);
        CHECK(r.chosen_kv_resident >= 8192 && r.chosen_kv_resident <= 32768);
        CHECK(r.chosen_expert_slots == 10240);
        CHECK(r.vram_saved_bytes > (17ull << 30));
        CHECK(std::strcmp(r.reason, "ar1_target") == 0);
    }

    // 4b. 32 GB @ 256K B=8 (9s stock): rescues actual full-KV OOM (0 slots) -> 10,240/10,240 AR=1!
    {
        auto in = make_q4lite_base(32, 262144, 9, 128);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(262144, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
        CHECK(r.full_kv_expert_slots == 0);
        CHECK(r.chosen_kv_resident >= 8192 && r.chosen_kv_resident <= 16384);
        CHECK(r.chosen_expert_slots == 10240);
        CHECK(r.vram_saved_bytes > (21ull << 30));
        CHECK(std::strcmp(r.reason, "ar1_target") == 0);
    }

    // 5. 24 GB @ 128K B=8 (8s): partial_cliff_recovery (+>4,000 slots) at 8192!
    {
        auto in = make_q4lite_base(24, 131072, 8, 96);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.auto_enabled && !r.hits_all_resident);
        CHECK(r.chosen_kv_resident == 8192);
        CHECK(r.chosen_expert_slots - r.full_kv_expert_slots > 4000);
        CHECK(std::strcmp(r.reason, "partial_cliff_recovery") == 0);
    }

    // 6. 16 GB @ 128K B=8 (8s): full KV OOMs (0 slots), 8192 rescues OOM with >3,500 slots!
    {
        auto in = make_q4lite_base(16, 131072, 8, 96);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.auto_enabled && !r.hits_all_resident);
        CHECK(r.full_kv_expert_slots == 0);
        CHECK(r.chosen_kv_resident == 8192);
        CHECK(r.chosen_expert_slots > 3500);
        CHECK(std::strcmp(r.reason, "partial_cliff_recovery") == 0);
    }

    // 7. Wide DFlash2 (ntok_per_slot=8) @ 32 GB 128K B=8: respects 16448 minimum floor!
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.ntok_per_slot = 8;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
        CHECK(r.chosen_kv_resident >= 16448);
        CHECK(std::strcmp(r.reason, "ar1_target") == 0);
    }
}

void test_low_ram_and_negative_controls() {
    {
        auto in = make_q4lite_base(32, 131072, 8, 32);
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.auto_enabled && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "host_ram_insufficient") == 0);
    }
    {
        auto in = make_q4lite_base(32, 131072, 8, 128);
        in.host_mem_known = false;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.auto_enabled && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "host_ram_insufficient") == 0);
    }
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.balance_on = false;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.auto_enabled && !r.lifted_explicit && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "off") == 0);
    }
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.asked_kv_resident = 4096;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.lifted_explicit && !r.auto_enabled && r.chosen_kv_resident == 8192);
        CHECK(std::strcmp(r.reason, "explicit_lifted") == 0);
    }
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.asked_kv_resident = 16384;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.lifted_explicit && !r.auto_enabled && r.chosen_kv_resident == 16384);
        CHECK(std::strcmp(r.reason, "explicit_kept") == 0);
    }
    // Solo, Metal, multi-GPU spill-walk, non-serve, and split_same MUST NEVER touch explicit --kv-resident.
    for (int k = 0; k < 5; ++k) {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.asked_kv_resident = 4096;
        if (k == 0) in.batch = 0;
        else if (k == 1) in.is_metal = true;
        else if (k == 2) in.single_gpu = false;   // multi-GPU layer_split spill-walk
        else if (k == 3) in.serve = false;        // non---serve
        else if (k == 4) in.split_same = true;    // same-GPU split
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.lifted_explicit && !r.auto_enabled && r.chosen_kv_resident == 4096);
        CHECK(std::strcmp(r.reason, "ineligible") == 0);
    }

    // Ineligible matrix (auto mode)
    for (int k = 0; k < 9; ++k) {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        if (k == 0) in.is_metal = true;
        else if (k == 1) in.single_gpu = false;
        else if (k == 2) in.serve = false;
        else if (k == 3) in.split_same = true;
        else if (k == 4) in.batch = 1;
        else if (k == 5) in.auto_cache = false;
        else if (k == 6) in.kv_grow_on = true;
        else if (k == 7) { in.vram_elastic = true; in.allow_vram_elastic_balance = false; }
        else if (k == 8) in.max_context = 8192;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(in.max_context, w); });
        CHECK(!r.auto_enabled && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "ineligible") == 0);
    }

    // Overflow & adversarial bounds (saturated uint64 arithmetic, zero UB even at cap == INT64_MAX && ps == 1)
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.host_ram_reserve_bytes = (std::numeric_limits<uint64_t>::max)() - 16ull;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.auto_enabled && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "host_ram_insufficient") == 0);
    }
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.non_session_fixed_vram = (std::numeric_limits<uint64_t>::max)() - 1024ull;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(!r.auto_enabled && r.chosen_kv_resident == 0);
        CHECK(std::strcmp(r.reason, "gain_too_small") == 0);
    }
    CHECK(kve3::min_stream_opt_cells(true, 2, (std::numeric_limits<int64_t>::max)(), 1) ==
          (std::numeric_limits<int64_t>::max)());
    CHECK(kve3::min_stream_opt_cells(false, 1, (std::numeric_limits<int64_t>::max)(), 1) ==
          (std::numeric_limits<int64_t>::max)());
    CHECK(kve3::min_stream_opt_cells(true, 2, (std::numeric_limits<int64_t>::max)(), 4) ==
          (std::numeric_limits<int64_t>::max)());
    CHECK(kve3::host_kv_bytes_per_session(10, (std::numeric_limits<int64_t>::max)(), 4, 1056ull) ==
          (std::numeric_limits<uint64_t>::max)());
}

void test_process_env_gate() {
    const char* env = std::getenv("STRATA_KV_EXPERT_BALANCE");
    const bool expect = (env != nullptr && std::strcmp(env, "1") == 0);
    CHECK(kve3::enabled() == expect);

    // Explicit typed opt-in allows vram_elastic balance without build-time geometry macros.
    {
        auto in = make_q4lite_base(32, 131072, 8, 96);
        in.vram_elastic = true;
        in.allow_vram_elastic_balance = true;
        const auto r = kve3::plan_kv_expert_balance(in, [&](int64_t w) { return mock_q4lite_session_bytes(131072, w); });
        CHECK(r.auto_enabled && r.hits_all_resident);
    }

    // kve3::enabled() honors RuntimeConfig::Lease isolation instead of bypassing to raw getenv.
    using C = strata::program::RuntimeConfig;
    C cfg_on(nullptr, {{"STRATA_KV_EXPERT_BALANCE", "1"}});
    C cfg_off(nullptr, {{"STRATA_KV_EXPERT_BALANCE", "0"}});
    {
        C::Lease lease(cfg_on);
        CHECK(static_cast<bool>(lease));
        CHECK(kve3::enabled());
    }
    {
        C::Lease lease(cfg_off);
        CHECK(static_cast<bool>(lease));
        CHECK(!kve3::enabled());
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_4096_cliff_and_stream_opt_floor();
    test_kv_bytes_calibration();
    test_32gb_24gb_16gb_matrix();
    test_low_ram_and_negative_controls();
    test_process_env_gate();
    std::printf("kve3_auto_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
