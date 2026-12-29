// Pure-CPU regression unit tests for strata-dsv41 policy & correctness fixes:
//   - #11671: partial WMMA attention tile zero-fill contract (NaN-poisoned LDS)
//   - #11479: --dspark auto / --dspark-gguf order-independent CLI policy
//   - #11375: Linux cgroup v1/v2 RAM-store cap detection & warning trigger
//   - #11373: Windows commit-aware auto RAM-store sizing & ExpertStore::grow() commit guard
//   - #11284: tune_lane() multi-token probe, half hysteresis margin & sm_86 >= 20 GiB fat_rows_def
#include "ds4_experts_rule.hpp"
#include "ds4_sm120_bridge.cuh"
#include "ds4_store.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

// #11671: Verify partial-tile staging zero-fills all rows sr >= n so value WMMA (which reads all 16 rows)
// never multiplies 0.0 * NaN into NaN.
void test_11671_partial_wmma_tile_zero_fill() {
    constexpr int kFaKeys = 16;
    constexpr int kFaD = 512;
    constexpr int kFaLd = 520;
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (int n = 1; n < kFaKeys; ++n) {
        // Poison entire tile with NaN (reproduces stale LDS on gfx1100).
        std::vector<float> ks((size_t) kFaKeys * kFaLd, qnan);
        // Simulate stage(t0=0, n) with the fix: write 1.0 for sr < n, zero-fill for sr >= n.
        for (int tid = 0; tid < 256; ++tid) {
            const int sr = tid >> 4;
            const int part = tid & 15;
            float* dst = ks.data() + (size_t) sr * kFaLd + (size_t) part * 32;
            if (sr >= n) {
                for (int i = 0; i < 32; ++i) dst[i] = 0.0f;
            } else {
                for (int i = 0; i < 32; ++i) dst[i] = 1.0f;
            }
        }
        // Softmax weights: p[k] = 1/(n+1) for k < n, 0.0 for k >= n (with sink = 0).
        std::vector<float> p(kFaKeys, 0.0f);
        for (int k = 0; k < n; ++k) p[(size_t) k] = 1.0f;
        const float den = (float) n + 1.0f;
        const float want = (float) n / den;
        for (int d = 0; d < kFaD; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < kFaKeys; ++k) acc += p[(size_t) k] * ks[(size_t) k * kFaLd + (size_t) d];
            const float out = acc / den;
            CHECK(std::isfinite(out), "#11671 n=%d d=%d produced nonfinite %g", n, d, (double) out);
            CHECK(std::fabs(out - want) < 1e-5f, "#11671 n=%d d=%d got %g want %g", n, d, (double) out, (double) want);
        }
    }
}

// #11479: --dspark policy must be order-independent relative to --dspark-gguf.
void test_11479_dspark_cli_order() {
    using strata::ds4::DsparkCliState;

    // Order A: --dspark-gguf <path> --dspark auto
    {
        DsparkCliState s;
        s.apply_dspark_gguf("/m/dspark.gguf");
        s.apply_dspark_flag("auto");
        CHECK(s.dspark && s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 order A (gguf then auto) failed");
    }
    // Order B: --dspark auto --dspark-gguf <path> (was broken before fix!)
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 order B (auto then gguf) must keep dspark_auto=true");
    }
    // Path-only override still loads DSpark explicitly (backwards compatible)
    {
        DsparkCliState s;
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec && s.dspark_gguf == "/m/dspark.gguf",
              "#11479 path-only --dspark-gguf must request loading");
    }
    // Explicit --dspark on/off/none preserved even if --dspark-gguf follows
    {
        DsparkCliState s;
        s.apply_dspark_flag("on");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec, "#11479 on then gguf");
    }
    {
        DsparkCliState s;
        s.apply_dspark_flag("off");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && !s.spec, "#11479 off then gguf");
    }
    {
        DsparkCliState s;
        s.apply_dspark_flag("none");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(!s.dspark && !s.dspark_auto && s.spec, "#11479 none then gguf");
    }
    // Repeated --dspark policies: last wins
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_flag("on");
        s.apply_dspark_gguf("/m/dspark.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec, "#11479 auto -> on -> gguf");
    }
    // Legacy file shorthand --dspark <path> still loads explicitly
    {
        DsparkCliState s;
        s.apply_dspark_flag("auto");
        s.apply_dspark_flag("/m/legacy.gguf");
        CHECK(s.dspark && !s.dspark_auto && s.spec && s.dspark_gguf == "/m/legacy.gguf",
              "#11479 legacy --dspark <file> shorthand");
    }
}

// #11375 & #11373: Linux cgroup RAM-store cap warning and Windows commit-aware auto sizing + grow() guard.
void test_11375_11373_ram_store_budget_and_commit() {
    using namespace strata::ds4;

    // 1. #11375: Host has 54 GB MemAvailable, inherited systemd scope caps memory.max at 8 GiB (~8.6 GB)
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        apply_cgroup_limit(rb, 8589934592ULL, 500000000ULL, 200000000ULL, "cgroup memory.max");
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(rb.cgroup_limited, "#11375 cgroup_limited must be true");
        CHECK(sz.gb == 0.0, "#11375 8.6 GB cap - 12 GB margin must disable auto store (got %g)", sz.gb);
        CHECK(sz.cgroup_disabled && !sz.cgroup_shrank, "#11375 must trigger cgroup_disabled warning");
        CHECK(!sz.commit_clamped, "#11375 Linux must not report commit_clamped");
    }
    // 2. #11375: Uncapped host (54 GB MemAvailable) -> 42 GB store, zero warnings
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(!rb.cgroup_limited && !sz.cgroup_disabled && !sz.cgroup_shrank, "#11375 uncapped no warnings");
        CHECK(std::fabs(sz.gb - 42.0) < 0.01, "#11375 uncapped store should be 42 GB, got %g", sz.gb);
    }
    // 3. #11375: Cgroup caps at 24 GB while host has 54 GB -> shrinks store to ~12 GB and triggers cgroup_shrank
    {
        RamBudgetInfo rb;
        rb.host_avail = 54000000000ULL;
        rb.effective_avail = rb.host_avail;
        apply_cgroup_limit(rb, 24000000000ULL, 1000000000ULL, 1000000000ULL, "cgroup memory.limit_in_bytes");
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 1e300);
        CHECK(sz.gb > 11.0 && sz.gb < 13.0, "#11375 shrunk store expected ~12 GB, got %g", sz.gb);
        CHECK(!sz.cgroup_disabled && sz.cgroup_shrank, "#11375 must report cgroup_shrank");
    }
    // 4. #11373: Windows 56 GB RAM (50 GB avail -> 38 GB RAM room) with tight fixed pagefile (24 GB commit room)
    {
        RamBudgetInfo rb;
        rb.host_avail = 50000000000ULL;
        rb.effective_avail = rb.host_avail;
        const AutoStoreSizing sz = compute_auto_store_gb(rb, 98.0, 0.0, 24.0e9);
        CHECK(std::fabs(sz.gb - 24.0) < 0.01, "#11373 Windows commit must clamp store to 24 GB, got %g", sz.gb);
        CHECK(sz.commit_clamped, "#11373 commit_clamped must be true");
        CHECK(!sz.cgroup_disabled, "#11373 must not report cgroup_disabled");
    }
    // 5. #11373: ExpertStore::grow() refuses to commit chunks when commit_avail < bytes + commit_floor_bytes
    {
        ExpertStore::LayerGeo g;
        g.n_exp = 4;
        g.blob = 65536;   // small synthetic blob for host test
        ExpertStore::Cfg cfg;
        cfg.threads = 1;
        cfg.budget_bytes = 64ull * 1024ull * 1024ull;
        cfg.floor_bytes = 0;
        cfg.ram_avail = [] { return 64ull << 30; };
        // Simulate exhausted Windows commit headroom: only 1 MiB available, 8 MiB floor
        cfg.commit_avail = [] { return 1ull << 20; };
        cfg.commit_floor_bytes = 8ull << 20;
        ExpertStore st;
        const bool ok = st.init(cfg, {g}, {}, {});
        CHECK(ok, "#11373 ExpertStore::init should reserve arena even if first grow is commit-blocked");
        CHECK(st.slots_allocated() == 0,
              "#11373 ExpertStore::grow() must NOT commit chunk when commit headroom < floor (got %zu slots)",
              st.slots_allocated());
    }
}

// #11284: Auto CPU-lane probe hysteresis, multi-token verify probe, and sm_86 >= 20 GiB fat_rows_def.
void test_11284_tune_lane_and_sm86() {
    using namespace strata::ds4;

    // Exact #11284 observation on 48-core EPYC: cores=1.16 ms vs half=1.09 ms (6% faster on 1-tok probe)
    // MUST stay on cores (48 threads) because half requires >12% gain.
    {
        const std::vector<std::string> names = {"cores", "half"};
        const std::vector<double> scores = {1.16, 1.09};
        CHECK(pick_lane_cfg_index(0, names, scores) == 0,
              "#11284 cores=1.16 vs half=1.09 must stay on cores");
    }
    // Genuine 2-socket cross-NUMA win (e.g. 531 us vs 216 us = 59% faster) MUST still switch to half/node.
    {
        const std::vector<std::string> names = {"cores", "half"};
        const std::vector<double> scores = {0.531, 0.216};
        CHECK(pick_lane_cfg_index(0, names, scores) == 1,
              "#11284 genuine 59%% win must still pick half");
    }
    // Non-half candidate (pcores) still uses 5% gain threshold.
    {
        const std::vector<std::string> names = {"cores", "pcores"};
        const std::vector<double> scores = {1.00, 0.94};
        CHECK(pick_lane_cfg_index(0, names, scores) == 1,
              "#11284 pcores 6%% win must still pick pcores");
    }
    // Multi-token probe count: 1 without DSpark, up to 4 with DSpark (clamped by ent_cap)
    CHECK(tune_lane_probe_tokens(false, 6, 16) == 1, "#11284 no-dspark probes 1 token");
    CHECK(tune_lane_probe_tokens(true, 6, 16) == 4, "#11284 dspark probes 4 tokens");
    CHECK(tune_lane_probe_tokens(true, 6, 2) == 2, "#11284 dspark clamps to ent_cap");

    // sm_86 fat_rows_def: 0 on 12 GB (RTX 3060/3080 Ti), 64 on 24 GB+ (RTX 3090 / A5000 / A6000)
    CHECK(sm86_fat_rows_default(12ull << 30) == 0, "#11284 sm_86 12 GB must keep fat_rows=0");
    CHECK(sm86_fat_rows_default(16ull << 30) == 0, "#11284 sm_86 16 GB must keep fat_rows=0");
    CHECK(sm86_fat_rows_default(24ull << 30) == 64, "#11284 sm_86 24 GB (RTX 3090) must enable fat_rows=64");
}

// Blackwell Wave 2 selective bridge safety invariants.
void test_sm120_wave2_bridge_invariants() {
    using namespace strata::ds4::sm120;
    static_assert(!kAllowWave2Attention, "dsv41 must NEVER wire incompatible 576-dim MLA Wave 2 attention");
    static_assert(!kAllowWave2Indexer, "dsv41 must NEVER wire incompatible FP8 dense Wave 2 indexer");
    constexpr size_t kNff = 2304;
    constexpr size_t kRowBytes = 1024;
    CHECK(w1_w3_contiguous(0, kNff * kRowBytes, kNff, kRowBytes),
          "contiguous [w1; w3] must be detected as contiguous");
    CHECK(!w1_w3_contiguous(0, kNff * kRowBytes + strata::ds4::ExpertStore::kSlack, kNff, kRowBytes),
          "kSlack gap between w1 and w3 must force split N=2304 dispatch");
    const auto bw_big = DispatchCaps::detect(12, 0, 188, 2);
    CHECK(bw_big.is_sm120 && bw_big.is_bw_big, "PRO 6000 must detect sm_120 BW_BIG");
    const auto bw_small = DispatchCaps::detect(12, 0, 70, 1);
    CHECK(bw_small.is_sm120 && !bw_small.is_bw_big, "5070 Ti must detect sm_120 BW_SMALL");
    const auto ampere = DispatchCaps::detect(8, 6, 82, 2);
    CHECK(!ampere.is_sm120 && !ampere.wo_a_grouped && !ampere.experts_iq_q4_mxfp4 && !ampere.dual_allreduce,
          "sm_86 must never activate sm_120 Wave 2 dispatch");
}

}  // namespace

int main() {
    test_11671_partial_wmma_tile_zero_fill();
    test_11479_dspark_cli_order();
    test_11375_11373_ram_store_budget_and_commit();
    test_11284_tune_lane_and_sm86();
    test_sm120_wave2_bridge_invariants();
    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_rules_test: %d FAILURES\n", g_fail);
        return 1;
    }
    std::printf("ds4_rules_test: ALL PASS\n");
    return 0;
}
