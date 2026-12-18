// knapsack_profile_test (include/strata/plan/knapsack_profile.hpp): the shared MoE expert-placement
// knapsack and its first-load cache.  No GPU, no model.
//
//  1. exact optimality: on random small instances the plan equals the exhaustive DP optimum, and the
//     certificate and the capacity limit hold;
//  2. determinism: the same input writes byte-identical profile files (and a refresh rewrites them);
//  3. the cache: hit (read-only), miss, another identity, other budgets, refresh, missing file;
//  4. corruption: a flipped byte, a truncation, a wrong magic and a wrong count are all recomputed;
//  5. capacity overflow: what fits nowhere lands in the overflow tier, the reserve shrinks the tiers,
//     the per-tier minimum is met or reported;
//  6. speed: 50k experts against four tiers + overflow.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "strata/plan/knapsack_profile.hpp"

namespace fs = std::filesystem;
using namespace strata::plan;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// xorshift64: the same instances on every run and every compiler.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t below(uint32_t n) { return (uint32_t) (next() % n); }
};

static fs::path tmp_dir(const char* name) {
    std::error_code ec;
    fs::path base = fs::temp_directory_path(ec);
    if (ec) base = ".";
    const fs::path p = base / (std::string("strata_knapsack_test_") + name);
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p;
}

static std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void write_bytes(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}

static void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void clear_env(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

// The exhaustive optimum of the same objective (small instances only): every expert on every
// tier that still has room, or the overflow.  The value of a tier is the saved latency against
// the plan's slowest bandwidth, exactly as the planner computes it.
static double brute_force(const std::vector<ExpertEntry>& es, uint32_t T, const std::vector<double>& bw,
                          double base, size_t k, std::vector<uint64_t>& left, std::vector<uint32_t>& at) {
    if (k == es.size()) {
        double v = 0.0;
        for (size_t i = 0; i < es.size(); ++i)
            v += es[i].hotness * (double) es[i].bytes * (1.0 / base - 1.0 / bw[at[i]]);
        return v;
    }
    double best = -1.0;
    for (uint32_t t = 0; t <= T; ++t) {
        if (t < T) {
            if (left[t] < es[k].bytes) continue;
            left[t] -= es[k].bytes;
        }
        at[k] = t;
        best = std::max(best, brute_force(es, T, bw, base, k + 1, left, at));
        if (t < T) left[t] += es[k].bytes;
    }
    return best;
}

static std::vector<ExpertEntry> random_entries(Rng& rng, uint32_t n) {
    std::vector<ExpertEntry> es(n);
    for (uint32_t i = 0; i < n; ++i) {
        es[i].id = i;
        es[i].bytes = (1 + rng.below(8)) * 1024ull * 1024ull;
        es[i].layer = (int32_t) (i / 8);
        es[i].hotness = (double) (rng.below(100) + 1);
    }
    return es;
}

static std::vector<TierSpec> make_tiers() {
    std::vector<TierSpec> ts(3);
    ts[0] = {TierKind::Gpu, 8ull << 30, 900.0, 0, "", 0};
    ts[1] = {TierKind::Ram, 32ull << 30, 60.0, -1, "", 0};
    ts[2] = {TierKind::Nvme, 256ull << 30, 7.0, -1, "nvme-cache", 0};
    return ts;
}

int main() {
    std::vector<fs::path> cleanup;

    // ---- 1. exact optimality against the exhaustive DP ------------------------
    {
        Rng rng(0x5EED1234);
        int bad_exact = 0, bad_cert = 0, bad_cap = 0, bad_cover = 0;
        for (int trial = 0; trial < 60; ++trial) {
            const uint32_t n = 4 + rng.below(6);
            const uint32_t T = 1 + rng.below(3);
            std::vector<ExpertEntry> es(n);
            for (uint32_t i = 0; i < n; ++i) {
                es[i].id = i * 3 + 1;
                es[i].bytes = 1 + rng.below(12);
                es[i].layer = (int32_t) (i / 3);
                es[i].hotness = (double) rng.below(8);
            }
            std::vector<TierSpec> ts(T);
            for (uint32_t t = 0; t < T; ++t) {
                ts[t].kind = t == 0 ? TierKind::Gpu : (t == 1 ? TierKind::Ram : TierKind::Nvme);
                ts[t].capacity_bytes = 10 + rng.below(25);
                ts[t].bandwidth_gbps = (double) (1u << rng.below(3));  // 1, 2 or 4
                ts[t].device = t == 0 ? 0 : -1;
                if (ts[t].kind == TierKind::Nvme) ts[t].path = "nvme";
            }
            PlanOptions o;
            o.overflow_bandwidth_gbps = 0.5;
            const Placement p = plan(es, ts, o);

            std::vector<double> bw(T + 1);
            std::vector<uint64_t> left(T);
            for (uint32_t t = 0; t < T; ++t) {
                bw[t] = ts[t].bandwidth_gbps;
                left[t] = ts[t].capacity_bytes;
            }
            bw[T] = o.overflow_bandwidth_gbps;
            double base = bw[0];
            for (double b : bw) base = std::min(base, b);
            std::vector<uint32_t> at(n, 0);
            const double oracle = brute_force(es, T, bw, base, 0, left, at);

            if (std::fabs(p.value - oracle) > 1e-9) ++bad_exact;
            if (!p.optimal) ++bad_cert;
            for (uint32_t t = 0; t < T; ++t)
                if (p.tier_bytes[t] > ts[t].capacity_bytes) ++bad_cap;
            uint64_t placed = 0, wanted = 0;
            for (uint64_t b : p.tier_bytes) placed += b;
            for (const ExpertEntry& e : es) wanted += e.bytes;
            if (placed != wanted || p.experts.size() != es.size()) ++bad_cover;
        }
        check(bad_exact == 0, "60 random instances: the plan is the exhaustive DP optimum");
        check(bad_cert == 0, "60 random instances: the exact certificate is reported");
        check(bad_cap == 0, "60 random instances: no tier holds more than its capacity");
        check(bad_cover == 0, "60 random instances: every expert is placed exactly once");
    }

    // ---- 2. determinism: identical bytes --------------------------------------
    {
        Rng rng(0xD37E4D17);
        const std::vector<ExpertEntry> es = random_entries(rng, 2000);
        const std::vector<TierSpec> ts = make_tiers();
        PlanOptions o;
        o.overflow_bandwidth_gbps = 0.5;
        const fs::path a = tmp_dir("det_a"), b = tmp_dir("det_b");
        cleanup.push_back(a);
        cleanup.push_back(b);
        const CacheLoad la = load_or_plan(a.string(), "model-x", ts, es, o);
        const CacheLoad lb = load_or_plan(b.string(), "model-x", ts, es, o);
        check(!la.from_cache && la.saved, "a first load plans and saves");
        check(read_bytes(a / kKnapsackProfileFile) == read_bytes(b / kKnapsackProfileFile),
              "the same input writes identical profile bytes");
        set_env(kKnapsackRefreshEnv, "1");
        const CacheLoad lc = load_or_plan(a.string(), "model-x", ts, es, o);
        clear_env(kKnapsackRefreshEnv);
        check(lc.refreshed && !lc.from_cache && lc.saved, "STRATA_KNAPSACK_REFRESH=1 replans");
        check(read_bytes(a / kKnapsackProfileFile) == read_bytes(b / kKnapsackProfileFile),
              "a refresh rewrites the same bytes");
    }

    // ---- 3. the cache: hit (read-only), miss, other keys ----------------------
    {
        Rng rng(0xCAFE0F1u);
        const std::vector<ExpertEntry> es = random_entries(rng, 300);
        const std::vector<TierSpec> ts = make_tiers();
        PlanOptions o;
        o.overflow_bandwidth_gbps = 0.5;
        const fs::path d = tmp_dir("cache");
        cleanup.push_back(d);

        const CacheLoad first = load_or_plan(d.string(), "model-x", ts, es, o);
        check(!first.from_cache && first.saved, "the first load plans and saves");
        const fs::path file = d / kKnapsackProfileFile;
        const std::vector<uint8_t> bytes0 = read_bytes(file);
        const fs::file_time_type time0 = fs::last_write_time(file);

        const CacheLoad second = load_or_plan(d.string(), "model-x", ts, es, o);
        check(second.from_cache && !second.saved, "the second load reads the cache");
        check(read_bytes(file) == bytes0 && fs::last_write_time(file) == time0,
              "a cache hit does not rewrite the file");
        {
            // a hit must not need write access: the file is write-protected for this load
            std::error_code ec;
            fs::permissions(file, fs::perms::owner_read, fs::perm_options::replace, ec);
            const CacheLoad ro = load_or_plan(d.string(), "model-x", ts, es, o);
            fs::permissions(file, fs::perms::owner_read | fs::perms::owner_write,
                            fs::perm_options::replace, ec);
            check(ro.from_cache && !ro.saved, "a read-only profile is read, not written");
        }
        const Placement fresh = plan(es, ts, o);
        bool same = second.placement.experts.size() == fresh.experts.size();
        for (size_t i = 0; same && i < fresh.experts.size(); ++i)
            same = second.placement.experts[i].tier == fresh.experts[i].tier &&
                   second.placement.experts[i].id == fresh.experts[i].id;
        check(same && second.placement.value == fresh.value, "the cached plan equals a fresh plan");

        const CacheLoad other = load_or_plan(d.string(), "model-y", ts, es, o);
        check(!other.from_cache && other.saved, "a different model identity replans");
        std::vector<TierSpec> ts2 = ts;
        ts2[0].capacity_bytes += 1;
        check(!load_or_plan(d.string(), "model-x", ts2, es, o).from_cache, "different budgets replan");

        fs::remove(file);
        const CacheLoad missing = load_or_plan(d.string(), "model-x", ts, es, o);
        check(!missing.from_cache && missing.saved, "a missing file is replanned and saved");
    }

    // ---- 4. corruption: every damaged file is recomputed ----------------------
    {
        Rng rng(0xC0FFEE11u);
        const std::vector<ExpertEntry> es = random_entries(rng, 120);
        const std::vector<TierSpec> ts = make_tiers();
        PlanOptions o;
        o.overflow_bandwidth_gbps = 0.5;
        const fs::path d = tmp_dir("corrupt");
        cleanup.push_back(d);
        const fs::path file = d / kKnapsackProfileFile;
        (void) load_or_plan(d.string(), "model-x", ts, es, o);

        auto damaged = [&](const char* what) {
            const CacheLoad l = load_or_plan(d.string(), "model-x", ts, es, o);
            check(!l.from_cache && l.saved, what);
            check(load_or_plan(d.string(), "model-x", ts, es, o).from_cache, "  the rewritten file is valid again");
        };
        {
            std::vector<uint8_t> b = read_bytes(file);
            b[b.size() - 3] = (uint8_t) (b[b.size() - 3] ^ 0xFF);   // a payload byte
            write_bytes(file, b);
        }
        damaged("a flipped payload byte is recomputed");
        {
            std::vector<uint8_t> b = read_bytes(file);
            b.resize(10);
            write_bytes(file, b);
        }
        damaged("a truncated file is recomputed");
        {
            std::vector<uint8_t> b = read_bytes(file);
            b[0] = 'X';
            write_bytes(file, b);
        }
        damaged("a wrong magic is recomputed");
        {
            std::vector<uint8_t> b = read_bytes(file);
            b[36] = (uint8_t) (b[36] ^ 0x01);   // n_entries
            write_bytes(file, b);
        }
        damaged("a wrong entry count is recomputed");
    }

    // ---- 5. capacity overflow, the reserve, the minimum ----------------------
    {
        std::vector<ExpertEntry> es(10);
        for (uint32_t i = 0; i < 10; ++i) {
            es[i].id = i;
            es[i].bytes = 40;
            es[i].layer = 0;
            es[i].hotness = 1.0;
        }
        std::vector<TierSpec> ts(2);
        ts[0] = {TierKind::Gpu, 100, 8.0, 0, "", 0};
        ts[1] = {TierKind::Ram, 50, 2.0, -1, "", 0};
        PlanOptions o;
        o.overflow_bandwidth_gbps = 1.0;
        const Placement p = plan(es, ts, o);
        check(p.tier_bytes[0] <= 100 && p.tier_bytes[1] <= 50, "the tiers respect their capacities");
        check(p.tier_bytes[2] == 280 && p.tier_count[2] == 7,
              "the experts that fit nowhere land in the overflow tier (7 x 40 B)");
        bool ov_ok = true, ids_ok = p.experts.size() == es.size();
        for (size_t i = 0; i < p.experts.size(); ++i) {
            if (p.experts[i].tier == 2 && p.experts[i].device != -1) ov_ok = false;
            if (p.experts[i].id != es[i].id) ids_ok = false;
        }
        check(ov_ok, "the overflow tier names no device");
        check(ids_ok, "the table is in the entries' input order");

        PlanOptions r = o;
        r.reserve_bytes = 25;
        const Placement q = plan(es, ts, r);
        check(q.tier_bytes[0] <= 75 && q.tier_bytes[1] <= 25, "the reserve is taken off every tier");

        std::vector<TierSpec> ts2(2);
        ts2[0] = {TierKind::Gpu, 1000, 8.0, 0, "", 0};
        ts2[1] = {TierKind::Ram, 100, 2.0, -1, "", 60};
        std::vector<ExpertEntry> es2(5);
        for (uint32_t i = 0; i < 5; ++i) {
            es2[i].id = i;
            es2[i].bytes = 30;
            es2[i].layer = 0;
            es2[i].hotness = 5.0 - (double) i;
        }
        const Placement m = plan(es2, ts2, o);
        check(m.minimums_met && m.tier_bytes[1] >= 60, "the per-tier minimum is met");
        std::vector<TierSpec> ts3(2);
        ts3[0] = {TierKind::Gpu, 1000, 8.0, 0, "", 0};
        ts3[1] = {TierKind::Ram, 50, 2.0, -1, "", 40};
        check(!plan(es2, ts3, o).minimums_met, "an unreachable minimum is reported, not hidden");
    }

    // ---- 6. 50k experts: speed and invariants --------------------------------
    {
        Rng big(0xB16B00B5);
        const uint32_t n = 50000;
        std::vector<ExpertEntry> es(n);
        uint64_t wanted = 0;
        for (uint32_t i = 0; i < n; ++i) {
            es[i].id = i;
            es[i].bytes = (uint64_t) (1 + big.below(40)) << 20;   // 1..40 MiB
            es[i].layer = (int32_t) (i / 512);
            es[i].hotness = (double) (big.below(1000) + 1);
            wanted += es[i].bytes;
        }
        std::vector<TierSpec> ts(4);
        ts[0] = {TierKind::Gpu, 16ull << 30, 900.0, 0, "", 0};
        ts[1] = {TierKind::Gpu, 24ull << 30, 760.0, 1, "", 0};
        ts[2] = {TierKind::Ram, 64ull << 30, 60.0, -1, "", 0};
        ts[3] = {TierKind::Nvme, 1ull << 40, 7.0, -1, "H:/models/cache", 0};
        PlanOptions o;
        o.overflow_bandwidth_gbps = 2.0;
        const auto t0 = std::chrono::steady_clock::now();
        const Placement p = plan(es, ts, o);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  50k experts, 4 tiers + overflow: %.1f ms, value %.1f, bound %.1f\n", ms, p.value,
                    p.upper_bound);
        bool fits = p.tier_bytes[0] <= (16ull << 30) && p.tier_bytes[1] <= (24ull << 30) &&
                    p.tier_bytes[2] <= (64ull << 30) && p.tier_bytes[3] <= (1ull << 40);
        check(fits && p.experts.size() == n, "50k experts: every tier respects its capacity");
        uint64_t placed = 0;
        for (uint64_t b : p.tier_bytes) placed += b;
        check(placed == wanted, "50k experts: every byte is placed");
        check(ms < 10000.0, "50k experts: planned in under 10 s");
    }

    for (const fs::path& d : cleanup) {
        std::error_code ec;
        fs::remove_all(d, ec);
    }
    std::printf("knapsack_profile_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
