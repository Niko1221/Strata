// test_d4q4_nvme_cache.cpp - Real NVMe SSD + Allocation-Free CLOCK Cache + D4Q4 Adapter Benchmark
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "d4q4_nvme_cache.hpp"

int main(int argc, char** argv) {
    const std::string shard3 = (argc > 1)
        ? argv[1]
        : R"(H:\Strata\models\deepseek-v4.1-flash-1214-iq2_xxs\DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00003-of-00007.gguf)";
    const std::string d4q4 = (argc > 2)
        ? argv[2]
        : R"(H:\Strata\tools\ds4_to_qwen4_engram\out_real\ds4_to_qwen4_ple_distill.d4q4)";

    const auto adapter = strata::d4q4::D4Q4AdapterV2::load(d4q4);
    auto scratch = adapter.make_scratch();

    // Generate Zipf-like realistic n-gram row trace (256 tokens, 24 heads/token = 6,144 lookups/layer)
    constexpr int kTokens = 256;
    std::vector<std::int64_t> trace_l1(kTokens * 24);
    std::vector<std::int64_t> trace_l14(kTokens * 24);
    std::mt19937_64 rng(42);
    for (int t = 0; t < kTokens; ++t) {
        for (int c = 0; c < 24; ++c) {
            // 70% hot working set (~12k rows), 30% cold tail across 384M rows
            const bool is_hot = (rng() % 100) < 70;
            const std::int64_t r1 = is_hot
                ? static_cast<std::int64_t>((rng() % 12000ULL) * 17ULL + c)
                : static_cast<std::int64_t>(rng() % 384000000ULL);
            const std::int64_t r14 = is_hot
                ? static_cast<std::int64_t>((rng() % 12000ULL) * 19ULL + c)
                : static_cast<std::int64_t>(rng() % 384000000ULL);
            trace_l1[t * 24 + c] = r1;
            trace_l14[t * 24 + c] = r14;
        }
    }

    std::vector<float> e1(static_cast<std::size_t>(adapter.d_src), 0.0f);
    std::vector<float> e14(static_cast<std::size_t>(adapter.d_src), 0.0f);
    std::vector<float> out(static_cast<std::size_t>(adapter.d_out), 0.0f);

    auto run_bench = [&](const char* label, bool use_l1, std::size_t cache_mib) {
        const std::size_t per_layer_rows = (cache_mib * 1024ULL * 1024ULL) /
                                           (strata::d4q4::kDs4RowBytesQ8 * (use_l1 ? 2ULL : 1ULL));
        strata::d4q4::NvmeQ8RowCache c14, c1;
        if (!c14.init(shard3, strata::d4q4::kDs4L14ByteOffset, per_layer_rows)) {
            std::fprintf(stderr, "Failed to open shard3: %s\n", shard3.c_str());
            return false;
        }
        if (use_l1 && !c1.init(shard3, strata::d4q4::kDs4L1ByteOffset, per_layer_rows)) {
            std::fprintf(stderr, "Failed to open shard3 for L1\n");
            return false;
        }

        for (int pass = 0; pass < 2; ++pass) {
            c14.reset_stats();
            if (use_l1) c1.reset_stats();
            double sum_l2 = 0.0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < kTokens; ++t) {
                if (!c14.fetch_token(&trace_l14[t * 24], e14.data())) return false;
                if (use_l1) {
                    if (!c1.fetch_token(&trace_l1[t * 24], e1.data())) return false;
                } else {
                    std::fill(e1.begin(), e1.end(), 0.0f);
                }
                adapter.forward(e1, e14, out, scratch);
                double sq = 0.0;
                for (float v : out) sq += static_cast<double>(v) * static_cast<double>(v);
                sum_l2 += std::sqrt(sq);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const std::uint64_t lk = c14.stats().lookups + (use_l1 ? c1.stats().lookups : 0);
            const std::uint64_t ht = c14.stats().hits + (use_l1 ? c1.stats().hits : 0);
            const std::uint64_t rd = c14.stats().nvme_reads + (use_l1 ? c1.stats().nvme_reads : 0);
            const double hit_pct = 100.0 * static_cast<double>(ht) / static_cast<double>(lk ? lk : 1);
            std::printf("%-16s cache=%3zuMiB %-4s | %6.3f ms/tok | hit=%5.1f%% | nvme_reads=%6llu | mean_l2=%.3f\n",
                        label, cache_mib, pass == 0 ? "COLD" : "WARM",
                        ms / kTokens, hit_pct, static_cast<unsigned long long>(rd), sum_l2 / kTokens);
            std::fflush(stdout);
        }
        return true;
    };

    if (!run_bench("L14_ONLY", false, 0)) return 2;
    if (!run_bench("L14_ONLY", false, 64)) return 2;
    if (!run_bench("BOTH_L1_L14", true, 64)) return 2;
    std::printf("CPP20_NVME_CACHE_OK\n");
    return 0;
}
