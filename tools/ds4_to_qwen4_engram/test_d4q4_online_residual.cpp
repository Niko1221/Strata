#include "d4q4_online_residual.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <vector>

using namespace strata::d4q4;

static int argmax(const std::vector<float>& v) {
    int best = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int>(i);
    }
    return best;
}

int main() {
    constexpr size_t V = 4096;
    std::vector<float> base_logits(V, 0.0f);
    // Base model strongly prefers token 10 ("default")
    base_logits[10] = 4.0f;
    base_logits[42] = 0.2f;  // fact A: "green"
    base_logits[99] = 0.1f;  // fact B: "red" (contradicts fact A!)

    OnlineResidualMemory mem(/*min_order=*/2, /*max_order=*/5, /*min_ebbinghaus=*/0.25f);

    // 1. Online update benchmark: 64 facts with exact Residual L1 KKT
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 64; ++i) {
        std::vector<int32_t> suffix = {1000 + i, 2000 + i, 3000 + i};
        ContradictionEvent ev{};
        bool conflict = mem.upsert_fact(suffix, base_logits, /*target=*/42, /*prov=*/100 + i, 0.05f, true, &ev);
        if (conflict) {
            std::cerr << "FAIL: unexpected conflict on initial insert\n";
            return 1;
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double update64_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Verify 100% exact recall on all 64 facts
    int exact_hits = 0;
    for (int i = 0; i < 64; ++i) {
        std::vector<int32_t> ctx = {777, 1000 + i, 2000 + i, 3000 + i};
        auto logits = base_logits;
        bool fired = mem.apply_longest_suffix(ctx, logits, 1.0f, 0.5f);
        if (fired && argmax(logits) == 42) ++exact_hits;
    }
    if (exact_hits != 64) {
        std::cerr << "FAIL: exact_hits=" << exact_hits << "/64\n";
        return 1;
    }

    // 2. Contradiction detection + Quarantine + Hakua-Memory LLM-Judge Verdict (ACCEPT_NEW)
    std::vector<int32_t> target_suffix = {1000, 2000, 3000};
    ContradictionEvent ce{};
    bool detected = mem.upsert_fact(target_suffix, base_logits, /*new_target=*/99, /*prov=*/9001, 0.05f, true, &ce);
    if (!detected || ce.old_token != 42 || ce.new_token != 99) {
        std::cerr << "FAIL: contradiction not detected properly\n";
        return 1;
    }

    // While CONTRADICTED (awaiting LLM-Judge), suffix MUST NOT fire (prevents false-belief emission!)
    {
        auto logits = base_logits;
        bool fired = mem.apply_longest_suffix(target_suffix, logits);
        if (fired || argmax(logits) != 10) {
            std::cerr << "FAIL: contradicted entry fired before judge verdict\n";
            return 1;
        }
    }

    // Judge decides ACCEPT_NEW (supersedes false belief 42 -> 99)
    SuffixKey k{OnlineResidualMemory::hash_suffix(target_suffix), 3};
    mem.apply_judge_verdict(k, JudgeVerdict::ACCEPT_NEW, 0.95f);
    {
        auto logits = base_logits;
        bool fired = mem.apply_longest_suffix(target_suffix, logits);
        if (!fired || argmax(logits) != 99) {
            std::cerr << "FAIL: post-judge ACCEPT_NEW did not activate token 99\n";
            return 1;
        }
    }

    // 3. Ebbinghaus forgetting test (decay below threshold -> auto-quarantine)
    size_t q_cnt = mem.decay_ebbinghaus(0.20f);
    if (q_cnt != 64) {
        std::cerr << "FAIL: expected 64 quarantined after Ebbinghaus decay, got " << q_cnt << "\n";
        return 1;
    }
    {
        auto logits = base_logits;
        bool fired = mem.apply_longest_suffix(target_suffix, logits);
        if (fired) {
            std::cerr << "FAIL: quarantined entry still fired\n";
            return 1;
        }
    }

    // 4. Lookup latency benchmark (100,000 queries)
    // Re-insert 1 active entry and time lookup
    mem.upsert_fact(target_suffix, base_logits, 99, 9002, 0.05f, true, nullptr);
    auto logits_bench = base_logits;
    auto l0 = std::chrono::high_resolution_clock::now();
    int hit_cnt = 0;
    for (int i = 0; i < 100000; ++i) {
        logits_bench[99] = 0.1f;
        if (mem.apply_longest_suffix(target_suffix, logits_bench)) ++hit_cnt;
    }
    auto l1 = std::chrono::high_resolution_clock::now();
    const double lookup_ns = std::chrono::duration<double, std::nano>(l1 - l0).count() / 100000.0;

    std::printf("CPP20_ONLINE_RESIDUAL_OK\n");
    std::printf("update_64_facts_ms=%.3f\n", update64_ms);
    std::printf("exact_recall=%d/64\n", exact_hits);
    std::printf("contradiction_jsonl=%s\n", ce.to_hakua_jsonl().c_str());
    std::printf("ebbinghaus_quarantined=%zu\n", q_cnt);
    std::printf("lookup_avg_ns=%.1f (hits=%d)\n", lookup_ns, hit_cnt);
    return 0;
}
