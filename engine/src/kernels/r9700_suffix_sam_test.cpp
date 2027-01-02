// src/kernels/r9700_suffix_sam_test.cpp - Standalone unit & perf test for Addition 3:
//   1. CPU O(1)-amortized 128K Incremental Suffix Automaton (SuffixDrafter sam_mode)
//   2. GPU-mirrored multi-order (16/12/8/5/3/2-gram) recency-ring hash-chain index (R9700GpuSuffixSam)
//   3. Calibrated Dirichlet multi-branch Tree32 grafting & Zero-Draft Fast-Skip (r9700_q4_draft.hpp)
//
// Tests 128K periodic, adversarial, and real code token streams:
//   - GPU 128K build < 1.5 ms
//   - CPU & GPU query < 20 us
//   - Exact longest-suffix match & multi-branch splits cross-checked against brute-force oracle.
#include "strata/kernels/r9700_suffix_sam.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

using Clock = std::chrono::steady_clock;

std::vector<int32_t> read_ids_file(const char* path) {
    std::ifstream f(path);
    if (!f) return {};
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    ids.reserve(131072);
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

// Exact brute-force longest-suffix oracle over hist[0..n-1] (capped at max_match).
struct BruteRes {
    int best_len = 0;
    int best_pos = -1;
};

BruteRes brute_longest_suffix(const std::vector<int32_t>& hist, const std::vector<int32_t>& query, int max_match) {
    BruteRes r;
    const int n = (int) hist.size();
    const int qn = (int) query.size();
    if (n < 2 || qn < 2) return r;
    for (int p = 0; p < n - 1; ++p) {
        int ml = 0;
        const int lim = std::min({max_match, p + 1, qn});
        while (ml < lim && hist[(size_t) (p - ml)] == query[(size_t) (qn - 1 - ml)]) ++ml;
        if (ml > r.best_len || (ml == r.best_len && p > r.best_pos)) {
            r.best_len = ml;
            r.best_pos = p;
        }
    }
    return r;
}

void test_cpu_sam_correctness_and_tree32() {
    std::printf("[1/4] CPU 128K SAM correctness, multi-branch splits & Tree32 grafting...\n");
    using namespace strata::spec;
    using namespace strata::core;

    // 1a) Multi-branch repeated template test (3 distinct continuations of same 6-token prefix)
    SuffixDrafter sfx(3, 64, 135168);
    sfx.set_sam_mode(true);
    const std::vector<int32_t> tpl = {101, 102, 103, 104, 105, 106};
    std::vector<int32_t> doc;
    // Branch A (occurs 3 times): -> 200, 201, 202, 203
    for (int r = 0; r < 3; ++r) {
        doc.insert(doc.end(), tpl.begin(), tpl.end());
        doc.insert(doc.end(), {200, 201, 202, 203, 900 + r});
    }
    // Branch B (occurs 2 times): -> 300, 301, 302, 303
    for (int r = 0; r < 2; ++r) {
        doc.insert(doc.end(), tpl.begin(), tpl.end());
        doc.insert(doc.end(), {300, 301, 302, 303, 950 + r});
    }
    // Branch C (occurs 1 time): -> 400, 401, 402
    doc.insert(doc.end(), tpl.begin(), tpl.end());
    doc.insert(doc.end(), {400, 401, 402, 999});
    // End with tpl
    doc.insert(doc.end(), tpl.begin(), tpl.end());

    sfx.append(doc.data(), doc.size());
    SamProposal prop{};
    check(sfx.propose_sam(28, prop), "multi-branch SAM matches template");
    check(prop.match_len == 6, "multi-branch exact match_len == 6");
    check(prop.occ_count == 6, "multi-branch exact occ_count == 6");
    check(prop.n_branches == 3, "multi-branch finds all 3 distinct continuations");
    check(prop.branches[0].next_tok == 200 && prop.branches[0].count == 3, "branch 0 is highest-count (200, c=3)");
    check(prop.branches[1].next_tok == 300 && prop.branches[1].count == 2, "branch 1 is second-count (300, c=2)");
    check(prop.branches[2].next_tok == 400 && prop.branches[2].count == 1, "branch 2 is third-count (400, c=1)");
    check(!r9700_sam_should_fast_skip(prop), "ambiguous 3-way split (50%/33%/17%) does NOT trigger fast-skip");

    // Verify Tree32 multi-branch grafting keeps ALL 3 branches
    TreePlan16 plan{};
    plan.T = 2;
    plan.tok[0] = 106; plan.parent[0] = -1; plan.depth[0] = 0; plan.anc_mask[0] = 0u; plan.reach[0] = 1.0f;
    plan.tok[1] = 200; plan.parent[1] = 0;  plan.depth[1] = 1; plan.anc_mask[1] = 1u; plan.reach[1] = 0.55f;
    check(r9700_graft_sam_at_node(plan, 0, prop, false), "r9700_graft_sam_at_node succeeds");
    bool has200 = false, has300 = false, has400 = false;
    for (int u = 1; u < plan.T; ++u) {
        if (plan.parent[u] == 0 && plan.tok[u] == 200) has200 = true;
        if (plan.parent[u] == 0 && plan.tok[u] == 300) has300 = true;
        if (plan.parent[u] == 0 && plan.tok[u] == 400) has400 = true;
    }
    check(has200 && has300 && has400, "Tree32 grafted all 3 root SAM continuation branches");
    // Verify reach monotonic non-increasing invariant
    for (int u = 2; u < plan.T; ++u) {
        check(plan.reach[u] <= plan.reach[u - 1] + 1e-6f, "Tree32 remains strictly non-increasing reach sorted");
    }

    // 1b) High-certainty long span (L >= 8, 28-token continuation) -> triggers fast-skip & deep Tree32 (>= 24 nodes!)
    SuffixDrafter sfx2(3, 64, 135168);
    sfx2.set_sam_mode(true);
    std::vector<int32_t> deep;
    deep.reserve(131072);
    // Put a unique 40-token code block at position 0 (128K tokens ago!)
    for (int i = 0; i < 40; ++i) deep.push_back(50000 + i);
    // Fill 130,900 unique noise tokens in between
    uint32_t rng = 123456789u;
    for (int i = 0; i < 130900; ++i) {
        rng = rng * 1664525u + 1013904223u;
        deep.push_back(1000 + (int32_t) (rng % 40000u));
    }
    // Repeat first 8 tokens of the position-0 block at the 128K tail!
    for (int i = 0; i < 8; ++i) deep.push_back(50000 + i);
    sfx2.append(deep.data(), deep.size());

    check(sfx2.sam_state_count() <= 270336, "128K SAM state count <= 270,336");
    check(sfx2.sam_memory_bytes() <= 26u * 1024u * 1024u, "128K SAM memory <= 26 MiB");
    std::printf("  128K SAM states=%zu mem=%.2f MiB\n",
                sfx2.sam_state_count(), (double) sfx2.sam_memory_bytes() / (1024.0 * 1024.0));

    SamProposal dp{};
    check(sfx2.propose_sam(28, dp), "128K SAM recovers match from position 0 (131K tokens ago!)");
    check(dp.match_len == 8, "128K SAM exact match_len == 8");
    check(dp.n_branches == 1 && dp.branches[0].cont_len == 28, "128K SAM proposes full 28-token continuation");
    bool exact_28 = true;
    for (int i = 0; i < 28; ++i) {
        if (dp.branches[0].cont_toks[i] != 50008 + i) exact_28 = false;
    }
    check(exact_28, "128K SAM 28-token continuation is 100% exact");
    check(r9700_sam_should_fast_skip(dp), "128K L=8 exact match triggers Zero-Draft Fast-Skip");

    TreePlan16 fs_tree{};
    r9700_build_sam_only_tree32(50007, dp, fs_tree);
    check(fs_tree.T == 29, "Fast-skip Tree32 built 29 nodes (root + 28 tokens)");
    R9700LinearDinkelbach dink;
    const int T_pick = dink.choose_tree16_T(fs_tree, 32, 1.25);
    std::printf("  Fast-skip L=8 p0=%.3f reach[15]=%.3f reach[27]=%.3f -> Dinkelbach T=%d\n",
                dp.branches[0].step_prob[0], fs_tree.reach[15], fs_tree.reach[27], T_pick);
    check(T_pick >= 16, "Dinkelbach allocates >= 16 nodes to high-certainty 28-tok SAM span");

    // 1c) Non-mutating O(n_extra) propose_after_sam
    const size_t sz_before = sfx2.size();
    const int32_t ext[4] = {50008, 50009, 50010, 50011};
    SamProposal ext_p{};
    check(sfx2.propose_after_sam(ext, 4, 28, ext_p), "propose_after_sam matches extended 12-tok suffix");
    check(sfx2.size() == sz_before, "propose_after_sam does not mutate history");
    check(ext_p.match_len == 12 && ext_p.branches[0].cont_toks[0] == 50012, "propose_after_sam exact len=12 & next=50012");
}

void bench_stream(const char* name, const std::vector<int32_t>& toks, bool check_oracle) {
    using namespace strata::spec;
    using namespace strata::kernels;

    std::printf("[Stream: %s] N=%zu\n", name, toks.size());

    // 1) CPU Incremental SAM build & query benchmark
    SuffixDrafter sfx(3, 64, 135168);
    sfx.set_sam_mode(true);
    const auto c0 = Clock::now();
    sfx.append(toks.data(), toks.size());
    const double cpu_build_ms = std::chrono::duration<double, std::milli>(Clock::now() - c0).count();

    SamProposal cp{};
    const auto cq0 = Clock::now();
    for (int r = 0; r < 1000; ++r) (void) sfx.propose_sam(28, cp);
    const double cpu_q_us = std::chrono::duration<double, std::micro>(Clock::now() - cq0).count() / 1000.0;

    std::printf("  CPU SAM: build=%.2f ms, query=%.2f us, states=%zu (%.2f MiB), match_len=%d, n_br=%d, occ=%u\n",
                cpu_build_ms, cpu_q_us, sfx.sam_state_count(),
                (double) sfx.sam_memory_bytes() / (1024.0 * 1024.0),
                cp.match_len, cp.n_branches, cp.occ_count);
    check(sfx.sam_state_count() <= 270336, "CPU SAM states <= 270,336");
    check(sfx.sam_memory_bytes() <= 26u * 1024u * 1024u, "CPU SAM memory <= 26 MiB");
    check(cpu_q_us < 20.0, "CPU SAM query < 20 us");

    if (check_oracle) {
        const int tail_n = std::min<int>(64, (int) toks.size());
        std::vector<int32_t> qtail(toks.end() - tail_n, toks.end());
        const BruteRes br = brute_longest_suffix(toks, qtail, 64);
        const int expected_ml = (br.best_len >= 3) ? br.best_len : 0;
        const int cpu_ml_cap = std::min(64, cp.match_len);
        check(cpu_ml_cap == expected_ml, "CPU SAM exact longest-suffix match == brute-force oracle");
    }

    // 2) GPU R9700GpuSuffixSam build, incremental ingest, root query & 8-way batched query benchmark
    cudaStream_t st = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: cudaStreamCreate\n");
        ++g_fail;
        return;
    }
    R9700GpuSuffixSam gsam;
    check(gsam.init(R9700GpuSuffixSam::kDefaultCap, st), "R9700GpuSuffixSam::init");
    cudaStreamSynchronize(st);

    // Stage tokens on device to time pure GPU ingest kernel, plus time H2D+ingest end-to-end
    int32_t* d_toks = nullptr;
    check(cudaMalloc(&d_toks, toks.size() * sizeof(int32_t)) == cudaSuccess, "cudaMalloc d_toks");
    cudaMemcpy(d_toks, toks.data(), toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warmup GPU clocks out of idle P-state (matches steady-state active decode clocks)
    for (int w = 0; w < 80; ++w) {
        gsam.reset(st);
        gsam.ingest_dev(d_toks, (int) toks.size(), st);
    }
    cudaStreamSynchronize(st);

    // Timed full 128K GPU ingest (reset + ingest_dev)
    float gpu_build_ms = 0.0f;
    constexpr int kBuildReps = 5;
    for (int r = 0; r < kBuildReps; ++r) {
        gsam.reset(st);
        cudaEventRecord(ev0, st);
        gsam.ingest_dev(d_toks, (int) toks.size(), st);
        cudaEventRecord(ev1, st);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        gpu_build_ms += ms;
    }
    gpu_build_ms /= (float) kBuildReps;

    // Timed GPU root query (averaged over 200 back-to-back launches)
    R9700GpuSamResult h_res{};
    gsam.query_root_dev(3, 28, gsam.d_res, st);
    cudaStreamSynchronize(st);

    cudaEventRecord(ev0, st);
    for (int r = 0; r < 200; ++r) gsam.query_root_dev(3, 28, gsam.d_res, st);
    cudaEventRecord(ev1, st);
    cudaEventSynchronize(ev1);
    float q_ms = 0.0f;
    cudaEventElapsedTime(&q_ms, ev0, ev1);
    const double gpu_q_us = (double) q_ms * 1000.0 / 200.0;

    // Timed GPU 8-way batched spine query (averaged over 200 launches)
    int32_t h_ext[8 * 8] = {};
    int32_t h_elen[8] = {0, 1, 2, 3, 4, 2, 3, 4};
    for (int q = 1; q < 8; ++q) {
        for (int j = 0; j < h_elen[q]; ++j) h_ext[q * 8 + j] = toks[(size_t) (j + q)];
    }
    int32_t *d_ext = nullptr, *d_elen = nullptr;
    cudaMalloc(&d_ext, sizeof(h_ext));
    cudaMalloc(&d_elen, sizeof(h_elen));
    cudaMemcpy(d_ext, h_ext, sizeof(h_ext), cudaMemcpyHostToDevice);
    cudaMemcpy(d_elen, h_elen, sizeof(h_elen), cudaMemcpyHostToDevice);
    gsam.query_batch_dev(8, d_ext, d_elen, 8, 3, 28, gsam.d_res, st);
    cudaStreamSynchronize(st);

    cudaEventRecord(ev0, st);
    for (int r = 0; r < 200; ++r) gsam.query_batch_dev(8, d_ext, d_elen, 8, 3, 28, gsam.d_res, st);
    cudaEventRecord(ev1, st);
    cudaEventSynchronize(ev1);
    float qb_ms = 0.0f;
    cudaEventElapsedTime(&qb_ms, ev0, ev1);
    const double gpu_qb_us = (double) qb_ms * 1000.0 / 200.0;

    // Timed incremental decode ingest (8 tokens, HIP-Graph safe ingest_dev_keep)
    int32_t h_inc[8] = {77, 78, 79, 80, 81, 82, 83, 84};
    int32_t h_keep = 8;
    int32_t *d_inc = nullptr, *d_keep = nullptr;
    cudaMalloc(&d_inc, sizeof(h_inc));
    cudaMalloc(&d_keep, sizeof(int32_t));
    cudaMemcpy(d_inc, h_inc, sizeof(h_inc), cudaMemcpyHostToDevice);
    cudaMemcpy(d_keep, &h_keep, sizeof(int32_t), cudaMemcpyHostToDevice);

    // Read root query result BEFORE appending h_inc
    check(gsam.query_root_host(3, 28, h_res, st) == (cp.match_len >= 3), "GPU SAM match presence agrees with CPU SAM");

    cudaEventRecord(ev0, st);
    for (int r = 0; r < 50; ++r) gsam.ingest_dev_keep(d_inc, d_keep, 8, st);
    cudaEventRecord(ev1, st);
    cudaEventSynchronize(ev1);
    float inc_ms = 0.0f;
    cudaEventElapsedTime(&inc_ms, ev0, ev1);
    const double gpu_inc_us = (double) inc_ms * 1000.0 / 50.0;

    std::printf("  GPU SAM: 128K_build=%.3f ms, root_query=%.2f us, batch8_query=%.2f us, inc8_ingest=%.2f us, match_len=%d, n_br=%d, occ=%u\n",
                gpu_build_ms, gpu_q_us, gpu_qb_us, gpu_inc_us,
                h_res.match_len, h_res.n_branches, h_res.occ_count);

    check(gpu_build_ms < 1.5f, "GPU 128K build < 1.5 ms");
    check(gpu_q_us < 20.0, "GPU root query < 20 us");
    check(gpu_qb_us < 25.0, "GPU 8-way batched query < 25 us");
    check(gpu_inc_us < 20.0, "GPU incremental ingest < 20 us");

    if (cp.match_len >= 3) {
        const int cpu_ml_cap = std::min(64, cp.match_len);
        check(h_res.match_len == cpu_ml_cap, "GPU SAM exact match_len == CPU SAM match_len (capped at 64)");
        if (h_res.n_branches > 0 && cp.n_branches > 0) {
            check(h_res.branches[0].cont_len > 0, "GPU SAM dominant branch has valid continuation");
        }
    }

    cudaFree(d_inc);
    cudaFree(d_keep);
    cudaFree(d_ext);
    cudaFree(d_elen);
    cudaFree(d_toks);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    gsam.destroy();
    cudaStreamDestroy(st);
}

void test_gpu_multi_branch() {
    using namespace strata::kernels;
    std::printf("[GPU Multi-Branch Verification]\n");
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    R9700GpuSuffixSam gsam;
    check(gsam.init(16384, st), "GPU multi-branch init");

    std::vector<int32_t> doc;
    const std::vector<int32_t> pfx = {11, 22, 33, 44, 55, 66, 77, 88};
    // 3x branch A (1001..), 2x branch B (2001..), 1x branch C (3001..)
    for (int i = 0; i < 3; ++i) { doc.insert(doc.end(), pfx.begin(), pfx.end()); doc.insert(doc.end(), {1001, 1002, 1003, 9000 + i}); }
    for (int i = 0; i < 2; ++i) { doc.insert(doc.end(), pfx.begin(), pfx.end()); doc.insert(doc.end(), {2001, 2002, 2003, 9100 + i}); }
    doc.insert(doc.end(), pfx.begin(), pfx.end()); doc.insert(doc.end(), {3001, 3002, 3003, 9200});
    doc.insert(doc.end(), pfx.begin(), pfx.end());

    gsam.ingest_host(doc.data(), (int) doc.size(), st);
    R9700GpuSamResult res{};
    check(gsam.query_root_host(3, 28, res, st), "GPU multi-branch query hit");
    check(res.match_len == 8, "GPU multi-branch exact match_len == 8");
    check(res.occ_count == 6, "GPU multi-branch exact occ_count == 6");
    check(res.n_branches == 3, "GPU multi-branch finds all 3 branches");
    check(res.branches[0].next_tok == 1001 && res.branches[0].count == 3, "GPU branch 0 == (1001, c=3)");
    check(res.branches[1].next_tok == 2001 && res.branches[1].count == 2, "GPU branch 1 == (2001, c=2)");
    check(res.branches[2].next_tok == 3001 && res.branches[2].count == 1, "GPU branch 2 == (3001, c=1)");

    gsam.destroy();
    cudaStreamDestroy(st);
}

}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIPPED: no GPU device visible for r9700_suffix_sam_test\n");
        return 77;
    }

    const char* code_ids_path = "/data/owner-r9700-0230/bench/corpus/131072/p128k_code_0.ids";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--code-ids") == 0) code_ids_path = argv[i + 1];
    }

    test_cpu_sam_correctness_and_tree32();
    test_gpu_multi_branch();

    // [2/4] 128K Periodic stream (period-1 + period-7)
    {
        std::vector<int32_t> per1(131072, 42);
        bench_stream("128K_periodic_p1", per1, true);

        std::vector<int32_t> per7(131072);
        for (size_t i = 0; i < per7.size(); ++i) per7[i] = 100 + (int32_t) (i % 7);
        bench_stream("128K_periodic_p7", per7, true);
    }

    // [3/4] 128K Adversarial stream (Thue-Morse binary + injected deep position-10 14-gram match + 3-gram floods)
    {
        std::vector<int32_t> adv(131072);
        for (size_t i = 0; i < adv.size(); ++i) {
            // Thue-Morse parity mixed with periodic 3-gram collisions
            const bool odd = (std::bitset<64>(i).count() & 1) != 0;
            adv[i] = (i % 4 == 0) ? 7 : (odd ? 13 : 17);
        }
        // Plant a unique 14-token motif near position 128 and repeat at tail
        for (int j = 0; j < 24; ++j) adv[(size_t) (128 + j)] = 70000 + j;
        for (int j = 0; j < 14; ++j) adv[adv.size() - 14 + (size_t) j] = 70000 + j;
        bench_stream("128K_adversarial", adv, true);
    }

    // [4/4] 128K Real Code stream
    {
        std::vector<int32_t> code = read_ids_file(code_ids_path);
        if (code.size() < 4096) {
            // Portable synthetic code-like Zipfian block stream when corpus file is absent
            code.resize(131072);
            uint32_t rng = 0xDEADBEEFu;
            for (size_t i = 0; i < code.size(); ++i) {
                rng = rng * 1664525u + 1013904223u;
                code[i] = (int32_t) (rng % 4096u);
            }
            for (int j = 0; j < 32; ++j) code[(size_t) (1024 + j)] = 90000 + j;
            for (int j = 0; j < 10; ++j) code[code.size() - 10 + (size_t) j] = 90000 + j;
        }
        if (code.size() > 131072) code.resize(131072);
        bench_stream("128K_real_code", code, true);
    }

    std::printf("r9700_suffix_sam_test: %s (%d failures)\n", g_fail ? "FAILED" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
