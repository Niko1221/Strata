// src/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) against the original kernel
// (qsa_block_topk_ref): the selected cells must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Three score sets per case: continuous, 64 levels (many ties at the threshold) and all equal
// (the rule's ties go to the lowest index).  The dispatch is called as a decode window calls it (no block count) and as
// the prompt path does (with the call's largest block count).  The reference and the dispatched kernel are also timed.
//
// Usage: qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
bool check_long_select(int nq, bool request_compact) {
    const auto s = k::qsa_real_shapes();
    const int64_t blocks = 262144 / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(987);
    std::normal_distribution<float> nd;
    std::vector<float> keys((blocks + 1 + nq * s.idx_n_head) * s.idx_dim);
    for (float& value : keys) value = nd(rng);
    float *pooled, *scores, *reference;
    int32_t *steps, *ids, *expected, *scratch;
    ck(cudaMalloc(&pooled, keys.size() * sizeof(float)), "keys");
    ck(cudaMalloc(&scores, nq * blocks * sizeof(float)), "scores");
    ck(cudaMalloc(&reference, nq * blocks * sizeof(float)), "reference");
    ck(cudaMalloc(&steps, nq * k::kStepCount * sizeof(int32_t)), "steps");
    ck(cudaMalloc(&ids, nq * cap * sizeof(int32_t)), "ids");
    ck(cudaMalloc(&expected, nq * cap * sizeof(int32_t)), "expected");
    ck(cudaMalloc(&scratch, k::qsa_topk_multi_scratch_ints(nq) * sizeof(int32_t)), "scratch");
    float* dead = pooled + blocks * s.idx_dim;
    float* q = dead + s.idx_dim;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    const bool compact = k::qsa_block_select_long(pooled, dead, q, steps, nq, blocks, cap, s, scores, ids, stream,
                                                   scratch, request_compact);
    ck(cudaStreamEndCapture(stream, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    bool ok = true;
    for (int ctx : {113, 65536, 262005, 262006, 262007, 262008, 262144}) {
        if (ctx == 262008) std::fill(keys.begin(), keys.end(), 0.f);  // all full blocks tied
        std::vector<int32_t> st(nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            const int n = ctx - nq + i + 1;
            int32_t* row = st.data() + i * k::kStepCount;
            row[k::kStepPos] = n - 1;
            row[k::kStepNKv] = n;
            row[k::kStepNBid] = n / (int) s.idx_block;
            row[k::kStepWidth] = (int32_t) k::qsa_selection_width(n, s);
        }
        ck(cudaMemcpyAsync(pooled, keys.data(), keys.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "keys");
        ck(cudaMemcpyAsync(steps, st.data(), st.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "steps");
        k::qsa_block_scores(pooled, dead, q, steps, nq, blocks, s, reference, stream);
        k::qsa_block_topk_ref(reference, steps, nq, blocks, cap, s, expected, stream);
        ck(cudaGraphLaunch(exec, stream), "replay");
        ck(cudaStreamSynchronize(stream), "sync");
        std::vector<float> a(nq * blocks), b(nq * blocks);
        std::vector<int32_t> x(nq * cap), y(nq * cap);
        ck(cudaMemcpy(a.data(), reference, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "reference");
        ck(cudaMemcpy(b.data(), scores, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "scores");
        ck(cudaMemcpy(x.data(), expected, x.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "expected");
        ck(cudaMemcpy(y.data(), ids, y.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "ids");
        for (int i = 0; i < nq; ++i) {
            const int32_t* row = st.data() + i * k::kStepCount;
            if (compact) {
                const int32_t* runs = y.data() + i * cap;
                const int gap = runs[0];
                if (gap < 0 || gap > 4 * cap + 3) return false;
                std::vector<int32_t> expanded(row[k::kStepWidth]);
                for (int t = 0; t < row[k::kStepWidth]; ++t) {
                    const int j = t + (t >= gap / 4 ? gap % 4 : 0);
                    expanded[t] = runs[1 + j / 4] + j % 4;
                }
                std::copy(expanded.begin(), expanded.end(), y.begin() + i * cap);
            }
            if (std::memcmp(a.data() + i * blocks, b.data() + i * blocks, (row[k::kStepNBid] + 1) * sizeof(float)) ||
                std::memcmp(x.data() + i * cap, y.data() + i * cap, row[k::kStepWidth] * sizeof(int32_t))) {
                std::fprintf(stderr, "FAIL long selection ctx=%d nq=%d row=%d\n", ctx, nq, i);
                ok = false;
            }
        }
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(pooled); cudaFree(scores); cudaFree(reference);
    cudaFree(steps); cudaFree(ids); cudaFree(expected); cudaFree(scratch);
    return ok;
}
#endif

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
    }
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    auto same = [&](const std::vector<float>& sc) -> int64_t {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap);
        }
        return n;
    };
    const int64_t same_tied = same(tied), same_equal = same(equal), same_cont = same(scores);   // d_scores: continuous
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    const float t_ref = timed([&] { k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr); });
    const float t_new = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_steps); cudaFree(d_scores); cudaFree(ids_ref); cudaFree(ids_new);
    const bool ok = same_cont == nq && same_tied == nq && same_equal == nq;
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
                "dispatched %.3f ms (%.1fx); identical ids: continuous %lld/%lld, 64 levels %lld/%lld, equal scores "
                "%lld/%lld\n", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity, (long long) max_blocks,
                (long long) nq, counted ? "with their block count" : "without a block count", t_ref, t_new, t_ref / t_new,
                (long long) same_cont, (long long) nq, (long long) same_tied,
                (long long) nq, (long long) same_equal, (long long) nq);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves
        const int64_t cases[][2] = {{9000, 9000},    {135160, 135160}, {135176, 135176}, {2100, 262144},
                                    {9000, 262144},  {32768, 262144},  {262144, 262144}, {300001, 524288},
                                    {524288, 524288}};
        bool ok = true;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
        for (int nq : {1, 2})
            for (bool compact : {false, true}) ok = check_long_select(nq, compact) && ok;
#endif
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}
