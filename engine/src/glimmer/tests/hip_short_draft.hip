// Short host drafts must produce the same prefix as the 15-row selector.
// Build for gfx1030 with the Glimmer HIP includes and preprocessor flags.
#include "hip/glimmer_hip_kernels.cuh"
#include "glimmer_cpu_selector.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::glimmer;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    std::mt19937 rng(391);
    CpuDraftCand cand[15 * 16];
    float gates[15 * 256];
    uint8_t counts[15];
    for (auto& c : cand) c = {float(rng() % 37) * 0.01f, int(rng() % 33)};
    for (auto& v : gates) v = float(rng() % 19) * 0.003f;
    for (auto& n : counts) n = rng() % 17;
    counts[1] = 0;
    std::vector<uint16_t> tab(256 * 33);
    for (auto& x : tab) x = 0x3e00 + rng() % 256;
    HostDFlashSelector sel;
    sel.assign(tab, tab, 256, 33);
    int32_t ids[16];
    float probs[15 * 16];
    sel.select_chain15(cand, gates, ids, probs, 1, counts);
    for (int k : {4, 8, 15}) {
        int32_t prefix[17];
        float q[241];
        std::fill_n(prefix, 17, -1);
        std::fill_n(q, 241, -1.f);
        sel.select_chain(cand, gates, prefix, q, 1, counts, k);
        CHECK(std::equal(prefix, prefix + k + 1, ids) && std::equal(q, q + 16 * k, probs));
        CHECK(prefix[k + 1] == -1 && q[k * 16] == -1.f);
        std::fill_n(prefix, 17, -1);
        sel.select_chain(cand, gates, prefix, nullptr, 1, counts, k);
        CHECK(std::equal(prefix, prefix + k + 1, ids) && prefix[k + 1] == -1);
    }
    std::puts("greedy IDs and rejection-sampling rows match the full chain");

    for (int n : {58963, 202053}) {
        const int rows = n < 131072 ? 4 : 8;
        std::vector<float> logits(size_t(n) * rows);
        for (auto& v : logits) v = (int(rng() % 10000) - 5000) / 512.f;
        logits[n-2] = logits[12] = 12.f;
        logits[13] = NAN;
        std::vector<kernels::DraftCand> expected;
        for (int r = 0; r < rows; ++r) {
            const float* l = logits.data() + size_t(r) * n;
            std::vector<int> order;
            for (int i = 0; i < n; ++i) if (!std::isnan(l[i])) order.push_back(i);
            std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int a, int b) {
                return l[a] > l[b] || (l[a] == l[b] && a < b);
            });
            for (int i = 0; i < 16; ++i) expected.push_back({l[order[i]], order[i]});
        }
        kernels::DraftCand *part, *out;
        uint8_t *cnt, *valid;
        float* raw;
        CHECK(hipMalloc(&part, rows * 32 * 16 * sizeof(*part)) == hipSuccess);
        CHECK(hipMalloc(&out, rows * 16 * sizeof(*out)) == hipSuccess);
        CHECK(hipMalloc(&cnt, rows * 32) == hipSuccess);
        CHECK(hipMalloc(&valid, rows) == hipSuccess);
        CHECK(hipMalloc(&raw, logits.size() * sizeof(float)) == hipSuccess);
        CHECK(hipMemcpy(raw, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
        kernels::launch_logits_epilogue_topk16(raw, part, cnt, out, valid, rows, n, 1, 0, nullptr, true);
        std::vector<kernels::DraftCand> got(expected.size());
        std::vector<uint8_t> nv(rows);
        CHECK(hipMemcpy(got.data(), out, got.size() * sizeof(*out), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(nv.data(), valid, rows, hipMemcpyDeviceToHost) == hipSuccess);
        for (auto count : nv) CHECK(count == 16);
        for (size_t i = 0; i < got.size(); ++i)
            CHECK(got[i].id == expected[i].id && got[i].score == expected[i].score);
        hipFree(raw); hipFree(part); hipFree(out); hipFree(cnt); hipFree(valid);
        std::printf("top-16 matches CPU for %d rows, vocab %d\n", rows, n);
    }
}
