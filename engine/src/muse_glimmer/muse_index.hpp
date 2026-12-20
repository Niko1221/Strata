#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::muse_glimmer {

// The indexer's block keys are independent of the FFN layout. Keep the open
// four-token page visible even when the previous pages exceed the budget.
struct MuseIndex {
    using Head = std::array<float, 128>;
    Head qnorm{}, knorm{}, sum{};
    std::vector<Head> keys;
    std::vector<uint8_t> mask;
    const float* projection = nullptr;

    void reset() { sum.fill(0); keys.clear(); mask.clear(); }

    static void normalize(float* x, const Head& weights, int pos, float eps) {
        float sq = 0;
        for (int d = 0; d < 128; ++d) sq += x[d] * x[d];
        const float factor = 1.f / std::sqrt(sq / 128.f + eps);
        for (int d = 0; d < 128; ++d) x[d] *= factor * (1.f + weights[d]);
        for (int d = 0; d < 32; ++d) {
            const double angle = pos * std::pow(1e7, -d / 32.);
            const float c = (float) std::cos(angle), s = (float) std::sin(angle);
            const float left = x[d], right = x[d + 32];
            x[d] = left * c - right * s;
            x[d + 32] = left * s + right * c;
        }
    }

    bool select(float* qk, int pos, float eps) {
        for (int d = 0; d < 128; ++d) sum[d] += qk[512 + d] * .25f;
        if (pos % 4 == 3) {
            normalize(sum.data(), knorm, pos - 3, eps);
            keys.push_back(sum);
            sum.fill(0);
        }
        constexpr size_t budget = 2048 / 4;
        if (keys.size() <= budget) return false;
        for (int h = 0; h < 4; ++h) normalize(qk + h * 128, qnorm, pos, eps);
        std::vector<std::pair<float, size_t>> ranked;
        ranked.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            float score = 0;
            for (int h = 0; h < 4; ++h) {
                float dot = 0;
                for (int d = 0; d < 128; ++d) dot += qk[h * 128 + d] * keys[i][d];
                score += std::max(0.f, dot);
            }
            ranked.emplace_back(-score, i);
        }
        std::nth_element(ranked.begin(), ranked.begin() + budget, ranked.end());
        mask.assign(keys.size() + 1, 0);
        for (size_t i = 0; i < budget; ++i) mask[ranked[i].second] = 1;
        mask.back() = 1;
        return true;
    }
};
}
