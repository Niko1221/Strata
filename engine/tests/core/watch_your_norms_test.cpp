#include "strata/core/watch_your_norms.hpp"

#include <cassert>
#include <cmath>

using namespace strata::core::watch_your_norms;

int main() {
    Config off{};
    assert(valid(off, 256));
    assert(off.mode == Mode::None);

    Config c{Mode::TopKMass, 8, 4};
    assert(valid(c, 256));
    assert(!valid(c, 7));
    assert(!valid(Config{Mode::TopKMass, 0, 4}, 256));
    assert(!valid(Config{Mode::TopKMass, 8, 0}, 256));
    assert(!valid(Config{Mode::TopKMass, 8, 257}, 256));

    // r == k_train is the identity relative to the existing top-k renormalization.
    const double p[8] = {0.24, 0.18, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06};
    double mass8 = 0.0;
    for (double v : p) mass8 += v;
    double sum = 0.0;
    for (double v : p) sum += calibrated_weight(v, mass8);
    assert(std::fabs(sum - 1.0) < 1e-6);

    // r < k_train preserves the missing probability mass (does not renormalize top-r to one).
    double mass4 = 0.0;
    for (int i = 0; i < 4; ++i) mass4 += calibrated_weight(p[i], mass8);
    assert(mass4 > 0.0 && mass4 < 1.0);
    assert(std::fabs(mass4 - (0.24 + 0.18 + 0.15 + 0.12) / mass8) < 1e-6);

    // r > k_train is allowed: extra selected experts retain their probability / original top-k mass.
    const float w9 = calibrated_weight(0.01, mass8);
    assert(w9 > 0.0f && w9 < calibrated_weight(0.06, mass8));

    // Preserve the router's 2^-14 floor for degenerate/underflowing mass.
    assert(denominator(0.0) == kNormFloor);
    assert(denominator(1.0) == 1.0f);
    return 0;
}
