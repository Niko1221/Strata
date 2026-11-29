#include "strata/core/ink_gpu_placement.hpp"
#include "strata/core/ink_stage_search.hpp"

#include <cstdio>
#include <limits>

using strata::core::InkStageCandidate;
using strata::core::InkStageSearch;
using strata::core::ink_single_gpu_fits;

static_assert(ink_single_gpu_fits(100, 20, 40, 25, 15));
static_assert(!ink_single_gpu_fits(99, 20, 40, 25, 15));
static_assert(!ink_single_gpu_fits(100, 0, 40, 25, 15));
static_assert(!ink_single_gpu_fits(100, std::numeric_limits<uint64_t>::max(), 40, 25, 15));

int main() {
    const auto add = [](InkStageSearch& search, float sample) {
        search.observe(sample);
        search.observe(sample + 3.f);
        search.observe(sample - 1.f);
    };

    InkStageSearch actual;
    actual.observe(std::numeric_limits<float>::quiet_NaN());
    add(actual, 100.f);
    add(actual, 85.f);
    add(actual, 80.f);
    if (actual.complete() || actual.trial() != InkStageCandidate{4, false}) return 1;
    add(actual, 75.f);
    if (!actual.complete() || actual.best() != InkStageCandidate{4, false}) return 1;
    actual.observe(1.f);
    if (actual.trial() != InkStageCandidate{4, false}) return 1;

    InkStageSearch conservative;
    add(conservative, 100.f);
    add(conservative, 98.f);
    add(conservative, 98.f);
    if (conservative.trial() != InkStageCandidate{8, true}) return 1;
    add(conservative, 96.f);
    if (!conservative.complete() || conservative.best() != InkStageCandidate{}) return 1;
    std::puts("Inkling GPU placement and bounded transfer evolution passed");
    return 0;
}
