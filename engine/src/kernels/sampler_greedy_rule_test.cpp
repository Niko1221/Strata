// The sampler's greedy rule (sampler.hpp sampler_temperature_greedy, the four sites in src/kernels/cuda/sampler.cu): a temperature
// <= 0, NaN or below kSamplerMinTemperature is the argmax.  The old test `t <= 0` let a NaN through into the sampled path, where
// `t > 0 ? 1 / t : 0` made inv_t = 0: a uniform draw over the top-k list.  Header-only, CPU, no GPU or model; the GPU side is
// sampler_parity fixture 1b.
#include "strata/kernels/sampler.hpp"

#include <cstdio>
#include <limits>

using strata::kernels::kSamplerMinTemperature;
using strata::kernels::sampler_temperature_greedy;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* label, float t) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s (t = %g)\n", label, (double) t); }
}
}  // namespace

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    // greedy: NaN (the bug), zero, negatives, -inf, denormals and anything below the floor
    for (float t : {nan, -nan, 0.0f, -0.0f, -1.0f, -inf, std::numeric_limits<float>::denorm_min(), 1e-30f, 1e-5f, 9.99e-5f})
        check(sampler_temperature_greedy(t), "greedy", t);
    // sampled: the floor itself and every ordinary temperature
    for (float t : {kSamplerMinTemperature, 1e-3f, 0.1f, 0.6f, 0.7f, 1.0f, 1.5f, 2.0f, 100.0f})
        check(!sampler_temperature_greedy(t), "sampled", t);
    // +inf is a valid (flat) temperature for the rule: 1 / inf = 0, the same draw the kernels always made for it
    check(!sampler_temperature_greedy(inf), "+inf is sampled, as before", inf);
    // the old rule and the new one agree everywhere except NaN and (0, floor)
    for (float t : {-2.0f, -0.0f, 0.0f, kSamplerMinTemperature, 0.5f, 1.0f, 3.0f})
        check(sampler_temperature_greedy(t) == (t <= 0.0f), "same as t <= 0 outside NaN and (0, floor)", t);
    // MSVC folds `!(nan <= 0.0f)` of a constant NaN to false: the NaN goes through a volatile so that the comparison is made at run time
    volatile float runtime_nan = nan;
    const float old_rule_input = runtime_nan;
    check(!(old_rule_input <= 0.0f) && sampler_temperature_greedy(old_rule_input), "NaN: the old rule sampled, the new one is greedy", nan);
    std::printf("sampler greedy rule: %d checks, %d failures: %s\n", checks, failures, failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
