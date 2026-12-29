// metal/tests/prompt_v6_types_test.cpp - which models' prompt chunks take the v6 ragged expert tiles (src/engine/prompt_v6_types.h, the rule
// Window::pc_setup applies), on the layouts of the real files.  No GPU: plain logic.  Exit 0 = every check passed.
#include "../src/engine/prompt_v6_types.h"

#include <cstdio>
#include <tuple>
#include <vector>

using namespace strata::metal_engine;

static int failures = 0;

static bool v6(const std::vector<ExpertTypes>& layers) {
    return v6_prompt_types((int) layers.size(), [&](int l) { return layers[l]; });
}

static void check(bool got, bool want, const char* what) {
    std::printf("%s %-100s %s\n", got == want ? "ok  " : "FAIL", what, got ? "v6" : "v3");
    failures += got != want;
}

// n layers of one (gate/up, down) pair
static std::vector<ExpertTypes> layers(int n, int gu, int dn) { return std::vector<ExpertTypes>(n, ExpertTypes{gu, gu, dn}); }

int main() {
    // ISTA's Flash-Next GSQ-RCO-Q2_0: gate/up and down Q2_0 on all 48 layers -> v3 (as before Q2_0 gate/up had a v6 kernel)
    check(v6(layers(48, ref::Q2_0, ref::Q2_0)), false, "all-Q2_0 gate/up (Flash-Next GSQ-RCO-Q2_0, 48 x Q2_0/Q2_0)");
    check(v6(layers(40, ref::Q2_0, ref::Q2_K)), false, "all-Q2_0 gate/up with other downs (40 x Q2_0/Q2_K)");
    // GSQ-RCO-Q3_K_XXS's trunk: 23 Q2_K/Q2_K, 8 Q2_0/Q2_K, 5 Q2_K/Q3_K, 2 Q2_0/Q2_0, 1 Q2_0/Q4_K, 1 Q3_K/Q3_K (40 layers)
    std::vector<ExpertTypes> q3kxxs;
    for (auto [n, gu, dn] : std::vector<std::tuple<int, int, int>>{{23, ref::Q2_K, ref::Q2_K}, {8, ref::Q2_0, ref::Q2_K}, {5, ref::Q2_K, ref::Q3_K},
                                                                   {2, ref::Q2_0, ref::Q2_0}, {1, ref::Q2_0, ref::Q4_K}, {1, ref::Q3_K, ref::Q3_K}})
        for (int i = 0; i < n; ++i) q3kxxs.push_back({gu, gu, dn});
    check(v6(q3kxxs), true, "mixed: Q3_K_XXS layout (11 Q2_0 gate/up layers among Q2_K / Q3_K)");
    // GSQ-RCO-Q3_K's trunk: one Q2_0 gate/up layer among Q3_K / Q2_K / Q4_K
    std::vector<ExpertTypes> q3k = layers(39, ref::Q3_K, ref::Q3_K);
    q3k.insert(q3k.begin() + 7, ExpertTypes{ref::Q2_0, ref::Q2_0, ref::Q2_K});
    check(v6(q3k), true, "mixed: one Q2_0 gate/up layer among 39 Q3_K");
    std::vector<ExpertTypes> last = layers(39, ref::Q2_K, ref::Q2_K);
    last.push_back({ref::Q2_0, ref::Q2_0, ref::Q2_0});
    check(v6(last), true, "mixed: the Q2_0 layer last");
    std::vector<ExpertTypes> first = layers(39, ref::Q2_0, ref::Q2_0);
    first.insert(first.begin(), ExpertTypes{ref::Q3_K, ref::Q3_K, ref::Q3_K});
    check(v6(first), true, "mixed: one Q3_K gate/up layer, then 39 Q2_0");
    // gate and up of one layer differ (a Q2_0 gate with a Q2_K up counts as another gate/up type)
    check(v6(std::vector<ExpertTypes>(40, ExpertTypes{ref::Q2_0, ref::Q2_K, ref::Q2_K})), true, "mixed within a layer: gate Q2_0, up Q2_K");
    // no Q2_0 at all: unchanged (v6)
    check(v6(layers(40, ref::Q4_K, ref::Q4_K)), true, "no Q2_0: Compact (40 x Q4_K/Q4_K)");
    std::vector<ExpertTypes> ud = layers(16, ref::Q4_K, ref::Q5_K);
    for (auto e : layers(16, ref::Q5_K, ref::Q6_K)) ud.push_back(e);
    for (auto e : layers(8, ref::Q4_K, ref::Q6_K)) ud.push_back(e);
    check(v6(ud), true, "no Q2_0: UD-Q4_K_XL (Q4_K / Q5_K gate/up, Q5_K / Q6_K down)");
    check(v6(layers(48, ref::IQ3_XXS, ref::Q5_0)), true, "no Q2_0: Flash-Next IQ3_XXS / Q5_0");
    // IQ1_M gate/up now has v6/v7 kernels (U7 part 2: unlocks IQ3_XXS / IQ3_S / UD-IQ1_M on M5)
    std::vector<ExpertTypes> iq1 = layers(40, ref::IQ3_XXS, ref::IQ4_NL);
    iq1[5] = {ref::IQ1_M, ref::IQ1_M, ref::IQ4_NL};
    check(v6(iq1), true, "IQ1_M gate/up layer takes v6/v7 (IQ3_XXS / IQ3_S / UD-IQ1_M)");
    std::vector<ExpertTypes> q4dn = layers(40, ref::Q4_K, ref::Q4_K);
    q4dn[12].down = ref::Q4_0;
    check(v6(q4dn), false, "a non-v6 down type (one Q4_0 down)");
    std::vector<ExpertTypes> mixbad = q3kxxs;
    mixbad.back() = {ref::IQ1_S, ref::IQ1_S, ref::Q2_K};
    check(v6(mixbad), false, "mixed Q2_0 layout with one non-v6 gate/up type (IQ1_S)");
    check(v6(layers(40, ref::Q2_0, ref::Q4_0)), false, "all-Q2_0 gate/up with a non-v6 down");
    // the per-type lists
    check(v6_gu_type(ref::Q2_0), true, "v6_gu_type(Q2_0)");
    check(v6_dn_type(ref::Q2_0), true, "v6_dn_type(Q2_0)");
    check(v6_gu_type(ref::IQ1_M), true, "v6_gu_type(IQ1_M)");
    check(v6_gu_type(ref::IQ1_S), false, "v6_gu_type(IQ1_S)");
    check(v6_dn_type(ref::Q5_1), true, "v6_dn_type(Q5_1)");
    check(v6_gu_type(ref::Q5_1), false, "v6_gu_type(Q5_1)");
    check(v6(std::vector<ExpertTypes>{}), false, "no layers");
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
