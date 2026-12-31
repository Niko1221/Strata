// Host-only regression tests for NCX DFlash2 tap mapping and Spec2 commit rows.
#include "ncx_df2_host.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

bool require(bool condition, const char* what) {
    if (!condition) std::fprintf(stderr, "FAIL: %s\n", what);
    return condition;
}

bool test_nemochonk_original_id_mapping() {
    const char* pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    const int ids[] = {0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                       36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71};
    std::vector<ncx::df2::host::TapLayer> layers;
    for (int id : ids) layers.push_back({id, pattern[id] == 'M' || pattern[id] == '*'});
    std::vector<int> slots;
    std::string err;
    if (!require(ncx::df2::host::map_target_taps(layers, {5, 21, 39, 57, 72}, 72, slots, err), err.c_str())) return false;
    const int expected[] = {5, 14, 24, 34};
    for (int slot = 0; slot < 4; ++slot) {
        int found = -1;
        for (size_t b = 0; b < slots.size(); ++b) if (slots[b] == slot) found = static_cast<int>(b);
        if (!require(found == expected[slot], "original-id tap maps to the wrong packed NCX block")) return false;
    }
    for (int slot : slots) if (!require((slot >= 0 && slot < 4) || slot == -1, "final-norm sentinel must not occupy a mixer slot")) return false;
    return true;
}

bool test_mapping_rejects_ambiguous_inputs() {
    std::vector<ncx::df2::host::TapLayer> layers{{5, true}, {21, true}, {57, true}};
    std::vector<int> slots;
    std::string err;
    if (!require(!ncx::df2::host::map_target_taps(layers, {5, 21, 39, 57, 72}, 72, slots, err),
                 "a missing tap must be rejected")) return false;
    layers = {{5, true}, {21, true}, {39, true}, {57, true}, {5, true}};
    if (!require(!ncx::df2::host::map_target_taps(layers, {5, 21, 39, 57, 72}, 72, slots, err),
                 "duplicate original ids must be rejected")) return false;
    layers = {{5, false}, {21, true}, {39, true}, {57, true}};
    if (!require(!ncx::df2::host::map_target_taps(layers, {5, 21, 39, 57, 72}, 72, slots, err),
                 "a non-mixer tap must be rejected")) return false;
    return true;
}

bool test_commit_boundary() {
    using ncx::df2::host::clamp_accepted_drafts;
    using ncx::df2::host::committed_rows;
    struct Case { int accepted, chain, budget, want_accepted, want_rows; };
    const Case cases[] = {
        {0, 7, 8, 0, 1},   // mismatch: feed only y_cur
        {2, 7, 8, 2, 3},   // two accepted drafts: y_cur + two rows, not the bonus
        {7, 7, 8, 7, 8},   // full window
        {7, 7, 4, 3, 4},   // output budget clamps the accepted prefix
        {4, 7, 1, 0, 1},   // one output token still feeds the current row only
    };
    for (const Case& c : cases) {
        const int accepted = clamp_accepted_drafts(c.accepted, c.chain, c.budget);
        if (!require(accepted == c.want_accepted, "accepted-prefix clamp") ||
            !require(committed_rows(accepted) == c.want_rows, "commit row count includes exactly y_cur + accepted drafts")) return false;
    }
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok &= test_nemochonk_original_id_mapping();
    ok &= test_mapping_rejects_ambiguous_inputs();
    ok &= test_commit_boundary();
    std::printf("NCX DFlash2 host tests: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
