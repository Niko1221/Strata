// Host coverage of the same dispatch predicate used in the asynchronous model path.
#include "ds4_router_rule.hpp"

#include <cstdio>
#include <initializer_list>

namespace {
using strata::ds4::Route384;
struct Window {
    bool async = true;
    int nrow = 0;
    unsigned vl = 0;
};
struct Layer {
    bool mtp = false, cpu_only = false;
    int n_vram = 0, n_main = 0, n_exp = 0, k_exp = 0;
    const unsigned long long* vram_tab = nullptr;
};
struct Case {
    bool enabled = true;
    int rows = 2, dim = 5120, lane = -1;
    Window wp;
    Layer lead, member;
    Route384 mode() const {
        return strata::ds4::route384_mode(enabled, rows, dim, wp, lead, member, lane);
    }
};
}  // namespace

int main() {
    using strata::ds4::route384_enabled;
    for (const char* s : {"1", "2", "-1", "true", "True", "TRUE"})
        if (!route384_enabled(s)) return 1;
    if (route384_enabled(nullptr)) return 1;
    for (const char* s : {"", "0", "-0", "false", "2x", "off"})
        if (route384_enabled(s)) return 1;

    // A follower has a local table but no slot counts. The lead has both on a single GPU.
    unsigned long long table = 0;
    Case c;
    c.lead.n_vram = c.lead.n_main = c.member.n_exp = 384;
    c.member.k_exp = 6;
    c.member.vram_tab = &table;
    for (int t = 1; t <= 7; ++t) {
        c.rows = t;
        const bool valid = t >= 2 && t <= 6;
        if (c.mode() != (valid ? Route384::resident : Route384::fallback)) return 1;
        Case mixed = c;
        mixed.lead.n_vram = 96;
        if (mixed.mode() != (valid ? Route384::mixed : Route384::fallback)) return 1;
    }
    c.rows = 6;
    Layer single = c.member;
    single.n_vram = single.n_main = 384;
    if (strata::ds4::route384_mode(true, 6, 5120, c.wp, single, single, -1) != Route384::resident) return 1;
    single.n_main = 383;
    if (strata::ds4::route384_mode(true, 6, 5120, c.wp, single, single, -1) != Route384::mixed) return 1;

    // Change one condition at a time so a missing check cannot hide behind another.
    Case other;
#define REJECT(field, value) do { \
    other = c; \
    other.field = value; \
    if (other.mode() != Route384::fallback) { \
        std::fprintf(stderr, "unexpected fused route for %s\n", #field); \
        return 1; \
    } \
} while (false)
    REJECT(enabled, false);
    REJECT(wp.async, false);
    REJECT(wp.nrow, 1);
    REJECT(wp.vl, 2u);
    REJECT(lead.mtp, true);
    REJECT(lead.cpu_only, true);
    REJECT(dim, 4096);
    REJECT(member.n_exp, 383);
    REJECT(member.k_exp, 5);
    REJECT(member.vram_tab, nullptr);
    REJECT(lane, 0);
    c.lead.n_vram = c.lead.n_main = 0;
    if (c.mode() != Route384::mixed) return 1;
    REJECT(lane, 0);
    REJECT(member.vram_tab, nullptr);
    REJECT(enabled, false);
#undef REJECT
    std::puts("PASS route384 flag and model dispatch");
    return 0;
}
