// Standalone CPU test. Build with C++17 and engine/include on the include path.
#include "strata/spec/adaptive_window.hpp"
#include <cstdio>

using strata::spec::AdaptiveWindow;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (false)

int main() {
    CHECK(!AdaptiveWindow::requested(nullptr));
    CHECK(!AdaptiveWindow::requested(""));
    CHECK(!AdaptiveWindow::requested("10"));
    CHECK(!AdaptiveWindow::requested("true"));
    CHECK(AdaptiveWindow::requested("1"));

    AdaptiveWindow off(false, 8, 0, 100, 0, false);
    off.observe_committed(8, 0);
    CHECK(!off.enabled() && off.draft_width(8, false) == 8 && off.lookup_k(7) == 7);
    CHECK(off.observations() == 0 && off.mtp_allowed());

    AdaptiveWindow full(true, 8, 100, 100, 0, true);
    CHECK(full.ceiling() == 8);
    CHECK(AdaptiveWindow(true, 1, 70, 100, 22000, false).ceiling() == 1);
    CHECK(AdaptiveWindow(true, 8, 0, 0, 22000, false).ceiling() == 2);
    CHECK(AdaptiveWindow(true, 8, 49, 100, 22000, false).ceiling() == 2);
    CHECK(AdaptiveWindow(true, 8, 90, 100, 0, false).ceiling() == 2);
    CHECK(AdaptiveWindow(true, 8, 90, 100, 11999, false).ceiling() == 2);
    AdaptiveWindow split(true, 8, 50, 100, 12000, true);
    CHECK(split.ceiling() == 4 && split.mtp_allowed());
    AdaptiveWindow w(true, 8, 99, 100, 24000, false);
    CHECK(w.ceiling() == 4 && !w.mtp_allowed());
    CHECK(w.draft_width(8, false) == 1 && w.draft_width(8, true) == 2);
    CHECK(w.lookup_k(7) == 1 && w.lookup_k(0) == 0);
    w.observe_committed(2, 1); // T=2 includes the anchor. One accepted draft is 100%.
    CHECK(w.ema_q12() == 4096 && w.width() == 4 && w.lookup_k(7) == 3);
    CHECK(w.draft_width(3, true) == 3 && w.draft_width(7, true) == 4);
    CHECK(w.draft_width(7, false) == 1); // MTP sharing a card with missing experts
    CHECK(w.chain_k(3, 5) == 1 && w.chain_k(4, 5) == 0);
    CHECK(w.chain_k(2, 0) == 0 && w.chain_k(1, 1) == 1);

    // A rejection at the second candidate supplies the same evidence at any width.
    // Tentative rows after that rejection are outside the committed prefix.
    AdaptiveWindow a(true, 8, 100, 100, 0, true), b = a;
    a.observe_committed(3, 1);
    b.observe_committed(8, 1);
    CHECK(a.ema_q12() == 2048 && a.ema_q12() == b.ema_q12());
    CHECK(a.width() == 2); // exactly 50% still allows a probe
    a.observe_committed(1, 0);
    a.observe_committed(3, 3);
    a.observe_committed(3, -1);
    CHECK(a.observations() == 1 && a.ema_q12() == 2048);
    a.observe_committed(2, 0);
    CHECK(a.ema_q12() == 1024 && a.width() == 1);
    CHECK(a.lookup_k(7) == 0 && a.draft_width(8, true) == 1);
    const int delay = a.remaining();
    CHECK(delay == 8);
    for (int i = 0; i < delay; ++i) {
        CHECK(a.width() == 1);
        a.observe_committed(1, 0);
    }
    CHECK(a.width() == 2 && a.observations() == 2 && a.paused() == delay);
    a.observe_committed(2, 0);
    CHECK(a.remaining() == 16);
    for (int attempt = 0; attempt < 6; ++attempt) {
        CHECK(a.remaining() <= 64);
        while (a.remaining() > 0) a.observe_committed(1, 0);
        CHECK(a.width() == 2);
        a.observe_committed(2, 0);
    }
    CHECK(a.remaining() == 64);
    while (a.remaining() > 0) a.observe_committed(1, 0);
    a.observe_committed(2, 1);
    CHECK(a.remaining() == 0 && a.width() == 2);
    a.observe_committed(2, 1);
    CHECK(a.ema_q12() >= 3072 && a.width() == 8 && a.probes() > 0);
    CHECK(full.observations() == 0 && full.width() == 2); // independent request

    // Identical verified outcomes give exactly the same integer state.
    AdaptiveWindow replay = split;
    for (int i = 0; i < 10000; ++i) {
        const int t = split.width();
        const int k = (i * 31 + i / 7) % t;
        split.observe_committed(t, k);
        replay.observe_committed(t, k);
        CHECK(split.ema_q12() == replay.ema_q12() && split.width() == replay.width());
        CHECK(split.width() >= 1 && split.width() <= 4);
    }
    std::puts("adaptive_window_test passed");
    return 0;
}
