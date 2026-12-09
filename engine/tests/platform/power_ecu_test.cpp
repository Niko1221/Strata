// tests/platform/power_ecu_test.cpp - Unit tests for Adaptive Power / Thermal ECU (#9060).
// Uses an injectable fake RTX 5090 NVML driver (no GPU or root required).
#include "strata/platform/power_ecu.hpp"

#include <cstdio>
#include <cstring>

namespace {

using namespace strata::platform;

struct FakeNvml {
    bool init_ok = true;
    bool inited = false;
    int perm_rc = 0;  // 0 = writable, 4 = NVML_ERROR_NO_PERMISSION
    uint32_t orig_mw = 575000;
    uint32_t cur_mw = 575000;
    uint32_t def_mw = 575000;
    uint32_t min_mw = 400000;
    uint32_t max_mw = 575000;
    uint32_t max_sm_mhz = 3090;
    uint32_t locked_min_mhz = 0;
    uint32_t locked_max_mhz = 0;
    bool clocks_locked = false;
    uint32_t temp_c = 45;
    uint64_t clock_ms = 1000;

    int set_pl_calls = 0;
    int set_lgc_calls = 0;
    int reset_lgc_calls = 0;

    PowerEcuDriver driver() {
        PowerEcuDriver d{};
        d.ctx = this;
        d.init = [](void* c) -> bool {
            auto* f = static_cast<FakeNvml*>(c);
            if (!f->init_ok) return false;
            f->inited = true;
            return true;
        };
        d.shutdown = [](void* c) { static_cast<FakeNvml*>(c)->inited = false; };
        d.device_count = [](void*) -> int { return 1; };
        d.get_name = [](void*, int, char* buf, size_t cap) -> bool {
            std::snprintf(buf, cap, "Fake RTX 5090");
            return true;
        };
        d.get_power_limits_mw = [](void* c, int, uint32_t* cur, uint32_t* def, uint32_t* lo, uint32_t* hi) -> bool {
            auto* f = static_cast<FakeNvml*>(c);
            if (cur) *cur = f->cur_mw;
            if (def) *def = f->def_mw;
            if (lo) *lo = f->min_mw;
            if (hi) *hi = f->max_mw;
            return true;
        };
        d.get_max_sm_mhz = [](void* c, int, uint32_t* m) -> bool {
            if (m) *m = static_cast<FakeNvml*>(c)->max_sm_mhz;
            return true;
        };
        d.get_temp_c = [](void* c, int, uint32_t* t) -> bool {
            if (t) *t = static_cast<FakeNvml*>(c)->temp_c;
            return true;
        };
        d.set_power_limit_mw = [](void* c, int, uint32_t mw) -> int {
            auto* f = static_cast<FakeNvml*>(c);
            ++f->set_pl_calls;
            if (f->perm_rc != 0) return f->perm_rc;
            if (mw < f->min_mw || mw > f->max_mw) return 2;
            f->cur_mw = mw;
            return 0;
        };
        d.set_locked_sm_mhz = [](void* c, int, uint32_t lo, uint32_t hi) -> int {
            auto* f = static_cast<FakeNvml*>(c);
            ++f->set_lgc_calls;
            if (f->perm_rc != 0) return f->perm_rc;
            f->clocks_locked = true;
            f->locked_min_mhz = lo;
            f->locked_max_mhz = hi;
            return 0;
        };
        d.reset_locked_clocks = [](void* c, int) -> int {
            auto* f = static_cast<FakeNvml*>(c);
            ++f->reset_lgc_calls;
            if (f->perm_rc != 0) return f->perm_rc;
            f->clocks_locked = false;
            f->locked_min_mhz = 0;
            f->locked_max_mhz = 0;
            return 0;
        };
        d.now_ms = [](void* c) -> uint64_t { return static_cast<FakeNvml*>(c)->clock_ms; };
        return d;
    }
};

int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); ++g_fail; } } while (0)

void test_mode_parsing() {
    PowerMode m = PowerMode::Full;
    CHECK(PowerEcu::parse_mode("full", &m) && m == PowerMode::Full, "parse full");
    CHECK(PowerEcu::parse_mode("AUTO", &m) && m == PowerMode::Auto, "parse AUTO");
    CHECK(PowerEcu::parse_mode("Eco", &m) && m == PowerMode::Eco, "parse Eco");
    CHECK(!PowerEcu::parse_mode("turbo", &m), "reject unknown mode");

    bool ok = false;
    CHECK(PowerEcu::resolve_mode("eco", "auto", &ok) == PowerMode::Eco && ok, "CLI beats env");
    CHECK(PowerEcu::resolve_mode(nullptr, "auto", &ok) == PowerMode::Auto && ok, "env fallback");
    CHECK(PowerEcu::resolve_mode(nullptr, nullptr, &ok) == PowerMode::Full && ok, "default full");
    CHECK(PowerEcu::resolve_mode("bad", nullptr, &ok) == PowerMode::Full && !ok, "invalid CLI sets ok=false");
}

void test_full_mode_noop() {
    FakeNvml nv;
    auto drv = nv.driver();
    PowerEcu ecu;
    PowerEcuConfig cfg;
    cfg.mode = PowerMode::Full;
    cfg.install_signal_handlers = false;
    CHECK(ecu.start(cfg, nullptr, &drv), "full start ok");
    CHECK(!nv.inited, "full never initializes NVML");
    CHECK(!ecu.is_enabled(), "full disables fast path");
    ecu.on_decode_step(1);
    { PowerEcu::PrefillScope ps(32768, &ecu); }
    CHECK(nv.set_pl_calls == 0 && nv.set_lgc_calls == 0, "full makes zero NVML calls");
}

void test_eco_mode_clamping_and_restore() {
    FakeNvml nv;
    auto drv = nv.driver();
    {
        PowerEcu ecu;
        PowerEcuConfig cfg;
        cfg.mode = PowerMode::Eco;
        cfg.decode_watts = 280;  // below RTX 5090 400 W VBIOS floor -> must clamp to 400 W!
        cfg.install_signal_handlers = false;
        CHECK(ecu.start(cfg, nullptr, &drv), "eco start ok");
        CHECK(nv.cur_mw == 400000, "eco clamps below VBIOS min to 400 W");
        CHECK(nv.clocks_locked && nv.locked_max_mhz == 2100, "eco auto SM cap = 2100 MHz on 3090 MHz RTX 5090");

        // Eco stays capped even during 32K prefill and B=32 batch!
        {
            PowerEcu::PrefillScope ps(32768, &ecu);
            CHECK(nv.clocks_locked && nv.cur_mw == 400000, "eco stays capped during 32K prefill");
        }
        ecu.on_decode_step(32);
        CHECK(nv.clocks_locked && nv.cur_mw == 400000, "eco stays capped during B=32");
    }
    // RAII destructor unconditionally restored original 575 W and unlocked clocks!
    CHECK(!nv.clocks_locked, "eco RAII unlocks clocks");
    CHECK(nv.cur_mw == 575000, "eco RAII restores original 575 W");
    CHECK(!nv.inited, "eco RAII shuts down NVML");
}

void test_auto_phase_switching_and_thermal_hysteresis() {
    FakeNvml nv;
    auto drv = nv.driver();
    PowerEcu ecu;
    PowerEcuConfig cfg;
    cfg.mode = PowerMode::Auto;
    cfg.install_signal_handlers = false;
    cfg.batch_cooldown_ms = 500;
    cfg.thermal_soft_c = 80;
    cfg.thermal_hysteresis_c = 4;
    CHECK(ecu.start(cfg, nullptr, &drv), "auto start ok");
    CHECK(nv.clocks_locked && nv.locked_max_mhz == 2100 && nv.cur_mw == 400000, "auto starts decode-capped");

    // 1) B=1..8 BW-bound decode stays capped
    ecu.on_decode_step(1);
    ecu.on_decode_step(8);
    CHECK(nv.clocks_locked && ecu.stats().phase == PowerPhase::DecodeCapped, "B=1..8 stays capped");

    // 2) Short prefill (< 512 tokens) stays capped
    {
        PowerEcu::PrefillScope ps(256, &ecu);
        CHECK(nv.clocks_locked, "short prefill (<512) stays capped");
    }
    CHECK(nv.clocks_locked, "after short prefill still capped");

    // 3) Compute-bound prefill (>= 512 tokens, e.g. 32K) lifts cap, then re-caps on exit!
    {
        PowerEcu::PrefillScope ps(32768, &ecu);
        CHECK(!nv.clocks_locked && nv.cur_mw == 575000, "32K prefill lifts cap to 575 W unlocked");
        // Nested short prefill must NOT pop outer scope!
        { PowerEcu::PrefillScope inner(128, &ecu); }
        CHECK(!nv.clocks_locked && nv.cur_mw == 575000, "nested short prefill preserves outer uncapped scope");
    }
    CHECK(nv.clocks_locked && nv.locked_max_mhz == 2100 && nv.cur_mw == 400000, "post-32K prefill re-engages decode cap");
    CHECK(ecu.stats().prefill_lifts == 1, "prefill_lifts == 1");

    // 4) High-batch burst (B >= 16) lifts cap, holds during cooldown, then re-caps!
    ecu.on_decode_step(16);
    CHECK(!nv.clocks_locked && nv.cur_mw == 575000, "B=16 lifts cap");
    CHECK(ecu.stats().batch_lifts == 1, "batch_lifts == 1");
    nv.clock_ms += 200;
    ecu.on_decode_step(8);
    CHECK(!nv.clocks_locked, "cooldown holds uncapped for 500 ms");
    nv.clock_ms += 400;
    ecu.on_decode_step(8);
    CHECK(nv.clocks_locked && nv.cur_mw == 400000, "after cooldown re-engages cap");

    // 5) Thermal hysteresis (adapted from PcificLtd/perence adaptive_ecu.rs)
    nv.temp_c = 82;
    nv.clock_ms += 300;
    ecu.on_decode_step(32);
    CHECK(nv.clocks_locked, "thermal soft ceiling (82C >= 80C) clamps even at B=32");
    CHECK(ecu.stats().thermal_clamps == 1, "thermal_clamps == 1");

    nv.temp_c = 78;  // still within 4 C hysteresis band (> 76 C)
    nv.clock_ms += 300;
    ecu.on_decode_step(32);
    CHECK(nv.clocks_locked, "hysteresis holds clamp at 78C (> 76C)");

    nv.temp_c = 76;  // cooled below soft_c - 4
    nv.clock_ms += 300;
    ecu.on_decode_step(32);
    CHECK(!nv.clocks_locked && nv.cur_mw == 575000, "releases thermal clamp at 76C");

    ecu.restore_and_shutdown(nullptr);
    CHECK(!nv.clocks_locked && nv.cur_mw == 575000 && ecu.stats().restored, "clean explicit restore");
}

void test_no_permission_graceful_degradation() {
    FakeNvml nv;
    nv.perm_rc = 4;  // NVML_ERROR_NO_PERMISSION (unprivileged LXC container)
    auto drv = nv.driver();
    PowerEcu ecu;
    PowerEcuConfig cfg;
    cfg.mode = PowerMode::Auto;
    cfg.install_signal_handlers = false;
    CHECK(ecu.start(cfg, nullptr, &drv), "starts cleanly even without write permission");
    CHECK(!ecu.stats().nvml_writable, "reports nvml_writable=false");
    CHECK(ecu.stats().permission_errors > 0, "records permission error");
    {
        PowerEcu::PrefillScope ps(4096, &ecu);
        CHECK(ecu.stats().phase == PowerPhase::Uncapped, "tracks uncapped phase in trace-only mode");
    }
    CHECK(ecu.stats().phase == PowerPhase::DecodeCapped, "tracks return to capped phase");
    CHECK(ecu.stats().prefill_lifts == 1, "counts prefill lift in trace-only mode");
    ecu.restore_and_shutdown(nullptr);
}

}  // namespace

int main() {
    test_mode_parsing();
    test_full_mode_noop();
    test_eco_mode_clamping_and_restore();
    test_auto_phase_switching_and_thermal_hysteresis();
    test_no_permission_graceful_degradation();
    std::printf(g_fail == 0 ? "power_ecu_test: OK\n" : "power_ecu_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
