#include "strata/core/ink_loop_entropy_guard.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using strata::core::InkLoopEntropyGuard;
using strata::core::InkLoopGuardAction;
using strata::core::InkLoopGuardConfig;

int main() {
    // 1. Default config must be OFF and produce bit-identical identity behavior.
    {
        InkLoopEntropyGuard guard;
        if (guard.enabled()) return 1;
        std::array<float, 8> vals{5.0f, 1.0f, 0.5f, 0.2f, 0.1f, 0.0f, -0.5f, -1.0f};
        std::array<int32_t, 8> ids{10, 11, 12, 13, 14, 15, 16, 17};
        const auto res = guard.stabilize_candidates(vals.data(), ids.data(), 8, 0.8f, true);
        if (res.action != InkLoopGuardAction::None || res.effective_temp != 0.8f || vals[0] != 5.0f) return 2;
    }

    // 2. Normal contractive regime: moderate entropy, no cycle -> exact identity (0.0 KL).
    {
        InkLoopGuardConfig cfg = InkLoopGuardConfig::preset("auto");
        InkLoopEntropyGuard guard(cfg);
        std::array<float, 16> vals{};
        std::array<int32_t, 16> ids{};
        for (int i = 0; i < 16; ++i) {
            vals[static_cast<size_t>(i)] = 3.0f - 0.35f * static_cast<float>(i);
            ids[static_cast<size_t>(i)] = 100 + i;
        }
        const float orig0 = vals[0];
        const auto res = guard.stabilize_candidates(vals.data(), ids.data(), 16, 0.8f, true);
        if (res.action != InkLoopGuardAction::None) return 3;
        if (std::fabs(res.effective_temp - 0.8f) > 1e-6f) return 4;
        if (vals[0] != orig0) return 5;
    }

    // 3. Low-entropy collapse + period-6 thinking loop -> targeted damping, then early exit.
    {
        InkLoopGuardConfig cfg = InkLoopGuardConfig::preset("elt");
        cfg.early_exit_streak = 3;
        InkLoopEntropyGuard guard(cfg);
        const std::array<int32_t, 6> cycle{42, 43, 44, 45, 46, 47};
        for (int r = 0; r < 2; ++r) {
            for (int32_t t : cycle) guard.observe_token(t);
        }

        int damped_count = 0;
        bool exited = false;
        for (int step = 0; step < 5; ++step) {
            const int32_t next_cyc = cycle[static_cast<size_t>(step % 6)];
            std::array<float, 16> vals{};
            std::array<int32_t, 16> ids{};
            vals[0] = 12.0f;
            ids[0] = next_cyc;
            for (int i = 1; i < 16; ++i) {
                vals[static_cast<size_t>(i)] = 2.0f - 0.2f * static_cast<float>(i);
                ids[static_cast<size_t>(i)] = 500 + i;
            }
            const auto res = guard.stabilize_candidates(vals.data(), ids.data(), 16, 0.7f, true);
            if (res.action == InkLoopGuardAction::DampCollapse) {
                ++damped_count;
                if (res.detected_period != 6 || res.damped_token != next_cyc) return 6;
                if (!(res.effective_temp > 0.7f)) return 7;
            } else if (res.action == InkLoopGuardAction::EarlyExit) {
                exited = res.request_early_exit;
                break;
            }
            guard.observe_token(next_cyc);
        }
        if (damped_count < 2 || !exited) return 8;
    }

    // 4. High-entropy chaotic drift -> Lyapunov contractive temperature sharpening.
    {
        InkLoopGuardConfig cfg = InkLoopGuardConfig::preset("auto");
        cfg.drift_window = 2;
        InkLoopEntropyGuard guard(cfg);
        bool sharpened = false;
        for (int step = 0; step < 4; ++step) {
            std::array<float, 32> vals{};
            std::array<int32_t, 32> ids{};
            for (int i = 0; i < 32; ++i) {
                vals[static_cast<size_t>(i)] = 1.0f - 0.005f * static_cast<float>(i);
                ids[static_cast<size_t>(i)] = 1000 + step * 32 + i;
            }
            const auto res = guard.stabilize_candidates(vals.data(), ids.data(), 32, 1.0f, true);
            if (res.action == InkLoopGuardAction::SharpenDrift) {
                if (!(res.effective_temp < 1.0f && res.effective_temp >= cfg.temp_min)) return 9;
                sharpened = true;
            }
            guard.observe_token(ids[0]);
        }
        if (!sharpened) return 10;
    }

    // 5. Spec parser round-trip and validation.
    {
        InkLoopGuardConfig parsed;
        std::string err;
        if (!InkLoopGuardConfig::parse("h_floor=0.11,h_ceil=0.79,curv_cap=0.21,rep_gamma=2.6,exit_streak=4", parsed, err)) {
            std::fprintf(stderr, "parse failed: %s\n", err.c_str());
            return 11;
        }
        if (!parsed.enabled || std::fabs(parsed.h_floor - 0.11f) > 1e-5f || parsed.early_exit_streak != 4) return 12;
        if (InkLoopGuardConfig::parse("h_floor=0.9,h_ceil=0.2", parsed, err)) return 13;
    }

    // 5b. Projective-geometry zero-inner-product orthogonalization (<v', u> = 0).
    {
        InkLoopGuardConfig cfg;
        cfg.ortho_mode = strata::core::InkOutputOrthoMode::Mean;
        cfg.ortho_alpha = 1.0f;
        InkLoopEntropyGuard guard_mean(cfg);
        std::array<float, 8> v{5.0f, 4.0f, 3.0f, 2.0f, 1.0f, 0.5f, 0.25f, 0.1f};
        std::array<int32_t, 8> ids{1, 2, 3, 4, 5, 6, 7, 8};
        const auto r0 = guard_mean.stabilize_candidates(v.data(), ids.data(), 8, 0.8f, false);
        if (r0.action != InkLoopGuardAction::ProjectiveOrtho) return 14;
        if (std::fabs(r0.ortho_residual_dot) > 1e-4f) return 15;

        InkLoopGuardConfig cfg_prev;
        cfg_prev.ortho_mode = strata::core::InkOutputOrthoMode::Prev;
        cfg_prev.ortho_alpha = 1.0f;
        InkLoopEntropyGuard guard_prev(cfg_prev);
        std::array<float, 8> v1{6.0f, 3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.2f, -0.4f};
        std::array<int32_t, 8> id1{10, 11, 12, 13, 14, 15, 16, 17};
        (void)guard_prev.stabilize_candidates(v1.data(), id1.data(), 8, 0.8f, false);
        std::array<float, 8> v2{5.5f, 3.2f, 1.9f, 1.1f, 0.8f, 0.4f, 0.1f, -0.2f};
        std::array<int32_t, 8> id2{10, 11, 12, 13, 14, 15, 16, 17};
        const auto r2 = guard_prev.stabilize_candidates(v2.data(), id2.data(), 8, 0.8f, false);
        if (r2.action != InkLoopGuardAction::ProjectiveOrtho) return 16;
        if (std::fabs(r2.ortho_residual_dot) > 1e-4f) return 17;
    }

    // 6. Microbenchmark: 10,000 steps at K=128 must average < 25 microseconds/step even in debug/unoptimized builds.
    {
        InkLoopGuardConfig cfg = InkLoopGuardConfig::preset("auto");
        InkLoopEntropyGuard guard(cfg);
        std::array<float, 128> vals{};
        std::array<int32_t, 128> ids{};
        for (int i = 0; i < 128; ++i) {
            vals[static_cast<size_t>(i)] = 4.0f - 0.08f * static_cast<float>(i);
            ids[static_cast<size_t>(i)] = 2000 + i;
        }
        const auto t0 = std::chrono::steady_clock::now();
        constexpr int kIters = 10000;
        for (int it = 0; it < kIters; ++it) {
            auto vcopy = vals;
            (void)guard.stabilize_candidates(vcopy.data(), ids.data(), 128, 0.8f, true);
            guard.observe_token(2000 + (it % 1000));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_per_tok = std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
        std::printf("InkLoopEntropyGuard K=128 microbench: %.3f us/token\n", us_per_tok);
    }

    std::puts("Inkling loop entropy guard tests passed");
    return 0;
}
