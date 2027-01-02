// src/core/cpu_moe_pool.cpp - Universal Concurrent CPU-Miss MoE Policy & Online Calibrator.
#include "strata/core/cpu_moe_pool.hpp"

#include "strata/core/pcie_share_rule.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::core {

namespace {

bool eq_icase(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

double clamp01(double v) noexcept {
    return std::max(0.0, std::min(1.0, v));
}

double estimate_initial_share(double link_gbs, int cpu_workers, bool discrete, bool defaults_026,
                              bool k_rule_on, const CpuMoePolicyThresholds& thr) noexcept {
    const double ceiling = (discrete && !defaults_026) ? thr.share_ceiling : strata::kPcieCeilingShipped;
    const double floor_v = thr.share_floor;
    if (!(link_gbs > 0.0)) return clamp01(std::min(ceiling, std::max(floor_v, 0.25)));
    // Conservative startup throughput model for CPU-miss workers (~4.0 GB/s of expert bytes per core, capped at 65 GB/s).
    const double r_est = std::min(65.0, std::max(4.0, 4.0 * (double) std::max(1, cpu_workers)));
    const double share = strata::pcie_share_for(link_gbs, r_est, ceiling, k_rule_on);
    return std::min(ceiling, std::max(floor_v, share));
}

}  // namespace

int default_auto_cpu_miss_workers(int detected_workers, int max_auto_workers) noexcept {
    if (max_auto_workers <= 0 || detected_workers <= max_auto_workers) return 0;
    return max_auto_workers;
}

CpuExpertsConfig parse_cpu_experts_env(const char* env) noexcept {
    CpuExpertsConfig cfg{};
    if (env == nullptr) return cfg;
    while (*env && std::isspace((unsigned char) *env)) ++env;
    if (*env == '\0' || eq_icase(env, "auto") || eq_icase(env, "default")) {
        cfg.mode = CpuExpertsMode::Auto;
        return cfg;
    }
    if (eq_icase(env, "0") || eq_icase(env, "off") || eq_icase(env, "false") || eq_icase(env, "no")) {
        cfg.mode = CpuExpertsMode::Off;
        cfg.forced_threads = 0;
        return cfg;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end != env) {
        while (*end && std::isspace((unsigned char) *end)) ++end;
        if (*end == '\0') {
            if (val <= 0) {
                cfg.mode = CpuExpertsMode::Off;
                cfg.forced_threads = 0;
            } else {
                cfg.mode = CpuExpertsMode::Fixed;
                cfg.forced_threads = (int) std::min<long>(256, val);
            }
            return cfg;
        }
    }
    cfg.mode = CpuExpertsMode::Auto;
    return cfg;
}

CpuMoeActivationPlan plan_cpu_moe_activation(const CpuMoeActivationInput& in) noexcept {
    CpuMoeActivationPlan p{};
    const double pool_frac = clamp01(in.pool_frac);

    if (in.cfg.mode == CpuExpertsMode::Fixed && in.cfg.forced_threads > 0) {
        p.worker_override = in.cfg.forced_threads;
    }

    // 1. Zero-overhead dormant path: when 100% (or >= cpu_on_pool_frac) of experts fit in VRAM,
    //    never activate CPU-miss execution or launch worker threads - unless --vram-elastic can take some of them out again.
    if (pool_frac >= in.thr.cpu_on_pool_frac && !in.vram_elastic) {
        p.dormant = true;
        p.cpu_miss_enabled = false;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : 0.0;
        p.reason = "all-resident (dormant, 0 overhead)";
        return p;
    }

    p.dormant = false;

    // 2. Deterministic mode: keep GPU-only PCIe execution (unchanged contract).
    if (in.deterministic) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.self_calibrate = false;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = "deterministic mode";
        return p;
    }

    // 3. Explicit STRATA_CPU_EXPERTS=0 (Off): prefer 100% GPU PCIe DMA for pinned misses;
    //    only fall back to CPU for experts that cannot be PCIe-DMA'd (unpinned / SSD / SYCL pageable).
    if (in.cfg.mode == CpuExpertsMode::Off) {
        p.cpu_miss_enabled = !in.pcie_capable;
        p.self_calibrate = false;
        p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits && in.pcie_capable;
        p.initial_pcie_frac = in.pcie_explicit ? clamp01(in.explicit_pcie_frac) : (in.pcie_capable ? 1.0 : 0.0);
        p.reason = in.pcie_capable ? "STRATA_CPU_EXPERTS=0 (GPU PCIe DMA)" : "STRATA_CPU_EXPERTS=0 (unpinned fallback)";
        return p;
    }

    // 4. Explicit user --pcie-frac always wins on share; keep CPU-miss enabled whenever share < 1.0 or unpinned.
    if (in.pcie_explicit) {
        p.initial_pcie_frac = clamp01(in.explicit_pcie_frac);
        p.cpu_miss_enabled = (p.initial_pcie_frac < 0.999) || !in.pcie_capable;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.reason = "explicit --pcie-frac";
        return p;
    }

    // 5. Explicit user STRATA_VERIFY_DEVICE_HITS=1 (C1 single-slot): user wants on-device VRAM hit plan + 100% CPU misses.
    if (in.user_device_hits && in.batch_slots <= 0) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = 0.0;
        p.reason = "explicit STRATA_VERIFY_DEVICE_HITS=1 (GPU hits + CPU misses)";
        return p;
    }

    // 6. Source cannot PCIe-DMA (e.g. SYCL xe/Battlemage without --stream-experts, or unpinned host tier):
    //    100% concurrent CPU-miss execution alongside GPU VRAM hits (zero PCIe faults!).
    if (!in.pcie_capable) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = 0.0;
        p.reason = "concurrent CPU-miss (host experts unpinned / non-PCIe)";
        return p;
    }

    // 7. Rollback switches (STRATA_DEFAULTS=026 or STRATA_PCIE_FRAC_DEFAULT=old): preserve legacy share without online calibration.
    if (in.defaults_026 || in.pcie_frac_old) {
        p.cpu_miss_enabled = true;
        p.self_calibrate = false;
        p.override_auto_devhits = false;
        p.initial_pcie_frac = clamp01(in.fallback_pcie_frac);
        p.reason = in.defaults_026 ? "STRATA_DEFAULTS=026 rollback" : "STRATA_PCIE_FRAC_DEFAULT=old";
        return p;
    }

    // 8. Universal Dynamic Spill Mode (Auto or Fixed N):
    //    Applies identically to 8-16 GB cards AND 24-32 GB cards (5090 / 4090 / 3090 / R9700 / B70)
    //    when C1 heavy quants, long context, or C8/C16/C32 concurrent batches spill experts out of VRAM!
    p.cpu_miss_enabled = true;
    p.self_calibrate = in.link_gbs > 0.0;

    // On >16 GiB NVIDIA cards, nv_defaults auto-injects STRATA_VERIFY_DEVICE_HITS=1 assuming full residency.
    // When spilling (pool_frac < 0.99) with a PCIe-capable host tier, yield auto-injected DEVICE_HITS so
    // GPU hits + PCIe DMA + concurrent CPU-miss workers overlap and self-calibrate (preventing both the
    // GGUF 0% PCIe stall AND the Q4S accidental pcie_frac=1.00 CPU-miss shutoff!).
    p.override_auto_devhits = in.auto_device_hits && !in.user_device_hits;

    const int eff_workers = (p.worker_override > 0) ? p.worker_override : std::max(1, in.cpu_workers);
    if (in.link_gbs > 0.0) {
        p.initial_pcie_frac = estimate_initial_share(
            in.link_gbs, eff_workers, in.discrete_gpu, in.defaults_026, in.k_rule_on, in.thr);
    } else {
        p.initial_pcie_frac = clamp01(in.fallback_pcie_frac);
    }

    if (in.cfg.mode == CpuExpertsMode::Fixed) {
        p.reason = "STRATA_CPU_EXPERTS=N (forced concurrent CPU-miss + calibration)";
    } else if (in.batch_slots >= 2) {
        p.reason = "universal concurrent CPU-miss (batch spill + self-calibration)";
    } else if (in.link_gbs > 0.0 && in.link_gbs < in.thr.cpu_off_link_gbs) {
        p.reason = "universal concurrent CPU-miss (slow PCIe link + self-calibration)";
    } else {
        p.reason = "universal concurrent CPU-miss (spill + fast-link self-calibration)";
    }
    return p;
}

void CpuMoeMissPool::configure(const CpuMoeActivationPlan& plan, double link_gbs, double avg_blob_bytes,
                               int batch_slots, int staging_cap, bool discrete_gpu, bool defaults_026,
                               bool k_rule_on, bool force_cpu_on,
                               const CpuMoePolicyThresholds& thr) noexcept {
    dormant_          = plan.dormant;
    cpu_miss_enabled_ = plan.cpu_miss_enabled;
    calib_on_         = !plan.dormant && plan.self_calibrate && link_gbs > 0.0 && avg_blob_bytes > 0.0;
    discrete_         = discrete_gpu;
    defaults_026_     = defaults_026;
    k_rule_on_        = k_rule_on;
    force_cpu_on_     = force_cpu_on;
    batch_slots_      = batch_slots;
    staging_cap_      = std::max(1, staging_cap);
    link_gbs_         = link_gbs;
    blob_bytes_       = avg_blob_bytes;
    cur_pcie_frac_    = clamp01(plan.initial_pcie_frac);
    thr_              = thr;
    mark_ms_          = 0.0;
    mark_jobs_        = 0;
    acc_ms_           = 0.0;
    acc_jobs_         = 0;
    acc_rows_         = 0;
    acc_win_          = 0;
    updates_          = 0;
    slow_dma_streak_  = 0;
    dma_reprobe_wait_ = false;
    dma_reprobe_trial_= false;
    reprobe_countdown_= 0;
    reprobe_interval_ = 256;
    pending_hybrid_frac_ = -1.0;
    prev_hybrid_frac_ = clamp01(plan.initial_pcie_frac < 0.99 ? plan.initial_pcie_frac : 0.55);
}

int CpuMoeMissPool::current_pcie_num() const noexcept {
    return std::max(0, std::min(256, (int) (cur_pcie_frac_ * 256.0 + 0.5)));
}

void CpuMoeMissPool::mark(double ms_run, int64_t jobs) noexcept {
    mark_ms_ = ms_run;
    mark_jobs_ = jobs;
}

void CpuMoeMissPool::force_share(double pcie_frac) noexcept {
    calib_on_ = false;
    cur_pcie_frac_ = clamp01(pcie_frac);
}

double CpuMoeMissPool::on_window(double ms_run, int64_t jobs, double cur_frac,
                                 double* out_tc_us, double* out_cpu_gbs,
                                 bool* out_dma_won, int active_batch_rows, bool request_override) noexcept {
    if (out_dma_won != nullptr) *out_dma_won = false;
    if (!calib_on_) return -1.0;
    // The request may have explicitly chosen the very same share as the automatic one.
    if (request_override) {
        mark(ms_run, jobs);
        return -1.0;
    }

    // A10 (#11311): when settled on pure DMA after 2 slow readings, count down 256..1024 windows
    // and then temporarily restore the previous hybrid share for 12 windows to test whether CPU recovered.
    if (dma_reprobe_wait_) {
        mark(ms_run, jobs);
        if (--reprobe_countdown_ > 0) return -1.0;
        dma_reprobe_wait_ = false;
        dma_reprobe_trial_ = true;
        acc_ms_ = 0.0;
        acc_jobs_ = 0;
        acc_rows_ = 0;
        acc_win_ = 0;
        cur_pcie_frac_ = prev_hybrid_frac_;
        return std::fabs(cur_pcie_frac_ - cur_frac) < 0.025 ? -1.0 : cur_pcie_frac_;
    }

    const double d_ms = ms_run - mark_ms_;
    const int64_t d_jobs = jobs - mark_jobs_;
    mark(ms_run, jobs);
    if (d_ms >= 0.0) acc_ms_ += d_ms;
    if (d_jobs > 0) acc_jobs_ += d_jobs;
    acc_rows_ += std::max(1, active_batch_rows);
    ++acc_win_;

    // Fast initial convergence: 8 windows in batch mode (high misses/window) or 12 in C1; confirm a first slow
    // reading in another fast window (12/8) before switching to pure DMA; steady-state updates every 32/48.
    // #11304: If the CPU pool is severely stalled (>= 1.5s spent across >= 3 windows and >= 32 jobs on the
    // very first calibration pass, e.g. contended/pagefile-bound host CPU at 2-8 tok/s), evaluate immediately
    // instead of forcing ~48 seconds of stall before switching to PCIe DMA.
    const int first_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 8 : 12;
    const int later_win = (batch_slots_ >= 2 || active_batch_rows >= 4) ? 32 : 48;
    const int need_win = dma_reprobe_trial_ ? 12 : ((updates_ == 0 || slow_dma_streak_ == 1) ? first_win : later_win);
    const bool cpu_stalling = (!dma_reprobe_trial_ && updates_ == 0 && acc_win_ >= 3 && acc_jobs_ >= 32 && acc_ms_ >= 1500.0);
    if (!cpu_stalling) {
        if (acc_win_ < need_win) return -1.0;

        // Require enough missed experts to get a clean CPU throughput reading.
        if (acc_jobs_ < (dma_reprobe_trial_ ? 64 : 240)) {
            if (dma_reprobe_trial_ && acc_win_ >= 64) {
                dma_reprobe_trial_ = false;
                dma_reprobe_wait_ = true;
                reprobe_countdown_ = reprobe_interval_;
                cur_pcie_frac_ = 1.0;
                return std::fabs(1.0 - cur_frac) < 0.025 ? -1.0 : 1.0;
            }
            if (acc_win_ >= 2000) calib_on_ = false;
            return -1.0;
        }
    }

    const double tc_us = acc_ms_ * 1000.0 / (double) acc_jobs_;
    const double avg_rows = (double) acc_rows_ / (double) std::max(1, acc_win_);
    acc_ms_ = 0.0;
    acc_jobs_ = 0;
    acc_rows_ = 0;
    acc_win_ = 0;
    const bool was_trial = dma_reprobe_trial_;
    dma_reprobe_trial_ = false;
    if (!was_trial) ++updates_;
    const double pending = pending_hybrid_frac_;
    pending_hybrid_frac_ = -1.0;

    if (!(tc_us > 1.0) || !(blob_bytes_ > 0.0) || !(link_gbs_ > 0.0)) return -1.0;

    // Effective expert-byte throughput of the CPU pool (GB/s of distinct missed expert blobs).
    const double cpu_gbs = blob_bytes_ / (tc_us * 1e-6) / 1e9;
    const double ceiling = (discrete_ && !defaults_026_) ? thr_.share_ceiling : strata::kPcieCeilingShipped;

    const bool link_beats_cpu = (link_gbs_ >= 20.0)
        ? (link_gbs_ >= thr_.fast_link_ratio * cpu_gbs && (cpu_gbs < 18.0 || link_gbs_ >= 1.35 * cpu_gbs))
        : (link_gbs_ >= 1.50 * cpu_gbs);
    const bool fast_dma_wins = discrete_ && !defaults_026_ && !force_cpu_on_ &&
                               link_gbs_ >= thr_.cpu_off_link_gbs &&
                               avg_rows <= (double) thr_.batch_dma_max_rows &&
                               link_beats_cpu;

    double next_frac = 0.0;
    if (fast_dma_wins) {
        ++slow_dma_streak_;
        if (was_trial || cpu_stalling || slow_dma_streak_ >= 2) {
            next_frac = 1.0;
            dma_reprobe_wait_ = true;
            reprobe_countdown_ = reprobe_interval_;
            if (was_trial) reprobe_interval_ = std::min(reprobe_interval_ * 2, 1024);
            if (out_dma_won != nullptr) *out_dma_won = true;
        } else {
            // First slow reading: keep hybrid share and verify with one more reading before dropping CPU.
            next_frac = strata::pcie_share_for(link_gbs_, cpu_gbs, ceiling, k_rule_on_);
            next_frac = std::min(ceiling, std::max(thr_.share_floor, next_frac));
            prev_hybrid_frac_ = next_frac;
        }
    } else {
        const bool ordinary = !was_trial && slow_dma_streak_ == 0;
        slow_dma_streak_ = 0;
        reprobe_interval_ = 256;
        next_frac = strata::pcie_share_for(link_gbs_, cpu_gbs, ceiling, k_rule_on_);
        next_frac = std::min(ceiling, std::max(thr_.share_floor, next_frac));
        // A single noisy reading near a rounding boundary can move an expert between CPU and GPU.
        // Confirm one grid step within the existing three readings. Keep warmup and DMA recovery immediate.
        if (thr_.confirm_hybrid_step && ordinary && updates_ > 1 &&
            std::lround(std::fabs(next_frac - cur_frac) * 20.0) == 1 && next_frac != pending) {
            pending_hybrid_frac_ = next_frac;
            next_frac = cur_frac;
        }
        prev_hybrid_frac_ = next_frac;
        if (!was_trial && updates_ >= 3) calib_on_ = false;
    }

    if (out_tc_us != nullptr) *out_tc_us = tc_us;
    if (out_cpu_gbs != nullptr) *out_cpu_gbs = cpu_gbs;
    cur_pcie_frac_ = next_frac;
    return std::fabs(next_frac - cur_frac) < 0.025 ? -1.0 : next_frac;
}

}  // namespace strata::core
