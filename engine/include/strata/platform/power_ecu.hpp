// strata/platform/power_ecu.hpp - Adaptive Power / Thermal ECU (#9060).
//
// Opt-in dynamic power and SM clock governor for NVIDIA GPUs via runtime-loaded NVML
// (zero hard NVML build dependency; Linux dlopen + Windows LoadLibraryExA + safe no-op stub elsewhere).
//
// Phase-switching architecture and thermal hysteresis adapted from MIT-licensed
// PcificLtd/perence (adaptive_ecu.rs).
//
// Modes (--power-mode full|auto|eco, or STRATA_POWER_ECU=full|auto|eco):
//   full (default) : disabled, zero NVML calls and zero hot-path overhead.
//   eco            : caps decode SM clock (and power ceiling clamped to VBIOS [min, default])
//                    for maximum tok/s/W across all phases; restores original state on exit.
//   auto           : caps during bandwidth-bound decode (B=1..8) and lifts automatically during
//                    compute-bound prefill chunks (>= 512 tokens) and high-batch bursts (B >= 16),
//                    with thermal hysteresis and unconditional RAII + signal-handler restore.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

namespace strata::platform {

enum class PowerMode : int {
    Full = 0,
    Auto = 1,
    Eco = 2,
};

enum class PowerPhase : int {
    Uncapped = 0,
    DecodeCapped = 1,
};

struct PowerEcuConfig {
    PowerMode mode = PowerMode::Full;
    std::vector<int> gpu_indices;          // empty => GPU 0 (or CUDA_VISIBLE_DEVICES mapping)
    uint32_t decode_sm_mhz = 0;            // 0 => auto (~68% of max SM clock, 2100 MHz on RTX 5090)
    uint32_t decode_watts = 0;             // 0 => auto (70% of default limit, clamped to VBIOS [min, default])
    int64_t prefill_min_tokens = 512;      // lift cap in auto mode when prefill chunk >= this many tokens
    int batch_min_slots = 16;              // lift cap in auto mode when active batch slots >= this
    uint64_t batch_cooldown_ms = 500;      // hold uncapped after high-batch burst drops below batch_min_slots
    uint32_t thermal_soft_c = 80;          // auto mode thermal ceiling (re-cap at >= soft_c, release at <= soft_c - 4)
    uint32_t thermal_hysteresis_c = 4;
    bool install_signal_handlers = true;
    bool trace_log = false;
};

/// Injectable NVML-shaped driver vtable (allows deterministic unit tests with no GPU or root).
struct PowerEcuDriver {
    void* ctx = nullptr;
    bool (*init)(void* ctx) = nullptr;
    void (*shutdown)(void* ctx) = nullptr;
    int (*device_count)(void* ctx) = nullptr;
    bool (*get_name)(void* ctx, int dev, char* buf, size_t cap) = nullptr;
    bool (*get_power_limits_mw)(void* ctx, int dev, uint32_t* cur_mw, uint32_t* def_mw,
                                uint32_t* min_mw, uint32_t* max_mw) = nullptr;
    bool (*get_max_sm_mhz)(void* ctx, int dev, uint32_t* max_mhz) = nullptr;
    bool (*get_temp_c)(void* ctx, int dev, uint32_t* temp_c) = nullptr;
    // Returns 0 on success, 4 on NVML_ERROR_NO_PERMISSION, or another non-zero NVML error code.
    int (*set_power_limit_mw)(void* ctx, int dev, uint32_t mw) = nullptr;
    int (*set_locked_sm_mhz)(void* ctx, int dev, uint32_t min_mhz, uint32_t max_mhz) = nullptr;
    int (*reset_locked_clocks)(void* ctx, int dev) = nullptr;
    uint64_t (*now_ms)(void* ctx) = nullptr;
};

struct PowerEcuStats {
    bool active = false;
    bool nvml_loaded = false;
    bool nvml_writable = false;
    bool restored = false;
    PowerMode mode = PowerMode::Full;
    PowerPhase phase = PowerPhase::Uncapped;
    uint32_t eco_sm_mhz = 0;
    uint32_t eco_power_mw = 0;
    uint64_t transitions = 0;
    uint64_t prefill_lifts = 0;
    uint64_t batch_lifts = 0;
    uint64_t thermal_clamps = 0;
    uint64_t permission_errors = 0;
};

class PowerEcu {
public:
    PowerEcu() = default;
    ~PowerEcu();

    PowerEcu(const PowerEcu&) = delete;
    PowerEcu& operator=(const PowerEcu&) = delete;

    static PowerEcu& global() noexcept;

    /// Parse "full", "auto", "eco" (case-insensitive). Returns false on unknown input.
    static bool parse_mode(const char* s, PowerMode* out) noexcept;
    /// Resolve mode with precedence: CLI > env > Full. Sets *valid_out = false on bad text.
    static PowerMode resolve_mode(const char* cli_value, const char* env_value, bool* valid_out = nullptr) noexcept;
    static const char* mode_name(PowerMode m) noexcept;
    static const char* phase_name(PowerPhase p) noexcept;

    /// Populate config overrides from STRATA_POWER_ECU_* environment variables.
    static void apply_env_overrides(PowerEcuConfig& cfg) noexcept;

    /// Start the ECU. In PowerMode::Full this is a zero-cost no-op returning true.
    /// Pass custom_driver != nullptr for deterministic mock tests.
    bool start(const PowerEcuConfig& cfg, std::FILE* log = stderr, const PowerEcuDriver* custom_driver = nullptr);

    /// Unconditionally restore original power limits and unlock GPU clocks, then shut down NVML.
    /// Safe to call multiple times (idempotent).
    void restore_and_shutdown(std::FILE* log = stderr) noexcept;

    /// Fast-path hook called before a decode window with active_slots concurrent requests.
    /// When mode == Full or steady-state phase is unchanged, executes a single relaxed atomic load.
    inline void on_decode_step(int active_slots) noexcept {
        if (!enabled_.load(std::memory_order_relaxed)) return;
        on_decode_step_slow(active_slots);
    }

    /// Hook entering/leaving a batched prompt prefill of n_tokens tokens.
    inline bool begin_prefill(int64_t n_tokens) noexcept {
        if (!enabled_.load(std::memory_order_relaxed)) return false;
        return begin_prefill_slow(n_tokens);
    }

    inline void end_prefill() noexcept {
        if (!enabled_.load(std::memory_order_relaxed)) return;
        end_prefill_slow();
    }

    /// RAII guard for Prefill::run(): lifts cap when n_tokens >= prefill_min_tokens in auto mode,
    /// and re-engages decode cap unconditionally when the scope exits.
    class PrefillScope {
    public:
        explicit PrefillScope(int64_t n_tokens, PowerEcu* ecu = &PowerEcu::global()) noexcept
            : ecu_(ecu), active_(false) {
            if (ecu_ != nullptr && ecu_->enabled_.load(std::memory_order_relaxed)) {
                active_ = ecu_->begin_prefill_slow(n_tokens);
            }
        }
        ~PrefillScope() {
            if (active_) ecu_->end_prefill_slow();
        }
        PrefillScope(const PrefillScope&) = delete;
        PrefillScope& operator=(const PrefillScope&) = delete;
    private:
        PowerEcu* ecu_;
        bool active_;
    };

    PowerEcuStats stats() const noexcept;
    bool is_enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

private:
    struct DeviceState {
        int index = 0;
        std::string name;
        uint32_t orig_power_mw = 0;
        uint32_t default_power_mw = 0;
        uint32_t min_power_mw = 0;
        uint32_t max_power_mw = 0;
        uint32_t max_sm_mhz = 0;
        uint32_t eco_power_mw = 0;
        uint32_t eco_sm_mhz = 0;
        bool modified = false;
    };

    void on_decode_step_slow(int active_slots) noexcept;
    bool begin_prefill_slow(int64_t n_tokens) noexcept;
    void end_prefill_slow() noexcept;
    void evaluate_locked(uint64_t now, const char* reason) noexcept;
    void apply_phase_locked(PowerPhase target, const char* reason) noexcept;
    bool check_thermal_clamp_locked(uint64_t now) noexcept;
    void restore_devices_locked(std::FILE* log) noexcept;

    std::atomic<bool> enabled_{false};
    std::atomic<int> phase_atomic_{static_cast<int>(PowerPhase::Uncapped)};
    std::atomic<int> prefill_depth_{0};

    mutable std::mutex mu_;
    PowerEcuConfig cfg_;
    PowerEcuDriver drv_;
    bool owns_nvml_driver_ = false;
    bool nvml_loaded_ = false;
    bool nvml_writable_ = false;
    bool permission_warned_ = false;
    bool restored_ = false;
    bool thermal_clamped_ = false;
    int last_batch_slots_ = 1;
    uint64_t batch_burst_until_ms_ = 0;
    uint64_t last_thermal_poll_ms_ = 0;
    PowerPhase phase_ = PowerPhase::Uncapped;
    std::FILE* log_ = stderr;

    std::vector<DeviceState> devs_;
    uint64_t transitions_ = 0;
    uint64_t prefill_lifts_ = 0;
    uint64_t batch_lifts_ = 0;
    uint64_t thermal_clamps_ = 0;
    uint64_t permission_errors_ = 0;
};

}  // namespace strata::platform
