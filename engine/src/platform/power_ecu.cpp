// strata/platform/power_ecu.cpp - Adaptive Power / Thermal ECU (#9060).
//
// Dynamic NVML loader (zero hard NVML build dependency) with RAII + signal-handler restoration.
// Phase-switching and thermal-hysteresis policy adapted from MIT-licensed
// PcificLtd/perence (adaptive_ecu.rs).
#include "strata/platform/power_ecu.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__linux__)
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::platform {

namespace {

constexpr int kNvmlSuccess = 0;
constexpr int kNvmlErrorNotSupported = 3;
constexpr int kNvmlErrorNoPermission = 4;
constexpr int kNvmlClockGraphics = 0;
constexpr int kNvmlTemperatureGpu = 0;
constexpr uint32_t kMinLockClockMhz = 210;
constexpr uint64_t kThermalPollIntervalMs = 250;

uint64_t steady_clock_ms(void*) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

bool env_u64(const char* name, uint64_t lo, uint64_t hi, uint64_t* out) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    char* end = nullptr;
    const unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || x < lo || x > hi) return false;
    *out = static_cast<uint64_t>(x);
    return true;
}

bool env_bool(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

uint32_t round_to_step(uint32_t v, uint32_t step) noexcept {
    if (step == 0) return v;
    return ((v + step / 2) / step) * step;
}

// ---- Dynamic NVML driver (Linux dlopen / Windows LoadLibraryExA / stub elsewhere) ----

struct DynamicNvml {
#if defined(__linux__)
    void* lib = nullptr;
#elif defined(_WIN32)
    HMODULE lib = nullptr;
#endif
    bool inited = false;
    std::vector<void*> handles;

    using FnInit = int (*)();
    using FnShutdown = int (*)();
    using FnGetCount = int (*)(unsigned int*);
    using FnGetHandle = int (*)(unsigned int, void**);
    using FnGetName = int (*)(void*, char*, unsigned int);
    using FnGetU32 = int (*)(void*, unsigned int*);
    using FnGetConstraints = int (*)(void*, unsigned int*, unsigned int*);
    using FnGetClock = int (*)(void*, int, unsigned int*);
    using FnGetTemp = int (*)(void*, int, unsigned int*);
    using FnSetU32 = int (*)(void*, unsigned int);
    using FnSetLockedClocks = int (*)(void*, unsigned int, unsigned int);
    using FnResetLockedClocks = int (*)(void*);

    FnInit fn_init = nullptr;
    FnShutdown fn_shutdown = nullptr;
    FnGetCount fn_get_count = nullptr;
    FnGetHandle fn_get_handle = nullptr;
    FnGetName fn_get_name = nullptr;
    FnGetU32 fn_get_pl = nullptr;
    FnGetU32 fn_get_pl_def = nullptr;
    FnGetConstraints fn_get_pl_bounds = nullptr;
    FnGetClock fn_get_max_clk = nullptr;
    FnGetTemp fn_get_temp = nullptr;
    FnSetU32 fn_set_pl = nullptr;
    FnSetLockedClocks fn_set_lgc = nullptr;
    FnResetLockedClocks fn_reset_lgc = nullptr;

    template <typename Fn>
    void load_sym(Fn& out, const char* name) noexcept {
#if defined(__linux__)
        out = lib ? reinterpret_cast<Fn>(dlsym(lib, name)) : nullptr;
#elif defined(_WIN32)
        out = lib ? reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(lib, name))) : nullptr;
#else
        (void) name;
        out = nullptr;
#endif
    }

    bool open_and_init() noexcept {
        if (inited) return true;
#if defined(__linux__)
        lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) return false;
#elif defined(_WIN32)
        lib = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) lib = LoadLibraryA("nvml.dll");
        if (!lib) return false;
#else
        return false;
#endif
        load_sym(fn_init, "nvmlInit_v2");
        if (!fn_init) load_sym(fn_init, "nvmlInit");
        load_sym(fn_shutdown, "nvmlShutdown");
        load_sym(fn_get_count, "nvmlDeviceGetCount_v2");
        if (!fn_get_count) load_sym(fn_get_count, "nvmlDeviceGetCount");
        load_sym(fn_get_handle, "nvmlDeviceGetHandleByIndex_v2");
        if (!fn_get_handle) load_sym(fn_get_handle, "nvmlDeviceGetHandleByIndex");
        load_sym(fn_get_name, "nvmlDeviceGetName");
        load_sym(fn_get_pl, "nvmlDeviceGetPowerManagementLimit");
        load_sym(fn_get_pl_def, "nvmlDeviceGetPowerManagementDefaultLimit");
        load_sym(fn_get_pl_bounds, "nvmlDeviceGetPowerManagementLimitConstraints");
        load_sym(fn_get_max_clk, "nvmlDeviceGetMaxClockInfo");
        load_sym(fn_get_temp, "nvmlDeviceGetTemperature");
        load_sym(fn_set_pl, "nvmlDeviceSetPowerManagementLimit");
        load_sym(fn_set_lgc, "nvmlDeviceSetGpuLockedClocks");
        load_sym(fn_reset_lgc, "nvmlDeviceResetGpuLockedClocks");

        if (!fn_init || !fn_shutdown || !fn_get_count || !fn_get_handle) {
            close_lib();
            return false;
        }
        if (fn_init() != kNvmlSuccess) {
            close_lib();
            return false;
        }
        inited = true;
        unsigned int count = 0;
        if (fn_get_count(&count) == kNvmlSuccess && count > 0 && count <= 64) {
            handles.assign(count, nullptr);
            for (unsigned int i = 0; i < count; ++i) {
                void* h = nullptr;
                if (fn_get_handle(i, &h) == kNvmlSuccess) handles[i] = h;
            }
        }
        return true;
    }

    void* dev_handle(int dev) const noexcept {
        if (dev < 0 || static_cast<size_t>(dev) >= handles.size()) return nullptr;
        return handles[static_cast<size_t>(dev)];
    }

    void close_lib() noexcept {
        handles.clear();
        if (inited && fn_shutdown) {
            (void) fn_shutdown();
            inited = false;
        }
#if defined(__linux__)
        if (lib) {
            dlclose(lib);
            lib = nullptr;
        }
#elif defined(_WIN32)
        if (lib) {
            FreeLibrary(lib);
            lib = nullptr;
        }
#endif
    }
};

DynamicNvml& dynamic_nvml_singleton() noexcept {
    static DynamicNvml inst;
    return inst;
}

bool nvml_init_cb(void* ctx) {
    return static_cast<DynamicNvml*>(ctx)->open_and_init();
}

void nvml_shutdown_cb(void* ctx) {
    static_cast<DynamicNvml*>(ctx)->close_lib();
}

int nvml_count_cb(void* ctx) {
    return static_cast<int>(static_cast<DynamicNvml*>(ctx)->handles.size());
}

bool nvml_name_cb(void* ctx, int dev, char* buf, size_t cap) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_get_name || cap == 0) return false;
    return n->fn_get_name(h, buf, static_cast<unsigned int>(cap)) == kNvmlSuccess;
}

bool nvml_limits_cb(void* ctx, int dev, uint32_t* cur_mw, uint32_t* def_mw, uint32_t* min_mw, uint32_t* max_mw) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h) return false;
    unsigned int cur = 0, def = 0, lo = 0, hi = 0;
    bool ok = false;
    if (n->fn_get_pl && n->fn_get_pl(h, &cur) == kNvmlSuccess) ok = true;
    if (n->fn_get_pl_def && n->fn_get_pl_def(h, &def) == kNvmlSuccess) ok = true;
    if (n->fn_get_pl_bounds && n->fn_get_pl_bounds(h, &lo, &hi) == kNvmlSuccess) ok = true;
    if (def == 0) def = cur;
    if (cur == 0) cur = def;
    if (lo == 0) lo = cur;
    if (hi == 0) hi = std::max(cur, def);
    if (cur_mw) *cur_mw = cur;
    if (def_mw) *def_mw = def;
    if (min_mw) *min_mw = lo;
    if (max_mw) *max_mw = hi;
    return ok;
}

bool nvml_max_sm_cb(void* ctx, int dev, uint32_t* max_mhz) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_get_max_clk) return false;
    unsigned int m = 0;
    if (n->fn_get_max_clk(h, kNvmlClockGraphics, &m) != kNvmlSuccess) return false;
    if (max_mhz) *max_mhz = m;
    return m > 0;
}

bool nvml_temp_cb(void* ctx, int dev, uint32_t* temp_c) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_get_temp) return false;
    unsigned int t = 0;
    if (n->fn_get_temp(h, kNvmlTemperatureGpu, &t) != kNvmlSuccess) return false;
    if (temp_c) *temp_c = t;
    return true;
}

int nvml_set_pl_cb(void* ctx, int dev, uint32_t mw) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_set_pl) return kNvmlErrorNotSupported;
    return n->fn_set_pl(h, mw);
}

int nvml_set_lgc_cb(void* ctx, int dev, uint32_t min_mhz, uint32_t max_mhz) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_set_lgc) return kNvmlErrorNotSupported;
    return n->fn_set_lgc(h, min_mhz, max_mhz);
}

int nvml_reset_lgc_cb(void* ctx, int dev) {
    auto* n = static_cast<DynamicNvml*>(ctx);
    void* h = n->dev_handle(dev);
    if (!h || !n->fn_reset_lgc) return kNvmlErrorNotSupported;
    return n->fn_reset_lgc(h);
}

PowerEcuDriver make_default_nvml_driver() noexcept {
    PowerEcuDriver d{};
    d.ctx = &dynamic_nvml_singleton();
    d.init = nvml_init_cb;
    d.shutdown = nvml_shutdown_cb;
    d.device_count = nvml_count_cb;
    d.get_name = nvml_name_cb;
    d.get_power_limits_mw = nvml_limits_cb;
    d.get_max_sm_mhz = nvml_max_sm_cb;
    d.get_temp_c = nvml_temp_cb;
    d.set_power_limit_mw = nvml_set_pl_cb;
    d.set_locked_sm_mhz = nvml_set_lgc_cb;
    d.reset_locked_clocks = nvml_reset_lgc_cb;
    d.now_ms = steady_clock_ms;
    return d;
}

// ---- Signal & atexit restoration guard (global ECU instance only) ----

std::atomic<bool> g_atexit_installed{false};

void atexit_restore_global() {
    PowerEcu::global().restore_and_shutdown(stderr);
}

#if defined(__linux__)
int g_ecu_sig_pipe[2] = {-1, -1};
std::atomic<bool> g_ecu_sig_installed{false};

void ecu_sig_handler(int sig) {
    const unsigned char b = static_cast<unsigned char>(sig & 0xff);
    if (g_ecu_sig_pipe[1] >= 0) {
        const ssize_t r = write(g_ecu_sig_pipe[1], &b, 1);
        (void) r;
    }
}

void install_signal_watchdog() {
    bool expected = false;
    if (!g_ecu_sig_installed.compare_exchange_strong(expected, true)) return;
    if (pipe2(g_ecu_sig_pipe, O_CLOEXEC) != 0) return;
    std::thread([] {
        unsigned char b = 0;
        for (;;) {
            const ssize_t n = read(g_ecu_sig_pipe[0], &b, 1);
            if (n == 1) {
                const int sig = static_cast<int>(b);
                PowerEcu::global().restore_and_shutdown(stderr);
                std::fflush(stderr);
                std::fflush(stdout);
                signal(sig, SIG_DFL);
                raise(sig);
                _exit(128 + sig);
            }
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return;
        }
    }).detach();
    for (int sig : {SIGTERM, SIGINT, SIGHUP}) {
        struct sigaction old{};
        if (sigaction(sig, nullptr, &old) != 0 || (old.sa_flags & SA_SIGINFO) || old.sa_handler != SIG_DFL) continue;
        struct sigaction sa{};
        sa.sa_handler = ecu_sig_handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESTART;
        (void) sigaction(sig, &sa, nullptr);
    }
}
#elif defined(_WIN32)
std::atomic<bool> g_ecu_ctrl_installed{false};

BOOL WINAPI ecu_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        PowerEcu::global().restore_and_shutdown(stderr);
    }
    return FALSE;  // chain to default termination handler
}

void install_signal_watchdog() {
    bool expected = false;
    if (!g_ecu_ctrl_installed.compare_exchange_strong(expected, true)) return;
    (void) SetConsoleCtrlHandler(ecu_console_ctrl_handler, TRUE);
}
#else
void install_signal_watchdog() {}
#endif

}  // namespace

PowerEcu& PowerEcu::global() noexcept {
    static PowerEcu inst;
    return inst;
}

PowerEcu::~PowerEcu() {
    restore_and_shutdown(log_);
}

bool PowerEcu::parse_mode(const char* s, PowerMode* out) noexcept {
    if (!s || !*s) return false;
    std::string lo;
    for (const char* p = s; *p; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p)))
            lo.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (lo == "full" || lo == "off" || lo == "0") {
        if (out) *out = PowerMode::Full;
        return true;
    }
    if (lo == "auto") {
        if (out) *out = PowerMode::Auto;
        return true;
    }
    if (lo == "eco") {
        if (out) *out = PowerMode::Eco;
        return true;
    }
    return false;
}

PowerMode PowerEcu::resolve_mode(const char* cli_value, const char* env_value, bool* valid_out) noexcept {
    if (valid_out) *valid_out = true;
    PowerMode m = PowerMode::Full;
    if (cli_value && *cli_value) {
        if (parse_mode(cli_value, &m)) return m;
        if (valid_out) *valid_out = false;
        return PowerMode::Full;
    }
    if (env_value && *env_value) {
        if (parse_mode(env_value, &m)) return m;
        if (valid_out) *valid_out = false;
        return PowerMode::Full;
    }
    return PowerMode::Full;
}

const char* PowerEcu::mode_name(PowerMode m) noexcept {
    switch (m) {
        case PowerMode::Full: return "full";
        case PowerMode::Auto: return "auto";
        case PowerMode::Eco:  return "eco";
    }
    return "full";
}

const char* PowerEcu::phase_name(PowerPhase p) noexcept {
    return p == PowerPhase::DecodeCapped ? "decode_capped" : "uncapped";
}

void PowerEcu::apply_env_overrides(PowerEcuConfig& cfg) noexcept {
    uint64_t v = 0;
    if (env_u64("STRATA_POWER_ECU_DECODE_SM_MHZ", 210, 4000, &v)) cfg.decode_sm_mhz = static_cast<uint32_t>(v);
    if (env_u64("STRATA_POWER_ECU_DECODE_WATTS", 50, 1000, &v)) cfg.decode_watts = static_cast<uint32_t>(v);
    if (env_u64("STRATA_POWER_ECU_PREFILL_MIN_TOKENS", 1, 1048576, &v)) cfg.prefill_min_tokens = static_cast<int64_t>(v);
    if (env_u64("STRATA_POWER_ECU_BATCH_MIN_SLOTS", 2, 1024, &v)) cfg.batch_min_slots = static_cast<int>(v);
    if (env_u64("STRATA_POWER_ECU_COOLDOWN_MS", 0, 60000, &v)) cfg.batch_cooldown_ms = v;
    if (env_u64("STRATA_POWER_ECU_THERMAL_C", 50, 100, &v)) cfg.thermal_soft_c = static_cast<uint32_t>(v);
    if (env_bool("STRATA_POWER_ECU_LOG") || env_bool("STRATA_TRACE")) cfg.trace_log = true;
}

bool PowerEcu::start(const PowerEcuConfig& cfg, std::FILE* log, const PowerEcuDriver* custom_driver) {
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled_.load(std::memory_order_relaxed)) {
        restore_devices_locked(log ? log : log_);
        enabled_.store(false, std::memory_order_relaxed);
    }

    cfg_ = cfg;
    log_ = log;
    devs_.clear();
    transitions_ = 0;
    prefill_lifts_ = 0;
    batch_lifts_ = 0;
    thermal_clamps_ = 0;
    permission_errors_ = 0;
    permission_warned_ = false;
    nvml_loaded_ = false;
    nvml_writable_ = false;
    restored_ = false;
    thermal_clamped_ = false;
    last_batch_slots_ = 1;
    batch_burst_until_ms_ = 0;
    last_thermal_poll_ms_ = 0;
    prefill_depth_.store(0, std::memory_order_relaxed);
    phase_ = PowerPhase::Uncapped;
    phase_atomic_.store(static_cast<int>(phase_), std::memory_order_relaxed);

    if (cfg_.mode == PowerMode::Full) {
        return true;
    }

    if (custom_driver != nullptr) {
        drv_ = *custom_driver;
        owns_nvml_driver_ = false;
    } else {
        drv_ = make_default_nvml_driver();
        owns_nvml_driver_ = true;
    }
    if (!drv_.now_ms) drv_.now_ms = steady_clock_ms;

    if (!drv_.init || !drv_.init(drv_.ctx)) {
        if (log_) {
            std::fprintf(log_, "strata power_ecu: mode=%s requested, but NVML (libnvidia-ml) is unavailable on this platform; leaving GPU power unmodified\n",
                         mode_name(cfg_.mode));
        }
        return false;
    }
    nvml_loaded_ = true;

    const int total_devs = drv_.device_count ? drv_.device_count(drv_.ctx) : 0;
    if (total_devs <= 0) {
        if (log_) std::fprintf(log_, "strata power_ecu: NVML found 0 devices; disabled\n");
        if (drv_.shutdown) drv_.shutdown(drv_.ctx);
        nvml_loaded_ = false;
        return false;
    }

    std::vector<int> targets = cfg_.gpu_indices;
    if (targets.empty()) targets.push_back(0);

    for (int idx : targets) {
        if (idx < 0 || idx >= total_devs) continue;
        DeviceState ds{};
        ds.index = idx;
        char namebuf[96] = "NVIDIA GPU";
        if (drv_.get_name) drv_.get_name(drv_.ctx, idx, namebuf, sizeof(namebuf));
        ds.name = namebuf;
        if (drv_.get_power_limits_mw) {
            drv_.get_power_limits_mw(drv_.ctx, idx, &ds.orig_power_mw, &ds.default_power_mw,
                                     &ds.min_power_mw, &ds.max_power_mw);
        }
        if (drv_.get_max_sm_mhz) {
            drv_.get_max_sm_mhz(drv_.ctx, idx, &ds.max_sm_mhz);
        }

        // Compute decode eco SM clock cap (~68% of boost ceiling, 2100 MHz on RTX 5090 3090 MHz).
        if (ds.max_sm_mhz > kMinLockClockMhz) {
            uint32_t sm_target = cfg_.decode_sm_mhz > 0
                                     ? cfg_.decode_sm_mhz
                                     : round_to_step(static_cast<uint32_t>(ds.max_sm_mhz * 0.68), 15);
            sm_target = std::clamp(sm_target, std::min<uint32_t>(600, ds.max_sm_mhz), ds.max_sm_mhz);
            ds.eco_sm_mhz = sm_target;
        }
        // Compute decode eco power limit clamped to hardware VBIOS [min_power_mw, default_power_mw].
        if (ds.default_power_mw > 0 && ds.min_power_mw > 0) {
            uint32_t ref_mw = ds.orig_power_mw > 0 ? ds.orig_power_mw : ds.default_power_mw;
            uint32_t p_target = cfg_.decode_watts > 0
                                    ? cfg_.decode_watts * 1000u
                                    : (static_cast<uint32_t>(ds.default_power_mw * 0.70) / 5000u) * 5000u;
            uint32_t hi = std::max(ds.min_power_mw, ref_mw);
            ds.eco_power_mw = std::clamp(p_target, ds.min_power_mw, hi);
        }
        devs_.push_back(std::move(ds));
    }

    if (devs_.empty()) {
        if (drv_.shutdown) drv_.shutdown(drv_.ctx);
        nvml_loaded_ = false;
        return false;
    }

    if (this == &PowerEcu::global()) {
        bool expected = false;
        if (g_atexit_installed.compare_exchange_strong(expected, true)) {
            std::atexit(atexit_restore_global);
        }
        if (cfg_.install_signal_handlers && owns_nvml_driver_) {
            install_signal_watchdog();
        }
    }

    // Engage initial decode-capped profile immediately (for both eco and auto).
    nvml_writable_ = true;  // optimistic until first write returns NO_PERMISSION
    enabled_.store(true, std::memory_order_release);
    apply_phase_locked(PowerPhase::DecodeCapped, "startup");

    if (log_) {
        const auto& d0 = devs_[0];
        std::fprintf(log_,
                     "strata power_ecu: mode=%s gpu=%d (%s) eco_sm=%u MHz (max %u MHz) "
                     "eco_pl=%.0f W (orig %.0f W, vbios [%.0f..%.0f] W) prefill_lift>=%lld tok "
                     "batch_lift>=%d slots thermal_soft=%u C writable=%s\n",
                     mode_name(cfg_.mode), d0.index, d0.name.c_str(), d0.eco_sm_mhz, d0.max_sm_mhz,
                     d0.eco_power_mw / 1000.0, d0.orig_power_mw / 1000.0,
                     d0.min_power_mw / 1000.0, d0.max_power_mw / 1000.0,
                     static_cast<long long>(cfg_.prefill_min_tokens), cfg_.batch_min_slots,
                     cfg_.thermal_soft_c, nvml_writable_ ? "yes" : "no(trace-only)");
    }
    return true;
}

void PowerEcu::restore_devices_locked(std::FILE* log) noexcept {
    if (restored_ || !nvml_loaded_) return;
    bool any_modified = false;
    for (auto& ds : devs_) {
        if (!ds.modified) continue;
        any_modified = true;
        if (drv_.reset_locked_clocks) (void) drv_.reset_locked_clocks(drv_.ctx, ds.index);
        if (drv_.set_power_limit_mw && ds.orig_power_mw > 0) {
            (void) drv_.set_power_limit_mw(drv_.ctx, ds.index, ds.orig_power_mw);
        }
        ds.modified = false;
    }
    phase_ = PowerPhase::Uncapped;
    phase_atomic_.store(static_cast<int>(phase_), std::memory_order_relaxed);
    restored_ = true;
    if (log && (any_modified || cfg_.trace_log)) {
        std::fprintf(log,
                     "strata power_ecu: restored GPU power/clocks on exit (mode=%s transitions=%llu "
                     "prefill_lifts=%llu batch_lifts=%llu thermal_clamps=%llu)\n",
                     mode_name(cfg_.mode),
                     static_cast<unsigned long long>(transitions_),
                     static_cast<unsigned long long>(prefill_lifts_),
                     static_cast<unsigned long long>(batch_lifts_),
                     static_cast<unsigned long long>(thermal_clamps_));
    }
}

void PowerEcu::restore_and_shutdown(std::FILE* log) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    enabled_.store(false, std::memory_order_release);
    if (nvml_loaded_) {
        restore_devices_locked(log ? log : log_);
        if (drv_.shutdown) drv_.shutdown(drv_.ctx);
        nvml_loaded_ = false;
    }
}

bool PowerEcu::check_thermal_clamp_locked(uint64_t now) noexcept {
    if (cfg_.thermal_soft_c == 0 || !drv_.get_temp_c) return thermal_clamped_;
    if (last_thermal_poll_ms_ != 0 && now >= last_thermal_poll_ms_ &&
        (now - last_thermal_poll_ms_) < kThermalPollIntervalMs) {
        return thermal_clamped_;
    }
    last_thermal_poll_ms_ = now;
    uint32_t max_t = 0;
    for (const auto& ds : devs_) {
        uint32_t t = 0;
        if (drv_.get_temp_c(drv_.ctx, ds.index, &t) && t > max_t) max_t = t;
    }
    if (!thermal_clamped_ && max_t >= cfg_.thermal_soft_c) {
        thermal_clamped_ = true;
        ++thermal_clamps_;
    } else if (thermal_clamped_ && max_t + cfg_.thermal_hysteresis_c <= cfg_.thermal_soft_c) {
        thermal_clamped_ = false;
    }
    return thermal_clamped_;
}

void PowerEcu::apply_phase_locked(PowerPhase target, const char* reason) noexcept {
    if (target == phase_ && transitions_ > 0) return;

    const bool want_cap = (target == PowerPhase::DecodeCapped);
    bool any_ok = false;
    bool all_perm_denied = true;

    for (auto& ds : devs_) {
        int rc_clk = kNvmlErrorNotSupported;
        int rc_pl = kNvmlErrorNotSupported;

        if (want_cap) {
            if (drv_.set_locked_sm_mhz && ds.eco_sm_mhz > 0) {
                rc_clk = drv_.set_locked_sm_mhz(drv_.ctx, ds.index, kMinLockClockMhz, ds.eco_sm_mhz);
            }
            if (drv_.set_power_limit_mw && ds.eco_power_mw > 0 && ds.eco_power_mw < ds.orig_power_mw) {
                rc_pl = drv_.set_power_limit_mw(drv_.ctx, ds.index, ds.eco_power_mw);
            }
        } else {
            if (drv_.reset_locked_clocks) {
                rc_clk = drv_.reset_locked_clocks(drv_.ctx, ds.index);
            }
            if (drv_.set_power_limit_mw && ds.orig_power_mw > 0) {
                rc_pl = drv_.set_power_limit_mw(drv_.ctx, ds.index, ds.orig_power_mw);
            }
        }

        if (rc_clk == kNvmlSuccess || rc_pl == kNvmlSuccess) {
            any_ok = true;
            all_perm_denied = false;
            if (want_cap) ds.modified = true;
        } else {
            if (rc_clk != kNvmlErrorNoPermission && rc_pl != kNvmlErrorNoPermission) {
                all_perm_denied = false;
            }
            if (rc_clk == kNvmlErrorNoPermission || rc_pl == kNvmlErrorNoPermission) {
                ++permission_errors_;
            }
        }
    }

    if (!any_ok && all_perm_denied) {
        nvml_writable_ = false;
        if (!permission_warned_ && log_) {
            permission_warned_ = true;
            std::fprintf(log_,
                         "strata power_ecu: NVML returned NO_PERMISSION (unprivileged container or non-admin user); "
                         "power/clock writes skipped, phase state machine remains active in trace-only mode\n");
        }
    }

    phase_ = target;
    phase_atomic_.store(static_cast<int>(phase_), std::memory_order_release);
    ++transitions_;

    if (cfg_.trace_log && log_) {
        std::fprintf(log_, "strata power_ecu: transition #%llu -> %s (reason=%s, prefill_depth=%d, batch_slots=%d, thermal_clamp=%d, writable=%d)\n",
                     static_cast<unsigned long long>(transitions_),
                     phase_name(target),
                     reason ? reason : "",
                     prefill_depth_.load(std::memory_order_relaxed),
                     last_batch_slots_,
                     thermal_clamped_ ? 1 : 0,
                     nvml_writable_ ? 1 : 0);
    }
}

void PowerEcu::evaluate_locked(uint64_t now, const char* reason) noexcept {
    if (cfg_.mode == PowerMode::Full) return;
    if (cfg_.mode == PowerMode::Eco) {
        apply_phase_locked(PowerPhase::DecodeCapped, reason);
        return;
    }

    // PowerMode::Auto
    const bool thermal_clamp = check_thermal_clamp_locked(now);
    const bool in_prefill_burst = prefill_depth_.load(std::memory_order_relaxed) > 0;
    const bool in_batch_burst = (last_batch_slots_ >= cfg_.batch_min_slots) ||
                                (batch_burst_until_ms_ != 0 && now < batch_burst_until_ms_);

    PowerPhase desired = PowerPhase::DecodeCapped;
    const char* why = reason;
    if (thermal_clamp) {
        desired = PowerPhase::DecodeCapped;
        why = "thermal_clamp";
    } else if (in_prefill_burst) {
        desired = PowerPhase::Uncapped;
    } else if (in_batch_burst) {
        desired = PowerPhase::Uncapped;
    }

    if (desired != phase_) {
        if (desired == PowerPhase::Uncapped) {
            if (in_prefill_burst) ++prefill_lifts_;
            else if (in_batch_burst) ++batch_lifts_;
        }
        apply_phase_locked(desired, why);
    }
}

void PowerEcu::on_decode_step_slow(int active_slots) noexcept {
    if (cfg_.mode != PowerMode::Auto) return;
    const int slots = active_slots < 1 ? 1 : active_slots;

    // Fast path: steady-state BW-bound decode (B < batch_min_slots) already capped with no active prefill.
    const bool currently_capped = (phase_atomic_.load(std::memory_order_relaxed) == static_cast<int>(PowerPhase::DecodeCapped));
    if (currently_capped && slots < cfg_.batch_min_slots && prefill_depth_.load(std::memory_order_relaxed) == 0) {
        return;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed)) return;
    const uint64_t now = drv_.now_ms ? drv_.now_ms(drv_.ctx) : 0;
    last_batch_slots_ = slots;
    if (slots >= cfg_.batch_min_slots) {
        batch_burst_until_ms_ = now + cfg_.batch_cooldown_ms;
    }
    evaluate_locked(now, slots >= cfg_.batch_min_slots ? "batch_burst" : "decode_bw");
}

bool PowerEcu::begin_prefill_slow(int64_t n_tokens) noexcept {
    if (cfg_.mode != PowerMode::Auto) return false;
    if (n_tokens < cfg_.prefill_min_tokens) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed)) return false;
    prefill_depth_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t now = drv_.now_ms ? drv_.now_ms(drv_.ctx) : 0;
    evaluate_locked(now, "prefill_enter");
    return true;
}

void PowerEcu::end_prefill_slow() noexcept {
    if (cfg_.mode != PowerMode::Auto) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed)) return;
    const int cur = prefill_depth_.load(std::memory_order_relaxed);
    if (cur <= 0) return;
    prefill_depth_.store(cur - 1, std::memory_order_relaxed);
    const uint64_t now = drv_.now_ms ? drv_.now_ms(drv_.ctx) : 0;
    evaluate_locked(now, "prefill_exit");
}

PowerEcuStats PowerEcu::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    PowerEcuStats s{};
    s.active = enabled_.load(std::memory_order_relaxed);
    s.nvml_loaded = nvml_loaded_;
    s.nvml_writable = nvml_writable_;
    s.restored = restored_;
    s.mode = cfg_.mode;
    s.phase = phase_;
    if (!devs_.empty()) {
        s.eco_sm_mhz = devs_[0].eco_sm_mhz;
        s.eco_power_mw = devs_[0].eco_power_mw;
    }
    s.transitions = transitions_;
    s.prefill_lifts = prefill_lifts_;
    s.batch_lifts = batch_lifts_;
    s.thermal_clamps = thermal_clamps_;
    s.permission_errors = permission_errors_;
    return s;
}

}  // namespace strata::platform
