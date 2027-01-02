#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace strata::hy4_flash {

namespace {
bool cpu_check_finite_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_CPU_CHECK_FINITE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
int default_physical_workers() {
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw <= 2) return 1;
    return (int) std::max(1u, hw / 2u);
}
}  // namespace

struct CpuExperts::Impl {
    cpu::ExpertPool pool;
    std::mutex mutex;
    alignas(64) std::array<uint8_t, cpu::kNativeActBytes> activation{};
    std::array<cpu::NativeFmt, 16> formats{};
    std::array<cpu::ExpertJobMulti, 16> jobs{};
    alignas(64) uint8_t window_activations[kWindowTokens][cpu::kNativeActBytes]{};
    std::array<cpu::NativeFmt, kWindowEntries> window_formats{};
    std::array<cpu::ExpertJobMulti, kWindowEntries> window_jobs{};
    explicit Impl(int workers) : pool(workers > 0 ? workers : default_physical_workers(), true, true) {
        // The adaptive split uses the first CPU job to estimate execution cost.
        pool.prepare_split_multi_native();
    }
};

CpuExperts::CpuExperts(int workers) {
    if (!cpu::native_experts_available())
        throw std::runtime_error("hy4-flash CPU experts require native CPU kernels");
    impl_ = std::make_unique<Impl>(workers);
}
CpuExperts::~CpuExperts() = default;

static bool make_base_format(int gate_type, int up_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err) {
    // Native trunk/draft rows. Every plane type, width and buffer limit is checked by native_fmt,
    // with a message; nothing is silently switched to another format.
    if (!std::isfinite(clamp) || clamp < 0.f) {
        err = "hy4-flash CPU experts: invalid SwiGLU clamp"; return false;
    }
    cpu::NativeFmt f{};
    if (!cpu::native_fmt(gate_type, up_type, down_type, dim, ff, f, err)) {
        err = "hy4-flash CPU experts: " + err; return false;
    }
    f.swiglu_clamp = clamp;
    out = f;
    return true;
}

// `gpu_compatible` is kept for the callers: every CPU expert row quantises its activations by rule E (the GPU's own
// activation block), so there is no second mode any more.
bool CpuExperts::make_format(int gu_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err, bool /*gpu_compatible*/) {
    return make_base_format(gu_type, gu_type, down_type, dim, ff, clamp, out, err);
}

bool CpuExperts::make_format(int gate_type, int up_type, int down_type, int64_t dim, int64_t ff, float clamp,
                             cpu::NativeFmt& out, std::string& err, bool /*gpu_compatible*/) {
    return make_base_format(gate_type, up_type, down_type, dim, ff, clamp, out, err);
}

static bool validate_layer(const cpu::NativeFmt& layer, cpu::NativeFmt& f, std::string& err) {
    if (!make_base_format(layer.gu_type, layer.effective_up_type(), layer.d_type, layer.n_embd, layer.n_ff,
                          layer.swiglu_clamp, f, err)) return false;
    // The adapter accepts the unrotated native hy4-flash layout, not a hidden Hadamard/scaled variant.
    if (layer.had_gu || layer.had_d) {
        err = "hy4-flash CPU experts: rotated/scaled layouts are unsupported"; return false;
    }
    return true;
}

bool CpuExperts::compute(const cpu::NativeFmt& layer,
                         const uint8_t* const gates[16], const uint8_t* const ups[16],
                         const uint8_t* const downs[16], const int* ranks, int count,
                         const float* input, float* parts, std::string& err) {
    if (count < 0 || count > 16) { err = "hy4-flash CPU experts: count must be in [0,16]"; return false; }
    if (count == 0) return true;
    if (!gates || !ups || !downs || !ranks || !input || !parts) {
        err = "hy4-flash CPU experts: null batch argument"; return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    unsigned seen = 0;
    for (int j = 0; j < count; ++j) {
        if (ranks[j] < 0 || ranks[j] >= 16 || (seen & (1u << ranks[j])) ||
            !gates[j] || !ups[j] || !downs[j]) {
            err = "hy4-flash CPU experts: invalid/duplicate rank or null weight plane"; return false;
        }
        seen |= 1u << ranks[j];
    }
    if (cpu_check_finite_enabled()) {
        for (int64_t i = 0; i < f.n_embd; ++i)
            if (!std::isfinite(input[i])) { err = "hy4-flash CPU experts: non-finite input"; return false; }
    }
    try {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        cpu::native_quant_act(f, input, impl_->activation.data());
        for (int j = 0; j < count; ++j) {
            auto& fmt = impl_->formats[j];
            fmt = f;
            fmt.gate_data = gates[j]; fmt.up_data = ups[j]; fmt.down_data = downs[j];
            auto& job = impl_->jobs[j];
            job = cpu::ExpertJobMulti{};
            job.blob = gates[j]; job.fmt = &fmt; job.nt = 1;
            job.nact[0] = impl_->activation.data();
            job.out[0] = parts + (size_t) ranks[j] * (size_t) f.n_embd;
        }
        impl_->pool.run_split_multi_native(f, impl_->jobs.data(), count,
                                           cpu::NativeArithmetic::WindowInvariant);
        if (cpu_check_finite_enabled()) {
            for (int j = 0; j < count; ++j)
                for (int64_t i = 0; i < f.n_embd; ++i)
                    if (!std::isfinite(parts[(size_t) ranks[j] * (size_t) f.n_embd + i])) {
                        err = "hy4-flash CPU experts: non-finite result"; return false;
                    }
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("hy4-flash CPU experts: ") + e.what(); return false;
    }
}

bool CpuExperts::compute_window(const cpu::NativeFmt& layer, const WindowJob* jobs, int count,
                                int tokens, const float* input, float* parts, std::string& err) {
    static_assert(kWindowTokens <= cpu::MAXT);
    if (!jobs || !input || !parts || tokens < 1 || tokens > kWindowTokens ||
        count < 1 || count > tokens * kWindowTopK) {
        err = "invalid CPU expert window";
        return false;
    }
    cpu::NativeFmt f{};
    if (!validate_layer(layer, f, err)) return false;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    bool quantized[kWindowTokens] = {};
    bool assigned[kWindowEntries] = {};
    for (int j = 0; j < count; ++j) {
        const auto& source = jobs[j];
        if (source.count < 1 || source.count > tokens ||
            !source.plane[0] || !source.plane[1] || !source.plane[2]) {
            err = "invalid CPU window expert";
            return false;
        }
        auto& fmt = impl_->window_formats[j];
        fmt = f;
        fmt.gate_data = source.plane[0];
        fmt.up_data = source.plane[1];
        fmt.down_data = source.plane[2];
        auto& job = impl_->window_jobs[j];
        job.fmt = &fmt;
        job.blob = fmt.gate_data;
        job.nt = source.count;
        for (int i = 0; i < source.count; ++i) {
            const int entry = source.entries[i];
            if (entry < 0 || entry >= tokens * kWindowTopK || assigned[entry]) {
                err = "invalid CPU window output rank";
                return false;
            }
            assigned[entry] = true;
            const int t = entry / kWindowTopK;
            if (!quantized[t]) {
                const float* x = input + size_t(t) * f.n_embd;
                if (cpu_check_finite_enabled()) {
                    for (int d = 0; d < f.n_embd; ++d) {
                        if (!std::isfinite(x[d])) {
                            err = "non-finite CPU window input";
                            return false;
                        }
                    }
                }
                cpu::native_quant_act(f, x, impl_->window_activations[t]);
                quantized[t] = true;
            }
            job.nact[i] = impl_->window_activations[t];
            job.out[i] = parts + size_t(entry) * f.n_embd;
        }
    }
    impl_->pool.run_split_multi_native(f, impl_->window_jobs.data(), count,
                                       cpu::NativeArithmetic::WindowInvariant);
    if (cpu_check_finite_enabled()) {
        for (int j = 0; j < count; ++j) {
            const auto& job = impl_->window_jobs[j];
            for (int i = 0; i < job.nt; ++i) {
                for (int d = 0; d < f.n_embd; ++d) {
                    if (!std::isfinite(job.out[i][d])) {
                        err = "non-finite CPU window output";
                        return false;
                    }
                }
            }
        }
    }
    return true;
}
} // namespace strata::hy4_flash
