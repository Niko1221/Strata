#pragma once

#include "strata/core/geometry.hpp"
#include "strata/sycl_queue.hpp"
#include <atomic>
#include <cstdlib>
#include <optional>
#include <utility>

namespace strata::prefill { class Gemm; }

namespace strata::qwen4_bmg {
// Preserve the reference prompt GEMM shapes while batching the remaining work over larger chunks.
inline constexpr int prompt_panel_rows = 512;

// The first physical chunk can cover the original short PLE chunk and several
// 512-row panels. Only full-prompt projections on this Gemm use the short panel.
class PromptPanelScope {
public:
    PromptPanelScope(const prefill::Gemm& gemm, int64_t rows, int64_t first)
        : gemm_(gemm), rows_(rows), first_(first), previous_(current_) { current_ = this; }
    ~PromptPanelScope() { current_ = previous_; }
    PromptPanelScope(const PromptPanelScope&) = delete;
    PromptPanelScope& operator=(const PromptPanelScope&) = delete;

    static std::optional<int64_t> first_rows(const prefill::Gemm& gemm, int64_t rows) {
        if (!current_ || &current_->gemm_ != &gemm) return std::nullopt;
        return current_->rows_ == rows ? current_->first_ : 0;
    }
private:
    const prefill::Gemm& gemm_;
    int64_t rows_, first_;
    const PromptPanelScope* previous_;
    inline static thread_local const PromptPanelScope* current_ = nullptr;
};

inline int64_t next_prompt_panel(int64_t row, int64_t first) {
    if (row < first) return first;
    return first + ((row - first) / prompt_panel_rows + 1) * prompt_panel_rows;
}

inline bool supported(const sycl::device& device) {
    if constexpr (core::kCompiledGeometry.n_embd != 2048 || core::kCompiledGeometry.n_expert != 256 ||
                  core::kCompiledGeometry.n_expert_used != 8) return false;
    return intel_gpu_gen(device) == IntelGpuGen::Battlemage && !intel_gpu_xe3(device);
}
#ifdef STRATA_Q4_LITE
#ifdef STRATA_Q4_LITE
// A ranked cache has an offset table even when all experts occupy exactly
// one stride. Check the actual offsets, including any alignment padding.
inline bool uniform_slots(const uint64_t* offsets, int64_t count, int64_t stride) {
    if (!offsets || count <= 0 || stride <= 0) return false;
    for (int64_t i = 0; i < count; ++i)
        if (offsets[i] != uint64_t(i) * uint64_t(stride)) return false;
    return true;
}
#endif

#endif
// Set for single-device Battlemage Qwen4 GGUF serving with all experts resident, or when
// STRATA_SYCL_QWEN4_BMG_PARTIAL=1 opts partial-VRAM serving/generate runs into the fused dense paths.
inline std::atomic<bool> resident_serving{false};

inline bool resident() {
    return resident_serving.load(std::memory_order_relaxed);
#ifdef STRATA_Q4_LITE
}
// Q4S can use the dense kernels on one BMG device while the host still
// plans nonresident experts. This does not enable resident-only routing.
inline std::atomic<bool> partial_q4s_serving{false};
#ifdef STRATA_Q4_LITE
inline std::atomic<uint64_t> q4s_workspace_epoch{0};
#endif
inline bool partial_q4s() {
    return partial_q4s_serving.load(std::memory_order_relaxed);
#endif
}
inline bool prompt_xmx() {
#ifdef STRATA_XMX_SG16
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_SYCL_QWEN4_PROMPT_XMX");
        return !v || v[0] != '0';
    }();
    return enabled;
#else
    return false;
#endif
}
inline bool hc() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_HC");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
inline bool qsa() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_QSA");
        return !value || value[0] != '0';
    }();
#ifdef STRATA_Q4_LITE
    return enabled && (resident() || partial_q4s());
#else
    return enabled && resident();
#endif
}
inline bool dense_gdn() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_DENSE_GDN");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
// Arc A-series opt-in (STRATA_A770_GDN16=1, PR #11543): the q4_lite read-only norm decode path and
// register-QK pair prompt recurrence (variant 8) on Alchemist (ACM != BMG). Default off; callers still
// validate tensor geometry.
inline bool a770_gdn16(const sycl::device& device) {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_A770_GDN16");
        return value != nullptr && value[0] == '1';
    }();
    return enabled && intel_gpu_gen(device) == IntelGpuGen::Alchemist;
}
inline bool experts() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_EXPERTS");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
inline bool moe() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_MOE_DOWN");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
inline bool iq4() {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_IQ4");
        return !value || value[0] != '0';
    }();
    return enabled && resident();
}
bool grouped_prefill();

inline bool verify(const sycl::device& device) {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_SYCL_QWEN4_VERIFY");
        return !value || value[0] != '0';
    }();
    return enabled && supported(device);
}
}
