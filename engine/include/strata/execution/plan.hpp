#pragma once

#include "strata/execution/numerical_contract.hpp"

#include <algorithm>
#include <initializer_list>

namespace strata::execution {

enum class Kernel { unavailable, gen, slot_rows };
enum class Precision { fp32, fp16 };

// Facts supplied by a backend for this build. Slot count and target row count
// are independent because the scheduler may split a batch across windows.
struct BackendCapabilities {
    Backend backend;
    int max_rows;
    int max_slots;
    bool slot_rows;
    bool fp32_residual;
    std::size_t residual_alignment;

    bool valid_alignment() const {
        return residual_alignment >= alignof(float) && !(residual_alignment & (residual_alignment - 1));
    }

    bool accepts_residual(const float* address) const {
        return fp32_residual && address && valid_alignment() &&
               reinterpret_cast<std::uintptr_t>(address) % residual_alignment == 0;
    }
};

// A snapshot of space left after model and verifier allocation. Charge only
// distinct device buffers. A shared reference consumes no additional bytes.
struct ExecutionBudget {
    int verifier_rows;
    std::size_t available_bytes;
    std::size_t reserved_bytes = 0;

    std::size_t reserve_residual(int rows, int channels, int width) {
        if (rows <= 0 || channels <= 0 || width <= 0 || reserved_bytes > available_bytes) return 0;
        const auto left = available_bytes - reserved_bytes;
        if (left / sizeof(float) / rows / channels < std::size_t(width)) return 0;
        const std::size_t bytes = sizeof(float) * rows * channels * width;
        reserved_bytes += bytes;
        return bytes;
    }
};

struct Verification {
    int slots;
    int scheduler_rows;
    bool indexed;
    Precision residual;
    Acceptance acceptance;
    NumericalContract contract{};
};

struct ExecutionPlan {
    Kernel kernel = Kernel::unavailable;
    int rows = 0;

    int remaining(int used) const {
        return used >= 0 && used < rows ? rows - used : 0;
    }
};

// This adapter has no online reference scores. It must never silently
// downgrade a bitwise request to an unqualified greedy run.
inline ExecutionPlan plan_verification(const BackendCapabilities& caps, const ExecutionBudget& budget,
                                       Verification request) {
    if (request.acceptance != Acceptance::greedy || request.contract.quality != Quality::unchecked ||
        request.contract.reference || request.contract.profile.placement != Placement::unspecified ||
        request.contract.profile.placement_id || request.residual != Precision::fp32 || !caps.fp32_residual ||
        !caps.valid_alignment() || request.slots < 1 || request.slots > caps.max_slots || budget.reserved_bytes > budget.available_bytes ||
        (request.indexed ? !caps.slot_rows : request.slots != 1)) return {};
    const int rows = (std::min)({caps.max_rows, budget.verifier_rows, request.scheduler_rows});
    if (rows <= 0) return {};
    return {request.indexed ? Kernel::slot_rows : Kernel::gen, rows};
}

} // namespace strata::execution
