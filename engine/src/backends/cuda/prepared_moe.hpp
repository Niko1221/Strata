#pragma once
#include "provider.hpp"
#include "dense.hpp"
#include <vector>

namespace strata::kernels { struct NativeExpertLayout; }
namespace strata::cuda_provider {
bool launch_routed(const PreparedRoutedOp&, const kernels::NativeExpertLayout&,
                   const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                   const int32_t*, int64_t, int64_t, const void*, void*, float*, void*, int64_t);
struct CombineBindings {
    const float *parts, *weights, *shared, *gate;
    float* output;
    void* stream;
    bool aligned() const noexcept {
        return ((reinterpret_cast<std::uintptr_t>(parts) | reinterpret_cast<std::uintptr_t>(shared) |
                 reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0;
    }
};

struct PreparedMoEBlock {
    operations::MoEBlockDesc op;
    Decision decision;
    bool aligned;
    PreparedRoutedOp resident_route{}, staged_route{};
};

inline PreparedMoEBlock prepare_moe(const Provider& owner, const operations::MoEBlockDesc& op,
                                    bool aligned, std::int64_t staged_grid = 0) noexcept {
    PreparedMoEBlock block{op, owner.gated(op, aligned), aligned};
    const auto capacity = std::int64_t(op.rows) * op.geometry.routes;
    block.resident_route = owner.prepare_routed({op, capacity, 0, true});
    if (!op.all_resident && staged_grid > 0)
        block.staged_route = owner.prepare_routed({op, capacity, staged_grid, false});
    return block;
}

struct BoundMoEBlock {
    const PreparedMoEBlock* plan = nullptr;
    CombineBindings buffers{};
    int layer = -1, group = -1;

    bool begin(const PreparedMoEBlock& prepared, int l, int g, const operations::MoEBlockDesc& observed,
               CombineBindings b) noexcept {
        if (plan || l < 0 || g < 0 || prepared.decision.reason != Reason::eligible ||
            prepared.decision.kernel == GatedKernel::none || !(prepared.op == observed) ||
            b.aligned() != prepared.aligned || !b.parts || !b.weights || !b.shared || !b.gate || !b.output || !b.stream)
            return false;
        *this = {&prepared, b, l, g};
        return true;
    }

    template<class Launch>
    bool finish(int l, int g, Launch launch) {
        if (!plan || layer != l || group != g) return false;
        const auto* current = plan;
        plan = nullptr;
        return launch(current->decision.kernel, current->op, buffers) == current->decision.kernel;
    }
};

// Owned by one graph recording. Allocation and device policy resolution
// complete before cudaStreamBeginCapture. Bindings die at the stream join.
struct WindowPlan {
    const Provider* owner = nullptr;
    GrSchedule gr{};
    std::vector<PreparedMoEBlock> blocks;
    int groups = 0;
    bool resident = false;
    const PreparedMoEBlock& at(int layer, int group) const {
        return blocks.at(static_cast<std::size_t>(layer) * groups + group);
    }
};

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
GatedKernel launch_gated(GatedKernel, const operations::MoEBlockDesc&, const CombineBindings&);
#endif
} // namespace strata::cuda_provider
