#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::cuda_provider {
enum class DenseReason { selected, toolkit, hardware, mixed, emulated, shape, diagnostics, workspace, image, alignment };
struct DenseDevice {
    int toolkit, physical, policy, processors;
    bool emulated, single;
    constexpr DenseReason qualify() const {
        if (toolkit < 13000) return DenseReason::toolkit;
        if (emulated || policy != physical) return DenseReason::emulated;
        if (!single) return DenseReason::mixed;
        if (physical != 120 || processors != 170) return DenseReason::hardware;
        return DenseReason::selected;
    }
};
struct SelectorRequest {
    bool two_pass, checking, direct, legacy;
    int64_t tokens, original_rows, blocks, reach, threshold;
    uint64_t bytes, workspace;
    uintptr_t address;
};
struct SelectorPlan {
    DenseReason reason;
    int64_t rows;
    uint64_t offset;
    constexpr bool extend(int64_t reach,int64_t minimum)const {
        return reason==DenseReason::selected && reach>=minimum;
    }
};
constexpr int64_t selector_rows=1024;
constexpr SelectorPlan prepare_selector(DenseDevice device, SelectorRequest q) {
    auto fallback=[&](DenseReason r){return SelectorPlan{r,q.original_rows,0};};
    if (device.qualify()!=DenseReason::selected) return fallback(device.qualify());
    if (!q.two_pass || q.direct || q.checking || q.legacy) return fallback(DenseReason::diagnostics);
    if (q.tokens<selector_rows || q.original_rows!=256 || q.reach<q.threshold || q.blocks<1)
        return fallback(DenseReason::shape);
    if (!q.address || q.address%256) return fallback(DenseReason::alignment);
    if (!q.workspace || q.workspace>(std::numeric_limits<uint64_t>::max)()-255)
        return fallback(DenseReason::workspace);
    const uint64_t at=(q.workspace+255)&~uint64_t(255);
    if (at>=q.bytes || uint64_t(q.blocks)>(q.bytes-at)/(selector_rows*sizeof(float)) ||
        q.bytes>(std::numeric_limits<uintptr_t>::max)()-q.address) return fallback(DenseReason::workspace);
    return {DenseReason::selected,selector_rows,at};
}
// Only indexed batch graphs may qualify widths beyond the original 16.
constexpr bool gr_pair_width(int rows, bool indexed) {
    return rows==16 || (indexed && rows>16 && rows<=32);
}
struct GrSchedule {
    DenseReason reason=DenseReason::shape;
    constexpr bool pair(int n,bool stamps)const {
        return reason==DenseReason::selected && gr_pair_width(n,true) && !stamps;
    }
};
constexpr GrSchedule prepare_gr(DenseDevice device,int rows,int hidden,int hc,int rank,bool tree,bool stamp,bool images,bool indexed=false) {
    if (device.qualify()!=DenseReason::selected) return {device.qualify()};
    if (!gr_pair_width(rows,indexed) || hidden!=2048 || hc!=4 || rank!=256 || tree) return {DenseReason::shape};
    if (stamp) return {DenseReason::diagnostics};
    if (!images) return {DenseReason::image};
    return {DenseReason::selected};
}
}
namespace strata::kernels {
struct FusedGrArgs;
bool gr_pair_image(int device);
bool fused_gr_read_planned(cuda_provider::GrSchedule, const FusedGrArgs*,int,float*,void*,unsigned long long* = nullptr,int = 0);
}
