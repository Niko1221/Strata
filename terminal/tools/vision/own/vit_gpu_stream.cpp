// tools/vision/own/vit_gpu_stream.cpp - see vit_gpu_stream.hpp
#include "vit_gpu_stream.hpp"

#include "vit_geometry.h"

namespace strata_vit {

long long stream_weight_bytes(const VitGeometry& g) {
    const long long D = g.width, F = g.ffn;                 // qkv 3D x D, o D x D, up F x D, down D x F
    const long long per = 3LL * D * D + D * D + 2LL * D * F;
    return per * (long long) g.layers * 2;
}

bool stream_by_budget(long long budget_mib, long long resident_weight_bytes, long long work_headroom_mib) {
    if (budget_mib <= 0) return false;
    return resident_weight_bytes + work_headroom_mib * 1048576LL > budget_mib * 1048576LL;
}

}  // namespace strata_vit
