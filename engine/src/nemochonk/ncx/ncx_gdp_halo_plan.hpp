// ncx_gdp_halo_plan.hpp - Pure sizing & capture-safety routing helpers for GDP prefill conv1d halos (#11047).
#pragma once

#include <algorithm>
#include <cstddef>

namespace ncx::gdppp {

static constexpr int kGdpConvBt = 256;
static constexpr int kGdpQkvC = 16896;  // 3072 + 9216 + 4608 (must match ncx::gdppp::QKV_C)
static constexpr size_t kGdpHaloMinTiles = 16;

inline int gdp_halo_tiles(int T) {
    return (T > 0) ? ((T + kGdpConvBt - 1) / kGdpConvBt) : 1;
}

// Short passes (T <= kGdpConvBt, covering all CUDA-graph-captured T <= graph_max_t) use a dedicated
// 1-tile halo buffer allocated eagerly at Engine::load and never reallocated, eliminating both
// cudaErrorStreamCaptureUnsupported on short first prompts (#11047) and stale-pointer UAF when a later
// T > 4096 prefill grows the multi-tile halo buffer.
inline bool gdp_halo_use_small(int T) {
    return gdp_halo_tiles(T) <= 1;
}

inline size_t gdp_halo_small_elems() {
    return (size_t)3 * (size_t)kGdpQkvC;
}

inline size_t gdp_halo_need_elems(int T) {
    return (size_t)gdp_halo_tiles(T) * 3u * (size_t)kGdpQkvC;
}

inline size_t gdp_halo_target_cap(int T) {
    return std::max(gdp_halo_need_elems(T), kGdpHaloMinTiles * 3u * (size_t)kGdpQkvC);
}

}  // namespace ncx::gdppp
