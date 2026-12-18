// include/strata/core/pcie_fetch_overlap.hpp - opt-in CUDA-graph side-stream overlap of `fetch_blobs` +
// `rebase_ptrs` with `grouped(VRAM hits)` under `pcie_mode == 2` (`STRATA_PCIE_FETCH_OVERLAP=1`, default off).
//
// Why this is 0-ULP bit-exact and deadlock-free:
//   - Under `pcie_mode == 2`, host `expert_pool_dispatch_multi` writes `ptr2`, `dst2`, and `counts[2]` into `m_plan_`
//     before raising `flagA`. After `wait_flag_ge(m_flagA_)` + `copy_i32_from_mapped` into device `pl`, every input to
//     `fetch_blobs` / `rebase_ptrs` is immutable in GPU memory before `grouped(VRAM hits)` launches.
//   - `fetch_blobs` writes only into `staging_` (disjoint from `hits_.cache_base`) and, when `STRATA_ADAPT_FETCH > 0`,
//     into unrouted victim slots `dst2[q]` explicitly filtered by `d.fetch_mark[v] == 0` (disjoint from `p_ptr`).
//   - Forking a low-CTA `fetch_blobs` (`STRATA_PCIE_OVERLAP_CTAS`, default 32, clamped 1..384) + `rebase_ptrs` onto a
//     dedicated graph side stream `pcie_cs_` overlaps PCIe Gen5 reads with VRAM-hit MoE compute with zero host CUDA
//     calls inside the doorbell loop (no Issue #31 driver lock, no WDDM penalty, full `--batch` and `STRATA_ADAPT_FETCH`
//     compatibility).

#pragma once

#include <cstdlib>

namespace strata::core {

inline constexpr int kPcieFetchOverlapDefaultCtas = 32;
inline constexpr int kPcieFetchOverlapMaxCtas = 384;   // matches stock fetch_blobs_kernel grid (48 * 8)

inline bool pcie_fetch_overlap_env_on(const char* env) {
    return env != nullptr && std::atoi(env) != 0;
}

inline int pcie_fetch_overlap_ctas_env(const char* env) {
    if (env == nullptr || env[0] == '\0') return kPcieFetchOverlapDefaultCtas;
    const int v = std::atoi(env);
    if (v <= 0) return kPcieFetchOverlapDefaultCtas;
    return v > kPcieFetchOverlapMaxCtas ? kPcieFetchOverlapMaxCtas : v;
}

inline bool pcie_fetch_overlap_active(bool env_on, bool is_metal, bool ar_on, bool dev_hits, int pcie_mode,
                                      bool has_stream, bool has_bal, bool prof_on) {
    return env_on && !is_metal && !ar_on && !dev_hits && pcie_mode == 2 && has_stream && !has_bal && !prof_on;
}

}  // namespace strata::core
