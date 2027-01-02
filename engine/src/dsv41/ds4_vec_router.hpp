#pragma once
// Pure-CPU testable alignment and dispatch helpers for vectorized dsv41 float4 kernels
// and the 1-warp 0-SMEM 384-expert MoE router (0-ULP exact).

#include <cstddef>
#include <cstdint>

namespace strata::ds4::vec {

inline bool ptr_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool can_use_f4_1d(int n, const void* a, const void* b, const void* c) noexcept {
    return n > 0 && (n % 4 == 0) && ptr_aligned_16(a) && ptr_aligned_16(b) && ptr_aligned_16(c);
}

inline bool can_use_hc_post_f4(int hc, int dim, const void* y, const void* res, const void* out) noexcept {
    return hc == 4 && dim > 0 && (dim % 4 == 0) && ptr_aligned_16(y) && ptr_aligned_16(res) && ptr_aligned_16(out);
}

inline bool can_use_hc_mean_f4(int hc, int dim, long long out_stride, const void* h, const void* out) noexcept {
    return hc == 4 && dim > 0 && (dim % 4 == 0) && (out_stride % 4 == 0) && ptr_aligned_16(h) && ptr_aligned_16(out);
}

inline bool can_use_mx_combine_f4(int n_embd, size_t out_stride, size_t cpu_stride,
                                  const void* part, const void* out,
                                  const void* cpu_part, const void* sh_out) noexcept {
    if (n_embd <= 0 || (n_embd % 4 != 0) || (out_stride % 4 != 0)) return false;
    if (cpu_part != nullptr && ((cpu_stride % 4 != 0) || !ptr_aligned_16(cpu_part))) return false;
    if (sh_out != nullptr && !ptr_aligned_16(sh_out)) return false;
    return ptr_aligned_16(part) && ptr_aligned_16(out);
}

inline bool can_use_route_warp384(int n, int k, int T) noexcept {
    return T > 0 && n > 0 && n <= 384 && k > 0 && k <= 8;
}

}  // namespace strata::ds4::vec
