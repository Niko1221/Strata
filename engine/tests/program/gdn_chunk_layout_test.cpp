// Shared-memory indexing for the GDN chunk KKT tiles; host-only arithmetic, no CUDA device or model.
#include "strata/prefill/gdn_chunk_layout.hpp"

#include <cstdio>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* name) {
    std::printf("%-64s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

template<strata::prefill::GdnKktLayout Layout>
bool tile_is_bijective(int state_size) {
    constexpr int chunk = 64;
    const size_t n = (size_t) chunk * (state_size + (Layout == strata::prefill::GdnKktLayout::Padded ? 1 : 0));
    std::vector<int> tile(n, -1);
    for (int row = 0; row < chunk; ++row)
        for (int col = 0; col < state_size; ++col) {
            const int at = strata::prefill::gdn_kkt_index<Layout>(row, col, state_size);
            if (at < 0 || (size_t) at >= n || tile[(size_t) at] != -1) return false;
            tile[(size_t) at] = row * state_size + col;
        }
    for (int row = 0; row < chunk; ++row)
        for (int col = 0; col < state_size; ++col) {
            const int at = strata::prefill::gdn_kkt_index<Layout>(row, col, state_size);
            if (tile[(size_t) at] != row * state_size + col) return false;
        }
    return true;
}
}

int main() {
    using strata::prefill::GdnKktLayout;
    check(strata::prefill::gdn_kkt_smem_bytes(128, GdnKktLayout::Swizzled) == 65536,
          "swizzled qwen GDN tiles use exactly 65,536 B");
    check(strata::prefill::gdn_kkt_smem_bytes(128, GdnKktLayout::Padded) == 66048,
          "padded qwen GDN tiles remain 66,048 B");
    check(strata::prefill::gdn_kkt_cuda_layout(75) == GdnKktLayout::Swizzled,
          "CUDA sm_75 selects the swizzled KKT tiles");
    check(strata::prefill::gdn_kkt_cuda_layout(70) == GdnKktLayout::Padded,
          "CUDA sm_70 retains the padded KKT tiles");
    check(strata::prefill::gdn_kkt_cuda_layout(86) == GdnKktLayout::Padded &&
          strata::prefill::gdn_kkt_cuda_layout(120) == GdnKktLayout::Padded,
          "Ampere and newer retain the padded KKT tiles");
    check(tile_is_bijective<GdnKktLayout::Swizzled>(128), "XOR swizzle is a bounded row permutation");
    check(tile_is_bijective<GdnKktLayout::Padded>(128), "padded layout preserves each row and column address");
    std::printf("gdn chunk layout fixture: %d failures\n", failures);
    return failures ? 1 : 0;
}
