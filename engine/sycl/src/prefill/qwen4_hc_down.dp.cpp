// Project normalized Qwen4 HC rows without stacking the two weight tensors.
#include "qwen4_hc_read_panels.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace strata::prefill::hc_read_panels {
namespace {
using namespace sycl::ext::intel::esimd;
using Bf16 = sycl::ext::oneapi::bfloat16;

template <bool Split> class Qwen4HcDown;

template <bool Split>
void project(sycl::queue& q, const uint16_t* x, const uint16_t* down, const uint16_t* inject, float* gates,
             float* partial, int rows) {
    constexpr int tile = 32, columns = rank + channels, tiles = rank / tile + 1;
    constexpr int steps = Split ? 2 : 1, depth = input / steps, group = 8;
    const int heights = (rows + tile - 1) / tile;
    const int count = heights * tiles;
    const size_t work = (steps * count + group - 1) / group * group;
    const auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(q, __FILE__, "hc_down_inject", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Qwen4HcDown<Split>>(
            sycl::nd_range<1>(work, group), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = it.get_global_id(0);
                if (id >= steps * count) return;
                // Pair the two K halves of a tile on neighboring threads.
                // Full reductions traverse the rows of each output panel.
                const int part = Split ? id % 2 : 0;
                int row, column;
                if constexpr (Split) {
                    const int t = id / 2;
                    const bool injection = t >= heights * (tiles - 1);
                    row = (injection ? t - heights * (tiles - 1) : t / (tiles - 1)) * tile;
                    column = injection ? rank : t % (tiles - 1) * tile;
                } else {
                    row = id % heights * tile;
                    column = id / heights * tile;
                }
                const bool last = column == rank;
                const uint16_t* weight = last ? inject : down;
                constexpr int pitch = input * 2 - 1;
                simd<float, 128> accum[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int i = 0; i < 4; ++i) accum[j][i] = 0.f;
                // The last tile contains only the four injection outputs.
                // Use the real surface bounds for both it and the row tail.
#pragma unroll (Split ? 4 : 8)
                for (int offset = 0; offset < depth; offset += 16) {
                    const int k = offset + part * depth;
                    simd<Bf16, 256> rhs[2];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto w = load_2d<uint32_t, 8, 16, 1, true>(reinterpret_cast<const uint32_t*>(weight),
                            pitch, (last ? channels : rank) - 1, pitch, k / 2, (last ? 0 : column) + 16 * j);
                        rhs[j] = w.bit_cast_view<Bf16>();
                    }
                    auto a = load_2d<uint32_t, 8, tile>(reinterpret_cast<const uint32_t*>(x), pitch, rows - 1,
                                                       pitch, k / 2, row);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        simd<uint32_t, 64> v = a.select<64, 1>(i * 64);
                        simd<Bf16, 128> lhs = v.bit_cast_view<Bf16>();
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto& z = accum[j][i];
                            z = xmx::dpas<8, 8, float, float, Bf16, Bf16>(z, rhs[j], lhs);
                        }
                    }
                }
                float* out = part ? partial : gates;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (j && last) continue;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        store_2d<float, 16, 8>(out, columns * 4 - 1, rows - 1, columns * 4 - 1,
                                               column + 16 * j, row + 8 * i, accum[j][i]);
                }
            });
    });
}
} // namespace

bool project_down(sycl::queue& q, const uint16_t* x, const uint16_t* down, const uint16_t* inject,
                  float* gates, float* partial, int rows) {
    const auto addresses = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(down) |
        reinterpret_cast<uintptr_t>(inject) | reinterpret_cast<uintptr_t>(gates) | reinterpret_cast<uintptr_t>(partial);
    // The unsplit schedule traverses panels of 128 row tiles. Keep
    // intermediate heights on the GEMM path and clip the final tile.
    constexpr int panel = 4096;
    if (rows < 2048 || rows > 4 * panel || (rows > split_limit && (rows - 1) % panel < panel - 32) ||
        !x || !down || !inject || !gates || (addresses & 63u) ||
        !q.is_in_order() || !qwen4_gdn_mixer::supports(q.get_device()))
        return false;
    // Follow the two reduction schedules used for these panel sizes on
    // Battlemage. Keep the second sum separate until the activation.
    if (rows <= split_limit) {
        if (!partial) return false;
        project<true>(q, x, down, inject, gates, partial, rows);
    } else {
        // Reuse each weight tile over a bounded range of input rows.
        // Only the row dimension changes, so every dot keeps its K order.
        for (int begin = 0; begin < rows; begin += panel)
            project<false>(q, x + begin * input, down, inject, gates + begin * (rank + channels), nullptr,
                           std::min(rows - begin, panel));
    }
    return true;
}
} // namespace strata::prefill::hc_read_panels
