// Expert panels for the MiniCPM-o Q4_K_M GGUF. Keep the decoder's native slots.
#include "panels.hpp"
#include <cute/layout.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <cute/util/type_traits.hpp>
#include <cute/arch/mma_xe_legacy.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#ifdef __SYCL_DEVICE_ONLY__
#include <cute/arch/copy_xe_legacy_builtin.hpp>
#endif

namespace strata::minicpmo {
using strata::prefill::bmg_direct::DeviceBatch;

namespace {
#ifdef __SYCL_DEVICE_ONLY__
using namespace cute::intel;
using Dot = cute::XE_8x16x16_F32F16F16F32_TT;
using Bytes = sycl::vec<uint8_t, 16>;

template <int Tiles, bool Gate>
inline void apply_pair(const uint16_t* input, int rows, int tok, int k, const int8 (&a)[2], const int8 (&b)[2],
                       float8 (&acc)[Tiles], float8 (&up)[Tiles], int offset = 0) {
    constexpr int Count = 4;
    constexpr int inner = Gate ? 2048 : 512;
    short8 x[2][Count];
    coord_t coord{};
    coord[0] = k;
    coord[1] = tok + offset * 8;
    cute::detail::XeSubgroup2DBlockLoad<2, 16, 8 * Count, 2>{}(input, inner * 2, rows, inner * 2, coord,
                                                               reinterpret_cast<uint16_t*>(x));
#pragma unroll
    for (int j = 0; j < Count; ++j) {
        Dot::fma(acc[offset + j], x[0][j], a[0], acc[offset + j]);
        Dot::fma(acc[offset + j], x[1][j], a[1], acc[offset + j]);
        if constexpr (Gate) {
            Dot::fma(up[offset + j], x[0][j], b[0], up[offset + j]);
            Dot::fma(up[offset + j], x[1][j], b[1], up[offset + j]);
        }
    }
}

template <int Tiles>
inline void q6_panel(const prefill::bmg_direct::Expert& e, int tok, int feature, float8 (&acc)[Tiles]) {
    // GGUF Q6_K spans 210 bytes, so alternate blocks are only short-aligned.
    // Four bands share the high bits and each pair shares a low nibble plane.
    const uint8_t* row = e.down + feature * 420;
    for (int k = 0; k < 512; k += 128) {
        const auto* block = row + (k / 256) * 210;
        const int r = (k % 256) / 128;
        const float d = float(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t*>(block + 208)));
        const auto* scales = reinterpret_cast<const int8_t*>(block + 192 + r * 8);
        sycl::uint4 lo[2][2], hi[2];
        __builtin_memcpy(&lo, block + r * 64, sizeof(lo));
        __builtin_memcpy(&hi, block + 128 + r * 32, sizeof(hi));
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int8 y[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                auto codes =
                    ((lo[b & 1][h] >> (4 * (b / 2))) & 0x0f0f0f0fu) | (((hi[h] >> (2 * b)) & 0x03030303u) << 4);
                const auto val = sycl::bit_cast<Bytes>(codes).convert<float>() - 32.f;
                y[h] = sycl::bit_cast<int8>((val * (d * scales[2 * b + h])).convert<sycl::half>());
            }
            apply_pair<Tiles, false>(e.hidden, e.rows, tok, k + b * 32, y, y, acc, acc);
            if constexpr (Tiles == 8) apply_pair<Tiles, false>(e.hidden, e.rows, tok, k + b * 32, y, y, acc, acc, 4);
        }
    }
}

template <int Dwords> inline auto q4_read(const uint8_t* base, int feature, int offset) {
    sycl::vec<uint32_t, Dwords> words;
    coord_t coord{};
    coord[0] = offset / 4;
    coord[1] = feature;
    cute::detail::XeSubgroup2DBlockLoadTranspose<4, Dwords, 16, 1>{}(base, 1152, 512, 1152, coord,
                                                                     reinterpret_cast<uint32_t*>(&words));
    return words;
}

inline void decode_q4(const sycl::uint4& header, const sycl::uint8& words, int pair, int nib, int8 (&operand)[2]) {
    const auto bases = sycl::bit_cast<sycl::half2>(header[0]).convert<float>();
    const int shift = 8 * ((pair & 1) * 2 + nib);
    const unsigned lo = header[1] >> shift, hi = header[2] >> shift, both = header[3] >> shift;
    const float d = bases[0] * (pair < 2 ? lo & 63 : (both & 15) | ((lo >> 2) & 48));
    const float m = bases[1] * (pair < 2 ? hi & 63 : ((both >> 4) & 15) | ((hi >> 2) & 48));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const sycl::uint4 half(words[4 * h], words[4 * h + 1], words[4 * h + 2], words[4 * h + 3]);
        const auto codes = sycl::bit_cast<Bytes>((half >> (nib * 4)) & 0x0f0f0f0fu);
        operand[h] = sycl::bit_cast<int8>((d * codes.convert<float>() - m).convert<sycl::half>());
    }
}

// Each subgroup owns both projections of 16 features. Load the activations
// once for both sets of accumulators, reusing each 32-byte group twice.
template <int Tiles>
inline void q4_panel(const prefill::bmg_direct::Expert& e, int tok, int start, float8 (&gate)[Tiles],
                     float8 (&up)[Tiles]) {
    for (int block = 0; block < 8; ++block) {
        const auto g = q4_read<4>(e.gate, start, block * 144);
        const auto u = q4_read<4>(e.up, start, block * 144);
        for (int pair = 0; pair < 4; ++pair) {
            const int offset = block * 144 + 16 + pair * 32;
            const auto a = q4_read<8>(e.gate, start, offset);
            const auto b = q4_read<8>(e.up, start, offset);
#pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                int8 x[2], y[2];
                decode_q4(g, a, pair, nib, x);
                decode_q4(u, b, pair, nib, y);
                const int k = block * 256 + pair * 64 + nib * 32;
                apply_pair<Tiles, true>(e.x, e.rows, tok, k, x, y, gate, up);
                if constexpr (Tiles == 8) apply_pair<Tiles, true>(e.x, e.rows, tok, k, x, y, gate, up, 4);
            }
        }
    }
}
#endif

template <bool Gate, int Tiles> void panel(sycl::queue& q, const DeviceBatch& plan) {
    constexpr int cols = Gate ? 512 : 2048;
    q.submit([&](sycl::handler& h) {
        auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
        h.parallel_for(sycl::nd_range<1>{size_t(plan.capacity) * cols, 64}, props,
                       [plan](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
#if defined(__SYCL_DEVICE_ONLY__)
                           using namespace cute::intel;
                           const int i = int(it.get_global_linear_id());
                           const int t = i / cols;
                           if (t >= *plan.tile_count) return;
                           const auto tile = plan.tiles[t];
                           const auto e = plan.experts[tile.expert];
                           const int tok = tile.row, feature = i % cols;
                           float8 result[Tiles]{}, up[Tiles]{};
                           if constexpr (Gate)
                               q4_panel<Tiles>(e, tok, feature & ~15, result, up);
                           else
                               q6_panel<Tiles>(e, tok, feature, result);
#pragma unroll
                           for (int j = 0; j < Tiles; ++j) {
                               const int first = tok + 8 * j;
                               if constexpr (!Gate) {
                                   if (first + 8 <= e.rows) {
                                       coord_t xy{};
                                       xy[0] = feature & ~15;
                                       xy[1] = first;
                                       cute::detail::XeSubgroup2DBlockStore<4, 16, 8, 1>{}(
                                           e.output, 8192, e.rows, 8192, xy, reinterpret_cast<uint32_t*>(&result[j]));
                                       continue;
                                   }
                               }
#pragma unroll
                               for (int k = 0; k < 8; ++k) {
                                   const int r = first + k;
                                   if (r < e.rows) {
                                       const float g = result[j][k];
                                       if constexpr (Gate) {
                                           const float v = g / (1.f + sycl::native::exp(-g)) * up[j][k];
                                           e.hidden[r * cols + feature] = sycl::bit_cast<uint16_t>(
                                               sycl::half(sycl::isnan(v) ? v : sycl::clamp(v, -65504.f, 65504.f)));
                                       } else
                                           e.output[r * cols + feature] = g;
                                   }
                               }
                           }
#else
            (void)plan;
            (void)it;
#endif
                       });
    });
}
} // namespace

void gate_up(sycl::queue& q, const DeviceBatch& plan) {
    if (plan.tile_rows == 64)
        panel<true, 8>(q, plan);
    else
        panel<true, 4>(q, plan);
}
void down_q6(sycl::queue& q, const DeviceBatch& plan) {
    if (plan.tile_rows == 64)
        panel<false, 8>(q, plan);
    else
        panel<false, 4>(q, plan);
}
} // namespace strata::minicpmo
