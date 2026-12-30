#pragma once
#include "model.hpp"
#include "strata/sycl_math.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <limits>
namespace strata::minicpmo::score {
inline constexpr int Group = 256;
inline constexpr int padded = (Vocab + 15) & ~15;
// A 2-bit auxiliary projection for proposals only. The target always
// evaluates its own Q6_K output projection over the complete vocabulary.
struct Matrix {
    int* blocks;
    float* d;
};
inline Matrix weights(sycl::queue& q, Memory& mem, const uint8_t* head) {
    // Use four symmetric levels per 256 entries to screen the complete vocabulary.
    // Fit the scale to the actual Q6_K weights. The selected rows are evaluated
    // again using all six bits before applying the draft transition scores.
    constexpr int stride = Width / Group;
    Matrix w{mem.alloc<int>(size_t(padded) * Width / 16), mem.alloc<float>(size_t(padded) * stride)};
    q.parallel_for(
        sycl::nd_range<1>{size_t(padded) * Width, Group}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            int j = it.get_global_id(0);
            int row = j / Width, col = j % Width;
            int i = col % 256;
            const auto* ptr = head + size_t(row % Vocab) * (Width / 256) * 210;
            const auto* b = ptr + col / 256 * 208;
            const auto lo = b[(i / 128) * 64 + i % 64];
            const int hi = b[128 + (i / 128) * 32 + i % 32];
            const int c = ((lo >> (i % 128 / 64 * 4)) & 15) + (((hi >> (i % 128 / 32 * 2)) & 3) << 4) - 32;
            const float v = c * int(reinterpret_cast<const int8_t*>(b + 192)[i / 16]) *
                            float(reinterpret_cast<const Half*>(ptr + (Width / 256) * 208)[col / 256]);
            const auto g = it.get_group();
            const float bound = sycl::sqrt(sycl::reduce_over_group(g, v * v, sycl::plus<float>()) / Group);
            int code = bound == 0.f ? 0 : int(sycl::clamp(sycl::round(v / bound + 1.5f), 0.f, 3.f));
            const float f = float(code) - 1.5f;
            const float scale = sycl::reduce_over_group(g, v * f, sycl::plus<float>()) /
                                sycl::reduce_over_group(g, f * f, sycl::plus<float>());
            const int offset = row / 16 * 16 * stride + col / Group * 16 + row % 16;
            if (!it.get_local_id(0)) w.d[offset] = scale;
            unsigned a = unsigned(code);
            auto sg = it.get_sub_group();
            a |= sycl::permute_group_by_xor(sg, a, 1) << 2;
            a |= sycl::permute_group_by_xor(sg, a, 2) << 4;
            a |= sycl::permute_group_by_xor(sg, a, 4) << 8;
            a |= sycl::permute_group_by_xor(sg, a, 8) << 16;
            if (col % 16 == 0)
                w.blocks[(row / 16 * (Width / 32) + col / 32) * 32 + (col % 32 / 16) * 16 + row % 16] = int(a);
        });
    return w;
}
inline void input(sycl::queue& q, const float* h, Matrix a, int n) {
    q.parallel_for(
        sycl::nd_range<1>{size_t(n) * Width, Group}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            int j = it.get_global_id(0);
            int row = j / Width, col = j % Width;
            const float v = h[j];
            const float high = sycl::reduce_over_group(it.get_group(), sycl::fabs(v), sycl::maximum<float>());

            auto* b = reinterpret_cast<int8_t*>(a.blocks);
            int c = high > 0.f ? int(sycl::round(v * 127.f / high)) : 0;
            b[col / 32 * 256 + row * 32 + col % 32] = int8_t(c);
            const int sum = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
            if (!it.get_local_id(0)) {
                a.d[col / Group * 16 + row] = high / 127.f;
                a.d[col / Group * 16 + row + 8] = 1.5f * sum;
            }
        });
}
class HProject;
inline void project(sycl::queue& q, Matrix m, Matrix a, float* z, int n) {
    using namespace sycl::ext::intel::esimd;
    constexpr int Gs = Width / Group;
    q.parallel_for<HProject>(sycl::nd_range<1>(size_t(padded / 16), 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int tile = int(it.get_global_linear_id());
        simd<float, 128> out = 0;
        // One group of 256 K positions for 16 output lanes is 1 KiB.
        // Fetch two groups ahead without reading beyond this tile.
        constexpr sycl::ext::oneapi::experimental::properties hints{cache_hint_L1<cache_hint::cached>,
                                                                    cache_hint_L2<cache_hint::cached>, alignment<64>};
#pragma unroll 2
        for (int k = 0; k < Gs; k++) {
            if (k + 2 < Gs) {
                const auto* next = reinterpret_cast<const uint64_t*>(m.blocks + (tile * Gs + k + 2) * Group);
                prefetch<uint64_t, 64>(next, hints);
                prefetch<uint64_t, 64>(next + 64, hints);
            }
            simd<int, 128> acc = 0;
#pragma unroll
            for (int j = 0; j < Group / 32; ++j) {
                const int off = k * (Group / 32) + j;
                auto w = block_load<int, 32>(m.blocks + (tile * (Width / 32) + off) * 32);
                auto x = block_load<int, 64>(a.blocks + off * 64);
                constexpr auto u2 = xmx::dpas_argument_type::u2, s8 = xmx::dpas_argument_type::s8;
                acc = xmx::dpas<8, 8, int, int, int, int, u2, s8>(acc, w, x);
            }
            auto wd = block_load<float, 16>(m.d + (tile * Gs + k) * 16);
            auto xd = block_load<float, 16>(a.d + k * 16);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                simd<float, 16> v = simd<int, 16>(acc.select<16, 1>(j * 16));
                out.select<16, 1>(j * 16) += (v - float(xd[8 + j])) * (wd * float(xd[j]));
            }
        }
        store_2d<float, 16, 8>(z, Vocab * 4 - 1, n - 1, Vocab * 4 - 1, tile * 16, 0, out);
    });
}
// Keep one id per strided set of 32-token panels. One subgroup
// chooses the winner, then evaluates its original Q6_K row and the
// block-quantized draft activation. No target logit uses this filter.
inline void rerank(sycl::queue& q, const uint8_t* head, const float* scores, Matrix hx, int* ids, float* y, int count,
                   int limit) {
    q.parallel_for(
        sycl::nd_range<1>(size_t(count) * limit * 32, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = int(it.get_global_linear_id()), index = i / 32, lane = i % 32;
            const int step = index / limit, slot = index % limit;
            auto sg = it.get_sub_group();
            float best = -std::numeric_limits<float>::infinity();
            int id = Vocab;
#pragma unroll 4
            for (int j = slot * 32 + lane; j < Vocab; j += limit * 32) {
                const float x = scores[step * Vocab + j];
                if (x > best) {
                    id = j;
                    best = x;
                }
            }
            const float top = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            int word = sycl::reduce_over_group(sg, best == top ? id : Vocab, sycl::minimum<int>());
            if (word >= Vocab) word = 0;
            constexpr int B = Width / 256;
            auto* row = head + size_t(word) * B * 210;
            float acc = 0.f;
#pragma unroll
            for (int k = lane >> 3; k < B; k += 4) {
                const int g = lane % 8;
                const auto* b = row + 208 * k;
                const auto* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * (g >> 2) + (g & 3);
                const float d = float(reinterpret_cast<const Half*>(row + 208 * B)[k]) * hx.d[k * 16 + step];
                const auto* qq = reinterpret_cast<const sycl::uint4*>(b);
                const auto l = qq[g], h = qq[8 + 2 * (g >> 2) + (g & 1)] >> (2 * ((g & 3) / 2));
                const auto a = ((l & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u)) + 0x60606060u;
                const auto b1 = (((l >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u)) + 0x60606060u;
                const auto lo = sycl::bit_cast<sycl::int4>(a ^ 0x80808080u);
                const auto hi = sycl::bit_cast<sycl::int4>(b1 ^ 0x80808080u);
                const int j = 4 * (g >> 2) + (g % 4 >> 1);
                const auto* act = reinterpret_cast<const sycl::int4*>(hx.blocks + (k * 8 + j) * 64 + step * 8);
                auto x = act[g & 1], z = act[32 + (g & 1)];
                int s = 0, t = 0;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    s = dp4a(lo[p], x[p], s);
                    t = dp4a(hi[p], z[p], t);
                }
                acc = sycl::fma(d, float(sc[0] * s + sc[4] * t), acc);
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                ids[index] = word;
                y[index] = acc;
            }
        });
}
} // namespace strata::minicpmo::score
