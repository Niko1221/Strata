#include "engine.hpp"
#include <algorithm>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace strata::minicpmo {
template <int Tile, bool Drafting, bool Packed> class CombineGqa;
template <int Tile, bool Drafting, bool Packed> class EndGqa;
// A target tile serves all eight queries sharing one KV head. A draft
// tile serves two pairs of token rows. The last draft row exists only
// to pad the 15 positions to the DPAS height, so it contributes no KV.
template <int Tile, bool Drafting, bool Packed = false>
void grouped_attention(sycl::queue& q, const float* query, const float* norm, const Half* queries, const Half* kc,
                       const Half* vc, float* out, Half* draft_out, float* tmp, int rows, int begin, int capacity) {
    static_assert(QHeads == 16 && KVHeads == 2 && Dim == 256);
    constexpr int Copies = Drafting ? 2 : 1, N = Packed ? 8 : 4;
    // Reuse each pair of probability vectors for two independent value
    // bands. Bound the unrolled part of the long-context accumulation.
    constexpr int Bands = Packed ? 2 : 1;
    constexpr int QUnroll = Packed ? 4 : 16, VUnroll = Packed ? 2 : 16;
    // Retain the residual of the FP16 query and of the attention
    // probability. Short panels have room for two separate accumulation
    // chains. For larger tiles, accumulate the low part immediately.
    constexpr bool separate = (!Drafting && Tile == 64);
    constexpr float Log2E = 1.4426950408889634f;
    constexpr int R = 8, W = Dim * 2 - 1, Slice = Tile / 16;
    constexpr int Q = Drafting ? 8 : 16;
    const int pieces = (begin + rows - (Drafting ? 1 : 0) + Tile - 1) / Tile, heads = Q * rows;
    const int size = rows * (Q / 2) / R;
    const int per = (size + Copies - 1) / Copies;
    const int n = per * KVHeads * pieces;
    auto* meta = tmp + size_t(heads) * pieces * Dim;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    q.parallel_for<CombineGqa<Tile, Drafting, Packed>>(
        sycl::nd_range<1>(size_t((n + N - 1) / N * N), N), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            constexpr auto fp = xmx::dpas_argument_type::fp16;
            const int id = int(it.get_global_id(0));
            if (id >= n) return;
            const int piece = id / per % pieces, block = (id % per) * Copies;
            const int kv = id / (per * pieces), pos = piece * Tile;
            const int index = Drafting ? (kv * size + block) * R : block * Q + kv * R;
            const int stop = begin + rows - (Drafting ? 1 : 0);
            const auto* k = reinterpret_cast<const uint32_t*>(kc) + size_t(kv) * capacity * (Dim / 2);
            const auto* v = reinterpret_cast<const uint16_t*>(vc) + size_t(kv) * capacity * Dim;
            simd<float, R * 16> scores[Copies][Slice], tiny[Copies][Slice];
#pragma unroll
            for (int t = 0; t < Copies; ++t)
#pragma unroll
                for (int j = 0; j < Slice; ++j) scores[t][j] = tiny[t][j] = 0.f;
#pragma unroll QUnroll
            for (int d = 0; d < Dim; d += 16) {
                simd<int, R * 8> hi[Copies], lo[Copies];
#pragma unroll
                for (int t = 0; t < Copies; ++t) {
                    if constexpr (Drafting) {
                        simd<uint16_t, 128> a = load_2d<uint16_t, 16, R>(reinterpret_cast<const uint16_t*>(queries), W,
                                                                         heads - 1, W, d, index + t * R);
                        hi[t] = a.template bit_cast_view<int>();
                    } else {
                        simd<float, R * 16> a =
                            load_2d<float, 16, R>(norm, 4 * Dim - 1, heads - 1, 4 * Dim - 1, d, index + t * Q);
                        simd<Half, R * 16> high = a, low = (a - simd<float, R * 16>(high)) * (separate ? 4096.f : 1.f);
                        hi[t] = high.template bit_cast_view<int>();
                        lo[t] = low.template bit_cast_view<int>();
                    }
                }
#pragma unroll
                for (int j = 0; j < Slice; ++j) {
                    simd<int, 128> b;
                    if constexpr (Packed) {
                        b = block_load<int, 128>(reinterpret_cast<const int*>(k) +
                                                 ((pos / 16 + j) * (Dim / 16) + d / 16) * 128);
                    } else {
                        auto load = load_2d<uint32_t, 8, 16, 1, true, false>(k, W, stop - 1, W, d / 2, pos + 16 * j);
                        b = load.template bit_cast_view<int>();
                    }

#pragma unroll
                    for (int t = 0; t < Copies; t++) {
                        scores[t][j] = xmx::dpas<8, R, float, float, int, int, fp, fp>(scores[t][j], b, hi[t]);
                        if constexpr (separate)
                            tiny[t][j] = xmx::dpas<8, R, float, float, int, int, fp, fp>(tiny[t][j], b, lo[t]);
                        else if constexpr (!Drafting)
                            scores[t][j] = xmx::dpas<8, R, float, float, int, int, fp, fp>(scores[t][j], b, lo[t]);
                    }
                }
            }
            simd<int, R * 8> hi[Copies][Slice], lo[Copies][Slice];
            simd<float, 16> offsets(0.f, 1.f);
#pragma unroll
            for (int t = 0; t < Copies; t++) {
                const int visible = Drafting ? stop : begin + block + t + 1;
                simd<float, R> mx = 0.f, sum = 0.f;
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    simd<float, 16> peaks = -1.e30f;
#pragma unroll
                    for (int j = 0; j < Slice; ++j) {
                        simd<float, 16> s = scores[t][j].template select<16, 1>(16 * i);
                        if constexpr (separate)
                            s += simd<float, 16>(tiny[t][j].template select<16, 1>(i * 16)) * (1.f / 4096.f);
                        s *= Drafting ? Log2E / 16.f : 1.f / 16.f;
                        if (pos + Tile > visible) s.merge(-1.e30f, offsets >= float(visible - pos - 16 * j));
                        peaks = max(peaks, s);
                        scores[t][j].template select<16, 1>(i * 16) = s;
                    }
                    const float high = hmax<float>(peaks);
                    mx[i] = high;
                    simd<float, 16> total = 0.f;
#pragma unroll
                    for (int j = 0; j < Slice; ++j) {
                        simd<float, 16> s = scores[t][j].template select<16, 1>(i * 16);
                        s = exp2((s - high) * (Drafting ? 1.f : Log2E));
                        scores[t][j].template select<16, 1>(i * 16) = s;
                        total += s;
                    }
                    sum[i] = reduce<float>(total, std::plus<>());
                }
                int tileid = ((index + (Drafting ? R : Q) * t) / R) * pieces + piece;
                if (block + t < size) {
                    block_store(meta + tileid * R * 2, mx);
                    block_store(meta + tileid * R * 2 + R, sum);
                }
#pragma unroll
                for (int j = 0; j < Slice; ++j) {
                    simd<Half, R * 16> high = scores[t][j];
                    hi[t][j] = high.template bit_cast_view<int>();
                    if constexpr (!Drafting) {
                        simd<Half, R * 16> low = (scores[t][j] - simd<float, R * 16>(high)) * (separate ? 4096.f : 1.f);
                        lo[t][j] = low.template bit_cast_view<int>();
                    }
                }
            }
#pragma unroll VUnroll
            for (int band = 0; band < Dim / 16; band += Bands) {
                simd<float, R * 16> y[Bands][Copies], yl[Bands][Copies];
#pragma unroll
                for (int u = 0; u < Bands; ++u)
#pragma unroll
                    for (int t = 0; t < Copies; t++) y[u][t] = yl[u][t] = 0.f;
#pragma unroll
                for (int j = 0; j < Slice; ++j) {
#pragma unroll
                    for (int u = 0; u < Bands; ++u) {
                        auto load =
                            load_2d<uint16_t, 16, 16, 1, false, true>(v, W, stop - 1, W, 16 * (band + u), pos + 16 * j);
                        simd<int, 128> b = load.template bit_cast_view<int>();
#pragma unroll
                        for (int t = 0; t < Copies; t++) {
                            auto& acc = y[u][t];
                            acc = xmx::dpas<8, R, float, float, int, int, fp, fp>(acc, b, hi[t][j]);
                            if constexpr (separate)
                                yl[u][t] = xmx::dpas<8, R, float, float, int, int, fp, fp>(yl[u][t], b, lo[t][j]);
                            else if constexpr (!Drafting)
                                acc = xmx::dpas<8, R, float, float, int, int, fp, fp>(acc, b, lo[t][j]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < Copies; t++) {
                    int tileid = ((index + (Drafting ? R : Q) * t) / R) * pieces + piece;
#pragma unroll
                    for (int u = 0; u < Bands; ++u) {
                        if constexpr (separate) y[u][t] += yl[u][t] * (1.f / 4096.f);
                        if (block + t < size)
                            store_2d<float, 16, R>(tmp + size_t(tileid) * Dim * R, Dim * 4 - 1, R - 1, Dim * 4 - 1,
                                                   16 * (band + u), 0, y[u][t]);
                    }
                }
            }
        });

    constexpr int T = 128, Vec = 8, Cols = Dim / Vec, Chunks = T / Cols;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> weights(pieces, h), pass(T * Vec, h);
        h.parallel_for<EndGqa<Tile, Drafting, Packed>>(
            sycl::nd_range<1>(size_t(heads) * T, T), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                using V = sycl::vec<float, Vec>;
                const int line = int(it.get_group(0)), lane = int(it.get_local_linear_id());
                const int last = Drafting ? pieces - 1 : (begin + line / QHeads) / Tile;
                const int anchor = (line / R) * pieces;
                const float* stat = meta + anchor * 2 * R + line % R;
                float high = -1.e30f;
                for (int j = lane; j <= last; j += T) high = sycl::fmax(high, stat[j * 2 * R]);
                high = sycl::reduce_over_group(it.get_group(), high, sycl::maximum<float>());
                float denom = 0.f;
                for (int j = lane; j <= last; j += T) {
                    float f = sycl::native::exp2((stat[j * 2 * R] - high) * (Drafting ? 1.f : Log2E));
                    weights[j] = f;
                    denom += stat[j * 2 * R + R] * f;
                }
                denom = sycl::reduce_over_group(it.get_group(), denom, sycl::plus<float>());
                sycl::group_barrier(it.get_group());
                V accum(0.f);
#pragma unroll 4
                for (int j = lane / Cols; j <= last; j += Chunks) {
                    const auto* p = tmp + ((anchor + j) * R + line % R) * Dim + (lane % Cols) * Vec;
                    accum = sycl::fma(*reinterpret_cast<const V*>(p), V(weights[j]), accum);
                }
#pragma unroll
                for (int j = 0; j < Vec; ++j) pass[lane * Vec + j] = accum[j];
                sycl::group_barrier(it.get_group());
#pragma unroll
                for (int d = lane; d < Dim; d += T) {
                    float val = 0.f;
#pragma unroll
                    for (int j = 0; j < Chunks; ++j) val += pass[j * Dim + d];
                    if constexpr (Drafting) {
                        const int idx = (line / 4 % rows) * Q + line / (4 * rows) * 4 + line % 4;
                        draft_out[idx * Dim + d] = Half(val / denom);
                    } else
                        out[line * Dim + d] = (val / denom) / (1.f + sycl::exp(-query[(line * 2 + 1) * Dim + d]));
                }
            });
    });
}
void draft_heads(sycl::queue& q, const Half* queries, const Half* k, const Half* v, Half* out, float* tmp, int seen,
                 int pitch) {
    grouped_attention<64, true>(q, nullptr, nullptr, queries, k, v, nullptr, out, tmp, 16, seen, pitch);
}
void decode_heads(sycl::queue& q, const float* query, const float* norm, const Half* k, const Half* v, float* out,
                  float* tmp, int rows, int begin, int capacity, bool packed) {
    // Select by the absolute position of each row, including a window
    // spanning the crossover. A proposal may never change the arithmetic
    // for a target row just because some other token is checked with it.
    if (packed) {
        grouped_attention<128, false, true>(q, query, norm, nullptr, k, v, out, nullptr, tmp, rows, begin, capacity);
        return;
    }
    const int first = std::clamp(LongKeys - begin, 0, rows);
    if (first) grouped_attention<64, false>(q, query, norm, nullptr, k, v, out, nullptr, tmp, first, begin, capacity);
    if (first < rows)
        grouped_attention<128, false>(q, query + 2 * first * StateWidth, norm + first * StateWidth, nullptr, k, v,
                                      out + first * StateWidth, nullptr, tmp, rows - first, begin + first, capacity);
}
} // namespace strata::minicpmo
