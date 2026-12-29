#include "engine.hpp"
#include <algorithm>
#include <oneapi/mkl/blas.hpp>
#include <limits>

namespace strata::minicpmo {
static_assert(QHeads % KVHeads == 0 && Dim == 256 && KeyTile == 128);

void attention(sycl::queue& q, Workspace& w, const Layer& l, State& s, int rows, int begin, int capacity) {
    const auto* query = w.qkv;
    const auto* key = w.keys;
    const auto* value = w.values;
    const auto* pos = w.positions;
    auto* qf = w.z;
    auto* packed = w.input;
    const auto* qnorm = l.norm;
    const auto* knorm = l.key_norm;
    auto* kc = s.keys;
    auto* vc = s.values;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> rotated(Rot, h);
        h.parallel_for(sycl::nd_range<1>(size_t(QHeads + KVHeads) * rows * Dim, Dim), [=](sycl::nd_item<1> it) {
            const int d = int(it.get_local_linear_id());
            const int row = int(it.get_group(0)) / (QHeads + KVHeads);
            const int head = int(it.get_group(0)) % (QHeads + KVHeads);
            const int k = head - QHeads;
            const bool is_q = k < 0;
            const int qi = (row * QHeads + head) * Dim, ki = (row * KVHeads + k) * Dim;
            const float v = is_q ? query[2 * qi + d] : key[ki + d];
            const float sq = sycl::reduce_over_group(it.get_group(), v * v, sycl::plus<float>());
            float y = v * sycl::rsqrt(sq / Dim + Epsilon) * (is_q ? qnorm[d] : knorm[d]);
            if (d < Rot) rotated[d] = y;
            it.barrier(sycl::access::fence_space::local_space);
            if (d < Rot) {
                const int p = d % (Rot / 2);
                const auto xyz = pos[row];
                const int t = p % 3 == 0 ? xyz.t : p % 3 == 1 ? xyz.y : xyz.x;
                const float angle = float(t) * sycl::pow(Theta, -2.f * p / Rot);
                const float other = d < Rot / 2 ? -rotated[p + Rot / 2] : rotated[p];
                y = y * sycl::cos(angle) + other * sycl::sin(angle);
            }
            if (is_q) {
                if (rows > 8) {
                    constexpr int repeat = QHeads / KVHeads;
                    const int h = (head / repeat * rows + row) * repeat + head % repeat;
                    packed[h * Dim + d] = Half(y);
                } else {
                    qf[qi + d] = y;
                }
            } else {
                const int at = (k * capacity + begin + row) * Dim + d;
                kc[at] = Half(y);
                vc[at] = Half(value[ki + d]);
            }
        });
    });

    // Keep the eight queries of a KV head together. A panel only scores
    // keys up to its final row, including the prefix of earlier chunks.
    auto* out = w.mix;
    auto* parts = w.partial;
    if (rows > 8) {
        using T = oneapi::mkl::transpose;
        using oneapi::mkl::blas::column_major::gemm;
        constexpr int repeat = QHeads / KVHeads;
        for (int offset = 0; offset < rows; offset += AttnRows) {
            const int count = std::min(AttnRows, rows - offset);
            const int keys = begin + offset + count;
            const int ld = (keys + 31) & ~31;
            auto* prob = reinterpret_cast<Half*>(parts + ld * count * repeat);
            for (int kh = 0; kh < KVHeads; ++kh) {
                const int q0 = (kh * rows + offset) * repeat * Dim;
                gemm(q, T::trans, T::nontrans, keys, count * repeat, Dim, 1.f / 16,
                     kc + kh * capacity * Dim, Dim, packed + q0, Dim, 0.f, parts, ld);
                constexpr int wg = 256;
                q.parallel_for(sycl::nd_range<1>(size_t(count) * repeat * wg, wg), [=](sycl::nd_item<1> it) {
                    const int line = int(it.get_group(0));
                    const int d = int(it.get_local_linear_id());
                    float* scores = parts + line * ld;
                    const int stop = begin + offset + line / repeat + 1;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int i = d; i < stop; i += wg) mx = sycl::fmax(mx, scores[i]);
                    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                    float sum = 0.f;
                    for (int i = d; i < stop; i += wg) sum += sycl::exp(scores[i] - mx);
                    const float inv = 1.f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                    for (int i = d; i < keys; i += wg)
                        prob[line * ld + i] = Half(i < stop ? sycl::exp(scores[i] - mx) * inv : 0.f);
                });
                gemm(q, T::nontrans, T::nontrans, Dim, count * repeat, keys, 1.f,
                     vc + kh * capacity * Dim, Dim, prob, ld, 0.f, qf + q0, Dim);
            }
        }
        q.parallel_for(sycl::range<1>(size_t(rows) * QHeads * Dim), [=](sycl::id<1> idx) {
            const int i = int(idx[0]), row = i / (QHeads * Dim);
            const int head = i / Dim % QHeads;
            const int packed_head = (head / repeat * rows + row) * repeat + head % repeat;
            const float g = query[(2 * (i / Dim) + 1) * Dim + i % Dim];
            out[i] = qf[packed_head * Dim + i % Dim] / (1.f + sycl::exp(-g));
        });
        return;
    }

    // Decode. One work-group loads a KV panel for the eight heads that
    // share it. Preserve the reduction order within each query.
    constexpr int repeat = QHeads / KVHeads, stride = Dim + 2;
    const int splits = (begin + rows + KeyTile - 1) / KeyTile;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> scores(repeat * KeyTile, h);
        sycl::local_accessor<float, 1> queries(repeat * Dim, h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows) * KVHeads * splits * Dim, Dim),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int group = int(it.get_group(0));
            const int first = group % splits * KeyTile;
            const int kv_line = group / splits;
            const int end = sycl::min(KeyTile, begin + kv_line / KVHeads + 1 - first);
            if (end <= 0) return;
            const int base = (kv_line % KVHeads * capacity + first) * Dim;
            auto sg = it.get_sub_group();
            const int lane = int(sg.get_local_linear_id()), warp = int(sg.get_group_linear_id());
            const int d = int(it.get_local_linear_id());
            const int group0 = kv_line * repeat * splits + group % splits;
            float acc[repeat]{};
#pragma unroll
            for (int r = 0; r < repeat; ++r) {
                queries[r * Dim + d] = qf[(kv_line * repeat + r) * Dim + d];
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (int k = warp; k < end; k += Dim / 16) {
                float dot[repeat]{};
#pragma unroll
                for (int u = 0; u < Dim / 16; ++u) {
                    const int j = u * 16 + lane;
                    const float v = float(kc[base + k * Dim + j]);
#pragma unroll
                    for (int r = 0; r < repeat; ++r)
                        dot[r] = sycl::fma(queries[r * Dim + j], v, dot[r]);
                }
#pragma unroll
                for (int r = 0; r < repeat; ++r) {
                    const float a = sycl::reduce_over_group(sg, dot[r], sycl::plus<float>()) * (1.f / 16);
                    if (lane == 0) scores[k * repeat + r] = a;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            // One subgroup handles one head. Each of its first eight lanes
            // owns a 16-key subtotal, preserving the two-stage SIMD16 sum.
            // Reuse the query scratch for the two values needed by the merge.
            if (warp < repeat) {
                const int r = warp;
                static_assert(KeyTile % 16 == 0 && KeyTile <= 16 * 16 && repeat <= Dim / 16);
                constexpr int strips = KeyTile / 16;
                float row[strips];
                float m = -std::numeric_limits<float>::infinity();
#pragma unroll
                for (int i = 0; i < strips; ++i) {
                    const int k = i * 16 + lane;
                    row[i] = k < end ? scores[k * repeat + r] : -std::numeric_limits<float>::infinity();
                    m = sycl::fmax(m, row[i]);
                }
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                float term = 0.f;
#pragma unroll
                for (int i = 0; i < strips; ++i) {
                    const int k = i * 16 + lane;
                    const float v = sycl::exp(row[i] - m);
                    if (k < end) scores[k * repeat + r] = v;
                    const float a = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                    if (lane == i) term = a;
                }
                const float sum = sycl::reduce_over_group(sg, term, sycl::plus<float>());
                if (lane == 0) {
                    queries[r] = m;
                    queries[repeat + r] = sum;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll 16
            for (int k = 0; k < end; ++k) {
                const float v = float(vc[base + k * Dim + d]);
#pragma unroll
                for (int r = 0; r < repeat; ++r)
                    acc[r] = sycl::fma(scores[k * repeat + r], v, acc[r]);
            }
#pragma unroll
            for (int r = 0; r < repeat; ++r) {
                auto* part = parts + size_t(group0 + r * splits) * stride;
                part[d] = acc[r];
                if (d == 0) {
                    part[Dim] = queries[r];
                    part[Dim + 1] = queries[repeat + r];
                }
            }
        });
    });
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * QHeads * Dim, Dim), [=](sycl::nd_item<1> it) {
        const int line = int(it.get_group(0)), d = int(it.get_local_linear_id());
        const int tiles = (begin + line / QHeads) / KeyTile + 1;
        const auto* p = parts + size_t(line) * splits * stride;
        float mx = p[Dim];
        for (int i = 1; i < tiles; ++i) mx = sycl::fmax(mx, p[i * stride + Dim]);
        float num = 0, denom = 0;
        for (int i = 0; i < tiles; ++i) {
            const float f = sycl::exp(p[i * stride + Dim] - mx);
            num += f * p[i * stride + d];
            denom += f * p[i * stride + Dim + 1];
        }
        const float g = query[(2 * line + 1) * Dim + d];
        out[line * Dim + d] = (num / denom) / (1.f + sycl::exp(-g));
    });
}
} // namespace strata::minicpmo
