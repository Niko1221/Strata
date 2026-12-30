#include "engine.hpp"
#include <algorithm>
#include <oneapi/mkl/blas.hpp>
#include <limits>

namespace strata::minicpmo {
static_assert(QHeads % KVHeads == 0 && Dim == 256 && KeyTile == 64);

// After prompt SDPA, each work-group owns a disjoint 16-by-256
// rectangle. Transpose pairs of halfs in place so DPAS can read a
// complete key panel with ordinary aligned block loads.
void prepare_keys(sycl::queue& q, State& state, int length, int pitch) {
    if (state.packed || pitch % 128 || length < 1 || length > pitch)
        throw std::invalid_argument("MiniCPM-o: invalid key panel");
    int tiles = (length + 15) / 16;
    auto* base = reinterpret_cast<uint32_t*>(state.keys);
    q.submit([&](sycl::handler& h) {
        constexpr int pairs = Dim / 2;
        sycl::local_accessor<uint32_t, 1> scratch(16 * (pairs + 1), h);
        h.parallel_for(sycl::nd_range<1>(size_t(tiles) * KVHeads * 256, 256), [=](sycl::nd_item<1> it) {
            const int group = int(it.get_group(0)), lane = int(it.get_local_linear_id());
            auto* p = base + (group / tiles * pitch + group % tiles * 16) * pairs;
#pragma unroll
            for (int r = 0; r < 16; r += 2)
                scratch[(r + lane / pairs) * (pairs + 1) + lane % pairs] = p[r * pairs + lane];
            it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
            for (int c = 0; c < pairs; c += 16) p[c * 16 + lane] = scratch[(lane % 16) * (pairs + 1) + lane / 16 + c];
        });
    });
    state.packed = true;
}

void attention(sycl::queue& q, Workspace& w, const Layer& l, State& s, int rows, int begin, int capacity) {
#ifdef STRATA_MINICPMO_SDPA
    const bool fused = rows >= 256 && rows % 256 == 0 && begin % 256 == 0;
#else
    constexpr bool fused = false;
#endif
    const bool tiled = s.packed;
    if (tiled && rows > 8) throw std::logic_error("MiniCPM-o: panel after packed decode");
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
                    const int h = fused ? head * rows + row : (head / repeat * rows + row) * repeat + head % repeat;
                    packed[h * Dim + d] = Half(y);
                } else {
                    qf[qi + d] = y;
                }
            } else {
                const int at = (k * capacity + begin + row) * Dim + d;
                const int slot = begin + row;
                const int dest =
                    tiled ? (k * capacity + slot / 16 * 16) * Dim + (d / 2) * 32 + slot % 16 * 2 + d % 2 : at;
                kc[dest] = Half(y);
                vc[at] = Half(value[ki + d]);
            }
        });
    });

    // Keep the eight queries of a KV head together. A panel only scores
    // keys up to its final row, including the prefix of earlier chunks.
    auto* out = w.mix;
    auto* parts = w.partial;
    if (rows > 8) {
        // The query panel has been consumed when its attention epilogue
        // runs. Reuse it for the FP16 input of the output projection.
        using T = oneapi::mkl::transpose;
        using oneapi::mkl::blas::column_major::gemm;
        constexpr int repeat = QHeads / KVHeads;
#ifdef STRATA_MINICPMO_SDPA
        if (fused) {
            prompt_attention(q, w, s, rows, begin, capacity);
            const auto* heads = reinterpret_cast<const Half*>(qf);
            q.parallel_for(sycl::range<1>(size_t(rows) * QHeads * Dim), [=](sycl::id<1> idx) {
                const int i = int(idx[0]), row = i / (QHeads * Dim);
                const int head = i / Dim % QHeads;
                const float g = query[(2 * (i / Dim) + 1) * Dim + i % Dim];
                packed[i] = Half(float(heads[(head * rows + row) * Dim + i % Dim]) / (1.f + sycl::exp(-g)));
            });
            return;
        }
#endif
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
            packed[i] = Half(qf[packed_head * Dim + i % Dim] / (1.f + sycl::exp(-g)));
        });
        return;
    }

    decode_heads(q, query, qf, kc, vc, out, parts, rows, begin, capacity, tiled);
}
} // namespace strata::minicpmo
