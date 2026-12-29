// MiniCPM-o only. Both K sizes divide cleanly into four-block steps.
// Reuse the Q8_1 input and its 16-value integer sums for two output rows.
#include "engine.hpp"
#include "blocks.hpp"
#include "strata/sycl_math.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace strata::minicpmo {
namespace {
struct Activation {
    sycl::int4 lo, hi;
    float x, y;
    int a, b;
};

// Two integer dot products per lane, with GGUF scale and minimum.
struct Weight {
    sycl::int4 lo, hi;
    float d, e, m, n;
};

inline int dot(sycl::int4 w, sycl::int4 x) {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = dp4a(w[i], x[i], sum);
    return sum;
}

template <bool Six> inline Activation read_activation(const Q8Block* input, int group) {
    const Q8Block* r = input + (Six ? 4 * (group >> 2) + ((group & 3) >> 1) : (group & ~1));
    sycl::int4 x, y;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = (group & 1) * 4 + i;
        x[i] = r->code[k];
        y[i] = r[Six ? 2 : 1].code[k];
    }
    return {x, y, float(r->d), float(r[Six ? 2 : 1].d), dot(x, sycl::int4(0x01010101)), dot(y, sycl::int4(0x01010101))};
}

inline Weight read_weight(const uint8_t* block, int group) {
    const auto f = q4_factors(block, group / 2);
    const auto t = reinterpret_cast<const sycl::int4*>(block + 16)[group];
    return {t & 0x0f0f0f0f,       (t >> 4) & 0x0f0f0f0f,   f.d * (f.scale & 255),
            f.d * (f.scale >> 8), f.m * (f.minimum & 255), f.m * (f.minimum >> 8)};
}

inline Weight read_six(const uint8_t* row, int k, int g) {
    constexpr int blocks = Width / 256;
    const auto* b = row + 208 * k;
    const auto* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * (g >> 2) + (g & 3);
    const float d = float(reinterpret_cast<const Half*>(row + 208 * blocks)[k]);
    const auto* qq = reinterpret_cast<const sycl::uint4*>(b);
    const auto l = qq[g], h = qq[8 + 2 * (g >> 2) + (g & 1)] >> (2 * ((g & 3) / 2));
    const auto x = ((l & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u)) + 0x60606060u;
    const auto y = (((l >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u)) + 0x60606060u;
    return {sycl::bit_cast<sycl::int4>(x ^ 0x80808080u),
            sycl::bit_cast<sycl::int4>(y ^ 0x80808080u),
            d * sc[0],
            d * sc[4],
            0.f,
            0.f};
}

template <bool Six, int M, int K> void project(sycl::queue& q, const uint8_t* w, const Q8Block* x, float* out, int n) {
    constexpr int blocks = K / 256;
    // Two adjacent channels amortize Q8 loads, but for narrow
    // projections give each subgroup an output at low row counts.
    constexpr bool large = K == StateWidth && M >= 5;
    constexpr int rows = !Six && ((K == Width && M <= 2) || (K == StateWidth && !large)) ? 1 : 2;
    static_assert(K == 2048 || K == 4096);
    auto prop = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size < (Six || large) ? 256 : 128 > };
    q.parallel_for(sycl::nd_range<1>{size_t(n / rows) * 32, 128}, prop,
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const int i = int(it.get_global_linear_id()), lane = i % 32, row = i / 32 * rows;
                       float sum[rows][M]{};
#pragma unroll
                       for (int k = lane >> 3; k < blocks; k += 4) {
                           Weight weight[rows];
#pragma unroll
                           for (int r = 0; r < rows; ++r) {
                               if constexpr (Six)
                                   weight[r] = read_six(w + size_t(row + r) * blocks * 210, k, lane % 8);
                               else
                                   weight[r] = read_weight(w + ((row + r) * blocks + k) * 144, lane % 8);
                           }
#pragma unroll
                           for (int j = 0; j < M; ++j) {
                               const auto a = read_activation<Six>(x + (j * blocks + k) * 8, lane % 8);
#pragma unroll
                               for (int r = 0; r < rows; ++r) {
                                   const auto b = weight[r];
                                   if constexpr (Six)
                                       sum[r][j] += a.x * b.d * dot(b.lo, a.lo) + a.y * b.e * dot(b.hi, a.hi);
                                   else
                                       sum[r][j] += a.x * (b.d * dot(b.lo, a.lo) - b.m * a.a) +
                                                    a.y * (b.e * dot(b.hi, a.hi) - b.n * a.b);
                               }
                           }
                       }
#pragma unroll
                       for (int r = 0; r < rows; ++r)
#pragma unroll
                           for (int j = 0; j < M; ++j) {
                               float v = sum[r][j];
#pragma unroll
                               for (int mask = 16; mask; mask >>= 1)
                                   v += sycl::permute_group_by_xor(it.get_sub_group(), v, mask);
                               if (lane == 0) out[j * n + row + r] = v;
                           }
                   });
}

template <int M> void dispatch(sycl::queue& q, const Matrix& matrix, const uint8_t* activations, float* y) {
    const auto* x = reinterpret_cast<const Q8Block*>(activations);
    if (matrix.type == 14)
        project<true, M, Width>(q, matrix.raw, x, y, matrix.out);
    else if (matrix.in == Width)
        project<false, M, Width>(q, matrix.raw, x, y, matrix.out);
    else
        project<false, M, StateWidth>(q, matrix.raw, x, y, matrix.out);
}
} // namespace

// Q6_K has eight 210-byte blocks per projection row. Align their
// 16-byte loads by moving the scales to the end of the same row.
void pack_q6_rows(sycl::queue& q, uint8_t* data, int out) {
    constexpr int blocks = Width / 256;
    constexpr int stride = blocks * 210;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> row(stride / 2, h);
        h.parallel_for(sycl::nd_range<1>(size_t(out) * 128, 128), [=](sycl::nd_item<1> it) {
            auto* p = reinterpret_cast<uint16_t*>(data + size_t(it.get_group(0)) * stride);
            const int lane = int(it.get_local_linear_id());
            for (int i = lane; i < stride / 2; i += 128) row[i] = p[i];
            it.barrier(sycl::access::fence_space::local_space);
            for (int i = lane; i < stride / 2; i += 128)
                p[i] = row[i < 104 * blocks ? i + i / 104 : (i - 104 * blocks) * 105 + 104];
        });
    });
}
void dense_rows(sycl::queue& q, const Matrix& matrix, const uint8_t* activations, float* y, int n) {
    if (!((matrix.type == 12 && (matrix.in == Width || matrix.in == StateWidth)) ||
          (matrix.type == 14 && matrix.in == Width)) ||
        matrix.out % 8)
        throw std::logic_error("Unexpected MiniCPM-o dense projection");
    switch (n) {
        case 1:
            return dispatch<1>(q, matrix, activations, y);
        case 2:
            return dispatch<2>(q, matrix, activations, y);
        case 3:
            return dispatch<3>(q, matrix, activations, y);
        case 4:
            return dispatch<4>(q, matrix, activations, y);
        case 5:
            return dispatch<5>(q, matrix, activations, y);
        case 6:
            return dispatch<6>(q, matrix, activations, y);
        case 7:
            return dispatch<7>(q, matrix, activations, y);
        case 8:
            return dispatch<8>(q, matrix, activations, y);
        default:
            throw std::logic_error("Expected 1..8 input rows");
    }
}

} // namespace strata::minicpmo
