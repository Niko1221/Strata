// One group of 16 lanes per output feature. Share the two Q4_K projections
// and apply each weight to a pair of rows when the expert was selected twice.
#include "blocks.hpp"
#include "engine.hpp"
#include "../kernels/cuda/qwen4_route_device.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/sycl_math.hpp"

namespace strata::minicpmo {
namespace {

constexpr int GateBytes = Hidden * Width / 256 * 144;
static_assert(Width == 2048 && Hidden == 512);

struct Q4Input {
    int lo0, lo1, hi0, hi1;
    float d, e;
    int lo_sum, hi_sum;
};
struct Q4Weight {
    int x, y;
    Q4Factors factors;
};

inline Q4Weight get_q4(const uint8_t* block, int lane) {
    const auto* words = reinterpret_cast<const uint32_t*>(block + 16) + 8 * (lane / 4) + lane % 4;
    return {int(words[0]), int(words[4]), q4_factors(block, lane / 4)};
}

inline float dot(const Q4Weight& w, const Q4Input& a) {
    constexpr int mask = 0x0f0f0f0f;
    const int i = dp4a(w.y & mask, a.lo1, dp4a(w.x & mask, a.lo0, 0));
    const int j = dp4a((w.y >> 4) & mask, a.hi1, dp4a((w.x >> 4) & mask, a.hi0, 0));
    const auto f = w.factors;
    // Match native_expert_grouped: the low term rounds before the high
    // term is accumulated. Reversing these FMAs can change the next Q8 codes.
    const float u = sycl::fma(a.e, float(j * (f.scale >> 8)), a.d * (i * (f.scale & 255)));
    const float v = sycl::fma(a.e, float(a.hi_sum * (f.minimum >> 8)), a.d * (a.lo_sum * (f.minimum & 255)));
    return sycl::fma(f.d, u, -(f.m * v));
}

inline float reduce(sycl::sub_group sg, float v) {
#pragma unroll
    for (int j = 8; j > 0; j >>= 1) v += sycl::permute_group_by_xor(sg, v, j);
    return v;
}

template <int Rows>
inline void gate_up(const uint8_t* base, const Q4Input* act, int first, int row, int lane, const int* tok, float* gate,
                    float* up, sycl::sub_group sg) {
    float g[Rows]{}, u[Rows]{};
    const uint8_t* data = base + 1152 * row;
    const int id[2] = {tok[first], tok[Rows == 2 ? first + 1 : first]};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const Q4Weight a = get_q4(data + 144 * k, lane);
        const Q4Weight b = get_q4(data + GateBytes + 144 * k, lane);
#pragma unroll
        for (int e = 0; e < Rows; ++e) {
            const auto x = act[(id[e] * 8 + k) * 16 + lane];
            g[e] += dot(a, x);
            u[e] += dot(b, x);
        }
    }
#pragma unroll
    for (int e = 0; e < Rows; ++e) {
        const float gv = reduce(sg, g[e]), uv = reduce(sg, u[e]);
        if (lane == 0) {
            gate[(first + e) * Hidden + row] = gv;
            up[(first + e) * Hidden + row] = uv;
        }
    }
}

struct Q6Input {
    int x, y;
    float d, e;
};
static_assert(sizeof(Q4Input) == 2 * sizeof(Q6Input));
struct Q6Weight {
    int lo, hi, s0, s1;
    float d;
};

inline Q6Weight get_q6(const uint8_t* data, int row, int block, int lane) {
    const auto* w = data + row * 416 + block * 208;
    const auto* codes = reinterpret_cast<const uint32_t*>(w);
    const int j = lane / 16, i = lane % 16;
    const auto* sc = reinterpret_cast<const int8_t*>(w + 192 + j * 8 + i / 4);
    const uint32_t lo = codes[lane], hi = codes[32 + j * 8 + i % 8] >> ((i / 8) * 2);
    auto centered = [](unsigned v) { return int((v + 0x60606060u) ^ 0x80808080u); };
    const int a = centered((lo & 0x0f0f0f0fu) | ((hi << 4) & 0x30303030u));
    const int b = centered(((lo >> 4) & 0x0f0f0f0fu) | (hi & 0x30303030u));
    const float d = float(reinterpret_cast<const Half*>(data + Width * 416)[2 * row + block]);
    return {a, b, sc[0], sc[4], d};
}

inline float dot(const Q6Weight& w, const Q6Input& a) {
    return w.d * sycl::fma(a.e, float(dp4a(w.hi, a.y, 0) * w.s1), a.d * (dp4a(w.lo, a.x, 0) * w.s0));
}

template <bool Six, int Rows, int Cols>
inline void down_tile(const uint8_t* base, const Q4Input* act, int first, int row, int lane, const int* slots,
                      float* out, sycl::sub_group sg) {
#pragma clang fp contract(off)
    float sum[Cols][Rows]{};
    const auto* data = base + 2 * GateBytes;
#pragma unroll 2
    for (int k = 0; k < (Six ? 4 : 2); ++k) {
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            if constexpr (Six) {
                const auto w = get_q6(data, row + c, k / 2, lane + 16 * (k % 2));
                const auto* input = reinterpret_cast<const Q6Input*>(act);
#pragma unroll
                for (int e = 0; e < Rows; ++e)
                    sum[c][e] += dot(w, input[(first + e) * 64 + lane * 2 + (k / 2) * 32 + k % 2]);
            } else {
                const auto w = get_q4(data + (row + c) * 288 + k * 144, lane);
#pragma unroll
                for (int e = 0; e < Rows; ++e) sum[c][e] += dot(w, act[(first + e) * 32 + lane + k * 16]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Cols; ++c)
#pragma unroll
        for (int e = 0; e < Rows; ++e) {
            const float v = reduce(sg, sum[c][e]);
            if (lane == 0) out[slots[first + e] * Width + row + c] = v;
        }
}

// Form the lane records directly from the two halves of a 32-value
// activation block. SwiGLU and the quantizer retain their native order.
template <bool Swish, bool Six>
inline void record(sycl::nd_item<1> it, int i, const float* x, const float* up, Q4Input* y) {
    const int lane = i % 32;
    auto sg = it.get_sub_group();
    sycl::float4 v = reinterpret_cast<const sycl::float4*>(x)[i];
    if constexpr (Swish) {
        const sycl::float4 z = reinterpret_cast<const sycl::float4*>(up)[i];
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = (v[j] / (1.f + sycl::native::exp(-v[j]))) * z[j];
    }
    float high = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) high = sycl::fmax(high, sycl::fabs(v[j]));
#pragma unroll
    for (int shift = 4; shift; shift /= 2) high = sycl::fmax(high, sycl::permute_group_by_xor(sg, high, shift));
    const float d = kernels::q8_1_finite(high / 127.f);
    sycl::vec<int8_t, 4> codes;
#pragma unroll
    for (int j = 0; j < 4; j++) codes[j] = kernels::q8_1_quant(v[j], d, high);
    const int a = sycl::bit_cast<int>(codes);
    const float dx = float(Half(d));
    if constexpr (Six) {
        const int b = sycl::permute_group_by_xor(sg, a, 16);
        const float dy = sycl::permute_group_by_xor(sg, dx, 16);
        if (lane < 16) reinterpret_cast<Q6Input*>(y)[i / 64 * 32 + 2 * lane + i / 32 % 2] = {a, b, dx, dy};
    } else {
        const int b = sycl::permute_group_by_xor(sg, a, 4);
        const int c = sycl::permute_group_by_xor(sg, a, 8);
        const int e = sycl::permute_group_by_xor(sg, a, 12);
        const float dy = sycl::permute_group_by_xor(sg, dx, 8);
        if (lane % 16 < 4) {
            constexpr int ones = 0x01010101;
            y[i / 16 * 4 + lane % 4] = {
                a, b, c, e, dx, dy, dp4a(ones, b, dp4a(ones, a, 0)), dp4a(ones, e, dp4a(ones, c, 0))};
        }
    }
}

template <bool Swish, bool Six> void records(sycl::queue& q, const float* x, const float* up, Q4Input* y, int size) {
    q.parallel_for(sycl::nd_range<1>(size_t(size) / 4, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       record<Swish, Six>(it, int(it.get_global_linear_id()), x, up, y);
                   });
}

// A 16-lane reduction owns a small run of output columns. A larger
// run amortizes the extra Q6_K scale and activation reads for a panel.
template <bool Six, int Cols, int Subgroup>
void down(sycl::queue& q, const unsigned long long* ptr, const int* starts, const int* count, const int* slots,
          const float* gate, const float* up, Q4Input* act, float* out, int rows) {
    records<true, Six>(q, gate, up, act, rows * Routes * Hidden);
    q.parallel_for(sycl::nd_range<2>{{size_t(rows * Routes), Width * 16 / Cols}, {1, 128}},
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(Subgroup)]] {
                       const int id = int(it.get_global_id(0));
                       if (id >= *count) return;
                       const int i = int(it.get_global_id(1)), row = i / 16 * Cols, lane = i % 16;
                       const uint8_t* w = reinterpret_cast<const uint8_t*>(ptr[id]);
                       const int end = starts[id + 1];
                       int j = starts[id];
                       for (; j + 1 < end; j += 2)
                           down_tile<Six, 2, Cols>(w, act, j, row, lane, slots, out, it.get_sub_group());
                       if (j < end) down_tile<Six, 1, Cols>(w, act, j, row, lane, slots, out, it.get_sub_group());
                   });
}
} // namespace

// Give the router and its Q8 activation packer disjoint workgroups in
// the same launch. Both read the normalized row, neither needs route IDs.
void router_inputs(sycl::queue& q, const float* x, const float* router, float* scores, Half* scratch, int rows) {
    constexpr int cols = Experts + 1;
    const int buffers = rows * (Width / 4);
    auto* y = reinterpret_cast<Q4Input*>(scratch);
    const int router_size = rows * cols * 128;
    q.parallel_for(sycl::nd_range<1>(router_size + buffers, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const int i = it.get_global_linear_id();
                       if (i < buffers)
                           record<false, false>(it, i, x, nullptr, y);
                       else
                           project_coefficients(it, x, router, scores, (i - buffers) / 128, cols);
                   });
}

// One subgroup routes one row. The top eight are distinct, so a bit per
// row also gives the run length and an occurrence's rank within that run.
// Group order remains the order in which experts first appeared.
void route_window(sycl::queue& q, Workspace& w, const uint8_t* cache, size_t stride, int rows) {
    constexpr int team = 32 * Draft::MaxStep;
    constexpr int capacity = Routes * Draft::MaxStep;
    static_assert(capacity < 256 && Draft::MaxStep <= 8);
    const int n = rows * Routes;
    auto* logits = w.scores;
    auto* weights = w.weights;
    auto* pointers = w.blobs;
    auto* starts = w.starts;
    auto* count = w.groups;
    auto* slots = w.slots;
    auto* tokens = w.entry;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t> ids(capacity, h), marks(Experts + 1, h), offsets(Experts + 1, h);
        h.parallel_for(sycl::nd_range<1>(team, team), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const int i = int(it.get_local_linear_id()), row = i / 32, lane = i % 32;
            if (row < rows) {
                const float* scores = logits + row * (Experts + 1);
                kernels::router_device::route_row<Experts, Top>(scores, &ids[row * Routes], weights + row * Routes,
                                                                lane);
                if (lane == Top) {
                    ids[row * Routes + Top] = Experts;
                    weights[row * Routes + Top] = 1.f / (1.f + sycl::exp(-scores[Experts]));
                }
            }
            for (int j = i; j <= Experts; j += team) marks[j] = 0;
            it.barrier(sycl::access::fence_space::local_space);

            using Mask = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;
            const int e = i < n ? ids[i] : 0;
            if (i < n) Mask(marks[e]).fetch_or(1 << (i / Routes));
            it.barrier(sycl::access::fence_space::local_space);

            // A single scan computes the group number and its starting
            // offset. Both the offset and its final sum fit in eight bits.
            const int mask = marks[e];
            const int rank = i < n ? sycl::popcount(mask & ((1 << (i / Routes)) - 1)) : 0;
            const bool first = i < n && rank == 0;
            const int packed = first ? 256 + sycl::popcount(mask) : 0;
            const int prefix = sycl::exclusive_scan_over_group(it.get_group(), packed, sycl::plus<int>());
            const int group = prefix >> 8;
            if (first) {
                pointers[group] = reinterpret_cast<unsigned long long>(cache + stride * e);
                starts[group] = offsets[e] = prefix & 255;
            }
            if (i == team - 1) {
                starts[group] = n;
                *count = group;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (i < n) {
                const int dest = offsets[e] + rank;
                slots[dest] = i;
                tokens[dest] = i / Routes;
            }
        });
    });
}

void expert_rows(sycl::queue& q, bool six, const unsigned long long* ptr, const int* starts, const int* count,
                 const int* slots, const int* tokens, const float* unpacked, uint8_t* scratch, Half* extra, float* out,
                 int n) {
    const int units = n * Routes * Hidden;
    auto* gate = reinterpret_cast<float*>(scratch);
    auto* up = gate + units;
    auto* act = reinterpret_cast<Q4Input*>(extra);
    // A short request already produced records alongside the router.
    if (unpacked) records<false, false>(q, unpacked, nullptr, act, n * Width);
    q.parallel_for(sycl::nd_range<2>{{size_t(n * Routes), Hidden * 16}, {1, 128}},
                   [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                       const int id = int(it.get_global_id(0));
                       if (id >= *count) return;
                       const int i = int(it.get_global_id(1)), row = i / 16, lane = i % 16;
                       const uint8_t* w = reinterpret_cast<const uint8_t*>(ptr[id]);
                       const int end = starts[id + 1];
                       int j = starts[id];
                       for (; j + 1 < end; j += 2)
                           gate_up<2>(w, act, j, row, lane, tokens, gate, up, it.get_sub_group());
                       if (j < end) gate_up<1>(w, act, j, row, lane, tokens, gate, up, it.get_sub_group());
                   });
    if (six) {
        if (n <= 2)
            down<true, 2, 16>(q, ptr, starts, count, slots, gate, up, act, out, n);
        else
            down<true, 4, 16>(q, ptr, starts, count, slots, gate, up, act, out, n);
    } else if (n == 1)
        down<false, 2, 16>(q, ptr, starts, count, slots, gate, up, act, out, n);
    else
        down<false, 2, 32>(q, ptr, starts, count, slots, gate, up, act, out, n);
}
} // namespace strata::minicpmo
