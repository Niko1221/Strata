// Qwen4 DFlash 2 candidate selection on Battlemage. Only draft scores are
// approximated. The verifier always computes the target token independently.
#include "../qwen4_draft_head.hpp"
#include "strata/kqp_b70.hpp"
#if defined(STRATA_XMX_SG16)
#include "strata/sycl_math.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#endif

namespace strata::kernels::qwen4_draft_head {
#if defined(STRATA_XMX_SG16)
namespace {

// Fit the signed four-level code {-3,-1,1,3} by alternating nearest codes
// and least squares scale updates. Pack the interleaved partitions in
// consecutive runs so the selection subgroup reads adjacent scores. The
// resident Q6_K rows and the indices used for refinement stay unchanged.
void convert_weights(sycl::queue& q, Planes w, int pad, int* words, uint16_t* scales) {
    q.parallel_for(sycl::range<1>(size_t(pad) * 64), [=](sycl::id<1> id) {
        const int j = id[0], lane = j % 16, b = (j / 16) % 64;
        const int col = j / 1024 * 16 + lane;
        const int span = pad / partitions;
        const int row = col % span * partitions + col / span;
        const int block = row * 8 + b / 8, section = b % 8;
        const int g = 4 * (section / 4) + 2 * (section % 2);
        const int first = g * 16, firsth = (section / 4) * 32;
        const float d = row < w.n ? float(w.d[block]) : 0.f;
        float vals[32], sum = 0.f;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            float v = 0;
            if (row < w.n) {
                const int low = (w.low[block * 128 + first + i] >> (4 * ((section % 4) / 2))) & 15;
                const int high = (w.high[block * 64 + firsth + i] >> (2 * (section % 4))) & 3;
                const auto sc = int8_t(w.scales[block * 16 + 2 * (g + i / 16) + (section % 4) / 2]);
                v = (low + 16 * high - 32) * (d * float(sc));
            }
            sum += sycl::fabs(v);
            vals[i] = v;
        }
        float s = sum * (1.f / 48);
        uint32_t a = 0, c = 0;
#pragma unroll
        for (int iteration = 0; iteration < 3; iteration++) {
            int denom = 32;
            float numer = 0;
#pragma unroll
            for (int i = 0; i < 32; i++) {
                const float v = vals[i];
                const bool big = sycl::fabs(v) >= 2 * s;
                denom += big ? 8 : 0;
                numer += sycl::fabs(v) * (big ? 3.f : 1.f);
                if (iteration == 2) {
                    const auto code = uint32_t(v < 0 ? 1 - int(big) : 2 + int(big));
                    if (i < 16)
                        a |= code << (2 * i);
                    else
                        c |= code << (2 * (i - 16));
                }
            }
            s = numer / denom;
        }
        scales[j] = sycl::bit_cast<uint16_t>(sycl::half(s));
        words[(j / 16) * 32 + lane] = a;
        words[(j / 16) * 32 + lane + 16] = c;
    });
}

// Store eight rows together per K block. The last DPAS row repeats the first
// and is ignored. Q8_1 has a scale pair followed by eight packed words.
// The sum of the signed input codes gives the -3 term in (2 * code - 3).
struct alignas(128) PanelX {
    int a[8 * 8];
    float d[8];
    int bias[8];
    int spacing[16];
};
void prepare_x(sycl::queue& q, const uint32_t* x, PanelX* pack) {
    q.parallel_for(sycl::range<1>(blocks * 8), [=](sycl::id<1> i) {
        const int b = int(i[0]) / 8, t = int(i[0]) % 8;
        auto& p = pack[b];
        int sum = 0;
        const auto* x1 = x + ((t == rows ? 0 : t) * blocks + b) * 9;
        for (int j = 0; j < 8; j++) {
            int word = sycl::bit_cast<int>(x1[1 + j]);
            p.a[t * 8 + j] = word;
            sum = strata::dp4a(0x01010101, word, sum);
        }
        p.d[t] = float(sycl::bit_cast<sycl::half>(uint16_t(x1[0])));
        p.bias[t] = -3 * sum;
    });
}
// Four hardware threads split the 64 K blocks for each 16-word tile.
// Reduce their partial sums in shared local memory.
class Coarse;
void coarse(sycl::queue& q, const int* codes, const uint16_t* scales, const PanelX* x, int stride, float* scores) {
    using namespace sycl::ext::intel::esimd;
    constexpr int split = 4;
    const size_t size = size_t(stride / 16) * split;
    q.parallel_for<Coarse>(sycl::nd_range<1>{size, split}, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        using F = simd<float, 16>;
        slm_init<128 * split * sizeof(float)>();
        const int id = it.get_global_id(0), tile = id / split, lane = id % split;
        simd<float, 128> sums = 0.f;
#pragma unroll 2
        for (int b = lane; b < blocks; b += split) {
            const int index = tile * blocks + b;
            const auto w = block_load<int, 32>(codes + 32 * index);
            auto h = block_load<uint16_t, 16>(scales + 16 * index);
            auto a = block_load<int, 64>(x[b].a);
            auto df = block_load<float, 8>(x[b].d);
            auto ib = block_load<int, 8>(x[b].bias);
            F d = h.bit_cast_view<sycl::half>().read();
            constexpr auto u2 = xmx::dpas_argument_type::u2, s8 = xmx::dpas_argument_type::s8;
            auto z = xmx::dpas<8, 8, int, int, int, int, u2, s8>(simd<int, 128>(0), w, a);
#pragma unroll
            for (int t = 0; t < rows; t++) {
                const simd<int, 16> dots = z.select<16, 1>(t * 16);
                const F x0 = convert<float>(dots * 2 + int(ib[t]));
                using sycl::ext::intel::experimental::esimd::fma;
                sums.select<16, 1>(t * 16) = fma(x0, d * float(df[t]), F(sums.select<16, 1>(t * 16)));
            }
        }
        slm_block_store<float, 128>(lane * 512, sums);
        barrier();
        for (int t = lane; t < rows; t += split) {
            F v = slm_block_load<float, 16>(t * 64);
#pragma unroll
            for (int p = 1; p < split; p++) v += slm_block_load<float, 16>(t * 64 + p * 512);
            block_store<float, 16>(scores + t * stride + tile * 16, v);
        }
    });
}

inline uint32_t ordered(float v) {
    const auto b = sycl::bit_cast<uint32_t>(v);
    return b & 0x80000000u ? ~b : (b ^ 0x80000000u);
}
// Interleave the vocabulary across partitions so adjacent entries compete
// in different lists. Drop the low ten bits of a coarse score to encode
// its position in the list. Lower positions win ties.

void choose(sycl::queue& q, const float* scores, int pad, int n, int* ids) {
    constexpr int width = 32, Bins = partitions, Np = 1024, rounds = Np / width;
    q.parallel_for(sycl::nd_range<1>{size_t(rows * Bins * width), width},
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       int g = it.get_group(0), row = g / Bins, b = g % Bins, lane = it.get_local_id(0);
                       auto sg = it.get_sub_group();
                       const int span = pad / Bins, count = (n + Bins - 1 - b) / Bins;
                       const float* block = scores + row * pad + b * span;
                       uint32_t keys[rounds];
#pragma unroll
                       for (int j = 0; j < rounds; j++) {
                           const int i = j * width + lane;
                           keys[j] = i < count ? (ordered(block[i]) & ~uint32_t(Np - 1)) | uint32_t(Np - 1 - i) : 0;
                       }
                       for (int j = 0; j < finalists / Bins; j++) {
                           uint32_t best = 0;
#pragma unroll
                           for (int k = 0; k < rounds; k += 4) {
                               const auto x = sycl::max(keys[k], keys[k + 1]);
                               const auto y = sycl::max(keys[k + 2], keys[k + 3]);
                               best = sycl::max(best, sycl::max(x, y));
                           }
                           best = sycl::reduce_over_group(sg, best, sycl::maximum<uint32_t>());
                           const int loc = (Np - 1) - (best & uint32_t(Np - 1));
                           const int ix = loc * Bins + b;
                           if (lane == 0) ids[row * finalists + b * (finalists / Bins) + j] = ix < n ? ix : 0;
#pragma unroll
                           for (int k = 0; k < rounds; k++) keys[k] = keys[k] == best ? 0 : keys[k];
                       }
                   });
}
// Select the 16 best exact scores, with original row index as the tie-break.
// An eight-way merge over the 16 winners per subgroup keeps ties stable.
void finish(sycl::queue& q, const float* exact, const int* ids, const int* map, float* best, int* tokens) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> shared(8 * 16, h);
        h.parallel_for(sycl::nd_range<1>{rows * 256, 256}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            int row = it.get_group(0), tid = it.get_local_id(0), sub = tid / 32, lane = tid % 32;
            auto sg = it.get_sub_group();
            uint64_t keys[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                int pos = row * finalists + j * 256 + tid;
                const float v = exact[pos];
                keys[j] = uint64_t(ordered(v == 0 ? 0.f : v)) << 32 | uint32_t(~ids[pos]);
            }
            for (int k = 0; k < 16; k++) {
                uint64_t high = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) high = sycl::max(high, keys[j]);
                high = sycl::reduce_over_group(sg, high, sycl::maximum<uint64_t>());
                if (lane == 0) shared[k * 8 + sub] = high;
#pragma unroll
                for (int j = 0; j < 4; j++) keys[j] = keys[j] == high ? 0 : keys[j];
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (sub == 0) {
#pragma unroll
                for (int j = 0; j < 4; j++) keys[j] = shared[j * 32 + lane];
                for (int k = 0; k < 16; k++) {
                    uint64_t high = 0;
#pragma unroll
                    for (int j = 0; j < 4; j++) high = sycl::max(high, keys[j]);
                    high = sycl::reduce_over_group(sg, high, sycl::maximum<uint64_t>());
                    int ix = int(uint32_t(~high));
                    uint32_t ord = high >> 32;
                    if (lane == k) {
                        tokens[row * 16 + k] = map[ix];
                        best[row * 16 + k] = sycl::bit_cast<float>(ord & 0x80000000u ? ord ^ 0x80000000u : ~ord);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) keys[j] = keys[j] == high ? 0 : keys[j];
                }
            }
        });
    });
}

// The shortlists returned by choose are disjoint. Order each complete
// score together with its original vocabulary index, including ties.
inline uint64_t split(sycl::sub_group sg, uint64_t x, int bit, bool down) {
    const uint64_t y = sycl::permute_group_by_xor(sg, x, bit);
    return down ? sycl::max(x, y) : sycl::min(x, y);
}
inline uint64_t merge16(sycl::sub_group sg, int lane, uint64_t x, uint64_t y) {
    x = sycl::max(x, sycl::permute_group_by_xor(sg, y, 15));
#pragma unroll
    for (int bit = 8; bit; bit /= 2) x = split(sg, x, bit, !(lane & bit));
    return x;
}
class Shortlist;
inline void shortlist(sycl::queue& q, const float* exact, const int* ids, const int* map, float* best, int* tokens) {
    constexpr int Threads = 512, parts = finalists / Threads;
    static_assert(parts == 2 && top == 16);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint64_t, 1> shared(2 * Threads, h);
        h.parallel_for<Shortlist>(
            sycl::nd_range<1>{rows * Threads, Threads}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                auto sg = it.get_sub_group();
                const int row = it.get_group_linear_id(), tid = it.get_local_linear_id(), lane = tid % 16;
                uint64_t v[parts];
#pragma unroll
                for (int i = 0; i < parts; ++i) {
                    const int pos = row * finalists + i * Threads + tid;
                    float x = exact[pos];
                    v[i] = (uint64_t(ordered(x == 0.f ? 0.f : x)) << 32) | uint32_t(~ids[pos]);
                }
#pragma unroll
                for (int len = 2; len <= 16; len *= 2) {
#pragma unroll
                    for (int bit = len / 2; bit; bit /= 2) {
                        const bool down = (!(lane & len)) == (!(lane & bit));
#pragma unroll
                        for (int i = 0; i < parts; ++i) v[i] = split(sg, v[i], bit, down);
                    }
                }
#pragma unroll
                for (int distance = parts / 2; distance; distance /= 2) {
#pragma unroll
                    for (int i = 0; i < distance; ++i) v[i] = merge16(sg, lane, v[i], v[i + distance]);
                }
                uint64_t x = v[0];
                // Alternate the two local buffers so no merge overwrites
                // another subgroup's input in the same round.
                int base = 0;
#pragma unroll
                for (int n = Threads; n > 16; n /= 2) {
                    if (tid < n) shared[base + tid] = x;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (tid < n / 2) x = merge16(sg, lane, x, shared[base + n / 2 + tid]);
                    base ^= Threads;
                }
                if (tid < 16) {
                    const uint32_t high = x >> 32;
                    tokens[row * 16 + tid] = map[uint32_t(~x)];
                    best[row * 16 + tid] = sycl::bit_cast<float>(high & 0x80000000u ? high ^ 0x80000000u : ~high);
                }
            });
    });
}

static_assert(sizeof(PanelX) == 384);
struct Workspace {
    int* codes;
    uint16_t* scales;
    PanelX* inputs;
    float* scores;
    Workspace(uint8_t* storage, int padded_rows) {
        codes = reinterpret_cast<int*>(storage);
        scales = reinterpret_cast<uint16_t*>(storage + padded_rows * 512);
        inputs = reinterpret_cast<PanelX*>(storage + padded_rows * 640);
        scores = reinterpret_cast<float*>(inputs + blocks);
    }
};
} // namespace

bool prepare(sycl::queue& q, const void* weights, int n, uint8_t* storage) {
    Planes view{};
    if (!storage || reinterpret_cast<uintptr_t>(storage) % alignof(PanelX) || !lookup(weights, n, q, view)) return false;
    const Workspace scratch(storage, padded(n));
    convert_weights(q, view, padded(n), scratch.codes, scratch.scales);
    q.wait_and_throw();
    return true;
}

bool project(sycl::queue& q, const void* weights, int n, uint8_t* storage, const void* xq, const int32_t* map,
             uint32_t* top_scratch, float* top_values, int32_t* top_tokens) {
    Planes view{};
    if (!storage || !xq || !top_scratch || !top_values || !top_tokens || !map ||
        reinterpret_cast<uintptr_t>(storage) % alignof(PanelX) || !lookup(weights, n, q, view))
        return false;
    const Workspace work(storage, padded(n));
    // Reuse the top-16 scratch of the regular path. Each row has 64 lists
    // of 16 entries, with one index and one score per entry.
    auto* indices = reinterpret_cast<int32_t*>(top_scratch);
    auto* values = reinterpret_cast<float*>(top_scratch + rows * finalists);
    prepare_x(q, static_cast<const uint32_t*>(xq), work.inputs);
    coarse(q, work.codes, work.scales, work.inputs, padded(n), work.scores);
    choose(q, work.scores, padded(n), n, indices);
    refine(q, view, xq, indices, values);
    if (strata::kqp_b70::enabled(q.get_device()))
        shortlist(q, values, indices, map, top_values, top_tokens);
    else
        finish(q, values, indices, map, top_values, top_tokens);
    return true;
}
#else
bool prepare(sycl::queue&, const void*, int, uint8_t*) { return false; }
bool project(sycl::queue&, const void*, int, uint8_t*, const void*, const int32_t*, uint32_t*, float*, int32_t*) { return false; }
#endif
} // namespace strata::kernels::qwen4_draft_head
