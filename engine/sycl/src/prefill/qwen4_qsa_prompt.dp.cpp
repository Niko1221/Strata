// Qwen4 prefill on Battlemage. Short prompts share packed INT8 KV tiles.
// Long prompts gather selected cells directly. The query heads within one
// KV head fill the eight rows of an INT8 DPAS, with 16 cells as columns.
#include "qwen4_qsa_prompt.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace strata::prefill::qwen4_qsa {
namespace {
using namespace sycl::ext::intel::esimd;
constexpr int kSelected = 2048 + 3; // top-k plus the partial indexer block
constexpr int kHeads = 2, kGroup = 8, kDim = 256;
constexpr int kWidth = kHeads * kGroup * kDim;
constexpr int kTile = 128;
constexpr size_t kRowBytes = 2 * kDim + 2 * 4 * sizeof(float);

template <class Pages> struct Qwen4QsaPacked;

struct DensePages {
    uint8_t *key, *value;
    float *ks, *vs;
    uint8_t* mask;
    int pitch, first_mask;
};

// A page has four consecutive cells for each KV head. The K operand
// groups 16 cells by four adjacent channels. V uses four cells by 16
// adjacent channels, so both products read contiguous 512-byte blocks.
void pack_pages(sycl::queue& q, const Inputs& a, DensePages p) {
    const int pad = p.pitch, nkv = kHeads, rows = int(a.cells), extent = pad * nkv;
    const auto pools = a.pools;
    using V = sycl::vec<uint32_t, 4>;
    strata::kprof::kp(&q, __FILE__, "pack", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(size_t(extent) * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int t = it.get_global_id(0) / 64 * 4, l = it.get_global_id(0) % 64;
                const int head = t / pad, pos = t % pad;
                const int pg = pos < rows ? pools.page_table[pos >> 2] : 0;
                const int row = (pg * nkv + head) * 4;
                V k(0), v(0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (pos + j < rows) {
                        k[j] = reinterpret_cast<const uint32_t*>(pools.k_q)[(row + j) * 64 + l];
                        v[j] = reinterpret_cast<const uint32_t*>(pools.v_q)[(row + j) * 64 + l];
                    }
                }
                V vnni(0);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        vnni[i] |= ((v[j] >> (8 * i)) & 255u) << (8 * j);
                }
                reinterpret_cast<V*>(p.key)[t / 16 * 256 + l * 4 + t % 16 / 4] = k;
                reinterpret_cast<V*>(p.value)[t / 32 * 512 + (l / 4) * 32 + t % 32 + l % 4] = vnni;
                if (l < 16) {
                    const int c = l % 4, g = l / 4;
                    const int at = (head * 4 + g) * pad + pos + c;
                    p.ks[at] = pos + c < rows ? float(sycl::bit_cast<sycl::half>(pools.k_scale[(row + c) * 4 + g])) : 0.f;
                    p.vs[at] = pos + c < rows ? float(sycl::bit_cast<sycl::half>(pools.v_scale[(row + c) * 4 + g])) : 0.f;
                }
            });
    });
    if (p.first_mask < rows) {
        // The first kSelected queries are exactly causal. Beyond that
        // boundary use every selected cell, including partial blocks.
        const auto* ids = a.ids;
        const int cap = int(a.capacity), sparse = rows - p.first_mask;
        const int first = int(a.rows) - sparse;
        q.memset(p.mask, 0, size_t(sparse) * pad);
        strata::kprof::kp(&q, __FILE__, "make_mask", __LINE__)
            ->parallel_for(sycl::range<1>(size_t(sparse) * kSelected), [=](sycl::id<1> it) {
                const int t = it[0] / kSelected, c = it[0] % kSelected;
                p.mask[t * pad + ids[(t + first) * cap + c]] = 1;
            });
    }
}

using F8 = simd<float, 8>;
using F16 = simd<float, 16>;
using F128 = simd<float, 128>;
using I128 = simd<int, 128>;
using I64 = simd<int, 64>;
// The bottom half of SLM holds both INT8 levels of Q. The upper
// half holds the query scales during setup and the current scores after it.
constexpr int kScoreOffset = 4096;

ESIMD_INLINE I128 dpas8(I128 acc, I128 b, I64 a) {
    constexpr auto type = xmx::dpas_argument_type::s8;
    return xmx::dpas<8, 8, int, int, int, int, type, type>(acc, b, a);
}

template <int N> ESIMD_INLINE void split_query(simd<float, N> values, simd<int8_t, N> (&levels)[2]) {
    auto rounded = rnde<float>(values);
    levels[0] = rounded;
    levels[1] = rnde<float>((values - rounded) * 254.f);
}

ESIMD_INLINE F8 init_q(const float* q, int lane, float scale) {
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int head = 2 * lane + j;
        auto x = block_load<float, 256>(q + head * 256);
        float hi = hmax<float>(abs(x));
        float inv = hi > 0 ? 127.f / hi : 0.f;
        simd<int8_t, 256> r[2];
        split_query<256>(x * inv, r);
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            auto words = r[l].bit_cast_view<int>();
#pragma unroll
            for (int k = 0; k < 8; ++k)
                slm_block_store<int, 8>(((k * 2 + l) * 8 + head) * 32, words.template select<8, 1>(k * 8));
        }
        slm_block_store<float, 1>(kScoreOffset + head * 4, simd<float, 1>(hi * (1.f / 127.f)));
    }
    barrier();
    auto sc = slm_block_load<float, 8>(kScoreOffset) * (scale / 254.f);
    barrier();
    return sc;
}
struct SelectedPages {
    kernels::QsaAttnPools pools;
    const int32_t* ids;
    int capacity, first;
};

// Preserve the selector order and the original 32-cell probability groups.
// A partial block repeats a valid address for the gathers. The score mask
// and zero value scale then remove those lanes from both products.
template <int N> ESIMD_INLINE simd<uint32_t, N> selected_rows(SelectedPages p, int head, int pos, int start, int valid) {
    simd<int, N> cell(start, 1);
    const simd_mask<N> live = cell < valid;
    if (pos < kSelected) {
        cell.merge(0, !live);
    } else {
        const auto* ids = p.ids + (pos - p.first) * p.capacity;
        cell = gather<int, N>(ids, simd<uint32_t, N>(start * 4, 4), live, simd<int, N>(ids[0]));
    }
    auto page = gather<int, N>(p.pools.page_table, simd<uint32_t, N>(cell >> 2) * 4u);
    return simd<uint32_t, N>((page * kHeads + head) * 4 + (cell & 3));
}

template <int N> ESIMD_INLINE simd<float, N> selected_scales(const uint16_t* base, simd<uint32_t, N> rows, int group) {
    auto s = gather<uint16_t, N>(base, rows * 8u + group * 2u);
    return convert<float>(simd<sycl::half, N>(s.template bit_cast_view<sycl::half>()));
}

// V is stored row-major per cell. Interleave four adjacent selected
// cells in each word of the right DPAS operand.
ESIMD_INLINE I128 selected_values(simd<uint32_t, 128> v) {
    I128 b;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        simd<uint8_t, 32> u = v.bit_cast_view<uint8_t>().select<32, 4>(128 * (c / 4) + c % 4);
        b.select<8, 16>(c) = u.bit_cast_view<int>();
    }
    return b;
}

template <class Pages> ESIMD_INLINE void qk16(Pages p, int head, int qi, int start, F8 scale, int dst) {
    constexpr bool sparse = std::is_same_v<Pages, SelectedPages>;
    const int valid = qi < kSelected ? qi + 1 : kSelected;
    // An entire 16-cell packet may sit beyond the live part of the
    // last tile. Publish the sentinel so the other workers can reduce it.
    if (start > qi || (sparse && start >= kSelected)) {
        slm_block_store<float, 128>(kScoreOffset + dst * 512, F128(-INFINITY));
        return;
    }
    simd<uint32_t, 16> rows;
    if constexpr (sparse) rows = selected_rows<16>(p, head, qi, start, valid);
    // Gather all four scale groups of each selected key together.
    simd<uint32_t, 32> packed;
    if constexpr (sparse) packed = gather<uint32_t, 32, 2>(reinterpret_cast<const uint32_t*>(p.pools.k_scale), rows * 8u);
    F128 s = 0;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        F16 ks;
        if constexpr (sparse) {
            simd<uint16_t, 16> bits = packed.bit_cast_view<uint16_t>().select<16, 2>(32 * (g / 2) + g % 2);
            ks = convert<float>(simd<sycl::half, 16>(bits.bit_cast_view<sycl::half>()));
        } else
            ks = block_load<float, 16>(p.ks + (head * 4 + g) * p.pitch + start);
        I128 acc[2] = {0, 0};
#pragma unroll
        for (int u = 0; u < 2; u++) {
            int off = 2 * g + u;
            I128 b;
            if constexpr (sparse)
                b = gather<int, 128, 8>(reinterpret_cast<const int*>(p.pools.k_q), rows * 256u + off * 32u);
            else
                b = block_load<int, 128>(reinterpret_cast<const int*>(p.key) + (head * p.pitch + start) * 64 + off * 128);
#pragma unroll
            for (int l = 0; l < 2; l++) {
                I64 a = slm_block_load<int, 64>((off * 2 + l) * 256);
                acc[l] = dpas8(acc[l], b, a);
            }
        }
        F128 z = convert<float>(acc[0] * 254 + acc[1]);
#pragma unroll
        for (int i = 0; i < 8; i++)
            s.select<16, 1>(16 * i) += z.select<16, 1>(16 * i) * ks;
    }
    simd_mask<16> invalid = (simd<int, 16>(start, 1) > qi);
    if constexpr (sparse)
        invalid = simd<int, 16>(start, 1) >= valid;
    else if (qi >= kSelected)
        invalid = block_load<uint8_t, 16>(p.mask + (qi - p.first_mask) * p.pitch + start) == 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        F16 f = s.select<16, 1>(16 * i) * float(scale[i]);
        f.merge(-INFINITY, invalid);
        s.select<16, 1>(16 * i) = f;
    }
    slm_block_store<float, 128>(kScoreOffset + dst * 512, s);
}
// V has one scale per cell and 64 output channels. Each of the four
// workers folds its scales into the probabilities for its own channels.
template <class Pages>
ESIMD_INLINE void pv32(Pages p, int head, int pos, int start, int lane, int st, F8 m, F8& ls, F128* O) {
    constexpr bool sparse = std::is_same_v<Pages, SelectedPages>;
    simd<uint32_t, 32> rows;
    if (start > pos || (sparse && start >= kSelected)) return;
    simd<float, 32> vs;
    if constexpr (sparse) {
        const int valid = pos < kSelected ? pos + 1 : kSelected;
        rows = selected_rows<32>(p, head, pos, start, valid);
        vs = selected_scales<32>(p.pools.v_scale, rows, lane);
        vs.merge(0.f, simd<int, 32>(start, 1) >= valid);
    } else
        vs = block_load<float, 32>(p.vs + (head * 4 + lane) * p.pitch + start);
    auto scores = slm_block_load<float, 256>(kScoreOffset + st * 1024);
    simd<float, 32> weighted[kGroup];
    F8 peaks;
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        simd<float, 32> v;
        v.select<16, 1>(0) = scores.select<16, 1>(16 * h);
        v.select<16, 1>(16) = scores.select<16, 1>(128 + 16 * h);
        v = exp2(v - float(m[h]));
        ls[h] += reduce<float>(v, sycl::plus<>());
        weighted[h] = v * vs;
        peaks[h] = hmax<float>(weighted[h]);
    }
    // Normalize the eight query heads together. Keep each 32-cell
    // reduction in its original order and leave zero-mass groups at zero.
    const F8 scale = peaks * (1.f / (127.f * 254.f));
    const auto live = peaks > 0.f;
    peaks.merge(1.f, !live);
    F8 inv = 127.f / peaks;
    inv.merge(0.f, !live);
    simd<float, 256> values;
#pragma unroll
    for (int h = 0; h < kGroup; ++h)
        values.select<32, 1>(h * 32) = weighted[h] * float(inv[h]);
    simd<int8_t, 256> prob[2];
    split_query<256>(values, prob);
    // Eight dwords per selected cell feed two 16-column products.
    simd<uint32_t, 256> raw;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        I128 b;
        if constexpr (sparse) {
            if (!(j & 1))
                raw = gather<uint32_t, 256, 8>(reinterpret_cast<const uint32_t*>(p.pools.v_q),
                                               rows * 256u + lane * 64u + j * 16u);
            b = selected_values(simd<uint32_t, 128>(raw.select<128, 1>(128 * (j & 1))));
        } else
            b = block_load<int, 128>(reinterpret_cast<const int*>(p.value) + (head * p.pitch + start) * 64 +
                                     (lane * 4 + j) * 128);
        F128 high = convert<float>(dpas8(0, b, I64(prob[0].bit_cast_view<int>())));
        F128 low = convert<float>(dpas8(0, b, I64(prob[1].bit_cast_view<int>())));
        auto f = high * 254.f + low;
#pragma unroll
        for (int i = 0; i < 8; i++)
            O[j].select<16, 1>(i * 16) += f.select<16, 1>(i * 16) * float(scale[i]);
    }
}
// Four workers share one online softmax and output eight query heads.
// Launch the longest prefixes first to balance the final work-groups.
template <class Pages> void attend(sycl::queue& q, const Inputs& a, Pages p) {
    const int rows = int(a.rows), first = int(a.cells - a.rows), groups = rows * kHeads;
    const float* query = a.query;
    const float* gate = a.query_gate;
    uint16_t* out16 = a.output;
    const int stride = int(a.stride);
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(&q, __FILE__, "attention", __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<Qwen4QsaPacked<Pages>>(
            sycl::nd_range<1>(groups * 4, 4), props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                slm_init<8192>();
                const int id = it.get_group(0), head = id % 2, qi = rows - 1 - id / 2, lane = it.get_local_id(0);
                const int offset = (qi * 2 + head) * 8 * 256;
                const int pos = qi + first;
                F8 cscale = init_q(query + offset, lane, 1.4426950408889634f / 16.f);
                F128 out[4] = {0, 0, 0, 0};
                F8 old = -std::numeric_limits<float>::max(), ls = 0.f;
                const int limit = std::is_same_v<Pages, SelectedPages> && pos >= kSelected ? kSelected : pos + 1;
                for (int start = 0; start < limit; start += 128) {
                    F8 peak = old;
#pragma unroll
                    for (int j = 0; j < 2; j++)
                        qk16(p, head, pos, start + lane * 32 + j * 16, cscale, lane * 2 + j);
                    barrier();
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        simd<float, 64> v = slm_block_load<float, 64>(kScoreOffset + h * 256);
#pragma unroll
                        for (int j = 1; j < 8; j++)
                            v = max(v, slm_block_load<float, 64>(kScoreOffset + j * 512 + h * 256));
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            peak[h * 4 + j] = max(float(peak[h * 4 + j]), hmax<float>(F16(v.select<16, 1>(j * 16))));
                    }
                    auto factor = exp2(old - peak);
                    ls *= factor;
#pragma unroll
                    for (int j = 0; j < 4; j++)
#pragma unroll
                        for (int i = 0; i < 8; i++)
                            out[j].select<16, 1>(i * 16) *= float(factor[i]);
#pragma unroll
                    for (int st = 0; st < 4; st++)
                        pv32(p, head, pos, start + st * 32, lane, st, peak, ls, out);
                    old = peak;
                    barrier();
                }
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float inv = 1.f / float(ls[i]);
                    simd<float, 64> row;
#pragma unroll
                    for (int j = 0; j < 4; j++)
                        row.select<16, 1>(16 * j) = out[j].select<16, 1>(16 * i) * inv;
                    const int col = (head * kGroup + i) * kDim;
                    auto z = block_load<float, 64>(gate + (qi * kWidth + col) * 2 + kDim + lane * 64);
                    auto y = convert<sycl::half>(row * (1.f / (1.f + exp(-z))));
                    block_store<uint16_t, 64>(out16 + qi * stride + col + lane * 64, y.template bit_cast_view<uint16_t>());
                }
            });
    });
}

} // namespace

bool enabled() {
    static const bool requested = [] {
        const char* mode = std::getenv("STRATA_PROMPT_ATTN_ESIMD");
        // Default ON (mode 2) on Battlemage q4_lite builds when unset; explicit 0/1 overrides.
        if (mode && std::atoi(mode) != 2) return false;
        const char* levels = std::getenv("STRATA_ESIMD_LV");
        const char* other = std::getenv("STRATA_PROMPT_ATTN_UNION");
        return (!levels || std::atoi(levels) == 2) && (!other || std::atoi(other) == 0) && !std::getenv("STRATA_ESIMD_DBG");
    }();
    return requested;
}

bool run(sycl::queue& q, const Inputs& p) {
    if (!enabled() || p.rows < kTile || p.rows > p.cells || p.cells > 262144 || p.stride < kWidth ||
        p.stride > std::numeric_limits<int>::max() / p.rows || p.capacity < std::min<int64_t>(p.cells, kSelected) ||
        p.capacity > std::numeric_limits<int>::max() / p.rows || !p.query || !p.query_gate || !p.output || !p.ids ||
        !p.pools.page_table || !p.pools.k_q || !p.pools.v_q || !p.pools.k_scale || !p.pools.v_scale || p.pools.k_q4 ||
        p.pools.v_q4 || ((reinterpret_cast<uintptr_t>(p.pools.k_q) | reinterpret_cast<uintptr_t>(p.pools.v_q)) & 3) ||
        !q.is_in_order() || strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage ||
        strata::intel_gpu_xe3(q.get_device()))
        return false;
    const int cells = int(p.cells), first = int(p.cells - p.rows);
    if (cells > 4096) {
        if (reinterpret_cast<uintptr_t>(p.pools.k_scale) & 3u) return false;
        attend(q, p, SelectedPages{p.pools, p.ids, int(p.capacity), first});
        return true;
    }
    if (!p.scratch || (reinterpret_cast<uintptr_t>(p.scratch) & 63)) return false;
    const int pad = (cells + kTile - 1) / kTile * kTile;
    const int first_mask = std::max(first, kSelected);
    const size_t extent = size_t(pad) * kHeads;
    const size_t bytes = extent * kRowBytes + size_t(std::max(0, cells - first_mask)) * pad;
    if (bytes > p.bytes) return false;
    auto* buf = static_cast<uint8_t*>(p.scratch);
    auto* scales = reinterpret_cast<float*>(buf + extent * 2 * kDim);
    DensePages pages{buf, buf + extent * kDim, scales, scales + extent * 4, buf + extent * kRowBytes, pad, first_mask};
    pack_pages(q, p, pages);
    attend(q, p, pages);
    return true;
}
} // namespace strata::prefill::qwen4_qsa
