// Qwen4 prefill block scores on Battlemage. Reuse the high and residual
// components of the pooled keys and the four query heads. Reduce the head
// scores in registers. Long rows use a streaming top-k selection pass.
#include "qwen4_qsa_scores.hpp"
#include <cstdlib>
#include "strata/sycl_queue.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kprof.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace strata::prefill::qwen4_qsa {
namespace {
using namespace sycl::ext::intel::esimd;
using Half = sycl::half;
constexpr int dim = 128, heads = 4, steps = kernels::kStepCount;
constexpr int row_bytes = dim * sizeof(float);
constexpr int key_tile = 16, query_tile = 8; // 8 query heads belong to two tokens
constexpr int depth_tiles = dim / 16;
struct PackKeys;
struct PackQueries;
struct ScoreBlocks;
struct ScoreTail;

template <int N> ESIMD_INLINE void split(simd<float, N> v, simd<Half, N>& hi, simd<Half, N>& lo) {
    hi = convert<Half>(v);
    lo = convert<Half>(v - convert<float>(hi));
}

// The incomplete block uses the original dead-key dot and priority bonus.
// Run this after the tiled stores so it also covers exact multiples of four.
void score_tail(sycl::queue& q, const ScorePlan& p, int begin, int rows) {
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)
        ->parallel_for<ScoreTail>(sycl::range<1>(size_t(rows)), [=](sycl::id<1> it) {
            const int t = it[0], index = t + begin;
            const int cells = p.steps[index * steps + kernels::kStepNKv];
            const int block = p.steps[index * steps + kernels::kStepNBid];
            float score = 0;
            for (int h = 0; h < heads; h++) {
                float dot = 0;
                for (int i = 0; i < dim; i++)
                    dot += p.dead[i] * p.query[(index * heads + h) * dim + i];
                score += dot > 0.f ? dot : 0.f;
            }
            p.scores[t * p.stride + block] = score + (cells % 4 != 0 ? 1.e9f : 0.f);
        });
}
} // namespace

bool prepare_scores(sycl::queue& q, const ScorePlan& p) {
    if (p.blocks < 1 || p.blocks > 65536 || p.rows < 256 || p.rows > 262144 || p.stride <= p.blocks || p.stride > 65538 ||
        !p.keys || !p.query || !p.dead || !p.steps || !p.scores || !p.key_buffer || !p.query_buffer ||
        (reinterpret_cast<uintptr_t>(p.keys) & 15) ||
        ((reinterpret_cast<uintptr_t>(p.query) | reinterpret_cast<uintptr_t>(p.key_buffer) |
          reinterpret_cast<uintptr_t>(p.query_buffer)) & 63) ||
        !q.is_in_order() || (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(q.get_device())))
        return false;
    const int key_groups = (int(p.blocks) + key_tile - 1) / key_tile;
    const int query_groups = (int(p.rows) + 1) / 2;
    if (p.key_bytes < size_t(key_groups) * key_tile * row_bytes ||
        p.query_bytes < size_t(query_groups) * query_tile * row_bytes)
        return false;
    auto* kp = static_cast<Half*>(p.key_buffer);
    auto* qp = static_cast<Half*>(p.query_buffer);
    // Each 16-column B tile has eight K pairs. Interleave adjacent
    // components in each word, then store the residual tile alongside it.
    strata::kprof::kp(&q, __FILE__, "pack_score_keys", __LINE__)
        ->parallel_for<PackKeys>(
            sycl::nd_range<1>(size_t(key_groups * depth_tiles), depth_tiles), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = it.get_global_id(0), col = it.get_group(0) * key_tile, k = it.get_local_id(0) * 16;
                // The session arena aligns pooled keys to 16 bytes. A gather
                // also handles the three layer offsets that cannot use a 64-byte
                // aligned 2D block load. Unused lanes repeat a valid row.
                simd<uint32_t, 16> indices(col, 1);
                indices.merge(uint32_t(col), indices >= uint32_t(p.blocks));
                simd<Half, 256> bh, bl;
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    auto val = gather<float, 128, 8>(p.keys, indices * uint32_t(row_bytes) + (k + part * 8) * 4u);
                    simd<Half, 128> h, l;
                    split(val, h, l);
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int offset = 128 * part + 32 * (i / 2) + (i % 2);
                        bh.select<16, 2>(offset) = h.select<16, 1>(16 * i);
                        bl.select<16, 2>(offset) = l.select<16, 1>(16 * i);
                    }
                }
                block_store<Half, 256>(kp + id * 512, bh);
                block_store<Half, 256>(kp + id * 512 + 256, bl);
            });
    strata::kprof::kp(&q, __FILE__, "pack_score_queries", __LINE__)
        ->parallel_for<PackQueries>(
            sycl::nd_range<1>(size_t(query_groups * depth_tiles), depth_tiles), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = it.get_global_id(0), row = it.get_group(0) * query_tile, k = it.get_local_id(0) * 16;
                auto val = load_2d<float, 16, 8>(p.query, row_bytes - 1, p.rows * heads - 1, row_bytes - 1, k, row);
                simd<Half, 128> h, l;
                split(val, h, l);
                block_store<Half, 128>(qp + id * 256, h);
                block_store<Half, 128>(qp + id * 256 + 128, l);
            });
    return true;
}

bool score_blocks(sycl::queue& q, const ScorePlan& p, int64_t first, int64_t count, int64_t completed) {
    if (first < 0 || first % 2 || count < 1 || count > 256 || first > p.rows - count || completed < 1 ||
        completed > p.blocks)
        return false;
    constexpr int row_tiles = 4, col_tiles = 2, workers = 4;
    const int begin = int(first), rows = int(count), reach = int(completed);
    const int nt = (reach + key_tile * col_tiles - 1) / (key_tile * col_tiles);
    const int items = ((rows + 2 * row_tiles - 1) / (2 * row_tiles)) * nt;
    const auto* kp = static_cast<const Half*>(p.key_buffer);
    const auto* qp = static_cast<const Half*>(p.query_buffer);
    const auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        h.parallel_for<ScoreBlocks>(
            sycl::nd_range<1>((items + workers - 1) / workers * workers, workers), props,
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int id = it.get_global_id(0);
                if (id >= items) return;
                const int ri = id / nt * row_tiles, ci = id % nt * col_tiles;
                simd<float, 128> acc[row_tiles][col_tiles];
#pragma unroll
                for (int r = 0; r < row_tiles; r++) {
#pragma unroll
                    for (int s = 0; s < col_tiles; s++)
                        acc[r][s] = 0.f;
                }
#pragma unroll 2
                for (int k = 0; k < depth_tiles; k++) {
                    simd<Half, 256> bh[col_tiles], bl[col_tiles];
#pragma unroll
                    for (int s = 0; s < col_tiles; s++) {
                        // Reuse a valid tile for any fully masked rows or columns.
                        const int idx = (ci + s) * key_tile < reach ? ci + s : ci;
                        auto* key = kp + (idx * depth_tiles + k) * 512;
                        bh[s] = block_load<Half, 256>(key);
                        bl[s] = block_load<Half, 256>(key + 256);
                    }
#pragma unroll
                    for (int r = 0; r < row_tiles; r++) {
                        const int t = (ri + r) * 2 < rows ? ri + r : ri;
                        auto* query = qp + ((begin / 2 + t) * depth_tiles + k) * 256;
                        auto ah = block_load<Half, 128>(query), al = block_load<Half, 128>(query + 128);
#pragma unroll
                        for (int s = 0; s < col_tiles; s++) {
                            auto& z = acc[r][s];
                            z = xmx::dpas<8, 8, float, float, Half, Half>(z, bh[s], ah);
                            z = xmx::dpas<8, 8, float, float, Half, Half>(z, bl[s], ah);
                            z = xmx::dpas<8, 8, float, float, Half, Half>(z, bh[s], al);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < row_tiles; r++) {
#pragma unroll
                    for (int s = 0; s < col_tiles; s++) {
                        auto z = acc[r][s];
#pragma unroll
                        for (int t = 0; t < 2; t++) {
                            const int row = (ri + r) * 2 + t, block = (ci + s) * key_tile;
                            if (row >= rows || block >= reach) continue;
                            simd<float, 16> score = 0.f;
#pragma unroll
                            for (int j = 0; j < heads; j++)
                                score += max(0.f, simd<float, 16>(z.select<16, 1>(64 * t + 16 * j)));
                            float* out = p.scores + row * p.stride + block;
                            if (block + 16 <= reach)
                                block_store<float, 16>(out, score);
                            else
                                scatter<float, 16>(out, simd<uint32_t, 16>(0, 4), score, simd<int, 16>(block, 1) < reach);
                        }
                    }
                }
            });
    });
    score_tail(q, p, begin, rows);
    return true;
}

namespace {
// Order finite scores, signed zeros and NaNs like qsa_block_topk_ref.
inline uint32_t rank_key(float value) {
    if (sycl::isnan(value)) return 0;
    const auto bits = sycl::bit_cast<uint32_t>(value + 0.f);
    return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

// Stream the row in order at each radix pass. A thread stores only its
// final masks instead of a register array proportional to the row width.
template <int threads>
void stream_topk(sycl::queue& q, const float* scores, const int32_t* st, int rows, int stride, int cap, int32_t* ids) {
    constexpr int radix = 256, pitch = radix + 1, banks = threads == 1024 ? 16 : 8;
    constexpr int scratch = banks * pitch;
    static_assert(scratch >= 4 * threads);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> bins(scratch + 3, h);
        h.parallel_for(
            sycl::nd_range<1>{size_t(rows) * threads, threads}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int query = it.get_group(0), t = it.get_local_id(0);
                const auto group = it.get_group();
                const auto* step = st + query * steps;
                const int cells = step[kernels::kStepNKv], full = step[kernels::kStepNBid];
                const int width = step[kernels::kStepWidth], blocks = (cells + 3) / 4;
                const auto* row = scores + size_t(query) * stride;
                auto* out = ids + size_t(query) * cap;
                if (cells <= width) {
                    for (int i = t; i < cells; i += threads)
                        out[i] = i;
                    return;
                }
                auto weight = [&](int b) { return b < full ? 4 : cells - 4 * full; };
                uint32_t prefix = 0, mask = 0;
                int above = 0;
                for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
                    for (int i = t; i < banks * radix; i += threads)
                        bins[(i / radix) * pitch + i % radix] = 0;
                    it.barrier(sycl::access::fence_space::local_space);
                    // Distribute equal digits across padded histograms.
#pragma unroll 4
                    for (int b = t; b < blocks; b += threads) {
                        const uint32_t key = rank_key(row[b]);
                        if ((key & mask) != prefix) continue;
                        const int digit = (key >> shift) & 255u;
                        using Add = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                     sycl::access::address_space::local_space>;
                        Add(bins[(t % banks) * pitch + digit]).fetch_add(weight(b));
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int digit = 255 - (t & 255);
                    int count = 0;
                    if (t < radix) {
#pragma unroll
                        for (int i = 0; i < banks; ++i)
                            count += bins[i * pitch + digit];
                    }
                    const int before = above + sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
                    if (before < width && before + count >= width) {
                        bins[scratch] = digit;
                        bins[scratch + 1] = before;
                        bins[scratch + 2] = count;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    prefix |= uint32_t(bins[scratch]) << shift;
                    mask |= 255u << shift;
                    above = bins[scratch + 1];
                    // All blocks have four cells except at most one tail.
                    // A bin of at most four cells can only contain one block.
                    const bool done = bins[scratch + 2] <= 4;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (done) break;
                }

                // Reuse the histograms for two ballots per 32 consecutive keys.
                // Transpose ownership so the scans preserve the original cell
                // order, including ties and a partially emitted boundary block.
                const int chunks = (blocks + 31) / 32, units = (chunks + threads - 1) / threads;
                const auto sg = it.get_sub_group();
                for (int b = t; b < chunks * 32; b += threads) {
                    const uint32_t key = b < blocks ? rank_key(row[b]) & mask : 0;
                    uint32_t gt, eq;
                    sycl::ext::oneapi::group_ballot(sg, b < blocks && key > prefix).extract_bits(gt);
                    sycl::ext::oneapi::group_ballot(sg, b < blocks && key == prefix).extract_bits(eq);
                    if ((t & 31) == 0) {
                        bins[2 * (b / 32)] = int(gt);
                        bins[2 * (b / 32) + 1] = int(eq);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                uint32_t greater[2]{}, equal[2]{};
                int gt_count = 0, eq_count = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int chunk = t * units + j;
                    if (j >= units || chunk >= chunks) continue;
                    greater[j] = uint32_t(bins[chunk * 2]);
                    equal[j] = uint32_t(bins[chunk * 2 + 1]);
                    gt_count += sycl::popcount(greater[j]) * 4;
                    eq_count += sycl::popcount(equal[j]) * 4;
                    if (chunk == chunks - 1) {
                        const uint32_t last = 1u << ((blocks - 1) & 31);
                        if (greater[j] & last) gt_count -= blocks * 4 - cells;
                        if (equal[j] & last) eq_count -= blocks * 4 - cells;
                    }
                }
                const int earlier = sycl::exclusive_scan_over_group(group, eq_count, sycl::plus<int>());
                int ties = sycl::clamp(width - above - earlier, 0, eq_count);
                int pos = sycl::exclusive_scan_over_group(group, gt_count + ties, sycl::plus<int>());
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t gt = greater[j], eq = equal[j];
                    while (gt || (ties && eq)) {
                        const int bit = sycl::ctz(gt | (ties ? eq : 0u));
                        const int b = (t * units + j) * 32 + bit;
                        int count = weight(b);
                        if (gt & (1u << bit))
                            gt &= gt - 1;
                        else {
                            eq &= eq - 1;
                            count = sycl::min(ties, count);
                            ties -= count;
                        }
                        for (int c = 0; c < count; ++c)
                            out[pos++] = 4 * b + c;
                    }
                }
            });
    });
}
} // namespace

bool select_blocks(sycl::queue& q, const float* scores, const int32_t* st, int64_t rows, int64_t stride, int64_t cap,
                   int32_t* ids, int64_t cells) {
    static const bool original = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (original || !scores || !st || !ids || rows < 1 || rows > 256 || cap != 2051 || cells <= 8192 || cells > 262144 ||
        cells / 4 >= stride || stride > 65538 || !q.is_in_order() || (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(q.get_device())))
        return false;
    // Two 32-block ballots per thread cover the largest row.
    if (cells <= 16384)
        stream_topk<256>(q, scores, st, rows, stride, cap, ids);
    else if (cells <= 57344)
        stream_topk<512>(q, scores, st, rows, stride, cap, ids);
    else
        stream_topk<1024>(q, scores, st, rows, stride, cap, ids);
    return true;
}
} // namespace strata::prefill::qwen4_qsa
