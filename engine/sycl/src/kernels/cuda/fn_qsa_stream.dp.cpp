// FP32 scores in original cell order. The final four ballot chunks
// cover the extra 512 cells behind a full 128K prompt.
#include "fn_qsa_stream.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kprof.hpp"

namespace strata::kernels::fn_qsa {
namespace {
// Search for the cutoff by cell weight. Retain the ballot masks
// for the winners and refine the remaining bin in registers once it fits.
template <int threads>
void stream_topk(sycl::queue& q, const float* scores, const int32_t* st, int rows, int stride, int cap, int32_t* ids) {
    constexpr int radix = 256, pitch = radix + 1, banks = 8;
    constexpr int max_chunks = (max_cells + 127) / 128;
    constexpr int masks = (max_chunks + threads - 1) / threads;
    // Resolve four mantissa bits on the first pass near the typical positive
    // scores. The middle bin starts at 4.0f (ordered key 0xc0800000).
    // An edge bin restarts with the full key, including signed values and NaNs.
    constexpr int first_shift = 19;
    constexpr uint32_t low_bin = (0xc0800000u >> first_shift) - radix / 2;
    using Add = sycl::atomic_ref<
        int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>;
    constexpr int scratch = banks * pitch;
    static_assert(scratch >= 2 * max_chunks);
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> bins(scratch + 3, h);
        h.parallel_for(
            sycl::nd_range<1>{size_t(rows) * threads, threads}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const int query = it.get_group(0), t = it.get_local_id(0);
                const auto group = it.get_group();
                const auto* step = st + query * kernels::kStepCount;
                const int cells = step[kernels::kStepNKv], full = step[kernels::kStepNBid];
                const int width = step[kernels::kStepWidth], blocks = (cells + 3) / 4;
                const auto* row = scores + size_t(query) * stride;
                auto* out = ids + size_t(query) * cap;
                if (cells <= width) {
                    for (int i = t; i < cells; i += threads)
                        out[i] = i;
                    return;
                }
                // The same graph can see both short and long prefixes.
                // At most three register keys per lane cover 6,144 cells.
                if (blocks <= 3 * threads) {
                    auto* scratch = bins.template get_multi_ptr<sycl::access::decorated::no>().get();
                    short_radix<3, threads>(it, scratch, row, cells, full, width, out);
                    return;
                }
                auto weight = [&](int b) { return b < full ? 4 : cells - 4 * full; };
                uint32_t prefix = 0, mask = 0;
                int above = 0;
                bool unique = false;
                const int chunks = (blocks + 31) / 32, units = (chunks + threads - 1) / threads;
                const auto sg = it.get_sub_group();
                // Each work-item owns consecutive ballot chunks.
                // The masks also retain the winners while a cutoff bin is refined.
                bool compacted = false;
                int candidates = 0, first_candidate = 0, last_cells = 0;
                uint32_t candidate_key = 0;
                uint32_t greater[masks]{}, equal[masks]{};
                // Transpose the subgroup ballots to preserve original cell order.
                auto collect_masks = [&]() {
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
#pragma unroll
                    for (int j = 0; j < masks; ++j) {
                        const int chunk = t * units + j;
                        if (j >= units || chunk >= chunks) continue;
                        greater[j] = uint32_t(bins[chunk * 2]);
                        equal[j] = uint32_t(bins[chunk * 2 + 1]);
                    }
                };
                for (int shift = first_shift;;) {
                    const bool first = shift == first_shift;
#pragma unroll
                    for (int i = t; i < (compacted ? radix : banks * radix); i += threads)
                        bins[(i / radix) * pitch + i % radix] = 0;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (compacted) {
                        if (t < candidates && (candidate_key & mask) == prefix) {
                            const int digit = (candidate_key >> shift) & 255u;
                            Add(bins[digit]).fetch_add(t == candidates - 1 ? last_cells : 4);
                        }
                    } else {
#pragma unroll 4
                        for (int b = t; b < blocks; b += threads) {
                            const uint32_t key = rank_key(row[b]);
                            if ((key & mask) != prefix) continue;
                            int digit;
                            if (first) {
                                const uint32_t bucket = key >> first_shift;
                                if (bucket <= low_bin) continue;
                                digit = sycl::min(255u, bucket - low_bin);
                            } else {
                                digit = (key >> shift) & 255u;
                            }
                            Add(bins[(t % banks) * pitch + digit]).fetch_add(weight(b));
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const int digit = 255 - (t & 255);
                    int count = 0;
                    if (t < radix) {
#pragma unroll
                        for (int i = 0; i < (compacted ? 1 : banks); ++i) count += bins[i * pitch + digit];
                        // A sentinel covers all skipped low scores. If it wins,
                        // the full-key pass below counts the actual values.
                        if (first && digit == 0) count = width;
                    }
                    const int before = above + sycl::exclusive_scan_over_group(group, count, sycl::plus<int>());
                    if (before < width && before + count >= width) {
                        bins[scratch] = digit;
                        bins[scratch + 1] = before;
                        bins[scratch + 2] = count;
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    const uint32_t winner = bins[scratch];
                    const int before_winner = bins[scratch + 1];
                    // All blocks have four cells except at most one tail.
                    // A bin of at most four cells can only contain one block.
                    const int bucket = bins[scratch + 2];
                    unique = bucket <= 4;
                    it.barrier(sycl::access::fence_space::local_space);
                    if (first && (winner == 0 || winner == radix - 1)) {
                        shift = 24;
                        continue;
                    }
                    prefix |= first ? (winner + low_bin) << first_shift : (winner << shift);
                    mask = ~0u << shift;
                    above = before_winner;
                    if (unique || shift == 0) break;
                    // Compact the remaining blocks once they fit one per work-item.
                    // Only the last block can have fewer than four cells, and
                    // compaction keeps it last if it belongs to this bin.
                    if (!compacted && bucket <= 4 * threads && shift >= 8) {
                        collect_masks();
                        int matches = 0;
#pragma unroll
                        for (int j = 0; j < masks; ++j) matches += sycl::popcount(equal[j]);
                        first_candidate = sycl::exclusive_scan_over_group(group, matches, sycl::plus<int>());
                        int index = first_candidate;
                        it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                        for (int j = 0; j < masks; ++j) {
                            uint32_t eq = equal[j];
                            while (eq) {
                                const int b = (t * units + j) * 32 + sycl::ctz(eq);
                                bins[index++] = b;
                                eq &= eq - 1;
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        candidates = (bucket + 3) / 4;
                        last_cells = bucket - 4 * (candidates - 1);
                        if (t < candidates) candidate_key = rank_key(row[bins[t]]);
                        it.barrier(sycl::access::fence_space::local_space);
                        compacted = true;
                    }
                    // A final overlapping byte agrees with the prefix on every remaining block.
                    shift = sycl::max(0, shift - 8);
                }

                if (compacted) {
                    // Replay the compacted decisions in the same ballot order.
                    const uint32_t k = candidate_key & mask;
                    if (t < candidates) bins[t] = k > prefix ? 2 : int(k == prefix);
                    it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                    for (int j = 0; j < masks; ++j) {
                        uint32_t bits = equal[j];
                        equal[j] = 0;
                        while (bits) {
                            const int flag = bins[first_candidate++];
                            const uint32_t pick = bits & (0u - bits);
                            if (flag == 2) greater[j] |= pick;
                            if (flag == 1) equal[j] |= pick;
                            bits &= bits - 1;
                        }
                    }
                } else {
                    collect_masks();
                }
                int gt_count = 0, eq_count = 0;
#pragma unroll
                for (int j = 0; j < masks; ++j) {
                    const int chunk = t * units + j;
                    if (j >= units || chunk >= chunks) continue;
                    gt_count += sycl::popcount(greater[j]) * 4;
                    eq_count += sycl::popcount(equal[j]) * 4;
                    if (chunk == chunks - 1) {
                        const uint32_t last = 1u << ((blocks - 1) & 31);
                        if (greater[j] & last) gt_count -= blocks * 4 - cells;
                        if (equal[j] & last) eq_count -= blocks * 4 - cells;
                    }
                }
                const int earlier = unique ? 0 : sycl::exclusive_scan_over_group(group, eq_count, sycl::plus<int>());
                int ties = sycl::clamp(width - above - earlier, 0, eq_count);
                int pos = sycl::exclusive_scan_over_group(group, gt_count + ties, sycl::plus<int>());
#pragma unroll
                for (int j = 0; j < masks; ++j) {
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
                        // Odd row strides and a partly selected block can leave
                        // the destination aligned to a single int.
                        const int first = 4 * b;
                        if (count == 4) {
                            const auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                      sycl::access::decorated::yes>(out + pos);
                            sycl::int4(first, first + 1, first + 2, first + 3).store(0, dst);
                            pos += 4;
                        } else {
                            for (int c = 0; c < count; ++c) out[pos++] = first + c;
                        }
                    }
                }
            });
    });
}
} // namespace

bool supported(const sycl::queue& q) {
    return core::kCompiledGeometry.n_embd == 2560 && q.is_in_order() &&
           q.get_backend() == sycl::backend::ext_oneapi_level_zero &&
           strata::intel_gpu_gen(q.get_device()) == strata::IntelGpuGen::Battlemage &&
           !strata::intel_gpu_xe3(q.get_device());
}
void select512(sycl::queue& q, const float* scores, const int32_t* st, int rows, int stride, int cap, int32_t* ids) {
    stream_topk<512>(q, scores, st, rows, stride, cap, ids);
}
} // namespace strata::kernels::fn_qsa
