#pragma once
#include "qwen4_tree.hpp"
#include <cstdint>
#include <cmath>
#include <sycl/sycl.hpp>

namespace strata::kernels::draft_paths {
struct Options {
    float edge[16];
    float confidence;
    int best;
};
// The anchor has one outgoing list. Every other draft position can
// follow any of the previous sixteen tokens.
constexpr size_t work_bytes = (1 + (df2_tree::max_rows - 2) * 16) * sizeof(Options);

class Links;
class Paths;

// Every predecessor after the anchor is an entry of the previous
// shortlist. Evaluate these independent transitions before walking it.
inline void links(sycl::queue* q, const float* hp, const float* unary, const int32_t* tokens, const uint16_t* pred,
                  const uint16_t* succ, int rows, const int32_t* anchor, Options* output) {
    q->submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> shared(256, cgh), scores(16, cgh);
        const size_t count = 1 + 16 * (rows - 1);
        cgh.parallel_for<Links>(
            sycl::nd_range<1>{count * 256, 256}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                const auto sg = it.get_sub_group();
                const int pos = it.get_group_linear_id(), d = (pos + 15) / 16;
                const int tid = it.get_local_linear_id(), w = tid / 32, lane = tid % 32;
                const int prev = pos ? tokens[pos - 1] : *anchor;
                const auto* p = pred + size_t(prev) * 256;
                const float* h = hp + d * 256;
                auto unpack = [](uint16_t u) { return sycl::bit_cast<float>(uint32_t(u) << 16); };
                float vp[8];
                shared[tid] = unpack(p[tid]) * h[tid];
                it.barrier(sycl::access::fence_space::local_space);
#pragma unroll
                for (int j = 0; j < 8; ++j) vp[j] = shared[8 * lane + j];
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int j = 2 * w + k, i = d * 16 + j;
                    const int token = tokens[i];
                    sycl::ushort8 codes;
                    codes.load(0, succ + size_t(token) * 256 + 8 * lane);
                    float v = 0.f;
#pragma unroll
                    for (int z = 0; z < 8; ++z) v = sycl::fma(unpack(codes[z]), vp[z], v);
#pragma unroll
                    for (int dist = 16; dist; dist /= 2) v += sycl::permute_group_by_xor(sg, v, dist);
                    if (!lane) scores[j] = unary[i] + v;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (w) return;
                const int j = lane % 16;
                float x = scores[j];
                // A strict greater-than scan starts at slot zero. An unordered
                // first score therefore retains that slot.
                float peak = sycl::reduce_over_group(sg, sycl::isnan(x) ? -INFINITY : x, sycl::maximum<float>{});
                int winner = sycl::reduce_over_group(sg, (x == peak) ? j : 16, sycl::minimum<int>{});
                float e = sycl::exp(x - peak), sum = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) sum += sycl::group_broadcast(sg, e, i);
                if (lane < 16) output[pos].edge[j] = e / sum;
                if (!lane) {
                    output[pos].confidence = 1.f / sum;
                    output[pos].best = sycl::isnan(scores[0]) || winner == 16 ? 0 : winner;
                }
            });
    });
}

// Keep the linear choices and the tree in their original, disjoint slices.
inline void walk(sycl::queue* q, const Options* data, const int* tok, const int* anchor, int rows, int* out,
                 float cut) {
    q->parallel_for<Paths>(sycl::nd_range<1>{32, 16}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const int lane = it.get_local_linear_id();
        if (it.get_group(0) == 0) {
            int choice = 0;
            for (int d = 0; d < rows; ++d) {
                const int ix = d ? 1 + (d - 1) * 16 + lane : 0;
                float w = sycl::select_from_group(sg, data[ix].confidence, choice);
                choice = sycl::select_from_group(sg, data[ix].best, choice);
                if (lane == d) {
                    out[d] = tok[d * 16 + choice];
                    out[16 + d] = sycl::bit_cast<int>(w);
                }
            }
            return;
        }
        // Each lane tracks one child for every visited parent. Resolve
        // equal probabilities by parent order first and then by child.
        float candidates[df2_tree::max_rows - 1];
#pragma unroll
        for (int i = 0; i < df2_tree::max_rows - 1; ++i) candidates[i] = -1.f;
        int depth = 0, local_depth = 0, slot = 0, count = 1;
        float reach = 1.f;
        if (lane == 0) {
            out[df2_tree::tokens] = *anchor;
            out[df2_tree::parents] = -1;
            out[df2_tree::depths] = 0;
        }
        for (int i = 0; i < rows; ++i) {
            const int ix = depth ? 1 + 16 * (depth - 1) + slot : 0;
            float x = reach * data[ix].edge[lane];
            int best = 0;
            float value = -1.f;
#pragma unroll
            for (int j = 0; j < df2_tree::max_rows - 1; ++j) {
                if (j == i) candidates[j] = x;
                if (candidates[j] > value) {
                    value = candidates[j];
                    best = j;
                }
            }
            reach = sycl::reduce_over_group(sg, value, sycl::maximum<float>{});
            if (!(reach >= cut && reach > 0.f)) break;
            const int e = sycl::reduce_over_group(sg, value == reach ? best * 16 + lane : 128, sycl::minimum<int>{});
            const int parent = e / 16;
            slot = e % 16;
            const int from = sycl::select_from_group(sg, local_depth, parent);
            depth = from + 1;
            if (lane == i + 1) {
                local_depth = depth;
                out[df2_tree::parents + i + 1] = parent;
                out[df2_tree::tokens + i + 1] = tok[16 * from + slot];
                out[df2_tree::depths + i + 1] = depth;
            }
#pragma unroll
            for (int j = 0; j < df2_tree::max_rows - 1; ++j)
                if (parent == j && lane == slot) candidates[j] = -1.f;
            ++count;
        }
        if (!lane) out[df2_tree::count] = count;
    });
}
} // namespace strata::kernels::draft_paths
