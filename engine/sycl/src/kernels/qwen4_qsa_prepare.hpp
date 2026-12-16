#pragma once
#include <sycl/sycl.hpp>
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace strata::kernels::qwen4_stage {
// The QKV and index projections have run. The verifier supplies only
// resident INT8 pools with four cells per page, 16 query heads, two KV
// heads and four index heads. The index query is normalized in place.
struct Rows {
    const float *qg, *k, *v;
    float *q, *index;
    const float *gamma_q, *gamma_k, *gamma_ix;
    const int32_t *pos_q, *pos_k, *pos_ix;
    const int32_t* slots;
    int slot_stride;
    const int32_t* pages;
    int8_t *keys, *values;
    uint16_t *key_scale, *value_scale;
    const float* before;
    float* snapshot;
};

// With at most eight consecutive logical positions, an ancestry can
// complete at most two four-key blocks. Siblings may end at the same
// position with different keys. Only the prefix before the root is shared.
struct Branch {
    const float *raw, *gamma;
    const int32_t *steps, *parents;
    float* blocks;
};

struct Linear {
    const float *raw, *gamma;
    float *tail, *dead, *pooled;
    int32_t* block_pos;
    int capacity;
};

inline float rounded_key(float value) {
    return float(sycl::vec<float, 1>{value}.convert<sycl::half, sycl::rounding_mode::rte>()[0]);
}

// The old tail is already rounded. Read the four keys in append order,
// then preserve the indexer's subgroup sum and its four final partials.
template <class Table, class Args, class Read>
inline void reduce_key(Read read, const float* gamma, float* out, int p, const Table& table, const Args& a, float step,
                       float eps, sycl::sub_group sg, int lane) {
    float v[4], square[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = read(j, d);
            sum = j ? sum + x : x;
        }
        v[i] = sycl::fma(sum, .25f, 0.f);
        float z = v[i] * v[i];
#pragma unroll
        for (int d = 16; d; d /= 2) z += sycl::permute_group_by_xor(sg, z, d);
        square[i] = z;
    }
    const float ss = (square[0] + square[2]) + (square[1] + square[3]);
    const float inv = sycl::rsqrt(ss * (1.f / 128.f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = (inv * v[i]) * gamma[32 * i + lane];
    float co, si;
    if (!rope_tab_cs(table, p, lane, co, si)) {
        const float theta = float(p) * dpct::pow(step, float(lane));
        rope_scaled_angle(theta, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, lane, co, si);
    }
    const float lo = v[0], hi = v[1];
    v[0] = sycl::fma(lo, co, -(hi * si));
    v[1] = sycl::fma(lo, si, hi * co);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i * 32 + lane] = v[i];
}

template <class Table, class Args>
inline void pool(const Branch& r, const float* tail, int row, int slot, const Table& table, const int* multi,
                 const Args& a, float step, float eps, sycl::sub_group sg, int lane) {
    const int block = r.steps[kStepPos] / 4 + slot, last = 4 * block + 3;
    if (last > r.steps[row * kStepCount + kStepPos]) return;
    int node = row;
    while (r.steps[node * kStepCount + kStepPos] > last) node = r.parents[node];
    int path[4];
#pragma unroll
    for (int j = 3; j >= 0; --j) {
        path[j] = node;
        if (j && node >= 0) node = r.parents[node];
    }
    auto read = [&](int j, int d) { return path[j] < 0 ? tail[j * 128 + d] : rounded_key(r.raw[path[j] * 128 + d]); };
    reduce_key(read, r.gamma, r.blocks + (2 * row + slot) * 128, mrope_pos(multi, 4 * block, lane), table, a, step, eps,
               sg, lane);
}

// A straight window advances at most two blocks. The first subgroup is
// the only one that needs the old tail. It snapshots and updates its own
// channels, so no work-group reads a tail entry written by another group.
// The third subgroup handles the spare key after the last complete block.
template <class Table, class Args>
inline void append(const Rows& r, const Linear& l, int tokens, int task, const Table& table, const int* multi,
                   const Args& a, float step, float eps, sycl::sub_group sg, int lane) {
    const int root = r.slots[0];
    if (task == 0) {
#pragma unroll
        for (int i = 0; i < 12; ++i) r.snapshot[i * 32 + lane] = l.tail[i * 32 + lane];
    }
    if (root < 0 || root >= l.capacity) return;
    const int end = root + sycl::min(tokens, l.capacity - root);
    const int first = root / 4, next = end / 4;
    const bool spare = task == 2;
    const int block = spare ? 0 : first + task;
    if (spare && next > first && lane == 0) *l.block_pos = 4 * (next - 1);
    if (spare && root != 0) {
        if (next > first) {
#pragma unroll
            for (int i = 0; i < 4; ++i) l.pooled[size_t(next) * 128 + i * 32 + lane] = l.dead[i * 32 + lane];
        }
        return;
    }
    if (spare || block < next) {
        // At position zero all four spare entries point at the same key.
        auto read = [&](int j, int d) {
            const int index = spare ? 0 : 4 * block + j - root;
            return index < 0 ? l.tail[j * 128 + d] : rounded_key(l.raw[index * 128 + d]);
        };
        float* dst = l.pooled + size_t(spare ? next : block) * 128;
        const int p = spare ? 0 : mrope_pos(multi, 4 * block, lane);
        reduce_key(read, l.gamma, dst, p, table, a, step, eps, sg, lane);
        if (spare) {
#pragma unroll
            for (int i = 0; i < 4; ++i) l.dead[i * 32 + lane] = dst[i * 32 + lane];
        }
    }
    if (task != 0) return;

        // Replay the last write to each tail slot, including stale entries
        // from a completed block when its successor has fewer than three keys.
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        int pos = 4 * ((end - 1) / 4) + j;
        if (pos >= end) pos -= 4;
        if (pos < root) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = i * 32 + lane;
            l.tail[j * 128 + d] = rounded_key(l.raw[(pos - root) * 128 + d]);
        }
    }
}

class Prepare;
class PrepareBranch;
class PrepareLinear;
template <class State = std::nullptr_t>
inline void prepare(sycl::queue* queue, int tokens, Rows r, const RopeScaling& rope, float eps, State state = {}) {
    constexpr bool Tree = std::is_same_v<State, Branch>, Straight = std::is_same_v<State, Linear>;
    static_assert(Tree || Straight || std::is_same_v<State, std::nullptr_t>);
    using Op = std::conditional_t<Tree, PrepareBranch, std::conditional_t<Straight, PrepareLinear, Prepare>>;
    constexpr int W = 32;
    // Q, index Q, K and V each occupy a disjoint range of subgroups.
    // Three incomplete index rows must survive a speculative rollback.
    constexpr int heads = 16 + 4 + 2 + 2, tail = 3 * 128;
    const auto tab = rope_table_for(rope);
    const auto* mtab = mrope_table();
    const auto a = rope.kernel_args(64);
    const auto step = std::pow(static_cast<float>(rope.freq_base), -2.0f / 64.0f);
    const int groups = heads * tokens + (Straight ? 3 : tail / W + (Tree ? tokens * 2 : 0));
    queue->parallel_for<Op>(
        sycl::nd_range<1>{size_t(groups) * W, 32}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(W)]] {
            auto sg = it.get_sub_group();
            const int row = it.get_global_linear_id() / W, lane = it.get_global_linear_id() % W;
            if (row >= heads * tokens) {
                if constexpr (Straight) {
                    append(r, state, tokens, row - heads * tokens, tab, mtab, a, step, eps, sg, lane);
                    return;
                }
                if constexpr (Tree) {
                    const int slot = row - heads * tokens - tail / W;
                    if (slot >= 0) {
                        pool(state, r.before, slot / 2, slot % 2, tab, mtab, a, step, eps, sg, lane);
                        return;
                    }
                }
                int j = (row - heads * tokens) * W + lane;
                r.snapshot[j] = r.before[j];
                return;
            }
            // One subgroup holds the entire head. Keep the 32-wide butterfly
            // and the final eight partials in the same order as separate RMS.
            const int t = row / heads, h = row % heads;
            const bool ix = h >= 16 && h < 20, kv = h >= 20, value = h >= 22;
            const int idx = ix ? t * 4 + h - 16 : kv ? t * 2 + h % 2 : t * 16 + h;
            const float* src = ix ? r.index + idx * 128 : kv ? (value ? r.v : r.k) + idx * 256 : r.qg + idx * 512;
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = (i < 4 || !ix) ? src[W * i + lane] : 0.f;
            if (!value) {
                const float* gamma = ix ? r.gamma_ix : kv ? r.gamma_k : r.gamma_q;
                const int pos = (ix ? r.pos_ix : kv ? r.pos_k : r.pos_q)[idx];
                float sq[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sum = sycl::fma(x[i], x[i], 0.f);
#pragma unroll
                    for (int d = W / 2; d; d /= 2) sum += sycl::permute_group_by_xor(sg, sum, d);
                    sq[i] = sum;
                }
#pragma unroll
                for (int d = 4; d; d /= 2) {
#pragma unroll
                    for (int i = 0; i < d; ++i) sq[i] += sq[i + d];
                }
                const float inv = sycl::rsqrt(sq[0] * (ix ? 1.f / 128 : 1.f / 256) + eps);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < 4 || !ix) x[i] = (inv * x[i]) * gamma[W * i + lane];
                }
                {
                    const int pair = lane;
                    const int p = mrope_pos(mtab, pos, pair);
                    float co, si;
                    if (!rope_tab_cs(tab, p, pair, co, si)) {
                        const float theta = float(p) * dpct::pow(step, float(pair));
                        rope_scaled_angle(theta, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor,
                                          pair, co, si);
                    }
                    float lo = x[0], hi = x[1];
                    x[0] = sycl::fma(lo, co, -(hi * si));
                    x[1] = sycl::fma(lo, si, hi * co);
                }
            }
            if (!kv) {
                auto* dest = ix ? r.index + idx * 128 : r.q + idx * 256;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (i < 4 || !ix) dest[W * i + lane] = x[i];
                return;
            }

            // For tree verification the write position is physical. RoPE above
            // continues to use the logical position of the corresponding node.
            const int cell = r.slots[t * r.slot_stride];
            const int64_t page = r.pages[cell / 4];
            if (page < 0) return;
            const int64_t offset = (page * 2 + h % 2) * 4 + cell % 4;
            auto* codes = (value ? r.values : r.keys) + offset * 256;
            auto* factors = (value ? r.value_scale : r.key_scale) + offset * 4;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                float m = sycl::fmax(sycl::fabs(x[2 * b]), sycl::fabs(x[2 * b + 1]));
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                const auto bits = f16_from_f32(m / 127.f);
                if (lane == 0) factors[b] = bits;
                const float f = f32_from_f16(bits);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = x[b * 2 + j];
                    int q = f > 0 ? sycl::vec<float, 1>{v / f}.convert<int, sycl::rounding_mode::rte>()[0] : 0;
                    codes[b * 64 + j * W + lane] = int8_t(sycl::clamp(q, -127, 127));
                }
            }
        });
}
} // namespace strata::kernels::qwen4_stage
