#pragma once
#include "strata/core/geometry.hpp"

namespace strata::core {

struct TpHeadRange { int64_t begin = 0, count = 0; };

struct TpGdnRanges {
    TpHeadRange k, first_v;
    int64_t stride;
    int count;
    TpHeadRange value(int i) const {
        if (i < 0 || i >= count) return {};
        return {first_v.begin + stride * i, first_v.count};
    }
};

inline TpGdnRanges tp_gdn_ranges(int64_t k, int64_t v, int size, int rank, bool grouped) {
    if (rank < 0 || rank >= size || k <= 0 || v <= 0 || k % size || v % k) return {};
    const TpHeadRange keys{rank * (k / size), k / size};
    if (grouped) return {keys, {rank * (v / size), v / size}, 0, 1};
    return {keys, keys, k, int(v / k)};
}

inline int index_owner(int64_t qi, int tp_size) {
    return qi < 0 || tp_size <= 0 ? -1 : int(qi % tp_size);
}

struct TpPartition {
    ModelGeometry local;
    bool valid;
    bool routed_aligned(int64_t block) const {
        return valid && block > 0 && local.n_ff % block == 0;
    }
};

// Equal shards only. Kernel shapes and quantization are separate decisions.
inline TpPartition tp_partition(const ModelGeometry& g, int size) {
    auto m = g;
    if (size <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.n_head % g.n_head_kv ||
        g.n_head % size || g.n_head_kv % size || g.n_ff < 0 || g.n_ff_shexp < 0 ||
        g.n_ff % size || g.n_ff_shexp % size ||
        ((g.ssm_k_heads || g.ssm_v_heads) &&
         !tp_gdn_ranges(g.ssm_k_heads, g.ssm_v_heads, size, 0, false).count)) return {m, false};
    m.n_head /= size;
    m.n_head_kv /= size;
    m.ssm_k_heads /= size;
    m.ssm_v_heads /= size;
    m.ssm_value_dim = m.ssm_state_size * m.ssm_v_heads;
    m.ssm_conv_channels = 2 * m.ssm_state_size * m.ssm_k_heads + m.ssm_value_dim;
    m.n_ff_shexp /= size;
    m.n_ff /= size;
    return {m, true};
}

}  // namespace strata::core
