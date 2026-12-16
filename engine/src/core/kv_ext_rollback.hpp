#pragma once

#include "strata/core/session.hpp"
#include "strata/kernels/elementwise.hpp"

namespace strata::core {

// A cancelled one-row window saved just the overwritten raw tail slot
// at the start of each layer's snapshot. A block completion saved none.
inline bool rollback_extended_indexer(const SessionState& ss, const ModelGeometry& g, int64_t lo, int64_t hi,
                               const float* tail_snap, int64_t position, bool one, cudaStream_t stream, std::string& err) {
    const int64_t stride = (g.idx_block - 1) * g.idx_key_dim;
    for (int64_t j = 0; j < ss.verify_qsa_count(lo, hi, g.qsa_interval); ++j) {
        const int64_t qi = lo / g.qsa_interval + j;
        const QsaState& layer = ss.qsa_states[qi];
        if (!layer.extended) {
            err = "verify: missing extended KV indexer binding";
            return false;
        }
        const int64_t offset = one ? (position % g.idx_block) * g.idx_key_dim : 0;
        if (offset < stride)
            strata::kernels::copy_from_mapped(layer.idx_tail + offset, tail_snap + (size_t) qi * stride,
                                              one ? g.idx_key_dim : stride, stream);
        if (!qsa_extended_restore_indexer(layer, g, position, stream)) {
            err = "verify: restoring the extended KV indexer failed";
            return false;
        }
    }
    if (cudaStreamSynchronize(stream) == cudaSuccess) return true;
    err = "verify: rolling back the extended KV window failed";
    return false;
}
} // namespace strata::core
