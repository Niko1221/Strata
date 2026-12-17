#include "strata/kernels/kv_ext.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr uint32_t threads = 256;
constexpr uint32_t window_stride = kKvExtKvHeads * kKvExtHeadDim;

struct AppendInput {
    KvExtAppend host;
    const KvExtAppend* device;
    uint32_t max_rows;

    __device__ KvExtAppend get() const { return device ? *device : host; }
};

struct ExactRange {
    uint32_t valid_from;
    uint32_t ring_begin;
    uint32_t sealed_until;
};

__device__ KvExtStatus exact_range(const KvExtDesc& desc, KvExtAppend append,
                                   uint32_t max_rows, ExactRange& range) {
    const auto& state = *desc.state;
    if (append.pos0 != state.committed_end || append.expected_epoch != state.epoch ||
        state.epoch == UINT32_MAX || append.end < append.pos0 || append.end > desc.max_context ||
        append.end - append.pos0 > max_rows || desc.abi_version != kv_ext_abi_version) {
        return KvExtStatus::InvalidAppend;
    }
    const uint32_t group = kv_ext_group_size(desc);
    if (group && desc.record_bytes != kv_ext_kvarn_record_bytes(kv_ext_kvarn_k_bits(desc.format)))
        return KvExtStatus::InvalidAppend;
    const uint32_t tail = desc.tail_tokens;
    const uint32_t end = append.end;
    const uint64_t capacity = kv_ext_ring_capacity(tail, desc.rewind_horizon, group, desc.max_context);
    range.sealed_until = kv_ext_sealed_until(end, tail, group);
    range.valid_from = end;
    range.ring_begin = end;
    if (!capacity || !end) return KvExtStatus::Ok;
    if (capacity != uint64_t{desc.ring_mask} + 1 || !desc.k_ring || !desc.v_ring)
        return KvExtStatus::MissingExact;

    const uint32_t policy_from = kv_ext_retained_lower_bound(end, tail, desc.rewind_horizon, group);
    range.valid_from = kv_ext_max(policy_from, state.tail_valid_from);
    const uint32_t live_from = kv_ext_retained_lower_bound(end, tail, 0, group);
    if (range.valid_from > live_from || uint64_t{end} - range.valid_from > capacity)
        return KvExtStatus::MissingExact;
    range.ring_begin = kv_ext_max(append.pos0, range.valid_from);
    return KvExtStatus::Ok;
}

__global__ void bind_step(const KvExtDesc* desc, KvExtAppend* append, KvExtQuerySrc* source,
                          KvExtCurrent current, const int32_t* steps, uint32_t rows,
                          const int32_t* accepted_rows, uint32_t query_offset) {
    const uint32_t pos = static_cast<uint32_t>(*steps);
    const uint32_t epoch = desc->state->epoch;
    if (accepted_rows) rows = static_cast<uint32_t>(*accepted_rows);
    *append = KvExtAppend{pos, pos + rows, epoch};
    if (source)
        *source = KvExtQuerySrc{desc, current.k, current.v, steps + query_offset, nullptr, pos, rows, nullptr, epoch, 0};
}

__global__ void set_query_steps(KvExtQuerySrc* source, const int32_t* steps) {
    source->step = steps;
}

__global__ void state_reset(KvExtState* state, bool fresh) {
    const uint32_t previous = fresh ? 0 : state->epoch;
    if (previous == UINT32_MAX) {
        state->status = static_cast<uint32_t>(KvExtStatus::InvalidAppend);
        return;
    }
    *state = KvExtState{0, 0, 0, previous + 1, 0, 0, 0, 0};
}

__device__ void stage_fp16_rows(KvExtState* state, const float* k, const float* v,
                           uint16_t* k_cur, uint16_t* v_cur, uint64_t elements) {
    for (uint64_t i = uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < elements;
         i += uint64_t{gridDim.x} * blockDim.x) {
        const uint16_t kh = __half_as_ushort(__float2half_rn(k[i]));
        const uint16_t vh = __half_as_ushort(__float2half_rn(v[i]));
        if ((kh & 0x7c00) == 0x7c00 || (vh & 0x7c00) == 0x7c00)
            atomicCAS(&state->status, 0u, static_cast<uint32_t>(KvExtStatus::NonFinite));
        k_cur[i] = kh;
        v_cur[i] = vh;
    }
}

__global__ void stage_fp16(KvExtState* state, const float* k, const float* v,
                           uint16_t* k_cur, uint16_t* v_cur, uint64_t elements) {
    stage_fp16_rows(state, k, v, k_cur, v_cur, elements);
}

// Match fwht256_kernel's operation order, rounding only the final values.
__device__ void rotate_to_exact(KvExtState& state, const float* input, uint16_t* output, int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) values[i] = input[i * 32 + lane] * (1.0f / 16.0f);
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, values[i], bit);
            values[i] = (lane & bit) ? other - values[i] : values[i] + other;
        }
    }
#pragma unroll
    for (int step = 1; step < 8; step *= 2) {
#pragma unroll
        for (int i = 0; i < 8; i += 2 * step) {
#pragma unroll
            for (int j = 0; j < step; ++j) {
                const float x = values[i + j], y = values[i + j + step];
                values[i + j] = x + y;
                values[i + j + step] = x - y;
            }
        }
    }
    bool nonfinite = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t bits = __half_as_ushort(__float2half_rn(values[i]));
        output[i * 32 + lane] = bits;
        nonfinite |= (bits & 0x7c00) == 0x7c00;
    }
    if (__any_sync(0xffffffffu, nonfinite) && lane == 0)
        atomicCAS(&state.status, 0u, static_cast<uint32_t>(KvExtStatus::NonFinite));
}

template<bool Rotate>
__global__ void prepare_window(const KvExtDesc* desc, KvExtAppend* append_out, KvExtQuerySrc* source,
                                KvExtCurrent current, const int32_t* steps, uint32_t rows, uint32_t offset,
                                const float* k, const float* v, uint32_t expected_pos) {
    auto& state = *desc->state;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t pos = static_cast<uint32_t>(*steps);
        const KvExtAppend append{pos, pos + rows, state.epoch};
        *append_out = append;
        *source = KvExtQuerySrc{desc, current.k, current.v, steps + offset * kStepCount,
                                nullptr, pos, rows, nullptr, state.epoch, 0};
        if (atomicAdd(&state.status, 0u) == 0) {
            ExactRange range;
            const auto error = expected_pos != UINT32_MAX && pos != expected_pos
                ? KvExtStatus::InvalidAppend : exact_range(*desc, append, rows, range);
            if (error == KvExtStatus::Ok) {
                state.pending_end = append.end;
                state.pending_sealed_until = range.sealed_until;
            } else {
                atomicCAS(&state.status, 0u, static_cast<uint32_t>(error));
            }
        }
    }
    if constexpr (Rotate) {
        // The grid is capped even when prefill stages a very large chunk.
        for (uint64_t warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
             warp < uint64_t{rows - offset} * (2 * kKvExtKvHeads); warp += gridDim.x * blockDim.x / 32) {
            const bool value = warp & 1;
            const uint64_t channel = (warp / 2) * kKvExtHeadDim;
            auto* output = const_cast<uint16_t*>(value ? current.v : current.k) + uint64_t{offset} * window_stride + channel;
            rotate_to_exact(state, (value ? v : k) + channel, output, threadIdx.x & 31);
        }
    } else {
        stage_fp16_rows(&state, k, v, const_cast<uint16_t*>(current.k) + uint64_t{offset} * window_stride,
                        const_cast<uint16_t*>(current.v) + uint64_t{offset} * window_stride, uint64_t{rows - offset} * window_stride);
    }
}

template<bool Tree = false>
__device__ void commit_layer(const KvExtDesc* desc, KvExtCurrent current, const int32_t* steps,
                             uint32_t max_rows, const int32_t* accepted_rows, const int32_t* path = nullptr) {
    auto& state = *desc->state;
    if (state.status) return;
    const uint32_t pos = static_cast<uint32_t>(*steps);
    const uint32_t count = accepted_rows ? static_cast<uint32_t>(*accepted_rows) : max_rows;
    if (accepted_rows && !count) {
        if (threadIdx.x == 0) {
            state.pending_end = state.committed_end;
            state.pending_sealed_until = state.sealed_until;
        }
        return;
    }
    const KvExtAppend append{pos, pos + count, state.epoch};
    ExactRange range;
    const auto error = exact_range(*desc, append, max_rows, range);
    bool invalid_path = false;
    if constexpr (Tree) {
        // Host acceptance verifies the parent relation. Check the gather
        // indices against the actual pending window, not the graph capacity.
        invalid_path = count > max_rows || count > 8 || path[0] != 0;
        for (uint32_t i = 0; !invalid_path && i < count; ++i)
            invalid_path = (i && path[i] <= path[i - 1]) ||
                static_cast<uint32_t>(path[i]) >= max_rows ||
                static_cast<uint32_t>(path[i]) >= state.pending_end - pos;
    }
    if (error != KvExtStatus::Ok || count == 0 || append.end > state.pending_end || invalid_path ||
        range.sealed_until > state.pending_sealed_until) {
        // The failure path is CTA-uniform. Every lane makes the decision before
        // the designated writer updates status.
        __syncthreads();
        if (threadIdx.x == 0)
            state.status = static_cast<uint32_t>(error == KvExtStatus::Ok ? KvExtStatus::InvalidAppend : error);
        return;
    }
    constexpr uint32_t vectors = window_stride / (sizeof(uint4) / sizeof(uint16_t));
    const uint32_t copy_rows = append.end - range.ring_begin;
    for (uint32_t i = threadIdx.x; i < copy_rows * vectors; i += blockDim.x) {
        const uint32_t row = i / vectors;
        const uint32_t logical = range.ring_begin + row;
        const uint32_t src = Tree ? static_cast<uint32_t>(path[logical - pos]) : logical - pos;
        const uint64_t source = uint64_t{src} * vectors + i % vectors;
        const uint64_t dest = uint64_t{logical & desc->ring_mask} * vectors + i % vectors;
        reinterpret_cast<uint4*>(desc->k_ring)[dest] =
            reinterpret_cast<const uint4*>(current.k)[source];
        reinterpret_cast<uint4*>(desc->v_ring)[dest] =
            reinterpret_cast<const uint4*>(current.v)[source];
    }
    __syncthreads();
    if (threadIdx.x == 0)
        state = KvExtState{append.end, range.sealed_until, range.valid_from, state.epoch + 1,
                           append.end, range.sealed_until, 0, 0};
}

__global__ void commit_window(const KvExtDesc* desc, KvExtCurrent current, const int32_t* steps,
                              uint32_t max_rows, const int32_t* accepted_rows) {
    commit_layer(desc, current, steps, max_rows, accepted_rows);
}

template<bool Tree>
__global__ void commit_layers(const KvExtCommitLayers layers, const int32_t* steps,
                              uint32_t max_rows, const int32_t* accepted_rows, const int32_t* path) {
    commit_layer<Tree>(layers.desc[blockIdx.x], layers.current[blockIdx.x], steps, max_rows, accepted_rows, path);
}

__global__ void snapshot_indexer(float* tail_copy, const float* tail, uint32_t tail_count,
                                 float* dead_copy, const float* dead, uint32_t dead_count,
                                 int32_t* block_copy, const int32_t* block, const int32_t* one_step) {
    if (one_step) {
        // A one-row window cannot be partially accepted. Only one raw
        // tail slot changes, or the spare pooled row at block completion.
        const uint32_t slot = uint32_t(*one_step) % (tail_count / dead_count + 1);
        if (threadIdx.x < dead_count) {
            if (slot * dead_count < tail_count) tail_copy[threadIdx.x] = tail[slot * dead_count + threadIdx.x];
            dead_copy[threadIdx.x] = dead[threadIdx.x];
        }
        if (!threadIdx.x) *block_copy = *block;
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tail_count) tail_copy[i] = tail[i];
    else if (i < tail_count + dead_count) dead_copy[i - tail_count] = dead[i - tail_count];
    else if (i == tail_count + dead_count) *block_copy = *block;
}

__global__ void collect_status(KvExtStatusSources sources, int32_t* result) {
    const int i = threadIdx.x;
    const unsigned failures = __ballot_sync(0xffffffffu, i < sources.count && sources.state[i]->status != 0);
    if (i == 0) *result = failures ? sources.layer[__ffs(failures) - 1] + 1 : 0;
}

__device__ void update_state_impl(const KvExtDesc* desc, AppendInput input, bool publish) {
    auto& state = *desc->state;
    if (state.status) return;
    const auto append = input.get();
    ExactRange range;
    const auto error = exact_range(*desc, append, input.max_rows, range);
    if (error != KvExtStatus::Ok) {
        state.status = static_cast<uint32_t>(error);
        return;
    }
    if (publish) {
        if (state.pending_end != append.end || state.pending_sealed_until != range.sealed_until) {
            state.status = static_cast<uint32_t>(KvExtStatus::InvalidAppend);
            return;
        }
        // A single writer publishes the whole state. Consumers are ordered by the
        // stream (or by an event recorded after publication).
        state = KvExtState{append.end, range.sealed_until, range.valid_from, state.epoch + 1,
                           append.end, range.sealed_until, 0, 0};
    } else {
        state.pending_end = append.end;
        state.pending_sealed_until = range.sealed_until;
    }
}

__global__ void update_state(const KvExtDesc* desc, AppendInput input, bool publish, int32_t* mapped_status = nullptr) {
    update_state_impl(desc, input, publish);
    // The stage fence orders this mapped store with host status inspection.
    if (mapped_status) *mapped_status = static_cast<int32_t>(desc->state->status);
}

__global__ void commit_exact(const KvExtDesc* desc, AppendInput input, KvExtCurrent current, uint32_t stride) {
    __shared__ uint32_t begin, first, rows;
    if (!threadIdx.x) {
        rows = 0;
        const auto append = input.get();
        ExactRange range;
        if (!desc->state->status && desc->state->pending_end == append.end &&
            exact_range(*desc, append, input.max_rows, range) == KvExtStatus::Ok &&
            desc->state->pending_sealed_until == range.sealed_until) {
            begin = range.ring_begin;
            first = append.pos0;
            rows = append.end - begin;
        }
    }
    __syncthreads();
    if (blockIdx.x >= rows) return;
    const bool aligned = !(stride % 8) && !((uintptr_t(current.k) | uintptr_t(current.v) |
                           uintptr_t(desc->k_ring) | uintptr_t(desc->v_ring)) & 15);
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint32_t pos = static_cast<uint32_t>(begin + row);
        const uint64_t source = uint64_t{pos - first} * stride;
        const uint64_t dest = uint64_t{pos & desc->ring_mask} * stride;
        if (aligned) {
            for (uint64_t i = threadIdx.x; i < stride / 8; i += blockDim.x) {
                reinterpret_cast<uint4*>(desc->k_ring + dest)[i] = reinterpret_cast<const uint4*>(current.k + source)[i];
                reinterpret_cast<uint4*>(desc->v_ring + dest)[i] = reinterpret_cast<const uint4*>(current.v + source)[i];
            }
        } else {
            for (uint64_t i = threadIdx.x; i < stride; i += blockDim.x) {
                desc->k_ring[dest + i] = current.k[source + i];
                desc->v_ring[dest + i] = current.v[source + i];
            }
        }
    }
}

__global__ void check_journal(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal) {
    auto& state = *desc->state;
    if (state.status) return;
    ExactRange range;
    const auto error = exact_range(*desc, append, UINT32_MAX, range);
    if (error != KvExtStatus::Ok) {
        state.status = static_cast<uint32_t>(error);
    } else if (append.end - range.ring_begin > journal.capacity_rows ||
               (append.end > range.ring_begin && (!journal.k || !journal.v))) {
        state.status = static_cast<uint32_t>(KvExtStatus::JournalTooSmall);
    }
}

template<bool restore>
__global__ void journal_exact(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal, uint32_t stride) {
    const auto& state = *desc->state;
    if ((!restore && state.status) || state.pending_end != append.end) return;
    ExactRange range;
    if (exact_range(*desc, append, UINT32_MAX, range) != KvExtStatus::Ok) return;
    const uint32_t rows = append.end - range.ring_begin;
    if (rows > journal.capacity_rows || !journal.k || !journal.v || !append.pos0) return;
    const uint32_t old_last = append.pos0 - 1;
    const uint32_t old_from = state.tail_valid_from;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint32_t slot = static_cast<uint32_t>(range.ring_begin + row) & desc->ring_mask;
        // Most recent old position congruent to this slot. Slots with no live row
        // may never have been initialized and need no journal entry.
        const uint32_t distance = (old_last - slot) & desc->ring_mask;
        if (distance > old_last || old_last - distance < old_from) continue;
        const uint64_t dst = uint64_t{slot} * stride;
        const uint64_t saved = row * stride;
        for (uint64_t i = threadIdx.x; i < stride; i += blockDim.x) {
            if constexpr (restore) {
                desc->k_ring[dst + i] = journal.k[saved + i];
                desc->v_ring[dst + i] = journal.v[saved + i];
            } else {
                journal.k[saved + i] = desc->k_ring[dst + i];
                journal.v[saved + i] = desc->v_ring[dst + i];
            }
        }
    }
}

uint32_t blocks(uint64_t count) {
    return static_cast<uint32_t>(count > 65535 ? 65535 : count);
}

uint32_t append_rows(KvExtAppend append) { return kv_ext_sub(append.end, append.pos0); }

cudaError_t launch_commit(const KvExtDesc* desc, AppendInput input, KvExtCurrent current,
                          uint32_t stride, cudaStream_t stream, uint64_t ring_capacity) {
    if (!input.max_rows) return cudaSuccess;
    if (!desc || !stride || !current.k || !current.v) return cudaErrorInvalidValue;
    const uint64_t rows = ring_capacity && ring_capacity < input.max_rows ? ring_capacity : input.max_rows;
    commit_exact<<<blocks(rows), 64, 0, stream>>>(desc, input, current, stride);
    return cudaGetLastError();
}

}  // namespace

cudaError_t kv_ext_bind_step(const KvExtDesc* desc, KvExtAppend* append, KvExtQuerySrc* source,
                             KvExtCurrent current, const int32_t* steps, uint32_t rows,
                             const int32_t* accepted_rows, uint32_t query_offset, cudaStream_t stream) {
    bind_step<<<1, 1, 0, stream>>>(desc, append, source, current, steps, rows, accepted_rows, query_offset);
    return cudaGetLastError();
}

cudaError_t kv_ext_set_query_steps(KvExtQuerySrc* source, const int32_t* steps, cudaStream_t stream) {
    set_query_steps<<<1, 1, 0, stream>>>(source, steps);
    return cudaGetLastError();
}

cudaError_t kv_ext_state_init(KvExtState* state, cudaStream_t stream) {
    if (!state) return cudaErrorInvalidValue;
    state_reset<<<1, 1, 0, stream>>>(state, true);
    return cudaGetLastError();
}

cudaError_t kv_ext_state_reset(KvExtState* state, cudaStream_t stream) {
    if (!state) return cudaErrorInvalidValue;
    state_reset<<<1, 1, 0, stream>>>(state, false);
    return cudaGetLastError();
}

cudaError_t kv_ext_stage_fp16_from_fp32(KvExtState* state, const float* k, const float* v,
                                       uint16_t* k_cur, uint16_t* v_cur, uint64_t elements, cudaStream_t stream) {
    if (!elements) return cudaSuccess;
    if (!state || !k || !v || !k_cur || !v_cur || elements > SIZE_MAX / sizeof(float))
        return cudaErrorInvalidValue;
    stage_fp16<<<blocks(1 + (elements - 1) / threads), threads, 0, stream>>>(state, k, v, k_cur, v_cur, elements);
    return cudaGetLastError();
}

cudaError_t kv_ext_prepare_host(const KvExtDesc* desc, KvExtAppend append, cudaStream_t stream) {
    if (!desc) return cudaErrorInvalidValue;
    update_state<<<1, 1, 0, stream>>>(desc, {append, nullptr, append_rows(append)}, false);
    return cudaGetLastError();
}

cudaError_t kv_ext_prepare_dev(const KvExtDesc* desc, const KvExtAppend* append,
                              uint32_t max_rows, cudaStream_t stream) {
    if (!desc || !append) return cudaErrorInvalidValue;
    update_state<<<1, 1, 0, stream>>>(desc, {{}, append, max_rows}, false);
    return cudaGetLastError();
}

cudaError_t kv_ext_prepare_window(const KvExtDesc* desc, KvExtAppend* append, KvExtQuerySrc* source,
                                  KvExtCurrent current, const int32_t* steps, uint32_t rows, uint32_t offset,
                                  const float* k, const float* v, cudaStream_t stream, bool rotate, uint32_t expected_pos) {
    if (rows <= offset || !desc || !append || !source || !current.k || !current.v || !steps || !k || !v)
        return cudaErrorInvalidValue;
    if (rotate)
        prepare_window<true><<<blocks((uint64_t{rows - offset} + 1) / 2), rows - offset == 1 ? 128 : threads, 0, stream>>>(
            desc, append, source, current, steps, rows, offset, k, v, expected_pos);
    else
        prepare_window<false><<<blocks(uint64_t{rows - offset} * window_stride / threads), threads, 0, stream>>>(
            desc, append, source, current, steps, rows, offset, k, v, expected_pos);
    return cudaGetLastError();
}

cudaError_t kv_ext_commit_window(const KvExtDesc* desc, KvExtCurrent current, const int32_t* steps,
                                 uint32_t max_rows, const int32_t* accepted_rows, cudaStream_t stream) {
    commit_window<<<1, max_rows == 1 ? 64 : 128, 0, stream>>>(desc, current, steps, max_rows, accepted_rows);
    return cudaGetLastError();
}

cudaError_t kv_ext_commit_layers(const KvExtCommitLayers& layers, const int32_t* steps,
                                 uint32_t max_rows, const int32_t* accepted_rows, cudaStream_t stream,
                                 const int32_t* tree_path) {
    if (layers.count < 0 || layers.count > KvExtStatusSources::capacity) return cudaErrorInvalidValue;
    if (!layers.count) return cudaSuccess;  // a split with no QSA layers
    if (!steps || !max_rows) return cudaErrorInvalidValue;
    for (int i = 0; i < layers.count; ++i)
        if (!layers.desc[i] || !layers.current[i].k || !layers.current[i].v) return cudaErrorInvalidValue;
    if (tree_path) {
        if (!accepted_rows) return cudaErrorInvalidValue;
        commit_layers<true><<<layers.count, 128, 0, stream>>>(layers, steps, max_rows, accepted_rows, tree_path);
    } else {
        commit_layers<false><<<layers.count, max_rows == 1 ? 64 : 128, 0, stream>>>(layers, steps, max_rows, accepted_rows, nullptr);
    }
    return cudaGetLastError();
}

// A proposed row may have completed the last open indexer block. Restore
// that spare, the dead key and the block position before replaying the keep.
// Run on the same stream as both parities. In particular the successor
// cannot refill a newly sealed group while rollback removes its tags.
template<bool Restore>
__global__ void pipeline_checkpoint(KvExtPipelineLayer layer, KvExtPipelineJournal* journal,
                                    uint32_t pos, uint32_t rows) {
    const auto& desc = *layer.desc;
    auto& state = *desc.state;
    const KvExtState prepared = Restore ? journal->prepared : state;
    const auto i = threadIdx.x;
    if (state.status) return;
    if (prepared.committed_end != pos || prepared.pending_end != pos + rows ||
        (Restore && (state.committed_end != prepared.pending_end || state.epoch != prepared.epoch + 1))) {
        __syncthreads();
        if (!i) state.status = static_cast<uint32_t>(KvExtStatus::InvalidAppend);
        return;
    }
    constexpr unsigned vectors = window_stride * sizeof(uint16_t) / sizeof(uint4);
    for (unsigned j = i; j < rows * vectors; j += blockDim.x) {
        const unsigned p = pos + j / vectors;
        const uint64_t ring = uint64_t{p & desc.ring_mask} * vectors + j % vectors;
        // A previously unused ring row has no contents to preserve.
        const bool live = p - prepared.tail_valid_from > desc.ring_mask;
        if constexpr (Restore) {
            reinterpret_cast<uint4*>(layer.k)[j] = reinterpret_cast<uint4*>(journal->k)[j];
            reinterpret_cast<uint4*>(layer.v)[j] = reinterpret_cast<uint4*>(journal->v)[j];
            if (live) {
                reinterpret_cast<uint4*>(desc.k_ring)[ring] = reinterpret_cast<uint4*>(journal->old_k)[j];
                reinterpret_cast<uint4*>(desc.v_ring)[ring] = reinterpret_cast<uint4*>(journal->old_v)[j];
            }
        } else {
            reinterpret_cast<uint4*>(journal->k)[j] = reinterpret_cast<uint4*>(layer.k)[j];
            reinterpret_cast<uint4*>(journal->v)[j] = reinterpret_cast<uint4*>(layer.v)[j];
            if (live) {
                reinterpret_cast<uint4*>(journal->old_k)[j] = reinterpret_cast<uint4*>(desc.k_ring)[ring];
                reinterpret_cast<uint4*>(journal->old_v)[j] = reinterpret_cast<uint4*>(desc.v_ring)[ring];
            }
        }
    }
    if constexpr (Restore) {
        if (i < 128) layer.dead[i] = journal->dead[i];
        if (!i) *layer.block = journal->block;
        // Only fully committed groups enter CLOCK. A successor can have
        // cached the one seal crossed by the speculative commit. Backing
        // past sealed_until is invisible until a subsequent reseal.
        if (layer.pages && prepared.pending_sealed_until > prepared.sealed_until) {
            if (!i) layer.affine_valid[prepared.sealed_until / kKvExtGroupTokens] = 0;
            if (i < kKvExtGroupTokens / kKvExtPageCells) {
                const unsigned page = prepared.sealed_until / kKvExtPageCells + i;
                const int slot = layer.pages[page];
                if (slot >= 0) layer.slots[slot] = -1;
                layer.pages[page] = -1;
            }
        }
        __syncthreads();
        if (!i) {
            const auto epoch = state.epoch;
            state = prepared;
            state.epoch = epoch;  // never reuse the epoch of a discarded proposal
        }
    } else {
        if (i < 128) journal->dead[i] = layer.dead[i];
        if (!i) {
            journal->block = *layer.block;
            journal->prepared = prepared;
        }
    }
}

cudaError_t kv_ext_pipeline_checkpoint(KvExtPipelineLayer layer, KvExtPipelineJournal* journal,
                                       uint32_t pos, uint32_t rows, bool restore, cudaStream_t stream) {
    if (!journal || !layer.desc || !layer.k || !layer.v || !layer.dead || !layer.block ||
        (layer.pages && (!layer.slots || !layer.affine_valid)) || !rows || rows > KvExtPipelineJournal::rows)
        return cudaErrorInvalidValue;
    if (restore) pipeline_checkpoint<true><<<1, threads, 0, stream>>>(layer, journal, pos, rows);
    else pipeline_checkpoint<false><<<1, threads, 0, stream>>>(layer, journal, pos, rows);
    return cudaGetLastError();
}

__global__ void restore_slot_indexer(float* dead, float* pooled, int32_t* block, const float* dead_copy,
                                     const int32_t* block_copy, uint32_t width, const KvExtDesc* desc) {
    const auto pos = desc->state->committed_end;
    for (uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
        dead[i] = dead_copy[i];
        pooled[uint64_t{pos / kKvExtPageCells} * width + i] = dead_copy[i];
    }
    if (threadIdx.x == 0) *block = *block_copy;
}

cudaError_t kv_ext_restore_slot_indexer(float* dead, float* pooled, int32_t* block,
                                        const float* dead_copy, const int32_t* block_copy, uint32_t width,
                                        const KvExtDesc* desc, cudaStream_t stream) {
    restore_slot_indexer<<<1, 128, 0, stream>>>(dead, pooled, block, dead_copy, block_copy, width, desc);
    return cudaGetLastError();
}

cudaError_t kv_ext_snapshot_indexer(float* tail_copy, const float* tail, uint32_t tail_count,
                                     float* dead_copy, const float* dead, uint32_t dead_count,
                                     int32_t* block_copy, const int32_t* block, cudaStream_t stream,
                                     const int32_t* one_step) {
    if (one_step && (!dead_count || dead_count > threads || tail_count % dead_count)) return cudaErrorInvalidValue;
    snapshot_indexer<<<one_step ? 1 : (tail_count + dead_count) / threads + 1, threads, 0, stream>>>(
        tail_copy, tail, tail_count, dead_copy, dead, dead_count, block_copy, block, one_step);
    return cudaGetLastError();
}

cudaError_t kv_ext_collect_status(KvExtStatusSources sources, int32_t* mapped_result, cudaStream_t stream) {
    collect_status<<<1, KvExtStatusSources::capacity, 0, stream>>>(sources, mapped_result);
    return cudaGetLastError();
}

cudaError_t kv_ext_commit_exact_host(const KvExtDesc* desc, KvExtAppend append, KvExtCurrent current,
                                    uint32_t row_elements, cudaStream_t stream, uint64_t ring_capacity) {
    return launch_commit(desc, {append, nullptr, append_rows(append)}, current, row_elements, stream, ring_capacity);
}

cudaError_t kv_ext_commit_exact_dev(const KvExtDesc* desc, const KvExtAppend* append, KvExtCurrent current,
                                   uint32_t row_elements, uint32_t max_rows, cudaStream_t stream, uint64_t ring_capacity) {
    if (!append) return cudaErrorInvalidValue;
    return launch_commit(desc, {{}, append, max_rows}, current, row_elements, stream, ring_capacity);
}

cudaError_t kv_ext_publish_host(const KvExtDesc* desc, KvExtAppend append, cudaStream_t stream) {
    if (!desc) return cudaErrorInvalidValue;
    update_state<<<1, 1, 0, stream>>>(desc, {append, nullptr, append_rows(append)}, true);
    return cudaGetLastError();
}

cudaError_t kv_ext_publish_dev(const KvExtDesc* desc, const KvExtAppend* append, cudaStream_t stream, int32_t* mapped_status) {
    if (!desc || !append) return cudaErrorInvalidValue;
    update_state<<<1, 1, 0, stream>>>(desc, {{}, append, UINT32_MAX}, true, mapped_status);
    return cudaGetLastError();
}

cudaError_t kv_ext_journal_save(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal,
                               uint32_t row_elements, cudaStream_t stream) {
    if (!desc || !row_elements) return cudaErrorInvalidValue;
    const uint32_t rows = append_rows(append);
    if (!rows) return cudaSuccess;
    check_journal<<<1, 1, 0, stream>>>(desc, append, journal);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    journal_exact<false><<<blocks(rows), threads, 0, stream>>>(desc, append, journal, row_elements);
    return cudaGetLastError();
}

cudaError_t kv_ext_journal_restore(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal,
                                  uint32_t row_elements, cudaStream_t stream) {
    if (!desc || !row_elements) return cudaErrorInvalidValue;
    const uint32_t rows = append_rows(append);
    if (!rows) return cudaSuccess;
    journal_exact<true><<<blocks(rows), threads, 0, stream>>>(desc, append, journal, row_elements);
    return cudaGetLastError();
}

}  // namespace strata::kernels
