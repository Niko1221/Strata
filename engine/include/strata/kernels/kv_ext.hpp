#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#define STRATA_KV_HD __host__ __device__
#else
#define STRATA_KV_HD
#endif

namespace strata::kernels {

inline constexpr int kKvExtKvHeads = 2;
inline constexpr int kKvExtHeadDim = 256;
inline constexpr int kKvExtGroupTokens = 128;
inline constexpr int kKvExtKvarnWidth = 128;
inline constexpr int kKvExtPageCells = 4;
inline constexpr int kKvExtSlicesPerHead = kKvExtHeadDim / kKvExtKvarnWidth;
inline constexpr int kKvExtRecordsPerGroup = kKvExtKvHeads * kKvExtSlicesPerHead;
inline constexpr uint32_t kv_ext_record_bytes = 8960;
inline constexpr uint32_t kv_ext_abi_version = 3;
// Version in persisted KVarN metadata. Version 1 stored feature-major K.
inline constexpr uint32_t kv_ext_kvarn_record_version = 2;

enum class KvExtFormat : uint32_t {
    Fp16 = 0, Int8 = 1, Fp8 = 2, Q4_0 = 3, K8V4 = 4, Kvarn4 = 5,
    Kvarn2 = 6, Kvarn3 = 7, Kvarn5 = 8, Kvarn6 = 9, Kvarn7 = 10, Kvarn8 = 11,
    SealKv = 12,
};
// Existing symmetric format and wire IDs are kept. Mixed IDs encode ordered widths.
inline constexpr uint32_t kKvExtMixedBase = 0x100;
STRATA_KV_HD constexpr uint32_t kv_ext_kvarn_bits(uint32_t fmt) {
    if (fmt == static_cast<uint32_t>(KvExtFormat::Kvarn4)) return 4;
    if (fmt == static_cast<uint32_t>(KvExtFormat::Kvarn2)) return 2;
    if (fmt == static_cast<uint32_t>(KvExtFormat::Kvarn3)) return 3;
    if (fmt >= static_cast<uint32_t>(KvExtFormat::Kvarn5) &&
        fmt <= static_cast<uint32_t>(KvExtFormat::Kvarn8)) return fmt - 3;
    return 0;
}

STRATA_KV_HD constexpr KvExtFormat kv_ext_kvarn_format_for_bits(uint32_t bits) {
    if (bits == 4) return KvExtFormat::Kvarn4;
    if (bits == 2 || bits == 3) return static_cast<KvExtFormat>(bits + 4);
    if (bits >= 5 && bits <= 8) return static_cast<KvExtFormat>(bits + 3);
    return KvExtFormat::Fp16;
}

STRATA_KV_HD constexpr KvExtFormat kv_ext_kvarn_format_for_pair(uint32_t k_bits, uint32_t v_bits) {
    if (k_bits < 2 || k_bits > 8 || v_bits < 2 || v_bits > 8) return KvExtFormat::Fp16;
    if (k_bits == v_bits) return kv_ext_kvarn_format_for_bits(k_bits);
    return static_cast<KvExtFormat>(kKvExtMixedBase + (k_bits << 4) + v_bits);
}

STRATA_KV_HD constexpr bool kv_ext_kvarn_mixed(uint32_t fmt) {
    if (fmt < kKvExtMixedBase || fmt > kKvExtMixedBase + 0x88) return false;
    const uint32_t pair = fmt - kKvExtMixedBase;
    const auto decoded = kv_ext_kvarn_format_for_pair(pair >> 4, pair & 15);
    return static_cast<uint32_t>(decoded) == fmt;
}

STRATA_KV_HD constexpr uint32_t kv_ext_kvarn_k_bits(uint32_t fmt) {
    return kv_ext_kvarn_mixed(fmt) ? (fmt - kKvExtMixedBase) >> 4 : kv_ext_kvarn_bits(fmt);
}

STRATA_KV_HD constexpr uint32_t kv_ext_kvarn_v_bits(uint32_t fmt) {
    return kv_ext_kvarn_mixed(fmt) ? (fmt - kKvExtMixedBase) & 15 : kv_ext_kvarn_bits(fmt);
}

STRATA_KV_HD constexpr bool kv_ext_is_kvarn(uint32_t fmt) {
    return kv_ext_kvarn_k_bits(fmt) != 0;
}

// This predicate also gates CUDA template instantiation.
constexpr bool kv_ext_kvarn_pair_compiled(uint32_t k_bits, uint32_t v_bits) {
    if (kv_ext_kvarn_format_for_pair(k_bits, v_bits) == KvExtFormat::Fp16) return false;
#if defined(STRATA_KVARN_ALL_PAIRS)
    return true;
#elif defined(STRATA_KVARN_K_GE_V)
    return k_bits >= v_bits;
#else
    // Widths 7/8 share a tier, as do widths 5/6. K can be at most one tier above V.
    const auto tier = [](uint32_t bits) { return bits >= 7 ? 6u : bits >= 5 ? 5u : bits; };
    return k_bits >= v_bits && tier(k_bits) <= tier(v_bits) + 1;
#endif
}

STRATA_KV_HD constexpr uint32_t kv_ext_kvarn_record_bytes(uint32_t bits) {
    return bits >= 2 && bits <= 8 ? (kKvExtGroupTokens * kKvExtKvarnWidth / 8) * bits +
                                    sizeof(uint16_t) * (2 * kKvExtGroupTokens + kKvExtKvarnWidth) : 0;
}

enum KvExtBasis : uint32_t { KvExtRotateK = 1, KvExtRotateV = 2 };
enum class KvExtStatus : uint32_t { Ok, InvalidAppend, MissingExact, NonFinite, JournalTooSmall };

struct alignas(16) KvExtState {
    uint32_t committed_end, sealed_until, tail_valid_from, epoch;
    uint32_t pending_end, pending_sealed_until, status, reserved_zero;
};

struct alignas(16) KvExtDesc {
    void* k_records;
    void* v_records;
    uint16_t* k_ring;
    uint16_t* v_ring;
    KvExtState* state;
    const void* legacy_pools;
    uint32_t max_context, ring_mask, tail_tokens;
    uint32_t format, basis_flags, iterations, rewind_horizon;
    uint32_t abi_version, record_bytes, reserved_zero[3]; // K stride; V stride follows from format.
};

struct alignas(16) KvExtQuerySrc {
    const KvExtDesc* desc;
    const uint16_t* k_cur;
    const uint16_t* v_cur;
    const int32_t* step;
    const int32_t* pos_to_cur_row;
    uint32_t pos0, current_rows;
    const void* reserved_branch_records;  // ABI 3 reserved slot, must be null.
    uint32_t expected_epoch, reserved_zero;
};

static_assert(sizeof(void*) == 8);
static_assert(sizeof(KvExtState) == 32 && alignof(KvExtState) == 16 &&
              std::is_trivially_copyable_v<KvExtState>);
static_assert(offsetof(KvExtState, committed_end) == 0 && offsetof(KvExtState, sealed_until) == 4 &&
              offsetof(KvExtState, tail_valid_from) == 8 && offsetof(KvExtState, epoch) == 12 &&
              offsetof(KvExtState, pending_end) == 16 && offsetof(KvExtState, pending_sealed_until) == 20 &&
              offsetof(KvExtState, status) == 24 && offsetof(KvExtState, reserved_zero) == 28);
static_assert(sizeof(KvExtDesc) == 96 && alignof(KvExtDesc) == 16 &&
              std::is_trivially_copyable_v<KvExtDesc>);
static_assert(offsetof(KvExtDesc, k_records) == 0 && offsetof(KvExtDesc, v_records) == 8 &&
              offsetof(KvExtDesc, k_ring) == 16 && offsetof(KvExtDesc, v_ring) == 24 &&
              offsetof(KvExtDesc, state) == 32 && offsetof(KvExtDesc, legacy_pools) == 40 &&
              offsetof(KvExtDesc, max_context) == 48 && offsetof(KvExtDesc, ring_mask) == 52 &&
              offsetof(KvExtDesc, tail_tokens) == 56 && offsetof(KvExtDesc, format) == 60 &&
              offsetof(KvExtDesc, basis_flags) == 64 && offsetof(KvExtDesc, iterations) == 68 &&
              offsetof(KvExtDesc, rewind_horizon) == 72 && offsetof(KvExtDesc, abi_version) == 76 &&
              offsetof(KvExtDesc, record_bytes) == 80 && offsetof(KvExtDesc, reserved_zero) == 84);
static_assert(sizeof(KvExtQuerySrc) == 64 && alignof(KvExtQuerySrc) == 16 &&
              std::is_trivially_copyable_v<KvExtQuerySrc>);
static_assert(offsetof(KvExtQuerySrc, desc) == 0 && offsetof(KvExtQuerySrc, k_cur) == 8 &&
              offsetof(KvExtQuerySrc, v_cur) == 16 && offsetof(KvExtQuerySrc, step) == 24 &&
              offsetof(KvExtQuerySrc, pos_to_cur_row) == 32 && offsetof(KvExtQuerySrc, pos0) == 40 &&
              offsetof(KvExtQuerySrc, current_rows) == 44 && offsetof(KvExtQuerySrc, reserved_branch_records) == 48 &&
              offsetof(KvExtQuerySrc, expected_epoch) == 56 && offsetof(KvExtQuerySrc, reserved_zero) == 60);

STRATA_KV_HD constexpr uint32_t kv_ext_max(uint32_t a, uint32_t b) { return a > b ? a : b; }
STRATA_KV_HD constexpr uint32_t kv_ext_sub(uint32_t a, uint64_t b) {
    return a > b ? static_cast<uint32_t>(uint64_t{a} - b) : 0;
}

STRATA_KV_HD constexpr uint32_t kv_ext_sealed_until(uint32_t end, uint32_t tail, uint32_t group) {
    return group ? (kv_ext_sub(end, tail) / group) * group : 0;
}

// Tree nodes use distinct temporary cells pos0 + node and RoPE positions
// pos0 + depth. Keep all queries within one seal interval so classifying
// by either position sees exactly the same historical records. Recompute
// this bound after every acceptance, independently of the draft policy.
constexpr int kv_ext_tree_cap(int64_t pos0, int available, uint32_t tail) {
    if (pos0 < 0 || available < 1) return 0;
    const int64_t room = pos0 < tail ? int64_t{tail} - pos0 + kKvExtGroupTokens :
        kKvExtGroupTokens - (pos0 - tail) % kKvExtGroupTokens;
    return room < available ? static_cast<int>(room) : available;
}

STRATA_KV_HD constexpr uint32_t kv_ext_retained_lower_bound(uint32_t end, uint32_t tail,
                                                           uint32_t rewind, uint32_t group) {
    if (group) return kv_ext_sealed_until(kv_ext_sub(end, rewind), tail, group);
    if (!tail) return end;
    return kv_ext_sub(end, uint64_t{tail} + rewind);
}

// Serialized images only carry the logical range. When the owning context is
// known, bound the physical ring before rounding for mask-based addressing.
STRATA_KV_HD constexpr uint64_t kv_ext_ring_capacity(uint32_t tail, uint32_t rewind, uint32_t group,
                                                   uint64_t context = UINT64_MAX) {
    if (!tail && !group) return 0;
    const uint64_t rows = uint64_t{tail} + rewind + group;
    uint64_t capacity = 1;
    while (capacity < rows && capacity < context) capacity <<= 1;
    return capacity;
}

struct KvExtLayout {
    uint32_t groups;
    uint64_t k_group_bytes, v_group_bytes, k_plane_bytes, v_plane_bytes;
    // Exact byte counts include both K and V.
    uint64_t exact_row_bytes, ring_bytes, ring_capacity;
};

STRATA_KV_HD constexpr bool kv_ext_multiply(uint64_t a, uint64_t b, uint64_t& out) {
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

STRATA_KV_HD constexpr bool kv_ext_layout(uint32_t context, uint32_t tail, uint32_t rewind,
                                          uint32_t group, uint32_t heads, uint32_t dim, KvExtLayout& out,
                                          uint32_t k_bits, uint32_t v_bits) {
    const uint32_t k_stride = kv_ext_kvarn_record_bytes(k_bits), v_stride = kv_ext_kvarn_record_bytes(v_bits);
    if (!context || context > INT32_MAX || !heads || !dim ||
        (group && (group != kKvExtGroupTokens || dim % kKvExtKvarnWidth || !k_stride || !v_stride))) return false;
    KvExtLayout layout{};
    if (group) {
        layout.groups = kv_ext_sealed_until(context, tail, group) / group;
        const uint64_t records = uint64_t{heads} * (dim / kKvExtKvarnWidth);
        if (!kv_ext_multiply(records, k_stride, layout.k_group_bytes) ||
            !kv_ext_multiply(records, v_stride, layout.v_group_bytes) ||
            !kv_ext_multiply(layout.groups, layout.k_group_bytes, layout.k_plane_bytes) ||
            !kv_ext_multiply(layout.groups, layout.v_group_bytes, layout.v_plane_bytes) ||
            layout.k_plane_bytes > UINT64_MAX - layout.v_plane_bytes) return false;
    }
    layout.ring_capacity = kv_ext_ring_capacity(tail, rewind, group, context);
    if (layout.ring_capacity > (uint64_t{1} << 32) ||
        !kv_ext_multiply(uint64_t{heads} * dim, 4, layout.exact_row_bytes) ||
        !kv_ext_multiply(layout.ring_capacity, layout.exact_row_bytes, layout.ring_bytes)) return false;
    out = layout;
    return true;
}

STRATA_KV_HD constexpr bool kv_ext_layout(uint32_t context, uint32_t tail, uint32_t rewind,
                                          uint32_t group, uint32_t heads, uint32_t dim, KvExtLayout& out,
                                          uint32_t bits = 4) {
    return kv_ext_layout(context, tail, rewind, group, heads, dim, out, bits, bits);
}

STRATA_KV_HD constexpr uint32_t kv_ext_group_size(const KvExtDesc& desc) {
    return kv_ext_is_kvarn(desc.format) ? kKvExtGroupTokens : 0;
}

enum class KvExtSourceKind : uint32_t { Sealed, Ring, Current, LegacyBody, ErrorMissing };
struct KvExtSource {
    KvExtSourceKind kind;
    // Logical group for Sealed, logical position for LegacyBody, physical row otherwise.
    uint32_t index;
};

// The caller filters selected IDs and branch ancestry before classification. An optional
// position map is indexed by p - pos0 and contains -1 for a missing candidate.
template<int StaticGroup = -1>
STRATA_KV_HD constexpr KvExtSource kv_ext_classify(const KvExtDesc& desc, uint32_t q_pos, uint32_t p,
                                                   uint32_t pos0, uint32_t current_rows,
                                                   uint32_t tail_valid_from, uint32_t pending_sealed_until,
                                                   const int32_t* pos_to_cur_row = nullptr) {
    constexpr KvExtSource missing{KvExtSourceKind::ErrorMissing, 0};
    if (p > q_pos || q_pos >= desc.max_context) return missing;
    if (StaticGroup < 0 ? kv_ext_group_size(desc) != 0 : StaticGroup != 0) {
        if (p < kv_ext_sealed_until(q_pos, desc.tail_tokens, kKvExtGroupTokens)) {
            return p < pending_sealed_until
                ? KvExtSource{KvExtSourceKind::Sealed, p / kKvExtGroupTokens} : missing;
        }
    } else if (p < kv_ext_sub(q_pos + 1, desc.tail_tokens)) {
        return {KvExtSourceKind::LegacyBody, p};
    }
    if (p >= pos0) {
        const uint32_t offset = p - pos0;
        if (offset >= current_rows) return missing;
        const uint32_t row = pos_to_cur_row ? static_cast<uint32_t>(pos_to_cur_row[offset]) : offset;
        return row < current_rows ? KvExtSource{KvExtSourceKind::Current, row} : missing;
    }
    return p >= tail_valid_from && uint64_t{pos0} - p <= uint64_t{desc.ring_mask} + 1
        ? KvExtSource{KvExtSourceKind::Ring, p & desc.ring_mask} : missing;
}

struct KvExtPolicy {
    KvExtFormat format{};
    uint32_t max_context = 0;
    uint32_t tail_tokens = 0, rewind_horizon = 0, iterations = 0;
    uint32_t cuda_sm = 0;
    bool has_tail = false, has_rewind = false, has_iterations = false;
    bool streaming = false;
};

enum class KvExtPolicyError { None, Context, Tail, Format, Architecture, Streaming, Iterations, Ring };

STRATA_KV_HD constexpr KvExtPolicyError kv_ext_validate_policy(KvExtPolicy raw, KvExtPolicy& out) {
    const bool kvarn = kv_ext_is_kvarn(static_cast<uint32_t>(raw.format));
    if (!raw.max_context || raw.max_context > INT32_MAX) return KvExtPolicyError::Context;
    if (!raw.has_tail) raw.tail_tokens = kvarn ? 128 : 0;
    if (!raw.has_rewind) raw.rewind_horizon = kvarn || raw.tail_tokens ? 128 : 0;
    if (!raw.has_iterations) raw.iterations = kvarn ? 16 : 0;
    if (raw.tail_tokens > raw.max_context || raw.tail_tokens % 128) return KvExtPolicyError::Tail;
    if (!kvarn && static_cast<uint32_t>(raw.format) > static_cast<uint32_t>(KvExtFormat::SealKv))
        return KvExtPolicyError::Format;
    if (kvarn || raw.tail_tokens) {
        if (raw.format == KvExtFormat::Fp16 || raw.format == KvExtFormat::SealKv) return KvExtPolicyError::Format;
        if (raw.cuda_sm < 75) return KvExtPolicyError::Architecture;
        if (raw.streaming && !kvarn) return KvExtPolicyError::Streaming;
    }
    if ((kvarn && raw.iterations != 8 && raw.iterations != 16) || (!kvarn && raw.iterations))
        return KvExtPolicyError::Iterations;
    if (kv_ext_ring_capacity(raw.tail_tokens, raw.rewind_horizon, kvarn ? kKvExtGroupTokens : 0, raw.max_context) >
        (uint64_t{1} << 32)) return KvExtPolicyError::Ring;
    out = raw;
    return KvExtPolicyError::None;
}

// Immutable descriptor and pointer bindings must stay alive until stream work completes.
// An append covers [pos0, end); max_rows bounds device-driven work at graph capture.
struct KvExtAppend { uint32_t pos0, end, expected_epoch; };
struct KvExtCurrent { const uint16_t* k; const uint16_t* v; };
// q4_lite's speculative front stage can publish one narrow window
// before the last stage returns its verdict. Save only the exact rows
// overwritten by that commit and the rows needed to replay its prefix.
struct KvExtPipelineJournal {
    static constexpr uint32_t rows = 8;
    static constexpr uint32_t width = kKvExtKvHeads * kKvExtHeadDim;
    KvExtState prepared;
    uint16_t k[rows * width], v[rows * width], old_k[rows * width], old_v[rows * width];
    float dead[128];
    int32_t block;
};

struct KvExtPipelineLayer {
    const KvExtDesc* desc;
    uint16_t* k;
    uint16_t* v;
    float* dead;
    int32_t* block;
    int32_t* pages;
    int32_t* slots;
    uint32_t* affine_valid;
};

struct KvExtJournal { uint16_t* k; uint16_t* v; uint32_t capacity_rows; };

}  // namespace strata::kernels

#undef STRATA_KV_HD

// Keep layout, policy and source arithmetic usable in ordinary CPU-only translation units.
#if defined(STRATA_HAS_KV_EXT)
#include <cuda_runtime_api.h>

namespace strata::kernels {

// Bind contiguous source rows from the first device step. The epoch comes from
// the layer state on the current stream, including during graph replay.
cudaError_t kv_ext_bind_step(const KvExtDesc* desc, KvExtAppend* append, KvExtQuerySrc* source,
                             KvExtCurrent current, const int32_t* steps, uint32_t rows,
                             const int32_t* accepted_rows, uint32_t query_offset, cudaStream_t stream);
cudaError_t kv_ext_set_query_steps(KvExtQuerySrc* source, const int32_t* steps, cudaStream_t stream);
cudaError_t kv_ext_state_init(KvExtState* state, cudaStream_t stream);
cudaError_t kv_ext_state_reset(KvExtState* state, cudaStream_t stream);
cudaError_t kv_ext_stage_fp16_from_fp32(KvExtState* state, const float* k, const float* v,
                                       uint16_t* k_cur, uint16_t* v_cur, uint64_t elements, cudaStream_t stream);
// Prepare validates the append and exposes its pending bounds in stream order. The caller
// checks all layer statuses before publishing any layer and resets/recovers failed work.
cudaError_t kv_ext_prepare_host(const KvExtDesc* desc, KvExtAppend append, cudaStream_t stream);
cudaError_t kv_ext_prepare_dev(const KvExtDesc* desc, const KvExtAppend* append,
                              uint32_t max_rows, cudaStream_t stream);
// Prepare binds rows starting at steps[kStepPos], captures the state epoch,
// and exposes pending bounds without publishing them. steps holds rows entries
// of kStepCount integers. current.k/v each hold rows contiguous FP16 rows of
// kKvExtKvHeads * kKvExtHeadDim elements with 16-byte-aligned bases. The prefix
// [0, offset) is already staged. k/v start at the first unstaged row and each
// supply (rows - offset) FP32 rows. Attention steps start at offset. Call with
// offset < rows and keep all bindings live through stream completion.
// Prompt callers know the expected start. A graph replay instead takes it
// from the live step. Both must match the current committed frontier.
cudaError_t kv_ext_prepare_window(const KvExtDesc* desc, KvExtAppend* append, KvExtQuerySrc* source,
                                  KvExtCurrent current, const int32_t* steps, uint32_t rows, uint32_t offset,
                                  const float* k, const float* v, cudaStream_t stream, bool rotate = false,
                                  uint32_t expected_pos = UINT32_MAX);
// Commit uses the same steps and current buffers as prepare. accepted_rows,
// when present, points to a device count no greater than max_rows. Serialize
// prepare, attention and commit on the same layer epoch. A successful commit
// copies the accepted exact rows to the aligned ring and increments the epoch.
cudaError_t kv_ext_commit_window(const KvExtDesc* desc, KvExtCurrent current, const int32_t* steps,
                                 uint32_t max_rows, const int32_t* accepted_rows, cudaStream_t stream);
cudaError_t kv_ext_pipeline_checkpoint(KvExtPipelineLayer layer, KvExtPipelineJournal* journal,
                                       uint32_t pos, uint32_t rows, bool restore, cudaStream_t stream);
cudaError_t kv_ext_restore_slot_indexer(float* dead, float* pooled, int32_t* block,
                                        const float* dead_copy, const int32_t* block_copy, uint32_t width,
                                        const KvExtDesc* desc, cudaStream_t stream);
cudaError_t kv_ext_snapshot_indexer(float* tail_copy, const float* tail, uint32_t tail_count,
                                     float* dead_copy, const float* dead, uint32_t dead_count,
                                     int32_t* block_copy, const int32_t* block, cudaStream_t stream,
                                     const int32_t* one_step = nullptr);

struct KvExtStatusSources {
    static constexpr int capacity = 32;
    const KvExtState* state[capacity]{};
    int layer[capacity]{};
    int count = 0;
};
cudaError_t kv_ext_collect_status(KvExtStatusSources sources, int32_t* mapped_result, cudaStream_t stream);
// A stage's layers use disjoint storage but share the accepted prefix and step.
struct KvExtCommitLayers {
    const KvExtDesc* desc[KvExtStatusSources::capacity]{};
    KvExtCurrent current[KvExtStatusSources::capacity]{};
    int count = 0;
};
// An optional validated tree path selects the provisional rows to publish
// in chronological order. A zero accepted count cancels the whole window.
cudaError_t kv_ext_commit_layers(const KvExtCommitLayers& layers, const int32_t* steps,
                                 uint32_t max_rows, const int32_t* accepted_rows, cudaStream_t stream,
                                 const int32_t* tree_path = nullptr);
// ring_capacity is a launch bound only. The validated range on device remains
// authoritative and the copy loop strides across any remaining rows.
cudaError_t kv_ext_commit_exact_host(const KvExtDesc* desc, KvExtAppend append, KvExtCurrent current,
                                    uint32_t row_elements, cudaStream_t stream, uint64_t ring_capacity = UINT64_MAX);
cudaError_t kv_ext_commit_exact_dev(const KvExtDesc* desc, const KvExtAppend* append, KvExtCurrent current,
                                   uint32_t row_elements, uint32_t max_rows, cudaStream_t stream,
                                   uint64_t ring_capacity = UINT64_MAX);
cudaError_t kv_ext_publish_host(const KvExtDesc* desc, KvExtAppend append, cudaStream_t stream);
cudaError_t kv_ext_publish_dev(const KvExtDesc* desc, const KvExtAppend* append, cudaStream_t stream,
                               int32_t* mapped_status = nullptr);
// Save before committing; restore only a successfully saved journal for this same append
// and epoch, before publication. Restore ignores status so a failed transaction can undo.
cudaError_t kv_ext_journal_save(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal,
                               uint32_t row_elements, cudaStream_t stream);
cudaError_t kv_ext_journal_restore(const KvExtDesc* desc, KvExtAppend append, KvExtJournal journal,
                                  uint32_t row_elements, cudaStream_t stream);

}  // namespace strata::kernels
#endif
