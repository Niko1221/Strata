#pragma once

#include "strata/kernels/kv_ext.hpp"

namespace strata::kernels {

// Backing records remain in their canonical order. Only packed codes move
// through CLOCK at four tokens per page. Affine data is shared by all 32
// pages of a logical group and is fetched once, on its first page fault.
struct alignas(16) KvarnAffine {
    uint16_t scale[kKvExtKvarnWidth], zp[kKvExtKvarnWidth], other[kKvExtGroupTokens];
};
static_assert(sizeof(KvarnAffine) == 768);

// Scratch covers only groups sealed by the current prompt append. Never
// publish their pages in the persistent cache before the append commits.
struct KvarnStage {
    void* k = nullptr;
    void* v = nullptr;
    uint32_t first = 0, groups = 0;
    // Temporary pages for the union of many queries. Released immediately
    // after a prompt attention call. Neither retained nor visible to decode.
    uint8_t* codes = nullptr;
    int32_t* ids = nullptr;
    int32_t* count = nullptr;
    int32_t capacity = 0;
    uint64_t* mapped_writeback = nullptr;  // logical bytes written by mapped seal kernels
};

struct KvarnTraffic {
    uint64_t affine = 0, direct = 0, provisional = 0, writeback = 0;
};

struct KvarnCache {
    int32_t* pages = nullptr;
    uint8_t* codes = nullptr;        // [slot][K then V][head/slice][4 tokens]
    KvarnAffine* affine = nullptr;   // [logical group][K then V][head/slice]
    uint32_t* valid = nullptr;
    KvarnTraffic* traffic = nullptr;
    KvarnStage stage{};
};

#if defined(__CUDACC__)
#define STRATA_STREAM_HD __host__ __device__
#else
#define STRATA_STREAM_HD
#endif

STRATA_STREAM_HD inline constexpr uint32_t kvarn_v_record_bytes(const KvExtDesc& d) {
    return kv_ext_kvarn_record_bytes(kv_ext_kvarn_v_bits(d.format));
}

STRATA_STREAM_HD inline constexpr uint32_t kvarn_slice_bytes(uint32_t record) {
    return (record - sizeof(KvarnAffine)) / (kKvExtGroupTokens / kKvExtPageCells);
}

STRATA_STREAM_HD inline constexpr uint64_t kvarn_page_bytes(uint32_t k_record, uint32_t v_record) {
    return kKvExtRecordsPerGroup * (kvarn_slice_bytes(k_record) + kvarn_slice_bytes(v_record));
}

STRATA_STREAM_HD inline constexpr uint64_t kvarn_page_bytes(const KvExtDesc& d) {
    return kvarn_page_bytes(d.record_bytes, kvarn_v_record_bytes(d));
}

// The affine index is also the combined K-then-V slice index within a page.
STRATA_STREAM_HD inline constexpr uint64_t kvarn_code_offset(const KvExtDesc& d, uint64_t slot,
                                                            uint32_t slice) {
    constexpr uint32_t records = kKvExtRecordsPerGroup;
    const uint32_t k = kvarn_slice_bytes(d.record_bytes), v = kvarn_slice_bytes(kvarn_v_record_bytes(d));
    return slot * records * (k + v) + (slice < records ? slice * k : records * k + (slice - records) * v);
}

#undef STRATA_STREAM_HD

inline constexpr uint64_t kvarn_page_bytes(uint32_t record) {
    return kvarn_page_bytes(record, record);
}

// A chunk of T rows crosses at most ceil(T / 128) seal boundaries,
// including a chunk starting at the last token before the next seal.
inline constexpr uint64_t kvarn_stage_bytes(uint64_t rows, uint64_t k_group, uint64_t v_group) {
    return ((rows + kKvExtGroupTokens - 1) / kKvExtGroupTokens) * (k_group + v_group);
}

inline constexpr uint64_t kvarn_stage_bytes(uint64_t rows, uint64_t group) {
    return kvarn_stage_bytes(rows, group, group);
}

// A 32K-cell tile bounds transient duplicate suppression independently
// of both the requested resident window and maximum context.
inline constexpr int kKvarnPromptPages = 8192;
inline constexpr uint64_t kvarn_prompt_bytes(uint64_t rows, uint32_t k_record, uint32_t v_record) {
    return kvarn_stage_bytes(rows, kKvExtRecordsPerGroup * k_record, kKvExtRecordsPerGroup * v_record) +
           kKvarnPromptPages * (kvarn_page_bytes(k_record, v_record) + sizeof(int32_t)) + 16;
}

inline constexpr uint64_t kvarn_prompt_bytes(uint64_t rows, uint32_t record) {
    return kvarn_prompt_bytes(rows, record, record);
}

inline constexpr uint64_t kvarn_cache_bytes(uint32_t groups, uint64_t pages, uint32_t k_record, uint32_t v_record) {
    return pages * kvarn_page_bytes(k_record, v_record) +
           uint64_t{groups} * (2 * kKvExtRecordsPerGroup * sizeof(KvarnAffine) + sizeof(uint32_t)) +
           sizeof(KvarnTraffic);
}

#if defined(STRATA_HAS_KV_EXT)
struct KvStreamMap;
void kvarn_release_stage(const KvStreamMap& map, KvarnStage stage, void* stream);
void kvarn_resolve(const KvStreamMap& map, const KvarnCache& cache, const KvExtDesc* desc,
                   const int32_t* ids, const int32_t* steps, int rows, int cap, void* stream);
#endif

} // namespace strata::kernels
