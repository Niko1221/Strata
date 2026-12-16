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

inline constexpr uint64_t kvarn_page_bytes(uint32_t record_bytes) {
    return 2 * kKvExtRecordsPerGroup * (record_bytes - sizeof(KvarnAffine)) /
           (kKvExtGroupTokens / kKvExtPageCells);
}

// A chunk of T rows crosses at most ceil(T / 128) seal boundaries,
// including a chunk starting at the last token before the next seal.
inline constexpr uint64_t kvarn_stage_bytes(uint64_t rows, uint64_t group_plane_bytes) {
    return ((rows + kKvExtGroupTokens - 1) / kKvExtGroupTokens) * 2 * group_plane_bytes;
}

// A 32K-cell tile bounds transient duplicate suppression independently
// of both the requested resident window and maximum context.
inline constexpr int kKvarnPromptPages = 8192;
inline constexpr uint64_t kvarn_prompt_bytes(uint64_t rows, uint32_t record_bytes) {
    return kvarn_stage_bytes(rows, kKvExtRecordsPerGroup * record_bytes) +
           kKvarnPromptPages * (kvarn_page_bytes(record_bytes) + sizeof(int32_t)) + 16;
}

inline constexpr uint64_t kvarn_cache_bytes(uint32_t groups, uint64_t pages, uint32_t record_bytes) {
    return pages * kvarn_page_bytes(record_bytes) +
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
