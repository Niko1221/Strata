#pragma once
// Muse Q8_0 prompt rows. Keep the arithmetic in the same functions as
// single-row decode. The batch grid only assigns independent token offsets.
#include "muse_julietta.cuh"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::muse_glimmer {
namespace {
namespace q8_prompt {
constexpr int max_rows = 128;
constexpr int verify_rows = 8;
constexpr int hidden = 6656;
constexpr int width = 4992;
constexpr int experts = 4;

inline bool enabled(const char* key) {
    const char* value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
}

struct Admission {
    int rows = 1;
    bool verify = false;
};

// Called after weights, DMA slots, initial KV, first-row up and QSA
// projections have been charged. The weight planner separately protects
// the user's --reserve-mib for KV and workspace. Keep the same 64 MiB
// emergency floor as the existing <=8-row path, plus allocator slack.
inline Admission admit(int requested, bool verify, uint64_t free_bytes, uint64_t vocab,
                       uint64_t indexes, uint64_t q8_cols, uint64_t proposal_bytes) {
    constexpr uint64_t floor = uint64_t{66} << 20;
    // Upper bounds also cover the smaller Q8 staging fixture (N=256, FF=128).
    constexpr uint64_t q = 32 * 128, kv = 2 * 128;
    // x, h, attention output, down result, q/z/o, K/V, fg (batched up),
    // fu, expert gates, Q8_1 activation blocks and rotary phases.
    const uint64_t per_row = sizeof(float) * (4 * hidden + 3 * q + 2 * kv +
        (2 * experts + 1) * width + q8_cols / 32 * 9 + 128) + experts * sizeof(int);
    const uint64_t fixed = floor + proposal_bytes + sizeof(float) *
        (experts + 2 * hidden + indexes * 513 * 129 + vocab);
    if (free_bytes < fixed) return {};
    const auto room = free_bytes - fixed;
    const auto limit = requested > max_rows ? max_rows : requested;
    for (int rows = limit; rows >= 2; --rows) {
        if (rows > 8 && (rows & (rows - 1))) continue;
        const uint64_t workspace = uint64_t(rows) * per_row;
        if (room < workspace) continue;
        const uint64_t snapshots = sizeof(float) * ((verify_rows - 1) * vocab + indexes * verify_rows * 128);
        return {rows, verify && rows >= verify_rows && room - workspace >= snapshots};
    }
    return {};
}

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
__global__ void rank_rows(const float* hidden_rows, const float* router, int* orders, bool mix) {
    const int token = int(blockIdx.x);
    jt_q8_rank_one(hidden_rows + token * hidden, router, orders + token * experts, mix);
}

// Grid (hidden, tokens), four warps in each block. Each 4992-wide expert
// contains exactly 156 Q8 blocks, including the short final 256-value tile.
// Only the activations, rank and result acquire a token dimension. Every
// token shares the same raw Q8_0 weight matrix in the current DMA slot.
__global__ void down_rows(const uint16_t* weights, const uint32_t* x, const int* orders, float* out,
                          int blocks, int n) {
    const int token = int(blockIdx.y);
    jt_q8_down_one(weights, x + token * experts * blocks * 9,
                   orders ? orders + token * experts : nullptr, out + token * n,
                   blocks, n);
}
#endif
}  // namespace q8_prompt
}  // namespace
}  // namespace strata::muse_glimmer
