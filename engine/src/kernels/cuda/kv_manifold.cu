// src/kernels/cuda/kv_manifold.cu - see include/strata/kernels/kv_manifold.hpp.
// ManifoldKV (2/3/4/5-bit) Lloyd-Max KV storage with asymmetric Key/Value scaling and optional exact 4-token FP16 sinks.
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_manifold: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float mf_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int BITS>
__device__ __forceinline__ uint8_t mf_quant_scalar(float z) {
    if constexpr (BITS == 2) return manifold_quant_2b(z);
    else if constexpr (BITS == 3) return manifold_quant_3b(z);
    else if constexpr (BITS == 4) return manifold_quant_4b(z);
    else return manifold_quant_5b(z);
}

template <int BITS>
__device__ __forceinline__ float mf_cb_scalar(uint8_t q) {
    if constexpr (BITS == 2) return manifold_cb2(q);
    else if constexpr (BITS == 3) return manifold_cb3(q);
    else if constexpr (BITS == 4) return manifold_cb4(q);
    else return manifold_cb5(q);
}

// This lane's 8 source values of a row: a plain float row, or (the block flush's re-encode) the FP16 ring.
__device__ __forceinline__ void mf_load8(const float* row_src, int lane, bool src_f16, float* x8) {
    if (src_f16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(row_src) + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) x8[k] = f32_from_f16(s16[k]);
    } else {
        const float* base = row_src + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) x8[k] = base[k];
    }
}

// One staging-ring row (8 values of this lane) and, for the K plane, the slot's position tag.
__device__ __forceinline__ void mf_tail_store(uint16_t* tail, int32_t* tag, long long pos, int h, int kv_heads,
                                             int head_dim, int lane, const float* x8, bool is_k) {
    if (tail == nullptr) return;
    const int slot = (int) (pos % kManifoldTailSlots);
    uint16_t* dst = tail + ((size_t) slot * kv_heads + h) * head_dim + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = f16_from_f32(x8[k]);
    if (is_k && h == 0 && lane == 0 && tag != nullptr) tag[slot] = (int32_t) pos;
}

// S4D-2b++ warp encoder (cosine-optimal 5-gain + 2-polish radial search, optional block-DC + gate) into
// `block_manifold_2b` (68 B/head, 0 extra wire bytes).
__device__ __forceinline__ void manifold_store_s4d2b_pp_warp(uint8_t* pool, long long row, const float* x8,
                                                             bool is_value, const uint16_t* mean, int lane) {
    float x[8];
    float local_yy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = x8[k];
        local_yy += x[k] * x[k];
    }
    bool gate = false;
    if (mean != nullptr) {
        const uint16_t* mbase = mean + lane * 8;
        float local_xmu = 0.0f;
        float local_mumu = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float m = f32_from_f16(mbase[k]);
            local_xmu += x[k] * m;
            local_mumu += m * m;
        }
        gate = 2.0f * mf_warp_sum(local_xmu) > mf_warp_sum(local_mumu);
        if (gate) {
            local_yy = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                x[k] -= f32_from_f16(mbase[k]);
                local_yy += x[k] * x[k];
            }
        }
    }
    block_manifold_2b* blk = reinterpret_cast<block_manifold_2b*>(pool + row * (long long) sizeof(block_manifold_2b));
    const float yy = mf_warp_sum(local_yy);
    if (!(yy > 1e-12f) || !isfinite(yy)) {
        if (lane == 0) {
            blk->d = manifold_pack_scale(0.0f, gate);
            blk->pad = 0;
        }
        blk->qs[lane * 2 + 0] = 0;
        blk->qs[lane * 2 + 1] = 0;
        return;
    }
    const float sigma = sqrtf(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = 1.0f / sigma;
    float z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = x[k] * inv_sigma;

    constexpr float kInvGains[5] = {1.0f / 0.85f, 1.0f / 0.93f, 1.0f, 1.0f / 1.08f, 1.0f / 1.18f};
    uint8_t best_b0 = 0, best_b1 = 0;
    float best_score = -1.0f;
    float best_cz = 0.0f, best_cc = 0.0f;
    for (int it = 0; it < 7; ++it) {
        float inv_lam = 1.0f;
        if (it < 5) {
            inv_lam = kInvGains[it];
        } else {
            const float lam_opt = best_cc > 1e-12f ? fminf(4.0f, fmaxf(0.25f, best_cz / best_cc)) : 1.0f;
            inv_lam = 1.0f / lam_opt;
        }
        float c0[4], c1[4];
        const uint8_t b0 = manifold_s4d_encode4(z[0] * inv_lam, z[1] * inv_lam, z[2] * inv_lam, z[3] * inv_lam, c0);
        const uint8_t b1 = manifold_s4d_encode4(z[4] * inv_lam, z[5] * inv_lam, z[6] * inv_lam, z[7] * inv_lam, c1);
        float local_cz = 0.0f, local_cc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            local_cz += c0[j] * z[j] + c1[j] * z[4 + j];
            local_cc += c0[j] * c0[j] + c1[j] * c1[j];
        }
        const float cz = mf_warp_sum(local_cz);
        const float cc = mf_warp_sum(local_cc);
        const float score = (cz > 0.0f && cc > 1e-12f) ? ((cz * cz) / cc) : 0.0f;
        if (score > best_score) {
            best_score = score;
            best_cz = cz;
            best_cc = cc;
            best_b0 = b0;
            best_b1 = b1;
        }
    }
    const float cy = best_cz * sigma;
    const float s = manifold_optimal_scale(yy, cy, best_cc, sigma, is_value);
    const uint16_t d_bits = manifold_pack_scale(s, mean != nullptr && gate);
    if (lane == 0) {
        blk->d = d_bits;
        blk->pad = 0;
    }
    blk->qs[lane * 2 + 0] = best_b0;
    blk->qs[lane * 2 + 1] = best_b1;
}

// One warp (32 lanes) quantizes one 256-dim rotated head row: lane t owns consecutive elements [t*8 .. t*8+7].
// Packs 2/3/4/5-bit codes (2/3/4/5 bytes/lane) directly with zero cross-lane packing shuffles.
// When `mean` is non-null it is the FP16 block-DC mean of this row: gate g = 2<x,mu> > <mu,mu> (strict,
// warp-reduced dot), residual y = x - g*mu is encoded, and the gate rides in bit 15 of `d`.
template <int BITS>
__device__ __forceinline__ void manifold_store_warp(uint8_t* pool, long long row, const float* x8, bool is_value,
                                                    const uint16_t* mean, int lane) {
    if constexpr (BITS == kManifoldMode4bS4d2b) {
        if (is_value) {
            manifold_store_s4d2b_pp_warp(pool, row, x8, true, mean, lane);
        } else {
            manifold_store_warp<4>(pool, row, x8, false, mean, lane);
        }
        return;
    }
    float x[8];
    float local_yy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = x8[k];
        local_yy += x[k] * x[k];
    }
    bool gate = false;
    if (mean != nullptr) {
        const uint16_t* mbase = mean + lane * 8;
        float local_xmu = 0.0f;
        float local_mumu = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float m = f32_from_f16(mbase[k]);
            local_xmu += x[k] * m;
            local_mumu += m * m;
        }
        gate = 2.0f * mf_warp_sum(local_xmu) > mf_warp_sum(local_mumu);
        if (gate) {
            local_yy = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                x[k] -= f32_from_f16(mbase[k]);
                local_yy += x[k] * x[k];
            }
        }
    }
    const float yy = mf_warp_sum(local_yy);
    const float sigma = sqrtf(yy * (1.0f / (float) kManifoldDim));
    const float inv_sigma = sigma > 0.0f ? (1.0f / sigma) : 0.0f;

    float local_cy = 0.0f;
    float local_cc = 0.0f;
    uint8_t qs[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint8_t q = mf_quant_scalar<BITS>(x[k] * inv_sigma);
        const float c = mf_cb_scalar<BITS>(q);
        qs[k] = q;
        local_cy += c * x[k];
        local_cc += c * c;
    }
    const float cy = mf_warp_sum(local_cy);
    const float cc = mf_warp_sum(local_cc);
    float s = manifold_optimal_scale(yy, cy, cc, sigma, is_value);
    uint16_t d_bits;
    if (mean != nullptr) {
        if (s < 0.0f) {   // codebook is symmetric: fold the sign into mirrored codes
#pragma unroll
            for (int k = 0; k < 8; ++k) qs[k] = manifold_mirror_code(BITS, qs[k]);
            s = -s;
        }
        d_bits = manifold_pack_scale(s, gate);
    } else {
        d_bits = f16_from_f32(s);
    }

    if constexpr (BITS == 2) {
        block_manifold_2b* blk = reinterpret_cast<block_manifold_2b*>(pool + row * (long long) sizeof(block_manifold_2b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        blk->qs[lane * 2 + 0] = (uint8_t) (qs[0] | (qs[1] << 2) | (qs[2] << 4) | (qs[3] << 6));
        blk->qs[lane * 2 + 1] = (uint8_t) (qs[4] | (qs[5] << 2) | (qs[6] << 4) | (qs[7] << 6));
    } else if constexpr (BITS == 3) {
        block_manifold_3b* blk = reinterpret_cast<block_manifold_3b*>(pool + row * (long long) sizeof(block_manifold_3b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        const uint32_t u = (uint32_t) qs[0] | ((uint32_t) qs[1] << 3) | ((uint32_t) qs[2] << 6) |
                           ((uint32_t) qs[3] << 9) | ((uint32_t) qs[4] << 12) | ((uint32_t) qs[5] << 15) |
                           ((uint32_t) qs[6] << 18) | ((uint32_t) qs[7] << 21);
        blk->qs[lane * 3 + 0] = (uint8_t) (u & 0xFFu);
        blk->qs[lane * 3 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk->qs[lane * 3 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
    } else if constexpr (BITS == 4) {
        block_manifold_4b* blk = reinterpret_cast<block_manifold_4b*>(pool + row * (long long) sizeof(block_manifold_4b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        blk->qs[lane * 4 + 0] = (uint8_t) (qs[0] | (qs[1] << 4));
        blk->qs[lane * 4 + 1] = (uint8_t) (qs[2] | (qs[3] << 4));
        blk->qs[lane * 4 + 2] = (uint8_t) (qs[4] | (qs[5] << 4));
        blk->qs[lane * 4 + 3] = (uint8_t) (qs[6] | (qs[7] << 4));
    } else {
        block_manifold_5b* blk = reinterpret_cast<block_manifold_5b*>(pool + row * (long long) sizeof(block_manifold_5b));
        if (lane == 0) {
            blk->d = d_bits;
            blk->pad = 0;
        }
        const uint64_t u = (uint64_t) qs[0] | ((uint64_t) qs[1] << 5) | ((uint64_t) qs[2] << 10) |
                           ((uint64_t) qs[3] << 15) | ((uint64_t) qs[4] << 20) | ((uint64_t) qs[5] << 25) |
                           ((uint64_t) qs[6] << 30) | ((uint64_t) qs[7] << 35);
        blk->qs[lane * 5 + 0] = (uint8_t) (u & 0xFFu);
        blk->qs[lane * 5 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
        blk->qs[lane * 5 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
        blk->qs[lane * 5 + 3] = (uint8_t) ((u >> 24) & 0xFFu);
        blk->qs[lane * 5 + 4] = (uint8_t) ((u >> 32) & 0xFFu);
    }
}

__device__ __forceinline__ void manifold_store_sink_warp(uint16_t* sink_buf, uint32_t* sink_mask, long long pos, int h,
                                                         int kv_heads, int head_dim, int lane, const float* x8,
                                                         bool is_v) {
    if (pos < 0 || pos >= kManifoldNumSinks || sink_buf == nullptr) return;
    uint16_t* dst = sink_buf + ((pos * kv_heads + h) * head_dim) + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = f16_from_f32(x8[k]);
    if (!is_v && h == 0 && lane == 0 && sink_mask != nullptr) {
        atomicOr(sink_mask, 1u << (unsigned) pos);
    }
}

// One block (32 threads = 1 warp) = one KV head of K (plane 0) or V (plane 1) for token step_idx.
template <int BITS>
__global__ void kv_append_manifold_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                          int step_stride, const float* __restrict__ kcur,
                                          const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size,
                                          KvHostPools host, uint16_t* __restrict__ mf_sink_k,
                                          uint16_t* __restrict__ mf_sink_v, uint32_t* __restrict__ mf_sink_mask,
                                          uint16_t* __restrict__ mf_mean_k, uint16_t* __restrict__ mf_mean_v,
                                          uint16_t* __restrict__ mf_tail_k, uint16_t* __restrict__ mf_tail_v,
                                          int32_t* __restrict__ mf_tail_tag) {
    const int step_idx = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* row_src = (is_v ? vcur : kcur) + step_off + (long long) h * head_dim;
    const uint16_t* mean = is_v ? mf_mean_v : mf_mean_k;
    if (mean != nullptr) mean += ((pos / kManifoldBlock) * kv_heads + h) * head_dim;

    float x8[8];
    mf_load8(row_src, lane, false, x8);
    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, x8, is_v);
    mf_tail_store(is_v ? mf_tail_v : mf_tail_k, mf_tail_tag, pos, h, kv_heads, head_dim, lane, x8, !is_v);

    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, x8, is_v, mean, lane);
    }
    if (host.k_q4 != nullptr) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, hrow, x8, is_v, mean, lane);
    }
}

// Prompt path: grid (T, kv_heads, 2), plane 0 = K, plane 1 = V; also mirrors to host/stage pools when provided.
// `src_f16`: K/V are FP16 rows (the block flush re-encodes the staging ring); `tag_guard`: a row whose ring tag is
// not its position is skipped (the ring was overwritten, the mean is zero, and the pool keeps its plain encoding).
template <int BITS>
__global__ void kv_append_manifold_batch_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                                const int32_t* __restrict__ table, int64_t pos0,
                                                const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                                int head_dim, int page_size, KvHostPools host, KvHostPools stage,
                                                uint16_t* __restrict__ mf_sink_k, uint16_t* __restrict__ mf_sink_v,
                                                uint32_t* __restrict__ mf_sink_mask, uint16_t* __restrict__ mf_mean_k,
                                                uint16_t* __restrict__ mf_mean_v, uint16_t* __restrict__ mf_tail_k,
                                                uint16_t* __restrict__ mf_tail_v, int32_t* __restrict__ mf_tail_tag,
                                                int src_f16, int tag_guard) {
    const long long t = (long long) blockIdx.x;
    const long long pos = pos0 + t;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0;
    const int lane = (int) threadIdx.x;
    const int slot = (int) (pos % kManifoldTailSlots);
    if (tag_guard && mf_tail_tag != nullptr && __ldg(mf_tail_tag + slot) != (int32_t) pos) return;
    const long long row_off = t * ((long long) kv_heads * head_dim) + (long long) h * head_dim;
    const float* row_src = src_f16 != 0
                               ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(is_v ? V : K) + row_off)
                               : (is_v ? V : K) + row_off;
    const uint16_t* mean = is_v ? mf_mean_v : mf_mean_k;
    if (mean != nullptr) mean += ((pos / kManifoldBlock) * kv_heads + h) * head_dim;

    float x8[8];
    mf_load8(row_src, lane, src_f16 != 0, x8);
    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, x8, is_v);
    mf_tail_store(is_v ? mf_tail_v : mf_tail_k, mf_tail_tag, pos, h, kv_heads, head_dim, lane, x8, !is_v);

    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, x8, is_v, mean, lane);
    }
    if (host.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, row_id, x8, is_v, mean, lane);
    if (stage.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? stage.v_q4 : stage.k_q4, row_id, x8, is_v, mean, lane);
}

// The FP16 block-DC mean of one committed block from the staging ring: one warp per (block, kv head, plane).
// A mismatched tag means the ring no longer holds the block: the mean is written all-zero, which disables the gate.
// `rows` is how many of the block's rows are committed (64 for a complete block, fewer for a park's partial flush).
__global__ void mf_mean_kernel(const uint16_t* __restrict__ tail_k, const uint16_t* __restrict__ tail_v,
                               const int32_t* __restrict__ tag, uint8_t* __restrict__ valid,
                               uint16_t* __restrict__ mean_k, uint16_t* __restrict__ mean_v, int64_t block,
                               int kv_heads, int head_dim, int rows) {
    const int h = (int) blockIdx.x;
    const bool is_v = blockIdx.y != 0;
    const int lane = (int) threadIdx.x;
    const uint16_t* tail = is_v ? tail_v : tail_k;
    uint16_t* mean = is_v ? mean_v : mean_k;
    if (tail == nullptr || mean == nullptr) return;
    if (valid != nullptr && __ldg(valid + block) != 0) return;   // a final mean is never overwritten by a stale ring
    const int64_t p0 = block * kManifoldBlock;
    // The exact sinks are not part of block 0's statistics (paper 3.2): average positions 4..63 only.
    const int r0 = block == 0 ? kManifoldNumSinks : 0;
    const int n = rows - r0;
    if (n <= 0) return;
    const int slot0 = (int) (p0 % kManifoldTailSlots);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool ok = true;
    for (int r = r0; r < rows; ++r) {
        const int64_t p = p0 + r;
        const int slot = (slot0 + r) % kManifoldTailSlots;
        if (tag != nullptr && __ldg(tag + slot) != (int32_t) p) ok = false;
        const uint16_t* src = tail + ((size_t) slot * kv_heads + h) * head_dim + lane * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += f32_from_f16(src[k]);
    }
    uint16_t* dst = mean + ((size_t) block * kv_heads + h) * head_dim + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k)
        dst[k] = ok ? f16_from_f32(acc[k] / (float) n) : (uint16_t) 0;
    if (valid != nullptr && !is_v && h == 0 && lane == 0) valid[block] = 1;
}

// THE DEVICE-DRIVEN BLOCK FLUSH.  The eager path above decides on the HOST which blocks to flush; a CUDA graph
// bakes those launches in, so a replayed verify/decode graph would never flush a new block.  This kernel reads
// the commit position from the step buffer instead, so the same captured launch flushes the block that
// completed at the replay's position.  Grid (K newest complete blocks, kv head, 2 planes), 256 threads.
//
// The ring holds two blocks, so K = 2 is every block that can still be recovered; older ones stay invalid.
constexpr int kMfFlushCandidates = 2;

// `step` is row 0 of the append's step rows: commit = step[kStepPos] + commit_bias (0 for a verify window,
// whose row 0 sits at the committed length; +1 for a decode row, which is the last committed token).
// `valid` is the device truth and is only published by mf_publish_kernel below, so no CTA of this launch can
// mistake a sibling's flag for a finished block: valid[b] means every (head, plane) mean of b is final.
template <int BITS>
__global__ void mf_flush_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                               const int32_t* __restrict__ table, const int32_t* __restrict__ step, int commit_bias,
                               const uint8_t* __restrict__ valid, uint16_t* __restrict__ mean_k,
                               uint16_t* __restrict__ mean_v, const uint16_t* __restrict__ tail_k,
                               const uint16_t* __restrict__ tail_v, const int32_t* __restrict__ tag, int kv_heads,
                               int head_dim, int page_size, KvHostPools host) {
    const int64_t commit = (int64_t) __ldg(step + kStepPos) + commit_bias;
    const int64_t b = commit / kManifoldBlock - 1 - (int64_t) blockIdx.x;
    // n_kv is pos+1 for both biases and is never below the commit position: it bounds b by max_cells.
    const int64_t n_kv = (int64_t) __ldg(step + kStepNKv);
    if (b < 0 || (b + 1) * kManifoldBlock > n_kv) return;
    if (__ldg(valid + b) != 0) return;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0;
    const uint16_t* tail = is_v ? tail_v : tail_k;
    uint16_t* mean = is_v ? mean_v : mean_k;
    const int64_t p0 = b * kManifoldBlock;
    const int slot0 = (int) (p0 % kManifoldTailSlots);
    const int r0 = b == 0 ? kManifoldNumSinks : 0;   // the sinks are not part of block 0's statistics
    // All-or-nothing: a block with any averaged row gone from the ring is not flushed (no mean, no valid).
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        int ok = 1;
        for (int r = r0; r < kManifoldBlock && ok != 0; ++r) {
            const int slot = (slot0 + r) % kManifoldTailSlots;
            ok = __ldg(tag + slot) == (int32_t) (p0 + r);
        }
        s_ok = ok;
    }
    __syncthreads();
    if (s_ok == 0) return;
    // One thread per dimension: 8 warps cover the 256 dims, each summing its own dim over the block's rows.
    const int dim = (int) threadIdx.x;
    float acc = 0.0f;
    for (int r = r0; r < kManifoldBlock; ++r) {
        const int slot = (slot0 + r) % kManifoldTailSlots;
        acc += f32_from_f16(tail[((size_t) slot * kv_heads + h) * head_dim + dim]);
    }
    // Shared staging: the re-encode reads the mean through here after the barrier, never a stale global load.
    __shared__ uint16_t s_mean[kManifoldDim];
    const uint16_t mu = f16_from_f32(acc / (float) (kManifoldBlock - r0));
    s_mean[dim] = mu;
    mean[((size_t) b * kv_heads + h) * head_dim + dim] = mu;
    __syncthreads();
    // 8 warps x 8 rows: the same Lloyd-Max + gate + mirror store the row append uses, on the FP16 ring rows.
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    uint8_t* pool = is_v ? v_mf : k_mf;
    for (int j = 0; j < 8; ++j) {
        const int r = warp * 8 + j;
        const int64_t pos = p0 + r;
        const int slot = (slot0 + r) % kManifoldTailSlots;
        const uint16_t* row_src = tail + ((size_t) slot * kv_heads + h) * head_dim;
        float x8[8];
        mf_load8(reinterpret_cast<const float*>(row_src), lane, true, x8);
        const long long page = (long long) table[pos / page_size];
        const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        if (page >= 0) {
            const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
            manifold_store_warp<BITS>(pool, row, x8, is_v, s_mean, lane);
        }
        if (host.k_q4 != nullptr)
            manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, row_id, x8, is_v, s_mean, lane);
    }
}

// Publishes valid[b] for the candidate blocks mf_flush_kernel just finished, AFTER it: the flag means every
// (head, plane) mean of b is final, which a CTA inside the flush kernel cannot know (its siblings may not have
// run yet).  Same commit rule and the same all-or-nothing tag check; 64 threads, one ring row each.
__global__ void mf_publish_kernel(const int32_t* __restrict__ step, int commit_bias, uint8_t* __restrict__ valid,
                                 const int32_t* __restrict__ tag) {
    const int64_t commit = (int64_t) __ldg(step + kStepPos) + commit_bias;
    const int64_t b = commit / kManifoldBlock - 1 - (int64_t) blockIdx.x;
    const int64_t n_kv = (int64_t) __ldg(step + kStepNKv);
    if (b < 0 || (b + 1) * kManifoldBlock > n_kv) return;
    if (__ldg(valid + b) != 0) return;
    const int64_t p0 = b * kManifoldBlock;
    const int slot0 = (int) (p0 % kManifoldTailSlots);
    const int r = (int) threadIdx.x;
    const int r0 = b == 0 ? kManifoldNumSinks : 0;
    const bool ok = r < r0 || __ldg(tag + (slot0 + r) % kManifoldTailSlots) == (int32_t) (p0 + r);
    if (!__syncthreads_and((int) ok)) return;
    if (threadIdx.x == 0) valid[b] = 1;
}

// Gather step[kStepWidth] cells into FP16 scratch (non-fused attention / debug dump paths).
// One block (256 threads) = one (selected_id, kv_head) pair; thread t dequantizes dim t for K and V.
// When a mean pointer is non-null the packed scale's sign bit is the DC gate and the mean is added back for the
// blocks below mf_flushed (a block past it keeps its plain scale: a stale mean is never added).
__device__ __forceinline__ float mf_dequant(uint16_t d_bits, float c, const uint16_t* mean, int i, bool mean_ok) {
    if (mean == nullptr) return c * f32_from_f16(d_bits);
    const float d = f32_from_f16(manifold_unpack_scale_bits(d_bits));
    if (!manifold_unpack_gate(d_bits) || !mean_ok) return d * c;
    return d * c + f32_from_f16(mean[i]);
}

// One 5-bit code from a 5-byte packed group, 32-bit only (mirrors qsa_decode_attn.cu mf5_code).
__device__ __forceinline__ uint8_t mf5_code(const uint8_t* qs5, int m) {
    if (m == 7) return (uint8_t) ((qs5[4] >> 3) & 0x1Fu);   // byte 4 alone; byte 5 would leave the group
    const int bit = m * 5;
    const uint32_t w = (uint32_t) qs5[bit >> 3] | ((uint32_t) qs5[(bit >> 3) + 1] << 8);
    return (uint8_t) ((w >> (bit & 7)) & 0x1Fu);
}

template <int BITS>
__global__ void kv_gather_manifold_kernel(const uint8_t* __restrict__ k_mf, const uint8_t* __restrict__ v_mf,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                          const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                          uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch,
                                          const uint16_t* __restrict__ mf_mean_k,
                                          const uint16_t* __restrict__ mf_mean_v,
                                          const uint8_t* __restrict__ mf_valid) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long row_idx = (long long) blockIdx.x;
    const long long total = n_ids * kv_heads;
    if (row_idx >= total) return;

    const int t = (int) threadIdx.x;
    const long long id = row_idx / kv_heads;
    const int h = (int) (row_idx % kv_heads);

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
    const long long mrow = ((long long) cell / kManifoldBlock) * kv_heads + h;
    const bool mean_ok = mf_valid == nullptr || __ldg(mf_valid + cell / kManifoldBlock) != 0;
    const uint16_t* k_mean = mf_mean_k != nullptr ? mf_mean_k + mrow * head_dim : nullptr;
    const uint16_t* v_mean = mf_mean_v != nullptr ? mf_mean_v + mrow * head_dim : nullptr;

    float kv = 0.0f, vv = 0.0f;
    if constexpr (BITS == 2) {
        const block_manifold_2b* kb = reinterpret_cast<const block_manifold_2b*>(k_mf + row * (long long) sizeof(block_manifold_2b));
        const block_manifold_2b* vb = reinterpret_cast<const block_manifold_2b*>(v_mf + row * (long long) sizeof(block_manifold_2b));
        const int shift = (t & 3) * 2;
        kv = mf_dequant(kb->d, manifold_cb2((uint8_t) ((kb->qs[t >> 2] >> shift) & 0x03u)), k_mean, t, mean_ok);
        vv = mf_dequant(vb->d, manifold_cb2((uint8_t) ((vb->qs[t >> 2] >> shift) & 0x03u)), v_mean, t, mean_ok);
    } else if constexpr (BITS == 3) {
        const block_manifold_3b* kb = reinterpret_cast<const block_manifold_3b*>(k_mf + row * (long long) sizeof(block_manifold_3b));
        const block_manifold_3b* vb = reinterpret_cast<const block_manifold_3b*>(v_mf + row * (long long) sizeof(block_manifold_3b));
        const int g = t >> 3;
        const int m = t & 7;
        const uint32_t ku = (uint32_t) kb->qs[g * 3 + 0] | ((uint32_t) kb->qs[g * 3 + 1] << 8) | ((uint32_t) kb->qs[g * 3 + 2] << 16);
        const uint32_t vu = (uint32_t) vb->qs[g * 3 + 0] | ((uint32_t) vb->qs[g * 3 + 1] << 8) | ((uint32_t) vb->qs[g * 3 + 2] << 16);
        kv = mf_dequant(kb->d, manifold_cb3((uint8_t) ((ku >> (m * 3)) & 0x07u)), k_mean, t, mean_ok);
        vv = mf_dequant(vb->d, manifold_cb3((uint8_t) ((vu >> (m * 3)) & 0x07u)), v_mean, t, mean_ok);
    } else if constexpr (BITS == 4) {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_4b* vb = reinterpret_cast<const block_manifold_4b*>(v_mf + row * (long long) sizeof(block_manifold_4b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t vbyte = vb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        const uint8_t vq = (t & 1) ? (uint8_t) (vbyte >> 4) : (uint8_t) (vbyte & 0x0Fu);
        kv = mf_dequant(kb->d, manifold_cb4(kq), k_mean, t, mean_ok);
        vv = mf_dequant(vb->d, manifold_cb4(vq), v_mean, t, mean_ok);
    } else if constexpr (BITS == kManifoldMode4bS4d2b) {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_2b* vb = reinterpret_cast<const block_manifold_2b*>(v_mf + row * (long long) sizeof(block_manifold_2b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        kv = mf_dequant(kb->d, manifold_cb4(kq), k_mean, t, mean_ok);
        vv = mf_dequant(vb->d, manifold_s4d_decode1(vb->qs[t >> 2], t & 3), v_mean, t, mean_ok);
    } else {
        const block_manifold_5b* kb = reinterpret_cast<const block_manifold_5b*>(k_mf + row * (long long) sizeof(block_manifold_5b));
        const block_manifold_5b* vb = reinterpret_cast<const block_manifold_5b*>(v_mf + row * (long long) sizeof(block_manifold_5b));
        const int g = t >> 3;
        const int m = t & 7;
        kv = mf_dequant(kb->d, manifold_cb5(mf5_code(kb->qs + g * 5, m)), k_mean, t, mean_ok);
        vv = mf_dequant(vb->d, manifold_cb5(mf5_code(vb->qs + g * 5, m)), v_mean, t, mean_ok);
    }
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + t;
    k_scratch[dst_offset] = f16_from_f32(kv);
    v_scratch[dst_offset] = f16_from_f32(vv);
}

// ---- Cauchy-Schwarz preconditioning (kv_manifold.hpp): the frozen Haar Q and the d* rotations ----

// The gain: d_c = clip(sqrt(gbar_k,c / gbar_q,c), 0.25, 4), 1/d_c (0 where the key gain is ~0). One thread per
// channel; the RoPE-pair average reads the partner channel c2 = (c + n_rot/2) % n_rot for c < n_rot.
__global__ void mf_cs_gain_kernel(const float* __restrict__ wq, const float* __restrict__ wk,
                                 float* __restrict__ d, float* __restrict__ dinv, int n_rot, int dim) {
    const int c = (int) threadIdx.x;
    if (c >= dim) return;
    const int c2 = c < n_rot ? (c + n_rot / 2) % n_rot : c;
    const float gq = fabsf(wq[c]), gq2 = fabsf(wq[c2]);
    const float gk = fabsf(wk[c]), gk2 = fabsf(wk[c2]);
    // min/max order so the two channels of a pair evaluate the identical expression (FMA contraction would
    // otherwise round `g^2 + g'^2` differently in the two orders and d_c != d_c' by one ulp).
    const float mq = fmaxf(gq, gq2), nq = fminf(gq, gq2);
    const float mk = fmaxf(gk, gk2), nk = fminf(gk, gk2);
    const float bq = c < n_rot ? sqrtf(0.5f * (mq * mq + nq * nq)) : gq;
    const float bk = c < n_rot ? sqrtf(0.5f * (mk * mk + nk * nk)) : gk;
    const float ratio = bq > 1e-8f ? bk / bq : (bk > 1e-8f ? 1e8f : 1.0f);
    float dc = sqrtf(ratio);
    dc = dc < 0.25f ? 0.25f : (dc > 4.0f ? 4.0f : dc);
    d[c] = dc;
    dinv[c] = bk <= 1e-8f ? 0.0f : 1.0f / dc;
}

// In-place y = diag(scale) Q x of one dim-wide row: one block per row, the row staged in shared memory (so
// in-place is safe), thread i computing output i as the dense dot of Q's row i with x.
__global__ void mf_cs_rotate_kernel(float* __restrict__ data, int rows, const float* __restrict__ q,
                                   const float* __restrict__ scale, int dim) {
    __shared__ float xs[kManifoldDim];
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    float* x = data + (size_t) row * (size_t) dim;
    for (int j = (int) threadIdx.x; j < dim; j += (int) blockDim.x) xs[j] = x[j];
    __syncthreads();
    for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x) {
        const float* qr = q + (size_t) i * (size_t) dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int j = 0;
        for (; j + 4 <= dim; j += 4) {   // four accumulators: the dot keeps ~sqrt(256) less rounding
            a0 += qr[j + 0] * xs[j + 0];
            a1 += qr[j + 1] * xs[j + 1];
            a2 += qr[j + 2] * xs[j + 2];
            a3 += qr[j + 3] * xs[j + 3];
        }
        for (; j < dim; ++j) a0 += qr[j] * xs[j];
        const float acc = (a0 + a1) + (a2 + a3);
        x[i] = scale != nullptr ? scale[i] * acc : acc;
    }
}

// The process-wide Haar Q, built on the host in float64 and uploaded once (kv_manifold.hpp).
const float* mf_cs_q() {
    static float* q = nullptr;
    if (q == nullptr) {
        std::vector<double> hq((size_t) kManifoldDim * (size_t) kManifoldDim);
        manifold_cs_haar_host(hq.data(), kManifoldDim);
        std::vector<float> hf(hq.size());
        for (size_t i = 0; i < hq.size(); ++i) hf[i] = (float) hq[i];
        if (cudaMalloc((void**) &q, hf.size() * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "kv_manifold: the CS Haar matrix could not be allocated: %s\n",
                         cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
        cudaMemcpy(q, hf.data(), hf.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    return q;
}

void need_manifold_256(const QsaShapes& s, int bits, const char* what) {
    if (s.head_dim != kManifoldDim) {
        std::fprintf(stderr, "%s: head_dim must be %d (got %lld)\n", what, kManifoldDim, (long long) s.head_dim);
        std::exit(1);
    }
    if (!kv_manifold_mode_valid(bits)) {
        std::fprintf(stderr, "%s: bits must be 2, 3, 4, 5, or %d (4b_s4d2b) (got %d)\n", what, kManifoldMode4bS4d2b, bits);
        std::exit(1);
    }
}

// The block-DC staging ring of one sequence/layer and its flush cursor.
struct MfRing {
    uint8_t* valid = nullptr;   // [max_blocks]: block b's mean is final (written by the mean kernel)
    uint16_t* mean_k = nullptr;
    uint16_t* mean_v = nullptr;
    uint16_t* tail_k = nullptr;
    uint16_t* tail_v = nullptr;
    int32_t* tag = nullptr;
    int64_t* flushed = nullptr;
};
bool mf_ring_ready(const MfRing& r) {
    return r.mean_k != nullptr && r.mean_v != nullptr && r.tail_k != nullptr && r.tail_v != nullptr &&
           r.tag != nullptr && r.flushed != nullptr;
}

// Mean and DC re-encode of blocks [b0, b1): the mean kernel first (same stream), then the batch append kernel
// reading the contiguous ring slots of each block.  A block whose ring rows are gone gets a zero mean and its
// rows are skipped by the tag guard, so the pool keeps the plain encoding it already has.
template <int BITS>
void mf_flush_blocks(const MfRing& r, int64_t b0, int64_t b1, const QsaShapes& s, cudaStream_t cs, uint8_t* k_mf,
                     uint8_t* v_mf, const int32_t* table, const KvHostPools& host, const KvHostPools& stage) {
    if (!mf_ring_ready(r)) return;
    const size_t stride = (size_t) s.n_head_kv * (size_t) s.head_dim;
    for (int64_t b = b0; b < b1; ++b) {
        mf_mean_kernel<<<dim3((unsigned) s.n_head_kv, 2u, 1u), 32, 0, cs>>>(
            r.tail_k, r.tail_v, r.tag, r.valid, r.mean_k, r.mean_v, b, (int) s.n_head_kv, (int) s.head_dim,
            kManifoldBlock);
        const int64_t slot0 = (b * kManifoldBlock) % kManifoldTailSlots;
        const float* ks = reinterpret_cast<const float*>(r.tail_k + (size_t) slot0 * stride);
        const float* vs = reinterpret_cast<const float*>(r.tail_v + (size_t) slot0 * stride);
        kv_append_manifold_batch_kernel<BITS><<<dim3((unsigned) kManifoldBlock, (unsigned) s.n_head_kv, 2u), 32, 0, cs>>>(
            k_mf, v_mf, table, b * kManifoldBlock, ks, vs, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, host,
            stage, nullptr, nullptr, nullptr, r.mean_k, r.mean_v, r.tail_k, r.tail_v, r.tag, 1, 1);
        ++*r.flushed;
    }
    check("kv_append_manifold flush");
}

// Flush every complete, committed block up to `limit` (a block count).  Blocks older than the two the ring can
// still hold are not recoverable: their means are dead (the gate stays off) and the cursor moves past them.
template <int BITS>
void mf_catch_up(const MfRing& r, int64_t limit, int64_t pos0, const QsaShapes& s, cudaStream_t cs, uint8_t* k_mf,
                 uint8_t* v_mf, const int32_t* table, const KvHostPools& host, const KvHostPools& stage) {
    if (!mf_ring_ready(r) || limit <= *r.flushed) return;
    const int64_t b_ring = std::max<int64_t>(*r.flushed, pos0 / kManifoldBlock - 2);
    if (*r.flushed < b_ring) {
        if (r.valid == nullptr) {   // without the device flag, zero the dead means so nothing can read them
            const size_t n = (size_t) (b_ring - *r.flushed) * (size_t) s.n_head_kv * (size_t) s.head_dim;
            cudaMemsetAsync(r.mean_k + (size_t) *r.flushed * s.n_head_kv * s.head_dim, 0, n * 2, cs);
            cudaMemsetAsync(r.mean_v + (size_t) *r.flushed * s.n_head_kv * s.head_dim, 0, n * 2, cs);
        }
        // With `valid` the device flush owns those blocks: a blind memset here would overwrite means it already
        // made final (the host cursor does not move when the flush is captured).  They stay valid=0 otherwise.
        *r.flushed = b_ring;
    }
    mf_flush_blocks<BITS>(r, *r.flushed, limit, s, cs, k_mf, v_mf, table, host, stage);
}

// The capturable flush: the commit position is read on the DEVICE from the step buffer, so a replayed graph
// flushes the blocks that completed at its position.  A no-op when nothing new is complete or the ring is gone.
template <int BITS>
void mf_device_flush(const MfRing& r, const int32_t* step, int commit_bias, const QsaShapes& s, cudaStream_t cs,
                     uint8_t* k_mf, uint8_t* v_mf, const int32_t* table, const KvHostPools& host) {
    if (!mf_ring_ready(r) || r.valid == nullptr || step == nullptr) return;
    const dim3 grid((unsigned) kMfFlushCandidates, (unsigned) s.n_head_kv, 2u);
    mf_flush_kernel<BITS><<<grid, kManifoldDim, 0, cs>>>(k_mf, v_mf, table, step, commit_bias, r.valid, r.mean_k,
                                                         r.mean_v, r.tail_k, r.tail_v, r.tag, (int) s.n_head_kv,
                                                         (int) s.head_dim, (int) s.page_size, host);
    mf_publish_kernel<<<kMfFlushCandidates, kManifoldBlock, 0, cs>>>(step, commit_bias, r.valid, r.tag);
}

}  // namespace

void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host, uint16_t* mf_sink_k,
                              uint16_t* mf_sink_v, uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                              uint16_t* mf_tail_k, uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid,
                              int64_t* mf_flushed, int64_t commit_len) {
    if (n <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    // With a staging ring the mean is applied by the block flush, never by the row append (the block's mean may
    // not be valid yet); without one the mean is the caller's, as before the ring existed.
    uint16_t* mk = mf_tail_k != nullptr ? nullptr : mf_mean_k;
    uint16_t* mv = mf_tail_k != nullptr ? nullptr : mf_mean_v;
    const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n * 2));
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        kv_append_manifold_kernel<B><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, h, mf_sink_k, mf_sink_v, mf_sink_mask, mk, mv, mf_tail_k, mf_tail_v,
            mf_tail_tag);
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) launch(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else launch(std::integral_constant<int, 5>{});
    check("kv_append_manifold launch");
    const MfRing r{mf_valid, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag, mf_flushed};
    // The capturable flush runs unconditionally (after the rows, so the completed block is still in the ring): it
    // decides on the device from `step`, so a replayed graph flushes at the replay's position.  The single-row
    // step form is a decode row, the last committed token (+1); a multi-row window's row 0 is its first
    // uncommitted position (0).  mf_valid is the device truth, never the host cursor.
    {
        const int bias = step_stride == 0 ? 1 : 0;
        auto dev = [&](auto tag) {
            constexpr int B = decltype(tag)::value;
            mf_device_flush<B>(r, step, bias, s, (cudaStream_t) stream, k_mf, v_mf, page_table, h);
        };
        if (bits == 2) dev(std::integral_constant<int, 2>{});
        else if (bits == 3) dev(std::integral_constant<int, 3>{});
        else if (bits == 4) dev(std::integral_constant<int, 4>{});
        else if (bits == kManifoldMode4bS4d2b) dev(std::integral_constant<int, kManifoldMode4bS4d2b>{});
        else dev(std::integral_constant<int, 5>{});
    }
    // The host cursor: an explicit committed length also runs the eager catch-up (bulk prefill and the
    // STRATA_KV_FLUSH_WINDOW override); commit_len < 0 leaves it alone.
    if (commit_len < 0) return;
    const KvHostPools none{};
    auto flush = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        mf_catch_up<B>(r, commit_len / kManifoldBlock, commit_len - n, s, (cudaStream_t) stream, k_mf, v_mf,
                       page_table, h, none);
    };
    if (bits == 2) flush(std::integral_constant<int, 2>{});
    else if (bits == 3) flush(std::integral_constant<int, 3>{});
    else if (bits == 4) flush(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) flush(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else flush(std::integral_constant<int, 5>{});
}

void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                             uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v, uint16_t* mf_tail_k,
                             uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                             int64_t commit_len) {
    kv_append_manifold_steps(k_mf, v_mf, page_table, step, 0, 1, kcur, vcur, bits, s, stream, host, mf_sink_k,
                             mf_sink_v, mf_sink_mask, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag,
                             mf_valid, mf_flushed, commit_len);
}

void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host, const KvHostPools* stage, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                        uint32_t* mf_sink_mask, uint16_t* mf_mean_k, uint16_t* mf_mean_v, uint16_t* mf_tail_k,
                        uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                             int64_t commit_len) {
    if (T <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const KvHostPools st = stage != nullptr ? *stage : KvHostPools{};
    const MfRing r{mf_valid, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag, mf_flushed};
    const int64_t commit = commit_len >= 0 ? commit_len : pos0 + T;
    const int64_t row_stride = (int64_t) s.n_head_kv * s.head_dim;
    uint16_t* mk = mf_tail_k != nullptr ? nullptr : mf_mean_k;
    uint16_t* mv = mf_tail_k != nullptr ? nullptr : mf_mean_v;
    auto launch_rows = [&](auto tag, int64_t at, int64_t n) {
        constexpr int B = decltype(tag)::value;
        kv_append_manifold_batch_kernel<B><<<dim3((unsigned) n, (unsigned) s.n_head_kv, 2u), 32, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, at, K + (size_t) (at - pos0) * row_stride, V + (size_t) (at - pos0) * row_stride,
            (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h, st, mf_sink_k, mf_sink_v, mf_sink_mask,
            mk, mv, mf_tail_k, mf_tail_v, mf_tail_tag, 0, 0);
    };
    auto catch_up = [&](auto tag, int64_t limit, int64_t at) {
        constexpr int B = decltype(tag)::value;
        mf_catch_up<B>(r, limit, at, s, (cudaStream_t) stream, k_mf, v_mf, page_table, h, st);
    };
    auto dispatch = [&](auto fn, auto... rest) {
        if (bits == 2) fn(std::integral_constant<int, 2>{}, rest...);
        else if (bits == 3) fn(std::integral_constant<int, 3>{}, rest...);
        else if (bits == 4) fn(std::integral_constant<int, 4>{}, rest...);
        else if (bits == kManifoldMode4bS4d2b) fn(std::integral_constant<int, kManifoldMode4bS4d2b>{}, rest...);
        else fn(std::integral_constant<int, 5>{}, rest...);
    };
    if (!mf_ring_ready(r)) {   // no staging ring: one launch for the whole call, exactly as before
        dispatch(launch_rows, pos0, T);
        check("kv_append_manifold batch launch");
        return;
    }
    // Blocks complete before this call (a window's accepted prefix commits them after the fact).
    dispatch(catch_up, std::min(commit, pos0) / kManifoldBlock, pos0);
    // Rows, one block segment at a time, so a block is flushed while its 64 rows are still in the ring.
    for (int64_t t = 0; t < T;) {
        const int64_t pos = pos0 + t;
        const int64_t seg = std::min<int64_t>(T - t, (pos / kManifoldBlock + 1) * kManifoldBlock - pos);
        dispatch(launch_rows, pos, seg);
        t += seg;
        const int64_t done = pos0 + t;
        if (done % kManifoldBlock == 0 && done <= commit) dispatch(catch_up, done / kManifoldBlock, done);
    }
    check("kv_append_manifold batch launch");
}

void kv_manifold_flush(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t commit_len, int bits,
                       const QsaShapes& s, void* stream, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                       uint16_t* mf_tail_k, uint16_t* mf_tail_v, int32_t* mf_tail_tag, uint8_t* mf_valid,
                       int64_t* mf_flushed, const KvHostPools* host) {
    if (commit_len <= 0) return;
    need_manifold_256(s, bits, "kv_manifold_flush");
    const MfRing r{mf_valid, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag, mf_flushed};
    if (!mf_ring_ready(r)) return;
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    auto flush = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        mf_catch_up<B>(r, commit_len / kManifoldBlock, commit_len, s, (cudaStream_t) stream, k_mf, v_mf, page_table, h,
                       KvHostPools{});
    };
    if (bits == 2) flush(std::integral_constant<int, 2>{});
    else if (bits == 3) flush(std::integral_constant<int, 3>{});
    else if (bits == 4) flush(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) flush(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else flush(std::integral_constant<int, 5>{});
}

void kv_manifold_flush_partial(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t commit_len,
                               int bits, const QsaShapes& s, void* stream, uint16_t* mf_mean_k,
                               uint16_t* mf_mean_v, uint16_t* mf_tail_k, uint16_t* mf_tail_v,
                               int32_t* mf_tail_tag, uint8_t* mf_valid, int64_t* mf_flushed,
                               const KvHostPools* host) {
    const int64_t block = commit_len / kManifoldBlock, rows = commit_len % kManifoldBlock;
    if (commit_len <= 0 || rows == 0) return;
    need_manifold_256(s, bits, "kv_manifold_flush_partial");
    const MfRing r{mf_valid, mf_mean_k, mf_mean_v, mf_tail_k, mf_tail_v, mf_tail_tag, mf_flushed};
    if (!mf_ring_ready(r)) return;
    uint8_t taken = 0;
    if (mf_valid != nullptr) {   // the block's mean may be final already: keep it (see the header)
        if (cudaMemcpy(&taken, mf_valid + block, 1, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            taken = 1;   // unknown: do not rewrite rows with a mean that may miss them
        }
    }
    *mf_flushed = std::max(*mf_flushed, block + 1);
    if (taken != 0 || rows <= (block == 0 ? kManifoldNumSinks : 0)) return;
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    auto flush = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        mf_mean_kernel<<<dim3((unsigned) s.n_head_kv, 2u, 1u), 32, 0, (cudaStream_t) stream>>>(
            mf_tail_k, mf_tail_v, mf_tail_tag, mf_valid, mf_mean_k, mf_mean_v, block, (int) s.n_head_kv,
            (int) s.head_dim, (int) rows);
        const size_t stride = (size_t) s.n_head_kv * (size_t) s.head_dim;
        const int64_t slot0 = (block * kManifoldBlock) % kManifoldTailSlots;
        const float* ks = reinterpret_cast<const float*>(mf_tail_k + (size_t) slot0 * stride);
        const float* vs = reinterpret_cast<const float*>(mf_tail_v + (size_t) slot0 * stride);
        kv_append_manifold_batch_kernel<B><<<dim3((unsigned) rows, (unsigned) s.n_head_kv, 2u), 32, 0,
                                           (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, block * kManifoldBlock, ks, vs, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, h, KvHostPools{}, nullptr, nullptr, nullptr, mf_mean_k, mf_mean_v, mf_tail_k,
            mf_tail_v, mf_tail_tag, 1, 1);
    };
    if (bits == 2) flush(std::integral_constant<int, 2>{});
    else if (bits == 3) flush(std::integral_constant<int, 3>{});
    else if (bits == 4) flush(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) flush(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else flush(std::integral_constant<int, 5>{});
    check("kv_manifold partial flush");
}

void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream, uint16_t* mf_mean_k, uint16_t* mf_mean_v,
                             const uint8_t* mf_valid) {
    if (cap <= 0) return;
    need_manifold_256(s, bits, "kv_gather_manifold");
    const unsigned grid_x = (unsigned) (cap * s.n_head_kv);
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        kv_gather_manifold_kernel<B><<<grid_x, kManifoldDim, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
            v_scratch, mf_mean_k, mf_mean_v, mf_valid);
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else if (bits == kManifoldMode4bS4d2b) launch(std::integral_constant<int, kManifoldMode4bS4d2b>{});
    else launch(std::integral_constant<int, 5>{});
    check("kv_gather_manifold launch");
}

const float* kv_cs_q_device() { return mf_cs_q(); }

void kv_cs_gain_build_cuda(const float* wq, const float* wk, float* d, float* dinv, int n_rot, int dim,
                          void* stream) {
    if (wq == nullptr || wk == nullptr || d == nullptr || dinv == nullptr || dim <= 0 || n_rot <= 0) return;
    if (dim > kManifoldDim || n_rot > dim) {
        std::fprintf(stderr, "kv_cs_gain_build: dim %d / n_rot %d unsupported (max %d)\n", dim, n_rot, kManifoldDim);
        std::exit(1);
    }
    mf_cs_gain_kernel<<<1, (unsigned) dim, 0, (cudaStream_t) stream>>>(wq, wk, d, dinv, n_rot, dim);
    check("kv_cs_gain_build launch");
}

void kv_cs_rotate_cuda(float* data, int64_t rows, const float* scale, const float* q, void* stream) {
    if (data == nullptr || rows <= 0) return;
    if (q == nullptr) q = mf_cs_q();
    mf_cs_rotate_kernel<<<(unsigned) rows, kManifoldDim, 0, (cudaStream_t) stream>>>(data, (int) rows, q, scale,
                                                                                    kManifoldDim);
    check("kv_cs_rotate launch");
}

}  // namespace strata::kernels
