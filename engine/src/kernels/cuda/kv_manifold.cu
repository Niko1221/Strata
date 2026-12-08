// src/kernels/cuda/kv_manifold.cu - see include/strata/kernels/kv_manifold.hpp.
// ManifoldKV (2/3/4/5-bit) Lloyd-Max KV storage with asymmetric Key/Value scaling and optional exact 4-token FP16 sinks.
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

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

// One warp (32 lanes) quantizes one 256-dim rotated head row: lane t owns consecutive elements [t*8 .. t*8+7].
// Packs 2/3/4/5-bit codes (2/3/4/5 bytes/lane) directly with zero cross-lane packing shuffles.
template <int BITS>
__device__ __forceinline__ void manifold_store_warp(uint8_t* pool, long long row, int lane, const float* row_src,
                                                    bool is_value) {
    const float* base = row_src + lane * 8;
    float x[8];
    float local_yy = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = base[k];
        local_yy += x[k] * x[k];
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
    const uint16_t d_bits = f16_from_f32(manifold_optimal_scale(yy, cy, cc, sigma, is_value));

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
                                                         int kv_heads, int head_dim, int lane, const float* row_src,
                                                         bool is_v) {
    if (pos < 0 || pos >= kManifoldNumSinks || sink_buf == nullptr) return;
    uint16_t* dst = sink_buf + ((pos * kv_heads + h) * head_dim) + lane * 8;
    const float* src = row_src + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = f16_from_f32(src[k]);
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
                                          uint16_t* __restrict__ mf_sink_v, uint32_t* __restrict__ mf_sink_mask) {
    const int step_idx = (int) (blockIdx.z >> 1);
    const bool is_v = (blockIdx.z & 1u) != 0u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* row_src = (is_v ? vcur : kcur) + step_off + (long long) h * head_dim;

    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, row_src, is_v);

    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, lane, row_src, is_v);
    }
    if (host.k_q4 != nullptr) {
        const long long hrow = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, hrow, lane, row_src, is_v);
    }
}

// Prompt path: grid (T, kv_heads, 2), plane 0 = K, plane 1 = V; also mirrors to host/stage pools when provided.
template <int BITS>
__global__ void kv_append_manifold_batch_kernel(uint8_t* __restrict__ k_mf, uint8_t* __restrict__ v_mf,
                                                const int32_t* __restrict__ table, int64_t pos0,
                                                const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                                int head_dim, int page_size, KvHostPools host, KvHostPools stage,
                                                uint16_t* __restrict__ mf_sink_k, uint16_t* __restrict__ mf_sink_v,
                                                uint32_t* __restrict__ mf_sink_mask) {
    const long long t = (long long) blockIdx.x;
    const long long pos = pos0 + t;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0;
    const int lane = (int) threadIdx.x;
    const float* row_src = (is_v ? V : K) + t * ((long long) kv_heads * head_dim) + (long long) h * head_dim;

    manifold_store_sink_warp(is_v ? mf_sink_v : mf_sink_k, mf_sink_mask, pos, h, kv_heads, head_dim, lane, row_src, is_v);

    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        manifold_store_warp<BITS>(is_v ? v_mf : k_mf, row, lane, row_src, is_v);
    }
    if (host.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? host.v_q4 : host.k_q4, row_id, lane, row_src, is_v);
    if (stage.k_q4 != nullptr) manifold_store_warp<BITS>(is_v ? stage.v_q4 : stage.k_q4, row_id, lane, row_src, is_v);
}

// Gather step[kStepWidth] cells into FP16 scratch (non-fused attention / debug dump paths).
// One block (256 threads) = one (selected_id, kv_head) pair; thread t dequantizes dim t for K and V.
template <int BITS>
__global__ void kv_gather_manifold_kernel(const uint8_t* __restrict__ k_mf, const uint8_t* __restrict__ v_mf,
                                          const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                          const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                          uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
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

    float kv = 0.0f, vv = 0.0f;
    if constexpr (BITS == 2) {
        const block_manifold_2b* kb = reinterpret_cast<const block_manifold_2b*>(k_mf + row * (long long) sizeof(block_manifold_2b));
        const block_manifold_2b* vb = reinterpret_cast<const block_manifold_2b*>(v_mf + row * (long long) sizeof(block_manifold_2b));
        const int shift = (t & 3) * 2;
        kv = manifold_cb2((uint8_t) ((kb->qs[t >> 2] >> shift) & 0x03u)) * f32_from_f16(kb->d);
        vv = manifold_cb2((uint8_t) ((vb->qs[t >> 2] >> shift) & 0x03u)) * f32_from_f16(vb->d);
    } else if constexpr (BITS == 3) {
        const block_manifold_3b* kb = reinterpret_cast<const block_manifold_3b*>(k_mf + row * (long long) sizeof(block_manifold_3b));
        const block_manifold_3b* vb = reinterpret_cast<const block_manifold_3b*>(v_mf + row * (long long) sizeof(block_manifold_3b));
        const int g = t >> 3;
        const int m = t & 7;
        const uint32_t ku = (uint32_t) kb->qs[g * 3 + 0] | ((uint32_t) kb->qs[g * 3 + 1] << 8) | ((uint32_t) kb->qs[g * 3 + 2] << 16);
        const uint32_t vu = (uint32_t) vb->qs[g * 3 + 0] | ((uint32_t) vb->qs[g * 3 + 1] << 8) | ((uint32_t) vb->qs[g * 3 + 2] << 16);
        kv = manifold_cb3((uint8_t) ((ku >> (m * 3)) & 0x07u)) * f32_from_f16(kb->d);
        vv = manifold_cb3((uint8_t) ((vu >> (m * 3)) & 0x07u)) * f32_from_f16(vb->d);
    } else if constexpr (BITS == 4) {
        const block_manifold_4b* kb = reinterpret_cast<const block_manifold_4b*>(k_mf + row * (long long) sizeof(block_manifold_4b));
        const block_manifold_4b* vb = reinterpret_cast<const block_manifold_4b*>(v_mf + row * (long long) sizeof(block_manifold_4b));
        const uint8_t kbyte = kb->qs[t >> 1];
        const uint8_t vbyte = vb->qs[t >> 1];
        const uint8_t kq = (t & 1) ? (uint8_t) (kbyte >> 4) : (uint8_t) (kbyte & 0x0Fu);
        const uint8_t vq = (t & 1) ? (uint8_t) (vbyte >> 4) : (uint8_t) (vbyte & 0x0Fu);
        kv = manifold_cb4(kq) * f32_from_f16(kb->d);
        vv = manifold_cb4(vq) * f32_from_f16(vb->d);
    } else {
        const block_manifold_5b* kb = reinterpret_cast<const block_manifold_5b*>(k_mf + row * (long long) sizeof(block_manifold_5b));
        const block_manifold_5b* vb = reinterpret_cast<const block_manifold_5b*>(v_mf + row * (long long) sizeof(block_manifold_5b));
        const int g = t >> 3;
        const int m = t & 7;
        const uint64_t ku = (uint64_t) kb->qs[g * 5 + 0] | ((uint64_t) kb->qs[g * 5 + 1] << 8) |
                            ((uint64_t) kb->qs[g * 5 + 2] << 16) | ((uint64_t) kb->qs[g * 5 + 3] << 24) |
                            ((uint64_t) kb->qs[g * 5 + 4] << 32);
        const uint64_t vu = (uint64_t) vb->qs[g * 5 + 0] | ((uint64_t) vb->qs[g * 5 + 1] << 8) |
                            ((uint64_t) vb->qs[g * 5 + 2] << 16) | ((uint64_t) vb->qs[g * 5 + 3] << 24) |
                            ((uint64_t) vb->qs[g * 5 + 4] << 32);
        kv = manifold_cb5((uint8_t) ((ku >> (m * 5)) & 0x1Fu)) * f32_from_f16(kb->d);
        vv = manifold_cb5((uint8_t) ((vu >> (m * 5)) & 0x1Fu)) * f32_from_f16(vb->d);
    }
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + t;
    k_scratch[dst_offset] = f16_from_f32(kv);
    v_scratch[dst_offset] = f16_from_f32(vv);
}

void need_manifold_256(const QsaShapes& s, int bits, const char* what) {
    if (s.head_dim != kManifoldDim) {
        std::fprintf(stderr, "%s: head_dim must be %d (got %lld)\n", what, kManifoldDim, (long long) s.head_dim);
        std::exit(1);
    }
    if (bits != 2 && bits != 3 && bits != 4 && bits != 5) {
        std::fprintf(stderr, "%s: bits must be 2, 3, 4, or 5 (got %d)\n", what, bits);
        std::exit(1);
    }
}

}  // namespace

void kv_append_manifold_steps(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                              int step_stride, int n, const float* kcur, const float* vcur, int bits,
                              const QsaShapes& s, void* stream, const KvHostPools* host, uint16_t* mf_sink_k,
                              uint16_t* mf_sink_v, uint32_t* mf_sink_mask) {
    if (n <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n * 2));
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        kv_append_manifold_kernel<B><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
            (int) s.page_size, h, mf_sink_k, mf_sink_v, mf_sink_mask);
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 5>{});
    check("kv_append_manifold launch");
}

void kv_append_manifold_step(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, const int32_t* step,
                             const float* kcur, const float* vcur, int bits, const QsaShapes& s, void* stream,
                             const KvHostPools* host, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                             uint32_t* mf_sink_mask) {
    kv_append_manifold_steps(k_mf, v_mf, page_table, step, 0, 1, kcur, vcur, bits, s, stream, host, mf_sink_k,
                             mf_sink_v, mf_sink_mask);
}

void kv_append_manifold(uint8_t* k_mf, uint8_t* v_mf, const int32_t* page_table, int64_t pos0, int64_t T,
                        const float* K, const float* V, int bits, const QsaShapes& s, void* stream,
                        const KvHostPools* host, const KvHostPools* stage, uint16_t* mf_sink_k, uint16_t* mf_sink_v,
                        uint32_t* mf_sink_mask) {
    if (T <= 0) return;
    need_manifold_256(s, bits, "kv_append_manifold");
    const KvHostPools h = host != nullptr ? *host : KvHostPools{};
    const KvHostPools st = stage != nullptr ? *stage : KvHostPools{};
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        kv_append_manifold_batch_kernel<B><<<grid, 32, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, h, st,
            mf_sink_k, mf_sink_v, mf_sink_mask);
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 5>{});
    check("kv_append_manifold batch launch");
}

void kv_gather_manifold_step(const uint8_t* k_mf, const uint8_t* v_mf, const int32_t* page_table, const int32_t* ids,
                             const int32_t* step, int64_t cap, int bits, const QsaShapes& s, uint16_t* k_scratch,
                             uint16_t* v_scratch, void* stream) {
    if (cap <= 0) return;
    need_manifold_256(s, bits, "kv_gather_manifold");
    const unsigned grid_x = (unsigned) (cap * s.n_head_kv);
    auto launch = [&](auto tag) {
        constexpr int B = decltype(tag)::value;
        kv_gather_manifold_kernel<B><<<grid_x, kManifoldDim, 0, (cudaStream_t) stream>>>(
            k_mf, v_mf, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
            v_scratch);
    };
    if (bits == 2) launch(std::integral_constant<int, 2>{});
    else if (bits == 3) launch(std::integral_constant<int, 3>{});
    else if (bits == 4) launch(std::integral_constant<int, 4>{});
    else launch(std::integral_constant<int, 5>{});
    check("kv_gather_manifold launch");
}

}  // namespace strata::kernels
