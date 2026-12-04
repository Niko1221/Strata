// src/kernels/cuda/kv_nvfp4.cu - see include/strata/kernels/kv_nvfp4.hpp.
// Native NVFP4-G16 KV cache (E2M1 4-bit codes + per-16 UE4M3 scales) for QSA layers.
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_nvfp4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Quantize one 16-element sub-block across 16 contiguous lanes of a warp (sub-lane s = lane & 15).
// Returns the UE4M3 scale byte; for even sub-lanes (s & 1) == 0, `packed_byte` holds element s (low) and s+1 (high).
__device__ __forceinline__ uint8_t nvfp4_subblock(float x, int sub, uint8_t& packed_byte) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = (uint8_t) __shfl_xor_sync(0xffffffffu, (uint32_t) q, 1, 16);
    packed_byte = (uint8_t) (q | (q_hi << 4));
    (void) sub;
    return sc;
}

__device__ __forceinline__ void nvfp4_store(uint8_t* pool, long long row, int head_dim, int tid,
                                            uint8_t packed_byte, uint8_t sc) {
    const int packed_bytes = head_dim >> 1;
    const int row_bytes = packed_bytes + (head_dim / QK_KV_NVFP4);
    uint8_t* dst = pool + row * (long long) row_bytes;
    if ((tid & 1) == 0) dst[tid >> 1] = packed_byte;
    if ((tid & 15) == 0) dst[packed_bytes + (tid >> 4)] = sc;
}

// One block of head_dim (256) threads = one entire KV head of K (plane 0) or V (plane 1) for token step_idx.
__global__ void kv_append_nvfp4_kernel(uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                       int step_stride, int planes,
                                       const float* __restrict__ kcur, const float* __restrict__ vcur,
                                       int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.y / (unsigned) planes);
    const bool is_v = (blockIdx.y % (unsigned) planes) == 1u;
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + (long long) h * head_dim + tid];
    uint8_t packed_byte = 0u;
    const uint8_t sc = nvfp4_subblock(x, tid & 15, packed_byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) {
        nvfp4_store(is_v ? v_nvfp4 : k_nvfp4, (page * kv_heads + h) * page_size + (pos % page_size),
                    head_dim, tid, packed_byte, sc);
    }
    if (host.k_q4 != nullptr) {
        nvfp4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size),
                    head_dim, tid, packed_byte, sc);
    }
}

// Prompt path: grid (T, kv_heads, 2), block (head_dim = 256) threads. Writes VRAM + optional host + optional stage.
__global__ void kv_append_nvfp4_batch_kernel(uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                             const int32_t* __restrict__ table, int64_t pos0,
                                             const float* __restrict__ K, const float* __restrict__ V,
                                             int kv_heads, int head_dim, int page_size, KvHostPools host,
                                             KvHostPools stage) {
    const long long t = (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int tid = (int) threadIdx.x;
    const long long pos = pos0 + t;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + (long long) h * head_dim + tid];
    uint8_t packed_byte = 0u;
    const uint8_t sc = nvfp4_subblock(x, tid & 15, packed_byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        nvfp4_store(is_v ? v_nvfp4 : k_nvfp4, (page * kv_heads + h) * page_size + (pos % page_size),
                    head_dim, tid, packed_byte, sc);
    }
    if (host.k_q4 != nullptr) nvfp4_store(is_v ? host.v_q4 : host.k_q4, row_id, head_dim, tid, packed_byte, sc);
    if (stage.k_q4 != nullptr) nvfp4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, head_dim, tid, packed_byte, sc);
}

// Non-fused gather fallback: dequantize step[kStepWidth] selected cells to FP16 scratch [id][kv_head][head_dim].
__global__ void kv_gather_nvfp4_kernel(const uint8_t* __restrict__ k_nvfp4, const uint8_t* __restrict__ v_nvfp4,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                       uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const long long id = (long long) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (id >= n_ids || tid >= head_dim) return;

    const int packed_bytes = head_dim >> 1;
    const int row_bytes = packed_bytes + (head_dim / QK_KV_NVFP4);
    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const uint8_t* kr = k_nvfp4 + row * (long long) row_bytes;
    const uint8_t* vr = v_nvfp4 + row * (long long) row_bytes;
    const int byte_idx = tid >> 1;
    const int shift = (tid & 1) << 2;
    const int grp = tid >> 4;

    const float kf = kv_nvfp4_e2m1_to_f32((kr[byte_idx] >> shift) & 0xFu) * kv_nvfp4_ue4m3_to_f32(kr[packed_bytes + grp]);
    const float vf = kv_nvfp4_e2m1_to_f32((vr[byte_idx] >> shift) & 0xFu) * kv_nvfp4_ue4m3_to_f32(vr[packed_bytes + grp]);

    const long long dst = ((id * kv_heads + h) * head_dim) + tid;
    k_scratch[dst] = f16_from_f32(kf);
    v_scratch[dst] = f16_from_f32(vf);
}

void need_valid_hd(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || (s.head_dim % QK_KV_NVFP4) != 0 || s.head_dim > 1024) {
        std::fprintf(stderr, "%s: unsupported head_dim %lld (must be a multiple of 16, <= 1024)\n",
                     what, (long long) s.head_dim);
        std::exit(1);
    }
}

}  // namespace

void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_valid_hd(s, "kv_append_nvfp4");
    const int planes = (v_nvfp4 == nullptr || (v_nvfp4 == k_nvfp4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (n_steps * planes));
    kv_append_nvfp4_kernel<<<grid, (unsigned) s.head_dim, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_nvfp4 launch");
}

void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host) {
    kv_append_nvfp4_steps(k_nvfp4, v_nvfp4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_valid_hd(s, "kv_append_nvfp4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    kv_append_nvfp4_batch_kernel<<<grid, (unsigned) s.head_dim, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
    check("kv_append_nvfp4 batch launch");
}

void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                          uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_valid_hd(s, "kv_gather_nvfp4");
    const dim3 grid((unsigned) max_ids, (unsigned) s.n_head_kv);
    kv_gather_nvfp4_kernel<<<grid, (unsigned) s.head_dim, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_nvfp4 launch");
}

}  // namespace strata::kernels
