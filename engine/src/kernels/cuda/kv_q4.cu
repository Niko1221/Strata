// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
#include "strata/kernels/kv_q4.hpp"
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
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __constant__ float d_turbo4_centroids[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f, -0.083292f, -0.058050f, -0.034299f, -0.011349f,
     0.011349f,  0.034299f,  0.058050f,  0.083292f,  0.111036f,  0.143016f,  0.182877f,  0.241529f,
};
__device__ __constant__ float d_turbo4_mids[15] = {
    -0.212203f, -0.162947f, -0.127026f, -0.097164f, -0.070671f, -0.046174f, -0.022824f,  0.0f,
     0.022824f,  0.046174f,  0.070671f,  0.097164f,  0.127026f,  0.162947f,  0.212203f,
};
__device__ __constant__ uint32_t d_turbo4_s1[8] = {
    0x1871F089u, 0x90DB8608u, 0x2AB05AC5u, 0x415C722Au, 0x023C0DBEu, 0x7342AFF4u, 0x652DE564u, 0x32057CE5u,
};
__device__ __constant__ uint32_t d_turbo4_s2[8] = {
    0xA94273FBu, 0xB4CE79B8u, 0x37B82426u, 0x02C9562Cu, 0x7BC00576u, 0x86F816BDu, 0x388A5E7Cu, 0x79701A97u,
};

__device__ __forceinline__ float turbo4_sign(const uint32_t* mask, int idx) {
    return ((mask[idx >> 5] >> (idx & 31)) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ uint8_t turbo4_nearest(float u) {
    uint8_t q = 0;
#pragma unroll
    for (int i = 0; i < 15; ++i) q += (u >= d_turbo4_mids[i]) ? 1 : 0;
    return q;
}

__device__ __forceinline__ float turbo4_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Signed orthonormal FWHT-256: forward D(s2)*H*D(s1)*x, inverse D(s1)*H*D(s2)*x.
__global__ void fwht256_signed_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows,
                                      float scale, int inverse) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;
    const uint32_t* pre_mask = inverse ? d_turbo4_s2 : d_turbo4_s1;
    const uint32_t* post_mask = inverse ? d_turbo4_s1 : d_turbo4_s2;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int idx = i * warp_size + lane;
        reg[i] = row_src[idx] * turbo4_sign(pre_mask, idx) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int idx = i * warp_size + lane;
        row_dst[idx] = reg[i] * turbo4_sign(post_mask, idx);
    }
}

__global__ void kv_append_turbo4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                        const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                        int step_stride, int planes,
                                        const float* __restrict__ kcur, const float* __restrict__ vcur,
                                        int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float* x_blk = (is_v ? vcur : kcur) + step_off + h * head_dim + b * QK_TURBO4;
    const long long page = (long long) table[pos / page_size];
    const long long row_host = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);

    const float x0 = x_blk[t], x1 = x_blk[t + 32], x2 = x_blk[t + 64], x3 = x_blk[t + 96];
    const float l2 = sqrtf(turbo4_warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3));
    const float inv_l2 = l2 > 1e-12f ? (1.0f / l2) : 0.0f;
    const uint8_t q0 = turbo4_nearest(x0 * inv_l2);
    const uint8_t q1 = turbo4_nearest(x1 * inv_l2);
    const uint8_t q2 = turbo4_nearest(x2 * inv_l2);
    const uint8_t q3 = turbo4_nearest(x3 * inv_l2);
    const float c0 = d_turbo4_centroids[q0], c1 = d_turbo4_centroids[q1];
    const float c2 = d_turbo4_centroids[q2], c3 = d_turbo4_centroids[q3];
    const float recon2 = turbo4_warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    const float norm_corr = (l2 > 1e-12f && recon2 > 1e-12f) ? (l2 / sqrtf(recon2)) : 0.0f;
    const uint16_t nh = f16_from_f32(norm_corr);
    const uint8_t b0 = (uint8_t) (q0 | (q2 << 4));
    const uint8_t b1 = (uint8_t) (q1 | (q3 << 4));

    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        block_turbo4* blk = reinterpret_cast<block_turbo4*>((is_v ? v_q4 : k_q4) + row * 2 * sizeof(block_turbo4)) + b;
        if (t == 0) blk->norm = nh;
        blk->qs[t] = b0;
        blk->qs[t + 32] = b1;
    }
    if (host.k_q4 != nullptr) {
        block_turbo4* blk = reinterpret_cast<block_turbo4*>((is_v ? host.v_q4 : host.k_q4) + row_host * 2 * sizeof(block_turbo4)) + b;
        if (t == 0) blk->norm = nh;
        blk->qs[t] = b0;
        blk->qs[t + 32] = b1;
    }
}

__global__ void kv_append_turbo4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                              const int32_t* __restrict__ table, int64_t pos0,
                                              const float* __restrict__ K, const float* __restrict__ V,
                                              int kv_heads, int head_dim, int page_size, int is_v_grid,
                                              KvHostPools host, KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float* x_blk = (is_v ? V : K) + t * (kv_heads * head_dim) + h * head_dim + b * QK_TURBO4;

    const float x0 = x_blk[th], x1 = x_blk[th + 32], x2 = x_blk[th + 64], x3 = x_blk[th + 96];
    const float l2 = sqrtf(turbo4_warp_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3));
    const float inv_l2 = l2 > 1e-12f ? (1.0f / l2) : 0.0f;
    const uint8_t q0 = turbo4_nearest(x0 * inv_l2);
    const uint8_t q1 = turbo4_nearest(x1 * inv_l2);
    const uint8_t q2 = turbo4_nearest(x2 * inv_l2);
    const uint8_t q3 = turbo4_nearest(x3 * inv_l2);
    const float c0 = d_turbo4_centroids[q0], c1 = d_turbo4_centroids[q1];
    const float c2 = d_turbo4_centroids[q2], c3 = d_turbo4_centroids[q3];
    const float recon2 = turbo4_warp_sum(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    const float norm_corr = (l2 > 1e-12f && recon2 > 1e-12f) ? (l2 / sqrtf(recon2)) : 0.0f;
    const uint16_t nh = f16_from_f32(norm_corr);
    const uint8_t p0 = (uint8_t) (q0 | (q2 << 4));
    const uint8_t p1 = (uint8_t) (q1 | (q3 << 4));

    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        block_turbo4* blk = reinterpret_cast<block_turbo4*>((is_v ? v_q4 : k_q4) + row * 2 * sizeof(block_turbo4)) + b;
        if (th == 0) blk->norm = nh;
        blk->qs[th] = p0;
        blk->qs[th + 32] = p1;
    }
    if (host.k_q4 != nullptr) {
        block_turbo4* blk = reinterpret_cast<block_turbo4*>((is_v ? host.v_q4 : host.k_q4) + row_id * 2 * sizeof(block_turbo4)) + b;
        if (th == 0) blk->norm = nh;
        blk->qs[th] = p0;
        blk->qs[th + 32] = p1;
    }
    if (stage.k_q4 != nullptr) {
        block_turbo4* blk = reinterpret_cast<block_turbo4*>((is_v ? stage.v_q4 : stage.k_q4) + row_id * 2 * sizeof(block_turbo4)) + b;
        if (th == 0) blk->norm = nh;
        blk->qs[th] = p0;
        blk->qs[th + 32] = p1;
    }
}

__global__ void kv_gather_turbo4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                        const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                        const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                        uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK_TURBO4;
    const int bytes_per_head = blocks_per_head * (int) sizeof(block_turbo4);
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_turbo4* k_blk = reinterpret_cast<const block_turbo4*>(k_q4 + row * bytes_per_head) + b;
    const block_turbo4* v_blk = reinterpret_cast<const block_turbo4*>(v_q4 + row * bytes_per_head) + b;
    const float kn = f32_from_f16(k_blk->norm);
    const float vn = f32_from_f16(v_blk->norm);
    const uint8_t kb0 = k_blk->qs[t], kb1 = k_blk->qs[t + 32];
    const uint8_t vb0 = v_blk->qs[t], vb1 = v_blk->qs[t + 32];
    const long long dst_base = ((id * kv_heads + h) * head_dim) + (b * QK_TURBO4 + t);
    k_scratch[dst_base]      = f16_from_f32(d_turbo4_centroids[kb0 & 0x0F] * kn);
    k_scratch[dst_base + 32] = f16_from_f32(d_turbo4_centroids[kb1 & 0x0F] * kn);
    k_scratch[dst_base + 64] = f16_from_f32(d_turbo4_centroids[kb0 >> 4]   * kn);
    k_scratch[dst_base + 96] = f16_from_f32(d_turbo4_centroids[kb1 >> 4]   * kn);
    v_scratch[dst_base]      = f16_from_f32(d_turbo4_centroids[vb0 & 0x0F] * vn);
    v_scratch[dst_base + 32] = f16_from_f32(d_turbo4_centroids[vb1 & 0x0F] * vn);
    v_scratch[dst_base + 64] = f16_from_f32(d_turbo4_centroids[vb0 >> 4]   * vn);
    v_scratch[dst_base + 96] = f16_from_f32(d_turbo4_centroids[vb1 >> 4]   * vn);
}

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.
__global__ void fwht256_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_rows, float scale) {
    constexpr int warp_size = 32;
    constexpr int N = 256;
    constexpr int el_w = N / warp_size;   // 8

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= n_rows) return;

    const float* row_src = src + r * N;
    float* row_dst = dst + r * N;

    float reg[el_w];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < el_w; ++i) reg[i] = row_src[i * warp_size + lane] * scale;

    // the low 5 index bits live across lanes
#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val = reg[j];
            const float val2 = __shfl_xor_sync(0xffffffffu, val, h, warp_size);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }
    // the high 3 bits across each lane's registers
#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k] = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < el_w; ++i) row_dst[i * warp_size + lane] = reg[i];
}

// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).
__device__ __forceinline__ uint16_t q4_group(float x, int lane, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    (void) lane;
    return f16_from_f32(d);
}

__device__ __forceinline__ void q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.
__global__ void kv_append_q4_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                    int step_stride, int planes,
                                    const float* __restrict__ kcur, const float* __restrict__ vcur,
                                    int kv_heads, int head_dim, int page_size, KvHostPools host) {
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
    const long long step_off = (long long) step_idx * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = q4_group(x, t, byte);
    const long long page = (long long) table[pos / page_size];
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (host.k_q4 != nullptr)
        q4_store(is_v ? host.v_q4 : host.k_q4, ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t,
                 d, byte);
}

// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.
__global__ void kv_append_q4_batch_kernel(uint8_t* __restrict__ k_q4, uint8_t* __restrict__ v_q4,
                                          const int32_t* __restrict__ table, int64_t pos0,
                                          const float* __restrict__ K, const float* __restrict__ V,
                                          int kv_heads, int head_dim, int page_size, int is_v_grid, KvHostPools host,
                                          KvHostPools stage) {
    const long long t = blockIdx.x;
    const long long pos = pos0 + t;
    const int h = blockIdx.y, b = blockIdx.z, th = threadIdx.x;
    const bool is_v = is_v_grid != 0;
    const float x = (is_v ? V : K)[t * (kv_heads * head_dim) + h * head_dim + b * QK4_0 + th];
    uint8_t byte;
    const uint16_t d = q4_group(x, th, byte);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) q4_store(is_v ? v_q4 : k_q4, (page * kv_heads + h) * page_size + (pos % page_size), b, th, d, byte);
    if (host.k_q4 != nullptr) q4_store(is_v ? host.v_q4 : host.k_q4, row_id, b, th, d, byte);
    if (stage.k_q4 != nullptr) q4_store(is_v ? stage.v_q4 : stage.k_q4, row_id, b, th, d, byte);
}

// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)
__global__ void kv_gather_q4_kernel(const uint8_t* __restrict__ k_q4, const uint8_t* __restrict__ v_q4,
                                    const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                    const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                    uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int blocks_per_head = head_dim / QK4_0;                        // 8
    const int bytes_per_head = blocks_per_head * sizeof(block_q4_0);    // 144
    const long long total_blocks = n_ids * kv_heads * blocks_per_head;

    const long long blk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) return;

    const int t = threadIdx.x;
    const long long id = blk_idx / (kv_heads * blocks_per_head);
    const int rem = (int) (blk_idx % (kv_heads * blocks_per_head));
    const int h = rem / blocks_per_head;
    const int b = rem % blocks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const block_q4_0* k_blk = reinterpret_cast<const block_q4_0*>(k_q4 + row * bytes_per_head) + b;
    const block_q4_0* v_blk = reinterpret_cast<const block_q4_0*>(v_q4 + row * bytes_per_head) + b;
    const float kd = f32_from_f16(k_blk->d);
    const float vd = f32_from_f16(v_blk->d);
    const int j = t < 16 ? t : (t - 16);
    const uint8_t k_byte = k_blk->qs[j];
    const uint8_t v_byte = v_blk->qs[j];
    const int kq = (t < 16) ? ((k_byte & 0x0F) - 8) : ((k_byte >> 4) - 8);
    const int vq = (t < 16) ? ((v_byte & 0x0F) - 8) : ((v_byte >> 4) - 8);
    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (b * QK4_0 + t);
    k_scratch[dst_offset] = f16_from_f32((float) kq * kd);
    v_scratch[dst_offset] = f16_from_f32((float) vq * vd);
}

void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
    kv_append_q4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_q4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_q4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_q4 launch");
}

void fwht256_signed_cuda(const float* src, float* dst, int64_t n_rows, bool inverse, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
    fwht256_signed_kernel<<<dim3((unsigned) num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        src, dst, n_rows, 1.0f / 16.0f, inverse ? 1 : 0);
    check("fwht256_signed launch");
}

void kv_append_turbo4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                            int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                            void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_turbo4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK_TURBO4), (unsigned) (n_steps * planes));
    kv_append_turbo4_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_turbo4 launch");
}

void kv_append_turbo4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                           const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                           const KvHostPools* host) {
    kv_append_turbo4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_turbo4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T,
                      const float* K, const float* V, const QsaShapes& s, void* stream, const KvHostPools* host,
                      const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_turbo4");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK_TURBO4));
    cudaStream_t cs = (cudaStream_t) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
        kv_append_turbo4_batch_kernel<<<grid, 32, 0, cs>>>(k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                           (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_turbo4 batch launch");
}

void kv_gather_turbo4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                           const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                           uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_256(s, "kv_gather_turbo4");
    const int blocks_per_head = (int) (s.head_dim / QK_TURBO4);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
    kv_gather_turbo4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_turbo4 launch");
}

}  // namespace strata::kernels
