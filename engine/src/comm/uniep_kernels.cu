// src/comm/uniep_kernels.cu - see uniep_kernels.cuh.
#include "uniep_kernels.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::comm::uniep::gpu {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("uniep: ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kBlk = 36;   // bytes of one 32-value block: 32 int8 + fp32 scale

__device__ __forceinline__ float q8_value(const uint8_t* row, int h) {
    const uint8_t* blk = row + (size_t) (h >> 5) * kBlk;
    const float d = *reinterpret_cast<const float*>(blk + 32);
    return (float) reinterpret_cast<const int8_t*>(blk)[h & 31] * d;
}

// one warp per 32-value block
__global__ void k_quantize_q8(const float* __restrict__ x, int n_rows, int n_embd, uint8_t* __restrict__ q) {
    const int nb = n_embd >> 5;
    const long long blk = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= (long long) n_rows * nb) return;
    const int lane = threadIdx.x & 31;
    const long long row = blk / nb;
    const int b = (int) (blk % nb);
    const float v = x[row * n_embd + (long long) b * 32 + lane];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const int qi = d > 0.0f ? __float2int_rn(v / d) : 0;
    uint8_t* out = q + (size_t) row * nb * kBlk + (size_t) b * kBlk;
    reinterpret_cast<int8_t*>(out)[lane] = (int8_t) qi;
    if (lane == 0) *reinterpret_cast<float*>(out + 32) = d;
}

__global__ void k_gather_rows(const uint32_t* __restrict__ src, const int32_t* __restrict__ idx, int n, int64_t words,
                              uint32_t* __restrict__ dst) {
    const int i = blockIdx.y;
    if (i >= n) return;
    const uint32_t* s = src + (size_t) idx[i] * words;
    uint32_t* d = dst + (size_t) i * words;
    for (int64_t w = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; w < words; w += (int64_t) gridDim.x * blockDim.x) d[w] = s[w];
}

__device__ __forceinline__ void expand_row(const uint8_t* row, int t, uint16_t m, const int32_t* ids, int k, int n_embd,
                                           const float* a, const float* b, float* slot_rows, int h) {
    const float x = q8_value(row, h);
    for (int j = 0; j < k; ++j) {
        if (!((m >> j) & 1u)) continue;
        const int e = ids[(size_t) t * k + j];
        if (e < 0) continue;
        slot_rows[((size_t) t * k + j) * n_embd + h] = __fmaf_rn(a[(size_t) e * n_embd + h], x, b[(size_t) e * n_embd + h]);
    }
}

__global__ void k_expand_slots(const uint8_t* __restrict__ q, const int32_t* __restrict__ tok, const uint16_t* __restrict__ mask,
                               int n, const int32_t* __restrict__ ids, int k, int n_embd, const float* __restrict__ a,
                               const float* __restrict__ b, float* __restrict__ slot_rows) {
    const int i = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || h >= n_embd) return;
    expand_row(q + (size_t) i * (n_embd >> 5) * kBlk, tok[i], mask[i], ids, k, n_embd, a, b, slot_rows, h);
}

__global__ void k_expand_partial(const uint8_t* __restrict__ q, const int32_t* __restrict__ tok,
                                 const uint16_t* __restrict__ mask, int n, const int32_t* __restrict__ ids,
                                 const float* __restrict__ w, int k, int n_embd, const float* __restrict__ a,
                                 const float* __restrict__ b, float* __restrict__ partial) {
    const int i = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || h >= n_embd) return;
    const int t = tok[i];
    const uint16_t m = mask[i];
    const float x = q8_value(q + (size_t) i * (n_embd >> 5) * kBlk, h);
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        if (!((m >> j) & 1u)) continue;
        const int e = ids[(size_t) t * k + j];
        if (e < 0) continue;
        const float r = __fmaf_rn(a[(size_t) e * n_embd + h], x, b[(size_t) e * n_embd + h]);
        acc = __fmaf_rn(w[(size_t) t * k + j], r, acc);
    }
    partial[(size_t) t * n_embd + h] = acc;
}

__global__ void k_combine_fixed(const float* __restrict__ rows, const float* __restrict__ w, const int32_t* __restrict__ ids,
                                int n_tok, int k, int n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || h >= n_embd) return;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        if (ids[(size_t) t * k + j] < 0) continue;
        acc = __fmaf_rn(w[(size_t) t * k + j], rows[((size_t) t * k + j) * n_embd + h], acc);
    }
    y[(size_t) t * n_embd + h] = acc;
}

__global__ void k_combine_rank(const float* __restrict__ partial, int n_rank, int n_tok, int n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || h >= n_embd) return;
    float acc = 0.0f;
    for (int r = 0; r < n_rank; ++r) acc = __fadd_rn(acc, partial[((size_t) r * n_tok + t) * n_embd + h]);
    y[(size_t) t * n_embd + h] = acc;
}

__global__ void k_combine_atomic(const float* __restrict__ rows, const float* __restrict__ w, const int32_t* __restrict__ ids,
                                 int n_tok, int k, int n_embd, float* __restrict__ y) {
    // the slot index is the slowest grid dimension, so blocks of different slots of a token race on the same y element
    const int t = blockIdx.y;
    const int j = blockIdx.z;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok || j >= k || h >= n_embd || ids[(size_t) t * k + j] < 0) return;
    atomicAdd(y + (size_t) t * n_embd + h, w[(size_t) t * k + j] * rows[((size_t) t * k + j) * n_embd + h]);
}

__global__ void k_comm_comp(const DevTask* __restrict__ tasks, int n_tasks, int* cursor, int* flags,
                            const uint8_t* __restrict__ src_q8, int64_t row_bytes, uint8_t* const* link,
                            const int32_t* const* lst_tok, const uint16_t* const* lst_mask, const int32_t* __restrict__ ids,
                            int k, int n_embd, const float* __restrict__ a, const float* __restrict__ b,
                            float* __restrict__ slot_rows) {
    __shared__ int my;
    for (;;) {
        if (threadIdx.x == 0) my = atomicAdd(cursor, 1);
        __syncthreads();
        const int ti = my;
        __syncthreads();   // (every thread has read `my` before thread 0 may overwrite it)
        if (ti >= n_tasks) return;
        const DevTask T = tasks[ti];
        const int c = T.peer;
        if (T.kind == 0) {   // send: the source rows of the destination's tokens into its link, then the flag
            const int64_t words = row_bytes / 4;
            for (int r = 0; r < T.rows; ++r) {
                const int i = T.first + r;
                const uint32_t* s = reinterpret_cast<const uint32_t*>(src_q8 + (size_t) lst_tok[c][i] * row_bytes);
                uint32_t* d = reinterpret_cast<uint32_t*>(link[c] + (size_t) i * row_bytes);
                for (int64_t w = threadIdx.x; w < words; w += blockDim.x) d[w] = s[w];
            }
            __threadfence_system();   // the rows are visible (to another card too, when the link is mapped memory) ...
            __syncthreads();
            if (threadIdx.x == 0) atomicExch(flags + T.flag, 1);   // ... before the flag
            continue;
        }
        if (T.kind == 2) {   // compute remote: wait for the send that fills these rows
            if (threadIdx.x == 0) {
                while (atomicAdd(flags + T.flag, 0) == 0) { }
                __threadfence();
            }
            __syncthreads();
        }
        for (int r = 0; r < T.rows; ++r) {
            const int i = T.first + r;
            const int t = lst_tok[c][i];
            const uint8_t* row = T.kind == 1 ? src_q8 + (size_t) t * row_bytes : link[c] + (size_t) i * row_bytes;
            for (int h = threadIdx.x; h < n_embd; h += blockDim.x)
                expand_row(row, t, lst_mask[c][i], ids, k, n_embd, a, b, slot_rows, h);
        }
        __syncthreads();
    }
}

dim3 grid2(int n_embd, int n, int threads) { return dim3((unsigned) ((n_embd + threads - 1) / threads), (unsigned) n); }

}  // namespace

void quantize_q8(const float* x, int n_rows, int n_embd, uint8_t* q, cudaStream_t s) {
    if (n_rows <= 0) return;
    if (n_embd % 32 != 0) throw std::invalid_argument("uniep::quantize_q8: n_embd must be a multiple of 32");
    const long long blocks = (long long) n_rows * (n_embd / 32);
    k_quantize_q8<<<(unsigned) ((blocks + 7) / 8), 256, 0, s>>>(x, n_rows, n_embd, q);
    check(cudaGetLastError(), "quantize_q8");
}

void gather_rows(const uint8_t* src, const int32_t* idx, int n, int64_t row_bytes, uint8_t* dst, cudaStream_t s) {
    if (n <= 0) return;
    if (row_bytes % 4 != 0) throw std::invalid_argument("uniep::gather_rows: row_bytes must be a multiple of 4");
    const int64_t words = row_bytes / 4;
    const dim3 g((unsigned) std::min<int64_t>(8, (words + 255) / 256), (unsigned) n);
    k_gather_rows<<<g, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(src), idx, n, words, reinterpret_cast<uint32_t*>(dst));
    check(cudaGetLastError(), "gather_rows");
}

void expand_slots(const uint8_t* q, const int32_t* tok, const uint16_t* mask, int n, const int32_t* ids, int k, int n_embd,
                  const float* a, const float* b, float* slot_rows, cudaStream_t s) {
    if (n <= 0) return;
    k_expand_slots<<<grid2(n_embd, n, 256), 256, 0, s>>>(q, tok, mask, n, ids, k, n_embd, a, b, slot_rows);
    check(cudaGetLastError(), "expand_slots");
}

void expand_partial(const uint8_t* q, const int32_t* tok, const uint16_t* mask, int n, const int32_t* ids, const float* w,
                    int k, int n_embd, const float* a, const float* b, float* partial, cudaStream_t s) {
    if (n <= 0) return;
    k_expand_partial<<<grid2(n_embd, n, 256), 256, 0, s>>>(q, tok, mask, n, ids, w, k, n_embd, a, b, partial);
    check(cudaGetLastError(), "expand_partial");
}

void combine_fixed_slot(const float* slot_rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd, float* y,
                        cudaStream_t s) {
    if (n_tok <= 0) return;
    k_combine_fixed<<<grid2(n_embd, n_tok, 256), 256, 0, s>>>(slot_rows, w, ids, n_tok, k, n_embd, y);
    check(cudaGetLastError(), "combine_fixed_slot");
}

void combine_rank_order(const float* partial, int n_rank, int n_tok, int n_embd, float* y, cudaStream_t s) {
    if (n_tok <= 0) return;
    k_combine_rank<<<grid2(n_embd, n_tok, 256), 256, 0, s>>>(partial, n_rank, n_tok, n_embd, y);
    check(cudaGetLastError(), "combine_rank_order");
}

void combine_atomic(const float* slot_rows, const float* w, const int32_t* ids, int n_tok, int k, int n_embd, float* y,
                    cudaStream_t s) {
    if (n_tok <= 0) return;
    const dim3 g((unsigned) ((n_embd + 127) / 128), (unsigned) n_tok, (unsigned) k);
    k_combine_atomic<<<g, 128, 0, s>>>(slot_rows, w, ids, n_tok, k, n_embd, y);
    check(cudaGetLastError(), "combine_atomic");
}

void comm_comp_run(const DevTask* tasks, int n_tasks, int* cursor, int* flags, const uint8_t* src_q8, int64_t row_bytes,
                   uint8_t* const* link, const int32_t* const* lst_tok, const uint16_t* const* lst_mask, const int32_t* ids,
                   int k, int n_embd, const float* a, const float* b, float* slot_rows, int n_blocks, cudaStream_t s) {
    if (n_tasks <= 0) return;
    if (row_bytes % 4 != 0) throw std::invalid_argument("uniep::comm_comp_run: row_bytes must be a multiple of 4");
    k_comm_comp<<<(unsigned) std::max(1, n_blocks), 256, 0, s>>>(tasks, n_tasks, cursor, flags, src_q8, row_bytes, link, lst_tok,
                                                                 lst_mask, ids, k, n_embd, a, b, slot_rows);
    check(cudaGetLastError(), "comm_comp_run");
}

}  // namespace strata::comm::uniep::gpu
