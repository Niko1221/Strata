#include "strata/kernels/ep2_kernels.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void ep2_window_prologue_kernel(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss) {
    *d_win_gen = (*d_win_gen) + 1u;
    if (d_miss_seq != nullptr) *d_miss_seq = 0u;
    if (d_has_miss != nullptr) *d_has_miss = 0u;
}

__global__ void __launch_bounds__(256)
ep2_allreduce_f32_kernel(float* __restrict__ x, int n_floats, float* __restrict__ peer_buf,
                         const float* __restrict__ local_buf, int stride_floats,
                         uint32_t* __restrict__ peer_flag, const uint32_t* __restrict__ local_flag,
                         uint32_t* __restrict__ err_flag, const uint32_t* __restrict__ d_win_gen,
                         uint32_t step, int rank, unsigned long long timeout_cycles,
                         unsigned long long* __restrict__ spin_cycles) {
    if (*(volatile const uint32_t*) err_flag != 0u) return;
    const uint32_t tag = (*d_win_gen) * 256u + step + 1u;
    const uint32_t slot = step & 1u;
    const int n4 = n_floats >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* p4 = reinterpret_cast<float4*>(peer_buf + (size_t) slot * (size_t) stride_floats);
    for (int i = threadIdx.x; i < n4; i += 256) p4[i] = x4[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot) = tag;
        const unsigned long long t0 = (timeout_cycles || spin_cycles != nullptr) ? clock64() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) (local_flag + slot) < tag) {
            if ((++it & 1023u) == 0u) {
                if (*(volatile const uint32_t*) err_flag != 0u) break;
                if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                    *(volatile uint32_t*) err_flag = 1u;
                    __threadfence_system();
                    break;
                }
            }
        }
        if (spin_cycles != nullptr) *spin_cycles += (unsigned long long) (clock64() - t0);
    }
    __syncthreads();
    if (*(volatile const uint32_t*) err_flag != 0u) return;
    const float* lsrc = local_buf + (size_t) slot * (size_t) stride_floats;
    float4* x4_out = reinterpret_cast<float4*>(x);
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float4 a = x4[i];
        const int base = i << 2;
        const float b0 = __ldcv(lsrc + base + 0);
        const float b1 = __ldcv(lsrc + base + 1);
        const float b2 = __ldcv(lsrc + base + 2);
        const float b3 = __ldcv(lsrc + base + 3);
        x4_out[i] = rank == 0
                        ? make_float4(a.x + b0, a.y + b1, a.z + b2, a.w + b3)
                        : make_float4(b0 + a.x, b1 + a.y, b2 + a.z, b3 + a.w);
    }
}

__global__ void __launch_bounds__(256)
ep2_miss_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                        const int32_t* __restrict__ res_union_layer, int n_expert,
                        int n_tok, int n_embd, int k, int layer,
                        float* __restrict__ m_x, int32_t* __restrict__ m_ids,
                        int32_t* __restrict__ m_miss_layer, uint32_t* __restrict__ m_miss_seq,
                        uint32_t* __restrict__ d_miss_seq, uint32_t* __restrict__ d_has_miss,
                        unsigned long long* __restrict__ d_miss_layers) {
    __shared__ int s_any;
    if (threadIdx.x == 0) s_any = 0;
    __syncthreads();
    const int n_ids = n_tok * k;
    for (int i = threadIdx.x; i < n_ids; i += 256) {
        const int id = ids[i];
        if (id >= 0 && id < n_expert && res_union_layer[id] < 0) atomicOr(&s_any, 1);
    }
    __syncthreads();
    if (s_any == 0) {
        if (threadIdx.x == 0) *d_has_miss = 0u;
        return;
    }
    const int n_x = n_tok * n_embd;
    for (int i = threadIdx.x; i < n_x; i += 256) ((volatile float*) m_x)[i] = x[i];
    for (int i = threadIdx.x; i < n_ids; i += 256) ((volatile int32_t*) m_ids)[i] = ids[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t seq = (*d_miss_seq) + 1u;
        *d_miss_seq = seq;
        *d_has_miss = seq;
        if (d_miss_layers != nullptr) *d_miss_layers = (*d_miss_layers) + 1ull;
        *(volatile int32_t*) m_miss_layer = layer;
        __threadfence_system();
        *(volatile uint32_t*) m_miss_seq = seq;
    }
}

__global__ void ep2_wait_miss_ack_kernel(const uint32_t* __restrict__ d_has_miss,
                                         const uint32_t* __restrict__ m_miss_ack,
                                         uint32_t* __restrict__ err_flag,
                                         unsigned long long timeout_cycles,
                                         unsigned long long* __restrict__ spin_cycles) {
    const uint32_t want = *d_has_miss;
    if (want == 0u || *(volatile const uint32_t*) err_flag != 0u) return;
    const unsigned long long t0 = (timeout_cycles || spin_cycles != nullptr) ? clock64() : 0ull;
    unsigned it = 0;
    while (*(volatile const uint32_t*) m_miss_ack < want) {
        if ((++it & 1023u) == 0u) {
            if (*(volatile const uint32_t*) err_flag != 0u) break;
            if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                *(volatile uint32_t*) err_flag = 2u;
                __threadfence_system();
                break;
            }
        }
    }
    if (spin_cycles != nullptr) *spin_cycles += (unsigned long long) (clock64() - t0);
    __threadfence_system();
}

__global__ void __launch_bounds__(256)
ep2_moe_combine_local_kernel(const float* __restrict__ hit_out, const int32_t* __restrict__ p_dst,
                             const int32_t* __restrict__ p_count_entries, const float* __restrict__ weights,
                             const float* __restrict__ shared, float* __restrict__ bo_out,
                             int n_embd, int k, const float* __restrict__ m_ymiss,
                             const int32_t* __restrict__ ids, const int32_t* __restrict__ res_union_layer,
                             int n_expert, const uint32_t* __restrict__ d_has_miss,
                             unsigned long long* __restrict__ d_hit_count) {
    __shared__ uint8_t s_hit[16];
    const int t = (int) blockIdx.y;
    const int col = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int cnt = *p_count_entries;
    if ((int) threadIdx.x < k) s_hit[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) {
        const int e = p_dst[i];
        if (e >= t * k && e < (t + 1) * k) s_hit[e - t * k] = 1;
    }
    if (t == 0 && blockIdx.x == 0 && threadIdx.x == 0 && d_hit_count != nullptr) {
        *d_hit_count = (*d_hit_count) + (unsigned long long) cnt;
    }
    __syncthreads();
    if (col >= n_embd) return;
    const bool has_miss = (d_has_miss != nullptr) && (*d_has_miss != 0u);
    float acc = shared[(size_t) t * (size_t) n_embd + col];
    for (int j = 0; j < k; ++j) {
        const int slot = t * k + j;
        if (s_hit[j]) {
            acc += weights[slot] * hit_out[(size_t) slot * (size_t) n_embd + col];
        } else if (has_miss) {
            const int id = ids[slot];
            if (id >= 0 && id < n_expert && res_union_layer[id] < 0) {
                acc += weights[slot] * __ldcv(m_ymiss + (size_t) slot * (size_t) n_embd + col);
            }
        }
    }
    bo_out[(size_t) t * (size_t) n_embd + col] = acc;
}

__global__ void ep2_head_push_argmax_kernel(const float* __restrict__ max_val, const int32_t* __restrict__ max_idx,
                                            int n_tok, float* __restrict__ peer_val_buf,
                                            int32_t* __restrict__ peer_idx_buf, uint32_t* __restrict__ peer_flag,
                                            const uint32_t* __restrict__ d_win_gen) {
    const int tid = (int) threadIdx.x;
    if (tid < n_tok) {
        peer_val_buf[tid] = max_val[tid];
        peer_idx_buf[tid] = max_idx[tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) peer_flag = (*d_win_gen) * 256u + 200u;
    }
}

__global__ void ep2_head_wait_argmax_kernel(const uint32_t* __restrict__ local_flag,
                                            uint32_t* __restrict__ err_flag,
                                            const uint32_t* __restrict__ d_win_gen,
                                            unsigned long long timeout_cycles,
                                            unsigned long long* __restrict__ spin_cycles) {
    if (*(volatile const uint32_t*) err_flag != 0u) return;
    const uint32_t tag = (*d_win_gen) * 256u + 200u;
    const unsigned long long t0 = (timeout_cycles || spin_cycles != nullptr) ? clock64() : 0ull;
    unsigned it = 0;
    while (*(volatile const uint32_t*) local_flag < tag) {
        if ((++it & 1023u) == 0u) {
            if (*(volatile const uint32_t*) err_flag != 0u) break;
            if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                *(volatile uint32_t*) err_flag = 3u;
                __threadfence_system();
                break;
            }
        }
    }
    if (spin_cycles != nullptr) *spin_cycles += (unsigned long long) (clock64() - t0);
    __threadfence_system();
}

__global__ void ep2_signal_done_kernel(uint32_t* __restrict__ m_win_done) {
    __threadfence_system();
    *(volatile uint32_t*) m_win_done = 1u;
}

__global__ void __launch_bounds__(256)
ep2_copy_kv_head_bytes_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                              int64_t head_stride_bytes, int head_idx, bool pack_to_single) {
    const int64_t p = (int64_t) blockIdx.y;
    const int64_t off_single = p * head_stride_bytes;
    const int64_t off_dual = (p * 2 + (int64_t) head_idx) * head_stride_bytes;
    uint8_t* d = dst + (pack_to_single ? off_single : off_dual);
    const uint8_t* s = src + (pack_to_single ? off_dual : off_single);
    const int64_t tid = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * 256;
    if ((head_stride_bytes & 15) == 0) {
        const int64_t n16 = head_stride_bytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(d);
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        for (int64_t i = tid; i < n16; i += stride) d4[i] = s4[i];
    } else {
        for (int64_t i = tid; i < head_stride_bytes; i += stride) d[i] = s[i];
    }
}

}  // namespace

void ep2_window_prologue(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss, void* stream) {
    ep2_window_prologue_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_win_gen, d_miss_seq, d_has_miss);
    check("ep2_window_prologue");
}

void ep2_allreduce_f32(float* x, int n_floats, float* peer_buf, const float* local_buf, int stride_floats,
                       uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                       const uint32_t* d_win_gen, uint32_t step, int rank, unsigned long long timeout_cycles,
                       void* stream, unsigned long long* spin_cycles) {
    if (n_floats <= 0 || (n_floats & 3) != 0) {
        std::fprintf(stderr, "ep2_allreduce_f32: n_floats (%d) must be positive multiple of 4\n", n_floats);
        std::exit(1);
    }
    ep2_allreduce_f32_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        x, n_floats, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag,
        d_win_gen, step, rank, timeout_cycles, spin_cycles);
    check("ep2_allreduce_f32");
}

void ep2_miss_publish(const float* x, const int32_t* ids, const int32_t* res_union_layer, int n_expert,
                      int n_tok, int n_embd, int k, int layer, float* m_x, int32_t* m_ids,
                      int32_t* m_miss_layer, uint32_t* m_miss_seq, uint32_t* d_miss_seq, uint32_t* d_has_miss,
                      unsigned long long* d_miss_layers, void* stream) {
    ep2_miss_publish_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        x, ids, res_union_layer, n_expert, n_tok, n_embd, k, layer,
        m_x, m_ids, m_miss_layer, m_miss_seq, d_miss_seq, d_has_miss, d_miss_layers);
    check("ep2_miss_publish");
}

void ep2_wait_miss_ack(const uint32_t* d_has_miss, const uint32_t* m_miss_ack, uint32_t* err_flag,
                       unsigned long long timeout_cycles, void* stream,
                       unsigned long long* spin_cycles) {
    ep2_wait_miss_ack_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_has_miss, m_miss_ack, err_flag, timeout_cycles,
                                                                spin_cycles);
    check("ep2_wait_miss_ack");
}

void ep2_moe_combine_local(const float* hit_out, const int32_t* p_dst, const int32_t* p_count_entries,
                           const float* weights, const float* shared, float* bo_out, int n_tok, int n_embd, int k,
                           const float* m_ymiss, const int32_t* ids, const int32_t* res_union_layer, int n_expert,
                           const uint32_t* d_has_miss, unsigned long long* d_hit_count, void* stream) {
    if (k < 1 || k > 16 || n_tok < 1 || n_embd <= 0) {
        std::fprintf(stderr, "ep2_moe_combine_local: invalid args\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) n_tok);
    ep2_moe_combine_local_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        hit_out, p_dst, p_count_entries, weights, shared, bo_out, n_embd, k,
        m_ymiss, ids, res_union_layer, n_expert, d_has_miss, d_hit_count);
    check("ep2_moe_combine_local");
}

void ep2_head_push_argmax(const float* max_val, const int32_t* max_idx, int n_tok,
                          float* peer_val_buf, int32_t* peer_idx_buf, uint32_t* peer_flag,
                          const uint32_t* d_win_gen, void* stream) {
    ep2_head_push_argmax_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        max_val, max_idx, n_tok, peer_val_buf, peer_idx_buf, peer_flag, d_win_gen);
    check("ep2_head_push_argmax");
}

void ep2_head_wait_argmax(const uint32_t* local_flag, uint32_t* err_flag, const uint32_t* d_win_gen,
                          unsigned long long timeout_cycles, void* stream,
                          unsigned long long* spin_cycles) {
    ep2_head_wait_argmax_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(local_flag, err_flag, d_win_gen, timeout_cycles,
                                                                    spin_cycles);
    check("ep2_head_wait_argmax");
}

void ep2_signal_done(uint32_t* m_win_done, void* stream) {
    ep2_signal_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(m_win_done);
    check("ep2_signal_done");
}

void ep2_copy_kv_head_bytes(uint8_t* dst, const uint8_t* src, int64_t n_pages, int64_t head_stride_bytes,
                            int head_idx, bool pack_to_single, void* stream) {
    if (n_pages <= 0 || head_stride_bytes <= 0) return;
    const unsigned bx = (unsigned) ((head_stride_bytes + 4095) / 4096);
    const dim3 grid(bx < 16u ? bx : 16u, (unsigned) n_pages);
    ep2_copy_kv_head_bytes_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        dst, src, head_stride_bytes, head_idx, pack_to_single);
    check("ep2_copy_kv_head_bytes");
}

__global__ void ep2_scatter_rows_f32_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                            int dst_off, int slice_rows, int dst_stride) {
    const int t = (int) blockIdx.y;
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < slice_rows) {
        dst[(size_t) t * (size_t) dst_stride + (size_t) (dst_off + r)] = src[(size_t) t * (size_t) slice_rows + (size_t) r];
    }
}

void ep2_scatter_rows_f32(const float* src, float* dst, int dst_off, int slice_rows, int dst_stride, int T,
                          void* stream) {
    if (T <= 0 || slice_rows <= 0) return;
    const dim3 grid((unsigned) ((slice_rows + 255) / 256), (unsigned) T);
    ep2_scatter_rows_f32_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(src, dst, dst_off, slice_rows, dst_stride);
    check("ep2_scatter_rows_f32");
}

__global__ void ep2_scatter_cols_f16_vec4_kernel(const uint64_t* __restrict__ src, uint64_t* __restrict__ dst,
                                                 int rows, int src_stride4, int dst_stride4,
                                                 int src_col_off4, int dst_col_off4, int cols4) {
    const int r = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < rows && c < cols4) {
        dst[(size_t) r * (size_t) dst_stride4 + (size_t) (dst_col_off4 + c)] =
            src[(size_t) r * (size_t) src_stride4 + (size_t) (src_col_off4 + c)];
    }
}

__global__ void ep2_scatter_cols_f16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                            int rows, int src_stride, int dst_stride,
                                            int src_col_off, int dst_col_off, int cols) {
    const int r = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < rows && c < cols) {
        dst[(size_t) r * (size_t) dst_stride + (size_t) (dst_col_off + c)] =
            src[(size_t) r * (size_t) src_stride + (size_t) (src_col_off + c)];
    }
}

void ep2_scatter_cols_f16(const uint16_t* src, uint16_t* dst, int rows, int src_stride, int dst_stride,
                          int src_col_off, int dst_col_off, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((src_stride & 3) == 0 && (dst_stride & 3) == 0 &&
        (src_col_off & 3) == 0 && (dst_col_off & 3) == 0 && (cols & 3) == 0) {
        const int cols4 = cols >> 2;
        const dim3 grid((unsigned) ((cols4 + 255) / 256), (unsigned) rows);
        ep2_scatter_cols_f16_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const uint64_t*>(src), reinterpret_cast<uint64_t*>(dst),
            rows, src_stride >> 2, dst_stride >> 2, src_col_off >> 2, dst_col_off >> 2, cols4);
    } else {
        const dim3 grid((unsigned) ((cols + 255) / 256), (unsigned) rows);
        ep2_scatter_cols_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            src, dst, rows, src_stride, dst_stride, src_col_off, dst_col_off, cols);
    }
    check("ep2_scatter_cols_f16");
}

}  // namespace strata::kernels
