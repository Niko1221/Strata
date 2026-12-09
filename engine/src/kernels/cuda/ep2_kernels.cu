#include "strata/kernels/ep2_kernels.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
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
ep2_prologue_copy_kernel(uint32_t* __restrict__ d_win_gen, uint32_t* __restrict__ d_miss_seq,
                         uint32_t* __restrict__ d_has_miss,
                         int32_t* __restrict__ tok, const int32_t* __restrict__ m_tok, int n_tok,
                         int32_t* __restrict__ step, const int32_t* __restrict__ m_step, int n_step,
                         int32_t* __restrict__ pos, const int32_t* __restrict__ m_pos, int n_pos) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        *d_win_gen = (*d_win_gen) + 1u;
        if (d_miss_seq != nullptr) *d_miss_seq = 0u;
        if (d_has_miss != nullptr) *d_has_miss = 0u;
    }
    const int total = n_tok + n_step + n_pos;
    for (int i = tid; i < total; i += 256) {
        if (i < n_tok) {
            tok[i] = *(volatile const int32_t*) (m_tok + i);
        } else if (i < n_tok + n_step) {
            const int j = i - n_tok;
            step[j] = *(volatile const int32_t*) (m_step + j);
        } else {
            const int j = i - n_tok - n_step;
            pos[j] = *(volatile const int32_t*) (m_pos + j);
        }
    }
}

__global__ void __launch_bounds__(256)
ep2_allreduce_f32_kernel(float* __restrict__ x, int n_floats, float* __restrict__ peer_buf,
                         const float* __restrict__ local_buf, int stride_floats,
                         uint32_t* __restrict__ peer_flag, const uint32_t* __restrict__ local_flag,
                         uint32_t* __restrict__ err_flag, const uint32_t* __restrict__ d_win_gen,
                         uint32_t step, int rank, unsigned long long timeout_cycles,
                         unsigned long long* __restrict__ spin_cycles) {
    __shared__ int s_err;
    if (threadIdx.x == 0) s_err = 0;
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
                if (*(volatile const uint32_t*) err_flag != 0u) {
                    s_err = 1;
                    break;
                }
                if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                    *(volatile uint32_t*) err_flag = 1u;
                    __threadfence_system();
                    s_err = 1;
                    break;
                }
            }
        }
        if (spin_cycles != nullptr) *spin_cycles += (unsigned long long) (clock64() - t0);
    }
    __syncthreads();
    if (s_err != 0) return;
    const float4* l4 = reinterpret_cast<const float4*>(local_buf + (size_t) slot * (size_t) stride_floats);
    float4* x4_out = reinterpret_cast<float4*>(x);
    for (int i = threadIdx.x; i < n4; i += 256) {
        const float4 a = x4[i];
        const float4 b = __ldcv(l4 + i);
        x4_out[i] = rank == 0
                        ? make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w)
                        : make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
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
    if (want == 0u) return;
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

__global__ void __launch_bounds__(32)
ep2_head_wait_merge_done_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                const float* __restrict__ local_v1, const int32_t* __restrict__ local_i1,
                                int n_tok, int32_t* __restrict__ m_out, uint32_t* __restrict__ m_win_done,
                                const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ err_flag,
                                const uint32_t* __restrict__ d_win_gen, unsigned long long timeout_cycles,
                                unsigned long long* __restrict__ spin_cycles) {
    __shared__ int s_err;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        s_err = 0;
        const uint32_t tag = (*d_win_gen) * 256u + 200u;
        const unsigned long long t0 = (timeout_cycles || spin_cycles != nullptr) ? clock64() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) local_flag < tag) {
            if ((++it & 1023u) == 0u) {
                if (*(volatile const uint32_t*) err_flag != 0u) {
                    s_err = 1;
                    break;
                }
                if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                    *(volatile uint32_t*) err_flag = 3u;
                    __threadfence_system();
                    s_err = 1;
                    break;
                }
            }
        }
        if (spin_cycles != nullptr) *spin_cycles += (unsigned long long) (clock64() - t0);
    }
    __syncthreads();
    if (s_err == 0 && tid < n_tok) {
        const float a = v0[tid];
        const float b = __ldcv(local_v1 + tid);
        const float ninf = __int_as_float(0xff800000);
        int32_t pick = 0;
        if ((a > ninf) || (b > ninf)) {
            pick = (b > a) ? __ldcv(local_i1 + tid) : i0[tid];
        }
        *(volatile int32_t*) (m_out + tid) = pick;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) m_win_done = 1u;
    }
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

void ep2_prologue_copy(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss,
                       int32_t* tok, const int32_t* m_tok, int n_tok,
                       int32_t* step, const int32_t* m_step, int n_step,
                       int32_t* pos, const int32_t* m_pos, int n_pos, void* stream) {
    ep2_prologue_copy_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        d_win_gen, d_miss_seq, d_has_miss, tok, m_tok, n_tok, step, m_step, n_step, pos, m_pos, n_pos);
    check("ep2_prologue_copy");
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

void ep2_head_wait_merge_done(const float* v0, const int32_t* i0,
                              const float* local_v1, const int32_t* local_i1,
                              int n_tok, int32_t* m_out, uint32_t* m_win_done,
                              const uint32_t* local_flag, uint32_t* err_flag,
                              const uint32_t* d_win_gen, unsigned long long timeout_cycles,
                              void* stream, unsigned long long* spin_cycles) {
    ep2_head_wait_merge_done_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        v0, i0, local_v1, local_i1, n_tok, m_out, m_win_done, local_flag, err_flag, d_win_gen,
        timeout_cycles, spin_cycles);
    check("ep2_head_wait_merge_done");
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

struct Ep2Q81Block {
    half2 ds;
    int8_t qs[32];
};

__global__ void __launch_bounds__(256)
ep2_qsa_gate_quantize_q8_1_kernel(const float* __restrict__ attn, const float* __restrict__ q_full,
                                  Ep2Q81Block* __restrict__ xq_out, int total_blocks, int head_dim) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int blk = (int) blockIdx.x * 8 + warp;
    if (blk >= total_blocks) return;
    const int elem = blk * 32 + lane;
    const int head = elem / head_dim;
    const int ch = elem - head * head_dim;
    const float raw = q_full[(size_t) head * (size_t) (2 * head_dim) + (size_t) (head_dim + ch)];
    const float xi = attn[elem] * (1.0f / (1.0f + expf(-raw)));
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    xq_out[blk].qs[lane] = q;
    if (lane == 0) xq_out[blk].ds = q8_1_ds(d, sum);
}

void ep2_qsa_gate_quantize_q8_1(const float* attn, const float* q_full, void* xq_out,
                                int n_tok, int n_head, int head_dim, void* stream) {
    const int total_elems = n_tok * n_head * head_dim;
    if (total_elems <= 0 || (head_dim & 31) != 0) {
        std::fprintf(stderr, "ep2_qsa_gate_quantize_q8_1: invalid shape (%d, %d, %d)\n", n_tok, n_head, head_dim);
        std::exit(1);
    }
    const int total_blocks = total_elems >> 5;
    const unsigned grid = (unsigned) ((total_blocks + 7) / 8);
    ep2_qsa_gate_quantize_q8_1_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        attn, q_full, static_cast<Ep2Q81Block*>(xq_out), total_blocks, head_dim);
    check("ep2_qsa_gate_quantize_q8_1");
}

__global__ void __launch_bounds__(256)
ep2_route_plan_publish_256x8_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                    float* __restrict__ weights, int n_tok,
                                    const int32_t* __restrict__ res_layer, const uint8_t* cache_base,
                                    const unsigned long long* slot_off, long long blob,
                                    int32_t* __restrict__ pl, long long capx,
                                    const float* __restrict__ x, const int32_t* __restrict__ res_union_layer,
                                    int n_embd, int layer,
                                    float* __restrict__ m_x, int32_t* __restrict__ m_ids,
                                    int32_t* __restrict__ m_miss_layer, uint32_t* __restrict__ m_miss_seq,
                                    uint32_t* __restrict__ d_miss_seq, uint32_t* __restrict__ d_has_miss,
                                    unsigned long long* __restrict__ d_miss_layers) {
    constexpr int NE = 256;
    constexpr int K = 8;
    constexpr int V = NE / 32;
    __shared__ int32_t s_raw_ids[64];
    __shared__ int32_t s_hit_ids[64];
    __shared__ int32_t s_excl[64];
    __shared__ int32_t s_wsum[2];
    __shared__ uint32_t s_tok_miss_mask;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid == 0) s_tok_miss_mask = 0u;

    // 1. Top-8 router logits -> ids, weights, s_raw_ids (matches route_topk_logits<256, 8> bit-for-bit).
    if (warp < n_tok) {
        const float* lg = logits + (size_t) warp * NE;
        int32_t* id_out = ids + (size_t) warp * K;
        float* w_out = weights + (size_t) warp * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = lg[lane + i * 32];
            if (__isnanf(values[i])) values[i] = -FLT_MAX;
        }
        float sel_logit = -FLT_MAX;
        float top0_logit = -FLT_MAX;
#pragma unroll
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) {
                    best = values[i];
                    expert = lane + i * 32;
                }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) {
                    best = other;
                    expert = other_id;
                }
            }
            if (rank == 0) top0_logit = best;
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    if (lane + i * 32 == expert) values[i] = -INFINITY;
                }
                id_out[rank] = expert;
                s_raw_ids[warp * K + rank] = expert;
            }
            if (rank == lane) sel_logit = best;
        }
        const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
        float selected_sum = w_raw;
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
        selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
        if (lane < K) w_out[lane] = w_raw / selected_sum;
    }
    __syncthreads();

    // 2. Partial-residency device hits plan (Pascal sm_61 native, no __match_any_sync) + union-miss scan.
    const int n = n_tok * K;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < 64) {
        if (tid < n) {
            eid = s_raw_ids[tid];
            slot = (eid >= 0 && eid < NE) ? res_layer[eid] : -1;
            s_hit_ids[tid] = (slot >= 0) ? eid : -1;
            if (res_union_layer != nullptr && eid >= 0 && eid < NE && res_union_layer[eid] < 0) {
                atomicOr(&s_tok_miss_mask, 1u << (tid >> 3));
            }
        } else {
            s_hit_ids[tid] = -1;
        }
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    bool is_first = false;
    if (tid < 64) {
        if (hit) {
            for (int j = 0; j < n; ++j) {
                if (s_hit_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        is_first = (hit && first_j == tid);
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
        int pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();

    if (tid < 64) {
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if (is_first) {
            const int tot = s_excl[tid] + (warp == 1 ? s_wsum[0] : 0);
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (hit) {
            const int fj_tot = s_excl[first_j] + ((first_j >> 5) == 1 ? s_wsum[0] : 0);
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid >> 3;
        }
        if (tid == 0) {
            const int tot = s_wsum[0] + s_wsum[1];
            const int groups = tot & 0xffff;
            const int entries = tot >> 16;
            start[groups] = entries;
            start2[0] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
        }
    }

    // 3. Rank-0 sparse CPU miss publish (overlaps CPU miss dispatch with shared expert + GPU hits).
    if (m_miss_seq != nullptr) {
        const uint32_t miss_mask = s_tok_miss_mask;
        if (miss_mask == 0u) {
            if (tid == 0) *d_has_miss = 0u;
        } else {
            const int emb4 = n_embd >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* mx4 = reinterpret_cast<float4*>(m_x);
            for (int t = 0; t < n_tok; ++t) {
                if ((miss_mask & (1u << t)) == 0u) continue;
                const size_t base4 = (size_t) t * (size_t) emb4;
                for (int i = tid; i < emb4; i += 256) mx4[base4 + i] = x4[base4 + i];
            }
            if (tid < n) ((volatile int32_t*) m_ids)[tid] = s_raw_ids[tid];
            __syncthreads();
            if (tid == 0) {
                const uint32_t seq = (*d_miss_seq) + 1u;
                *d_miss_seq = seq;
                *d_has_miss = seq;
                if (d_miss_layers != nullptr) *d_miss_layers = (*d_miss_layers) + 1ull;
                *(volatile int32_t*) m_miss_layer = layer;
                __threadfence_system();
                *(volatile uint32_t*) m_miss_seq = seq;
            }
        }
    }
}

void ep2_route_plan_publish_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                                  const int32_t* res_layer, const uint8_t* cache_base,
                                  const unsigned long long* slot_off, long long blob,
                                  int32_t* plan, long long capx,
                                  const float* x, const int32_t* res_union_layer, int n_embd, int layer,
                                  float* m_x, int32_t* m_ids, int32_t* m_miss_layer, uint32_t* m_miss_seq,
                                  uint32_t* d_miss_seq, uint32_t* d_has_miss,
                                  unsigned long long* d_miss_layers, void* stream) {
    if (n_tok < 1 || n_tok > 8 || (n_embd & 3) != 0) {
        std::fprintf(stderr, "ep2_route_plan_publish_256x8: invalid n_tok=%d n_embd=%d\n", n_tok, n_embd);
        std::exit(1);
    }
    ep2_route_plan_publish_256x8_kernel<<<1, dim3(32, 8), 0, (cudaStream_t) stream>>>(
        logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx,
        x, res_union_layer, n_embd, layer, m_x, m_ids, m_miss_layer, m_miss_seq,
        d_miss_seq, d_has_miss, d_miss_layers);
    check("ep2_route_plan_publish_256x8");
}

template <int MAX_V4>
__global__ void __launch_bounds__(256)
ep2_moe_combine_allreduce_kernel(const float* __restrict__ hit_out, const int32_t* __restrict__ p_dst,
                                 const int32_t* __restrict__ p_count_entries, const float* __restrict__ weights,
                                 const float* __restrict__ shared, const float* __restrict__ sh_g,
                                 float* __restrict__ bo_out, int n_tok, int n_embd, int k,
                                 const float* __restrict__ m_ymiss, const int32_t* __restrict__ ids,
                                 const int32_t* __restrict__ res_union_layer, int n_expert,
                                 const uint32_t* __restrict__ d_has_miss, const uint32_t* __restrict__ m_miss_ack,
                                 unsigned long long* __restrict__ d_hit_count,
                                 float* __restrict__ peer_buf, const float* __restrict__ local_buf, int stride_floats,
                                 uint32_t* __restrict__ peer_flag, const uint32_t* __restrict__ local_flag,
                                 uint32_t* __restrict__ err_flag, const uint32_t* __restrict__ d_win_gen,
                                 uint32_t step, int rank, unsigned long long timeout_cycles,
                                 unsigned long long* __restrict__ spin_miss_cycles,
                                 unsigned long long* __restrict__ spin_ar_cycles) {
    __shared__ uint8_t s_hit[64];
    __shared__ uint8_t s_miss[64];
    __shared__ float s_w[64];
    __shared__ float s_sh_scale[8];
    __shared__ int s_has_miss;
    __shared__ int s_err;

    const int tid = (int) threadIdx.x;
    const int n_entries = n_tok * k;
    const int cnt = *p_count_entries;
    if (tid == 0) {
        s_err = 0;
        s_has_miss = (d_has_miss != nullptr && *d_has_miss != 0u) ? 1 : 0;
        if (d_hit_count != nullptr) *d_hit_count = (*d_hit_count) + (unsigned long long) cnt;
    }
    if (tid < n_entries) {
        s_hit[tid] = 0;
        s_miss[tid] = 0;
        s_w[tid] = weights[tid];
    }
    if (tid < n_tok) {
        s_sh_scale[tid] = (sh_g != nullptr) ? __fdividef(1.0f, 1.0f + __expf(-sh_g[tid])) : 1.0f;
    }
    __syncthreads();

    for (int i = tid; i < cnt; i += 256) {
        const int e = p_dst[i];
        if (e >= 0 && e < n_entries) s_hit[e] = 1;
    }
    if (s_has_miss && res_union_layer != nullptr && tid < n_entries) {
        const int id = ids[tid];
        if (id >= 0 && id < n_expert && res_union_layer[id] < 0) s_miss[tid] = 1;
    }
    if (tid == 0 && s_has_miss) {
        const uint32_t want = *d_has_miss;
        const unsigned long long t0 = (timeout_cycles || spin_miss_cycles != nullptr) ? clock64() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) m_miss_ack < want) {
            if ((++it & 1023u) == 0u) {
                if (*(volatile const uint32_t*) err_flag != 0u) {
                    s_err = 1;
                    break;
                }
                if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                    *(volatile uint32_t*) err_flag = 2u;
                    __threadfence_system();
                    s_err = 1;
                    break;
                }
            }
        }
        if (spin_miss_cycles != nullptr) *spin_miss_cycles += (unsigned long long) (clock64() - t0);
        __threadfence_system();
    }
    __syncthreads();
    if (s_err != 0) return;

    const int emb4 = n_embd >> 2;
    const int n4 = n_tok * emb4;
    const uint32_t tag = (*d_win_gen) * 256u + step + 1u;
    const uint32_t slot_ar = step & 1u;
    float4* p4 = reinterpret_cast<float4*>(peer_buf + (size_t) slot_ar * (size_t) stride_floats);
    const float4* sh4 = reinterpret_cast<const float4*>(shared);
    const float4* hit4 = reinterpret_cast<const float4*>(hit_out);
    const float4* ym4 = reinterpret_cast<const float4*>(m_ymiss);
    const bool scale_sh = (sh_g != nullptr);

    float4 acc[MAX_V4];
    int idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const int t = i / emb4;
        const int c4 = i - t * emb4;
        float4 a = sh4[i];
        if (scale_sh) {
            const float gs = s_sh_scale[t];
            a.x *= gs;
            a.y *= gs;
            a.z *= gs;
            a.w *= gs;
        }
        const int base_e = t * k;
        for (int j = 0; j < k; ++j) {
            const int e = base_e + j;
            if (s_hit[e]) {
                const float wj = s_w[e];
                const float4 h = hit4[(size_t) e * (size_t) emb4 + (size_t) c4];
                a.x += wj * h.x;
                a.y += wj * h.y;
                a.z += wj * h.z;
                a.w += wj * h.w;
            } else if (s_miss[e]) {
                const float wj = s_w[e];
                const float4 m = __ldcv(ym4 + (size_t) e * (size_t) emb4 + (size_t) c4);
                a.x += wj * m.x;
                a.y += wj * m.y;
                a.z += wj * m.z;
                a.w += wj * m.w;
            }
        }
        acc[idx] = a;
        p4[i] = a;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot_ar) = tag;
        const unsigned long long t0 = (timeout_cycles || spin_ar_cycles != nullptr) ? clock64() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) (local_flag + slot_ar) < tag) {
            if ((++it & 1023u) == 0u) {
                if (*(volatile const uint32_t*) err_flag != 0u) {
                    s_err = 1;
                    break;
                }
                if (timeout_cycles && (unsigned long long) (clock64() - t0) > timeout_cycles) {
                    *(volatile uint32_t*) err_flag = 1u;
                    __threadfence_system();
                    s_err = 1;
                    break;
                }
            }
        }
        if (spin_ar_cycles != nullptr) *spin_ar_cycles += (unsigned long long) (clock64() - t0);
    }
    __syncthreads();
    if (s_err != 0) return;

    const float4* l4 = reinterpret_cast<const float4*>(local_buf + (size_t) slot_ar * (size_t) stride_floats);
    float4* bo4 = reinterpret_cast<float4*>(bo_out);
    idx = 0;
    for (int i = tid; i < n4; i += 256, ++idx) {
        const float4 a = acc[idx];
        const float4 b = __ldcv(l4 + i);
        bo4[i] = rank == 0
                     ? make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w)
                     : make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
}

void ep2_moe_combine_allreduce(const float* hit_out, const int32_t* p_dst, const int32_t* p_count_entries,
                               const float* weights, const float* shared, const float* sh_g,
                               float* bo_out, int n_tok, int n_embd, int k,
                               const float* m_ymiss, const int32_t* ids, const int32_t* res_union_layer,
                               int n_expert, const uint32_t* d_has_miss, const uint32_t* m_miss_ack,
                               unsigned long long* d_hit_count,
                               float* peer_buf, const float* local_buf, int stride_floats,
                               uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                               const uint32_t* d_win_gen, uint32_t step, int rank,
                               unsigned long long timeout_cycles, void* stream,
                               unsigned long long* spin_miss_cycles,
                               unsigned long long* spin_ar_cycles) {
    const int n4 = (n_tok * n_embd) >> 2;
    const int iters = (n4 + 255) / 256;
    if (n_tok < 1 || n_tok > 8 || k < 1 || k > 8 || n_tok * k > 64 || (n_embd & 3) != 0 || iters > 16) {
        std::fprintf(stderr, "ep2_moe_combine_allreduce: invalid shape (T=%d N=%d K=%d iters=%d)\n",
                     n_tok, n_embd, k, iters);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    if (iters <= 4) {
        ep2_moe_combine_allreduce_kernel<4><<<1, 256, 0, cs>>>(
            hit_out, p_dst, p_count_entries, weights, shared, sh_g, bo_out, n_tok, n_embd, k,
            m_ymiss, ids, res_union_layer, n_expert, d_has_miss, m_miss_ack, d_hit_count,
            peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen,
            step, rank, timeout_cycles, spin_miss_cycles, spin_ar_cycles);
    } else if (iters <= 8) {
        ep2_moe_combine_allreduce_kernel<8><<<1, 256, 0, cs>>>(
            hit_out, p_dst, p_count_entries, weights, shared, sh_g, bo_out, n_tok, n_embd, k,
            m_ymiss, ids, res_union_layer, n_expert, d_has_miss, m_miss_ack, d_hit_count,
            peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen,
            step, rank, timeout_cycles, spin_miss_cycles, spin_ar_cycles);
    } else {
        ep2_moe_combine_allreduce_kernel<16><<<1, 256, 0, cs>>>(
            hit_out, p_dst, p_count_entries, weights, shared, sh_g, bo_out, n_tok, n_embd, k,
            m_ymiss, ids, res_union_layer, n_expert, d_has_miss, m_miss_ack, d_hit_count,
            peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen,
            step, rank, timeout_cycles, spin_miss_cycles, spin_ar_cycles);
    }
    check("ep2_moe_combine_allreduce");
}

}  // namespace strata::kernels
