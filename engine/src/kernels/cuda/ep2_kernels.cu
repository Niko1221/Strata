#include "strata/kernels/qsa.hpp"
#include "strata/kernels/ep2_kernels.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

// The second rank uses mapped host memory. Keep adjacent threads on adjacent
// columns for coalesced PCIe reads and writes, including tiled V heads.
static __global__ void ep2_transfer_gdn_kernel(float* full, float* local, float* staged,
                                               Ep2GdnTransfer layout, bool split) {
    const int rk = blockIdx.z;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= layout.stride) return;
    const int row = min(i / layout.pitch, layout.state_size);
    const int col = i - row * layout.pitch;
    const auto& map = row == layout.state_size ? layout.conv[rk] : layout.state[rk];
    const int range = (col >= map.end[0]) + (col >= map.end[1]) + (col >= map.end[2]);
    const int base = blockIdx.y * layout.stride;
    float& a = full[2 * (base + row * layout.pitch) + col + map.offset[range]];
    float& b = (rk ? staged : local)[base + i];
    if (split) b = a;
    else a = b;
}

void ep2_transfer_gdn(float* full, float* local, float* staged, int layers,
                      Ep2GdnTransfer layout, bool split, void* stream) {
    const dim3 grid((layout.stride + 255) / 256, layers, 2);
    ep2_transfer_gdn_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(full, local, staged, layout, split);
}

bool ep2_bf16_wire() {
    const char* deterministic = std::getenv("STRATA_DETERMINISTIC");
    const char* wire = std::getenv("STRATA_EP2_AR_BF16");
    return wire && *wire == '1' && !(deterministic && *deterministic && *deterministic != '0');
}

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned long long ep2_now_ns() {
    unsigned long long t;
#if defined(STRATA_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__global__ void ep2_window_prologue_kernel(uint32_t* d_win_gen, uint32_t* d_miss_seq, uint32_t* d_has_miss) {
    *d_win_gen = (*d_win_gen) + 1u;
    if (d_miss_seq != nullptr) *d_miss_seq = 0u;
    if (d_has_miss != nullptr) *d_has_miss = 0u;
}

template <bool Stamped>
__global__ void __launch_bounds__(256)
ep2_prologue_copy_kernel(uint32_t* __restrict__ d_win_gen, uint32_t* __restrict__ d_miss_seq,
                         uint32_t* __restrict__ d_has_miss,
                         int32_t* __restrict__ tok, const int32_t* __restrict__ m_tok, int n_tok,
                         int32_t* __restrict__ step, const int32_t* __restrict__ m_step, int n_step,
                         int32_t* __restrict__ pos, const int32_t* __restrict__ m_pos, int n_pos,
                         unsigned long long* __restrict__ stamp_out) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        if constexpr (Stamped) stamp_out[0] = ep2_now_ns();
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

// Each CTA exchanges its own float4 stripe, including its own ready flag. A rank
// must finish the kernel before the next collective on this stream, so two
// alternating slots still suffice. Both mailbox allocators reserve 64 flag bytes.
// All reductions in a decode window use the same shape. Even on generation
// wrap, a dormant stripe holds the final layer's step tags, never the first
// layer's. The first two steps refresh both slots before later steps reuse them.
static constexpr int kMaxArBlocks = 8;
static_assert(2 * kMaxArBlocks * sizeof(uint32_t) <= 64);
static int ar_blocks(int floats) {
    if (floats <= 2048) return 2;
    return floats <= 8 * 2048 ? 4 : kMaxArBlocks;
}

union WirePair { __nv_bfloat162 pair; unsigned bits; };
__device__ inline unsigned wire_bits(float x, float y) {
    return WirePair{__floats2bfloat162_rn(x, y)}.bits;
}
__device__ inline float2 wire_values(unsigned bits) {
    WirePair p{};
    p.bits = bits;
    return __bfloat1622float2(p.pair);
}
__device__ inline uint2 pack_wire(float4 a) {
    return make_uint2(wire_bits(a.x, a.y),
                      wire_bits(a.z, a.w));
}
__device__ inline float4 unpack_wire(uint2 a) {
    const float2 xy = wire_values(a.x);
    const float2 zw = wire_values(a.y);
    return make_float4(xy.x, xy.y, zw.x, zw.y);
}

template <bool Stamped>
__global__ void __launch_bounds__(256)
ep2_allreduce_f32_kernel(float* __restrict__ x, int n_floats, float* __restrict__ peer_buf,
                         const float* __restrict__ local_buf, int stride_floats,
                         uint32_t* __restrict__ peer_flag, const uint32_t* __restrict__ local_flag,
                         uint32_t* __restrict__ err_flag, const uint32_t* __restrict__ d_win_gen,
                         uint32_t step, int rank, unsigned long long timeout_cycles,
                         unsigned long long* __restrict__ spin_ns,
                         unsigned long long* __restrict__ stamp_out, bool bf16) {
    __shared__ int s_err;
    // Timing samples use stripe zero. Each rank has a single set of counters.
    if (blockIdx.x != 0) spin_ns = nullptr;
    const int first = blockIdx.x * 256 + threadIdx.x;
    const int stride = gridDim.x * 256;
    peer_flag += 2 * blockIdx.x;
    local_flag += 2 * blockIdx.x;
    if (threadIdx.x == 0) {
        if (Stamped && blockIdx.x == 0) stamp_out[0] = ep2_now_ns();
        s_err = 0;
    }
    const uint32_t tag = (*d_win_gen) * 1024u + step + 1u;
    const uint32_t slot = step & 1u;
    const int n4 = n_floats >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* p4 = reinterpret_cast<float4*>(peer_buf + (size_t) slot * (size_t) stride_floats);
    for (int i = first; i < n4; i += stride) {
        if (bf16) reinterpret_cast<uint2*>(p4)[i] = pack_wire(x4[i]);
        else p4[i] = x4[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot) = tag;
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
        const unsigned long long ns0 = (Stamped || spin_ns != nullptr) ? ep2_now_ns() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) (local_flag + slot) != tag) {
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
        if (Stamped || spin_ns != nullptr) {
            const unsigned long long w_ns = ep2_now_ns() - ns0;
            if (spin_ns != nullptr) *spin_ns += w_ns;
            if (Stamped && blockIdx.x == 0) stamp_out[1] = w_ns;
        }
    }
    __syncthreads();
    if (s_err != 0) return;
    const float4* l4 = reinterpret_cast<const float4*>(local_buf + (size_t) slot * (size_t) stride_floats);
    float4* x4_out = reinterpret_cast<float4*>(x);
    for (int i = first; i < n4; i += stride) {
        const float4 a = bf16 ? unpack_wire(pack_wire(x4[i])) : x4[i];
        const float4 b = bf16 ? unpack_wire(__ldcv(reinterpret_cast<const uint2*>(l4) + i)) : __ldcv(l4 + i);
        x4_out[i] = rank == 0
                        ? make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w)
                        : make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
    if constexpr (Stamped) {
        __syncthreads();
        if (threadIdx.x == 0 && blockIdx.x == 0) stamp_out[2] = ep2_now_ns();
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
                                         unsigned long long* __restrict__ spin_ns) {
    const uint32_t want = *d_has_miss;
    if (want == 0u) return;
    const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
    const unsigned long long ns0 = (spin_ns != nullptr) ? ep2_now_ns() : 0ull;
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
    if (spin_ns != nullptr) *spin_ns += (ep2_now_ns() - ns0);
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

template <bool Stamped>
__global__ void ep2_head_push_argmax_kernel(const float* __restrict__ max_val, const int32_t* __restrict__ max_idx,
                                            int n_tok, float* __restrict__ peer_val_buf,
                                            int32_t* __restrict__ peer_idx_buf, uint32_t* __restrict__ peer_flag,
                                            const uint32_t* __restrict__ d_win_gen,
                                            unsigned long long* __restrict__ stamp_out) {
    const int tid = (int) threadIdx.x;
    if constexpr (Stamped) {
        if (tid == 0) stamp_out[0] = ep2_now_ns();
    }
    if (tid < n_tok) {
        peer_val_buf[tid] = max_val[tid];
        peer_idx_buf[tid] = max_idx[tid];
    }
    __syncthreads();
    if (tid == 0) {
        if constexpr (Stamped) {
            stamp_out[1] = 0ull;
            stamp_out[2] = ep2_now_ns();
        }
        __threadfence_system();
        *(volatile uint32_t*) peer_flag = (*d_win_gen) * 1024u + 900u;
    }
}

__global__ void ep2_head_wait_argmax_kernel(const uint32_t* __restrict__ local_flag,
                                            uint32_t* __restrict__ err_flag,
                                            const uint32_t* __restrict__ d_win_gen,
                                            unsigned long long timeout_cycles,
                                            unsigned long long* __restrict__ spin_ns) {
    const uint32_t tag = (*d_win_gen) * 1024u + 900u;
    const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
    const unsigned long long ns0 = (spin_ns != nullptr) ? ep2_now_ns() : 0ull;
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
    if (spin_ns != nullptr) *spin_ns += (ep2_now_ns() - ns0);
    __threadfence_system();
}

template <bool Stamped>
__global__ void __launch_bounds__(32)
ep2_head_wait_merge_done_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                const float* __restrict__ local_v1, const int32_t* __restrict__ local_i1,
                                int n_tok, int32_t* __restrict__ m_out, uint32_t* __restrict__ m_win_done,
                                const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ err_flag,
                                const uint32_t* __restrict__ d_win_gen, unsigned long long timeout_cycles,
                                unsigned long long* __restrict__ spin_ns,
                                unsigned long long* __restrict__ stamp_out) {
    __shared__ int s_err;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        if constexpr (Stamped) stamp_out[0] = ep2_now_ns();
        s_err = 0;
        const uint32_t tag = (*d_win_gen) * 1024u + 900u;
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
        const unsigned long long ns0 = (Stamped || spin_ns != nullptr) ? ep2_now_ns() : 0ull;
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
        if (Stamped || spin_ns != nullptr) {
            const unsigned long long w_ns = ep2_now_ns() - ns0;
            if (spin_ns != nullptr) *spin_ns += w_ns;
            if constexpr (Stamped) stamp_out[1] = w_ns;
        }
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
        if constexpr (Stamped) stamp_out[2] = ep2_now_ns();
        __threadfence_system();
        *(volatile uint32_t*) m_win_done = 1u;
    }
}

__global__ void ep2_signal_done_kernel(uint32_t* __restrict__ m_win_done) {
    __threadfence_system();
    *(volatile uint32_t*) m_win_done = 1u;
}

constexpr int kEp2PickBlocks = 32;
constexpr int kEp2PickThreads = 256;

struct Ep2SplitHalfScratch {
    float v[kEp2PickBlocks];
    int32_t idx[kEp2PickBlocks];
    float sum[kEp2PickBlocks];
    unsigned counter;
    unsigned pad[3];
};

__device__ __forceinline__ void ep2_pick_scan(float x, int i, float& bv, int& bi, float& bs) {
    if (__isnanf(x)) return;
    const float ninf = __int_as_float(0xff800000);
    if (x > bv) {
        bs = (bv > ninf) ? (bs * __expf(bv - x) + 1.0f) : 1.0f;
        bv = x;
        bi = i;
    } else if (x > ninf) {
        if (x == bv) {
            if (i < bi) bi = i;
            bs += 1.0f;
        } else {
            bs += __expf(x - bv);
        }
    }
}

__device__ __forceinline__ void ep2_pick_merge(float& bv, int& bi, float& bs,
                                               float ov, int oi, float os, int sentinel) {
    if (oi >= sentinel) return;
    if (bi >= sentinel) {
        bv = ov;
        bi = oi;
        bs = os;
        return;
    }
    if (ov > bv) {
        bs = bs * __expf(bv - ov) + os;
        bv = ov;
        bi = oi;
    } else if (ov == bv) {
        if (oi < bi) bi = oi;
        bs += os;
    } else {
        bs += os * __expf(ov - bv);
    }
}

__global__ void __launch_bounds__(kEp2PickThreads)
ep2_logits_max_sumexp_half_kernel(const float* __restrict__ logits, int n_rows, int row_offset,
                                  Ep2SplitHalfScratch* __restrict__ sc, float* __restrict__ stat_out) {
    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int tid = b * kEp2PickThreads + t;
    constexpr int kStride = kEp2PickBlocks * kEp2PickThreads;
    const int sentinel = row_offset + n_rows;
    float bv = __int_as_float(0xff800000);
    int bi = sentinel;
    float bs = 0.0f;
    for (int i = tid; i < n_rows; i += kStride) {
        ep2_pick_scan(logits[i], row_offset + i, bv, bi, bs);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        ep2_pick_merge(bv, bi, bs, ov, oi, os, sentinel);
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    const int warp = t >> 5;
    const int lane = t & 31;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
        ss[warp] = bs;
    }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : __int_as_float(0xff800000);
        bi = (lane < 8) ? si[lane] : sentinel;
        bs = (lane < 8) ? ss[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            ep2_pick_merge(bv, bi, bs, ov, oi, os, sentinel);
        }
    }
    __shared__ int last;
    if (t == 0) {
        sc->v[b] = bv;
        sc->idx[b] = bi;
        sc->sum[b] = bs;
        __threadfence();
        last = (atomicAdd(&sc->counter, 1u) == (unsigned) (kEp2PickBlocks - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp == 0) {
        bv = ((volatile const float*) sc->v)[lane];
        bi = ((volatile const int32_t*) sc->idx)[lane];
        bs = ((volatile const float*) sc->sum)[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            ep2_pick_merge(bv, bi, bs, ov, oi, os, sentinel);
        }
        if (lane == 0) {
            sc->counter = 0u;
            const bool valid = (bi < sentinel);
            stat_out[0] = bv;
            reinterpret_cast<int32_t*>(stat_out)[1] = valid ? bi : row_offset;
            stat_out[2] = valid ? bs : 0.0f;
            stat_out[3] = valid ? 1.0f : 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256)
ep2_logits_merge_select_prob_kernel(const float* __restrict__ stat0, const float* __restrict__ stat1,
                                    const float* __restrict__ R_src, int64_t R_stride,
                                    const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                    int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                    int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                    int j, float* __restrict__ m_prob) {
    const int t = (int) threadIdx.x;
    if (R_src != nullptr && R_dst != nullptr && row_dev != nullptr && R_stride > 0) {
        const int row = *row_dev;
        const float* src_row = R_src + (size_t) row * (size_t) R_stride;
        if ((R_stride & 3) == 0 && (((uintptr_t) src_row | (uintptr_t) R_dst) & 15u) == 0) {
            const int64_t n4 = R_stride >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            for (int64_t i = t; i < n4; i += 256) d4[i] = s4[i];
        } else {
            for (int64_t i = t; i < R_stride; i += 256) R_dst[i] = src_row[i];
        }
    }
    __syncthreads();
    if (t == 0) {
        const float v0 = stat0[0];
        const int32_t i0 = reinterpret_cast<const int32_t*>(stat0)[1];
        const float s0 = stat0[2];
        const bool ok0 = stat0[3] > 0.5f;
        const float v1 = stat1[0];
        const int32_t i1 = reinterpret_cast<const int32_t*>(stat1)[1];
        const float s1 = stat1[2];
        const bool ok1 = stat1[3] > 0.5f;

        int32_t pick = 0;
        float prob = 0.0f;
        if (ok0 && ok1) {
            float bv = v0;
            int32_t bi = i0;
            float bs = s0;
            if (v1 > bv) {
                bs = bs * __expf(bv - v1) + s1;
                bv = v1;
                bi = i1;
            } else if (v1 == bv) {
                if (i1 < bi) bi = i1;
                bs += s1;
            } else {
                bs += s1 * __expf(v1 - bv);
            }
            pick = bi;
            prob = (bs > 0.0f) ? (1.0f / bs) : 0.0f;
        } else if (ok0) {
            pick = i0;
            prob = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
        } else if (ok1) {
            pick = i1;
            prob = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
        }

        if (out_ids != nullptr) out_ids[0] = pick;
        if (out_probs != nullptr) out_probs[0] = prob;
        if (tok_dst != nullptr) *tok_dst = pick;
        if (m_prob != nullptr) ((volatile float*) m_prob)[j] = prob;
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = pick;
    }
}

__global__ void __launch_bounds__(256)
ep2_copy_kv_head_bytes_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                              int64_t head_stride_bytes, int head_idx, bool pack_to_single) {
    // Pages go on gridDim.x (2^31-1 limit) rather than gridDim.y (65535 limit, hit at >=262137 ctx).
    const int64_t p = (int64_t) blockIdx.x;
    const int64_t off_single = p * head_stride_bytes;
    const int64_t off_dual = (p * 2 + (int64_t) head_idx) * head_stride_bytes;
    uint8_t* d = dst + (pack_to_single ? off_single : off_dual);
    const uint8_t* s = src + (pack_to_single ? off_dual : off_single);
    const int64_t tid = (int64_t) blockIdx.y * 256 + (int64_t) threadIdx.x;
    const int64_t stride = (int64_t) gridDim.y * 256;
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
                       int32_t* pos, const int32_t* m_pos, int n_pos, void* stream,
                       unsigned long long* stamp_out) {
    if (stamp_out != nullptr) {
        ep2_prologue_copy_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
            d_win_gen, d_miss_seq, d_has_miss, tok, m_tok, n_tok, step, m_step, n_step, pos, m_pos, n_pos, stamp_out);
    } else {
        ep2_prologue_copy_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(
            d_win_gen, d_miss_seq, d_has_miss, tok, m_tok, n_tok, step, m_step, n_step, pos, m_pos, n_pos, nullptr);
    }
    check("ep2_prologue_copy");
}

void ep2_allreduce_f32(float* x, int n_floats, float* peer_buf, const float* local_buf, int stride_floats,
                       uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                       const uint32_t* d_win_gen, uint32_t step, int rank, unsigned long long timeout_cycles,
                       void* stream, unsigned long long* spin_ns, unsigned long long* stamp_out) {
    if (n_floats <= 0 || (n_floats & 3) != 0) {
        std::fprintf(stderr, "ep2_allreduce_f32: n_floats (%d) must be positive multiple of 4\n", n_floats);
        std::exit(1);
    }
    if (stamp_out != nullptr) {
        ep2_allreduce_f32_kernel<true><<<ar_blocks(n_floats), 256, 0, (cudaStream_t) stream>>>(
            x, n_floats, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag,
            d_win_gen, step, rank, timeout_cycles, spin_ns, stamp_out, ep2_bf16_wire());
    } else {
        ep2_allreduce_f32_kernel<false><<<ar_blocks(n_floats), 256, 0, (cudaStream_t) stream>>>(
            x, n_floats, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag,
            d_win_gen, step, rank, timeout_cycles, spin_ns, nullptr, ep2_bf16_wire());
    }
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
                       unsigned long long* spin_ns) {
    ep2_wait_miss_ack_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_has_miss, m_miss_ack, err_flag, timeout_cycles,
                                                                spin_ns);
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
                          const uint32_t* d_win_gen, void* stream, unsigned long long* stamp_out) {
    if (stamp_out != nullptr) {
        ep2_head_push_argmax_kernel<true><<<1, 32, 0, (cudaStream_t) stream>>>(
            max_val, max_idx, n_tok, peer_val_buf, peer_idx_buf, peer_flag, d_win_gen, stamp_out);
    } else {
        ep2_head_push_argmax_kernel<false><<<1, 32, 0, (cudaStream_t) stream>>>(
            max_val, max_idx, n_tok, peer_val_buf, peer_idx_buf, peer_flag, d_win_gen, nullptr);
    }
    check("ep2_head_push_argmax");
}

void ep2_head_wait_argmax(const uint32_t* local_flag, uint32_t* err_flag, const uint32_t* d_win_gen,
                          unsigned long long timeout_cycles, void* stream,
                          unsigned long long* spin_ns) {
    ep2_head_wait_argmax_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(local_flag, err_flag, d_win_gen, timeout_cycles,
                                                                    spin_ns);
    check("ep2_head_wait_argmax");
}

void ep2_head_wait_merge_done(const float* v0, const int32_t* i0,
                              const float* local_v1, const int32_t* local_i1,
                              int n_tok, int32_t* m_out, uint32_t* m_win_done,
                              const uint32_t* local_flag, uint32_t* err_flag,
                              const uint32_t* d_win_gen, unsigned long long timeout_cycles,
                              void* stream, unsigned long long* spin_ns,
                              unsigned long long* stamp_out) {
    if (stamp_out != nullptr) {
        ep2_head_wait_merge_done_kernel<true><<<1, 32, 0, (cudaStream_t) stream>>>(
            v0, i0, local_v1, local_i1, n_tok, m_out, m_win_done, local_flag, err_flag, d_win_gen,
            timeout_cycles, spin_ns, stamp_out);
    } else {
        ep2_head_wait_merge_done_kernel<false><<<1, 32, 0, (cudaStream_t) stream>>>(
            v0, i0, local_v1, local_i1, n_tok, m_out, m_win_done, local_flag, err_flag, d_win_gen,
            timeout_cycles, spin_ns, nullptr);
    }
    check("ep2_head_wait_merge_done");
}

void ep2_signal_done(uint32_t* m_win_done, void* stream) {
    ep2_signal_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(m_win_done);
    check("ep2_signal_done");
}

size_t ep2_logits_max_sumexp_half_scratch_bytes() {
    return sizeof(Ep2SplitHalfScratch);
}

void ep2_logits_max_sumexp_half(const float* logits, int n_rows, int row_offset,
                                void* scratch, float* stat_out, void* stream) {
    if (n_rows <= 0 || logits == nullptr || scratch == nullptr || stat_out == nullptr) return;
    ep2_logits_max_sumexp_half_kernel<<<kEp2PickBlocks, kEp2PickThreads, 0, (cudaStream_t) stream>>>(
        logits, n_rows, row_offset, static_cast<Ep2SplitHalfScratch*>(scratch), stat_out);
    check("ep2_logits_max_sumexp_half");
}

void ep2_logits_merge_select_prob(const float* stat0, const float* stat1,
                                  const float* R_src, int64_t R_stride,
                                  const int32_t* row_dev, float* R_dst,
                                  int32_t* out_ids, float* out_probs,
                                  int32_t* tok_dst, int32_t* m_out,
                                  int j, float* m_prob, void* stream) {
    ep2_logits_merge_select_prob_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        stat0, stat1, R_src, R_stride, row_dev, R_dst, out_ids, out_probs, tok_dst, m_out, j, m_prob);
    check("ep2_logits_merge_select_prob");
}

// One mailbox per row and layer. Rank zero publishes the selected blocks,
// so a slot only needs one copy of its full-context pooled index. Both ranks
// complete the mixer reduction before any following window reuses the row.
__global__ void share_selection_kernel(int32_t* ids, const int32_t* steps, int32_t* mailbox, int width, int rank,
                                       volatile uint32_t* error, const uint32_t* generation,
                                       unsigned long long timeout) {
    volatile int32_t* dst = mailbox + blockIdx.x * (width + 16);
    ids += blockIdx.x * width;
    const auto* step = steps + blockIdx.x * kStepCount;
    if (step[kStepNKv] <= step[kStepWidth]) {
        // Every cell is selected in order. Neither rank needs the mailbox.
        for (int i = threadIdx.x; i < step[kStepWidth]; i += blockDim.x) ids[i] = i;
        return;
    }
    const uint32_t tag = *generation;
    if (rank == 0) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) dst[i + 16] = ids[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) *dst = (int32_t) tag;
    } else {
        if (threadIdx.x == 0) {
            const auto start = clock64();
            while ((uint32_t) *dst != tag && !*error) {
                if (clock64() - start > timeout) { *error = 1; break; }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < width; i += blockDim.x) ids[i] = dst[i + 16];
    }
}

void ep2_share_selection(int32_t* ids, const int32_t* steps, int32_t* mailbox, int width, int rows, int rank, int owner_rank,
                         uint32_t* error, const uint32_t* generation, unsigned long long timeout, void* stream) {
    share_selection_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(ids, steps, mailbox, width, rank - owner_rank, error, generation, timeout);
    check("ep2_share_selection");
}

void ep2_copy_kv_head_bytes(uint8_t* dst, const uint8_t* src, int64_t n_pages, int64_t head_stride_bytes,
                            int head_idx, bool pack_to_single, void* stream) {
    if (n_pages <= 0 || head_stride_bytes <= 0) return;
    const unsigned by = (unsigned) ((head_stride_bytes + 4095) / 4096);
    const dim3 grid((unsigned) n_pages, by < 16u ? (by > 0u ? by : 1u) : 16u);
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

template <bool Stamped>
__global__ void __launch_bounds__(512)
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
                                    unsigned long long* __restrict__ d_miss_layers,
                                    int32_t* __restrict__ m_all_ids,
                                    unsigned long long* __restrict__ d_group_count,
                                    unsigned long long* __restrict__ stamp_out) {
    constexpr int NE = 256;
    constexpr int K = 8;
    constexpr int V = NE / 32;
    __shared__ int32_t s_raw_ids[128];
    __shared__ int32_t s_hit_ids[128];
    __shared__ int32_t s_excl[128];
    __shared__ int32_t s_wsum[4];
    __shared__ uint32_t s_tok_miss_mask;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid == 0) {
        if constexpr (Stamped) stamp_out[0] = ep2_now_ns();
        s_tok_miss_mask = 0u;
    }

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
    if (m_all_ids != nullptr && tid < n) {
        m_all_ids[(size_t) layer * (size_t) n + tid] = s_raw_ids[tid];
    }
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < 128) {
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

    // 2. Rank-0 sparse CPU miss publish fires IMMEDIATELY once union misses are known (before plan build)
    //    so the host AVX-2 pool wakes as early as possible behind plan + shared expert + GPU hits.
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
                for (int i = tid; i < emb4; i += blockDim.y * 32) mx4[base4 + i] = x4[base4 + i];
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

    // 3. Partial-residency device hits plan (Pascal sm_61 native, no __match_any_sync).
    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    bool is_first = false;
    if (tid < 128) {
        if (hit && n_tok == 1) {
            count_same = 1;
        } else if (hit) {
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

    if (tid < 128) {
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if (is_first) {
            int tot = s_excl[tid];
            for (int w = 0; w < warp; ++w) tot += s_wsum[w];
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (hit) {
            int fj_tot = s_excl[first_j];
            for (int w = 0; w < (first_j >> 5); ++w) fj_tot += s_wsum[w];
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid >> 3;
        }
        if (tid == 0) {
            const int tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
            const int groups = tot & 0xffff;
            const int entries = tot >> 16;
            start[groups] = entries;
            start2[0] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
            if (d_group_count != nullptr) *d_group_count = (*d_group_count) + (unsigned long long) groups;
        }
    }
    if constexpr (Stamped) {
        __syncthreads();
        if (tid == 0) stamp_out[1] = ep2_now_ns();
    }
}

void ep2_route_plan_publish_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                                  const int32_t* res_layer, const uint8_t* cache_base,
                                  const unsigned long long* slot_off, long long blob,
                                  int32_t* plan, long long capx,
                                  const float* x, const int32_t* res_union_layer, int n_embd, int layer,
                                  float* m_x, int32_t* m_ids, int32_t* m_miss_layer, uint32_t* m_miss_seq,
                                  uint32_t* d_miss_seq, uint32_t* d_has_miss,
                                  unsigned long long* d_miss_layers, void* stream,
                                  int32_t* m_all_ids,
                                  unsigned long long* d_group_count,
                                  unsigned long long* stamp_out) {
    if (n_tok < 1 || n_tok > 16 || (n_embd & 3) != 0) {
        std::fprintf(stderr, "ep2_route_plan_publish_256x8: invalid n_tok=%d n_embd=%d\n", n_tok, n_embd);
        std::exit(1);
    }
    if (stamp_out != nullptr) {
        ep2_route_plan_publish_256x8_kernel<true><<<1, dim3(32, n_tok > 8 ? 16 : 8), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx,
            x, res_union_layer, n_embd, layer, m_x, m_ids, m_miss_layer, m_miss_seq,
            d_miss_seq, d_has_miss, d_miss_layers, m_all_ids, d_group_count, stamp_out);
    } else {
        ep2_route_plan_publish_256x8_kernel<false><<<1, dim3(32, n_tok > 8 ? 16 : 8), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx,
            x, res_union_layer, n_embd, layer, m_x, m_ids, m_miss_layer, m_miss_seq,
            d_miss_seq, d_has_miss, d_miss_layers, m_all_ids, d_group_count, nullptr);
    }
    check("ep2_route_plan_publish_256x8");
}

template <int MAX_V4, bool Stamped>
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
                                 unsigned long long* __restrict__ spin_miss_ns,
                                 unsigned long long* __restrict__ spin_ar_ns,
                                 unsigned long long* __restrict__ stamp_out, bool bf16) {
    __shared__ uint8_t s_hit[128];
    __shared__ uint8_t s_miss[128];
    __shared__ float s_w[128];
    __shared__ float s_sh_scale[16];
    __shared__ int s_has_miss;
    __shared__ int s_err;

    const int tid = (int) threadIdx.x;
    const int first = blockIdx.x * 256 + tid;
    const int stride = gridDim.x * 256;
    peer_flag += 2 * blockIdx.x;
    local_flag += 2 * blockIdx.x;
    if (blockIdx.x != 0) {
        d_hit_count = nullptr;
        spin_miss_ns = nullptr;
        spin_ar_ns = nullptr;
    }
    const int n_entries = n_tok * k;
    const int cnt = *p_count_entries;
    if (tid == 0) {
        if (Stamped && blockIdx.x == 0) {
            stamp_out[0] = ep2_now_ns();
            stamp_out[1] = 0ull;
        }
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
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
        const unsigned long long ns0 = (Stamped || spin_miss_ns != nullptr) ? ep2_now_ns() : 0ull;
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
        if (Stamped || spin_miss_ns != nullptr) {
            const unsigned long long w_ns = ep2_now_ns() - ns0;
            if (spin_miss_ns != nullptr) *spin_miss_ns += w_ns;
            if (Stamped && blockIdx.x == 0) stamp_out[1] = w_ns;
        }
        __threadfence_system();
    }
    __syncthreads();
    if (s_err != 0) return;

    const int emb4 = n_embd >> 2;
    const int n4 = n_tok * emb4;
    const uint32_t tag = (*d_win_gen) * 1024u + step + 1u;
    const uint32_t slot_ar = step & 1u;
    float4* p4 = reinterpret_cast<float4*>(peer_buf + (size_t) slot_ar * (size_t) stride_floats);
    const float4* sh4 = reinterpret_cast<const float4*>(shared);
    const float4* hit4 = reinterpret_cast<const float4*>(hit_out);
    const float4* ym4 = reinterpret_cast<const float4*>(m_ymiss);
    const bool scale_sh = (sh_g != nullptr);

    float4 acc[MAX_V4];
    int idx = 0;
    for (int i = first; i < n4; i += stride, ++idx) {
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
        // Independent hit vectors can load together. Keep router order for the sum.
        float4 hit[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int e = base_e + j;
            if (j < k && s_hit[e]) hit[j] = hit4[(size_t) e * (size_t) emb4 + (size_t) c4];
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= k) break;
            const int e = base_e + j;
            if (s_hit[e]) {
                const float wj = s_w[e];
                const float4 h = hit[j];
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
        if (bf16) reinterpret_cast<uint2*>(p4)[i] = pack_wire(a);
        else p4[i] = a;
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot_ar) = tag;
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
        const unsigned long long ns0 = (Stamped || spin_ar_ns != nullptr) ? ep2_now_ns() : 0ull;
        unsigned it = 0;
        while (*(volatile const uint32_t*) (local_flag + slot_ar) != tag) {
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
        if (Stamped || spin_ar_ns != nullptr) {
            const unsigned long long w_ns = ep2_now_ns() - ns0;
            if (spin_ar_ns != nullptr) *spin_ar_ns += w_ns;
            if (Stamped && blockIdx.x == 0) stamp_out[2] = w_ns;
        }
    }
    __syncthreads();
    if (s_err != 0) return;

    const float4* l4 = reinterpret_cast<const float4*>(local_buf + (size_t) slot_ar * (size_t) stride_floats);
    float4* bo4 = reinterpret_cast<float4*>(bo_out);
    idx = 0;
    for (int i = first; i < n4; i += stride, ++idx) {
        const float4 a = bf16 ? unpack_wire(pack_wire(acc[idx])) : acc[idx];
        const float4 b = bf16 ? unpack_wire(__ldcv(reinterpret_cast<const uint2*>(l4) + i)) : __ldcv(l4 + i);
        bo4[i] = rank == 0
                     ? make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w)
                     : make_float4(b.x + a.x, b.y + a.y, b.z + a.z, b.w + a.w);
    }
    if constexpr (Stamped) {
        __syncthreads();
        if (tid == 0 && blockIdx.x == 0) stamp_out[3] = ep2_now_ns();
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
                               unsigned long long* spin_miss_ns,
                               unsigned long long* spin_ar_ns,
                               unsigned long long* stamp_out) {
    const int n4 = (n_tok * n_embd) >> 2;
    const int iters = (n4 + 255) / 256;
    if (n_tok < 1 || n_tok > 16 || k < 1 || k > 8 || n_tok * k > 128 || (n_embd & 3) != 0 || iters > 4 * ar_blocks(n_tok * n_embd)) {
        std::fprintf(stderr, "ep2_moe_combine_allreduce: invalid shape (T=%d N=%d K=%d iters=%d)\n",
                     n_tok, n_embd, k, iters);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    constexpr int max_v4 = 4;
    if (stamp_out != nullptr) {
        ep2_moe_combine_allreduce_kernel<max_v4, true><<<ar_blocks(n_tok * n_embd), 256, 0, cs>>>(
            hit_out, p_dst, p_count_entries, weights, shared, sh_g, bo_out, n_tok, n_embd, k,
            m_ymiss, ids, res_union_layer, n_expert, d_has_miss, m_miss_ack, d_hit_count,
            peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen,
            step, rank, timeout_cycles, spin_miss_ns, spin_ar_ns, stamp_out, ep2_bf16_wire());
    } else {
        ep2_moe_combine_allreduce_kernel<max_v4, false><<<ar_blocks(n_tok * n_embd), 256, 0, cs>>>(
            hit_out, p_dst, p_count_entries, weights, shared, sh_g, bo_out, n_tok, n_embd, k,
            m_ymiss, ids, res_union_layer, n_expert, d_has_miss, m_miss_ack, d_hit_count,
            peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen,
            step, rank, timeout_cycles, spin_miss_ns, spin_ar_ns, nullptr, ep2_bf16_wire());
    }
    check("ep2_moe_combine_allreduce");
}

namespace {

constexpr int kHcN = 2048;
constexpr int kHcHalfN = 1024;
constexpr int kHcC = 4;
constexpr int kHcD = kHcN * kHcC;
constexpr int kHcLr = 256;
constexpr int kHcPr = kHcLr + kHcC;
constexpr int kHcHalfLr = 128;
constexpr int kHcHalfPr = kHcHalfLr + kHcC;
constexpr int kHcQ8B = 34;
constexpr int kHcKc = 1024;
constexpr int kHcNkc = kHcD / kHcKc;   // 8
constexpr int kHcCps = kHcN / kHcKc;   // 2
constexpr int kHcSpb = kHcKc / 128;    // 8
constexpr int kHcRpw = 2;              // 2 rows/warp -> 16 rows/block (no 64-reg spill on Pascal)
constexpr int kHcFullRg = kHcLr / (8 * kHcRpw);      // 16
constexpr int kHcHalfRg = kHcHalfLr / (8 * kHcRpw);  // 8

__device__ __forceinline__ float ep2_hc_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float ep2_hc_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t ep2_hc_ld16(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ float ep2_hc_half(uint32_t h) {
    return __half2float(__ushort_as_half((unsigned short) h));
}

__device__ __forceinline__ float4 ep2_hc_q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u),
                       d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u),
                       d * (float) (int8_t) (q >> 24));
}

template <int T>
__global__ void __launch_bounds__(256)
ep2_hc_q8_down_half_kernel(const float* __restrict__ R, const float* __restrict__ bo_prev,
                           const float* __restrict__ inj_prev, bool apply,
                           const float* __restrict__ w_norm, const uint8_t* __restrict__ q8_down_half,
                           const uint8_t* __restrict__ q8_inject, const uint16_t* __restrict__ w_inject,
                           float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][kHcKc];
    __shared__ float red[8][T];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int c = kc / kHcCps;
    const bool inj = (rg == kHcHalfRg);
    const bool inj_bf16 = inj && (q8_inject == nullptr);
    const int nrows = inj ? (((q8_inject != nullptr || w_inject != nullptr) && warp < kHcC) ? 1 : 0) : kHcRpw;
    const int row0 = inj ? warp : (rg * 8 + warp) * kHcRpw;
    const uint8_t* wb = inj ? q8_inject : q8_down_half;
    const int sub = lane & 7;
    const int bl = lane >> 3;

    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const float gw = apply ? 2.0f * ep2_hc_sigmoid(inj_prev[(size_t) k * kHcC + c] * 0.25f) : 0.0f;
        const float* Rk = R + (size_t) k * kHcD;
        const float* bk = apply ? (bo_prev + (size_t) k * kHcN) : nullptr;
        for (int i = t; i < kHcKc / 4; i += 256) {
            const int col = kc * kHcKc + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(Rk + col);
            if (apply) {
                const float4 b = *reinterpret_cast<const float4*>(bk + (col - c * kHcN));
                r.x = fmaf(b.x, gw, r.x);
                r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z);
                r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = ep2_hc_warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w][t];
        ssg[t * kHcNkc + kc] = s;
    }
    if (nrows == 0) return;

#pragma unroll
    for (int r = 0; r < kHcRpw; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        const uint8_t* row_q8 = inj_bf16
                                    ? nullptr
                                    : (wb + (size_t) (row0 + r) * (kHcD / 32) * kHcQ8B +
                                       (size_t) kc * (kHcKc / 32) * kHcQ8B);
#pragma unroll
        for (int s = 0; s < kHcSpb; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(
                    w_inject + (size_t) row0 * kHcD + (size_t) kc * kHcKc + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = row_q8 + (4 * s + bl) * kHcQ8B;
                const float dq = ep2_hc_half(ep2_hc_ld16(blk));
                const uint32_t qv = ep2_hc_ld16(blk + 2 + 4 * sub) | (ep2_hc_ld16(blk + 4 + 4 * sub) << 16);
                w = ep2_hc_q8_four(qv, dq);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]);
                acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]);
                acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? (kHcHalfLr + warp) : (row0 + r);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = ep2_hc_warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * kHcNkc + kc) * kHcHalfPr + prow] = v;
        }
    }
}

__global__ void __launch_bounds__(256)
ep2_hc_q8_reduce_gather_lo_kernel(const float* __restrict__ part, const float* __restrict__ ssg,
                                  float eps, int n_tok, bool has_inject,
                                  float* __restrict__ rs_out, float* __restrict__ lo_out,
                                  float* __restrict__ inject_out,
                                  float* __restrict__ peer_buf, const float* __restrict__ local_buf,
                                  int stride_floats, uint32_t* __restrict__ peer_flag,
                                  const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ err_flag,
                                  const uint32_t* __restrict__ d_win_gen, uint32_t step, int rank,
                                  unsigned long long timeout_cycles) {
    __shared__ float s_rs[8][kHcC];
    __shared__ int s_err;
    const int tid = (int) threadIdx.x;
    if (tid == 0) s_err = 0;
    if (tid < n_tok * kHcC) {
        const int k = tid >> 2;
        const int c = tid & 3;
        const float ss = ssg[k * kHcNkc + c * kHcCps] + ssg[k * kHcNkc + c * kHcCps + 1];
        const float r = rsqrtf(ss / (float) kHcN + eps);
        s_rs[k][c] = r;
        rs_out[k * kHcC + c] = r;
    }
    __syncthreads();

    const uint32_t tag = (*d_win_gen) * 1024u + step + 1u;
    const uint32_t slot = step & 1u;
    float* pbuf = peer_buf + (size_t) slot * (size_t) stride_floats;
    const int my_lo_off = (rank == 0) ? 0 : kHcHalfLr;
    const int peer_lo_off = (rank == 0) ? kHcHalfLr : 0;
    const int send_per_tok = (rank == 0 && has_inject) ? kHcHalfPr : kHcHalfLr;

    for (int i = tid; i < n_tok * send_per_tok; i += 256) {
        const int k = i / send_per_tok;
        const int r = i - k * send_per_tok;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHcC; ++c) {
            const float p = part[((size_t) k * kHcNkc + c * kHcCps) * kHcHalfPr + r] +
                            part[((size_t) k * kHcNkc + c * kHcCps + 1) * kHcHalfPr + r];
            sum = fmaf(s_rs[k][c], p, sum);
        }
        if (r < kHcHalfLr) {
            const float x = sum / (float) kHcC;
            const float val = x / (1.0f + __expf(-x));
            lo_out[(size_t) k * kHcLr + my_lo_off + r] = val;
            pbuf[(size_t) k * kHcHalfPr + r] = val;
        } else {
            inject_out[(size_t) k * kHcC + (r - kHcHalfLr)] = sum;
            pbuf[(size_t) k * kHcHalfPr + r] = sum;
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot) = tag;
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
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
    }
    __syncthreads();
    if (s_err != 0) return;

    const float* lbuf = local_buf + (size_t) slot * (size_t) stride_floats;
    const int recv_per_tok = (rank == 1 && has_inject) ? kHcHalfPr : kHcHalfLr;
    for (int i = tid; i < n_tok * recv_per_tok; i += 256) {
        const int k = i / recv_per_tok;
        const int r = i - k * recv_per_tok;
        const float val = __ldcv(lbuf + (size_t) k * kHcHalfPr + r);
        if (r < kHcHalfLr) {
            lo_out[(size_t) k * kHcLr + peer_lo_off + r] = val;
        } else {
            inject_out[(size_t) k * kHcC + (r - kHcHalfLr)] = val;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256)
ep2_hc_q8_up_half_kernel(float* __restrict__ R, const float* __restrict__ bo_prev,
                         const float* __restrict__ inj_prev, bool apply,
                         const float* __restrict__ w_norm, const uint8_t* __restrict__ q8_up_half,
                         int up_stream_stride, const float* __restrict__ rs_in,
                         const float* __restrict__ lo_in, float* __restrict__ mixed_out, int rank) {
    __shared__ __align__(16) float s_lo[T][kHcLr];
    __shared__ float s_rs[T][kHcC];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    for (int i = t; i < T * kHcLr; i += 256) s_lo[i / kHcLr][i % kHcLr] = lo_in[i];
    if (t < T * kHcC) s_rs[t >> 2][t & 3] = rs_in[t];
    __syncthreads();

    const int d_local = (int) blockIdx.x * 8 + warp;
    const int d_global = (rank == 0 ? 0 : kHcHalfN) + d_local;
    const int v0 = 4 * lane;
    const int v1 = 4 * lane + 128;
    const int blk0_off = (v0 >> 5) * kHcQ8B;
    const int blk1_off = (v1 >> 5) * kHcQ8B;
    const int sub_off = v0 & 31;

    float my_sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kHcC; ++c) {
        const size_t w_row = (size_t) c * (size_t) up_stream_stride + (size_t) d_local;
        const uint8_t* row_q8 = q8_up_half + w_row * (kHcLr / 32) * kHcQ8B;
        const uint8_t* b0 = row_q8 + blk0_off;
        const uint8_t* b1 = row_q8 + blk1_off;
        const float4 w0 = ep2_hc_q8_four(ep2_hc_ld16(b0 + 2 + sub_off) | (ep2_hc_ld16(b0 + 4 + sub_off) << 16),
                                         ep2_hc_half(ep2_hc_ld16(b0)));
        const float4 w1 = ep2_hc_q8_four(ep2_hc_ld16(b1 + 2 + sub_off) | (ep2_hc_ld16(b1 + 4 + sub_off) << 16),
                                         ep2_hc_half(ep2_hc_ld16(b1)));
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        if (lane < T) {
            const size_t r_idx = (size_t) lane * kHcD + (size_t) c * kHcN + (size_t) d_global;
            rv = R[r_idx];
            wn = w_norm[(size_t) c * kHcN + (size_t) d_global];
            if (apply) {
                bo = bo_prev[(size_t) lane * kHcN + (size_t) d_global];
                ip = inj_prev[(size_t) lane * kHcC + c];
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = *reinterpret_cast<const float4*>(&s_lo[k][v0]);
            const float4 x1 = *reinterpret_cast<const float4*>(&s_lo[k][v1]);
            float acc = fmaf(w0.x, x0.x, 0.0f);
            acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w0.z, x0.z, acc);
            acc = fmaf(w0.w, x0.w, acc);
            acc = fmaf(w1.x, x1.x, acc);
            acc = fmaf(w1.y, x1.y, acc);
            acc = fmaf(w1.z, x1.z, acc);
            acc = fmaf(w1.w, x1.w, acc);
            acc = ep2_hc_warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * ep2_hc_sigmoid(ip * 0.25f), rv);
                R[(size_t) lane * kHcD + (size_t) c * kHcN + (size_t) d_global] = rv;
            }
            const float x = rv * wn * s_rs[lane][c];
            my_sum += x * ep2_hc_sigmoid(mine);
        }
    }
    if (lane < T) {
        mixed_out[(size_t) lane * kHcN + (size_t) d_global] = my_sum / (float) kHcC;
    }
}

__global__ void __launch_bounds__(256)
ep2_hc_q8_gather_mixed_kernel(float* __restrict__ mixed, Ep2Q81Block* __restrict__ q8_mixed,
                              float* __restrict__ R, const float* __restrict__ bo_prev,
                              const float* __restrict__ inj_prev, bool apply, int n_tok,
                              float* __restrict__ peer_buf, const float* __restrict__ local_buf,
                              int stride_floats, uint32_t* __restrict__ peer_flag,
                              const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ err_flag,
                              const uint32_t* __restrict__ d_win_gen, uint32_t step, int rank,
                              unsigned long long timeout_cycles) {
    __shared__ int s_err;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_err = 0;

    const int my_col0 = (rank == 0) ? 0 : kHcHalfN;
    const int peer_col0 = (rank == 0) ? kHcHalfN : 0;
    const int my_blk0 = my_col0 >> 5;
    const int peer_blk0 = peer_col0 >> 5;
    const uint32_t tag = (*d_win_gen) * 1024u + step + 1u;
    const uint32_t slot = step & 1u;
    float* pbuf = peer_buf + (size_t) slot * (size_t) stride_floats;
    const int total_blks = n_tok * (kHcHalfN >> 5);   // n_tok * 32

    // 1. Push local half of mixed to peer_buf and quantize local half into q8_mixed in one pass.
    for (int b = warp; b < total_blks; b += 8) {
        const int k = b >> 5;
        const int lb = b & 31;
        const int col = my_col0 + lb * 32 + lane;
        const float xi = mixed[(size_t) k * kHcN + (size_t) col];
        pbuf[(size_t) k * kHcHalfN + (size_t) (lb * 32 + lane)] = xi;
        if (q8_mixed != nullptr) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            Ep2Q81Block* y = q8_mixed + (size_t) k * (kHcN >> 5) + (size_t) (my_blk0 + lb);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *(volatile uint32_t*) (peer_flag + slot) = tag;
    }

    // 2. Overlap peer-half R residual update with P2P flight time.
    if (apply) {
        const int n_f4 = n_tok * kHcC * (kHcHalfN >> 2);   // n_tok * 4 * 256
        for (int idx = tid; idx < n_f4; idx += 256) {
            const int k = idx >> 10;
            const int rem = idx & 1023;
            const int c = rem >> 8;
            const int c4 = rem & 255;
            const float gw = 2.0f * ep2_hc_sigmoid(inj_prev[(size_t) k * kHcC + c] * 0.25f);
            const int d4 = (peer_col0 >> 2) + c4;
            float4* r4 = reinterpret_cast<float4*>(R + (size_t) k * kHcD + (size_t) c * kHcN) + d4;
            const float4 b = reinterpret_cast<const float4*>(bo_prev + (size_t) k * kHcN)[d4];
            float4 r = *r4;
            r.x = fmaf(b.x, gw, r.x);
            r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z);
            r.w = fmaf(b.w, gw, r.w);
            *r4 = r;
        }
    }

    // 3. Wait for peer's half of mixed.
    if (tid == 0) {
        const unsigned long long t0 = timeout_cycles ? clock64() : 0ull;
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
    }
    __syncthreads();
    if (s_err != 0) return;

    // 4. Receive peer half into mixed and quantize peer half into q8_mixed in one pass.
    const float* lbuf = local_buf + (size_t) slot * (size_t) stride_floats;
    for (int b = warp; b < total_blks; b += 8) {
        const int k = b >> 5;
        const int lb = b & 31;
        const float xi = __ldcv(lbuf + (size_t) k * kHcHalfN + (size_t) (lb * 32 + lane));
        mixed[(size_t) k * kHcN + (size_t) (peer_col0 + lb * 32 + lane)] = xi;
        if (q8_mixed != nullptr) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            Ep2Q81Block* y = q8_mixed + (size_t) k * (kHcN >> 5) + (size_t) (peer_blk0 + lb);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256, 4)
ep2_hc_q8_down_pascal_kernel(const float* __restrict__ R, const float* __restrict__ bo_prev,
                             const float* __restrict__ inj_prev, bool apply,
                             const float* __restrict__ w_norm, const uint8_t* __restrict__ q8_down,
                             const uint8_t* __restrict__ q8_inject, const uint16_t* __restrict__ w_inject,
                             float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][kHcKc];
    __shared__ float red[8][T];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int c = kc / kHcCps;
    const bool inj = (rg == kHcFullRg);
    const bool inj_bf16 = inj && (q8_inject == nullptr);
    const int nrows = inj ? (((q8_inject != nullptr || w_inject != nullptr) && warp < kHcC) ? 1 : 0) : kHcRpw;
    const int row0 = inj ? warp : (rg * 8 + warp) * kHcRpw;
    const uint8_t* wb = inj ? q8_inject : q8_down;
    const int sub = lane & 7;
    const int bl = lane >> 3;

    const int col = kc * kHcKc + 4 * t;
    const int col_bo = col - c * kHcN;
    const float4 g = *reinterpret_cast<const float4*>(w_norm + col);
    float ssp[T];
    if constexpr (T <= 4) {
        float4 rr[T];
        float4 bb[T];
        float gwk[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            rr[k] = *reinterpret_cast<const float4*>(R + (size_t) k * kHcD + col);
            if (apply) {
                bb[k] = *reinterpret_cast<const float4*>(bo_prev + (size_t) k * kHcN + col_bo);
                gwk[k] = 2.0f * ep2_hc_sigmoid(inj_prev[(size_t) k * kHcC + c] * 0.25f);
            } else {
                bb[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                gwk[k] = 0.0f;
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = rr[k];
            if (apply) {
                r.x = fmaf(bb[k].x, gwk[k], r.x);
                r.y = fmaf(bb[k].y, gwk[k], r.y);
                r.z = fmaf(bb[k].z, gwk[k], r.z);
                r.w = fmaf(bb[k].w, gwk[k], r.w);
            }
            ssp[k] = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    } else {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = *reinterpret_cast<const float4*>(R + (size_t) k * kHcD + col);
            if (apply) {
                const float gw = 2.0f * ep2_hc_sigmoid(inj_prev[(size_t) k * kHcC + c] * 0.25f);
                const float4 b = *reinterpret_cast<const float4*>(bo_prev + (size_t) k * kHcN + col_bo);
                r.x = fmaf(b.x, gw, r.x);
                r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z);
                r.w = fmaf(b.w, gw, r.w);
            }
            ssp[k] = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = ep2_hc_warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w][t];
        ssg[t * kHcNkc + kc] = s;
    }
    if (nrows == 0) return;

#pragma unroll
    for (int r = 0; r < kHcRpw; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        const uint8_t* row_q8 = inj_bf16
                                    ? nullptr
                                    : (wb + (size_t) (row0 + r) * (kHcD / 32) * kHcQ8B +
                                       (size_t) kc * (kHcKc / 32) * kHcQ8B);
#pragma unroll
        for (int s = 0; s < kHcSpb; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(
                    w_inject + (size_t) row0 * kHcD + (size_t) kc * kHcKc + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                const uint8_t* blk = row_q8 + (4 * s + bl) * kHcQ8B;
                const float dq = ep2_hc_half(ep2_hc_ld16(blk));
                const uint32_t qv = ep2_hc_ld16(blk + 2 + 4 * sub) | (ep2_hc_ld16(blk + 4 + 4 * sub) << 16);
                w = ep2_hc_q8_four(qv, dq);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]);
                acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]);
                acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? (kHcLr + warp) : (row0 + r);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = ep2_hc_warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * kHcNkc + kc) * kHcPr + prow] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(512, 2)
ep2_hc_q8_up_pascal_kernel(float* __restrict__ R, const float* __restrict__ bo_prev,
                           const float* __restrict__ inj_prev, bool apply,
                           const float* __restrict__ w_norm, const uint8_t* __restrict__ q8_up,
                           const float* __restrict__ part, const float* __restrict__ ssg,
                           float eps, float* __restrict__ rs_out, float* __restrict__ inject_out,
                           float* __restrict__ mixed_out, Ep2Q81Block* __restrict__ q8_mixed_out) {
    __shared__ __align__(16) float s_lo[T][kHcLr];
    __shared__ float s_rs[T][kHcC];
    __shared__ float s_mix[T][33];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    if (t < T * kHcC) {
        const int k = t >> 2;
        const int c = t & 3;
        const float ss = ssg[k * kHcNkc + c * kHcCps] + ssg[k * kHcNkc + c * kHcCps + 1];
        const float r = rsqrtf(ss / (float) kHcN + eps);
        s_rs[k][c] = r;
        if (blockIdx.x == 0 && rs_out != nullptr) rs_out[t] = r;
    }
    __syncthreads();
    for (int i = t; i < T * kHcPr; i += 512) {
        const int k = i / kHcPr;
        const int r = i - k * kHcPr;
        if (r >= kHcLr && (blockIdx.x != 0 || inject_out == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHcC; ++c) {
            const float p = part[((size_t) k * kHcNkc + c * kHcCps) * kHcPr + r] +
                            part[((size_t) k * kHcNkc + c * kHcCps + 1) * kHcPr + r];
            sum = fmaf(s_rs[k][c], p, sum);
        }
        if (r < kHcLr) {
            const float x = sum / (float) kHcC;
            s_lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            inject_out[(size_t) k * kHcC + (r - kHcLr)] = sum;
        }
    }
    __syncthreads();

    const int d0 = (int) blockIdx.x * 32;
    const int v0 = 4 * lane;
    const int v1 = 4 * lane + 128;
    const int blk0_off = (v0 >> 5) * kHcQ8B;
    const int blk1_off = (v1 >> 5) * kHcQ8B;
    const int sub_off = v0 & 31;

#pragma unroll
    for (int col_it = 0; col_it < 2; ++col_it) {
        const int col = col_it * 16 + warp;
        const int d = d0 + col;
        float my_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kHcC; ++c) {
            const size_t w_row = (size_t) c * kHcN + (size_t) d;
            const uint8_t* row_q8 = q8_up + w_row * (kHcLr / 32) * kHcQ8B;
            const uint8_t* b0 = row_q8 + blk0_off;
            const uint8_t* b1 = row_q8 + blk1_off;
            const float4 w0 = ep2_hc_q8_four(ep2_hc_ld16(b0 + 2 + sub_off) | (ep2_hc_ld16(b0 + 4 + sub_off) << 16),
                                             ep2_hc_half(ep2_hc_ld16(b0)));
            const float4 w1 = ep2_hc_q8_four(ep2_hc_ld16(b1 + 2 + sub_off) | (ep2_hc_ld16(b1 + 4 + sub_off) << 16),
                                             ep2_hc_half(ep2_hc_ld16(b1)));
            float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
            if (lane < T) {
                const size_t r_idx = (size_t) lane * kHcD + w_row;
                rv = R[r_idx];
                wn = w_norm[w_row];
                if (apply) {
                    bo = bo_prev[(size_t) lane * kHcN + (size_t) d];
                    ip = inj_prev[(size_t) lane * kHcC + c];
                }
            }
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x0 = *reinterpret_cast<const float4*>(&s_lo[k][v0]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s_lo[k][v1]);
                float acc = fmaf(w0.x, x0.x, 0.0f);
                acc = fmaf(w0.y, x0.y, acc);
                acc = fmaf(w0.z, x0.z, acc);
                acc = fmaf(w0.w, x0.w, acc);
                acc = fmaf(w1.x, x1.x, acc);
                acc = fmaf(w1.y, x1.y, acc);
                acc = fmaf(w1.z, x1.z, acc);
                acc = fmaf(w1.w, x1.w, acc);
                acc = ep2_hc_warp_sum(acc);
                if (lane == k) mine = acc;
            }
            if (lane < T) {
                if (apply) {
                    rv = fmaf(bo, 2.0f * ep2_hc_sigmoid(ip * 0.25f), rv);
                    R[(size_t) lane * kHcD + w_row] = rv;
                }
                const float x = rv * wn * s_rs[lane][c];
                my_sum += x * ep2_hc_sigmoid(mine);
            }
        }
        if (lane < T) {
            s_mix[lane][col] = my_sum / (float) kHcC;
        }
    }
    __syncthreads();
    if (warp < T) {
        const float xi = s_mix[warp][lane];
        mixed_out[(size_t) warp * kHcN + (size_t) (d0 + lane)] = xi;
        if (q8_mixed_out != nullptr) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            Ep2Q81Block* y = q8_mixed_out + (size_t) warp * (kHcN >> 5) + (size_t) blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template <int T>
void launch_ep2_hc_q8_pascal_t(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                               const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
                               const uint8_t* q8_inject, const uint16_t* w_inject,
                               float eps, float* scratch, float* rs_out,
                               float* inject_out, float* mixed_out, void* q8_mixed_out, cudaStream_t cs) {
    float* part = scratch;
    float* ssg = scratch + (size_t) T * kHcNkc * kHcPr;
    const bool has_inject = (inject_out != nullptr && (q8_inject != nullptr || w_inject != nullptr));
    const unsigned down_gx = (unsigned) (kHcFullRg + (has_inject ? 1 : 0));
    ep2_hc_q8_down_pascal_kernel<T><<<dim3(down_gx, kHcNkc), 256, 0, cs>>>(
        R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_inject, w_inject, part, ssg);
    ep2_hc_q8_up_pascal_kernel<T><<<kHcN / 32, 512, 0, cs>>>(
        R, bo_prev, inj_prev, apply, w_norm, q8_up, part, ssg, eps, rs_out, inject_out, mixed_out,
        static_cast<Ep2Q81Block*>(q8_mixed_out));
}

template <int T>
void launch_ep2_hc_q8_split_t(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                              const float* w_norm, const uint8_t* q8_down_half, const uint8_t* q8_up_half,
                              int up_stream_stride, const uint8_t* q8_inject, const uint16_t* w_inject,
                              float eps, float* scratch, float* rs_out, float* lo_out,
                              float* inject_out, float* mixed_out, void* q8_mixed_out,
                              float* peer_buf, const float* local_buf, int stride_floats,
                              uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                              const uint32_t* d_win_gen, uint32_t& step, int rank,
                              unsigned long long timeout_cycles, cudaStream_t cs) {
    float* part = scratch;
    float* ssg = scratch + (size_t) T * kHcNkc * kHcHalfPr;
    const bool has_inject = (inject_out != nullptr);
    const unsigned down_gx = (unsigned) (kHcHalfRg + ((rank == 0 && has_inject) ? 1 : 0));
    ep2_hc_q8_down_half_kernel<T><<<dim3(down_gx, kHcNkc), 256, 0, cs>>>(
        R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_inject, w_inject, part, ssg);
    ep2_hc_q8_reduce_gather_lo_kernel<<<1, 256, 0, cs>>>(
        part, ssg, eps, T, has_inject, rs_out, lo_out, inject_out,
        peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag,
        d_win_gen, step++, rank, timeout_cycles);
    ep2_hc_q8_up_half_kernel<T><<<kHcHalfN / 8, 256, 0, cs>>>(
        R, bo_prev, inj_prev, apply, w_norm, q8_up_half, up_stream_stride, rs_out, lo_out, mixed_out, rank);
    ep2_hc_q8_gather_mixed_kernel<<<1, 256, 0, cs>>>(
        mixed_out, static_cast<Ep2Q81Block*>(q8_mixed_out), R, bo_prev, inj_prev, apply, T,
        peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag,
        d_win_gen, step++, rank, timeout_cycles);
}

}  // namespace

void ep2_hc_q8_pascal_multi(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                            const float* w_norm, const uint8_t* q8_down, const uint8_t* q8_up,
                            const uint8_t* q8_inject, const uint16_t* w_inject,
                            float eps, int n_tok, float* scratch, float* rs_out,
                            float* inject_out, float* mixed_out, void* q8_mixed_out, void* stream) {
    if (n_tok < 1 || n_tok > 8) {
        std::fprintf(stderr, "ep2_hc_q8_pascal_multi: invalid n_tok=%d\n", n_tok);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_ep2_hc_q8_pascal_t<1>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 2: launch_ep2_hc_q8_pascal_t<2>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 3: launch_ep2_hc_q8_pascal_t<3>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 4: launch_ep2_hc_q8_pascal_t<4>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 5: launch_ep2_hc_q8_pascal_t<5>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 6: launch_ep2_hc_q8_pascal_t<6>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        case 7: launch_ep2_hc_q8_pascal_t<7>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
        default: launch_ep2_hc_q8_pascal_t<8>(R, bo_prev, inj_prev, apply, w_norm, q8_down, q8_up, q8_inject, w_inject, eps, scratch, rs_out, inject_out, mixed_out, q8_mixed_out, cs); break;
    }
    check("ep2_hc_q8_pascal_multi");
}

void ep2_hc_q8_split_multi(float* R, const float* bo_prev, const float* inj_prev, bool apply,
                           const float* w_norm, const uint8_t* q8_down_half, const uint8_t* q8_up_half,
                           int up_stream_stride, const uint8_t* q8_inject, const uint16_t* w_inject,
                           float eps, int n_tok, float* scratch, float* rs_out, float* lo_out,
                           float* inject_out, float* mixed_out, void* q8_mixed_out,
                           float* peer_buf, const float* local_buf, int stride_floats,
                           uint32_t* peer_flag, const uint32_t* local_flag, uint32_t* err_flag,
                           const uint32_t* d_win_gen, uint32_t& step, int rank,
                           unsigned long long timeout_cycles, void* stream) {
    if (n_tok < 1 || n_tok > 8) {
        std::fprintf(stderr, "ep2_hc_q8_split_multi: invalid n_tok=%d\n", n_tok);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_ep2_hc_q8_split_t<1>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 2: launch_ep2_hc_q8_split_t<2>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 3: launch_ep2_hc_q8_split_t<3>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 4: launch_ep2_hc_q8_split_t<4>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 5: launch_ep2_hc_q8_split_t<5>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 6: launch_ep2_hc_q8_split_t<6>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        case 7: launch_ep2_hc_q8_split_t<7>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
        default: launch_ep2_hc_q8_split_t<8>(R, bo_prev, inj_prev, apply, w_norm, q8_down_half, q8_up_half, up_stream_stride, q8_inject, w_inject, eps, scratch, rs_out, lo_out, inject_out, mixed_out, q8_mixed_out, peer_buf, local_buf, stride_floats, peer_flag, local_flag, err_flag, d_win_gen, step, rank, timeout_cycles, cs); break;
    }
    check("ep2_hc_q8_split_multi");
}

}  // namespace strata::kernels
