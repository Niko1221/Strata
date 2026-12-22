// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/kernels/kv_stream.hpp"
#include "strata/core/host_ranges.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.
__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    __syncthreads();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2)
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;   // ids are ascending: one lookup per block
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);   // (#783, stuchapin909) most threads see none: skip the shared atomic
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int need = s_nmiss, n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body(m, ids, steps, n_q, cap, page_size);
}

// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
__global__ void __launch_bounds__(RT) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
__global__ void copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
__global__ void copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        for (int a = 0; a < r.n; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            for (int i = threadIdx.x; i < r.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (long long i = i0; i < m.n_blocks; i += st) m.page_table[i] = -1;
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

// ================= STRATA_KV_STREAM_FAST=1 (opt-in, 0-ULP bitwise exact) =================
// Eliminates:
//   1. STACK:88 local-memory spills in copy_kernel / copy_groups_kernel (via compile-time FlatRuns<N_RUNS>).
//   2. 4 serial PCIe round-trips per missed block (issues all N_RUNS array loads concurrently in 1 wave).
//   3. Runtime signed integer divisions (qi[i] / page_size) and 75% idle threads in resolve_body
//      (via 128-bit int4 vectorized page lookup + pow2 bitshifts + redundant slot_stamp write skip).
//   4. Undersized grid launches on wide GPUs (scales copy_x from cached SM count, e.g. 170 on RTX 5090).

bool kv_stream_fast_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_KV_STREAM_FAST");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

int kv_stream_sm_count() {
    static std::atomic<int> sms_of[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 96;
    }
    int v = sms_of[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int s = 96;
        if (cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || s <= 0) {
            cudaGetLastError();
            s = 96;
        }
        v = s;
        sms_of[dev].store(v, std::memory_order_release);
    }
    return v;
}

int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int sh = 0;
    while (v > 1) { v >>= 1; ++sh; }
    return sh;
}

template <typename T>
__device__ __forceinline__ T ld_ro(const T* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    return __ldcs(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void st_cs_u4(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    __stcs(p, v);
#else
    *p = v;
#endif
}

template <int N_RUNS>
struct FlatRuns {
    const uint8_t* src[N_RUNS];
    uint8_t* dst[N_RUNS];
    int len[N_RUNS];
};

template <int N_RUNS>
struct KvCopyGroupsFlat {
    const int32_t* ctl[kKvResolveMaxGroups];
    const int32_t* miss_block[kKvResolveMaxGroups];
    const int32_t* miss_slot[kKvResolveMaxGroups];
    FlatRuns<N_RUNS> runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroupsFlat<4>) <= 2048, "sm_86 4KB kernel param limit");

__device__ __forceinline__ void probe_block_fast(KvStreamMap& m, int b, int epoch, int& s_nmiss) {
    const int sl = m.page_table[b];
    if (sl >= 0) {
        if (m.slot_stamp[sl] != epoch) {
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
        }
    } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
        m.miss_block[atomicAdd(&s_nmiss, 1)] = b;
    }
}

__device__ __forceinline__ void resolve_body_fast(KvStreamMap m, const int32_t* __restrict__ ids,
                                                  const int32_t* __restrict__ steps, int n_q, int cap,
                                                  int page_shift, int page_size) {
    __shared__ int s_nmiss, s_cut;
    __shared__ int warp_sums[32];
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) s_nmiss = 0;
    __syncthreads();

    int lookups = 0;
    // Per-row 16-byte alignment peeling enables 128-bit int4 vectorized lookups for ANY cap (including production cap=2051).
    const bool fast_vec4 = (page_shift == 2) && (((uintptr_t) ids & 3u) == 0);
    if (fast_vec4) {
        const int w0 = ld_ro(steps + kStepWidth);
        bool same_w = (w0 > 0);
        for (int q = 1; same_w && q < n_q; ++q) {
            if (ld_ro(steps + q * kStepCount + kStepWidth) != w0) same_w = false;
        }
        if (same_w) {
            const int stride4 = (w0 + 3) >> 2;
            int s4_shift = -1;
            if ((stride4 & (stride4 - 1)) == 0) {
                int t = stride4;
                s4_shift = 0;
                while (t > 1) { t >>= 1; ++s4_shift; }
            }
            const int s4_mask = stride4 - 1;
            const int total4 = n_q * stride4;
            for (int idx = threadIdx.x; idx < total4; idx += RT) {
                const int q = (s4_shift >= 0) ? (idx >> s4_shift) : (idx / stride4);
                const int j = (s4_shift >= 0) ? (idx & s4_mask) : (idx - q * stride4);
                const int32_t* qi = ids + (long long) q * cap;
                const int head = (int) ((-(reinterpret_cast<uintptr_t>(qi) >> 2)) & 3u);
                if (j == 0 && head > 0) {
                    const int hend = head < w0 ? head : w0;
                    int prev_b = -1;
                    for (int i = 0; i < hend; ++i) {
                        const int b = ld_ro(qi + i) >> 2;
                        if (b != prev_b) { ++lookups; probe_block_fast(m, b, epoch, s_nmiss); prev_b = b; }
                    }
                }
                const int base = head + (j << 2);
                if (base + 3 < w0) {
                    const int4 v = ld_ro(reinterpret_cast<const int4*>(qi + base));
                    const int b0 = v.x >> 2, b1 = v.y >> 2, b2 = v.z >> 2, b3 = v.w >> 2;
                    const int prev_b = (base > 0) ? (ld_ro(qi + base - 1) >> 2) : -1;
                    if (b0 == b1 && b1 == b2 && b2 == b3) {
                        if (b0 != prev_b) { ++lookups; probe_block_fast(m, b0, epoch, s_nmiss); }
                    } else {
                        if (b0 != prev_b) { ++lookups; probe_block_fast(m, b0, epoch, s_nmiss); }
                        if (b1 != b0)     { ++lookups; probe_block_fast(m, b1, epoch, s_nmiss); }
                        if (b2 != b1)     { ++lookups; probe_block_fast(m, b2, epoch, s_nmiss); }
                        if (b3 != b2)     { ++lookups; probe_block_fast(m, b3, epoch, s_nmiss); }
                    }
                } else if (base < w0) {
                    int prev_b = (base > 0) ? (ld_ro(qi + base - 1) >> 2) : -1;
                    for (int i = base; i < w0; ++i) {
                        const int b = ld_ro(qi + i) >> 2;
                        if (b != prev_b) { ++lookups; probe_block_fast(m, b, epoch, s_nmiss); prev_b = b; }
                    }
                }
            }
        } else {
            for (int q = 0; q < n_q; ++q) {
                const int width = ld_ro(steps + q * kStepCount + kStepWidth);
                if (width <= 0) continue;
                const int32_t* qi = ids + (long long) q * cap;
                const int head = (int) ((-(reinterpret_cast<uintptr_t>(qi) >> 2)) & 3u);
                const int stride4 = (width + 3) >> 2;
                for (int j = threadIdx.x; j < stride4; j += RT) {
                    if (j == 0 && head > 0) {
                        const int hend = head < width ? head : width;
                        int prev_b = -1;
                        for (int i = 0; i < hend; ++i) {
                            const int b = ld_ro(qi + i) >> 2;
                            if (b != prev_b) { ++lookups; probe_block_fast(m, b, epoch, s_nmiss); prev_b = b; }
                        }
                    }
                    const int base = head + (j << 2);
                    if (base + 3 < width) {
                        const int4 v = ld_ro(reinterpret_cast<const int4*>(qi + base));
                        const int b0 = v.x >> 2, b1 = v.y >> 2, b2 = v.z >> 2, b3 = v.w >> 2;
                        const int prev_b = (base > 0) ? (ld_ro(qi + base - 1) >> 2) : -1;
                        if (b0 == b1 && b1 == b2 && b2 == b3) {
                            if (b0 != prev_b) { ++lookups; probe_block_fast(m, b0, epoch, s_nmiss); }
                        } else {
                            if (b0 != prev_b) { ++lookups; probe_block_fast(m, b0, epoch, s_nmiss); }
                            if (b1 != b0)     { ++lookups; probe_block_fast(m, b1, epoch, s_nmiss); }
                            if (b2 != b1)     { ++lookups; probe_block_fast(m, b2, epoch, s_nmiss); }
                            if (b3 != b2)     { ++lookups; probe_block_fast(m, b3, epoch, s_nmiss); }
                        }
                    } else if (base < width) {
                        int prev_b = (base > 0) ? (ld_ro(qi + base - 1) >> 2) : -1;
                        for (int i = base; i < width; ++i) {
                            const int b = ld_ro(qi + i) >> 2;
                            if (b != prev_b) { ++lookups; probe_block_fast(m, b, epoch, s_nmiss); prev_b = b; }
                        }
                    }
                }
            }
        }
    } else {
        const bool pow2 = (page_shift >= 0);
        for (int q = 0; q < n_q; ++q) {
            const int width = ld_ro(steps + q * kStepCount + kStepWidth);
            if (width <= 0) continue;
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = threadIdx.x; i < width; i += RT) {
                const int id = ld_ro(qi + i);
                const int b = pow2 ? (id >> page_shift) : (id / page_size);
                if (i > 0) {
                    const int prev = ld_ro(qi + i - 1);
                    const int pb = pow2 ? (prev >> page_shift) : (prev / page_size);
                    if (pb == b) continue;
                }
                ++lookups;
                probe_block_fast(m, b, epoch, s_nmiss);
            }
        }
    }

    // Block-wide lookup sum via 32-lane warp reduction (zero shared-memory atomic contention).
    for (int o = 16; o > 0; o >>= 1) lookups += __shfl_down_sync(0xffffffffu, lookups, o);
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = lookups;
    __syncthreads();
    int total_lookups = 0;
    if (threadIdx.x < 32) {
        int v = warp_sums[threadIdx.x];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        total_lookups = v;
    }

    const int need = s_nmiss;
    if (need == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) total_lookups;
            c[2] += 1ull;
        }
        return;
    }
    // Fence warp 0's read of warp_sums[0..31] above before warps 1..31 overwrite warp_sums in block_scan.
    __syncthreads();

    const int n = (int) m.n_slots;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        int j = hand + (int) threadIdx.x;
        if (j >= n) j -= n;
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand += cut;
        if (hand >= n) hand -= n;
        __syncthreads();
    }

    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) total_lookups;
        c[2] += 1ull;
    }
}

__global__ void __launch_bounds__(RT) resolve_fast_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ steps, int n_q, int cap,
                                                          int page_shift, int page_size) {
    resolve_body_fast(m, ids, steps, n_q, cap, page_shift, page_size);
}

__global__ void __launch_bounds__(RT) resolve_groups_fast_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int cap,
                                                                 int page_shift, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body_fast(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_shift,
                      page_size);
}

template <int N_RUNS, int BLOCK>
__device__ __forceinline__ void copy_flat_body(const int32_t* __restrict__ ctl,
                                               const int32_t* __restrict__ miss_block,
                                               const int32_t* __restrict__ miss_slot,
                                               const FlatRuns<N_RUNS>& r) {
    const int need = ctl[2];
    if (need <= 0) return;
    bool fits_one_wave = true;
    #pragma unroll
    for (int a = 0; a < N_RUNS; ++a)
        if ((r.len[a] >> 4) > BLOCK) fits_one_wave = false;
    if (fits_one_wave) {
        for (int k = blockIdx.x; k < need; k += gridDim.x) {
            const long long b = miss_block[k], sl = miss_slot[k];
            uint4 vals[N_RUNS];
            #pragma unroll
            for (int a = 0; a < N_RUNS; ++a) {
                const int n16 = r.len[a] >> 4;
                if ((int) threadIdx.x < n16)
                    vals[a] = ld_cs_u4(reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]) + threadIdx.x);
            }
            #pragma unroll
            for (int a = 0; a < N_RUNS; ++a) {
                const int n16 = r.len[a] >> 4;
                if ((int) threadIdx.x < n16)
                    st_cs_u4(reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]) + threadIdx.x, vals[a]);
            }
        }
        return;
    }
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        #pragma unroll
        for (int a = 0; a < N_RUNS; ++a) {
            const uint4* sp = reinterpret_cast<const uint4*>(r.src[a] + b * r.len[a]);
            uint4* dp = reinterpret_cast<uint4*>(r.dst[a] + sl * r.len[a]);
            const int n16 = r.len[a] >> 4;
            int i = threadIdx.x;
            for (; i + BLOCK < n16; i += 2 * BLOCK) {
                const uint4 v0 = ld_cs_u4(sp + i);
                const uint4 v1 = ld_cs_u4(sp + i + BLOCK);
                st_cs_u4(dp + i, v0);
                st_cs_u4(dp + i + BLOCK, v1);
            }
            for (; i < n16; i += BLOCK) st_cs_u4(dp + i, ld_cs_u4(sp + i));
        }
    }
}

template <int N_RUNS, int BLOCK>
__global__ void __launch_bounds__(BLOCK) copy_fast_kernel(const int32_t* __restrict__ ctl,
                                                          const int32_t* __restrict__ miss_block,
                                                          const int32_t* __restrict__ miss_slot,
                                                          FlatRuns<N_RUNS> r) {
    copy_flat_body<N_RUNS, BLOCK>(ctl, miss_block, miss_slot, r);
}

template <int N_RUNS, int BLOCK>
__global__ void __launch_bounds__(BLOCK) copy_groups_fast_kernel(KvCopyGroupsFlat<N_RUNS> cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    copy_flat_body<N_RUNS, BLOCK>(cg.ctl[g], cg.miss_block[g], cg.miss_slot[g], cg.runs[g]);
}

template <int N_RUNS>
void launch_copy_fast(const KvStreamMap& m, const Runs& r, unsigned grid, cudaStream_t cs) {
    FlatRuns<N_RUNS> fr{};
    int max16 = 0;
    for (int a = 0; a < N_RUNS; ++a) {
        fr.src[a] = r.src[a];
        fr.dst[a] = r.dst[a];
        fr.len[a] = r.len[a];
        if ((r.len[a] >> 4) > max16) max16 = r.len[a] >> 4;
    }
    if (max16 <= 128)
        copy_fast_kernel<N_RUNS, 128><<<grid, 128, 0, cs>>>(m.ctl, m.miss_block, m.miss_slot, fr);
    else
        copy_fast_kernel<N_RUNS, 256><<<grid, 256, 0, cs>>>(m.ctl, m.miss_block, m.miss_slot, fr);
}

template <int N_RUNS>
void launch_copy_groups_fast(const KvCopyGroups& cg, unsigned copy_x, cudaStream_t cs) {
    KvCopyGroupsFlat<N_RUNS> fg{};
    fg.ng = cg.ng;
    int max16 = 0;
    for (int i = 0; i < cg.ng; ++i) {
        fg.ctl[i] = cg.ctl[i];
        fg.miss_block[i] = cg.miss_block[i];
        fg.miss_slot[i] = cg.miss_slot[i];
        for (int a = 0; a < N_RUNS; ++a) {
            fg.runs[i].src[a] = cg.runs[i].src[a];
            fg.runs[i].dst[a] = cg.runs[i].dst[a];
            fg.runs[i].len[a] = cg.runs[i].len[a];
            if ((cg.runs[i].len[a] >> 4) > max16) max16 = cg.runs[i].len[a] >> 4;
        }
    }
    const dim3 grid(copy_x, (unsigned) fg.ng);
    if (max16 <= 128)
        copy_groups_fast_kernel<N_RUNS, 128><<<grid, 128, 0, cs>>>(fg);
    else
        copy_groups_fast_kernel<N_RUNS, 256><<<grid, 256, 0, cs>>>(fg);
}


// ================================ --kv-pool shared resident VRAM kernels ================================

struct SharedResolveArgs {
    SharedKvStreamMap map;
    int owner[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(SharedResolveArgs) <= 2048, "sm_86 4KB kernel param limit");

struct SharedCopyArgs {
    int32_t* ctl;
    const int32_t* miss_owner;
    const int32_t* miss_block;
    const int32_t* miss_slot;
    KvHostSlab* owner_slabs[kKvSharedMaxOwners];
    uint8_t* dst[4];
    int len[4];
    int n_runs;
    int slab_shift;
    int slab_mask;
};
static_assert(sizeof(SharedCopyArgs) <= 2048, "sm_86 4KB kernel param limit");

__global__ void __launch_bounds__(RT) resolve_shared_kernel(SharedResolveArgs a, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap,
                                                            int page_size) {
    __shared__ int s_nmiss, s_overflow, s_lookups, s_cut;
    __shared__ unsigned int s_overflow_mask;
    __shared__ int warp_sums[32];
    const SharedKvStreamMap m = a.map;
    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_overflow = 0; s_overflow_mask = 0u; s_lookups = 0; }
    __syncthreads();

    // 1. Walk all query rows across all active owner groups: stamp hits with this epoch, claim misses once (-1 -> -2).
    int lookups = 0;
    const int n_slots_i = (int) m.n_slots;
    for (int g = 0; g < a.ng; ++g) {
        const int ow = a.owner[g];
        int32_t* pt = m.page_tables[ow];
        const int q0 = a.first[g], q1 = q0 + a.ntok[g];
        for (int q = q0; q < q1; ++q) {
            const int width = steps[q * kStepCount + kStepWidth];
            const int32_t* qi = ids + (long long) q * cap;
            for (int i = threadIdx.x; i < width; i += RT) {
                const int b = qi[i] / page_size;
                if (i > 0 && qi[i - 1] / page_size == b) continue;
                ++lookups;
                const int sl = pt[b];
                if (sl >= 0) {
                    m.slot_stamp[sl] = epoch;
                    m.slot_ref[sl] = 1;
                } else if (sl == -1 && atomicCAS(&pt[b], -1, -2) == -1) {
                    const int idx = atomicAdd(&s_nmiss, 1);
                    if (idx < n_slots_i) {
                        m.miss_owner[idx] = ow;
                        m.miss_block[idx] = b;
                    } else {
                        // Overflow guard: never write past miss_owner/miss_block[n_slots]; restore page_table entry.
                        pt[b] = -1;
                        atomicAdd(&s_overflow, 1);
                        atomicOr(&s_overflow_mask, 1u << ow);
                    }
                }
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // 2. Shared CLOCK sweep over n_slots: never evict any slot stamped with this epoch (pinned by any owner in this window).
    const int need = s_nmiss < n_slots_i ? s_nmiss : n_slots_i;
    const int n = n_slots_i;
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_owner[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }

    // 3. Evict old (owner, block) and install new (owner, block) into shared slots.
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int ow = m.miss_owner[k];
        const int b = m.miss_block[k];
        if (k >= placed) {
            m.page_tables[ow][b] = -1;
            atomicOr(&s_overflow_mask, 1u << ow);
            continue;
        }
        const int sl = m.miss_slot[k];
        const int old_o = m.slot_owner[sl];
        const int old_b = m.slot_block[sl];
        if (old_o >= 0 && old_b >= 0) m.page_tables[old_o][old_b] = -1;
        m.slot_owner[sl] = ow;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_tables[ow][b] = sl;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need || s_overflow > 0) {
            m.ctl[3] += 1;
            if (m.host_overflow != nullptr) {
                unsigned int mask = s_overflow_mask;
                if (mask == 0u) {
                    for (int g = 0; g < a.ng; ++g) mask |= (1u << a.owner[g]);
                }
                for (int ow = 0; ow < m.n_owners; ++ow) {
                    if (mask & (1u << ow)) m.host_overflow[ow] = 1;
                }
                __threadfence_system();
            }
        }
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

__global__ void copy_shared_kernel(SharedCopyArgs c) {
    const int need = c.ctl[2];
    if (need <= 0) return;
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const int ow = c.miss_owner[k];
        const long long b = c.miss_block[k], sl = c.miss_slot[k];
        const KvHostSlab hs = c.owner_slabs[ow][b >> c.slab_shift];
        const long long lb = b & c.slab_mask;
        for (int a = 0; a < c.n_runs; ++a) {
            const uint4* src = reinterpret_cast<const uint4*>(hs.p[a] + lb * c.len[a]);
            uint4* dst = reinterpret_cast<uint4*>(c.dst[a] + sl * c.len[a]);
            for (int i = threadIdx.x; i < c.len[a] / 16; i += blockDim.x) dst[i] = src[i];
        }
    }
}

__global__ void shared_reset_kernel(SharedKvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    for (int ow = 0; ow < m.n_owners; ++ow) {
        int32_t* pt = m.page_tables[ow];
        if (!pt) continue;
        for (long long i = i0; i < m.n_blocks; i += st) pt[i] = -1;
    }
    for (long long i = i0; i < m.n_slots; i += st) {
        m.slot_owner[i] = -1;
        m.slot_block[i] = -1;
        m.slot_stamp[i] = -1;
        m.slot_ref[i] = 0;
    }
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void shared_invalidate_owner_kernel(SharedKvStreamMap m, int owner) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    int32_t* pt = m.page_tables[owner];
    if (pt) {
        for (long long i = i0; i < m.n_blocks; i += st) pt[i] = -1;
    }
    for (long long i = i0; i < m.n_slots; i += st) {
        if (m.slot_owner[i] == owner) {
            m.slot_owner[i] = -1;
            m.slot_block[i] = -1;
            m.slot_stamp[i] = -1;
            m.slot_ref[i] = 0;
        }
    }
}

__global__ void shared_transfer_owner_kernel(SharedKvStreamMap m, int from_owner, int to_owner,
                                             long long n_blocks_keep) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    int32_t* fpt = m.page_tables[from_owner];
    int32_t* tpt = m.page_tables[to_owner];
    for (long long i = i0; i < m.n_slots; i += st) {
        const int ow = m.slot_owner[i];
        if (ow == to_owner) {
            m.slot_owner[i] = -1;
            m.slot_block[i] = -1;
            m.slot_stamp[i] = -1;
            m.slot_ref[i] = 0;
        } else if (ow == from_owner) {
            if (m.slot_block[i] < n_blocks_keep) {
                m.slot_owner[i] = to_owner;
            } else {
                m.slot_owner[i] = -1;
                m.slot_block[i] = -1;
                m.slot_stamp[i] = -1;
                m.slot_ref[i] = 0;
            }
        }
    }
    if (fpt && tpt) {
        for (long long b = i0; b < m.n_blocks; b += st) {
            const int32_t v = b < n_blocks_keep ? fpt[b] : -1;
            tpt[b] = v;
            fpt[b] = -1;
        }
    }
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const Runs r = runs_of(slots, host, fmt, s);
    if (kv_stream_fast_enabled()) {
        const int ps = (int) s.page_size;
        resolve_fast_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, pow2_shift(ps), ps);
        check("resolve fast");
        const unsigned grid = (unsigned) std::min(std::max(kv_stream_sm_count(), 96), 256);
        if (r.n == 4) launch_copy_fast<4>(m, r, grid, cs);
        else if (r.n == 3) launch_copy_fast<3>(m, r, grid, cs);
        else if (r.n == 2) launch_copy_fast<2>(m, r, grid, cs);
        else copy_kernel<<<96, 128, 0, cs>>>(m, r);
        check("copy fast");
        return;
    }
    resolve_kernel<<<1, RT, 0, cs>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    copy_kernel<<<96, 128, 0, cs>>>(m, r);
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxBatchGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxBatchGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // Validate every group and enforce cross-slot disjointness across the entire batch before launching any chunk.
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const bool fast_on = kv_stream_fast_enabled();
    const int sms = fast_on ? kv_stream_sm_count() : 96;
    for (int off = 0; off < g.ng; off += kKvResolveMaxGroups) {
        const int n = std::min(kKvResolveMaxGroups, g.ng - off);
        KvResolveMapGroups mg{};
        KvCopyGroups cg{};
        mg.ng = cg.ng = n;
        for (int i = 0; i < n; ++i) {
            const int src = off + i;
            mg.map[i] = g.map[src];
            mg.first[i] = g.first[src];
            mg.ntok[i] = g.ntok[src];
            cg.ctl[i] = g.map[src].ctl;
            cg.miss_block[i] = g.map[src].miss_block;
            cg.miss_slot[i] = g.map[src].miss_slot;
            cg.runs[i] = runs_of(g.slots[src], g.host[src], g.fmt[src], s);
        }
        if (fast_on) {
            const int ps = (int) s.page_size;
            resolve_groups_fast_kernel<<<(unsigned) n, RT, 0, cs>>>(mg, ids, steps, (int) cap, pow2_shift(ps), ps);
            check("resolve groups fast");
            const int n0 = cg.runs[0].n;
            bool same_n = true;
            for (int i = 1; i < n; ++i)
                if (cg.runs[i].n != n0) same_n = false;
            const unsigned copy_x = n <= 1
                ? (unsigned) std::min(std::max(sms, 96), 256)
                : (unsigned) std::min(std::max(64, sms / n), 128);
            if (same_n && n0 == 4) launch_copy_groups_fast<4>(cg, copy_x, cs);
            else if (same_n && n0 == 3) launch_copy_groups_fast<3>(cg, copy_x, cs);
            else if (same_n && n0 == 2) launch_copy_groups_fast<2>(cg, copy_x, cs);
            else copy_groups_kernel<<<dim3(copy_x, (unsigned) n), 128, 0, cs>>>(cg);
            check("copy groups fast");
        } else {
            resolve_groups_kernel<<<(unsigned) n, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
            check("resolve groups");
            const unsigned copy_x = n <= 1 ? 96u : (n == 2 ? 48u : 32u);
            copy_groups_kernel<<<dim3(copy_x, (unsigned) n), 128, 0, cs>>>(cg);
            check("copy groups");
        }
    }
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (strata::core::copy_split_async(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a],
                                               (size_t) (run * r.len[a]), (cudaStream_t) stream) != cudaSuccess)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    if (host.cpu_slabs != nullptr) {
        const int64_t sb = 1ll << host.slab_blocks_shift;
        for (int64_t b = 0; b < n_blocks;) {
            const int64_t si = b >> host.slab_blocks_shift;
            const int64_t lb = b & host.slab_blocks_mask;
            const int64_t run = std::min<int64_t>(n_blocks - b, sb - lb);
            const KvHostSlab& hs = host.cpu_slabs[si];
            for (int a = 0; a < r.n; ++a)
                if (cudaMemcpyAsync(r.dst[a] + b * r.len[a], hs.p[a] + lb * r.len[a], (size_t) (run * r.len[a]),
                                    cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                    check("stage slab");
            b += run;
        }
        return;
    }
    for (int a = 0; a < r.n; ++a)
        if (strata::core::copy_split_async(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]),
                                           (cudaStream_t) stream) != cudaSuccess)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    if (host.cpu_slabs != nullptr) {
        const int64_t sb = 1ll << host.slab_blocks_shift;
        for (int64_t b = b0; b < b1;) {
            const int64_t si = b >> host.slab_blocks_shift;
            const int64_t lb = b & host.slab_blocks_mask;
            const int64_t run = std::min<int64_t>(b1 - b, sb - lb);
            const KvHostSlab& hs = host.cpu_slabs[si];
            for (int a = 0; a < r.n; ++a)
                if (cudaMemcpyAsync(hs.p[a] + lb * r.len[a], r.dst[a] + b * r.len[a], (size_t) (run * r.len[a]),
                                    cudaMemcpyDefault, (cudaStream_t) stream) != cudaSuccess)
                    check("unstage slab");
            b += run;
        }
        return;
    }
    for (int a = 0; a < r.n; ++a)
        if (strata::core::copy_split_async((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a],
                                           (size_t) ((b1 - b0) * r.len[a]), (cudaStream_t) stream) != cudaSuccess)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}


void kv_stream_shared_reset(const SharedKvStreamMap& m, void* stream) {
    shared_reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
    check("shared reset");
}

void kv_stream_shared_invalidate_owner(const SharedKvStreamMap& m, int owner, void* stream) {
    if (owner < 0 || owner >= m.n_owners) return;
    shared_invalidate_owner_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m, owner);
    check("shared invalidate owner");
}

void kv_stream_shared_transfer_owner(const SharedKvStreamMap& m, int from_owner, int to_owner,
                                     int64_t n_blocks_keep, void* stream) {
    if (from_owner < 0 || from_owner >= m.n_owners || to_owner < 0 || to_owner >= m.n_owners ||
        from_owner == to_owner)
        return;
    shared_transfer_owner_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m, from_owner, to_owner,
                                                                         (long long) n_blocks_keep);
    check("shared transfer owner");
}

void kv_stream_resolve_shared(const SharedKvResolve& r, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (r.ng <= 0) return;
    if (r.ng > kKvResolveMaxGroups || r.map.n_slots < RT) {
        std::fprintf(stderr, "kv_stream_resolve_shared: invalid ng=%d or n_slots=%lld; flagging overflow\n",
                     r.ng, (long long) r.map.n_slots);
        if (r.map.host_overflow != nullptr && r.map.n_owners > 0) {
            if (r.ng > 0 && r.ng <= kKvResolveMaxGroups) {
                for (int i = 0; i < r.ng; ++i) {
                    const int ow = r.owner[i];
                    if (ow >= 0 && ow < r.map.n_owners) {
                        (void) cudaMemsetAsync(r.map.host_overflow + ow, 1, sizeof(int32_t), (cudaStream_t) stream);
                    }
                }
            } else {
                (void) cudaMemsetAsync(r.map.host_overflow, 1, (size_t) r.map.n_owners * sizeof(int32_t),
                                       (cudaStream_t) stream);
            }
        }
        return;
    }
    SharedResolveArgs ra{};
    ra.map = r.map;
    ra.ng = r.ng;
    for (int i = 0; i < r.ng; ++i) {
        ra.owner[i] = r.owner[i];
        ra.first[i] = r.first[i];
        ra.ntok[i] = r.ntok[i];
    }
    const KvHostPools dummy{};
    const Runs runs = runs_of(r.slots, dummy, r.fmt, s);
    SharedCopyArgs ca{};
    ca.ctl = r.map.ctl;
    ca.miss_owner = r.map.miss_owner;
    ca.miss_block = r.map.miss_block;
    ca.miss_slot = r.map.miss_slot;
    for (int i = 0; i < kKvSharedMaxOwners; ++i) ca.owner_slabs[i] = r.map.owner_slabs[i];
    for (int a = 0; a < runs.n; ++a) {
        ca.dst[a] = runs.dst[a];
        ca.len[a] = runs.len[a];
    }
    ca.n_runs = runs.n;
    ca.slab_shift = r.map.slab_blocks_shift;
    ca.slab_mask = r.map.slab_blocks_mask;

    const cudaStream_t cs = (cudaStream_t) stream;
    resolve_shared_kernel<<<1, RT, 0, cs>>>(ra, ids, steps, (int) cap, (int) s.page_size);
    check("resolve shared");
    copy_shared_kernel<<<96, 128, 0, cs>>>(ca);
    check("copy shared");
}

KvStreamCounters kv_stream_shared_counters(const SharedKvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
