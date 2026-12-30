// Cleanroom FP16 HMMA Split-KV MLA Attention for Volta (sm_70) and Turing (sm_75).
//
// See mla_hmma_legacy.cuh for API contract, supported formats, and telemetry.
#include "mla_hmma_legacy.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace strata::hy4_flash::own {

namespace {

constexpr int kMaxDevices = 32;
constexpr int kThreads = 256;
constexpr int kR = 512;
constexpr int kP = 64;
constexpr int kW = kR + kP;       // 576
constexpr int kBN = 16;           // 16 keys per tile
constexpr int kUnit = 64;         // 64 keys per round-robin split unit (4 tiles of 16)
constexpr int kMaxSplit = 256;

std::atomic<std::uint64_t> g_mla_sm75_launches{0};
std::atomic<std::uint64_t> g_mla_sm70_launches{0};
std::atomic<std::uint64_t> g_mla_merge_launches{0};

__device__ __forceinline__ float neg_inf_dev() {
    return __int_as_float(static_cast<int>(0xFF800000u));
}

struct MlaDevArgs {
    const float* q_abs;
    const float* q_rope;
    std::int64_t qa_tok, qa_head;
    std::int64_t qr_tok, qr_head;
    const void* kv_cmpr;
    const void* k_pe;
    const std::int32_t* d_n_kv;
    const std::int32_t* d_n_kv_q;
    const std::int32_t* q_pos;
    const std::int32_t* kv_pos;
    const std::int32_t* sel_slots;
    const std::uint32_t* sel_mask;
    const float* sinks;
    float* part;
    float* pmd;
    float* latent_out;
    int n_head, n_tok, n_kv, n_kv_max, n_split;
    int causal_window, n_sel, mask_words, direct;
    float kq_scale;
};

// ---------------------------------------------------------------------------------------------------------------
// Visibility resolver (causal, sliding window, sparse gathered list, sparse bitmask)

__device__ __forceinline__ int live_n_kv(const MlaDevArgs& a, int t) {
    if (a.d_n_kv_q != nullptr) return min(__ldg(a.d_n_kv_q + t), a.n_kv_max);
    if (a.d_n_kv != nullptr) return min(__ldg(a.d_n_kv), a.n_kv_max);
    return min(a.n_kv, a.n_kv_max);
}

__device__ __forceinline__ int resolve_slot(const MlaDevArgs& a, int t, int nkv, int qpos, int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel_slots != nullptr) {
        slot = __ldg(a.sel_slots + static_cast<std::int64_t>(t) * a.n_sel + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask != nullptr) {
        const std::uint32_t w = __ldg(a.sel_mask + static_cast<std::int64_t>(t) * a.mask_words + (slot >> 5));
        if (((w >> (slot & 31)) & 1u) == 0u) return -1;
    }
    if (a.kv_pos != nullptr) {
        const int kp = __ldg(a.kv_pos + slot);
        if (kp > qpos) return -1;
        if (a.causal_window > 0 && (qpos - kp) >= a.causal_window) return -1;
    } else if (a.q_pos != nullptr) {
        if (slot > qpos) return -1;
        if (a.causal_window > 0 && (qpos - slot) >= a.causal_window) return -1;
    }
    return slot;
}

// Warp-wide fast visibility check over a 64-key unit (2 keys/lane, 1 ballot).
__device__ __forceinline__ bool unit_has_visible(const MlaDevArgs& a, int t, int nkv, int qpos, int u0, int end_idx, int lane) {
    if (a.sel_slots != nullptr) return true;
    if (a.kv_pos == nullptr && a.q_pos == nullptr && a.sel_mask == nullptr) return true;
    const int p0 = resolve_slot(a, t, nkv, qpos, u0 + lane, end_idx);
    const int p1 = resolve_slot(a, t, nkv, qpos, u0 + 32 + lane, end_idx);
    return __ballot_sync(0xFFFFFFFFu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

__device__ __forceinline__ float final_norm_mult(float m, float l, const float* sinks, int h) {
    if (sinks != nullptr) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == neg_inf_dev()) ? 0.0f : __expf(m - m2);
        const float den = l * f + __expf(sk - m2);
        return (den > 0.0f) ? (f / den) : 0.0f;
    }
    return (l > 0.0f) ? (1.0f / l) : 0.0f;
}

// ---------------------------------------------------------------------------------------------------------------
// Cooperative FP16 tile loaders for KV formats (F32, F16, Q8_0, Q4_0) -> Cs[16][CS] in __half.
// Prefetches into registers while the current tile computes (`issue`), then commits to SMEM (`commit`).

template <int FMT, int CS>
struct KvHalfLoader;

template <int CS>
struct KvHalfLoader<kMlaLegacyF16, CS> {
    // 16 keys * 72 uint4 (8 halves each = 576 halves) = 1,152 uint4 / 256 threads = 4.5 -> NU = 5
    static constexpr int NU = 5;
    uint4 r[NU];

    __device__ __forceinline__ void issue(const MlaDevArgs& a, const int* prow, int tid) {
        const __half* lat = static_cast<const __half*>(a.kv_cmpr);
        const __half* pe  = static_cast<const __half*>(a.k_pe);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (idx < kBN * 72) {
                const int key = idx / 72;
                const int c = idx - key * 72;
                const int pr = prow[key];
                if (pr >= 0) {
                    const __half* src = (c < 64)
                        ? (lat + static_cast<std::int64_t>(pr) * kR + c * 8)
                        : (pe  + static_cast<std::int64_t>(pr) * kP + (c - 64) * 8);
                    v = __ldg(reinterpret_cast<const uint4*>(src));
                }
            }
            r[u] = v;
        }
    }

    __device__ __forceinline__ void commit(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72;
                const int c = idx - key * 72;
                // CS may be 8-byte aligned (580 halves on Volta) or 16-byte aligned (584 on Turing);
                // write as two uint2 stores (zero alignment hazard, 0 bank conflicts on both!).
                uint2* dst = reinterpret_cast<uint2*>(Cs + key * CS + c * 8);
                dst[0] = make_uint2(r[u].x, r[u].y);
                dst[1] = make_uint2(r[u].z, r[u].w);
            }
        }
    }
};

template <int CS>
struct KvHalfLoader<kMlaLegacyF32, CS> {
    // 16 keys * 144 float4 = 2,304 float4 / 256 threads = 9 exact!
    static constexpr int NU = 9;
    uint2 r[NU];

    __device__ __forceinline__ void issue(const MlaDevArgs& a, const int* prow, int tid) {
        const float* lat = static_cast<const float*>(a.kv_cmpr);
        const float* pe  = static_cast<const float*>(a.k_pe);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            const int key = idx / 144;
            const int c = idx - key * 144;
            const int pr = prow[key];
            uint2 h4 = make_uint2(0, 0);
            if (pr >= 0) {
                const float* src = (c < 128)
                    ? (lat + static_cast<std::int64_t>(pr) * kR + c * 4)
                    : (pe  + static_cast<std::int64_t>(pr) * kP + (c - 128) * 4);
                const float4 fv = __ldg(reinterpret_cast<const float4*>(src));
                const __half2 h0 = __floats2half2_rn(fv.x, fv.y);
                const __half2 h1 = __floats2half2_rn(fv.z, fv.w);
                h4 = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h0),
                                *reinterpret_cast<const std::uint32_t*>(&h1));
            }
            r[u] = h4;
        }
    }

    __device__ __forceinline__ void commit(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            const int key = idx / 144;
            const int c = idx - key * 144;
            *reinterpret_cast<uint2*>(Cs + key * CS + c * 4) = r[u];
        }
    }
};

template <int CS>
struct KvHalfLoader<kMlaLegacyQ8_0, CS> {
    // Q8_0 row: 512 int8 + 16 __half scales = 544 B/row; k_pe: 64 __half.
    // 16 keys * 24 units (16 q8 blocks + 8 pe uint4) = 384 units / 256 threads = 1.5 -> NU = 2.
    static constexpr int NU = 2;
    uint4 q0[NU], q1[NU];
    __half sc[NU];

    __device__ __forceinline__ void issue(const MlaDevArgs& a, const int* prow, int tid) {
        const std::uint8_t* lat = static_cast<const std::uint8_t*>(a.kv_cmpr);
        const __half* pe = static_cast<const __half*>(a.k_pe);
        constexpr std::size_t kRowB = kR + kR / 16;  // 544 B
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            __half s = __float2half_rn(0.0f);
            if (idx < kBN * 24) {
                const int key = idx / 24;
                const int c = idx - key * 24;
                const int pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const std::uint8_t* row = lat + static_cast<std::size_t>(pr) * kRowB;
                        v0 = __ldg(reinterpret_cast<const uint4*>(row + c * 32));
                        v1 = __ldg(reinterpret_cast<const uint4*>(row + c * 32 + 16));
                        s  = __ldg(reinterpret_cast<const __half*>(row + kR) + c);
                    } else {
                        v0 = __ldg(reinterpret_cast<const uint4*>(pe + static_cast<std::int64_t>(pr) * kP + (c - 16) * 8));
                    }
                }
            }
            q0[u] = v0; q1[u] = v1; sc[u] = s;
        }
    }

    __device__ __forceinline__ void commit(__half* Cs, int tid) {
        const __half2 bias = __floats2half2_rn(1152.0f, 1152.0f);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24;
                const int c = idx - key * 24;
                if (c < 16) {
                    const __half2 s2 = __half2half2(sc[u]);
                    uint2* dst = reinterpret_cast<uint2*>(Cs + key * CS + c * 32);
                    const std::uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w,
                                                q1[u].x, q1[u].y, q1[u].z, q1[u].w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const std::uint32_t x = w[j] ^ 0x80808080u;
                        const std::uint32_t lo = __byte_perm(x, 0x64646464u, 0x5140u);
                        const std::uint32_t hi = __byte_perm(x, 0x64646464u, 0x7362u);
                        const __half2 vl = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), bias), s2);
                        const __half2 vh = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), bias), s2);
                        dst[j] = make_uint2(*reinterpret_cast<const std::uint32_t*>(&vl),
                                            *reinterpret_cast<const std::uint32_t*>(&vh));
                    }
                } else {
                    uint2* dst = reinterpret_cast<uint2*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_uint2(q0[u].x, q0[u].y);
                    dst[1] = make_uint2(q0[u].z, q0[u].w);
                }
            }
        }
    }
};

template <int CS>
struct KvHalfLoader<kMlaLegacyQ4_0, CS> {
    // Q4_0 row: 256 packed nibble bytes + 16 __half scales = 288 B/row; k_pe: 64 __half.
    static constexpr int NU = 2;
    uint4 qs[NU];
    float sc[NU];

    __device__ __forceinline__ void issue(const MlaDevArgs& a, const int* prow, int tid) {
        const std::uint8_t* lat = static_cast<const std::uint8_t*>(a.kv_cmpr);
        const __half* pe = static_cast<const __half*>(a.k_pe);
        constexpr std::size_t kRowB = kR / 2 + kR / 16;  // 288 B
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24;
                const int c = idx - key * 24;
                const int pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const std::uint8_t* row = lat + static_cast<std::size_t>(pr) * kRowB;
                        v = __ldg(reinterpret_cast<const uint4*>(row + c * 16));
                        s = __half2float(__ldg(reinterpret_cast<const __half*>(row + kR / 2) + c));
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(pe + static_cast<std::int64_t>(pr) * kP + (c - 16) * 8));
                    }
                }
            }
            qs[u] = v; sc[u] = s;
        }
    }

    __device__ __forceinline__ void commit(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24;
                const int c = idx - key * 24;
                if (c < 16) {
                    __half2* dst = reinterpret_cast<__half2*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const std::uint32_t w[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const std::uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const std::uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const float v0 = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * s;
                            const float v1 = static_cast<float>(static_cast<int>(byte >> 4) - 8) * s;
                            dst[4 * j + b] = __floats2half2_rn(v0, v1);
                        }
                    }
                } else {
                    uint2* dst = reinterpret_cast<uint2*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_uint2(qs[u].x, qs[u].y);
                    dst[1] = make_uint2(qs[u].z, qs[u].w);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// PART 1: Turing (sm_75) FP16 HMMA Split-KV MLA Kernel — mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//
// 1 block = 1 query token t x 16 consecutive heads x 1 KV split s, 256 threads (8 warps).
// SMEM = 24.4 KiB -> FULL 2 CTAs/SM in Turing's 64 KiB SMEM! Zero spills!

constexpr int kCs75 = kW + 8;   // 584 halves (16-B aligned, bank-conflict-free)
constexpr int kPs75 = 24;       // padded P row stride in halves

constexpr std::size_t mla_sm75_smem_bytes() {
    return static_cast<std::size_t>(kBN) * kCs75 * sizeof(__half)  // Cs[16][584] = 18,688 B
         + static_cast<std::size_t>(4) * 16 * 16 * sizeof(float)   // Sp[4][16][16] = 4,096 B
         + static_cast<std::size_t>(16) * kPs75 * sizeof(__half)   // Ph[16][24] = 768 B
         + static_cast<std::size_t>(16 + 32) * sizeof(float)       // Corr[16] + Fin[32] = 192 B
         + static_cast<std::size_t>(2 * kBN + 5) * sizeof(int)     // Prow[2][16] + Pany[2] + Pnext[3] = 148 B
         + 64u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ int p_slot75(int key) {
    return (key & 8) + ((key & 3) << 1) + ((key >> 2) & 1);
}

__device__ __forceinline__ void mma16816_t75(float (&c)[4], const std::uint32_t (&a)[4],
                                             std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
}
#endif

template <int FMT>
__global__ void __launch_bounds__(kThreads, 2)
mla_hmma_sm75_k(const MlaDevArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    __half* const Cs = reinterpret_cast<__half*>(smem_raw);
    float* const Sp = reinterpret_cast<float*>(Cs + kBN * kCs75);
    __half* const Ph = reinterpret_cast<__half*>(Sp + 4 * 16 * 16);
    float* const Corr = reinterpret_cast<float*>(Ph + 16 * kPs75);
    float* const Fin = Corr + 16;
    int* const Prow = reinterpret_cast<int*>(Fin + 32);
    int* const Pany = Prow + 2 * kBN;
    int* const Pnext = Pany + 2;

    const int t = static_cast<int>(blockIdx.x);
    const int hb = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, tq = lane & 3;
    const int kg = w & 3, kh = w >> 2;
    const int h0 = hb * 16;

    const int nkv = live_n_kv(a, t);
    const int qpos = (a.q_pos != nullptr) ? __ldg(a.q_pos + t) : (nkv - a.n_tok + t);
    const int end = (a.sel_slots != nullptr) ? a.n_sel : nkv;
    auto tile_start = [&](int tau) -> int {
        return (s + (tau >> 2) * a.n_split) * kUnit + (tau & 3) * kBN;
    };
    const bool nonempty = tile_start(0) < end;

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m_run = neg_inf_dev(), l_run = 0.0f;

    std::uint32_t qh[9][4];
    KvHalfLoader<FMT, kCs75> ld;

    if (nonempty) {
#pragma unroll
        for (int ks = 0; ks < 9; ++ks) {
            const int k0 = 16 * (9 * kg + ks);
#pragma unroll
            for (int part_i = 0; part_i < 4; ++part_i) {
                const int r = g + ((part_i & 1) ? 8 : 0);
                const int k = k0 + 2 * tq + ((part_i & 2) ? 8 : 0);
                const int h = h0 + r;
                float2 v = make_float2(0.0f, 0.0f);
                if (h < a.n_head) {
                    const float* src = (k < kR)
                        ? (a.q_abs  + static_cast<std::int64_t>(t) * a.qa_tok + static_cast<std::int64_t>(h) * a.qa_head + k)
                        : (a.q_rope + static_cast<std::int64_t>(t) * a.qr_tok + static_cast<std::int64_t>(h) * a.qr_head + (k - kR));
                    v = *reinterpret_cast<const float2*>(src);
                }
                const __half2 h2 = __floats2half2_rn(v.x, v.y);
                qh[ks][part_i] = *reinterpret_cast<const std::uint32_t*>(&h2);
            }
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end &&
                   !unit_has_visible(a, t, nkv, qpos, tile_start(tau0), end, tid)) {
                tau0 += 4;
            }
            const int pr = (tid < kBN) ? resolve_slot(a, t, nkv, qpos, tile_start(tau0) + tid, end) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xFFFFFFFFu, pr >= 0);
            if (tid == 0) {
                Pany[0] = (any != 0u) ? 1 : 0;
                Pnext[2] = tau0;
            }
        }
        __syncthreads();
        if (Pany[0]) {
            ld.issue(a, Prow, tid);
            ld.commit(Cs, tid);
        }
    }

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end &&
                   !unit_has_visible(a, t, nkv, qpos, tile_start(tn), end, tid)) {
                tn += 4;
            }
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = (tid < kBN) ? resolve_slot(a, t, nkv, qpos, jn + tid, end) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xFFFFFFFFu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = (any != 0u) ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();

        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = (Pany[buf] != 0);
        const bool nxt_valid = has_next && (Pany[buf ^ 1] != 0);
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
            // 1) Scores: S[16 x 16] = Q[16 x 576] . Cs[16 x 576]^T
            {
                float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const __half* brow = Cs + (8 * kh + g) * kCs75;
#pragma unroll
                for (int ks = 0; ks < 9; ++ks) {
                    const int k0 = 16 * (9 * kg + ks);
                    const std::uint32_t bh0 = *reinterpret_cast<const std::uint32_t*>(brow + k0 + 2 * tq);
                    const std::uint32_t bh1 = *reinterpret_cast<const std::uint32_t*>(brow + k0 + 8 + 2 * tq);
                    mma16816_t75(c1, qh[ks], bh0, bh1);
                }
                float* sp = Sp + kg * 256;
                *reinterpret_cast<float2*>(sp + g * 16 + 8 * kh + 2 * tq) = make_float2(c1[0], c1[1]);
                *reinterpret_cast<float2*>(sp + (g + 8) * 16 + 8 * kh + 2 * tq) = make_float2(c1[2], c1[3]);
            }
            __syncthreads();

            // 2) Online softmax: 1 thread per (head_in_tile, key_in_tile)
            {
                const int row = tid >> 4;
                const int key = tid & 15;
                const int idx = row * 16 + key;
                const float ssum = ((Sp[idx] + Sp[256 + idx]) + Sp[512 + idx]) + Sp[768 + idx];
                const float sv = (Prow[buf * kBN + key] >= 0) ? (ssum * a.kq_scale) : neg_inf_dev();
                float cm = sv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, mk));
                const float mn = fmaxf(m_run, cm);
                float pv = 0.0f, corr = 1.0f;
                if (mn != neg_inf_dev()) {
                    pv = (sv == neg_inf_dev()) ? 0.0f : __expf(sv - mn);
                    corr = (m_run == neg_inf_dev()) ? 0.0f : __expf(m_run - mn);
                }
                float ps = pv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, mk);
                l_run = l_run * corr + ps;
                m_run = mn;
                Ph[row * kPs75 + p_slot75(key)] = __float2half_rn(pv);
                if (key == 0) Corr[row] = corr;
            }
            __syncthreads();

            // 3) PV: O[16 x 512] += Ph[16 x 16] . Cs[16 x 512]
            {
                const float c0 = Corr[g];
                const float c1 = Corr[g + 8];
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    acc[n][0] *= c0; acc[n][1] *= c0;
                    acc[n][2] *= c1; acc[n][3] *= c1;
                }
                std::uint32_t ah[4];
                ah[0] = *reinterpret_cast<const std::uint32_t*>(Ph + g * kPs75 + 2 * tq);
                ah[1] = *reinterpret_cast<const std::uint32_t*>(Ph + (g + 8) * kPs75 + 2 * tq);
                ah[2] = *reinterpret_cast<const std::uint32_t*>(Ph + g * kPs75 + 8 + 2 * tq);
                ah[3] = *reinterpret_cast<const std::uint32_t*>(Ph + (g + 8) * kPs75 + 8 + 2 * tq);
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const __half* cb = Cs + (64 * w + 8 * n + g);
                    const unsigned short k0 = __half_as_ushort(cb[tq * kCs75]);
                    const unsigned short k1 = __half_as_ushort(cb[(tq + 4) * kCs75]);
                    const unsigned short k2 = __half_as_ushort(cb[(tq + 8) * kCs75]);
                    const unsigned short k3 = __half_as_ushort(cb[(tq + 12) * kCs75]);
                    const std::uint32_t bh0 = static_cast<std::uint32_t>(k0) | (static_cast<std::uint32_t>(k1) << 16);
                    const std::uint32_t bh1 = static_cast<std::uint32_t>(k2) | (static_cast<std::uint32_t>(k3) << 16);
                    mma16816_t75(acc[n], ah, bh0, bh1);
                }
            }
        }
        __syncthreads();
        if (nxt_valid) ld.commit(Cs, tid);
        tau = tau_nx;
    }

    // Epilogue
    if ((tid & 15) == 0) {
        Fin[tid >> 4] = l_run;
        Fin[16 + (tid >> 4)] = m_run;
    }
    __syncthreads();

#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = g + 8 * rr;
        const int h = h0 + r;
        if (h >= a.n_head) continue;
        const float l = Fin[r], mx = Fin[16 + r];
        const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
        if (a.direct) {
            const float mult = final_norm_mult(mx, l, a.sinks, h);
            float* o = a.latent_out + hi * kR;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                *reinterpret_cast<float2*>(o + 64 * w + 8 * n + 2 * tq) =
                    make_float2(acc[n][2 * rr] * mult, acc[n][2 * rr + 1] * mult);
            }
        } else {
            const std::int64_t base = hi * a.n_split + s;
            if (w == 0 && tq == 0) {
                a.pmd[base * 2] = mx;
                a.pmd[base * 2 + 1] = l;
            }
            if (mx != neg_inf_dev()) {
                float* o = a.part + base * kR;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    *reinterpret_cast<float2*>(o + 64 * w + 8 * n + 2 * tq) =
                        make_float2(acc[n][2 * rr], acc[n][2 * rr + 1]);
                }
            }
        }
    }
#else
    (void) a;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// PART 2: Volta (sm_70) FP16 HMMA Split-KV MLA Kernel — mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
//
// 1 block = 1 query token t x 16 consecutive heads x 1 KV split s, 256 threads (8 warps).
//   - Score phase: ALL 8 warps split K=576 into 8 x 72 = 18 steps of k=4. Each warp computes ALL 16x16
//     (4 quadpairs = 2x2 tiles of 8x8) in ONE m8n8k4 instruction per k-step!
//   - PV phase: each warp owns 64 output cols = 4 groups of 16 cols (4 quadpairs = 2x2 tiles of 8x8),
//     computing 4 steps of k=4 across all 16 keys!
//   - Bank-conflict-free SMEM stride: kCs70 = 580 halves (290 words -> 290%32=2, 8*290%32=16 -> 0 conflicts!).
//   - Total SMEM = 46.2 KiB -> FULL 2 CTAs/SM in Volta's 96 KiB opt-in SMEM! Zero spills!

constexpr int kCs70 = 580;     // 576 + 4 pad halves (8-byte aligned, 0 bank conflicts on Volta m8n8k4!)
constexpr int kPs70 = 20;      // 16 + 4 pad halves (10 words -> 10%32=10, 8*10%32=16 -> 0 conflicts!)

constexpr std::size_t mla_sm70_smem_bytes() {
    return static_cast<std::size_t>(16) * kCs70 * sizeof(__half)   // Qs[16][580] = 18,560 B
         + static_cast<std::size_t>(kBN) * kCs70 * sizeof(__half)  // Cs[16][580] = 18,560 B
         + static_cast<std::size_t>(8) * 16 * 16 * sizeof(float)   // Sp[8][16][16] = 8,192 B
         + static_cast<std::size_t>(16) * kPs70 * sizeof(__half)   // Ps[16][20] = 640 B
         + static_cast<std::size_t>(16 + 32) * sizeof(float)       // Corr[16] + Fin[32] = 192 B
         + static_cast<std::size_t>(2 * kBN + 5) * sizeof(int)     // Prow[2][16] + Pany[2] + Pnext[3] = 148 B
         + 64u;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
__device__ __forceinline__ void mma884_mla(float (&d)[8], uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}
#endif

template <int FMT>
__global__ void __launch_bounds__(kThreads, 2)
mla_hmma_sm70_k(const MlaDevArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    __half* const Qs = reinterpret_cast<__half*>(smem_raw);
    __half* const Cs = Qs + 16 * kCs70;
    float* const Sp = reinterpret_cast<float*>(Cs + kBN * kCs70);
    __half* const Ps = reinterpret_cast<__half*>(Sp + 8 * 16 * 16);
    float* const Corr = reinterpret_cast<float*>(Ps + 16 * kPs70);
    float* const Fin = Corr + 16;
    int* const Prow = reinterpret_cast<int*>(Fin + 32);
    int* const Pany = Prow + 2 * kBN;
    int* const Pnext = Pany + 2;

    const int t = static_cast<int>(blockIdx.x);
    const int hb = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, w = tid >> 5;
    const int qp = (lane & 15) >> 2;
    const int tl = (lane & 3) + 4 * (lane >> 4);
    const int gg = lane & 3, hh = lane >> 4;
    const int h0 = hb * 16;

    const int nkv = live_n_kv(a, t);
    const int qpos = (a.q_pos != nullptr) ? __ldg(a.q_pos + t) : (nkv - a.n_tok + t);
    const int end = (a.sel_slots != nullptr) ? a.n_sel : nkv;
    auto tile_start = [&](int tau) -> int {
        return (s + (tau >> 2) * a.n_split) * kUnit + (tau & 3) * kBN;
    };
    const bool nonempty = tile_start(0) < end;

    float acc[4][8];
#pragma unroll
    for (int cg = 0; cg < 4; ++cg)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[cg][i] = 0.0f;
    float m_run = neg_inf_dev(), l_run = 0.0f;

    KvHalfLoader<FMT, kCs70> ld;

    if (nonempty) {
        // Load 16 heads x 576 floats into Qs[16][580] (__half): 16 * 144 = 2,304 float4 / 256 = 9 exact!
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int idx = tid + kThreads * u;
            const int r = idx / 144;
            const int c = idx - r * 144;
            const int h = h0 + r;
            uint2 h4 = make_uint2(0, 0);
            if (h < a.n_head) {
                const float* src = (c < 128)
                    ? (a.q_abs  + static_cast<std::int64_t>(t) * a.qa_tok + static_cast<std::int64_t>(h) * a.qa_head + c * 4)
                    : (a.q_rope + static_cast<std::int64_t>(t) * a.qr_tok + static_cast<std::int64_t>(h) * a.qr_head + (c - 128) * 4);
                const float4 fv = __ldg(reinterpret_cast<const float4*>(src));
                const __half2 h0_2 = __floats2half2_rn(fv.x, fv.y);
                const __half2 h1_2 = __floats2half2_rn(fv.z, fv.w);
                h4 = make_uint2(*reinterpret_cast<const std::uint32_t*>(&h0_2),
                                *reinterpret_cast<const std::uint32_t*>(&h1_2));
            }
            *reinterpret_cast<uint2*>(Qs + r * kCs70 + c * 4) = h4;
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end &&
                   !unit_has_visible(a, t, nkv, qpos, tile_start(tau0), end, tid)) {
                tau0 += 4;
            }
            const int pr = (tid < kBN) ? resolve_slot(a, t, nkv, qpos, tile_start(tau0) + tid, end) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xFFFFFFFFu, pr >= 0);
            if (tid == 0) {
                Pany[0] = (any != 0u) ? 1 : 0;
                Pnext[2] = tau0;
            }
        }
        __syncthreads();
        if (Pany[0]) {
            ld.issue(a, Prow, tid);
            ld.commit(Cs, tid);
        }
    }

    const int q_r0 = 8 * (qp & 1);
    const int k_c0 = 8 * (qp >> 1);
    const __half* const q_row = Qs + (q_r0 + tl) * kCs70 + w * 72;
    const __half* const c_row = Cs + (k_c0 + tl) * kCs70 + w * 72;
    const __half* const p_row = Ps + (q_r0 + tl) * kPs70;

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end &&
                   !unit_has_visible(a, t, nkv, qpos, tile_start(tn), end, tid)) {
                tn += 4;
            }
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = (tid < kBN) ? resolve_slot(a, t, nkv, qpos, jn + tid, end) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xFFFFFFFFu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = (any != 0u) ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();

        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = (Pany[buf] != 0);
        const bool nxt_valid = has_next && (Pany[buf ^ 1] != 0);
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
            // 1) Scores: warp w owns K-slice [72*w, 72*w + 72) across ALL 16x16 (heads x keys)!
            {
                float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < 18; ++kk) {
                    const uint2 qa = *reinterpret_cast<const uint2*>(q_row + 4 * kk);
                    const uint2 cb = *reinterpret_cast<const uint2*>(c_row + 4 * kk);
                    mma884_mla(d, qa, cb);
                }
                float* sp = Sp + w * 256;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = q_r0 + (gg & 1) + (i & 2) + 4 * hh;
                    const int c = k_c0 + (i & 4) + (gg & 2) + (i & 1);
                    sp[r * 16 + c] = d[i];
                }
            }
            __syncthreads();

            // 2) Online softmax: 1 thread per (head, key), summing all 8 K-slices in fixed order
            {
                const int row = tid >> 4;
                const int key = tid & 15;
                const int idx = row * 16 + key;
                const float s0 = (Sp[0 * 256 + idx] + Sp[1 * 256 + idx]) + (Sp[2 * 256 + idx] + Sp[3 * 256 + idx]);
                const float s1 = (Sp[4 * 256 + idx] + Sp[5 * 256 + idx]) + (Sp[6 * 256 + idx] + Sp[7 * 256 + idx]);
                const float sv = (Prow[buf * kBN + key] >= 0) ? ((s0 + s1) * a.kq_scale) : neg_inf_dev();
                float cm = sv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xFFFFFFFFu, cm, mk));
                const float mn = fmaxf(m_run, cm);
                float pv = 0.0f, corr = 1.0f;
                if (mn != neg_inf_dev()) {
                    pv = (sv == neg_inf_dev()) ? 0.0f : __expf(sv - mn);
                    corr = (m_run == neg_inf_dev()) ? 0.0f : __expf(m_run - mn);
                }
                float ps = pv;
#pragma unroll
                for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xFFFFFFFFu, ps, mk);
                l_run = l_run * corr + ps;
                m_run = mn;
                Ps[row * kPs70 + key] = __float2half_rn(pv);
                if (key == 0) Corr[row] = corr;
            }
            __syncthreads();

            // 3) PV: O[16 x 512] += Ps[16 x 16] . Cs[16 x 512]; warp w owns cols [64*w, 64*w + 64)
            {
                const float corr0 = Corr[q_r0 + (gg & 1) + 4 * hh];
                const float corr1 = Corr[q_r0 + (gg & 1) + 2 + 4 * hh];
#pragma unroll
                for (int cg = 0; cg < 4; ++cg) {
                    acc[cg][0] *= corr0; acc[cg][1] *= corr0;
                    acc[cg][2] *= corr1; acc[cg][3] *= corr1;
                    acc[cg][4] *= corr0; acc[cg][5] *= corr0;
                    acc[cg][6] *= corr1; acc[cg][7] *= corr1;
                }
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint2 pa = *reinterpret_cast<const uint2*>(p_row + 4 * kk);
#pragma unroll
                    for (int cg = 0; cg < 4; ++cg) {
                        const int col = 64 * w + 16 * cg + k_c0 + tl;
                        const __half* cb = Cs + (4 * kk) * kCs70 + col;
                        const unsigned short h0_s = __half_as_ushort(cb[0 * kCs70]);
                        const unsigned short h1_s = __half_as_ushort(cb[1 * kCs70]);
                        const unsigned short h2_s = __half_as_ushort(cb[2 * kCs70]);
                        const unsigned short h3_s = __half_as_ushort(cb[3 * kCs70]);
                        const uint2 vb = make_uint2(
                            static_cast<std::uint32_t>(h0_s) | (static_cast<std::uint32_t>(h1_s) << 16),
                            static_cast<std::uint32_t>(h2_s) | (static_cast<std::uint32_t>(h3_s) << 16));
                        mma884_mla(acc[cg], pa, vb);
                    }
                }
            }
        }
        __syncthreads();
        if (nxt_valid) ld.commit(Cs, tid);
        tau = tau_nx;
    }

    // Epilogue
    if ((tid & 15) == 0) {
        Fin[tid >> 4] = l_run;
        Fin[16 + (tid >> 4)] = m_run;
    }
    __syncthreads();

    const int r_lo = q_r0 + (gg & 1) + 4 * hh;
    const int r_hi = r_lo + 2;
    const int h_lo = h0 + r_lo;
    const int h_hi = h0 + r_hi;

    auto store_row = [&](int r_loc, int h, int rr_off) {
        if (h >= a.n_head) return;
        const float l = Fin[r_loc], mx = Fin[16 + r_loc];
        const std::int64_t hi = static_cast<std::int64_t>(h) * a.n_tok + t;
        if (a.direct) {
            const float mult = final_norm_mult(mx, l, a.sinks, h);
            float* o = a.latent_out + hi * kR;
#pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                const int col0 = 64 * w + 16 * cg + k_c0 + (gg & 2);
                *reinterpret_cast<float2*>(o + col0)     = make_float2(acc[cg][rr_off + 0] * mult, acc[cg][rr_off + 1] * mult);
                *reinterpret_cast<float2*>(o + col0 + 4) = make_float2(acc[cg][rr_off + 4] * mult, acc[cg][rr_off + 5] * mult);
            }
        } else {
            const std::int64_t base = hi * a.n_split + s;
            if (w == 0 && qp < 2 && (gg & 2) == 0) {
                a.pmd[base * 2] = mx;
                a.pmd[base * 2 + 1] = l;
            }
            if (mx != neg_inf_dev()) {
                float* o = a.part + base * kR;
#pragma unroll
                for (int cg = 0; cg < 4; ++cg) {
                    const int col0 = 64 * w + 16 * cg + k_c0 + (gg & 2);
                    *reinterpret_cast<float2*>(o + col0)     = make_float2(acc[cg][rr_off + 0], acc[cg][rr_off + 1]);
                    *reinterpret_cast<float2*>(o + col0 + 4) = make_float2(acc[cg][rr_off + 4], acc[cg][rr_off + 5]);
                }
            }
        }
    };

    store_row(r_lo, h_lo, 0);
    store_row(r_hi, h_hi, 2);
#else
    (void) a;
    __trap();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Split-K Merge Kernel (exact numerical match with attention.cu `mla_merge_k`)

__device__ __forceinline__ float warp_max_mla(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum_mla(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__global__ void __launch_bounds__(kThreads)
mla_hmma_merge_k(const float* __restrict__ part, const float* __restrict__ pmd,
                 const float* __restrict__ sinks, int kv_lora, int n_head, int n_tok,
                 int n_split, float* __restrict__ latent) {
    const int hi = static_cast<int>(blockIdx.x);
    const int h = hi / n_tok;
    if (h >= n_head) return;
    const float* md = pmd + static_cast<std::int64_t>(hi) * n_split * 2;

    __shared__ float inv_s;
    __shared__ float w_s[kMaxSplit];
    if (threadIdx.x < 32) {
        const int lane = static_cast<int>(threadIdx.x);
        float m = neg_inf_dev();
        for (int s = lane; s < n_split; s += 32) m = fmaxf(m, md[static_cast<std::int64_t>(s) * 2]);
        m = warp_max_mla(m);
        if (sinks != nullptr) m = fmaxf(m, sinks[h]);
        float den = 0.0f;
        for (int s = lane; s < n_split; s += 32) {
            const float ms = md[static_cast<std::int64_t>(s) * 2];
            const float w = (ms == neg_inf_dev() || m == neg_inf_dev()) ? 0.0f : __expf(ms - m);
            w_s[s] = w;
            den += md[static_cast<std::int64_t>(s) * 2 + 1] * w;
        }
        den = warp_sum_mla(den);
        if (lane == 0) {
            if (sinks != nullptr && m != neg_inf_dev()) den += __expf(sinks[h] - m);
            inv_s = (den > 0.0f) ? (1.0f / den) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = inv_s;
    const std::int64_t base = static_cast<std::int64_t>(hi) * n_split * kv_lora;
    float* out = latent + static_cast<std::int64_t>(hi) * kv_lora;
    for (int d2 = static_cast<int>(threadIdx.x); d2 < kv_lora / 2; d2 += kThreads) {
        float2 acc = make_float2(0.0f, 0.0f);
        for (int s = 0; s < n_split; ++s) {
            const float w = w_s[s];
            if (w == 0.0f) continue;
            const float2 v = reinterpret_cast<const float2*>(part + base + static_cast<std::int64_t>(s) * kv_lora)[d2];
            acc.x = fmaf(v.x, w, acc.x);
            acc.y = fmaf(v.y, w, acc.y);
        }
        reinterpret_cast<float2*>(out)[d2] = make_float2(acc.x * inv, acc.y * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side device capabilities, planner & launchers

bool icontains_mla(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    for (const char* p = hay; *p; ++p) {
        std::size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}

struct MlaDevCaps {
    bool init = false;
    int cc = 0;
    int sm_count = 0;
    bool turing_tc = false;
};

MlaDevCaps query_mla_caps(int device) {
    static MlaDevCaps cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    MlaDevCaps& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            c.sm_count = prop.multiProcessorCount;
            c.turing_tc = (c.cc == 75) &&
                (icontains_mla(prop.name, "RTX 20") || icontains_mla(prop.name, "TITAN RTX") ||
                 icontains_mla(prop.name, "Quadro RTX") || icontains_mla(prop.name, "Tesla T"));
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

bool format_ok(int fmt) {
    return fmt == kMlaLegacyF32 || fmt == kMlaLegacyF16 || fmt == kMlaLegacyQ8_0 || fmt == kMlaLegacyQ4_0;
}

bool validate_args(const MlaHmmaLegacyArgs& a, bool direct) {
    if (a.kv_lora != kR || a.n_rot != kP || a.n_head <= 0 || (a.n_head % 16) != 0 || a.n_tok <= 0) return false;
    if (!format_ok(a.kv_format)) return false;
    if (!a.q_absorbed || !a.q_pe || !a.kv_cmpr || !a.k_pe) return false;
    if (direct && !a.latent_out) return false;
    if (!direct && (!a.part || !a.pmd)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    if (cap <= 0 && (a.sel_slots == nullptr || a.n_sel <= 0)) return false;
    return true;
}

MlaDevArgs build_dev_args(const MlaHmmaLegacyArgs& a, int n_split, bool direct) {
    MlaDevArgs d{};
    d.q_abs = a.q_absorbed;
    d.q_rope = a.q_pe;
    d.qa_tok = (a.qa_tok > 0) ? a.qa_tok : kR;
    d.qa_head = (a.qa_head > 0) ? a.qa_head : static_cast<std::int64_t>(a.n_tok) * kR;
    d.qr_tok = (a.qr_tok > 0) ? a.qr_tok : static_cast<std::int64_t>(a.n_head) * kP;
    d.qr_head = (a.qr_head > 0) ? a.qr_head : kP;
    d.kv_cmpr = a.kv_cmpr;
    d.k_pe = a.k_pe;
    d.d_n_kv = a.d_n_kv;
    d.d_n_kv_q = a.d_n_kv_q;
    d.q_pos = a.q_pos;
    d.kv_pos = a.kv_pos;
    d.sel_slots = a.sel_slots;
    d.sel_mask = a.sel_mask;
    d.sinks = a.sinks;
    d.part = a.part;
    d.pmd = a.pmd;
    d.latent_out = a.latent_out;
    d.n_head = a.n_head;
    d.n_tok = a.n_tok;
    d.n_kv = (a.n_kv > 0) ? a.n_kv : a.n_kv_max;
    d.n_kv_max = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    d.n_split = n_split;
    d.causal_window = a.causal_window;
    d.n_sel = a.n_sel;
    d.mask_words = a.mask_words;
    d.direct = direct ? 1 : 0;
    d.kq_scale = a.kq_scale;
    return d;
}

template <typename K>
void ensure_mla_carveout(K kernel, std::size_t bytes) {
    static std::mutex mu;
    struct Entry { const void* fn; int dev; };
    static Entry entries[128];
    static int n_entries = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const void* key = reinterpret_cast<const void*>(kernel);
    {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < n_entries; ++i) {
            if (entries[i].fn == key && entries[i].dev == dev) return;
        }
    }
    if (bytes > 48u * 1024u) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(bytes)) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        cudaGetLastError();
    }
    std::lock_guard<std::mutex> lk(mu);
    if (n_entries < 128) entries[n_entries++] = Entry{key, dev};
}

template <int FMT>
bool launch_sm75_fmt(const MlaDevArgs& d, cudaStream_t st) {
    constexpr std::size_t smem = mla_sm75_smem_bytes();
    ensure_mla_carveout(mla_hmma_sm75_k<FMT>, smem);
    const dim3 grid(static_cast<unsigned>(d.n_tok),
                    static_cast<unsigned>(d.n_head / 16),
                    static_cast<unsigned>(d.n_split));
    mla_hmma_sm75_k<FMT><<<grid, kThreads, smem, st>>>(d);
    g_mla_sm75_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

template <int FMT>
bool launch_sm70_fmt(const MlaDevArgs& d, cudaStream_t st) {
    constexpr std::size_t smem = mla_sm70_smem_bytes();
    ensure_mla_carveout(mla_hmma_sm70_k<FMT>, smem);
    const dim3 grid(static_cast<unsigned>(d.n_tok),
                    static_cast<unsigned>(d.n_head / 16),
                    static_cast<unsigned>(d.n_split));
    mla_hmma_sm70_k<FMT><<<grid, kThreads, smem, st>>>(d);
    g_mla_sm70_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_sm75_impl(const MlaHmmaLegacyArgs& a, bool direct, cudaStream_t st) {
    if (!validate_args(a, direct)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMaxSplit)
                                   : mla_hmma_legacy_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const MlaDevArgs d = build_dev_args(a, ns, direct);
    switch (a.kv_format) {
        case kMlaLegacyF32:  return launch_sm75_fmt<kMlaLegacyF32>(d, st);
        case kMlaLegacyF16:  return launch_sm75_fmt<kMlaLegacyF16>(d, st);
        case kMlaLegacyQ8_0: return launch_sm75_fmt<kMlaLegacyQ8_0>(d, st);
        case kMlaLegacyQ4_0: return launch_sm75_fmt<kMlaLegacyQ4_0>(d, st);
        default:             return false;
    }
}

bool launch_sm70_impl(const MlaHmmaLegacyArgs& a, bool direct, cudaStream_t st) {
    if (!validate_args(a, direct)) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMaxSplit)
                                   : mla_hmma_legacy_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const MlaDevArgs d = build_dev_args(a, ns, direct);
    switch (a.kv_format) {
        case kMlaLegacyF32:  return launch_sm70_fmt<kMlaLegacyF32>(d, st);
        case kMlaLegacyF16:  return launch_sm70_fmt<kMlaLegacyF16>(d, st);
        case kMlaLegacyQ8_0: return launch_sm70_fmt<kMlaLegacyQ8_0>(d, st);
        case kMlaLegacyQ4_0: return launch_sm70_fmt<kMlaLegacyQ4_0>(d, st);
        default:             return false;
    }
}

}  // namespace

bool mla_hmma_legacy_supported(int kv_lora, int n_rot, int n_head, int kv_format, int device) {
    if (kv_lora != kR || n_rot != kP || n_head <= 0 || (n_head % 16) != 0) return false;
    if (!format_ok(kv_format)) return false;
    const MlaDevCaps c = query_mla_caps(device);
    return c.turing_tc || (c.cc == 70);
}

int mla_hmma_legacy_suggest_splits(int n_head, int n_tok, int max_kv, int n_sel, int device) {
    const MlaDevCaps c = query_mla_caps(device);
    const int sms = (c.sm_count > 0) ? c.sm_count : 68;
    const int eff_kv = (n_sel > 0) ? n_sel : max_kv;
    const int units = std::max(1, (eff_kv + kUnit - 1) / kUnit);
    const long long tiles = static_cast<long long>(std::max(1, n_tok)) * std::max(1, (n_head + 15) / 16);
    // Both sm_70 and sm_75 kernels sustain 2 CTAs/SM -> aim for 2 resident waves (4 * SMs blocks).
    const long long resident = 2LL * sms;
    const int cap = (eff_kv >= 65536) ? kMaxSplit : 64;
    const int hi = std::min(units, cap);
    int best = 1;
    double best_cost = 1e30;
    for (int ns = 1; ns <= hi; ++ns) {
        const long long waves = (tiles * ns + resident - 1) / resident;
        const double per_blk = 0.8 + static_cast<double>((units + ns - 1) / ns);
        const double cost = static_cast<double>(waves) * per_blk + 0.05 * ns;
        if (cost < best_cost) {
            best_cost = cost;
            best = ns;
        }
    }
    return best;
}

bool mla_hmma_legacy_partials_sm75(const MlaHmmaLegacyArgs& a, void* stream) {
    return launch_sm75_impl(a, false, static_cast<cudaStream_t>(stream));
}

bool mla_hmma_legacy_partials_sm70(const MlaHmmaLegacyArgs& a, void* stream) {
    return launch_sm70_impl(a, false, static_cast<cudaStream_t>(stream));
}

bool mla_hmma_legacy_partials(const MlaHmmaLegacyArgs& a, void* stream) {
    const MlaDevCaps c = query_mla_caps(-1);
    if (c.turing_tc) return launch_sm75_impl(a, false, static_cast<cudaStream_t>(stream));
    if (c.cc == 70) return launch_sm70_impl(a, false, static_cast<cudaStream_t>(stream));
    return false;
}

bool mla_hmma_legacy_merge(const float* part, const float* pmd, const float* sinks,
                           int kv_lora, int n_head, int n_tok, int n_split,
                           float* latent_out, void* stream) {
    if (!part || !pmd || !latent_out || kv_lora <= 0 || (kv_lora & 1) != 0 ||
        n_head <= 0 || n_tok <= 0 || n_split <= 0 || n_split > kMaxSplit) {
        return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    mla_hmma_merge_k<<<static_cast<unsigned>(n_head * n_tok), kThreads, 0, st>>>(
        part, pmd, sinks, kv_lora, n_head, n_tok, n_split, latent_out);
    g_mla_merge_launches.fetch_add(1, std::memory_order_relaxed);
    return cudaGetLastError() == cudaSuccess;
}

bool mla_hmma_legacy_run(const MlaHmmaLegacyArgs& a, void* stream) {
    const MlaDevCaps c = query_mla_caps(-1);
    if (!c.turing_tc && c.cc != 70) return false;
    const int cap = (a.n_kv_max > 0) ? a.n_kv_max : a.n_kv;
    const int ns = (a.n_split > 0) ? std::min(a.n_split, kMaxSplit)
                                   : mla_hmma_legacy_suggest_splits(a.n_head, a.n_tok, cap, a.n_sel, -1);
    const auto st = static_cast<cudaStream_t>(stream);
    if (ns == 1) {
        return c.turing_tc ? launch_sm75_impl(a, true, st) : launch_sm70_impl(a, true, st);
    }
    MlaHmmaLegacyArgs copy = a;
    copy.n_split = ns;
    const bool ok = c.turing_tc ? launch_sm75_impl(copy, false, st) : launch_sm70_impl(copy, false, st);
    if (!ok) return false;
    return mla_hmma_legacy_merge(a.part, a.pmd, a.sinks, a.kv_lora, a.n_head, a.n_tok, ns, a.latent_out, stream);
}

MlaHmmaLegacyStats mla_hmma_legacy_stats() {
    MlaHmmaLegacyStats s;
    s.sm75_launches = g_mla_sm75_launches.load(std::memory_order_relaxed);
    s.sm70_launches = g_mla_sm70_launches.load(std::memory_order_relaxed);
    s.merge_launches = g_mla_merge_launches.load(std::memory_order_relaxed);
    return s;
}

void mla_hmma_legacy_reset_stats() {
    g_mla_sm75_launches.store(0, std::memory_order_relaxed);
    g_mla_sm70_launches.store(0, std::memory_order_relaxed);
    g_mla_merge_launches.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
