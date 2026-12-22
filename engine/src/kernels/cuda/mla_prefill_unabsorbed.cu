// mla_prefill_unabsorbed.cu - prompt attention in the unabsorbed MLA form (see the header).
//
// One block = one head x 128 query rows (8 warps x 16 rows), key tiles of 32 slots.
//   Q    the 12 k-steps of one query row block stay in registers for the whole key loop.
//   S    S[16 rows][32 keys] with m16n8k16 mma (Turing runs it as two k=8 steps on the same fragments).
//   P    written to shared memory in the p_slot order the PV A-fragments read (see mla_latent_attn_tc.inc).
//   O    O[16 rows][128 v] = 16 n-tiles of m16n8, all four accumulators per warp, scaled online.
// The key and value tiles are stored [key][channel], which is the B-fragment layout of both products.
#include "strata/kernels/mla_prefill_unabsorbed.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace strata::kernels {
namespace {

constexpr int kThreads = 384;
constexpr int kWarpRows = 16;      // query rows one warp owns
constexpr int kRows = 192;         // query rows one block owns
constexpr int kTileKeys = 32;      // keys one tile scores at once
constexpr int kKS = 200;           // K tile row stride in halves (192 + 8, bank-conflict padding)
constexpr int kVS = 136;           // V tile row stride (128 + 8)
constexpr int kPS = 40;            // P row stride (32 + 8)
constexpr int kQK = 192;           // nope + rope
constexpr int kRot = 64;
constexpr int kQKSteps = kQK / 16;

__device__ __forceinline__ uint32_t h2bits(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ int p_slot(int key) {
    return (key & 8) + ((key & 3) << 1) + ((key >> 2) & 1);
}

__device__ __forceinline__ float warp4_max(float v) {
#pragma unroll
    for (int m = 1; m < 4; m <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}

__device__ __forceinline__ float warp4_sum(float v) {
#pragma unroll
    for (int m = 1; m < 4; m <<= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

__global__ __launch_bounds__(kThreads, 1) void prefill_k(const MlaPrefillArgs a) {
    extern __shared__ __align__(16) unsigned char smem[];
    __half* Ks = reinterpret_cast<__half*>(smem);                       // [32][kKS]
    __half* Vs = Ks + kTileKeys * kKS;                                 // [32][kVS]
    __half* Ps = Vs + kTileKeys * kVS;                                 // [128][kPS]

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    const int g = lane >> 2;      // 0..7
    const int tq = lane & 3;      // 0..3
    const int h = blockIdx.y;
    const int t0 = blockIdx.x * kRows + w * kWarpRows;
    const int tblock = blockIdx.x * kRows;
    const int tlast = min(tblock + kRows - 1, a.n_tok - 1);
    const int end = a.pos_base + tlast + 1;   // exclusive key limit of the whole block

    // ---- Q fragments: channels [0, nope) from q, [nope, qk_head) from the roped q_pe, for 12 k-steps.
    uint32_t qf[kQKSteps][4];
#pragma unroll
    for (int ks = 0; ks < kQKSteps; ++ks) {
        const int k0 = 16 * ks;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int r = g + ((part & 1) ? 8 : 0);
            const int c = k0 + 2 * tq + ((part & 2) ? 8 : 0);
            const int t = t0 + r;
            float2 vv = make_float2(0.f, 0.f);
            if (t < a.n_tok) {
                if (c < a.nope)
                    vv = *reinterpret_cast<const float2*>(a.q + (static_cast<size_t>(t) * a.n_head + h) * kQK + c);
                else
                    vv = *reinterpret_cast<const float2*>(a.q_pe + (static_cast<size_t>(t) * a.n_head + h) * kRot +
                                                         (c - a.nope));
            }
            qf[ks][part] = h2bits(__floats2half2_rn(vv.x, vv.y));
        }
    }

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.f;
    float m0 = -FLT_MAX, l0 = 0.f, m1 = -FLT_MAX, l1 = 0.f;

    const int pg = a.pos_base + t0 + g;
    const int pg8 = pg + 8;

    for (int tau = 0; tau < end; tau += kTileKeys) {
        __syncthreads();
        // ---- K tile: [key][nope | rope], 16-byte rows keep both halves aligned.
        constexpr int kNopeVecs = kTileKeys * (128 / 8);
        constexpr int kPeVecs = kTileKeys * (kRot / 8);
        const uint4 z4 = make_uint4(0, 0, 0, 0);
        for (int i = tid; i < kNopeVecs; i += kThreads) {
            const int key = i / 16, c = (i & 15) * 8;
            const int kk = tau + key;
            uint4 val = z4;
            if (kk < end)
                val = *reinterpret_cast<const uint4*>(a.k +
                                                      (static_cast<size_t>(kk) * a.n_head + h) * a.nope + c);
            *reinterpret_cast<uint4*>(Ks + key * kKS + c) = val;
        }
        for (int i = tid; i < kPeVecs; i += kThreads) {
            const int key = i / 8, c = (i & 7) * 8;
            const int kk = tau + key;
            uint4 val = z4;
            if (kk < end)
                val = *reinterpret_cast<const uint4*>(a.pe + static_cast<size_t>(kk) * a.n_rot + c);
            *reinterpret_cast<uint4*>(Ks + key * kKS + 128 + c) = val;
        }
        // ---- V tile: [key][v_head]
        constexpr int kVVecs = kTileKeys * (128 / 8);
        for (int i = tid; i < kVVecs; i += kThreads) {
            const int key = i / 16, c = (i & 15) * 8;
            const int kk = tau + key;
            uint4 val = z4;
            if (kk < end)
                val = *reinterpret_cast<const uint4*>(a.v +
                                                      (static_cast<size_t>(kk) * a.n_head + h) * a.v_head + c);
            *reinterpret_cast<uint4*>(Vs + key * kVS + c) = val;
        }
        __syncthreads();

        // ---- S = Q K^T : 4 n-tiles of 8 keys
        float sc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) sc[nt][i] = 0.f;
#pragma unroll
        for (int ks = 0; ks < kQKSteps; ++ks) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int key = 8 * nt + g;
                const uint32_t b0 =
                    *reinterpret_cast<const uint32_t*>(Ks + key * kKS + 16 * ks + 2 * tq);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t*>(Ks + key * kKS + 16 * ks + 8 + 2 * tq);
                mma16816(sc[nt], qf[ks], b0, b1);
            }
        }

        // ---- online softmax over the 32 keys, rows g and g+8
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int local = 8 * nt + 2 * tq + j;
                const int key = tau + local;
                float x0 = sc[nt][j] * a.scale, x1 = sc[nt][2 + j] * a.scale;
                if (key > pg || key >= end) x0 = -FLT_MAX;
                if (key > pg8 || key >= end) x1 = -FLT_MAX;
                sc[nt][j] = x0;
                sc[nt][2 + j] = x1;
                mx0 = fmaxf(mx0, x0);
                mx1 = fmaxf(mx1, x1);
            }
        }
        mx0 = warp4_max(mx0);
        mx1 = warp4_max(mx1);
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float corr0 = (m0 == -FLT_MAX) ? 0.f : __expf(m0 - mn0);
        const float corr1 = (m1 == -FLT_MAX) ? 0.f : __expf(m1 - mn1);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int local = 8 * nt + 2 * tq + j;
                const int slot = (local & 16) | p_slot(local & 15);
                const float p0 = (sc[nt][j] == -FLT_MAX) ? 0.f : __expf(sc[nt][j] - mn0);
                const float p1 = (sc[nt][2 + j] == -FLT_MAX) ? 0.f : __expf(sc[nt][2 + j] - mn1);
                s0 += p0;
                s1 += p1;
                Ps[(w * kWarpRows + g) * kPS + slot] = __float2half(p0);
                Ps[(w * kWarpRows + g + 8) * kPS + slot] = __float2half(p1);
            }
        }
        s0 = warp4_sum(s0);
        s1 = warp4_sum(s1);
        l0 = l0 * corr0 + s0;
        l1 = l1 * corr1 + s1;
        m0 = mn0;
        m1 = mn1;
        __syncwarp();

        // ---- O = P V : rescale, then two k-steps of 16 keys over 128 value columns
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            acc[n][0] *= corr0;
            acc[n][1] *= corr0;
            acc[n][2] *= corr1;
            acc[n][3] *= corr1;
        }
#pragma unroll
        for (int ks2 = 0; ks2 < 2; ++ks2) {
            const int base = 16 * ks2 + 2 * tq;
            uint32_t ah[4];
            ah[0] = *reinterpret_cast<const uint32_t*>(Ps + (w * kWarpRows + g) * kPS + base);
            ah[1] = *reinterpret_cast<const uint32_t*>(Ps + (w * kWarpRows + g + 8) * kPS + base);
            ah[2] = *reinterpret_cast<const uint32_t*>(Ps + (w * kWarpRows + g) * kPS + base + 8);
            ah[3] = *reinterpret_cast<const uint32_t*>(Ps + (w * kWarpRows + g + 8) * kPS + base + 8);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int col = 8 * n + g;
                const __half* vb = Vs + 16 * ks2 * kVS + col;
                const uint32_t b0 = static_cast<uint32_t>(__half_as_ushort(vb[tq * kVS])) |
                                    (static_cast<uint32_t>(__half_as_ushort(vb[(tq + 4) * kVS])) << 16);
                const uint32_t b1 = static_cast<uint32_t>(__half_as_ushort(vb[(tq + 8) * kVS])) |
                                    (static_cast<uint32_t>(__half_as_ushort(vb[(tq + 12) * kVS])) << 16);
                mma16816(acc[n], ah, b0, b1);
            }
        }
    }

    // ---- out[t][h][:]
    const float inv0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float inv1 = l1 > 0.f ? 1.f / l1 : 0.f;
    const int t = t0 + g, t1 = t0 + g + 8;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int col = 8 * n + 2 * tq;
        if (t < a.n_tok)
            *reinterpret_cast<float2*>(a.out + (static_cast<size_t>(t) * a.n_head + h) * a.v_head + col) =
                make_float2(acc[n][0] * inv0, acc[n][1] * inv0);
        if (t1 < a.n_tok)
            *reinterpret_cast<float2*>(a.out + (static_cast<size_t>(t1) * a.n_head + h) * a.v_head + col) =
                make_float2(acc[n][2] * inv1, acc[n][3] * inv1);
    }
}

}  // namespace

cudaError_t mla_prefill_unabsorbed(const MlaPrefillArgs& a, cudaStream_t st) {
    if (a.q == nullptr || a.q_pe == nullptr || a.k == nullptr || a.v == nullptr || a.pe == nullptr ||
        a.out == nullptr)
        return cudaErrorInvalidValue;
    if (a.n_head <= 0 || a.n_tok <= 0 || a.n_kv <= 0 || a.n_kv < a.n_tok || a.scale == 0.0f)
        return cudaErrorInvalidValue;
    if (a.nope != 128 || a.n_rot != kRot || a.v_head != 128)
        return cudaErrorInvalidValue;
    if (a.pos_base != a.n_kv - a.n_tok || a.pos_base < 0)
        return cudaErrorInvalidValue;

    const std::size_t smem = (std::size_t) kTileKeys * kKS * sizeof(__half) +
                             (std::size_t) kTileKeys * kVS * sizeof(__half) +
                             (std::size_t) kRows * kPS * sizeof(__half);
    const dim3 grid((a.n_tok + kRows - 1) / kRows, a.n_head);
    prefill_k<<<grid, kThreads, smem, st>>>(a);
    return cudaGetLastError();
}

}  // namespace strata::kernels
