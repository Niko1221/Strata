// src/ling32/ling32_dev.cuh - device helpers shared by the Ling-3.2-Air kernel files: the FWHT-128 warp butterfly, the Q8_1 block store,
// and the S_K superblock row dot (4 / 5 / 6 / 8-bit codecs, Q8 or float activations).
#pragma once
#include "ling32_kernels.hpp"
#include <cuda_fp16.h>
#include <cstdint>
#include <atomic>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

namespace strata::ling32::gpu {
namespace dev {

constexpr float kNorm128 = 0.08838834764831845f;

// ------------------------------------------------------------------------------------------------ programmatic dependent launch (no-ops below sm_90 and in plain launches)
__device__ __forceinline__ void pdl_trigger() {   // the next kernel of the stream may be scheduled as soon as every block of this grid has issued this (or finished)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait() {   // returns once the previous kernels of the stream are complete and their writes visible
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void prefetch_row_l2(const void* p, int bytes, int lane) {   // one warp pulls `bytes` of a weight row into L2 (128-byte lines) before the data dependency is resolved
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(STRATA_USE_HIP)
    const char* c = static_cast<const char*>(p);
    for (int o = lane * 128; o < bytes; o += 4096) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
#endif
}

// ------------------------------------------------------------------------------------------------ FWHT-128 + Q8_1
// One warp = one 128-element block, 4 consecutive elements per lane.  Stages step 1, 2 inside the lane, 4..64 across lanes
// (xor 1..16); element i of the pair at distance `step` gets (lower + upper) / (lower - upper) exactly as the CPU loop does.
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kNorm128;
}

// ------------------------------------------------------------------------------------------------ S_K GEMV
// superblock bytes of a code id (2 and 3: the 2- and 3-bit codes of the MTP sidecar's experts; S1.5 has no GPU decoder)
__host__ __device__ constexpr int sk_sb_bytes(int code) { return code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

template <int CODE>
struct Sk {
    static constexpr int kBytes = sk_sb_bytes(CODE);
    static constexpr float kHalf = CODE == 2 ? 1.5f : CODE == 3 ? 3.5f : CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : CODE == 6 ? 31.5f : 0.0f;
};

// 8 consecutive weights idx0..idx0+7 (idx0 % 8 == 0) of a superblock payload as two words of 4 q bytes (q unsigned for S4/5/6, int8 for S8)
template <int CODE>
__device__ __forceinline__ void load_w8(const uint8_t* pl, int idx0, uint32_t w[2]) {
    if (CODE == 8) {
        uint32_t a = pl[idx0] | (pl[idx0 + 1] << 8) | (pl[idx0 + 2] << 16) | (static_cast<uint32_t>(pl[idx0 + 3]) << 24);
        uint32_t b = pl[idx0 + 4] | (pl[idx0 + 5] << 8) | (pl[idx0 + 6] << 16) | (static_cast<uint32_t>(pl[idx0 + 7]) << 24);
        w[0] = a;
        w[1] = b;
        return;
    }
    if (CODE == 2 || CODE == 3) {   // 2-bit planes: byte b holds the weights 4b .. 4b + 3 (low bits first); S3_K adds one bit plane at pl[64 + idx0 / 8] (bit k = weight idx0 + k)
        const int nb2 = idx0 >> 2;
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w[0] = a;
        w[1] = b;
        return;
    }
    const int nb = idx0 >> 1;
    const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
    uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
    uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
    if (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
        b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
    } else if (CODE == 6) {
        const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
        a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
        b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
    }
    w[0] = a;
    w[1] = b;
}

// A warp computes NT token dot products of one weight row.  Lane = (group g of 64 weights, 8 weights): a superblock per step.
template <int CODE, int NT, bool Q8>
__device__ __forceinline__ void row_dot(const uint8_t* rowp, int nsb, const void* act, int K, int N, int t0, int lane, float acc[NT]) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    const Q8Blk* aq = static_cast<const Q8Blk*>(act);
    const float* af = static_cast<const float*>(act);
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * Sk<CODE>::kBytes;
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
        uint32_t w[2];
        load_w8<CODE>(blk + 6, idx0, w);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            if (Q8) {
                const Q8Blk& xb = aq[static_cast<size_t>(t0 + t) * (K >> 6) + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g), x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                int isum = __dp4a(static_cast<int>(w[0]), x0, 0);
                isum = __dp4a(static_cast<int>(w[1]), x1, isum);
                if (CODE == 8) acc[t] += eff * xb.d * static_cast<float>(isum);
                else acc[t] += eff * (xb.d * static_cast<float>(isum) - Sk<CODE>::kHalf * xb.s * 0.125f);
            } else {
                const float4* xp = reinterpret_cast<const float4*>(af + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb2 = xp[1];
                float s = 0.0f;
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb2.x, xb2.y, xb2.z, xb2.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t word = w[j >> 2];
                    const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                    const float q = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf;
                    s += q * xs[j];
                }
                acc[t] += eff * s;
            }
        }
    }
}


// Q8_1 of one 128-wide block held 4 values per lane (lane l: elements 4l..4l+3): writes the two 64-blocks dst[0], dst[1].
// d = amax / 127, q = rint(v * (1 / d)): the CPU quantize_q8_1_g64, step for step.
__device__ __forceinline__ void q8_store_warp(const float v[4], int lane, Q8Blk* dst2) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));  // 16 lanes = one 64-block
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q[4], qsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
        qsum += q[i];
    }
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    Q8Blk& dst = dst2[lane >> 4];
    const uint32_t packed = (static_cast<uint32_t>(q[0]) & 0xFFu) | ((static_cast<uint32_t>(q[1]) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q[2]) & 0xFFu) << 16) | ((static_cast<uint32_t>(q[3]) & 0xFFu) << 24);
    *reinterpret_cast<uint32_t*>(dst.qs + (lane & 15) * 4) = packed;
    if ((lane & 15) == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(qsum);
    }
}


// ------------------------------------------------------------------------------------------------ tensor-core tile helpers
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// 8 decoded weights (two words of 4 bytes, see load_w8) times the group scale -> 8 fp16 in one 16-byte word
template <int CODE>
__device__ __forceinline__ uint4 decode8_h(const uint32_t w[2], float eff) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte = (w[j >> 2] >> (8 * (j & 3))) & 0xFFu;
        q[j] = ((CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - Sk<CODE>::kHalf) * eff;
    }
    return make_uint4(pack_h2(q[0], q[1]), pack_h2(q[2], q[3]), pack_h2(q[4], q[5]), pack_h2(q[6], q[7]));
}

__device__ __forceinline__ uint4 pack_x8(const float4& a, const float4& b) { return make_uint4(pack_h2(a.x, a.y), pack_h2(a.z, a.w), pack_h2(b.x, b.y), pack_h2(b.z, b.w)); }


// Weight staging for the tensor-core kernels: the S_K superblock `sb` of 64 consecutive rows is copied into shared memory with 4-byte cp.async, consecutive lanes on consecutive
// words of one row (a row is contiguous in memory).  A superblock is not 4-byte aligned in general, so the aligned words covering it are copied and the decoder starts at `off`.
template <int CODE>
struct Stage {
    static constexpr int kB = Sk<CODE>::kBytes;
    static constexpr int kNw = (kB + 3 + 3) / 4;                          // words that cover a span of kB bytes starting at any byte offset
    static constexpr int kBytes = ((64 * kNw * 4) + 127) / 128 * 128;     // one stage (64 rows), padded to 128 B
#if defined(STRATA_USE_HIP)
    static constexpr int kStages = 1;    // no async copy on AMD: one stage (the LDS is 64 KiB per workgroup)
#else
    static constexpr int kStages = 2;
#endif
};

#if defined(STRATA_USE_HIP)
// no cp.async on AMD: the 4-byte copy goes through a register (the loads of one stage_issue are all in flight before the first store waits); commit / wait are no-ops
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gsrc) { *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gsrc); }
__device__ __forceinline__ void cp_async_commit() {}
template <int N>
__device__ __forceinline__ void cp_async_wait() {}
#else
// cp.async exists from sm_80; on sm_75 (Turing) the 4-byte copy goes through a register like on AMD (commit / wait are no-ops; the stage loop is correct either way, only the overlap of the
// copy with the arithmetic of the previous stage is lost)
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gsrc);
#else
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(gsrc));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
#endif
template <int CODE>
__device__ __forceinline__ void stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows, int nsb, int sb, int tid) {
    constexpr int NW = Stage<CODE>::kNw, B = Stage<CODE>::kB;
    for (int i = tid; i < 64 * NW; i += 128) {
        const int r = i / NW, w = i - r * NW;
        const int gr = row0 + r < rows ? row0 + r : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3) + B) cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * w));
    }
}

// start of the superblock of row r inside the staged tile
template <int CODE>
__device__ __forceinline__ const uint8_t* stage_row(const uint8_t* stage, const uint8_t* wbase, int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(row) * nsb * Stage<CODE>::kB + static_cast<size_t>(sb) * Stage<CODE>::kB);
    return stage + r * Stage<CODE>::kNw * 4 + (ua & 3);
}

// ------------------------------------------------------------------------------------------------ exact-weight tensor-core helpers
// The weights go to the tensor cores as small INTEGERS (exact in fp16): S8_K q, S4/5/6_K 2q - 2*half; the group scale (D * u / 255, times 1/2 for the odd-integer codes) is applied
// to the fp32 group sums.  The float activations are split in two fp16 numbers (hi + lo, 22 bits), so a product costs two MMAs and has fp32-like accuracy.
#if defined(STRATA_USE_HIP)
// AMD WMMA (wave32), v_wmma_f32_16x16x16_f16.  gfx11 (RDNA3 / 3.5, gfx1151): A and B fragments are 16 halves per lane, lane l holds row (A) or column (B) l % 16 of the 16 k values (lanes 16..31 repeat lanes 0..15),
// accumulator element i of lane l is (row 2 i + l / 16, column l % 16).  gfx12 (RDNA4, gfx1201): fragments are 8 halves, lane l holds row / column l % 16 and k = 8 (l / 16) .. 8 (l / 16) + 7,
// accumulator element i of lane l is (row 8 (l / 16) + i, column l % 16).  Here A = the decoded weight tile (rows), B = the activation tile (tokens), so rows = M and tokens = N.
#if defined(__GFX12__)
typedef _Float16 wfrag_t __attribute__((ext_vector_type(8)));
constexpr int kWfragHalves = 8;
#else
typedef _Float16 wfrag_t __attribute__((ext_vector_type(16)));
constexpr int kWfragHalves = 16;
#endif
typedef float wacc_t __attribute__((ext_vector_type(8)));

// the fragment of one tile row (a weight row or a token; fp16, k contiguous): row_k0 points at its first k of this 16-k step
__device__ __forceinline__ wfrag_t wmma_load(const __half* row_k0, int lane) {
    wfrag_t f;
#if defined(__GFX12__)
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 16);
#else
    const uint4 v0 = *reinterpret_cast<const uint4*>(row_k0), v1 = *reinterpret_cast<const uint4*>(row_k0 + 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f), &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
#endif
    return f;
}
__device__ __forceinline__ wacc_t wmma_f16(const wfrag_t& a, const wfrag_t& b, const wacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    return c;   // host pass / non-WMMA targets: never run
#endif
}
// the weight-row (M) index of accumulator element i
__device__ __forceinline__ int wmma_row_of(int i, int lane) {
#if defined(__GFX12__)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}
#else
// m16n8k16 exists from sm_80.  Turing (sm_75) has m16n8k8 only: the k16 step is two k8 steps on the same accumulators (A registers {a0, a1} and B register b0 carry k 0..7, {a2, a3} and b1
// carry k 8..15 in the same fragment layout), fp32 accumulation.  ldmatrix exists from sm_75.  Volta (sm_70) has neither: its kernels are the WMMA ones (ling32_volta.cu); this path never runs there.
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
#endif
#if !defined(STRATA_USE_HIP)
// ---- Volta (sm_70): WMMA 16x16x16 fp16 with fp32 accumulation.  Volta has no mma.sync m16n8k8 / m16n8k16 and no ldmatrix; the group step of the trunk GEMM and of the grouped experts (the 4 k16 steps of one
// 64-wide group over a 16-row weight tile and TN tokens, all from the shared tiles the kernels already stage) runs on the WMMA API instead, and the accumulators are handed back in the m16n8 layout
// the kernels' scale step expects (cg[2 q + h][0..3] = rows g / g + 8, tokens 16 q + 8 h + 2 t, +1), through a small per-warp shared tile (the fragment layout of WMMA is opaque).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define L32_VOLTA_PATH 1
#endif
constexpr int kVoltaCwLd = 20;                                  // floats per row of the per-warp accumulator tile (a multiple of 4 for store_matrix_sync; 20 keeps the 8 x 4 lane reads on different banks)
constexpr size_t kVoltaCwBytes = 4 * 16 * kVoltaCwLd * 4;       // four warps
inline size_t volta_extra_smem() {   // extra shared memory of the tensor-core kernels on the current device (sm_70 only)
    static std::atomic<int> cc[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (cc[dev].load() == 0) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        cc[dev].store(maj * 10 + mnr + 1);
    }
    return cc[dev].load() == 71 ? kVoltaCwBytes : 0;
}
#if defined(L32_VOLTA_PATH)
// Wrow0: the warp's 16 weight rows of the tile (fp16, row stride ldw, 32-byte aligned); Xh / Xl / Xm: [token][k] activation tiles of the group (stride ldw), NT16 x 16 tokens; Cw: this warp's 16 x kVoltaCwLd floats
template <int MODE, int NT16>
__device__ __forceinline__ void volta_group_step(const __half* Wrow0, const __half* Xh, const __half* Xl, const __half* Xm, int ldw, float* Cw, int lane, float (&cg)[NT16 * 2][4], int nt = NT16 * 16) {
    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT16];
#pragma unroll
    for (int q = 0; q < NT16; ++q) wmma::fill_fragment(acc[q], 0.0f);
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, Wrow0 + k16 * 16, ldw);
#pragma unroll
        for (int q = 0; q < NT16; ++q) {
            if (q * 16 < nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, Xh + q * 16 * ldw + k16 * 16, ldw);
                wmma::mma_sync(acc[q], fa, fb, acc[q]);
                if constexpr ((MODE & 1) != 0) {
                    wmma::load_matrix_sync(fb, Xm + q * 16 * ldw + k16 * 16, ldw);
                    wmma::mma_sync(acc[q], fa, fb, acc[q]);
                }
                if constexpr ((MODE & 4) == 0) {
                    wmma::load_matrix_sync(fb, Xl + q * 16 * ldw + k16 * 16, ldw);
                    wmma::mma_sync(acc[q], fa, fb, acc[q]);
                }
            }
        }
    }
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT16; ++q) {
        if (q * 16 < nt) {
            __syncwarp();
            wmma::store_matrix_sync(Cw, acc[q], kVoltaCwLd, wmma::mem_row_major);   // Cw[row][token]
            __syncwarp();
            cg[2 * q][0] = Cw[gq * kVoltaCwLd + 2 * tq];
            cg[2 * q][1] = Cw[gq * kVoltaCwLd + 2 * tq + 1];
            cg[2 * q][2] = Cw[(gq + 8) * kVoltaCwLd + 2 * tq];
            cg[2 * q][3] = Cw[(gq + 8) * kVoltaCwLd + 2 * tq + 1];
            cg[2 * q + 1][0] = Cw[gq * kVoltaCwLd + 8 + 2 * tq];
            cg[2 * q + 1][1] = Cw[gq * kVoltaCwLd + 8 + 2 * tq + 1];
            cg[2 * q + 1][2] = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq];
            cg[2 * q + 1][3] = Cw[(gq + 8) * kVoltaCwLd + 8 + 2 * tq + 1];
        } else {
            cg[2 * q][0] = cg[2 * q][1] = cg[2 * q][2] = cg[2 * q][3] = 0.0f;
            cg[2 * q + 1][0] = cg[2 * q + 1][1] = cg[2 * q + 1][2] = cg[2 * q + 1][3] = 0.0f;
        }
    }
    __syncwarp();
}
#endif
#else
inline size_t volta_extra_smem() { return 0; }   // AMD: no sm_70 accumulator tile (the helper is called by the host-side shared-memory sizing of the tensor-core MoE kernels)
#endif

// 8 weights (two words of 4 bytes, see load_w8) -> 8 exact integers as fp16
#if !defined(STRATA_USE_HIP) && !defined(L32_SLOW_DECODE)
// Two weights per half2 without float conversions: a byte b placed under the high byte 0x64 is the half 1024 + b (exact), so (b | 0x6400) - 1024 = b; S8_K: (b ^ 0x80) is q + 128, minus 1152 gives
// the signed q; S4/5/6_K: q2 = 2 b - c in one half2 fma.  Every value is a small integer, the same fp16 numbers as the float path.
template <int CODE>
__device__ __forceinline__ uint4 decode8_int(const uint32_t w[2]) {
    const uint32_t k1024 = 0x64006400u;
    uint32_t out[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t x = (CODE == 8) ? (w[i] ^ 0x80808080u) : w[i];
        const uint32_t lo = __byte_perm(x, 0x64646464u, 0x5140), hi = __byte_perm(x, 0x64646464u, 0x5342);   // half2 (1024 + b0, 1024 + b1), (1024 + b2, 1024 + b3)
        uint32_t r[2];
        if (CODE == 8) {
            const uint32_t k1152 = 0x64806480u;   // 1152 = 1024 + 128
            const __half2 a0 = __hsub2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&k1152));
            const __half2 a1 = __hsub2(*reinterpret_cast<const __half2*>(&hi), *reinterpret_cast<const __half2*>(&k1152));
            r[0] = *reinterpret_cast<const uint32_t*>(&a0);
            r[1] = *reinterpret_cast<const uint32_t*>(&a1);
        } else {
            const __half2 two = __floats2half2_rn(2.0f, 2.0f), negc = __floats2half2_rn(CODE == 2 ? -3.0f : CODE == 3 ? -7.0f : CODE == 4 ? -15.0f : CODE == 5 ? -31.0f : -63.0f, CODE == 2 ? -3.0f : CODE == 3 ? -7.0f : CODE == 4 ? -15.0f : CODE == 5 ? -31.0f : -63.0f);
            const __half2 u0 = __hsub2(*reinterpret_cast<const __half2*>(&lo), *reinterpret_cast<const __half2*>(&k1024));
            const __half2 u1 = __hsub2(*reinterpret_cast<const __half2*>(&hi), *reinterpret_cast<const __half2*>(&k1024));
            const __half2 a0 = __hfma2(u0, two, negc), a1 = __hfma2(u1, two, negc);
            r[0] = *reinterpret_cast<const uint32_t*>(&a0);
            r[1] = *reinterpret_cast<const uint32_t*>(&a1);
        }
        out[2 * i] = r[0];
        out[2 * i + 1] = r[1];
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}
#else
template <int CODE>
__device__ __forceinline__ uint4 decode8_int(const uint32_t w[2]) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte = (w[j >> 2] >> (8 * (j & 3))) & 0xFFu;
        q[j] = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : 2.0f * static_cast<float>(byte) - (CODE == 2 ? 3.0f : CODE == 3 ? 7.0f : CODE == 4 ? 15.0f : CODE == 5 ? 31.0f : 63.0f);
    }
    return make_uint4(pack_h2(q[0], q[1]), pack_h2(q[2], q[3]), pack_h2(q[4], q[5]), pack_h2(q[6], q[7]));
}
#endif

template <int CODE>
__device__ __forceinline__ float group_scale(const uint8_t* blk, float Dh, int g) {
    return Dh * (static_cast<float>(blk[2 + g]) / 255.0f) * (CODE == 8 ? 1.0f : 0.5f);
}

// Scale of an activation group: a power of two that brings the group maximum to [2^10, 2^11), so that the fp16 terms hi / mid / lo (which are normal numbers from 2^-14 up) keep their
// relative precision whatever the magnitude of the activations (the plain fp16 split loses everything below ~2^-14 and the lo term below ~2^-25).  The exact inverse is applied to the fp32 group sum.
__device__ __forceinline__ void group_pow2(float am, float& sc, float& isc) {
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;   // am >= 0: the exponent field (denormals and zero land below -100 and are clamped)
    e = max(e, -100);
    sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);
}

// 4 floats -> hi, mid, lo fp16 (mid only when THREE: 33 bits, the float exactly) as 4 halves each
template <bool THREE>
__device__ __forceinline__ void split_x4(const float4& a, uint2& hi, uint2& mid, uint2& lo) {
    const float v[4] = {a.x, a.y, a.z, a.w};
    __half h[4], m[4], l[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __float2half_rn(v[j]);
        const float r1 = v[j] - __half2float(h[j]);
        if (THREE) {
            m[j] = __float2half_rn(r1);
            l[j] = __float2half_rn(r1 - __half2float(m[j]));
        } else {
            m[j] = __float2half_rn(0.0f);
            l[j] = __float2half_rn(r1);
        }
    }
    auto pk = [](__half x, __half y) { const __half2 p = __halves2half2(x, y); return *reinterpret_cast<const uint32_t*>(&p); };
    hi = make_uint2(pk(h[0], h[1]), pk(h[2], h[3]));
    mid = make_uint2(pk(m[0], m[1]), pk(m[2], m[3]));
    lo = make_uint2(pk(l[0], l[1]), pk(l[2], l[3]));
}

// 8 floats -> hi and lo halves (8 fp16 each)
__device__ __forceinline__ void split_x8(const float4& a, const float4& b, uint4& hi, uint4& lo) {
    const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t h[4], l[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half h0 = __float2half_rn(v[2 * j]), h1 = __float2half_rn(v[2 * j + 1]);
        const __half2 hh = __halves2half2(h0, h1);
        const __half2 ll = __floats2half2_rn(v[2 * j] - __half2float(h0), v[2 * j + 1] - __half2float(h1));
        h[j] = *reinterpret_cast<const uint32_t*>(&hh);
        l[j] = *reinterpret_cast<const uint32_t*>(&ll);
    }
    hi = make_uint4(h[0], h[1], h[2], h[3]);
    lo = make_uint4(l[0], l[1], l[2], l[3]);
}
}  // namespace dev
}  // namespace strata::ling32::gpu
