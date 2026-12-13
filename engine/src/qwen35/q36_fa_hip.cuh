// src/qwen35/q36_fa_hip.cuh - the q36 prompt attention as one flash-attention kernel on RDNA4 matrix cores (HIP, gfx12).
//
// The prompt branch of the q36 attention (q36_engine.cu, `T > kGemmT`) builds the whole score matrix: a strided
// QK^T GEMM per KV head into an FP32 score buffer, k_attn_softmax16, then the PV GEMM, in query slices whose scores
// fit the buffer (tq). At long context that is most of the prompt's attention time. This kernel does the same
// arithmetic in one pass per layer and chunk, with an online softmax and no score buffer.
//
// Opt-in: STRATA_Q36_FA=1 (HIP, gfx1200 / gfx1201 only). Unset, or on any other card or build, q36_fa_hip_launch()
// returns false and the engine keeps the hipBLAS branch, unchanged.
//
// Inputs are the FP16 operands the hipBLAS branch already prepares, so every --kv type works the same way:
//   Q  [T][H][HD]      q16 (k_to_f16 of q)
//   K,V [HKV][P][HD]   k16 / v16 (the visible prefix P = p0 + T, converted from the cache by k_kv_*_f16)
//   O  [T][H][HD]      att, FP32; the output gate stays outside (k_gate_mul)
// Precision is that of the hipBLAS branch: FP16 operands, FP32 accumulation and FP32 scores, FP16 probabilities into
// the P.V product. The summation order differs (slices of 32 cells, online rescaling), so the output is not bitwise
// equal; STRATA_Q36_FA_HIP_CHECK compares it with the hipBLAS branch on the same inputs.
//
// Geometry: HD = 256 and G = H / HKV = 8 query heads per KV head (Qwen3.6-35B-A3B and its fine-tunes such as Ornith:
// H 16, HKV 2). Anything else keeps the hipBLAS branch.
//
// Layout. A block is 8 waves (wave32) for one KV head and kQB = 8 consecutive prompt rows: 4 tiles of 16 WMMA rows
// (2 prompt rows x the 8 query heads of the KV group, row r = qlocal * 8 + g), two waves per tile, each owning half
// of the head dims (128) for q.k and for the output. That halves the registers a wave keeps (Q fragments and the
// output accumulators); with one wave per tile and all 256 dims the kernel needed 253 VGPRs and every WMMA waited
// for its own load.
// Per 32-cell slice, with two barriers:
//   1. each wave computes its partial 16 x 32 scores; the K fragments come straight from global memory (staging K
//      in LDS and one more barrier cost 20% of the kernel). The dh = 1 wave leaves its partial scores in LDS.
//   barrier
//   2. the dh = 0 wave of a tile adds the two halves and runs the online softmax in registers (row max by DPP
//      row_xmask, row sums kept per lane and added once at the end); it writes the FP16 probabilities and the 8
//      rescale factors of each lane. Meanwhile the dh = 1 waves stage V transposed (dims x cells) in LDS: V is
//      turned around in registers as 8 x 8 tiles so every LDS store is 16 bytes (2-byte stores of V^T cost 3x the
//      kernel time).
//   barrier
//   3. each wave rescales its accumulators (skipped when no row maximum of the wave moved) and adds P . V for its
//      128 output dims.
// LDS is 41,984 bytes. Measured: padded to 43,008 bytes the time is the same, at 44,032 and more it is 12% longer
// (a guess, not checked: a third block no longer fits beside two others). Measured too: 64-byte rows of V^T are 35%
// slower than 80-byte ones and 96-byte rows 8% slower, so the row strides stay off multiples of 32 bytes.
// gfx12 v_wmma_f32_16x16x16_f16 fragments (wave32, as checked in qsa_prompt_attn.cu S6): A lane l holds
// A[l % 16][(l / 16) * 8 + i], B lane l holds B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16],
// i = 0..7. With row r = qlocal * 8 + g, a lane's C rows are the 8 heads of prompt row qlocal = l / 16, so the causal
// mask and the softmax state of a lane belong to one prompt row.
// Measured on an RX 9070 XT (gfx1201), one 2048-row chunk, kernel alone, GPU warmed up, random inputs: 45.7 ms at
// 98K earlier cells (72 TFLOP/s), 22.5 ms at 48K, 7.2 ms at 14K, 1.7 ms at 2K, 0.55 ms at 0 (the version before
// this one: 78 / 38 / 12.3 / 2.8 / 0.97 ms in the same runs). With all-zero inputs it is 38.9 ms at 98K.
// The hipBLAS branch took 287 / 98 / 23 ms at 98K / 48K / 14K in the engine.

#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/gfx_arch.hpp"

namespace q36fa_hip {

constexpr int kHD = 256;           // head_dim
constexpr int kG = 8;              // query heads per KV head
constexpr int kTiles = 4;          // 16-row tiles per block (2 prompt rows each)
constexpr int kWaves = 2 * kTiles; // two waves per tile: each owns half of the head dims
constexpr int kThreads = kWaves * 32;
constexpr int kQB = 2 * kTiles;    // prompt rows per block
constexpr int kDH = kHD / 2;       // the head dims of one wave
constexpr int kSlice = 32;         // KV cells per slice: two 16-column tiles
constexpr int kVLD = kSlice + 8;   // V^T rows in LDS, halves (80 B)
constexpr int kPLD = kSlice + 8;   // P rows in LDS, halves
constexpr int kSCLD = 16 + 4;      // a lane's partial scores in LDS, floats (80 B)
constexpr int kALLD = 8 + 4;       // a lane's rescale factors in LDS, floats (48 B)

#if defined(__HIP_PLATFORM_AMD__)   // the device code: HIP builds only (a CUDA build compiles the false stub below)

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_Q36_FA_WMMA 1
#else
#define STRATA_Q36_FA_WMMA 0
#endif

typedef _Float16 fh8 __attribute__((ext_vector_type(8)));
typedef float ff8 __attribute__((ext_vector_type(8)));
typedef float ff4 __attribute__((ext_vector_type(4)));

// 8 floats to and from LDS as two 16-byte pieces
__device__ __forceinline__ void put8(float* p, ff8 v) {
    *reinterpret_cast<ff4*>(p) = __builtin_shufflevector(v, v, 0, 1, 2, 3);
    *reinterpret_cast<ff4*>(p + 4) = __builtin_shufflevector(v, v, 4, 5, 6, 7);
}
__device__ __forceinline__ ff8 get8(const float* p) {
    return __builtin_shufflevector(*reinterpret_cast<const ff4*>(p), *reinterpret_cast<const ff4*>(p + 4), 0, 1, 2, 3, 4, 5, 6, 7);
}

struct alignas(16) Smem {
    float sc[kTiles][32][kSCLD];         // the dh = 1 wave's partial q.k, as its lanes hold it (read by the same lane of dh = 0)
    float al[kTiles][32][kALLD];         // the dh = 0 wave's rescale factors (at the end: row sums) for the same lane of dh = 1
    _Float16 vt[kHD][kVLD];              // the slice's V, transposed: one row per dim
    _Float16 p[kTiles][16][kPLD];        // each tile's FP16 probabilities, re-read as an A fragment
};

__device__ __forceinline__ ff8 wmma(fh8 a, fh8 b, ff8 c) {
#if STRATA_Q36_FA_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

// x from the lane whose index differs in the bits of MASK (inside a row of 16 lanes): DPP row_xmask, no LDS trip
template <int MASK>
__device__ __forceinline__ float xor16(float x) {
#if STRATA_Q36_FA_WMMA
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 | MASK, 0xf, 0xf, false));
#else
    return x;
#endif
}
// 2^x as one v_exp_f32 (exp2f adds a denormal-result path: ldexp, compare and select per call)
__device__ __forceinline__ float exp2_raw(float x) {
#if STRATA_Q36_FA_WMMA
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}
__device__ __forceinline__ float row16_max(float x) {
    x = fmaxf(x, xor16<1>(x)); x = fmaxf(x, xor16<2>(x)); x = fmaxf(x, xor16<4>(x)); return fmaxf(x, xor16<8>(x));
}
__device__ __forceinline__ float row16_sum(float x) {
    x += xor16<1>(x); x += xor16<2>(x); x += xor16<4>(x); return x + xor16<8>(x);
}

// grid (ceil(T / kQB), HKV), block kThreads. Wave w: tile m = w % kTiles (prompt rows 2m, 2m + 1 of the block),
// head-dim half dh = w / kTiles (dims [dh * 128, dh * 128 + 128) of q.k and of the output).
__global__ void __launch_bounds__(kThreads) k_q36_fa(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                     const __half* __restrict__ V, float* __restrict__ O, int T, int P,
                                                     int p0, int H, float scale_log2) {
#if STRATA_Q36_FA_WMMA
    __shared__ Smem S;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int m = warp % kTiles, dh = warp / kTiles;
    const int kvh = blockIdx.y;
    const int row0 = blockIdx.x * kQB;                  // the block's first prompt row
    const _Float16* Kh = reinterpret_cast<const _Float16*>(K) + (size_t) kvh * P * kHD;
    const _Float16* Vh = reinterpret_cast<const _Float16*>(V) + (size_t) kvh * P * kHD;

    // A fragments of Q for this wave's dims: row col = (prompt row 2m + col / 8, head col % 8),
    // k = dh * 128 + kk * 16 + half * 8 + i
    fh8 qa[kDH / 16];
    {
        const int qrow = row0 + 2 * m + col / kG, g = col % kG;
        const bool ok = qrow < T;
        const _Float16* src =
            reinterpret_cast<const _Float16*>(Q) + ((size_t) qrow * H + kvh * kG + g) * kHD + dh * kDH + half * 8;
#pragma unroll
        for (int kk = 0; kk < kDH / 16; ++kk) {
            if (ok) {
                const uint4 v = *reinterpret_cast<const uint4*>(src + kk * 16);
                qa[kk] = *reinterpret_cast<const fh8*>(&v);
            } else {
                qa[kk] = fh8{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
    }
    // the C rows of this lane are the 8 heads of prompt row qrow_c; its absolute position bounds the visible cells
    const int qrow_c = row0 + 2 * m + half;
    const int qpos = p0 + (qrow_c < T ? qrow_c : T - 1);
    float mrow[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { mrow[i] = -INFINITY; l[i] = 0.0f; }
    ff8 acc[kDH / 16];
#pragma unroll
    for (int j = 0; j < kDH / 16; ++j) acc[j] = ff8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // the block's last row sees cells [0, p0 + last row]; later cells are never needed
    const int last = row0 + kQB - 1 < T ? row0 + kQB - 1 : T - 1;
    const int n_cells = p0 + last + 1;
    for (int c0 = 0; c0 < n_cells; c0 += kSlice) {
        // ---- partial scores over this wave's 128 dims: 16 rows x 32 cells; B fragments loaded 8 at a time.
        // No barrier here: the LDS this slice writes is last read before the previous slice's second barrier (scores,
        // rescale factors) or written after this slice's first one (P, V^T).
        ff8 s[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            fh8 b[kDH / 16];
            // K straight from global memory; a cell past the block's last one is read from the last one (it is masked)
            const int kc = c0 + nt * 16 + col < n_cells ? c0 + nt * 16 + col : n_cells - 1;
            const _Float16* kb = Kh + (size_t) kc * kHD + dh * kDH + half * 8;
#pragma unroll
            for (int kk = 0; kk < kDH / 16; ++kk)
                b[kk] = *reinterpret_cast<const fh8*>(kb + kk * 16);
            s[nt] = ff8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < kDH / 16; ++kk) s[nt] = wmma(qa[kk], b[kk], s[nt]);
        }
        if (dh == 1) { put8(&S.sc[m][lane][0], s[0]); put8(&S.sc[m][lane][8], s[1]); }
        __syncthreads();

        // ---- online softmax over the full scores, in the dh = 0 wave only: lane (col, half) holds
        // S[half * 8 + i][nt * 16 + col]; a row's 32 cells are in the 16 lanes of the same half. It writes P and, for the
        // same lane of the dh = 1 wave, the rescale factors of the lane's 8 rows.
        float alpha[8];
        if (dh == 0) {
            const bool full = c0 + kSlice - 1 <= p0 + row0;  // every row of the block sees every cell of the slice
            const bool vis0 = full || c0 + col <= qpos, vis1 = full || c0 + 16 + col <= qpos;
            const ff8 o0 = get8(&S.sc[m][lane][0]), o1 = get8(&S.sc[m][lane][8]);
            ff8 av;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float f0 = s[0][i] + o0[i];
                const float f1 = s[1][i] + o1[i];
                const float a0 = vis0 ? f0 * scale_log2 : -INFINITY;
                const float a1 = vis1 ? f1 * scale_log2 : -INFINITY;
                const float mx = row16_max(fmaxf(a0, a1));
                const float m_new = fmaxf(mrow[i], mx);
                const bool none = m_new == -INFINITY;        // nothing visible yet for this row
                const float ea = exp2_raw(mrow[i] - m_new);   // 0 for a row that had nothing before (2^-inf), NaN only if none
                alpha[i] = none ? 1.0f : ea;
                const float p0v = (vis0 && !none) ? exp2_raw(a0 - m_new) : 0.0f;
                const float p1v = (vis1 && !none) ? exp2_raw(a1 - m_new) : 0.0f;
                S.p[m][half * 8 + i][col] = (_Float16) p0v;
                S.p[m][half * 8 + i][16 + col] = (_Float16) p1v;
                l[i] = l[i] * alpha[i] + p0v + p1v;         // this lane's part of the row sum: the lanes are added at the end
                mrow[i] = m_new;
                av[i] = alpha[i];
            }
            put8(&S.al[m][lane][0], av);
        } else {
            // ---- meanwhile the dh = 1 waves stage V transposed (dims x cells): each thread moves one 8-cell x 8-dim
            // tile, turned around in registers, so every LDS store is 16 bytes (2-byte stores of V^T were most of the
            // time). Every wave has left the previous slice's P.V before the barrier above.
            const int tv = t - kThreads / 2;
            const int cg = tv / (kHD / 8), dg = tv % (kHD / 8);    // cells cg * 8.., dims dg * 8..
            uint4 vv[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int cell = c0 + cg * 8 + c;
                vv[c] = cell < n_cells ? *reinterpret_cast<const uint4*>(Vh + (size_t) cell * kHD + dg * 8)
                                       : make_uint4(0, 0, 0, 0);
            }
            const uint16_t* e = reinterpret_cast<const uint16_t*>(vv);   // e[c * 8 + j]: cell c, dim j
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 o;
                o.x = (uint32_t) e[0 * 8 + j] | ((uint32_t) e[1 * 8 + j] << 16);
                o.y = (uint32_t) e[2 * 8 + j] | ((uint32_t) e[3 * 8 + j] << 16);
                o.z = (uint32_t) e[4 * 8 + j] | ((uint32_t) e[5 * 8 + j] << 16);
                o.w = (uint32_t) e[6 * 8 + j] | ((uint32_t) e[7 * 8 + j] << 16);
                *reinterpret_cast<uint4*>(&S.vt[dg * 8 + j][cg * 8]) = o;
            }
        }
        __syncthreads();                                 // P and the rescale factors are written
        if (dh == 1) {
            const ff8 av = get8(&S.al[m][lane][0]);
#pragma unroll
            for (int i = 0; i < 8; ++i) alpha[i] = av[i];
        }
        int moved = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) moved |= (int) (alpha[i] != 1.0f);
        if (__any(moved)) {                              // wave-uniform: no row max moved -> every alpha is 1, skip 64 multiplies
#pragma unroll
            for (int j = 0; j < kDH / 16; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] *= alpha[i];
        }

        // ---- O[:, this wave's dims] += P (16 x 32) . V (32 x 128): A = P rows, B = V^T rows, 8 B fragments at a time
        fh8 pa[2];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) pa[ks] = *reinterpret_cast<const fh8*>(&S.p[m][col][ks * 16 + half * 8]);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            fh8 b[kDH / 16];
#pragma unroll
            for (int j = 0; j < kDH / 16; ++j)
                b[j] = *reinterpret_cast<const fh8*>(&S.vt[dh * kDH + j * 16 + col][ks * 16 + half * 8]);
#pragma unroll
            for (int j = 0; j < kDH / 16; ++j) acc[j] = wmma(pa[ks], b[j], acc[j]);
        }
    }

    // ---- O = acc / l, rows (qrow_c, head i), columns dh * 128 + j * 16 + col
    // (without this barrier a dh = 0 wave can overwrite the last slice's rescale factors before its dh = 1 wave has
    // read them: 9 of 600 runs gave wrong rows in one build without it)
    __syncthreads();
    if (dh == 0) {                                       // the row sums, also for the dh = 1 wave of the tile
        ff8 lv;
#pragma unroll
        for (int i = 0; i < 8; ++i) lv[i] = l[i] = row16_sum(l[i]);
        put8(&S.al[m][lane][0], lv);
    }
    __syncthreads();
    if (dh == 1) {
        const ff8 lv = get8(&S.al[m][lane][0]);
#pragma unroll
        for (int i = 0; i < 8; ++i) l[i] = lv[i];
    }
    if (qrow_c < T) {
        float* dst = O + ((size_t) qrow_c * H + kvh * kG) * kHD + dh * kDH;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
#pragma unroll
            for (int j = 0; j < kDH / 16; ++j) dst[(size_t) i * kHD + j * 16 + col] = acc[j][i] * inv;
        }
    }
#endif
}

#endif  // __HIP_PLATFORM_AMD__

// STRATA_Q36_FA set (and not "0") on a card the kernel is compiled for (gfx1200 / gfx1201, gfx_arch.hpp): the kernel
// may run. Read once; says so on stderr the first time, so a log shows which path a run took.
inline bool q36_fa_hip_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const int on = [] {
        const char* e = std::getenv("STRATA_Q36_FA");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0) return 0;
        int dev = 0;
        hipDeviceProp_t prop;
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 0;
        const bool ok = strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        std::fprintf(stderr, ok ? "strata-q36: prompt attention on the flash-attention kernel (STRATA_Q36_FA, %s)\n"
                                : "strata-q36: STRATA_Q36_FA is for gfx1200 / gfx1201; %s keeps the hipBLAS attention\n",
                     prop.gcnArchName);
        return ok ? 1 : 0;
    }();
    return on != 0;
#else
    return false;
#endif
}

// Launch for one layer and chunk. true: the kernel was launched and writes `att`; false: not this geometry / card /
// build, or the launch failed (an error left from earlier work also stops it here, and stays set for the engine's own
// check), so the caller runs the GEMMs.
inline bool q36_fa_hip_launch(cudaStream_t st, const __half* q16, const __half* k16, const __half* v16, float* att,
                              int T, int P, int p0, int H, int HKV, int HD, float scale) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!q36_fa_hip_enabled() || HD != kHD || HKV <= 0 || H != HKV * kG || T <= 0 || P != p0 + T) return false;
    if (hipPeekAtLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(k_q36_fa, dim3((unsigned) ((T + kQB - 1) / kQB), (unsigned) HKV), dim3(kThreads), 0, st, q16,
                       k16, v16, att, T, P, p0, H, scale * 1.4426950408889634f);
    return hipPeekAtLastError() == hipSuccess;
#else
    (void) st; (void) q16; (void) k16; (void) v16; (void) att; (void) T; (void) P; (void) p0; (void) H; (void) HKV;
    (void) HD; (void) scale;
    return false;
#endif
}

}  // namespace q36fa_hip
