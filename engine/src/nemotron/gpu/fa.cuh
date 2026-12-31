// gpu: the TC flash-attention prefill kernel of src/qwen35/q36_fa.cuh, adapted for
// src/nemotron/nemotron_fa.cuh - the TC flash-attention prefill kernel of src/qwen35/q36_fa.cuh, adapted for
// Nemotron 3.5 Lightning: head_dim 128 (was 256) and 16 query heads per KV head (was 8).  The tile geometry is
// derived from kHD/kG, so the same (Qs, Slice) instantiations stay valid.
// src/qwen35/q36_fa.cuh - the prompt attention of q36 on tensor cores (FA pilot, step 1, second iteration).
//
// Replaces the cuBLAS branch of q36_engine.cu:2275-2302 (sliced QK^T + k_attn_softmax16 + sliced PV) with one
// flash-style kernel: no score buffer, so no tq limit and no ~45 000 launches per prompt.
//
// Why this is not a literal port of llama.cpp's fattn-mma-f16.cuh: that kernel is built on the tl:: fragment types
// of ggml-cuda/mma.cuh (1606 lines), which pull in ggml-cuda/common.cuh, and strata_qwen35's include directories
// (CMakeLists.txt:917) do not see them. The math is the same m16n8k16 f16 -> f32 MMA with the fragment mapping
// documented at qsa_prompt_attn.cu:91-95, and that file's mma16816 (qsa_prompt_attn.cu:57-72) is copied verbatim.
//
// The tile is now a template: kQs queries per block (4 or 8, so 32 or 64 MMA rows) and kSlice KV positions per
// slice (32 or 64). The four combinations are the ones Cfg accepts; the launcher dispatches over them, so the
// pilot can pick the tile per layer without touching this file again.
//
// A block owns one KV head and kG * kQs rows = the G = 8 query heads of that KV head for kQs queries; KV is walked
// in slices with an online softmax and the p.v accumulators live in registers across the slices. The warps split
// the rows into 16-row MMA tiles (MT of them) and, within a row block, the columns in half: WarpPerM = 2 in every
// tile, so a warp owns 16 rows, half of the score columns (ScoreTiles of 8) and half of DV (PvTiles of 8 = 128
// columns) - the accumulator is acc[16][4] = 64 registers per thread in all four variants, and the block grows
// with the rows (Threads = kThreadsPerRow * kRows: 128 threads for 32 rows, 256 for 64).
// The layouts are q36's, passed as strides - they are all multiples of 16 bytes, so nothing is repacked
// (prep2/fa-pilot-design.md section 1):
//   Q [T][H][HD] f16   (q16, q36_engine.cu:1657, filled by k_to_f16 :2273)
//   K,V [HKV][P][HD] f16 (k16/v16 :1655-1656, filled by k_kv_f16_kv :2256-2270)
//   O [T][H][HD] f32   (att :1639), before the gate: k_gate_mul :2303 stays outside this kernel.
//
// K and V share one staged buffer (S.kv): the slice's K is consumed by the score MMA and V by p.v, and the barrier
// that already sits between those two phases is what makes the reuse safe. Without the alias the 8x64 tile needs
// 128 512 B of shared and sm_80 allows 101 376 B per block, so that variant could not launch at all; with it the
// four tiles cost 41 216 / 65 536 / 64 256 / 94 720 B (shared_bytes_of below). The price is that the V load no
// longer overlaps the score MMA - it issues one barrier later.
//
// Second change against the first iteration, and it is a bug fix rather than a knob: the running max of a row used
// to live in shared (mrow[kRows]), read by the four threads of the row's quad and written by one of them in the
// same slice. No barrier sits between those two, so a quad thread could read the value its leader had just written
// for the SAME slice and rescale its row by exp2(0) = 1 instead of the real decay - the lsum of that row would then
// grow past the softmax denominator and the row's output would be quietly wrong. The max now lives in the registers
// of the quad (m_cur, identical in all four threads because mx is shuffle-reduced), and shared keeps only lsum and
// alpha: lsum is touched by the leader alone, alpha is written before and read after a barrier.
//
// Third change (FA2 step): the full S.s score tile is gone. The slice's scores are exponentiated straight from the
// MMA fragments (cq), and the row's running max travels through a two-slot shared array per row (one slot per
// column half of the row block) instead of a Rows x Slice float tile; the running sum keeps one slot per half too.
// That frees 4.4..17 KiB of shared and leaves room for the 16-query tile (16 x 32, 96.8 KiB): a block now walks
// the KV prefix for 16 queries instead of 4, so the prompt's K/V traffic drops fourfold - the FA is bound by that
// traffic, not by the MMA.
//
// It is compiled into the engine (q36_engine.cu includes it) and runs on the STRATA_Q36_FA_LAYER branch
// (--fa / -2 = every layer, -1 = the cuBLAS branch, which stays the default); the tile is --fa-tile,
// the per-phase counters are STRATA_Q36_FA_PROF, the parity check against cuBLAS is STRATA_Q36_FA_CHECK.

#pragma once
#include "strata/kernels/kv_fp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace nemofa {

constexpr int kHD = 128;        // head_dim = DKQ = DV
constexpr int kG = 16;           // query heads per KV head (H / HKV = 16 / 2)
constexpr int kPad = 8;         // row padding in halves: 16-byte rows, banks spread (kLD stays a multiple of 8)
constexpr int kLD = kHD + kPad;
constexpr int kThreadsPerRow = 4;   // a softmax row belongs to a quad: two shfl_xor steps reduce it

// The tile geometry. Every constant the kernel uses is derived here, so a new (kQs, kSlice) pair is one more
// instantiation as long as the asserts below hold; the asserts are the contract the launcher relies on.
template <int Qs_, int Slice_, bool F16LO_ = false>
struct Cfg {
    static constexpr int Qs = Qs_, Slice = Slice_;
    static constexpr bool F16LO = F16LO_;   // residual-softmax: a p_lo mirror tile follows SmemT in shared
    static constexpr int Rows = kG * Qs;                        // MMA rows of the block: 32 or 64
    static constexpr int MT = Rows / 16;                        // 16-row tiles: 2 or 4
    static constexpr int NW = Slice / 8;                        // 8-column score tiles of a slice: 4 or 8
    static constexpr int Threads = kThreadsPerRow * Rows;       // 128 or 256
    static constexpr int Warps = Threads / 32;                  // 4 or 8
    static constexpr int WarpPerM = Warps / MT;                 // warps sharing a row block: 2 in all four tiles
    static constexpr int ScoreTiles = NW / WarpPerM;            // score tiles a warp computes: 2 or 4
    static constexpr int PvCols = kHD / WarpPerM;               // DV columns a warp accumulates: 128
    static constexpr int PvTiles = PvCols / 8;                  // ... as 8-column tiles: 16
    // the p tile row is Slice halves: 32 halves = 64 bytes, already a multiple of 16, so the 16x32 tile drops
    // the bank-spreading padding to fit the 101 376 B sm_80 limit (98 816 B instead of 102 912 B)
    static constexpr int PPad = (Qs == 16 && Slice == 32) ? 0 : kPad;
    static_assert(Qs == 1 || Qs == 2 || Qs == 4 || Qs == 8 || Qs == 12 || Qs == 16, "the FA pilot instantiates kQs = 1, 2, 4, 8, 12 and 16");
    static_assert(Slice == 16 || Slice == 32 || Slice == 64, "the FA pilot instantiates kSlice = 16, 32 and 64");
    static_assert(Rows % 16 == 0, "the rows of a block must divide into 16-row MMA tiles");
    static_assert(Warps % MT == 0, "the row blocks must divide the warps");
    static_assert(NW % WarpPerM == 0, "the score tiles of a row block must divide its warps");
    static_assert(PvCols % 8 == 0, "DV must split across the warps of a row block");
    static_assert(WarpPerM <= 2, "the slice max/sum exchange has two slots per row");
    static_assert(Slice % 16 == 0, "the p.v steps of a slice are 16 columns");
    static_assert(Threads <= 1024, "the block is bigger than CUDA allows");
};

// m16n8k16 (sm_80+): qsa_prompt_attn.cu:57-72 without the Turing fallback - the pilot requires sm_80+, the caller
// keeps the cuBLAS branch on anything older.
// Fragment mapping (PTX ISA, and the comment at qsa_prompt_attn.cu:91-95):
//   a[0] = A[gid][2*tig, 2*tig+1]        a[1] = A[gid+8][2*tig, 2*tig+1]
//   a[2] = A[gid][2*tig+8, 2*tig+9]      a[3] = A[gid+8][2*tig+8, 2*tig+9]
//   b[0] = B[2*tig, 2*tig+1][gid]        b[1] = B[2*tig+8, 2*tig+9][gid]
//   c[0], c[1] = C[gid][2*tig], C[gid][2*tig+1];  c[2], c[3] = the same columns of row gid+8
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
    __trap();   // unreachable: nemofa_launch() returns false and the caller keeps the cuBLAS branch
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

struct Args {
    const __half* Q;            // q16
    const __half* K;            // k16 (head kvh at kvh * stride_kv_h)
    const __half* V;            // v16
    // STRATA_NEMO_KV_MIX: E4M3 bytes + fp16 scale per (position, kv head); non-null K8 switches the decode load
    const uint8_t* K8 = nullptr;
    const uint8_t* V8 = nullptr;
    const __half* KSc = nullptr;
    const __half* VSc = nullptr;
    float* O;                   // att
    int T;                      // query rows of this sub-chunk
    int P;                      // p0 + T: the visible prefix, any value (the tail of a slice is masked)
    int p0;                     // absolute position of sub-chunk row 0
    int H;                      // query heads
    int HD;                     // head_dim
    int stride_q_t;             // H * HD
    int stride_kv_h;            // P * HD: k16/v16 are packed by the visible prefix, not by ctx
    int kv_row_stride;          // HD for the packed prefill layout ([kvh][P][HD]), kv_dim for the decode cache ([P][kvh][HD])
    int kv_head_stride;         // P * HD for the packed layout, HD for the decode cache
    int c_per;                  // > 0: decode split mode - blockIdx.x picks the slice [s*c_per, min(P, ..)), i0 = 0
    float* part_acc;            // decode mode outputs ([split][HKV][16][128] acc, [..] m, [..] l); nullptr = prefill
    float* part_m;
    float* part_l;
    float scale;                // 1 / sqrt(HD)
    unsigned long long* prof;   // optional [8] phase-cycle counters (STRATA_Q36_FA_PROF), nullptr in normal runs
};

template <typename C>
struct SmemT {
    __half q[C::Rows][kLD];
    __half kv[C::Slice][kLD];               // the slice's K, then (after the score MMA) its V
    __half p[C::Rows][C::Slice + C::PPad];
    // The two column halves of a row block own disjoint halves of a slice's columns, so the row's running max and
    // sum are exchanged through these two slots instead of the old full S.s tile (Rows x Slice floats).
    float mx[C::Rows][2];                   // per-half slice max of the two rows a quad owns
    float lsum[C::Rows][2];                 // per-half running sum of exp
};

// The residual mirror of the p tile (F16LO only): lo = pv - float(hi) of the fp32 exp2 result, so the second
// PV mma adds back what the half store of p rounded away. Lives right after SmemT in shared (sizeof is a
// multiple of 16 for every tile), same row/column layout as p, so the ldmatrix addressing is identical.
template <typename C>
struct SmemLoT {
    __half p_lo[C::Rows][C::Slice + C::PPad];
};

__device__ __forceinline__ void ldm_x4(uint32_t* r, const void* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#endif
}

// x2 (no trans): B fragments from a tile stored as [n][k] (K as stored: cell x head-dim)
__device__ __forceinline__ void ldm_x2(uint32_t* r, const void* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
#endif
}

// x2 transposed: B fragments from a row-major [k][n] tile (V as stored: cell x dim)
__device__ __forceinline__ void ldm_x2t(uint32_t* r, const void* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(addr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
#endif
}

__device__ __forceinline__ uint32_t pack2(const __half lo, const __half hi) {
    __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// grid = (ceil(T / Qs), HKV), block = Cfg<Qs, Slice>::Threads.
template <int Qs, int Slice, int Threads = Cfg<Qs, Slice>::Threads, bool F16LO = false>
__global__ void __launch_bounds__(Threads) k_fa_prefill(const Args a) {
    using C = Cfg<Qs, Slice, F16LO>;
    constexpr int kQs = C::Qs, kSlice = C::Slice, kRows = C::Rows, kThreads = C::Threads;
    constexpr int kScoreTiles = C::ScoreTiles, kPvTiles = C::PvTiles, kPvCols = C::PvCols;
    constexpr int kWarpPerM = C::WarpPerM;

    extern __shared__ __align__(16) unsigned char raw[];
    SmemT<C>& S = *reinterpret_cast<SmemT<C>*>(raw);
    SmemLoT<C>* Sl = nullptr;
    if constexpr (C::F16LO)
        Sl = reinterpret_cast<SmemLoT<C>*>(raw + sizeof(SmemT<C>));
    const int t = (int) threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const int i0 = kQs == 1 ? 0 : blockIdx.x * kQs;   // kQs == 1: blockIdx.x is the decode split index
    const int kvh = blockIdx.y;
    const int m = warp / kWarpPerM, nhalf = warp % kWarpPerM;   // row block, and its half of the columns
    const float scl2 = a.scale * 1.4426950408889634f;           // 1/sqrt(HD) * log2(e): the softmax runs in exp2
    unsigned long long ph[5] = {0, 0, 0, 0, 0}, tick = a.prof ? clock64() : 0;
#define FA_PHASE(k) if (a.prof) { const unsigned long long n_ = clock64(); ph[k] += n_ - tick; tick = n_; }

    // Row r is (i, g) = (r / kG, r % kG); its absolute position is a.p0 + i0 + i.
    for (int x = t; x < kRows * (kHD / 8); x += kThreads) {
        const int r = x / (kHD / 8), c8 = (x % (kHD / 8)) * 8;
        const int i = r / kG, g = r % kG, qrow = i0 + i;
        __half* dst = &S.q[r][c8];
        if (qrow < a.T)
            *reinterpret_cast<uint4*>(dst) =
                __ldg(reinterpret_cast<const uint4*>(a.Q + ((size_t) qrow * a.H + kvh * kG + g) * a.HD + c8));
        else
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
    // The online softmax state: each thread keeps its two rows' fragments; the per-half max and sum go through
    // S.mx / S.lsum (one slot per column half), so a row's state is the pair of its two halves' slots. m0/m8 are
    // registers again, but they are the row's GLOBAL max: every half reads both slots, so the value stays identical.
    const int row0 = m * 16 + gid;
    float m0 = -INFINITY, m8 = -INFINITY;
    for (int x = t; x < kRows * 2; x += kThreads) (&S.lsum[0][0])[x] = 0.f;
    __syncthreads();

    float acc[kPvTiles][4];                                 // this warp's PvTiles n8 tiles of its kPvCols of DV
#pragma unroll
    for (int j = 0; j < kPvTiles; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;

    // decode split (a.c_per > 0): blockIdx.x walks its own slice of the prefix, i0 stays 0 (one query row)
    const int c_beg = a.c_per > 0 ? (int) blockIdx.x * a.c_per : 0;
    const int c_end = a.c_per > 0 ? (c_beg + a.c_per < a.P ? c_beg + a.c_per : a.P) : a.P;
    for (int c0 = c_beg; c0 < c_end; c0 += kSlice) {
        const int ncol = c_end - c0 < kSlice ? c_end - c0 : kSlice;
        // ---- the slice's K into S.kv
        for (int x = t; x < kSlice * (kHD / 8); x += kThreads) {
            const int r = x / (kHD / 8), c8 = (x % (kHD / 8)) * 8;
            uint4 kv0 = make_uint4(0, 0, 0, 0);
            if (r < ncol) {
                if (a.K8) {
                    const uint8_t* kp = a.K8 + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride;
                    const float sc = __half2float(a.KSc[(size_t) (c0 + r) * (a.H / kG) + kvh]);
                    uint32_t w[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const __half lo = __float2half(strata::kernels::kv_fp8_to_f32(kp[2 * e]) * sc);
                        const __half hi = __float2half(strata::kernels::kv_fp8_to_f32(kp[2 * e + 1]) * sc);
                        const __half2 h2 = __halves2half2(lo, hi);
                        w[e] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    kv0 = make_uint4(w[0], w[1], w[2], w[3]);
                } else {
                    kv0 = __ldg(reinterpret_cast<const uint4*>(
                        a.K + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride));
                }
            }
            *reinterpret_cast<uint4*>(&S.kv[r][c8]) = kv0;
        }
        __syncthreads();
        FA_PHASE(0);

        // ---- q.k: the kRows x kSlice tile is MT x NW tiles of 16x8; the warp takes its m and ScoreTiles of n
        float cq[kScoreTiles][4];
#pragma unroll
        for (int j = 0; j < kScoreTiles; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) cq[j][e] = 0.f;
        for (int k0 = 0; k0 < kHD; k0 += 16) {
            // A: lanes 0-15 give the rows of the 16x16 tile (rows 8-15 in lanes 8-15), lanes 16-31 the same rows
            // at k+8 -> x4 loads a0..a3 of m16n8k16 in one instruction (no scalar half reads, no pack2)
            uint32_t qa[4];
            ldm_x4(qa, &S.q[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
            for (int nn = 0; nn < kScoreTiles; ++nn) {
                const int n = nhalf * kScoreTiles + nn;
                uint32_t kb[2];
                ldm_x2(kb, &S.kv[n * 8 + (lane & 7)][k0 + (((lane >> 3) & 1) << 3)]);
                mma16816(cq[nn], qa, kb);
            }
        }
        __syncthreads();                                        // S.kv is free: every warp has read its K
        FA_PHASE(1);

        // ---- the slice's V into S.kv; the scores go straight from the MMA fragments to p = exp2(s - m), the
        // running max and sum staying in the row quad's registers (no S.s tile, no barrier before the max)
        for (int x = t; x < kSlice * (kHD / 8); x += kThreads) {
            const int r = x / (kHD / 8), c8 = (x % (kHD / 8)) * 8;
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (r < ncol) {
                if (a.V8) {
                    const uint8_t* vp = a.V8 + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride;
                    const float sc = __half2float(a.VSc[(size_t) (c0 + r) * (a.H / kG) + kvh]);
                    uint32_t w[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const __half lo = __float2half(strata::kernels::kv_fp8_to_f32(vp[2 * e]) * sc);
                        const __half hi = __float2half(strata::kernels::kv_fp8_to_f32(vp[2 * e + 1]) * sc);
                        const __half2 h2 = __halves2half2(lo, hi);
                        w[e] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    vv = make_uint4(w[0], w[1], w[2], w[3]);
                } else {
                    vv = __ldg(reinterpret_cast<const uint4*>(
                        a.V + (size_t) (c0 + r) * a.kv_row_stride + c8 + (size_t) kvh * a.kv_head_stride));
                }
            }
            *reinterpret_cast<uint4*>(&S.kv[r][c8]) = vv;
        }
        FA_PHASE(2);
        float r0, r8;                                           // this slice's rescale of the two rows' acc
        {
            const int row8 = row0 + 8;
            const int qpos0 = a.p0 + i0 + row0 / kG, qpos8 = a.p0 + i0 + row8 / kG;
            float sv[kScoreTiles][4], mx0 = -INFINITY, mx8 = -INFINITY;
#pragma unroll
            for (int nn = 0; nn < kScoreTiles; ++nn) {
                const int n = nhalf * kScoreTiles + nn;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col = n * 8 + 2 * tig + (e & 1);
                    const float s = cq[nn][e] * scl2;
                    if (col < ncol && c0 + col <= (e >= 2 ? qpos8 : qpos0)) {
                        sv[nn][e] = s;
                        if (e >= 2) mx8 = fmaxf(mx8, s); else mx0 = fmaxf(mx0, s);
                    } else {
                        sv[nn][e] = -INFINITY;
                    }
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 1));
            mx8 = fmaxf(mx8, __shfl_xor_sync(0xffffffffu, mx8, 2));
            if (tig == 0) {                                     // one writer per (row, half): the quad's max
                S.mx[row0][nhalf] = mx0;
                S.mx[row8][nhalf] = mx8;
            }
            __syncthreads();                                    // both halves' maxima are in, the V load above is done
            const float mh0 = kWarpPerM > 1 ? S.mx[row0][1] : S.mx[row0][0];
            const float mh8 = kWarpPerM > 1 ? S.mx[row8][1] : S.mx[row8][0];
            const float mn0 = fmaxf(m0, fmaxf(S.mx[row0][0], mh0));
            const float mn8 = fmaxf(m8, fmaxf(S.mx[row8][0], mh8));
            r0 = m0 == -INFINITY ? 0.f : exp2f(m0 - mn0);
            r8 = m8 == -INFINITY ? 0.f : exp2f(m8 - mn8);
            m0 = mn0;
            m8 = mn8;
            float ps0 = 0.f, ps8 = 0.f;
#pragma unroll
            for (int nn = 0; nn < kScoreTiles; ++nn) {
                const int n = nhalf * kScoreTiles + nn;
                float pv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    pv[e] = sv[nn][e] == -INFINITY ? 0.f : exp2f(sv[nn][e] - (e >= 2 ? mn8 : mn0));
                // the two columns of a quad are adjacent: one half2 store a row instead of two half stores
                __half2 h01 = __floats2half2_rn(pv[0], pv[1]);
                __half2 h23 = __floats2half2_rn(pv[2], pv[3]);
                *reinterpret_cast<__half2*>(&S.p[row0][n * 8 + 2 * tig]) = h01;
                *reinterpret_cast<__half2*>(&S.p[row0 + 8][n * 8 + 2 * tig]) = h23;
                if constexpr (C::F16LO) {
                    // residual: lo is taken back out of the STORED half, so hi + lo reconstructs pv up to the
                    // half ulp of lo itself; below ~1e-4 pv it underflows the half subnormals (same as today)
                    const float l0 = pv[0] - __half2float(__low2half(h01));
                    const float l1 = pv[1] - __half2float(__high2half(h01));
                    const float l2 = pv[2] - __half2float(__low2half(h23));
                    const float l3 = pv[3] - __half2float(__high2half(h23));
                    *reinterpret_cast<__half2*>(&Sl->p_lo[row0][n * 8 + 2 * tig]) = __floats2half2_rn(l0, l1);
                    *reinterpret_cast<__half2*>(&Sl->p_lo[row0 + 8][n * 8 + 2 * tig]) = __floats2half2_rn(l2, l3);
                }
                ps0 += pv[0] + pv[1];
                ps8 += pv[2] + pv[3];
            }
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
            ps8 += __shfl_xor_sync(0xffffffffu, ps8, 1);
            ps8 += __shfl_xor_sync(0xffffffffu, ps8, 2);
            if (tig == 0) {                                     // each half owns its own sum slot
                S.lsum[row0][nhalf] = fmaf(S.lsum[row0][nhalf], r0, ps0);
                S.lsum[row8][nhalf] = fmaf(S.lsum[row8][nhalf], r8, ps8);
            }
        }
        __syncthreads();                                        // every half has written its p and lsum slot
        FA_PHASE(3);

        // ---- p.v: A = p (16 x kSlice, kSlice/16 k steps), B = the slice's V (k = a KV cell, n = the output dim)
#pragma unroll
        for (int j = 0; j < kPvTiles; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[j][e] *= (e >= 2 ? r8 : r0);
        for (int k0 = 0; k0 < kSlice; k0 += 16) {
            uint32_t pa[4];
            ldm_x4(pa, &S.p[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
            for (int nn = 0; nn < kPvTiles; ++nn) {
                const int d = nhalf * kPvCols + nn * 8;
                uint32_t vb[2];
                ldm_x2t(vb, &S.kv[k0 + (lane & 15)][d]);
                mma16816(acc[nn], pa, vb);
            }
        }
        if constexpr (C::F16LO) {
            // the lo residual accumulates into the same acc: mma16816 is additive, so no second accumulator
            // and no second lsum - the output division acc/lsum below is unchanged
            for (int k0 = 0; k0 < kSlice; k0 += 16) {
                uint32_t pa[4];
                ldm_x4(pa, &Sl->p_lo[m * 16 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
#pragma unroll
                for (int nn = 0; nn < kPvTiles; ++nn) {
                    const int d = nhalf * kPvCols + nn * 8;
                    uint32_t vb[2];
                    ldm_x2t(vb, &S.kv[k0 + (lane & 15)][d]);
                    mma16816(acc[nn], pa, vb);
                }
            }
        }
        __syncthreads();                                        // the next slice rewrites kv/p/s
        FA_PHASE(4);
    }
    if (a.prof && threadIdx.x == 0)
        for (int k_ = 0; k_ < 5; ++k_) atomicAdd(&a.prof[k_], ph[k_]);

    // ---- O = acc / lsum, in the [T][H][HD] layout (the gate is applied by the caller's k_gate_mul);
    // decode split mode (a.part_acc != nullptr): the partials (acc, m, l) go to the combine kernel's buffers
    const float ld0 = S.lsum[row0][0] + (kWarpPerM > 1 ? S.lsum[row0][1] : 0.f);
    const float ld8 = S.lsum[row0 + 8][0] + (kWarpPerM > 1 ? S.lsum[row0 + 8][1] : 0.f);
    if (a.part_acc == nullptr) {
#pragma unroll
        for (int nn = 0; nn < kPvTiles; ++nn) {
            const int d = nhalf * kPvCols + nn * 8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = m * 16 + gid + (e >= 2 ? 8 : 0);
                const int col = d + 2 * tig + (e & 1);
                const int i = row / kG, g = row % kG, qrow = i0 + i;
                if (qrow < a.T)
                    a.O[((size_t) qrow * a.H + kvh * kG + g) * a.HD + col] = acc[nn][e] / (e >= 2 ? ld8 : ld0);
            }
        }
    } else {
        const size_t bidx = (size_t)(blockIdx.x * (unsigned) gridDim.y + (unsigned) kvh) * 16;
#pragma unroll
        for (int nn = 0; nn < kPvTiles; ++nn) {
            const int d = nhalf * kPvCols + nn * 8;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = m * 16 + gid + (e >= 2 ? 8 : 0);   // == the head (Qs == 1: i = 0)
                const int col = d + 2 * tig + (e & 1);
                a.part_acc[(bidx + (size_t) row) * 128 + (size_t) col] = acc[nn][e];
            }
        }
        if (tig == 0) {
            a.part_m[bidx + (size_t) row0] = m0 * 0.6931471805599453f;      // log2 -> ln for the combine's expf
            a.part_l[bidx + (size_t) row0] = ld0;
            a.part_m[bidx + (size_t) row0 + 8] = m8 * 0.6931471805599453f;
            a.part_l[bidx + (size_t) row0 + 8] = ld8;
        }
    }
}

// The tiles the pilot instantiates and what each one costs in shared memory (q + kv + p + the two-slot mx/lsum,
// 16 bytes per row): the query-heavy tiles exist so that a block walks the KV prefix for more queries, which divides
// the K/V traffic of the whole prompt by kQs/4 (it is the memory side, not the MMA, that binds).
//   4 x 32: 16896 + 16896 + 2560 +  512 = 36 864 B (36.0 KiB)  -> 2 blocks / SM on GA104 (128 threads)
//   8 x 32: 33792 + 16896 + 5120 + 1024 = 56 832 B (55.5 KiB)  -> 1 block / SM  (256 threads)
//   4 x 64: 16896 + 33792 + 4608 +  512 = 55 808 B (54.5 KiB)  -> 1 block / SM
//   8 x 64: 33792 + 33792 + 9216 + 1024 = 77 824 B (76.0 KiB)  -> 1 block / SM (256 threads)
//  16 x 32: 67584 + 16896 + 10240 + 2048 = 96 768 B (94.5 KiB) -> 1 block / SM (512 threads)
//   4 x 16: 16896 +  8448 +  3072 +  512 = 28 928 B (28.3 KiB) -> 3 blocks / SM (128 threads)
//   8 x 16: 33792 +  8448 +  6144 + 1024 = 49 408 B (48.3 KiB) -> 2 blocks / SM (256 threads)
enum Variant { k4x32 = 0, k8x32 = 1, k4x64 = 2, k8x64 = 3, k16x16 = 4, k4x16 = 5, k8x16 = 6, k16x32 = 7, k1x64 = 8, k12x64 = 9, k2x32 = 10, k4x32lo = 11, kVariantCount = 12 };

template <int Qs, int Slice, bool F16LO = false>
constexpr size_t shared_bytes_of() {
    const size_t n = sizeof(SmemT<Cfg<Qs, Slice, F16LO>>) +
                     (F16LO ? sizeof(SmemLoT<Cfg<Qs, Slice, F16LO>>) : size_t(0));
    static_assert(n <= 101376, "the tile needs more shared than sm_80 allows per block");
    return n;
}

inline size_t nemofa_shared(Variant v) {
    switch (v) {
    case k8x32: return shared_bytes_of<8, 32>();
    case k4x64: return shared_bytes_of<4, 64>();
    case k8x64: return shared_bytes_of<8, 64>();
    case k16x16: return shared_bytes_of<16, 16>();
    case k16x32: return shared_bytes_of<16, 32>();
    case k1x64: return shared_bytes_of<1, 64>();
    case k12x64: return shared_bytes_of<12, 64>();
    case k4x16: return shared_bytes_of<4, 16>();
    case k8x16: return shared_bytes_of<8, 16>();
    case k2x32: return shared_bytes_of<2, 32>();
    case k4x32lo: return shared_bytes_of<4, 32, true>();
    default: return shared_bytes_of<4, 32>();
    }
}

inline bool nemofa_available() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
    return major * 10 + minor >= 80;
}

// The launch shape of a tile: nemofa_launch re-derives it and refuses anything else, so ask for it instead of
// spelling out ceil(T / kQs) and the thread count at the call site.
struct Shape {
    dim3 grid, block;
    size_t shared = 0;
};

inline bool nemofa_shape(Variant v, int T, int HKV, Shape* out) {
    if (T <= 0 || HKV <= 0 || (int) v < 0 || (int) v >= kVariantCount) return false;
    switch (v) {
    case k8x32: out->grid = dim3((unsigned) ((T + 7) / 8), (unsigned) HKV); out->block = dim3(Cfg<8, 32>::Threads); break;
    case k4x64: out->grid = dim3((unsigned) ((T + 3) / 4), (unsigned) HKV); out->block = dim3(Cfg<4, 64>::Threads); break;
    case k8x64: out->grid = dim3((unsigned) ((T + 7) / 8), (unsigned) HKV); out->block = dim3(Cfg<8, 64>::Threads); break;
    case k16x16: out->grid = dim3((unsigned) ((T + 15) / 16), (unsigned) HKV); out->block = dim3(Cfg<16, 16>::Threads); break;
    case k16x32: out->grid = dim3((unsigned) ((T + 15) / 16), (unsigned) HKV); out->block = dim3(Cfg<16, 32>::Threads); break;
    case k1x64: out->grid = dim3(1u, (unsigned) HKV); out->block = dim3(Cfg<1, 64>::Threads); break;
    case k12x64: out->grid = dim3((unsigned) ((T + 11) / 12), (unsigned) HKV); out->block = dim3(Cfg<12, 64>::Threads); break;
    case k4x16: out->grid = dim3((unsigned) ((T + 3) / 4), (unsigned) HKV); out->block = dim3(Cfg<4, 16>::Threads); break;
    case k8x16: out->grid = dim3((unsigned) ((T + 7) / 8), (unsigned) HKV); out->block = dim3(Cfg<8, 16>::Threads); break;
    case k2x32: out->grid = dim3((unsigned) ((T + 1) / 2), (unsigned) HKV); out->block = dim3(Cfg<2, 32>::Threads); break;
    case k4x32lo: out->grid = dim3((unsigned) ((T + 3) / 4), (unsigned) HKV); out->block = dim3(Cfg<4, 32>::Threads); break;
    default: out->grid = dim3((unsigned) ((T + 3) / 4), (unsigned) HKV); out->block = dim3(Cfg<4, 32>::Threads); break;
    }
    out->shared = nemofa_shared(v);
    return true;
}

// The geometry this file is compiled for: the KAT head counts. Anything else keeps the cuBLAS branch.
inline bool nemofa_geometry(int H, int HKV, int HD) {
    return HD == kHD && H == 32 && HKV == 2 && (H / HKV) == kG;
}

template <int Qs, int Slice, bool F16LO = false>
inline bool launch_one(const Shape& sh, cudaStream_t st, const Args& a, int T, int HKV) {
    using C = Cfg<Qs, Slice, F16LO>;
    constexpr size_t kShared = sizeof(SmemT<C>) + (F16LO ? sizeof(SmemLoT<C>) : size_t(0));
    static bool raised = false;
    if ((int) sh.block.x != C::Threads || (C::Qs > 1 && (int) sh.grid.x != (T + C::Qs - 1) / C::Qs) || (int) sh.grid.y != HKV)
        return false;
    if (sh.shared != kShared) return false;
    if (!raised) {
        // Best-effort: the 4x32 tile (40.4 KiB) wants two blocks per SM, which needs the SM's shared carveout at its
        // maximum. The driver picks the carveout itself, so ask for it; if the attribute is refused the kernel still
        // launches, just with one block per SM.
        cudaFuncSetAttribute((const void*) &k_fa_prefill<Qs, Slice, C::Threads, F16LO>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (cudaFuncSetAttribute((const void*) &k_fa_prefill<Qs, Slice, C::Threads, F16LO>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kShared) != cudaSuccess)
            return false;
        raised = true;
    }
    // The error flag is per-thread and sticky: a successful call does not clear it, so a stale error from an
    // unrelated runtime call earlier in this thread would make this launch look failed (and the caller would
    // silently keep the cuBLAS branch). Clear it first; the carveout attribute above is best effort and may set it.
    (void) cudaGetLastError();
    k_fa_prefill<Qs, Slice, C::Threads, F16LO><<<sh.grid, sh.block, sh.shared, st>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

// One launch per attention layer per sub-chunk. Returns false (and launches nothing) when the geometry, the tile,
// the shape or the device is not one this file can serve, so the caller keeps the cuBLAS branch it replaced.
inline bool nemofa_launch(dim3 grid, dim3 block, cudaStream_t st, const __half* Q, const __half* K,
                          const __half* V, float* O, int T, int P, int p0, int H, int HKV, int HD, int ctx,
                          float scale, Variant v = k4x32, unsigned long long* prof = nullptr,
                          int kv_row_stride = 0, int kv_head_stride = 0, int c_per = 0,
                          float* part_acc = nullptr, float* part_m = nullptr, float* part_l = nullptr,
                          const uint8_t* K8 = nullptr, const uint8_t* V8 = nullptr,
                          const __half* KSc = nullptr, const __half* VSc = nullptr) {
    if (!nemofa_geometry(H, HKV, HD) || (int) v < 0 || (int) v >= kVariantCount) return false;
    if (P <= 0 || P > ctx) return false;
    if (!nemofa_available()) return false;
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) return false;
    const size_t need = nemofa_shared(v);
    if ((size_t) optin < need) return false;
    Shape sh;
    if (!nemofa_shape(v, T, HKV, &sh)) return false;
    sh.grid = grid;
    sh.block = block;
    sh.shared = need;
    Args a;
    a.Q = Q; a.K = K; a.V = V; a.O = O;
    a.K8 = K8; a.V8 = V8; a.KSc = KSc; a.VSc = VSc;
    a.T = T; a.P = P; a.p0 = p0; a.H = H; a.HD = HD;
    a.stride_kv_h = P * HD;
    a.kv_row_stride = kv_row_stride > 0 ? kv_row_stride : HD;
    a.kv_head_stride = kv_head_stride > 0 ? kv_head_stride : P * HD;
    a.c_per = c_per;
    a.part_acc = part_acc; a.part_m = part_m; a.part_l = part_l;
    a.scale = scale; a.prof = prof;
    switch (v) {
    case k8x32: return launch_one<8, 32>(sh, st, a, T, HKV);
    case k4x64: return launch_one<4, 64>(sh, st, a, T, HKV);
    case k8x64: return launch_one<8, 64>(sh, st, a, T, HKV);
    case k16x16: return launch_one<16, 16>(sh, st, a, T, HKV);
    case k16x32: return launch_one<16, 32>(sh, st, a, T, HKV);
    case k1x64: return launch_one<1, 64>(sh, st, a, T, HKV);
    case k12x64: return launch_one<12, 64>(sh, st, a, T, HKV);
    case k4x16: return launch_one<4, 16>(sh, st, a, T, HKV);
    case k8x16: return launch_one<8, 16>(sh, st, a, T, HKV);
    case k2x32: return launch_one<2, 32>(sh, st, a, T, HKV);
    case k4x32lo: return launch_one<4, 32, true>(sh, st, a, T, HKV);
    default: return launch_one<4, 32>(sh, st, a, T, HKV);
    }
}

}  // namespace q36fa
