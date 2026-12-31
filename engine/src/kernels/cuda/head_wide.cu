// src/kernels/cuda/head_wide.cu - the output matrix (Q6_K, 2048 inputs) for up to 32 tokens, and the best token of every row picked in the same launch.
// Two kernels, because the engine has two roundings of this product on an RTX 5090 (both off by default):
//
//   STRATA_HEAD_WIDE=1  head_wide_kernel: bit for bit the rounding of the engine's steps of 2 to 32 tokens (sums of 4 products).
//   STRATA_HEAD_WIDE=2  head_lab_kernel: NOT bit-identical to what the engine computes at 2 to 32 tokens.  It has the bits of the engine's step of ONE token,
//                       the sm120_v3::dense kernel (sums of 16 products), so a logit can differ in its last bits and, rarely, a pick with it.  It must not be
//                       counted among the bit-identical switches.  With STRATA_HEAD_WIDE_FROM=2 every width has the bits of a one-token step.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_HEAD_WIDE (opt-in, called by verify.cpp).  Compiled with --use_fast_math like native_mmvq.cu, whose arithmetic it repeats.
//
// MODE 1.  The present wide kernel (dense_i8_tc_q6k_exact_k2048_kernel) reads every activation again from global memory for every (row, token) and spends about
// a dozen instructions on each pair of 4-element dot products: 1,183 us at 32 tokens, where the matrix alone (417 MB) needs about 250.  Here
//   - two blocks stay on every shader unit for the whole matrix.  Each stages the activations of its 8 tokens in shared memory once and walks over tiles of
//     16 rows; the weights stream through a ring of three buffers, two steps ahead of the arithmetic;
//   - more than 8 tokens run as up to four groups of blocks, 8 tokens each, over the same tiles at the same time: one of them reads the memory, the others
//     find the weights in the L2 cache.  (16 tokens a block would share the decoding of the weights, but needs 73 registers a thread.)
//   - the 4-element dot products come from the INT8 tensor cores, 8 rows x 8 tokens at once;
//   - for a greedy request the logits are never written (32 MB at 32 tokens): each block keeps the best row per token, a small second kernel merges.
//
// The same bits (mode 1).  The reference (q6_q8_dot_sc) computes, for lane L = 4 kw + w4 of the 32 and superblock b,
//     s = d8[0] * float(dot0 * sc0);  s = fma(d8[1], float(dot1 * sc1), s);  t = d * s
// and adds t over b = v, v + 4, then over v = 0..3, then over the lanes by the xor butterfly 16, 8, 4, 2, 1.  dot is an integer below 2^15, sc a signed
// byte, d8 a half: d8 * sc has at most 19 significant bits, so P = d8 * sc is exact, and so is C * P for C = 1.5 * 2^23.  The tensor core adds the dot
// to the bit pattern of C, which makes the float C + dot, exactly.  So the first line is one fma, fma(C + dot0, P0, -C * P0): its exact value is
// dot0 * P0 = d8[0] * dot0 * sc0, rounded once, as in the reference; the second is fma((C + dot1) - C, P1, s) with an exact difference.  Four operations a
// lane and superblock instead of about nine, the rounding steps are the reference's.
//
// MODE 2.  The reference is dense::gemv_kernel (dense_sm120.cuh) as the engine launches it for one token on a card with 170 units: 32 lanes, no split.  The
// same summation order results from its settings for 4 and 8 tokens.  Lane 8 v + l (v = 0..3, l = 0..7) starts at +0 and adds, for superblock b = v, then
// b = v + 4, two terms, each with one fused multiply-add:
//     fma(round(d * sc * ds), dot, sum)      dot: the sum of 16 products, group g = l + 4 (l / 4), then group g + 4 of the superblock's 16 groups
// d is a half, sc a signed byte, ds a half: d * sc and sc * ds are exact, so the one rounding of the triple product does not depend on its order.  (The
// reference scales d by 1/4 and the weights by 4; powers of two change no rounding.)  Then the lanes' butterfly 16, 8, 4, 2, 1.
// One block a unit works on all tokens of its rows.  Every weight is unpacked once, into the order in which the tensor cores want it; a warp owns 8 rows x 8
// tokens and all 32 lanes' sums of them, so the whole butterfly happens in its registers.  Needs more than 64 registers: only for cards from 84 units on.
#include "strata/kernels/head_wide.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

struct Q81Block { half2 ds; int8_t qs[32]; };   // as in native_mmvq.cu: the scale, the sum, 32 activations
static_assert(sizeof(Q81Block) == 36);

constexpr int kRowBytes = 1680;       // 8 superblocks of 210 bytes: a multiple of 16
constexpr int kTileRows = 16;
constexpr int kSegs = 14;             // 16-byte loads that cover one superblock of a row (it starts 2 c bytes behind a multiple of 16)
constexpr int kStageThreads = kTileRows * kSegs;   // 224
constexpr int kRowStride = 240;       // a staged row in shared memory: 60 words, so the 8 x 4 reads of a warp hit 32 banks
constexpr int kSlotBytes = 4096;      // one ring buffer; between two tiles the free one holds the 8 x 8 x 16 floats of a reduction pass
constexpr int kSlots = 3;
constexpr int kXStride = 2064;        // a token's 2048 activations: 516 words, 32 banks again
constexpr uint32_t kMagic = 0x4B400000u;           // 1.5 * 2^23, and the integer the tensor core starts from
constexpr float kC = 12582912.0f;

// shared memory of a block for `cols` tokens
constexpr int smem_bytes(int cols) { return cols * kXStride + 64 * cols * 2 + kSlots * kSlotBytes + 128 * 8 + 16 * 4; }

__device__ __forceinline__ void mma_dot(uint32_t (&d)[2], uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n" : "=r"(d[0]), "=r"(d[1]) : "r"(a), "r"(b), "r"(c));
#else
    d[0] = d[1] = a ^ b ^ c;
#endif
}
// the thread's number, read again: what is computed from it is not kept in registers through the main loop
__device__ __forceinline__ int fresh_tid() { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
__device__ __forceinline__ float bits(uint32_t u) { return __uint_as_float(u); }
__device__ __forceinline__ float half_at(const uint8_t* p) { return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p))); }
__device__ __forceinline__ float sbyte_at(const uint8_t* p) {   // a signed byte as a float, without a conversion
    return __int_as_float((int) kMagic + (int) *reinterpret_cast<const int8_t*>(p)) - kC;
}

// NT token tiles of 8 a warp and block (used with 1: 51 to 53 registers, no spill), PICK: only the best row per token, else the logits.
// Block (x, y): tiles x, x + gridDim.x, ... for the tokens 8 NT y .. + 8 NT - 1.  Warp = (rows 0..7 or 8..15 of the tile, kw): kw is the reference's
// lane / 4.
template <int NT, bool PICK>
__launch_bounds__(512)
__global__ void head_wide_kernel(const uint8_t* __restrict__ w, const Q81Block* x_, float* y_, unsigned long long* keys_, int n_out, int T, int early) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NC = NT * 8, THREADS = 512;
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const sx = sm;                                        // [NC][kXStride]
    uint8_t* const sw = sx + NC * kXStride;                        // [kSlots][kSlotBytes]
    half* const xd = reinterpret_cast<half*>(sw + kSlots * kSlotBytes);   // [64][NC]
    float* const best_v = reinterpret_cast<float*>(xd + 64 * NC);  // [128], PICK: thread t's best value so far, and its row
    int* const best_i = reinterpret_cast<int*>(best_v + 128);
    int* const bad = best_i + 128;                                 // [16]: a token's row held a NaN or an infinity

    const int tid = threadIdx.x;
    // weights of step s of a tile into ring buffer `slot`; the order of the superblocks is 0 4 1 5 2 6 3 7
    auto issue = [&](int tile, int s, int slot) {
        const int tid = fresh_tid();
        if (tid < kStageThreads && tile < n_out / kTileRows) {
            const int row = tid / kSegs, seg = tid - row * kSegs, c = (s >> 1) | ((s & 1) << 2);
            const uint8_t* src = w + (size_t) (tile * kTileRows + row) * kRowBytes + (size_t) (c * 208 + seg * 16);
            const unsigned dst = (unsigned) __cvta_generic_to_shared(sw + slot * kSlotBytes + row * kRowStride + seg * 16);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int tile = blockIdx.x;
    issue(tile, 0, 0);   // weights do not change: they may come before the wait
    issue(tile, 1, 1);
    issue(tile, 2, 2);
    pdl_wait();
    if (early) { __threadfence(); pdl_trigger(); }
    {
        const Q81Block* STRATA_PDL_RESTRICT x = x_;
        const int t_first = (int) blockIdx.y * NC;
#pragma unroll
        for (int i = tid; i < NC * 64; i += THREADS) {
            const int t = i >> 6, b = i & 63;
            uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = lo;
            uint32_t ds = 0u;
            if (t_first + t < T) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(x + (size_t) (t_first + t) * 64 + b);
                ds = p[0];
                lo = make_uint4(p[1], p[2], p[3], p[4]);
                hi = make_uint4(p[5], p[6], p[7], p[8]);
            }
            reinterpret_cast<uint4*>(sx + t * kXStride + b * 32)[0] = lo;
            reinterpret_cast<uint4*>(sx + t * kXStride + b * 32)[1] = hi;
            xd[b * NC + t] = __ushort_as_half((unsigned short) (ds & 0xffffu));
        }
        if (PICK) {
            if (tid < 128) { best_v[tid] = __int_as_float(0xff800000); best_i[tid] = n_out; }
            if (tid < 16) bad[tid] = 0;
        }
    }
    const int kw = (tid >> 5) & 7, g = (tid >> 2) & 7, tig = tid & 3;
    // where a lane's bytes lie: its weights in a staged superblock (row, 4 of 16 codes), its activations in a pair of blocks.  The reference's coordinates of
    // lanes 4 kw .. 4 kw + 3: n = kw / 4, sub = kw / 2 % 2, half = kw % 2
    const int row_at = ((tid >> 8) * 8 + g) * kRowStride;
    const int x_at = g * kXStride + (4 * (kw >> 2) + ((kw >> 1) & 1)) * 32 + 16 * (kw & 1) + 4 * tig;
    const int d_at = (4 * (kw >> 2) + ((kw >> 1) & 1)) * NC + 2 * tig;
    int slot = 0;
    for (; tile < n_out / kTileRows; tile += (int) gridDim.x) {
        // (a partial sum starts as fma(d, s, +0), which is never -0: so 0 + first is first, bit for bit, and the sum over v may start at 0)
        float acc[4][NT][2];
#pragma unroll
        for (int i = 0; i < 8 * NT; ++i) acc[i >> (NT == 2 ? 2 : 1)][(i >> 1) & (NT - 1)][i & 1] = 0.0f;
#pragma unroll 1
        for (int v = 0; v < 4; ++v) {
        float tmp[4][NT][2];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int s = 2 * v + it, c = v + 4 * it;
            asm volatile("cp.async.wait_group 2;" ::: "memory");   // the oldest of the three buffers in flight is complete
            __syncthreads();
            {
                uint32_t a0, a1;
                float sc0, sc1, d;
                {
                    const uint8_t* const p = sw + slot * kSlotBytes + row_at + 2 * c;   // this lane's row, superblock c
                    auto word = [&](const uint8_t* q) -> uint32_t {   // 4 bytes; the superblock starts on a multiple of 4 only where v is even
                        const uint32_t* a = reinterpret_cast<const uint32_t*>(q - 2 * (v & 1));
                        return __funnelshift_r(a[0], a[1], 16 * (v & 1));
                    };
                    const uint32_t ql = word(p + 16 * kw + 4 * tig), qh = word(p + 128 + 32 * (kw >> 2) + 16 * (kw & 1) + 4 * tig) >> (kw & 2);
                    a0 = (((ql & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;          // 6 bits minus 32
                    a1 = ((((ql >> 4) & 0x0f0f0f0fu) | (qh & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
                    const uint8_t* const q = p + 192 + 8 * (kw >> 2) + (kw & 3);
                    sc0 = sbyte_at(q);
                    sc1 = sbyte_at(q + 4);
                    d = half_at(p + 208);
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const half2* const xs = reinterpret_cast<const half2*>(xd + c * 8 * NC + d_at + nt * 8);
                    const float2 e0 = __half22float2(xs[0]), e1 = __half22float2(xs[NC]);   // blocks b and b + 2 of the tokens 2 tig, 2 tig + 1
                    const float P00 = e0.x * sc0, P01 = e0.y * sc0, P10 = e1.x * sc1, P11 = e1.y * sc1, N0 = -kC * P00, N1 = -kC * P01;
                    const uint32_t* const xw = reinterpret_cast<const uint32_t*>(sx + c * 256 + x_at + nt * 8 * kXStride);
                    const uint32_t x0 = xw[0], x1 = xw[16];   // the two blocks of the pair are 64 bytes apart
#pragma unroll
                    for (int w4 = 0; w4 < 4; ++w4) {   // only four of the sixteen products a sum: the other lanes of the quad send zeros
                        uint32_t m[2];
                        mma_dot(m, a0, tig == w4 ? x0 : 0u, kMagic);
                        float u0 = __fmaf_rn(bits(m[0]), P00, N0), u1 = __fmaf_rn(bits(m[1]), P01, N1);
                        mma_dot(m, a1, tig == w4 ? x1 : 0u, kMagic);
                        u0 = __fmaf_rn(bits(m[0]) - kC, P10, u0);
                        u1 = __fmaf_rn(bits(m[1]) - kC, P11, u1);
                        if (it == 0) {
                            tmp[w4][nt][0] = __fmaf_rn(d, u0, 0.0f);
                            tmp[w4][nt][1] = __fmaf_rn(d, u1, 0.0f);
                        } else {
                            acc[w4][nt][0] = __fadd_rn(acc[w4][nt][0], __fmaf_rn(d, u0, tmp[w4][nt][0]));
                            acc[w4][nt][1] = __fadd_rn(acc[w4][nt][1], __fmaf_rn(d, u1, tmp[w4][nt][1]));
                        }
                    }
                }
            }
            __syncthreads();   // nobody reads this buffer any more
            if (it == 1 && v == 3) {
                // the lanes' butterfly: 16, 8, 4 join the eight kw, 2 and 1 the four w4.  One w4 of 8 rows per pass, through the free buffer
                float* const red = reinterpret_cast<float*>(sw + slot * kSlotBytes);   // [kw][16 tokens][8 rows]
                const int tid = fresh_tid(), kw = (tid >> 5) & 7, g = (tid >> 2) & 7, tig = tid & 3;
#pragma unroll 1
                for (int hr = 0; hr < 2; ++hr) {
                    float r0 = 0.0f, r1 = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int w4 = (k >> 1) | ((k & 1) << 1);   // 0 2 1 3
                        if ((tid >> 8) == hr) {
#pragma unroll
                            for (int nt = 0; nt < NT; ++nt) {
                                red[(kw * 16 + nt * 8 + 2 * tig) * 8 + g] = acc[w4][nt][0];
                                red[(kw * 16 + nt * 8 + 2 * tig + 1) * 8 + g] = acc[w4][nt][1];
                            }
                        }
                        __syncthreads();
                        if (tid < NC * 8) {
                            const float* q = red + tid;
                            const float v = ((q[0] + q[4 * 128]) + (q[2 * 128] + q[6 * 128])) + ((q[128] + q[5 * 128]) + (q[3 * 128] + q[7 * 128]));
                            if (k == 0) r0 = v;
                            else if (k == 1) r0 = r0 + v;
                            else if (k == 2) r1 = v;
                            else r1 = r1 + v;
                        }
                        __syncthreads();
                    }
                    const int t = (int) blockIdx.y * NC + (tid >> 3);
                    if (tid < NC * 8 && t < T) {
                        const float v = r0 + r1;
                        const int row = tile * kTileRows + hr * 8 + (tid & 7);
                        if (PICK) {   // the lowest row among the largest values; NaN and -inf never win, as in the sampler
                            if (v > best_v[tid]) { best_v[tid] = v; best_i[tid] = row; }
                            if ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) bad[tid >> 3] = 1;
                        } else {
                            float* STRATA_PDL_RESTRICT y = y_;
                            y[(size_t) t * n_out + row] = v;
                        }
                    }
                }
                __syncthreads();
            }
            // three steps ahead, into the buffer just emptied
            issue(s < 5 ? tile : tile + (int) gridDim.x, (s + 3) & 7, slot);
            slot = slot == kSlots - 1 ? 0 : slot + 1;
        }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (PICK) {
        __syncthreads();
        // rows of a thread ascend, so ties inside a thread kept the lowest; here and in the merge a tie goes to the lower row
        const int t = (int) blockIdx.y * NC + tid;
        if (tid < NC && t < T) {
            unsigned long long best = 0ull;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float v = best_v[tid * 8 + r] + 0.0f;   // (-0 and +0 are equal: one pattern for both)
                const int i = best_i[tid * 8 + r];
                if (i < n_out) {
                    const uint32_t u = __float_as_uint(v), o = (u >> 31) ? ~u : (u | 0x80000000u);
                    const unsigned long long k = ((unsigned long long) o << 32) | (uint32_t) (0x7fffffff - i);
                    if (k > best) best = k;
                }
            }
            keys_[((size_t) t * gridDim.x + blockIdx.x) * 2] = best;
            keys_[((size_t) t * gridDim.x + blockIdx.x) * 2 + 1] = (unsigned long long) bad[tid];
        }
    }
    if (!early) { __threadfence(); __syncthreads(); pdl_trigger(); }
#else
    (void) w; (void) x_; (void) y_; (void) keys_; (void) n_out; (void) T; (void) early;
#endif
}
// ---------------------------------------------------------------- mode 2
__host__ __device__ constexpr int lab_row_tiles(int nt) { return nt == 4 ? 4 : nt == 3 ? 5 : 8; }    // tiles of 8 rows a block: 32, 40 or 64 rows
__host__ __device__ constexpr int lab_slots(int nt) { return nt == 3 || nt == 1 ? 3 : 2; }           // superblocks of weights on their way
__host__ __device__ constexpr int lab_threads(int nt) { return nt * lab_row_tiles(nt) * 32; }        // one warp for 8 rows x 8 tokens
__host__ __device__ constexpr int lab_smem(int nt) { return nt * (16384 + 2048) + lab_row_tiles(nt) * (2048 + 512 + lab_slots(nt) * 8 * kRowStride); }
static_assert(lab_smem(4) <= 99 * 1024 && lab_smem(3) <= 99 * 1024 && lab_smem(2) <= 99 * 1024 && lab_smem(1) <= 99 * 1024);

__device__ __forceinline__ uint32_t part(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
__device__ __forceinline__ float part(const float4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
__device__ __forceinline__ unsigned long long pick_key(float v, int row, int n_out) {   // larger value first, then the lower row; 0: nothing found
    if (row >= n_out) return 0ull;
    const uint32_t u = __float_as_uint(v + 0.0f), o = (u >> 31) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (uint32_t) (0x7fffffff - row);
}

// NT tiles of 8 tokens.  Block x takes the row tiles x, x + gridDim.x, ...; warp = row tile * NT + token tile.
template <int NT, bool PICK>
__launch_bounds__(lab_threads(NT))
__global__ void head_lab_kernel(const uint8_t* __restrict__ w, const Q81Block* x_, float* y_, unsigned long long* keys_, int n_out, int T, int early) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NC = NT * 8, RT = lab_row_tiles(NT), ROWS = RT * 8, SLOTS = lab_slots(NT), THREADS = lab_threads(NT);
    // q = 0..3 numbers four groups of 16 weights in a row; j the group among them.  A lane finds the four words of its place in the 8 x 8 x 16 product side by
    // side, for the weights as for the activations: one 16-byte load feeds four products.
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* const sx = sm;                    // [token tile][superblock][q][token][word of 4][j] 4 activations
    uint8_t* const sd = sx + NT * 16384;       // [superblock][q][token pair][block of the pair][token of the pair] activation scales
    uint8_t* const sa = sd + NT * 2048;        // [row tile][q][row][word of 4][j] 4 weights of the present superblock
    uint8_t* const ss = sa + RT * 2048;        // [row tile][q][row][j] their scales, d * sc
    uint8_t* const sr = ss + RT * 512;         // [slot][row][kRowStride] the weights as they come from memory

    // step s of a tile is superblock (s with its three bits reversed): 0 4 2 6 1 5 3 7
    auto issue = [&](int tile, int s, int slot) {
        const int row0 = tile * ROWS, c = ((s & 1) << 2) | (s & 2) | (s >> 2);
        if (row0 < n_out) {
            for (int i = fresh_tid(); i < ROWS * kSegs; i += THREADS) {
                const int row = i / kSegs, seg = i - row * kSegs;
                if (row0 + row >= n_out) continue;
                const uint8_t* src = w + (size_t) (row0 + row) * kRowBytes + (size_t) (c * 208 + seg * 16);
                const unsigned dst = (unsigned) __cvta_generic_to_shared(sr + (slot * ROWS + row) * kRowStride + seg * 16);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int tile = blockIdx.x;
#pragma unroll
    for (int i = 0; i < SLOTS; ++i) issue(tile, i, i);   // weights do not change: they may come before the wait
    pdl_wait();
    if (early) { __threadfence(); pdl_trigger(); }
    {
        const Q81Block* STRATA_PDL_RESTRICT x = x_;
        for (int i = threadIdx.x; i < NC * 64; i += THREADS) {   // one block of 32 activations
            const int t = i >> 6, b = i & 63, c = b >> 3, q = (b >> 1) & 3, odd = b & 1;
            uint32_t v[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (t < T) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(x + (size_t) t * 64 + b);
#pragma unroll
                for (int k = 0; k < 9; ++k) v[k] = p[k];
            }
            uint8_t* const to = sx + (t >> 3) * 16384 + c * 2048 + q * 512 + (t & 7) * 64 + odd * 8;
#pragma unroll
            for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(to + k * 16) = make_uint2(v[1 + k], v[5 + k]);
            reinterpret_cast<float*>(sd + ((c * 4 + q) * NT * 4 + (t >> 1)) * 16)[odd * 2 + (t & 1)] = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xffffu)));
        }
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint8_t* const my_a = sa + (warp / NT) * 2048 + lane * 16;
    const uint8_t* const my_x = sx + (warp % NT) * 16384 + lane * 16;
    const uint8_t* const my_s = ss + (warp / NT) * 512 + (lane >> 2) * 16;
    const uint8_t* const my_d = sd + ((warp % NT) * 4 + (lane & 3)) * 16;
    float best_v[2] = {__int_as_float(0xff800000), __int_as_float(0xff800000)};
    int best_i[2] = {n_out, n_out};
    uint32_t bad = 0u;   // bit k: the row of this lane's token k held a NaN or an infinity
    int slot = 0;
    for (; tile * ROWS < n_out; tile += (int) gridDim.x) {
        // sum[l][k]: the reference's lanes 8 v + l for this lane's row and its tokens k.  Lane sums start at +0 and never become -0, so 0 + first is first.
        float sum[8][2];
#pragma unroll
        for (int i = 0; i < 16; ++i) sum[i >> 1][i & 1] = 0.0f;
#pragma unroll 1
        for (int hv = 0; hv < 2; ++hv) {   // (v = 0 plus v = 2), then (v = 1 plus v = 3): the butterfly's steps 16 and 8
            float pair[8][2];
#pragma unroll
            for (int vi = 0; vi < 2; ++vi) {
                float cur[8][2];
#pragma unroll
                for (int i = 0; i < 16; ++i) cur[i >> 1][i & 1] = 0.0f;
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int s = 4 * hv + 2 * vi + it, c = hv + 2 * vi + 4 * it;
                    if (SLOTS == 3) asm volatile("cp.async.wait_group 2;" ::: "memory");   // the oldest of the buffers on their way is complete
                    else asm volatile("cp.async.wait_group 1;" ::: "memory");
                    __syncthreads();   // everybody's loads are there, and nobody reads the last superblock's weights any more
                    {
                        const int tid = fresh_tid();
                        const uint8_t* const st = sr + slot * ROWS * kRowStride + 2 * (c - hv);
                        auto word = [&](const uint8_t* p) -> uint32_t {   // the superblock starts 2 c bytes behind a multiple of 16
                            const uint32_t* a = reinterpret_cast<const uint32_t*>(p);
                            return __funnelshift_r(a[0], a[1], 16 * hv);
                        };
                        for (int i = tid; i < ROWS * 8; i += THREADS) {   // 32 weights: a row, half a superblock, one word of each group
                            const int r = i >> 3, h = (i >> 2) & 1, k = i & 3;
                            const uint8_t* const p = st + r * kRowStride + 4 * k;
                            const uint32_t h0 = word(p + 128 + 32 * h), h1 = word(p + 144 + 32 * h);
                            uint32_t lo[4], hi[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t ql = word(p + 64 * h + 16 * j), qh = ((j & 1) ? h1 : h0) >> (j & 2);
                                lo[j] = (((ql & 0x0f0f0f0fu) | ((qh << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;   // 6 bits minus 32
                                hi[j] = ((((ql >> 4) & 0x0f0f0f0fu) | (qh & 0x30303030u)) + 0x60606060u) ^ 0x80808080u;
                            }
                            uint8_t* const to = sa + (r >> 3) * 2048 + h * 1024 + (r & 7) * 64 + k * 16;
                            *reinterpret_cast<uint4*>(to) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                            *reinterpret_cast<uint4*>(to + 512) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                        }
                        for (int i = THREADS - 1 - tid; i < ROWS * 4; i += THREADS) {   // four scales; from the other end, where threads are free
                            const int r = i >> 2, q = i & 3;
                            const uint8_t* const p = st + r * kRowStride;
                            const int b4 = (int) word(p + 192 + 4 * q);
                            const float d = half_at(p + 2 * hv + 208);
                            auto times = [&](int sc) { return d * (__int_as_float((int) kMagic + sc) - kC); };
                            *reinterpret_cast<float4*>(ss + (r >> 3) * 512 + q * 128 + (r & 7) * 16) =
                                make_float4(times((b4 << 24) >> 24), times((b4 << 16) >> 24), times((b4 << 8) >> 24), times(b4 >> 24));
                        }
                    }
                    __syncthreads();
                    issue(s + SLOTS < 8 ? tile : tile + (int) gridDim.x, (s + SLOTS) & 7, slot);   // into the buffer just emptied
                    slot = slot == SLOTS - 1 ? 0 : slot + 1;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {   // q = 0, 1: l = 0..3, first and second term; q = 2, 3: l = 4..7
                        const uint4 a = *reinterpret_cast<const uint4*>(my_a + q * 512), b = *reinterpret_cast<const uint4*>(my_x + c * 2048 + q * 512);
                        const float4 sc = *reinterpret_cast<const float4*>(my_s + q * 128), ds = *reinterpret_cast<const float4*>(my_d + (c * 4 + q) * NT * 64);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint32_t m[2];
                            mma_dot(m, part(a, j), part(b, j), kMagic);
                            float* const u = cur[(q >> 1) * 4 + j];
                            u[0] = __fmaf_rn(__fmul_rn(part(sc, j), j < 2 ? ds.x : ds.z), __fadd_rn(bits(m[0]), -kC), u[0]);
                            u[1] = __fmaf_rn(__fmul_rn(part(sc, j), j < 2 ? ds.y : ds.w), __fadd_rn(bits(m[1]), -kC), u[1]);
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) pair[i >> 1][i & 1] = vi == 0 ? cur[i >> 1][i & 1] : __fadd_rn(pair[i >> 1][i & 1], cur[i >> 1][i & 1]);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) sum[i >> 1][i & 1] = __fadd_rn(sum[i >> 1][i & 1], pair[i >> 1][i & 1]);
        }
        const int tid = fresh_tid(), row = tile * ROWS + (tid >> 5) / NT * 8 + ((tid >> 2) & 7);
        if (row < n_out) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {   // the butterfly's steps 4, 2, 1
                float f[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) f[j] = __fadd_rn(sum[j][k], sum[4 + j][k]);
                const float v = __fadd_rn(__fadd_rn(f[0], f[2]), __fadd_rn(f[1], f[3]));
                if (PICK) {   // rows ascend, so a tie keeps the lowest; NaN and -inf never win, as in the sampler
                    if (v > best_v[k]) { best_v[k] = v; best_i[k] = row; }
                    if ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) bad |= 1u << k;
                } else {
                    const int t = (tid >> 5) % NT * 8 + 2 * (tid & 3) + k;
                    float* STRATA_PDL_RESTRICT y = y_;
                    if (t < T) y[(size_t) t * n_out + row] = v;
                }
            }
        }
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    if (PICK) {
        __syncthreads();
        unsigned long long* const sk = reinterpret_cast<unsigned long long*>(sa);   // [token][row tile], and the flags behind them
        uint32_t* const sb = reinterpret_cast<uint32_t*>(sk + NC * RT);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            unsigned long long key = pick_key(best_v[k], best_i[k], n_out);
            uint32_t f = (bad >> k) & 1u;
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {   // the 8 rows of a tile
                const unsigned long long other = __shfl_xor_sync(0xffffffffu, key, o);
                if (other > key) key = other;
                f |= __shfl_xor_sync(0xffffffffu, f, o);
            }
            if (lane < 4) {
                const int at = ((warp % NT) * 8 + 2 * lane + k) * RT + warp / NT;
                sk[at] = key;
                sb[at] = f;
            }
        }
        __syncthreads();
        const int t = threadIdx.x;
        if (t < NC && t < T) {
            unsigned long long key = 0ull;
            uint32_t f = 0u;
#pragma unroll 1
            for (int r = 0; r < RT; ++r) {
                if (sk[t * RT + r] > key) key = sk[t * RT + r];
                f |= sb[t * RT + r];
            }
            keys_[((size_t) t * gridDim.x + blockIdx.x) * 2] = key;
            keys_[((size_t) t * gridDim.x + blockIdx.x) * 2 + 1] = (unsigned long long) f;
        }
    }
    if (!early) { __threadfence(); __syncthreads(); pdl_trigger(); }
#else
    (void) w; (void) x_; (void) y_; (void) keys_; (void) n_out; (void) T; (void) early;
#endif
}

// the blocks' picks of each token -> the token, and the non-finite flag of its row
__global__ void __launch_bounds__(128) head_pick_kernel(const unsigned long long* keys_, int blocks, int32_t* out_, uint32_t* flags_, int flag_stride) {
    pdl_wait();
    const unsigned long long* STRATA_PDL_RESTRICT keys = keys_ + (size_t) blockIdx.x * 2 * blocks;
    __shared__ unsigned long long sk[4], sb[4];
    unsigned long long best = 0ull, bad = 0ull;
    for (int i = threadIdx.x; i < blocks; i += 128) {
        const unsigned long long k = keys[2 * i];
        if (k > best) best = k;
        bad |= keys[2 * i + 1];
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long k = __shfl_xor_sync(0xffffffffu, best, o);
        if (k > best) best = k;
        bad |= __shfl_xor_sync(0xffffffffu, bad, o);
    }
    if (lane == 0) { sk[warp] = best; sb[warp] = bad; }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 1; i < 4; ++i) { if (sk[i] > best) best = sk[i]; bad |= sb[i]; }
        out_[blockIdx.x] = best == 0ull ? 0 : (int32_t) (0x7fffffff - (int) (uint32_t) best);
    }
    if (flags_ != nullptr && (int) threadIdx.x < flag_stride)
        flags_[(size_t) blockIdx.x * flag_stride + threadIdx.x] = threadIdx.x == 0 && (bad | sb[0] | sb[1] | sb[2] | sb[3]) != 0ull ? 1u : 0u;
}

int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }

struct Dev { int sms = 0; bool ok = false, lab = false; };   // ok: mode 1 runs here, lab: mode 2
template <int NT, bool PICK>
bool prepare(const Dev& d) {   // the shared memory of a block, and as much of a unit's memory as shared memory as the card allows
    cudaFuncAttributes fa{};
    const auto f = head_wide_kernel<NT, PICK>;
    const bool ok = d.ok && cudaFuncGetAttributes(&fa, f) == cudaSuccess && fa.binaryVersion >= 80 &&
                    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(NT * 8)) == cudaSuccess;
    if (ok) (void) cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    return ok;
}
template <int NT, bool PICK>
bool prepare_lab() {
    cudaFuncAttributes fa{};
    const auto f = head_lab_kernel<NT, PICK>;
    const bool ok = cudaFuncGetAttributes(&fa, f) == cudaSuccess && fa.binaryVersion >= 80 && fa.maxThreadsPerBlock >= lab_threads(NT) &&
                    cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, lab_smem(NT)) == cudaSuccess;
    if (ok) (void) cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    return ok;
}
constexpr int kLabUnits = 84;   // mode 2 stays off on smaller cards (one block of 512 threads with more than 64 registers a unit)
const Dev& device() {
    static Dev devs[64];
    static std::atomic<int> state[64];
    static Dev none;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return none; }
    if (state[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;   // first use may fall into a graph capture
        const bool swapped = cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess;
        Dev d;
        int major = 0;
        d.ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
               cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && d.sms > 0;
        d.lab = d.ok && d.sms >= kLabUnits && prepare_lab<1, false>() && prepare_lab<2, false>() && prepare_lab<3, false>() && prepare_lab<4, false>() &&
                prepare_lab<1, true>() && prepare_lab<2, true>() && prepare_lab<3, true>() && prepare_lab<4, true>();
        d.ok = d.ok && prepare<1, false>(d) && prepare<1, true>(d);
        (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev);
        devs[dev] = d;
        state[dev].store(1, std::memory_order_release);
    }
    return devs[dev];
}
}  // namespace

int head_wide_mode() {
    static const int m = env_int("STRATA_HEAD_WIDE", 0);
    return m;
}

bool head_wide_wanted(int weight_type, int n_in, int n_out, int T) {
    const int m = head_wide_mode();
    static const int from = std::max(2, env_int("STRATA_HEAD_WIDE_FROM", 9));   // mode 2 only; one token has these bits already
    return m > 0 && weight_type == 14 && n_in == 2048 && n_out > 0 && n_out % kTileRows == 0 && T <= 32 && T >= (m >= 2 ? from : 9);
}

template <int NT>
static void launch_lab(int blocks, cudaStream_t s, const uint8_t* w, const Q81Block* x, float* y, unsigned long long* keys, int n_out, int T, int early) {
    const dim3 grid((unsigned) blocks), block((unsigned) lab_threads(NT));
    if (y == nullptr) launch_pdl(head_lab_kernel<NT, true>, grid, block, (size_t) lab_smem(NT), s, w, x, y, keys, n_out, T, early);
    else launch_pdl(head_lab_kernel<NT, false>, grid, block, (size_t) lab_smem(NT), s, w, x, y, keys, n_out, T, early);
}

bool head_wide_lab(const void* weights, const void* x_q8_1, int T, int n_out, float* logits, void* scratch, int32_t* out_tokens, uint32_t* nonfinite,
                   int nonfinite_stride, void* stream) {
    if (weights == nullptr || x_q8_1 == nullptr || T < 1 || T > 32 || n_out <= 0 || n_out % kTileRows != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0 || (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u) != 0) return false;
    const bool pick = logits == nullptr;
    if (pick && (scratch == nullptr || out_tokens == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 7u) != 0)) return false;
    const Dev& d = device();
    if (!d.lab) return false;
    static const int early = env_int("STRATA_SPARSE_PDL_EARLY", 0) != 0;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* keys = static_cast<unsigned long long*>(scratch);
    const int nt = (T + 7) / 8, rows = lab_row_tiles(nt) * 8, blocks = std::min((n_out + rows - 1) / rows, std::min(d.sms, 1024));   // one block a unit
    if (nt == 1) launch_lab<1>(blocks, s, w, x, logits, keys, n_out, T, early);
    else if (nt == 2) launch_lab<2>(blocks, s, w, x, logits, keys, n_out, T, early);
    else if (nt == 3) launch_lab<3>(blocks, s, w, x, logits, keys, n_out, T, early);
    else launch_lab<4>(blocks, s, w, x, logits, keys, n_out, T, early);
    if (pick) launch_pdl(head_pick_kernel, dim3((unsigned) T), dim3(128), 0, s, keys, blocks, out_tokens, nonfinite, nonfinite_stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("head_wide_lab launch: ") + cudaGetErrorString(e));
    return true;
}

bool head_wide(const void* weights, const void* x_q8_1, int T, int n_out, float* logits, void* scratch, int32_t* out_tokens, uint32_t* nonfinite,
               int nonfinite_stride, void* stream) {
    if (head_wide_mode() >= 2) return head_wide_lab(weights, x_q8_1, T, n_out, logits, scratch, out_tokens, nonfinite, nonfinite_stride, stream);
    if (weights == nullptr || x_q8_1 == nullptr || T < 1 || T > 32 || n_out <= 0 || n_out % kTileRows != 0 ||
        (reinterpret_cast<std::uintptr_t>(weights) & 15u) != 0 || (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u) != 0) return false;
    const bool pick = logits == nullptr;
    if (pick && (scratch == nullptr || out_tokens == nullptr || (reinterpret_cast<std::uintptr_t>(scratch) & 7u) != 0)) return false;
    const Dev& d = device();
    if (!d.ok) return false;
    static const int early = env_int("STRATA_SPARSE_PDL_EARLY", 0) != 0;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* keys = static_cast<unsigned long long*>(scratch);
    // as many blocks as run at once, two a shader unit, shared by the groups of 8 tokens
    const int groups = (T + 7) / 8, blocks = std::max(1, std::min(n_out / kTileRows, d.sms * 2 / groups));
    const dim3 grid((unsigned) blocks, (unsigned) groups);
    if (pick) launch_pdl(head_wide_kernel<1, true>, grid, dim3(512), (size_t) smem_bytes(8), s, w, x, logits, keys, n_out, T, early);
    else launch_pdl(head_wide_kernel<1, false>, grid, dim3(512), (size_t) smem_bytes(8), s, w, x, logits, keys, n_out, T, early);
    if (pick) launch_pdl(head_pick_kernel, dim3((unsigned) T), dim3(128), 0, s, keys, blocks, out_tokens, nonfinite, nonfinite_stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("head_wide launch: ") + cudaGetErrorString(e));
    return true;
}

std::size_t head_wide_scratch_bytes(int T) { return (std::size_t) T * 2 * 1024 * sizeof(unsigned long long); }

}  // namespace strata::kernels
