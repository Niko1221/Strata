// src/kernels/cuda/qsa_index.cu - the indexer's part of a sparse attention layer, from the layer's input to the block scores' inputs, in one launch.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_QSA_INDEX_FUSE=1 (opt-in, called by verify.cpp).  Compiled with --use_fast_math like native_bf16.cu, native_rope.cu and native_qsa_indexer.cu, whose
// expressions it repeats in their order.  It replaces five launches in a row: the key product, the copy of the tail, the append (one block, one token after
// the other), the query product, and the queries' norm + rope.
//
// Grid: 160 blocks of 4 matrix rows (128 key rows, then 4 query heads of 128), one column of blocks per 4 tokens.  Each row's dot product is
// bf16_f32_mmvf_kernel's: 256 partial sums, thread t the pairs t, t + 256, ..., then the xor butterflies over the lanes and over the 8 warps (several at once
// through s26ts::tsum, the same additions).  Then blocks count themselves, and who is last goes on; nobody waits:
//   - the last of the 32 blocks of a query head and a column normalizes and rotates that head's 4 queries (norm_rope_kernel);
//   - the last of all key blocks copies the tail and appends all tokens (append_body).  The serial append handles a token at a time; its result depends only on
//     the 4 raw keys of each block completed in this step, so two keys are made at a time.  What a later token would overwrite is written once, by the last.
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_index.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int D = 128, R = 4, ROT = 64, HEADS = 4, NIN = 2048;   // as native_qsa_indexer.cu: key width, cells a block, rotated dimensions
constexpr int RPB = 4;                                           // matrix rows a block
constexpr int GROUP = D / RPB;                                   // blocks a group of 128 rows: 32

struct Args {
    const float* x; const uint16_t *w_key, *w_query; const float *gamma_key, *gamma_query;
    float *raw, *query, *tail, *tail_snap, *dead, *pooled; int32_t* block_pos;
    const int32_t *steps, *positions, *mtab; uint32_t* ctr;
    int n_tok, max_cells, n_cols, n_rot, early;
    float epsilon, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
};

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

struct KeyMem {
    float tail[R - 1][D];      // the raw keys before this step's
    __half raw[32][D];         // this step's, as SET_ROWS stores them
    float values[2][D];
};
template <int NT> union Mem {
    float part[RPB * NT][8];
    float q[NT][D];
    KeyMem k;
};

// norm_rope_kernel<false> for the 4 queries of one head, two at a time
template <int NT>
__device__ __forceinline__ void finish_queries(const Args& a, Mem<NT>& sm, float (&sums)[2][8], int tok0, int nt, int head) {
    const int t = threadIdx.x, lane = t & 31, half = t >> 7, tid = t & 127;
    for (int i = t; i < NT * D; i += 256)
        sm.q[i / D][i % D] = i / D < nt ? __ldcg(a.query + (size_t) (tok0 + i / D) * HEADS * D + head * D + i % D) : 0.0f;   // written by other blocks
    __syncthreads();
    const int n_cols = a.n_cols, n_rot = a.n_rot, half_rot = n_rot / 2;
    for (int v0 = 0; v0 < nt; v0 += 2) {
        const int v = v0 + half;
        const bool on = v < nt;
        const float x_tid = on ? sm.q[v < NT ? v : 0][tid] : 0.0f;
        const float x_hi = on && tid < half_rot ? sm.q[v < NT ? v : 0][tid + half_rot] : 0.0f;
        float partial = 0.0f;
        partial += x_tid * x_tid;
        partial = warp_sum(partial);
        if (lane == 0) sums[half][tid >> 5] = partial;
        __syncthreads();
        partial = lane < 4 ? sums[half][lane] : 0.0f;   // (the other half of the old kernel's 256 threads held zeros)
        partial = warp_sum(partial);
        const float mean = partial / n_cols;
        const float scale = rsqrtf(mean + a.epsilon);
        if (on) {
            const int row = (tok0 + v) * HEADS + head;
            float* out_row = a.query + (size_t) row * D;
            const float* gamma = a.gamma_query;
            if (tid >= n_rot && tid < n_cols) {
                out_row[tid] = (scale * x_tid) * gamma[tid];
            } else if (tid < half_rot) {
                const int pair = tid;
                float p = (scale * x_tid) * gamma[pair];
                float q = (scale * x_hi) * gamma[pair + half_rot];
                asm volatile("mov.f32 %0, %1;" : "=f"(p) : "f"(p));
                asm volatile("mov.f32 %0, %1;" : "=f"(q) : "f"(q));
                float c, s;
                const float theta_extrap = mrope_pos(a.mtab, a.positions[row], pair) * powf(a.theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.mscale, pair, c, s);
                float bs = q * s;
                float bc = q * c;
                asm volatile("mov.f32 %0, %1;" : "=f"(bs) : "f"(bs));
                asm volatile("mov.f32 %0, %1;" : "=f"(bc) : "f"(bc));
                out_row[pair] = fmaf(p, c, -bs);
                out_row[pair + half_rot] = fmaf(p, s, bc);
            }
        }
        __syncthreads();
    }
}

// append_body for all tokens of the step, and before it the copy of the tail for a commit that keeps fewer
template <int NT>
__device__ __forceinline__ void finish_keys(const Args& a, Mem<NT>& sm, float (&sums)[2][8]) {
    const int t = threadIdx.x, lane = t & 31, half = t >> 7, d = t & 127;
    KeyMem& k = sm.k;
    for (int i = t; i < (R - 1) * D; i += 256) {
        const float v = a.tail[i];
        a.tail_snap[i] = v;
        k.tail[i / D][i % D] = v;
    }
    for (int i = t; i < a.n_tok * D; i += 256) k.raw[i / D][i % D] = __float2half_rn(__ldcg(a.raw + i));   // written by other blocks
    const int p0 = a.steps[kStepPos];
    __syncthreads();
    // tokens inside the capacity; the first that completes a block; the blocks completed.  Cell 0 makes the spare key too: one more unit, the last
    const int room = p0 >= 0 && p0 < a.max_cells ? a.max_cells - p0 : 0, nv = a.n_tok < room ? a.n_tok : room;
    const int first = R - 1 - (p0 & (R - 1)), nk = nv > first ? (nv - first + R - 1) / R : 0;
    const bool zero = p0 == 0 && nv > 0;
    const int units = nk + (zero ? 1 : 0);
    for (int u0 = 0; u0 < units; u0 += 2) {
        const int u = u0 + half;
        const bool on = u < units, spare = zero && u == nk;
        const int tok = spare ? 0 : first + R * u, pos = p0 + tok;
        float mean = 0.0f;
        if (on) {
            auto cell = [&](int j) {   // the block's j-th raw key: of this step, or from the tail
                const int at = spare ? 0 : tok - (R - 1) + j;
                return at >= 0 ? __half2float(k.raw[at][d]) : k.tail[j < R - 1 ? j : 0][d];
            };
            float sum = cell(0);
#pragma unroll
            for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, cell(j));
            mean = __fmaf_rn(0.25f, sum, 0.0f);
        }
        float square_sum = 0.0f;
        square_sum += mean * mean;
        square_sum = warp_sum(square_sum);
        if (lane == 0) sums[half][d >> 5] = square_sum;
        __syncthreads();
        square_sum = lane < 4 ? sums[half][lane] : 0.0f;
        square_sum = warp_sum(square_sum);
        const float scale = rsqrtf(square_sum / D + a.epsilon);
        const float* gamma = a.gamma_key;
        k.values[half][d] = scale * mean * gamma[d];
        __syncthreads();
        if (on) {
            const int b = pos / R;
            const int rope_pos = pos == 0 ? 0 : R * b;
            const float* values = k.values[half];
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                float c, s;
                const float theta_extrap = (pos == 0 ? 0 : mrope_pos(a.mtab, rope_pos, pair)) * powf(a.theta_scale, float(pair));
                rope_scaled_angle(theta_extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.mscale, pair, c, s);
                const float v = values[pair], z = values[pair + ROT / 2];
                y = d < ROT / 2 ? v * c - z * s : v * s + z * c;
            }
            if (spare) {   // the spare key stands behind the completed blocks
                a.dead[d] = y;
                a.pooled[(size_t) nk * D + d] = y;
            } else {
                a.pooled[(size_t) b * D + d] = y;
            }
        }
        __syncthreads();
    }
    if (nk > 0) {
        const int last = (p0 + first + R * (nk - 1)) / R;   // the last block completed
        if (!zero && t < D) a.pooled[(size_t) (last + 1) * D + t] = a.dead[t];
        if (t == 0) *a.block_pos = R * last;
    }
    for (int i = t; i < (R - 1) * D; i += 256) {   // slot i / D of the tail: the last token of the step that falls on it
        const int at = nv - 1 - ((p0 + nv - 1 - i / D) & (R - 1));
        if (nv > 0 && at >= 0) a.tail[i] = __half2float(k.raw[at][i % D]);
    }
}

template <int NT>
__global__ void __launch_bounds__(256) qsa_index_kernel(const Args a) {
    __shared__ __align__(16) Mem<NT> sm;
    __shared__ float sums[2][8];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int group = blockIdx.x / GROUP, row0 = (blockIdx.x % GROUP) * RPB, tok0 = blockIdx.y * NT;   // group 0: the keys, 1..4: the query heads
    const int nt = a.n_tok - tok0 < NT ? a.n_tok - tok0 : NT;
    {
        const uint16_t* __restrict__ w = group == 0 ? a.w_key + (size_t) row0 * NIN : a.w_query + (size_t) ((group - 1) * D + row0) * NIN;
        uint32_t wv[RPB][4];
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[r][q] = __ldg(reinterpret_cast<const uint32_t*>(w + (size_t) r * NIN) + t + q * 256);   // constants: before the wait
        pdl_wait();
        if (a.early) { __threadfence(); pdl_trigger(); }
        constexpr int V = RPB * NT;   // 4 or 16: a power of two
        float v[V];
#pragma unroll
        for (int i = 0; i < V; ++i) v[i] = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float2 in = k < nt ? *(reinterpret_cast<const float2*>(a.x + (size_t) (tok0 + k) * NIN) + (t + q * 256)) : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < RPB; ++r) {
                    v[r * NT + k] = __fmaf_rn(bf16f((uint16_t) wv[r][q]), in.x, v[r * NT + k]);
                    v[r * NT + k] = __fmaf_rn(bf16f((uint16_t) (wv[r][q] >> 16)), in.y, v[r * NT + k]);
                }
            }
        const int j = s26ts::tsum_token<V>(lane);
        const bool own = lane == s26ts::tsum_lane<V>(j);
        float sum = s26ts::tsum<V>(v, lane);
        if (own) sm.part[j][warp] = sum;
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int i = 0; i < V; ++i) v[i] = lane < 8 ? sm.part[i][lane] : 0.0f;
            sum = s26ts::tsum<V>(v, lane);
            const int r = j / NT, k = j % NT;
            if (own && k < nt) {
                if (group == 0) a.raw[(size_t) (tok0 + k) * D + row0 + r] = sum;
                else a.query[(size_t) (tok0 + k) * HEADS * D + (group - 1) * D + row0 + r] = sum;
            }
        }
    }
    __threadfence();   // every store of a block is visible before it counts itself
    __syncthreads();
    if (t == 0) {
        uint32_t* const c = a.ctr + (group == 0 ? 0 : 1 + (group - 1) + HEADS * blockIdx.y);
        const uint32_t need = group == 0 ? (uint32_t) GROUP * gridDim.y : (uint32_t) GROUP;
        s_last = atomicAdd(c, 1u) == need - 1u ? 1 : 0;
        if (s_last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        if (group == 0) finish_keys<NT>(a, sm, sums);
        else finish_queries<NT>(a, sm, sums, tok0, nt, group - 1);
    }
    if (!a.early) { __threadfence(); __syncthreads(); pdl_trigger(); }
}

bool device_ok() {
    static std::atomic<int> state[64];
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_acquire);
    if (s == 0) {
        s = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 ? 2 : 1;
        (void) cudaGetLastError();
        state[dev].store(s, std::memory_order_release);
    }
    return s == 2;
}
}  // namespace

bool qsa_index_fuse_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_INDEX_FUSE"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

bool qsa_index_fuse(const QsaIndexFuse& f, const QsaShapes& s, const RopeScaling& scaling, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > 32 || s.idx_dim != D || s.idx_block != R || s.idx_n_head != HEADS || s.n_rot != ROT || stream == nullptr || !device_ok()) return false;
    if (!f.x || !f.w_key || !f.w_query || !f.gamma_key || !f.gamma_query || !f.raw || !f.query || !f.tail || !f.tail_snap || !f.dead || !f.pooled || !f.block_pos ||
        !f.steps || !f.positions || !f.counters || f.max_cells < 1 || f.max_cells > INT32_MAX - R || !(f.epsilon > 0.0f)) return false;
    if ((reinterpret_cast<uintptr_t>(f.x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(f.w_key) & 3u) != 0 || (reinterpret_cast<uintptr_t>(f.w_query) & 3u) != 0) return false;
    // only what the check program covers: no context scaling, no angle table, no second copy of the pooled keys
    if (scaling.type != RopeScalingType::None || rope_scaling_invalid(scaling) != nullptr || rope_table_for(scaling).cos != nullptr) return false;
    if (e12_decode::e12_decode_mode() != e12_decode::kE12ModeOff) return false;
    static const int early = [] { const char* v = std::getenv("STRATA_SPARSE_PDL_EARLY"); return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }();
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    Args a{};
    a.x = f.x; a.w_key = f.w_key; a.w_query = f.w_query; a.gamma_key = f.gamma_key; a.gamma_query = f.gamma_query;
    a.raw = f.raw; a.query = f.query; a.tail = f.tail; a.tail_snap = f.tail_snap; a.dead = f.dead; a.pooled = f.pooled; a.block_pos = f.block_pos;
    a.steps = f.steps; a.positions = f.positions; a.mtab = mrope_table(); a.ctr = f.counters;
    a.n_tok = n_tok; a.max_cells = (int) f.max_cells; a.n_cols = D; a.n_rot = ROT; a.early = early;
    a.epsilon = f.epsilon; a.theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    a.freq_scale = k.freq_scale; a.corr_low = k.corr_low; a.corr_high = k.corr_high; a.ext_factor = k.ext_factor; a.mscale = k.attn_factor;
    const auto st = static_cast<cudaStream_t>(stream);
    constexpr unsigned blocks = (1 + HEADS) * GROUP;
    if (n_tok == 1) launch_pdl(qsa_index_kernel<1>, dim3(blocks, 1), dim3(256), 0, st, a);
    else launch_pdl(qsa_index_kernel<4>, dim3(blocks, (unsigned) ((n_tok + 3) / 4)), dim3(256), 0, st, a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("qsa_index launch: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace strata::kernels
