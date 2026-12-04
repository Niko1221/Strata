// engine/src/inkling2/cuda/ink_loopcd.cuh - opt-in LoopCD-Logits for the looped Inkling 2 (arXiv 2610.02185)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// STRATA_INK_LOOPCD=1. The reference is the model as a one-pass model: after the last visit the coda layers run once more on the state the FIRST core
// pass left (visits kInkVisits .. kInkStateVisits-1, with their own K/V and ShortConv state), and the head pushes the logits away from it:
//     guided = final + w * (final - reference),   w = 0.5 * (1 - (p1 - p2)),
// p1 and p2 the two largest probabilities of the final row; both rows are the softcapped logits. A confident row (p1 - p2 near 1) is left almost as it is.
// STRATA_INK_LOOPCD_SKIP_THINKING=1: a row inside a thinking block keeps its final logits, and the control tokens keep their final probabilities on every
// row (the ordinary tokens are shifted so that their total mass stays what it was). The arithmetic is oMLX's omlx/patches/inkling2/loopcd.py.
// Off (the default): no reference visit exists and no kernel of this file is launched.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "ink_cuda.cuh"

namespace strata::ink {

constexpr float   kInkLoopcdMaxStrength   = 0.5f;
constexpr int32_t kInkLoopcdFirstControl  = 199998;   // token ids from here on are control tokens
constexpr int32_t kInkLoopcdThinkingToken = 200008;   // opens a thinking block; any other control token closes it

inline bool ink_loopcd_wanted() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INK_LOOPCD"); return e != nullptr && e[0] == '1'; }();
    return on;
}
inline bool ink_loopcd_skip_thinking_wanted() {
    static const bool on = [] { const char* e = std::getenv("STRATA_INK_LOOPCD_SKIP_THINKING"); return e != nullptr && e[0] == '1'; }();
    return on;
}
// the per-visit state the sizing code plans for, before a runner exists (the runner's own count is InkCudaRunner::n_sv)
inline int ink_loopcd_plan_visits() { return ink_loopcd_wanted() ? kInkStateVisits : kInkVisits; }
inline int ink_loopcd_ref_global_visits() { int n = 0; for (int ip = kInkCoreEnd; ip < kInkPhysLayers; ++ip) n += ink_is_global_phys(ip) ? 1 : 0; return n; }

// Is the row inside a thinking block: the last control token at or before it decides (loopcd.thinking_flags). One per slot; positions only grow, except
// after a rewind (prompt cache, rollback), which drops what came after.
struct InkLoopcdThinking {
    std::vector<std::pair<int, bool>> ctrl;   // (position, opens a thinking block) of the slot's control tokens, by position
    bool feed(int pos, int32_t tok) {
        while (!ctrl.empty() && ctrl.back().first >= pos) ctrl.pop_back();
        if (tok >= kInkLoopcdFirstControl) ctrl.emplace_back(pos, tok == kInkLoopcdThinkingToken);
        return !ctrl.empty() && ctrl.back().second;
    }
};

// The same arithmetic on the host, one row in place (the start-up selfcheck compares the kernel with it). thinking < 0: no flags (every token is guided);
// 0 / 1: the row's flag in the skip-thinking form.
inline void ink_loopcd_guide_host(float* f, const float* r, int V, int n_ord, int thinking) {
    float m1 = -INFINITY, m2 = -INFINITY;
    for (int i = 0; i < V; ++i) {
        if (f[i] > m1) { m2 = m1; m1 = f[i]; } else if (f[i] > m2) m2 = f[i];
    }
    double z = 0.0;
    for (int i = 0; i < V; ++i) z += std::exp((double)f[i] - (double)m1);
    float w = kInkLoopcdMaxStrength * (1.0f - (float)((1.0 - std::exp((double)m2 - (double)m1)) / z));
    if (thinking < 0) {
        for (int i = 0; i < V; ++i) f[i] = f[i] + w * (f[i] - r[i]);
        return;
    }
    if (thinking > 0) return;   // w = 0: the guided row is the final row
    double zf = 0.0, zg = 0.0;
    float mf = -INFINITY, mg = -INFINITY;
    std::vector<float> g((size_t)n_ord);
    for (int i = 0; i < n_ord; ++i) {
        g[(size_t)i] = f[i] + w * (f[i] - r[i]);
        mf = std::fmax(mf, f[i]);
        mg = std::fmax(mg, g[(size_t)i]);
    }
    for (int i = 0; i < n_ord; ++i) {
        zf += std::exp((double)f[i] - (double)mf);
        zg += std::exp((double)g[(size_t)i] - (double)mg);
    }
    const float shift = (float)(((double)mf + std::log(zf)) - ((double)mg + std::log(zg)));
    for (int i = 0; i < n_ord; ++i) f[i] = g[(size_t)i] + shift;
}

// one block per row, 1024 threads; s[] holds one value per thread and comes back with the block's result in s[0]
__device__ __forceinline__ void ink_loopcd_block_sum(float* s) {
    for (int o = 512; o >= 1; o >>= 1) {
        __syncthreads();
        if ((int)threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    }
    __syncthreads();
}
__device__ __forceinline__ void ink_loopcd_block_max(float* s) {
    for (int o = 512; o >= 1; o >>= 1) {
        __syncthreads();
        if ((int)threadIdx.x < o) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + o]);
    }
    __syncthreads();
}

// logits [rows, V] (final, softcapped) become the guided rows in place; ref [rows, V] is the reference (softcapped). thinking == nullptr: every token of
// every row is guided. Otherwise thinking[row] != 0 leaves the row as it is, and the tokens from n_ord on (the control tokens) are never changed.
__global__ void __launch_bounds__(1024) k_ink_loopcd_guide(float* __restrict__ logits, const float* __restrict__ ref,
                                                           const uint8_t* __restrict__ thinking, int V, int n_ord) {
    __shared__ float s_a[1024], s_b[1024];
    const int tid = threadIdx.x;
    float* f = logits + (size_t)blockIdx.x * V;
    const float* r = ref + (size_t)blockIdx.x * V;
    if (thinking != nullptr && thinking[blockIdx.x] != 0) return;

    // 1. the two largest final logits (the second over every OTHER token: equal leaders give a zero margin)
    float m1 = -INFINITY, m2 = -INFINITY;
    for (int i = tid; i < V; i += 1024) {
        const float v = f[i];
        if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
    }
    s_a[tid] = m1; s_b[tid] = m2;
    for (int o = 512; o >= 1; o >>= 1) {
        __syncthreads();
        if (tid < o) {
            const float a1 = s_a[tid], b1 = s_a[tid + o];
            s_b[tid] = fmaxf(fminf(a1, b1), fmaxf(s_b[tid], s_b[tid + o]));
            s_a[tid] = fmaxf(a1, b1);
        }
    }
    __syncthreads();
    m1 = s_a[0]; m2 = s_b[0];
    __syncthreads();

    // 2. the strength from the margin of the two largest probabilities
    float z = 0.0f;
    for (int i = tid; i < V; i += 1024) z += __expf(f[i] - m1);
    s_a[tid] = z;
    ink_loopcd_block_sum(s_a);
    const float w = kInkLoopcdMaxStrength * (1.0f - (1.0f - __expf(m2 - m1)) / s_a[0]);
    __syncthreads();

    if (thinking == nullptr) {
        for (int i = tid; i < V; i += 1024) f[i] = f[i] + w * (f[i] - r[i]);
        return;
    }

    // 3. skip-thinking form: guide the ordinary tokens and keep their total mass, so the control tokens' probabilities are the final ones
    float mf = -INFINITY, mg = -INFINITY;
    for (int i = tid; i < n_ord; i += 1024) mf = fmaxf(mf, f[i]);
    s_a[tid] = mf;
    ink_loopcd_block_max(s_a);
    mf = s_a[0];
    __syncthreads();
    float zf = 0.0f;
    for (int i = tid; i < n_ord; i += 1024) {
        const float v = f[i];
        zf += __expf(v - mf);
        const float g = v + w * (v - r[i]);
        f[i] = g;
        mg = fmaxf(mg, g);
    }
    s_a[tid] = zf; s_b[tid] = mg;
    ink_loopcd_block_sum(s_a);
    ink_loopcd_block_max(s_b);
    zf = s_a[0]; mg = s_b[0];
    __syncthreads();
    float zg = 0.0f;
    for (int i = tid; i < n_ord; i += 1024) zg += __expf(f[i] - mg);
    s_a[tid] = zg;
    ink_loopcd_block_sum(s_a);
    const float shift = (mf + __logf(zf)) - (mg + __logf(s_a[0]));
    for (int i = tid; i < n_ord; i += 1024) f[i] += shift;
}

}  // namespace strata::ink
