// src/ling32/sycl/ling32_sy_k_misc.cpp - small kernels of ling32_layers.cu on SYCL: argmax over rows of logits (ties: lower index).
#include "ling32_sy.hpp"

#include <cfloat>

namespace strata::ling32::gpu {

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) {
    sy::launch(s, N, 256, (32 * 2) * 4, [=](sy::Blk b, char* smem) {
        float* sv = reinterpret_cast<float*>(smem);
        int* si = reinterpret_cast<int*>(smem + 32 * 4);
        const float* r = logits + static_cast<size_t>(b.bid()) * V;
        float bv = -FLT_MAX;
        int bi = 0;
        for (int i = b.tid(); i < V; i += b.bdim())
            if (r[i] > bv) { bv = r[i]; bi = i; }
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = b.shfl_xor(bv, o);
            const int oi = b.shfl_xor(bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (b.lane() == 0) { sv[b.warp()] = bv; si[b.warp()] = bi; }
        b.sync();
        if (b.tid() == 0) {
            float bb = sv[0];
            int ii = si[0];
            for (int w = 1; w < (b.bdim() >> 5); ++w)
                if (sv[w] > bb || (sv[w] == bb && si[w] < ii)) { bb = sv[w]; ii = si[w]; }
            out[b.bid()] = ii;
        }
    });
}

// Dynamic expert skip (--skip-tau, opt-in, NOT exact; port of prune_experts_kernel of ling32_layers.cu, one token per thread, the same arithmetic): a routed expert whose share of the token's routing
// weight is below tau is dropped (its slot gets the top expert's id with weight 0), the others are rescaled so that the weight sum stays the same.
void prune_experts(int* ridx, float* rw, int N, int top_k, float tau, cudaStream_t s) {
    sy::launch(s, (N + 31) / 32, 32, 0, [=](sy::Blk b, char*) {
        const int t = b.bid() * b.bdim() + b.tid();
        if (t >= N) return;
        int* ix = ridx + static_cast<size_t>(t) * top_k;
        float* w = rw + static_cast<size_t>(t) * top_k;
        float sum = 0.0f, wmax = -1.0f;
        int imax = 0;
        for (int j = 0; j < top_k; ++j) {
            sum += w[j];
            if (w[j] > wmax) { wmax = w[j]; imax = j; }
        }
        if (!(sum > 0.0f)) return;
        float kept = 0.0f;
        int drops = 0;
        for (int j = 0; j < top_k; ++j) {
            if (j != imax && w[j] < tau * sum) ++drops; else kept += w[j];
        }
        if (drops == 0 || !(kept > 0.0f)) return;
        const float scale = sum / kept;
        const int top_id = ix[imax];
        for (int j = 0; j < top_k; ++j) {
            if (j != imax && w[j] < tau * sum) { ix[j] = top_id; w[j] = 0.0f; }
            else w[j] *= scale;
        }
    });
}

}  // namespace strata::ling32::gpu
