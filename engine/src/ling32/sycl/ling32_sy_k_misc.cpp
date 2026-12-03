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

}  // namespace strata::ling32::gpu
