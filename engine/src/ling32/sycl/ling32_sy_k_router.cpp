// src/ling32/sycl/ling32_sy_k_router.cpp - the ALF-LB router on SYCL (ling32_layers.cu alflb_par_kernel / alflb_kernel).  score = sigmoid(logit [+ add_bias]) + sel_bias; group score = sum of the top 2
// scores of its group; the top `topk_group` groups stay; the `top_n` best masked scores are returned best first (ties: the lower id first).  The weights are the UNBIASED sigmoid of the chosen
// ones / (sum + 1e-20) * scale.  Same arithmetic and tie-breaking as the CUDA kernels.  router_fused (decode, N = 1, one launch with cross-block hand-over) is not ported yet: router_fused_ok = false.
#include "ling32_sy.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

constexpr float kFltMax = 3.402823466e+38f;

inline float sigmoidf(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

// the per-token scratch beyond the float arrays: group scores, kept groups, group list, chosen ids
struct RouteTail {
    float* gscore;   // [16]
    int* gkeep;      // [16]
    int* glist;      // [16]
    int* chosen;     // [64]
    explicit RouteTail(char* p) : gscore(reinterpret_cast<float*>(p)), gkeep(reinterpret_cast<int*>(p + 64)), glist(reinterpret_cast<int*>(p + 128)), chosen(reinterpret_cast<int*>(p + 192)) {}
};
constexpr size_t kTailBytes = 192 + 64 * 4;

// group score m1 + m2 of a group (a warp per group): the two largest of its candidates, merged over the lanes by the xor butterfly
inline float group_top2_sum(const sy::Blk& b, const float* sc, int base, int per, int lane) {
    float m1 = -kFltMax, m2 = -kFltMax;
    for (int i = lane; i < per; i += 32) {
        const float v = sc[base + i];
        if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) m2 = v;
    }
    for (int o = 16; o >= 1; o >>= 1) {
        const float b1 = b.shfl_xor(m1, o), b2 = b.shfl_xor(m2, o);
        const float n1 = sycl::fmax(m1, b1);
        m2 = sycl::fmax(sycl::fmin(m1, b1), sycl::fmax(m2, b2));
        m1 = n1;
    }
    return m1 + m2;
}

// one block of 256 threads per token: the group scores in parallel (a warp per group), the selected groups' experts compacted, the top-n by RANK (how many candidates beat an expert)
void launch_alflb_par(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, int do_w, int* out_idx, float* out_w, int N,
                      cudaStream_t s) {
    const int ncand = topk_group * (E / n_group);
    const size_t smem = (static_cast<size_t>(3) * E + ncand) * sizeof(float) + kTailBytes;
    sy::launch(s, N, 256, smem, [=](sy::Blk b, char* mem) {
        const int t = b.bid(), tid = b.tid(), lane = b.lane(), warp = b.warp(), nwarp = b.bdim() >> 5;
        float* sig = reinterpret_cast<float*>(mem);   // [E]
        float* sc = sig + E;                          // [E]
        float* scc = sig + 2 * E;                     // [ncand] scores of the candidates
        int* eid = reinterpret_cast<int*>(sig + 3 * E);   // [ncand] their expert ids
        RouteTail tl(mem + (static_cast<size_t>(3) * E + ncand) * sizeof(float));
        const float* lg = logits + static_cast<size_t>(t) * E;
        for (int e = tid; e < E; e += b.bdim()) {
            const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
            sig[e] = sigmoidf(z);
            sc[e] = sig[e] + sel_bias[e];
        }
        b.sync();
        const int per = E / n_group;
        for (int g = warp; g < n_group; g += nwarp) {
            const float gs = group_top2_sum(b, sc, g * per, per, lane);
            if (lane == 0) tl.gscore[g] = gs;
        }
        b.sync();
        if (tid == 0) {
            for (int g = 0; g < n_group; ++g) tl.gkeep[g] = 0;
            for (int k = 0; k < topk_group; ++k) {
                int best = -1;
                for (int g = 0; g < n_group; ++g)
                    if (!tl.gkeep[g] && (best < 0 || tl.gscore[g] > tl.gscore[best])) best = g;
                tl.gkeep[best] = 1;
                tl.glist[k] = best;
            }
        }
        b.sync();
        for (int c = tid; c < ncand; c += b.bdim()) {
            const int e = tl.glist[c / per] * per + c % per;
            eid[c] = e;
            scc[c] = sc[e];
        }
        b.sync();
        for (int c = tid; c < ncand; c += b.bdim()) {
            const float v = scc[c];
            const int e = eid[c];
            int r = 0;
            for (int f = 0; f < ncand; ++f) r += (scc[f] > v || (scc[f] == v && eid[f] < e)) ? 1 : 0;
            if (r < top_n) tl.chosen[r] = e;
        }
        b.sync();
        if (tid < top_n) out_idx[static_cast<size_t>(t) * top_n + tid] = tl.chosen[tid];
        if (do_w && tid < top_n) {
            float tot = 0.0f;
            for (int i = 0; i < top_n; ++i) tot += sig[tl.chosen[i]];
            out_w[static_cast<size_t>(t) * top_n + tid] = sig[tl.chosen[tid]] * (scale / (tot + 1e-20f));
        }
    });
}

// the reference form (any shape): one warp per token, top_n argmax rounds
void launch_alflb_ref(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, int do_w, int* out_idx, float* out_w, int N,
                      cudaStream_t s) {
    const size_t smem = static_cast<size_t>(2) * E * sizeof(float) + E + kTailBytes + 8;
    sy::launch(s, N, 32, smem, [=](sy::Blk b, char* mem) {
        const int t = b.bid(), lane = b.lane();
        float* sig = reinterpret_cast<float*>(mem);
        float* sc = sig + E;
        unsigned char* flag = reinterpret_cast<unsigned char*>(sig + 2 * E);   // 1 = selectable, 2 = chosen
        RouteTail tl(mem + static_cast<size_t>(2) * E * sizeof(float) + ((E + 7) & ~7));
        const float* lg = logits + static_cast<size_t>(t) * E;
        for (int e = lane; e < E; e += 32) {
            const float z = lg[e] + (add_bias ? add_bias[e] : 0.0f);
            sig[e] = sigmoidf(z);
            sc[e] = sig[e] + sel_bias[e];
        }
        b.warp_sync();
        const int per = E / n_group;
        for (int g = 0; g < n_group; ++g) {
            const float gs = group_top2_sum(b, sc, g * per, per, lane);
            if (lane == 0) tl.gscore[g] = gs;
        }
        b.warp_sync();
        if (lane == 0) {
            for (int g = 0; g < n_group; ++g) tl.gkeep[g] = 0;
            for (int k = 0; k < topk_group; ++k) {
                int best = -1;
                for (int g = 0; g < n_group; ++g)
                    if (!tl.gkeep[g] && (best < 0 || tl.gscore[g] > tl.gscore[best])) best = g;
                tl.gkeep[best] = 1;
            }
        }
        b.warp_sync();
        for (int e = lane; e < E; e += 32) flag[e] = tl.gkeep[e / per] ? 1 : 0;
        b.warp_sync();
        for (int it = 0; it < top_n; ++it) {
            float bv = -kFltMax;
            int bi = 0x7FFFFFFF;
            for (int e = lane; e < E; e += 32)
                if (flag[e] == 1 && sc[e] > bv) { bv = sc[e]; bi = e; }
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = b.shfl_xor(bv, o);
                const int oi = b.shfl_xor(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (bi == 0x7FFFFFFF) bi = 0;   // fewer selectable experts than top_n (cannot happen with the real shapes)
            if (lane == 0) { tl.chosen[it] = bi; flag[bi] = 2; }
            b.warp_sync();
        }
        if (lane < top_n) out_idx[static_cast<size_t>(t) * top_n + lane] = tl.chosen[lane];
        if (lane + 32 < top_n) out_idx[static_cast<size_t>(t) * top_n + lane + 32] = tl.chosen[lane + 32];
        if (do_w) {
            float tot = 0.0f;
            for (int i = 0; i < top_n; ++i) tot += sig[tl.chosen[i]];
            const float k = scale / (tot + 1e-20f);
            if (lane < top_n) out_w[static_cast<size_t>(t) * top_n + lane] = sig[tl.chosen[lane]] * k;
            if (lane + 32 < top_n) out_w[static_cast<size_t>(t) * top_n + lane + 32] = sig[tl.chosen[lane + 32]] * k;
        }
    });
}

}  // namespace

void alflb_route(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, bool weights, int* out_idx, float* out_w, int N,
                 cudaStream_t s) {
    const int ncand = topk_group * (E / n_group);
    if (E == 512 && n_group == 8 && top_n == 8 && topk_group >= 1 && topk_group <= 4 && ncand >= top_n && !g_alflb_ref)   // the shape of Ling-3.2-Air
        launch_alflb_par(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w, N, s);
    else
        launch_alflb_ref(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w, N, s);
}

// fused decode router: not ported (the engine checks router_fused_ok and falls back to rmsnorm + gemv_f32 + alflb_route)
bool router_fused_ok(int, int, int, int, int) { return false; }
void router_fused(const float*, const float*, float, float*, const float*, const float*, float*, unsigned int*, int, float, int*, float*, int, cudaStream_t) {
    std::fprintf(stderr, "ling32 (SYCL): router_fused is not available (router_fused_ok is false)\n");
    std::abort();
}

}  // namespace strata::ling32::gpu
