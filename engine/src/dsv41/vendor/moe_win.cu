// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/dsv41/vendor/moe_win.cu - the window's expert grouping kernel.
// Extracted from Project Maya's src/kernels/cuda/glm_fast.cu (MIT, see third_party/project-maya/NOTICE.md).
#include "../ds4_launch.h"   // strata_ds4_launch: <<<>>> on CUDA and HIP, a dispatch on Metal
#include "strata/dsv41/moe_win.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::dsv41k::glmf {
namespace {
constexpr int kWinEnt = kMaxWinTokens * 8;

// the entries grouped by expert slot (in order of first appearance), each group's members in entry order (t * 8 + i)
// (the tables in shared memory: as locals they were a 2.6 KB stack a thread, which the driver reserves for every thread
// the device can hold - ~420 MB on a V100 - and a launch failed "out of memory" once the expert pool had the rest)
__global__ void moe_win_group_kernel(const MoeWin w) {
    __shared__ unsigned long long gp[kWinEnt];
    __shared__ int cnt[kWinEnt], gof[kWinEnt], fill[kWinEnt + 1];
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int t = 0; t < w.T; ++t)
        for (int i = 0; i < 8; ++i) {
            const int e = t * 8 + i;
            gof[e] = -1;
            const unsigned long long p = i < w.k ? w.plan_ptr[e] : 0ull;
            if (p == 0ull) continue;
            int g = 0;
            while (g < ng && gp[g] != p) ++g;
            if (g == ng) {
                gp[ng] = p;
                cnt[ng++] = 0;
            }
            ++cnt[g];
            gof[e] = g;
        }
    fill[0] = 0;
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = gp[g];
        w.grp_start[g] = fill[g];
        fill[g + 1] = fill[g] + cnt[g];
    }
    w.grp_start[ng] = fill[ng];
    for (int e = 0; e < w.T * 8; ++e)
        if (gof[e] >= 0) w.grp_ent[fill[gof[e]]++] = e;
    *w.n_groups = ng;
}
// Stable group-by for at most 16 x 8 routed picks. Invalid entries never
// enter the prefix scan. Each leader owns the group's start and length.
__global__ void group_parallel(const MoeWin w) {
    constexpr unsigned full = 0xffffffffu;
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const unsigned lower = (1u << lane) - 1u;
    const int n = w.T * 8;
    const auto key = e < n && (e & 7) < w.k ? w.plan_ptr[e] : 0ull;
    __shared__ unsigned long long keys[kWinEnt];
    __shared__ int begin[kWinEnt], wc[4], wn[4];
    keys[e] = key;
    __syncthreads();
    int first = e, count = 0, before = 0;
    if (key) {
        #pragma unroll 4
        for (int j = 0; j < n; ++j) {
            bool match = keys[j] == key;
            first = match ? min(first, j) : first;
            count += int(match);
            before += int(match && j < e);
        }
    }
    const bool leader = key && first == e;
    const unsigned leaders = __ballot_sync(full, leader);
    int end = leader ? count : 0;
    #pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int v = __shfl_up_sync(full, end, d);
        if (lane >= d) end += v;
    }
    if (lane == 31) { wc[warp] = __popc(leaders); wn[warp] = end; }
    __syncthreads();
    int group = __popc(leaders & lower);
    for (int j = 0; j < warp; ++j) { group += wc[j]; end += wn[j]; }
    if (leader) {
        begin[e] = end - count;
        w.grp_ptr[group] = key;
        w.grp_start[group] = end - count;
    }
    if (e == 127) {
        const int ng = group + int(leader);
        *w.n_groups = ng;
        w.grp_start[ng] = end;
    }
    __syncthreads();
    if (key) w.grp_ent[begin[first] + before] = e;
}
}  // namespace

void moe_win_group(const MoeWin& w, cudaStream_t s, bool parallel) {
    if (parallel && w.T >= 1 && w.T <= 16) {
        strata_ds4_launch(group_parallel, 1, 128, 0, s, w);
        return;
    }
    strata_ds4_launch(moe_win_group_kernel, 1, 32, 0, s, w);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dsv41: moe_win_group: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}
}  // namespace strata::dsv41k::glmf
