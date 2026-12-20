// CUDA grouped routed experts for devices with DP4A (sm_61+). Opt in with
// NCX_GROUPED_DP4A=1 (X8) or 2 (X16), enabled by default on ArchClass::PASCAL.
// Included inside ncx_expert_grouped.inc after the grouped scratch.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#if !defined(STRATA_USE_HIP)
struct Dp4aWork {
    const ExpDesc* tab;
    const int *order, *expert, *start, *count, *ng;
    const uint8_t* e8p;
};

// Each thread owns one output row for all pairs in a work item. A warp
// broadcasts the same activation words to 32 different weight rows.
template <bool X16>
struct Dp4aTile {
    uint32_t lut[4096];
    int2 x[X16 ? 2 : 1][NCX_GPC][32];  // one 256-column superblock
    float scale[NCX_GPC][2];
};

template <int C, bool X16, int ROWS, int COLS>
__device__ __forceinline__ void dp4a_sb(const uint8_t* base, const uint8_t* e8p, int row, int sb, int cnt,
                                        const Dp4aTile<X16>& tile, float (&acc)[NCX_GPC]) {
    constexpr int chunks = C == DC_MX ? 4 : 8;  // 32 or 64 weights per scale
    #pragma unroll 1
    for (int b = 0; b < 2; ++b) {
        float sum[NCX_GPC] = {};
        #pragma unroll 1
        for (int g = 0; g < 16; g += chunks) {
            const int first = 16 * b + g;
            SbRaw raw[chunks];
            #pragma unroll
            for (int j = 0; j < chunks; ++j)
                sb_load1(C, base, ROWS, COLS, row, sb, first + j, raw[j]);
            uint32_t w0[chunks], w1[chunks];
            #pragma unroll
            for (int j = 0; j < chunks; ++j) {
                sb_load2(C, raw[j], e8p);
                i8_dec<C>(raw[j], tile.lut, w0[j], w1[j]);
            }
            const float ws = i8_wscale<C>(raw[0]);
            #pragma unroll
            for (int q = 0; q < NCX_GPC; ++q) {
                if (q >= cnt) continue;
                int hi = 0, lo = 0;
                #pragma unroll
                for (int j = 0; j < chunks; ++j) {
                    const int2 h = tile.x[0][q][first + j];
                    hi = __dp4a((int)w0[j], h.x, hi);
                    hi = __dp4a((int)w1[j], h.y, hi);
                    if constexpr (X16) {
                        const int2 l = tile.x[1][q][first + j];
                        lo = __dp4a((int)w0[j], l.x, lo);
                        lo = __dp4a((int)w1[j], l.y, lo);
                    }
                }
                if constexpr (X16) hi = hi * 256 + lo;
                sum[q] = fmaf((float)hi, ws, sum[q]);
            }
        }
        #pragma unroll
        for (int q = 0; q < NCX_GPC; ++q)
            if (q < cnt) acc[q] = fmaf(sum[q], tile.scale[q][b], acc[q]);
    }
}

template <bool W1, bool X16>
__device__ __forceinline__ void dp4a_rows(Dp4aWork work, const int8_t* x, const float* scale, int K10, float* out) {
    constexpr int ROWS = W1 ? 4096 : 768, COLS = W1 ? 768 : 4096;
    const int it = blockIdx.y + blockIdx.z * gridDim.y;
    if (it >= *work.ng) return;
    const ExpDesc d = work.tab[work.expert[it]];
    if (d.base == nullptr) return;
    const int cnt = work.count[it], code = W1 ? d.c1 : d.c2;
    const int* pairs = work.order + work.start[it];
    const uint8_t* base = W1 ? d.base : d.base + d.w2off;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ Dp4aTile<X16> tile;
    static_assert(sizeof(tile) <= 48 * 1024, "Dp4aTile exceeds 48 KiB smem");
    if (code == DC_S3) sm86q::init_s3_lut(tile.lut);
    float acc[NCX_GPC] = {};
    #pragma unroll 1
    for (int sb = 0; sb < COLS / 256; ++sb) {
        if (sb) __syncthreads();
        for (int i = threadIdx.x; i < cnt * 32; i += blockDim.x) {
            const int q = i / 32, k = i % 32;
            int p = pairs[q];
            if constexpr (W1) p = (p / K10) * 2 + (d.flags & 1);
            const int8_t* src = x + (size_t)p * (2 * COLS) + sb * 256 + k * 8;
            tile.x[0][q][k] = *reinterpret_cast<const int2*>(src);
            if constexpr (X16) tile.x[1][q][k] = *reinterpret_cast<const int2*>(src + COLS);
            if (k < 2) tile.scale[q][k] = scale[p * (W1 ? 8 : 32) + sb * 2 + k];
        }
        __syncthreads();
        if (code == DC_MX) dp4a_sb<DC_MX, X16, ROWS, COLS>(base, work.e8p, row, sb, cnt, tile, acc);
        else if (code == DC_E8P) dp4a_sb<DC_E8P, X16, ROWS, COLS>(base, work.e8p, row, sb, cnt, tile, acc);
        else dp4a_sb<DC_S3, X16, ROWS, COLS>(base, work.e8p, row, sb, cnt, tile, acc);
    }
    #pragma unroll
    for (int q = 0; q < NCX_GPC; ++q)
        if (q < cnt) out[(size_t)pairs[q] * ROWS + row] = acc[q];
}

template <bool X16>
__global__ void __launch_bounds__(256) k_dp4a_w1(Dp4aWork work, const int8_t* zq, const float* zs, int K10, float* h) {
    dp4a_rows<true, X16>(work, zq, zs, K10, h);
}
template <bool X16>
__global__ void __launch_bounds__(256) k_dp4a_w2(Dp4aWork work, const int8_t* aq, const float* as, float* y) {
    dp4a_rows<false, X16>(work, aq, as, 1, y);
}

template <bool X16>
static void launch_dp4a_chain(Dp4aWork work, int groups, const int* ids, const int* pairs, int np, int K10,
                              float clamp_scale, ExpertScratch& sc, cudaStream_t st) {
    // Stage quantized latent inputs in sc.aq (idle until k_expert_act_q runs after k_dp4a_w1 completes).
    // This avoids colliding with sc.h even when sc.a aliases sc.h to save VRAM.
    int8_t* zq = sc.aq;
    float* zs = reinterpret_cast<float*>(sc.aq + (size_t)g_cur_T * 3072);
    k_zq<X16><<<g_cur_T, 192, 0, st>>>(sc.z, zq, zs);
    // CUDA limits grid.y to 65535. Large chunks can exceed it in the
    // activation kernel, and at the pair limit also in the work list.
    const int nz = (groups + 65534) / 65535, ny = (groups + nz - 1) / nz;
    k_dp4a_w1<X16><<<dim3(4096 / 256, ny, nz), 256, 0, st>>>(work, zq, zs, K10, sc.h);
    if (g_probe) g_probe("x_w1");
    for (int p = 0; p < np; p += 65535) {
        // For an implicit pair list, the sorted order provides explicit
        // indices for the tail. Use it for every slice or for none.
        const int* pl = np > 65535 ? work.order + p : pairs;
        k_expert_act_q<X16><<<dim3(8, std::min(np - p, 65535)), 128, 0, st>>>(work.tab, ids, pl, sc.h, clamp_scale, sc.aq, sc.as);
    }
    k_dp4a_w2<X16><<<dim3(768 / 256, ny, nz), 256, 0, st>>>(work, sc.aq, sc.as, sc.y);
    if (g_probe) g_probe("x_w2");
}

static bool launch_grouped_dp4a(const ExpDesc* tab, const int* ids, const int* pairs, int np, int K10, float clamp_scale,
                                const uint8_t* e8p, ExpertScratch& sc, const GroupedScratch& gs, int groups, cudaStream_t st) {
    static bool said = false;
    if (!said) {
        std::fprintf(stderr, "[ncx] grouped prefill experts active (DP4A X%d)\n", 8 * g_grouped_dp4a);
        said = true;
    }
    if (g_probe) g_probe("x_prep");
    int* e = gs.wl;
    int* s = e + gs.cap2;
    int* c = s + gs.cap2;
    k_group_pairs_t<NCX_GPC><<<1, 1024, 0, st>>>(tab, ids, pairs, np, gs.order, e, s, c, gs.ng);
    Dp4aWork work{tab, gs.order, e, s, c, gs.ng, e8p};
    if (g_grouped_dp4a == 2) launch_dp4a_chain<true>(work, groups, ids, pairs, np, K10, clamp_scale, sc, st);
    else launch_dp4a_chain<false>(work, groups, ids, pairs, np, K10, clamp_scale, sc, st);
    return true;
}
#else
static bool launch_grouped_dp4a(const ExpDesc*, const int*, const int*, int, int, float, const uint8_t*, ExpertScratch&, const GroupedScratch&, int, cudaStream_t) {
    return false;
}
#endif
