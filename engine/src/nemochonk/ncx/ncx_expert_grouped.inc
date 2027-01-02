// Provenance: own code (nc-spark / sp-pp lanes, no llama.cpp or ggml code); the mma.sync operand lists follow the PTX ISA syntax (the same operand syntax every CUDA tensor-core wrapper uses).
// ncx_expert_grouped.inc - prefill path of the routed experts on tensor cores: one weight decode per EXPERT, not per (token, expert) pair
// (nc-spark lane).
//
// Included by ncx_kernels.cu before launch_expert_pairs. With a chunk of T tokens (T*10 pairs, ~10 per expert at T = 512) the per-pair kernels
// read and decode every expert slab once for each token that chose it. At T = 512 the w1 + w2 kernels were 87 % of the prefill time on the GB10
// (4.9 of 5.7 ms/token, 183 tok/s) and they are bound by the decode and fma work, not by the loads (a first version that only shared the loads
// between the pairs of an expert was not faster). Here:
//   k_group_pairs   counting-sorts the pairs by expert into work items of up to 16 pairs of one expert (one block);
//   k_expert_w1_m   a warp owns 8 weight rows; its lane (g, t) decodes chunks t, t+4, ... of row g (8 weights each, the codecs' own layout) and feeds
//                   them straight into mma.sync m16n8k8 TF32 with the 16 token rows as the A matrix; the k order is permuted the same way for A and
//                   B (slot t of a step = element e of chunk t+4r, slot t+4 = element e+1), so no data moves between lanes;
//   k_expert_act    (existing) clamped relu^2 and the optional H-transform of the w1 output;
//   k_expert_w2_m   the same for w2 with K = 4096 in tiles of 1024 held in shared memory.
// TF32 inputs (10 mantissa bits) with fp32 accumulation: not bit-identical to the fp32 per-pair kernels; checked by the golden top-1 / KL.
// Selected by the arch table (grouped_prefill; GB10 on); NCX_NO_GROUPED=1 / NCX_GROUPED=1 override.
#define NCX_GPC 16  // pairs per work item = the M of the mma

#if !defined(STRATA_USE_HIP)
// Peer dispatch changes the current device on the same host thread.
static int grouped_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || (unsigned)dev >= 16) {
        std::fprintf(stderr, "ncx: grouped experts require a CUDA device ordinal below 16\n");
        std::abort();
    }
    return dev;
}
static int grouped_device_sm(int dev) {
    static int sm[16] = {};
    if (!sm[dev]) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            sm[dev] = maj * 10 + min;
        }
    }
    return sm[dev];
}
#include "ncx_expert_bw.inc"  // sp-pp-bw: sm_120 block-scaled MXFP4 kernels (selected by g_bw_on in the launcher below)
#include "ncx_expert_bw_big.inc"  // sp-basalt-pp: the same kernels for up to 64 pairs of an expert per CTA (big chunks)
__device__ __forceinline__ uint32_t to_tf32(float x) {
    uint32_t r;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#else
    r = 0;  // the grouped path is gated off below sm_80 by the arch table
#endif
    return r;
}
__device__ __forceinline__ void mma_tf32_m16n8k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
#endif  // !STRATA_USE_HIP
// the 8 weights of one chunk (lane's share of a superblock), scaled
__device__ __forceinline__ void sb_decode8(int code, const SbRaw& r, float (&w)[8]) {
    if (code == DC_MX) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (r.a >> (8 * j)) & 0xFFu;
            w[2 * j] = e2m1_val(byte & 15) * r.eff;
            w[2 * j + 1] = e2m1_val(byte >> 4) * r.eff;
        }
    } else if (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        const uint32_t mw[2] = {r.b, r.c};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float mag = (float)((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
            w[k] = (((sg >> k) & 1u) ? -mag : mag) * r.eff;
        }
    } else {  // S3_K
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = ((r.a >> (2 * k)) & 3u) | (((r.b >> k) & 1u) << 2);
            w[k] = ((float)q - 3.5f) * r.eff;
        }
    }
}

template <int GPCV>
__global__ void k_group_pairs_t(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, int np, int* __restrict__ order, int* __restrict__ wl_e, int* __restrict__ wl_s,
                              int* __restrict__ wl_c, int* __restrict__ ng_out) {
    __shared__ int cnt[512], start[512], fill[512], gstart[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < 512; e += blockDim.x) { cnt[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {
        const int e = ids[pl ? pl[i] : i];
        if (tab[e].base != nullptr) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0, g = 0;
        for (int e = 0; e < 512; ++e) {
            start[e] = s;
            s += cnt[e];
            gstart[e] = g;
            g += (cnt[e] + GPCV - 1) / GPCV;
        }
        *ng_out = g;
    }
    __syncthreads();
    for (int i = tid; i < np; i += blockDim.x) {  // sp-trunk: pl (pool mode) lists the pairs of the experts that are resident in this group; order keeps pair ids
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (tab[e].base != nullptr) order[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = tid; e < 512; e += blockDim.x) {
        const int c = cnt[e];
        for (int k = 0; k * GPCV < c; ++k) {
            const int g = gstart[e] + k;
            wl_e[g] = e;
            wl_s[g] = start[e] + k * GPCV;
            wl_c[g] = min(GPCV, c - k * GPCV);
        }
    }
}

#if !defined(STRATA_USE_HIP)
constexpr int NCX_XST1 = 768 + 4;    // smem row stride of the w1 activations (floats)
constexpr int NCX_XST2 = 1024 + 4;   // smem row stride of one w2 activation tile

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p) for the pairs p of one expert; grid (4096 / 64, work items), 256 threads; dynamic smem 16 * NCX_XST1 floats
__global__ void __launch_bounds__(256) k_expert_w1_m(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h, int skip_mx) {
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) float xs[];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (!d.base) return;  // owned by the other GPU
    if (skip_mx && ncx_bw_ok(d)) return;  // sp-pp-bw: done by k_bw_mm<.., false>
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (warp < COLS / 128) {  // warp w owns latent chunk w of every token row
        for (int q = 0; q < NCX_GPC; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            *reinterpret_cast<float4*>(&xs[q * NCX_XST1 + warp * 128 + lane * 4]) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    __syncthreads();
    const int row = blockIdx.x * 64 + warp * 8 + g;  // weight row of this lane's B column
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        SbRaw rr[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, t + 4 * r, rr[r]);
        #pragma unroll
        for (int r = 0; r < 8; ++r) sb_load2(d.c1, rr[r], e8p);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w[8];
            sb_decode8(d.c1, rr[r], w);
            #pragma unroll
            for (int e = 0; e < 8; e += 2) {
                const int k = sbi * 256 + 8 * (t + 4 * r) + e;
                const float2 x0 = *reinterpret_cast<const float2*>(&xs[g * NCX_XST1 + k]);
                const float2 x1 = *reinterpret_cast<const float2*>(&xs[(g + 8) * NCX_XST1 + k]);
                mma_tf32_m16n8k8(c, to_tf32(x0.x), to_tf32(x1.x), to_tf32(x0.y), to_tf32(x1.y), to_tf32(w[e]), to_tf32(w[e + 1]));
            }
        }
    }
    // c0,c1 = token g, weight rows 2t, 2t+1 of this warp's 8; c2,c3 = token g+8
    const int rbase = blockIdx.x * 64 + warp * 8 + 2 * t;
    if (g < cnt) {
        const int p = order[s0 + g];
        *reinterpret_cast<float2*>(&h[(size_t)p * ROWS + rbase]) = make_float2(c[0], c[1]);
    }
    if (g + 8 < cnt) {
        const int p = order[s0 + g + 8];
        *reinterpret_cast<float2*>(&h[(size_t)p * ROWS + rbase]) = make_float2(c[2], c[3]);
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act; grid (768 / 64, work items), 256 threads; dynamic smem 16 * NCX_XST2 floats
__global__ void __launch_bounds__(256) k_expert_w2_m(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y, int skip_mx) {
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    extern __shared__ __align__(16) float xs[];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (!d.base) return;  // owned by the other GPU
    const uint8_t* base = d.base + d.w2off;
    if (skip_mx && ncx_bw_ok(d)) return;  // sp-pp-bw: done by k_bw_mm<.., true>
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row = blockIdx.x * 64 + warp * 8 + g;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {  // 16 rows x 256 float4
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            *reinterpret_cast<float4*>(&xs[q * NCX_XST2 + c4 * 4]) = v;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            SbRaw rr[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) sb_load1(d.c2, base, ROWS, COLS, row, sbi, t + 4 * r, rr[r]);
            #pragma unroll
            for (int r = 0; r < 8; ++r) sb_load2(d.c2, rr[r], e8p);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float w[8];
                sb_decode8(d.c2, rr[r], w);
                #pragma unroll
                for (int e = 0; e < 8; e += 2) {
                    const int k = sl * 256 + 8 * (t + 4 * r) + e;
                    const float2 x0 = *reinterpret_cast<const float2*>(&xs[g * NCX_XST2 + k]);
                    const float2 x1 = *reinterpret_cast<const float2*>(&xs[(g + 8) * NCX_XST2 + k]);
                    mma_tf32_m16n8k8(c, to_tf32(x0.x), to_tf32(x1.x), to_tf32(x0.y), to_tf32(x1.y), to_tf32(w[e]), to_tf32(w[e + 1]));
                }
            }
        }
    }
    const int rbase = blockIdx.x * 64 + warp * 8 + 2 * t;
    if (g < cnt) {
        const int p = order[s0 + g];
        *reinterpret_cast<float2*>(&y[(size_t)p * ROWS + rbase]) = make_float2(c[0], c[1]);
    }
    if (g + 8 < cnt) {
        const int p = order[s0 + g + 8];
        *reinterpret_cast<float2*>(&y[(size_t)p * ROWS + rbase]) = make_float2(c[2], c[3]);
    }
}

#include "ncx_expert_grouped_i8.inc"

#else
#include "ncx_expert_grouped_hip.inc"
#endif  // !STRATA_USE_HIP

struct GroupedScratch {
    int* order = nullptr;
    int* wl = nullptr;  // wl_e | wl_s | wl_c, each cap2 ints
    int* ng = nullptr;
    int cap = 0, cap2 = 0;
};
static thread_local GroupedScratch g_gs[16];
static thread_local bool g_grouped_attr[16] = {};
#include "ncx_expert_grouped_dp4a.inc"

// true when the grouped path ran
static bool launch_expert_pairs_grouped(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, const uint8_t* e8p,
                                        ExpertScratch& sc, cudaStream_t st) {
    // The choice must not depend on how many pairs one launch holds (pool prefill splits a chunk into resident / scratch groups whose sizes change with the pool state):
    // that made the same pair TF32 in one run and dp4a in another (plain vs drafted prefill, golden md5). Rows of the call decide: chunks of >= 32 rows only, never decode windows.
    const bool dp4a = g_grouped_dp4a && sc.aq && sc.as;
    if ((!g_grouped_on && !dp4a) || g_cur_T < NCX_GROUPED_MIN_T || np < 1 || np > (1 << 20) || g_expert_mode != 0) return false;
#if !defined(STRATA_USE_HIP)
    const int dev_sm = grouped_device_sm(grouped_device());
    if (!dp4a && dev_sm < 80) return false;  // TF32 / INT8 mma.sync kernels compile to empty bodies below sm_80
    const bool bw_path = !dp4a && g_bw_on && dev_sm == 120 && sc.aq != nullptr && sc.as != nullptr;
    const bool i8_path = !dp4a && !bw_path && g_grouped_i8 > 0 && sc.aq != nullptr && sc.as != nullptr;
    if (!dp4a && !bw_path && !i8_path && (sc.a == nullptr || sc.h == nullptr)) return false;
#else
    if (sc.a == nullptr || sc.h == nullptr) return false;
#endif
    int gdev = 0;
    cudaGetDevice(&gdev);
    gdev &= 15;
    GroupedScratch& gs = g_gs[gdev];
    const int need2 = 512 + (np + NCX_GPC - 1) / NCX_GPC;
#if defined(STRATA_USE_HIP)
    const int need2_alloc = 512 + (np + 7) / 8;  // covers GM=8 (RDNA2 sdot4) and bucketed NT_M={1,2,4}
    if (np > gs.cap || need2_alloc > gs.cap2) {
        if (gs.order) { cudaFree(gs.order); cudaFree(gs.wl); cudaFree(gs.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + 7) / 8;
        if (cudaMalloc(&gs.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&gs.wl, (size_t)cap2 * 36) != cudaSuccess ||
            cudaMalloc(&gs.ng, 16) != cudaSuccess) {
#else
    if (np > gs.cap || need2 > gs.cap2) {
        if (gs.order) { cudaFree(gs.order); cudaFree(gs.wl); cudaFree(gs.ng); }
        const int cap = std::max(np, 1 << 15), cap2 = 512 + (cap + NCX_GPC - 1) / NCX_GPC;
        if (cudaMalloc(&gs.order, (size_t)cap * 4) != cudaSuccess || cudaMalloc(&gs.wl, (size_t)cap2 * 12) != cudaSuccess ||
            cudaMalloc(&gs.ng, 4) != cudaSuccess) {
#endif
            (void)cudaGetLastError();
            gs = GroupedScratch{};
            return false;
        }
        gs.cap = cap;
        gs.cap2 = cap2;
    }
    if (dp4a) return launch_grouped_dp4a(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, gs, need2, st);
#if defined(STRATA_USE_HIP)
    const int hip_gen = hip_grouped_arch_gen();
    const bool hip_use_i8 = (hip_gen == 11 || hip_gen == 12) && g_grouped_i8 > 0 && sc.aq != nullptr && sc.as != nullptr;
    const bool hip_use_r2 = (hip_gen == 10);
    // RDNA2 (gfx103x): zero-spill fdot2 (64x16) is default (RX 6700 XT A/B: 317.8 vs 313.8 tok/s, golden 97.28% vs 96.77%);
    // NCX_R2_SDOT4=1 selects the 8-row v_dot4_i32_i8 (sdot4) grouped prefill kernel.
    // NCX_R2_SDOT4: 0=fdot2 (64x16), 1=legacy 8-row, 2=64x16, 3=64x32, 4=64x64, 5=adaptive 16/32/64 (Navi 21 default)
    const int r2_sdot4_env = g_r2_sdot4;
    const bool hip_use_r2_sdot4 = hip_use_r2 && (r2_sdot4_env != 0) && sc.aq != nullptr && sc.as != nullptr;
    if (hip_gen != 10 && hip_gen != 11 && hip_gen != 12) return false;
    { static bool said = false; if (!said) { said = true;
        const char* r2_lbl = (r2_sdot4_env == 5) ? "AMD RDNA2 sdot4-2d adaptive 16/32/64" :
                             (r2_sdot4_env == 4) ? "AMD RDNA2 sdot4-2d 64x64" :
                             (r2_sdot4_env == 3) ? "AMD RDNA2 sdot4-2d 64x32" :
                             (r2_sdot4_env == 2) ? "AMD RDNA2 sdot4-2d 64x16" : "AMD RDNA2 sdot4";
        std::fprintf(stderr, "[ncx] grouped prefill experts active (%s)\n",
                     hip_use_r2_sdot4 ? r2_lbl : (hip_use_r2 ? "AMD RDNA2 fdot2" : (hip_use_i8 ? "AMD INT8 WMMA" : "AMD f16 WMMA"))); } }
#else
    const size_t smem1 = (size_t)NCX_GPC * NCX_XST1 * sizeof(float), smem2 = (size_t)NCX_GPC * NCX_XST2 * sizeof(float);
    if (!g_grouped_attr[gdev]) {
        cudaFuncSetAttribute(k_expert_w1_m, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
        cudaFuncSetAttribute(k_expert_w2_m, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
        g_grouped_attr[gdev] = true;
    }
    { static bool said[16] = {}; if (!said[gdev]) { said[gdev] = true; std::fprintf(stderr, "[ncx] grouped prefill experts active on GPU%d (%s)\n", gdev,
        bw_path ? (g_bw_x2 ? "BW MXFP4/MXFP8 x2 fused" : "BW MXFP4/MXFP8 x1 fused") : (i8_path ? "INT8 mma fused" : "TF32 mma")); } }
#endif
    const int* wl_e = gs.wl;
    const int* wl_s = gs.wl + gs.cap2;
    const int* wl_c = gs.wl + 2 * gs.cap2;
    if (g_probe) g_probe("x_prep");
#if !defined(STRATA_USE_HIP)
    // sp-pp-bw: experts with MXFP4 in both matrices go to the sm_120 block-scaled MMA kernels (fp8 activations in sc.aq / sc.as), the rest stays on TF32 below
    const bool bw = bw_path;
    uint8_t* aq8 = reinterpret_cast<uint8_t*>(sc.aq);
    uint8_t* as8 = reinterpret_cast<uint8_t*>(sc.as);
    if (i8_path) {  // sp-pp: INT8 mma path; work items of 8 * nt pairs (nt n-tiles share one weight decode)
        // the weight-once kernels are the default where they were measured (sm_86); NCX_I8_NT=0 selects them on any sm_80+ card, 1|2|4|8 the chain below
        const char* nt_s = std::getenv("NCX_I8_NT");
        if (g_grouped_i8 == 1 && (nt_s ? std::atoi(nt_s) == 0 : dev_sm == 86)) {
            k_group_pairs_t<64><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
            launch_i8_once<8, 256, 512>(tab, np, K10, clamp_scale, e8p, sc, gs.order, wl_e, wl_s, wl_c, gs.ng, st);
            return true;
        }
        static const int nt_env = std::getenv("NCX_I8_NT") ? std::atoi(std::getenv("NCX_I8_NT")) : 0;
        int nt = nt_env > 0 ? nt_env : (g_cur_T < 768 ? 2 : 4);  // 4 n-tiles (32 pairs per item): kbench 5090 T=1024 1212 us vs 1684 (2) vs 1752 (8)
        if (g_grouped_i8 >= 2 && nt > 4) nt = 4;  // two planes of 64 pairs would not fit in shared memory
        // Turing sm_75 caps dynamic shared memory at 64 KiB/SM: limit NT so smem1/smem2 stay within 64 KiB.
        static int s_sm[16] = {};
        if (s_sm[gdev] == 0) {
            int maj = 0, min = 0;
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, gdev);
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, gdev);
            s_sm[gdev] = maj * 10 + min;
        }
        if (s_sm[gdev] == 75 && nt > (g_grouped_i8 >= 2 ? 2 : 4)) nt = (g_grouped_i8 >= 2 ? 2 : 4);
#define NCX_I8_GO(NTV)                                                                                                                                       \
    k_group_pairs_t<8 * NTV><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);                     \
    if (g_grouped_i8 >= 2) launch_i8_chain<true, NTV>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, st);     \
    else launch_i8_chain<false, NTV>(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, st);
        if (nt >= 8) { NCX_I8_GO(8) }
        else if (nt >= 4) { NCX_I8_GO(4) }
        else if (nt >= 2) { NCX_I8_GO(2) }
        else { NCX_I8_GO(1) }
#undef NCX_I8_GO
        return true;
    }
    k_group_pairs_t<NCX_GPC><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
    bool big = false;  // sp-basalt-pp: big-chunk item lists built (ncx_expert_bw_big.inc)
    if (bw) {
        static const uint8_t* s_e8_src[16] = {};
        if (e8p == nullptr || e8p != s_e8_src[gdev]) {  // decode tables of S3_K / E8P (e8p is the pack's lattice table)
            k_bw_tabs_init<<<16, 256, 0, st>>>(e8p);
            s_e8_src[gdev] = e8p;
        }
        if (g_cur_T > g_bw_zq_cap[gdev]) {
            if (g_bw_zq[gdev]) { cudaFree(g_bw_zq[gdev]); cudaFree(g_bw_zs[gdev]); }
            g_bw_zq_cap[gdev] = std::max(g_cur_T, 1024);
            if (cudaMalloc(&g_bw_zq[gdev], (size_t)g_bw_zq_cap[gdev] * 3072) != cudaSuccess ||
                cudaMalloc(&g_bw_zs[gdev], (size_t)g_bw_zq_cap[gdev] * 64) != cudaSuccess) {
                std::fprintf(stderr, "ncx: bw latent scratch alloc failed\n");
                std::abort();
            }
        }
        k_bw_prep_tok<<<g_cur_T, 192, 0, st>>>(sc.z, g_bw_zq[gdev], g_bw_zs[gdev], g_bw_x2);
        big = ncx_bw_big_prepare(tab, d_ids, d_pairs, np, g_bw_x2, st);
        ncx_bw_mm_all(big, false, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, np, g_bw_zq[gdev], g_bw_zs[gdev], K10, clamp_scale, aq8, as8, nullptr, g_bw_x2, st);
    }
    if (sc.a != nullptr && sc.h != nullptr) {
        k_expert_w1_m<<<dim3(4096 / 64, need2), 256, smem1, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h, bw ? 1 : 0);
    }
#else
    if (hip_use_i8) {
        static const int gpc_env = std::getenv("NCX_HIP_GPC") ? std::atoi(std::getenv("NCX_HIP_GPC")) : 0;
        static const int bkt_env = std::getenv("NCX_HIP_BUCKET") ? std::atoi(std::getenv("NCX_HIP_BUCKET")) : 1;
        if (gpc_env == 0 && bkt_env != 0) {
            const int stride = gs.cap2;
            int* b_e = gs.wl;
            int* b_s = gs.wl + 3 * stride;
            int* b_c = gs.wl + 6 * stride;
            k_group_pairs_bucket_hip<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, b_e, b_s, b_c, stride, gs.ng);
            const int g0 = std::min(512, np);
            const int g1 = std::min(512, np / 17 + 1);
            const int g2 = np / 33 + 1;
            k_expert_w1_i8w<1><<<dim3(4096 / 128, g0), 256, 0, st>>>(tab, gs.order, b_e, b_s, b_c, gs.ng + 0, sc.z, e8p, K10, sc.h);
            if (np > 16) k_expert_w1_i8w<2><<<dim3(4096 / 128, g1), 256, 0, st>>>(tab, gs.order, b_e + stride, b_s + stride, b_c + stride, gs.ng + 1, sc.z, e8p, K10, sc.h);
            if (np > 32) k_expert_w1_i8w<4><<<dim3(4096 / 128, g2), 256, 0, st>>>(tab, gs.order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, gs.ng + 2, sc.z, e8p, K10, sc.h);
            if (g_probe) g_probe("x_w1");
            k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
            k_expert_w2_i8w<1><<<dim3(768 / 128, g0), 256, 0, st>>>(tab, gs.order, b_e, b_s, b_c, gs.ng + 0, sc.aq, sc.as, e8p, sc.y);
            if (np > 16) k_expert_w2_i8w<2><<<dim3(768 / 128, g1), 256, 0, st>>>(tab, gs.order, b_e + stride, b_s + stride, b_c + stride, gs.ng + 1, sc.aq, sc.as, e8p, sc.y);
            if (np > 32) k_expert_w2_i8w<4><<<dim3(768 / 128, g2), 256, 0, st>>>(tab, gs.order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, gs.ng + 2, sc.aq, sc.as, e8p, sc.y);
            if (g_probe) g_probe("x_w2");
            return true;
        }
        const int nt_m = (gpc_env >= 64) ? 4 : (gpc_env >= 32) ? 2 : (gpc_env > 0) ? 1 : ((g_cur_T >= 1024) ? 4 : 2);
        const int gpc = 16 * nt_m;
        const int need2_m = 512 + (np + gpc - 1) / gpc;
#define NCX_HIP_I8_GO(NTM)                                                                                                                                      \
    k_group_pairs_t<16 * (NTM)><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);                     \
    k_expert_w1_i8w<NTM><<<dim3(4096 / 128, need2_m), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);                              \
    if (g_probe) g_probe("x_w1");                                                                                                                               \
    k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);                                           \
    k_expert_w2_i8w<NTM><<<dim3(768 / 128, need2_m), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.as, e8p, sc.y);
        if (nt_m >= 4) { NCX_HIP_I8_GO(4) }
        else if (nt_m >= 2) { NCX_HIP_I8_GO(2) }
        else { NCX_HIP_I8_GO(1) }
#undef NCX_HIP_I8_GO
        if (g_probe) g_probe("x_w2");
        return true;
    }
    if (hip_use_r2_sdot4) {
        const int r2_mode = (r2_sdot4_env == 5) ? ((g_cur_T >= 1024) ? 4 : ((g_cur_T >= 256) ? 3 : 2)) : r2_sdot4_env;
        if (r2_mode == 4) {
            const int need2_64 = 512 + (np + 63) / 64;
            k_group_pairs_t<64><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
            k_expert_w1_r2_sdot4_64<<<dim3(4096 / 64, need2_64), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
            if (g_probe) g_probe("x_w1");
            k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
            k_expert_w2_r2_sdot4_64<<<dim3(768 / 64, need2_64), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.as, e8p, sc.y);
            if (g_probe) g_probe("x_w2");
            return true;
        }
        if (r2_mode == 3) {
            const int need2_32 = 512 + (np + 31) / 32;
            k_group_pairs_t<32><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
            k_expert_w1_r2_sdot4_2d<32><<<dim3(4096 / 64, need2_32), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
            if (g_probe) g_probe("x_w1");
            k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
            k_expert_w2_r2_sdot4_2d<32><<<dim3(768 / 64, need2_32), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.as, e8p, sc.y);
            if (g_probe) g_probe("x_w2");
            return true;
        }
        if (r2_mode == 2) {
            const int need2_16 = 512 + (np + 15) / 16;
            k_group_pairs_t<16><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
            k_expert_w1_r2_sdot4_2d<16><<<dim3(4096 / 64, need2_16), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
            if (g_probe) g_probe("x_w1");
            k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
            k_expert_w2_r2_sdot4_2d<16><<<dim3(768 / 64, need2_16), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.as, e8p, sc.y);
            if (g_probe) g_probe("x_w2");
            return true;
        }
        const int need2_8 = 512 + (np + 7) / 8;
        k_group_pairs_t<8><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
        k_expert_w1_r2_sdot4<<<dim3(4096 / 16, need2_8), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
        if (g_probe) g_probe("x_w1");
        k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
        k_expert_w2_r2_sdot4<<<dim3(768 / 16, need2_8), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.aq, sc.as, e8p, sc.y);
        if (g_probe) g_probe("x_w2");
        return true;
    }
    if (hip_use_r2) {
        const int need2_16 = 512 + (np + 15) / 16;
        k_group_pairs_t<16><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
        k_expert_w1_r2<<<dim3(4096 / 64, need2_16), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
        if (g_probe) g_probe("x_w1");
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
            k_expert_act<<<dim3(4096 / 128, chunk), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a, 0, p0);
        }
        k_expert_w2_r2<<<dim3(768 / 64, need2_16), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.a, e8p, sc.y);
        if (g_probe) g_probe("x_w2");
        return true;
    }
    k_group_pairs_t<NCX_GPC><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, gs.wl, gs.wl + gs.cap2, gs.wl + 2 * gs.cap2, gs.ng);
    k_expert_w1_w<<<dim3(4096 / 128, need2), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.z, e8p, K10, sc.h);
#endif
    if (g_probe) g_probe("x_w1");
#if !defined(STRATA_USE_HIP)
    if (sc.a != nullptr && sc.h != nullptr) {
        for (int p0 = 0; p0 < np; p0 += 65535) {
            const int chunk = std::min(65535, np - p0);
            k_expert_act<<<dim3(4096 / 128, chunk), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a, bw ? 1 : 0, p0);
        }
    }
    if (bw) {
        ncx_bw_mm_all(big, true, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2, np, aq8, as8, K10, clamp_scale, nullptr, nullptr, sc.y, g_bw_x2, st);
    }
    if (sc.a != nullptr && sc.h != nullptr) {
        k_expert_w2_m<<<dim3(768 / 64, need2), 256, smem2, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.a, e8p, sc.y, bw ? 1 : 0);
    }
#else
    for (int p0 = 0; p0 < np; p0 += 65535) {
        const int chunk = std::min(65535, np - p0);
        k_expert_act<<<dim3(4096 / 128, chunk), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a, 0, p0);
    }
    k_expert_w2_w<<<dim3(768 / 128, need2), 256, 0, st>>>(tab, gs.order, wl_e, wl_s, wl_c, gs.ng, sc.a, e8p, sc.y);
#endif
    if (g_probe) g_probe("x_w2");
    return true;
}
