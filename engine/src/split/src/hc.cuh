// The hyper-connection read (build_hc_mix) in one launch of H_NS * H_RG = 80 blocks' work, with two grid barriers
// (included by kernels.cu). The Q8_0 mixes run on int8 activations with dp4a, as llama.cpp's CUDA path quantizes a
// Q8_0 matmul's input to q8_1.
//   down:   block (slice s of 512 columns, row group): R' = R + bo * 2 sigmoid(inj / HC) for the slice, xs = R' * w_norm,
//           its square sums, xs as int8 per 32; partial dots of the slice for the group's rows (the down rows, then the
//           four inject rows in bf16 on xs itself). Then the block issues its up weights' loads.
//   reduce: (after the first barrier) one warp per 32 rows of lo and token: rs per stream from the slices' square sums,
//           lo = silu(rs-weighted sum of the slices' partials / HC) as int8 per 32; the inject rows likewise.
//   up:     (after the second barrier) block b = 32 columns: every stream's up row of each column . lo, then
//           mixed = mean_c xn_c * sigmoid(.), R <- R' when a write was folded in, mixed as q8_1 when asked.
// The barriers need every block of the grid resident at once: the grid is one block per SM, up to 80 (hc_prepare), and a
// block of a card with fewer SMs (a 72-SM PG500-216) takes the down and up parts of 80 / SMs of them in turn, each the
// same sums in the same order, so the same bits. Nothing else may run on the card during a read (the engine's
// second-stream branches fork after it). A barrier that waits too long sets bit 4 of err.
namespace {

// row groups of 96 rows: lo's quantization blocks (32 rows) never straddle two groups
constexpr int H_SL = 512, H_NS = D / H_SL, H_SPS = N / H_SL, H_RPG = 96;
constexpr int H_ROWS = LR + HC, H_RG = (H_ROWS + H_RPG - 1) / H_RPG;
static_assert(H_RPG % 32 == 0, "lo blocks inside a group");
constexpr int H_TPRD = 8, H_DT = (H_RPG * H_TPRD + 31) / 32 * 32, H_BLOCKS = H_NS * H_RG;
// up: 32 columns per block, H_TPRU lanes per column; lane b < LR / 32 takes lo's 32-value block b
constexpr int H_UPC = 32, H_TPRU = 16, H_UB = LR / 32;
static_assert(H_BLOCKS * H_UPC == N, "one up block per down block");
static_assert(H_UPC * H_TPRU <= H_DT && H_UB <= H_TPRU, "the up lanes");
// the grid barrier's counter runs modulo hc_bar_mod(g), a multiple of the grid size g, so every barrier's g arrivals
// stay in one generation [k * g, (k + 1) * g) across the wrap
__host__ __device__ constexpr unsigned hc_bar_mod(unsigned g) { return 0xffffffffu / g * g; }

struct HcArgs {
    float* R;
    const float* bo;
    const float* inj_prev;
    const float* w_norm;
    Q8S w_down;
    Q8S w_up;
    const uint16_t* w_inj;
    float eps;
    float* mixed;
    float* inject;
    float* part;   // [H_NS][T][H_ROWS]
    float* ssp;    // [T][H_NS]: the slices' square sums
    int8_t* loq;   // [T][LR]: lo as int8 per 32
    float* lod;    // [T][LR / 32]: their scales
    unsigned* bar;       // the grid barrier's counter (modulo hc_bar_mod(grid))
    unsigned* err;       // bit 4: a barrier timed out
    block_q8_1* q8;      // mixed as q8_1 too, or null
    int8_t* tq = nullptr;   // and its split twin, or null
    float* td = nullptr;
};

__device__ __forceinline__ float rprime(const HcArgs& a, int t, int c, int i) {
    float r = a.R[(size_t) t * D + c * N + i];
    if (a.bo) r = fmaf(a.bo[(size_t) t * N + i], 2.0f * sigm(a.inj_prev[t * HC + c] / (float) HC), r);
    return r;
}

// 8 int8 weights (uint2) . 8 int8 activations (two ints)
__device__ __forceinline__ int dot8i(const uint2 w, const int2 x) { return __dp4a((int) w.y, x.y, __dp4a((int) w.x, x.x, 0)); }

// one warp quantizes one 32-value block: lane i's value v -> q[i], the block's scale -> *d (lane 0)
__device__ __forceinline__ void q8_block(float v, int8_t* q, float* d) {
    const float amax = wmax(fabsf(v));
    const float sc = amax / 127.0f;
    q[threadIdx.x & 31] = amax == 0.0f ? 0 : (int8_t) roundf(v / sc);
    if ((threadIdx.x & 31) == 0) *d = sc;
}

// every block of the grid gets here before any goes on (the counter grows by the grid size g per barrier, modulo
// hc_bar_mod(g)). The block's last thread arrives and waits until the counter has left its barrier's generation: it is
// then 1 to 2 * g - 1 past the generation's start, as no block can pass the next barrier before this one does. A fence
// waits for the thread's own loads too, and that thread loads no up weights
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned* err, unsigned g) {
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) {
        __threadfence();
        const unsigned mod = hc_bar_mod(g);
        const unsigned old = atomicInc(bar, mod - 1u), base = old - old % g;
        const long long t0 = clock64();
        for (;;) {
            const unsigned cur = *(volatile unsigned*) bar;
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 2000000000LL) {
                atomicOr(err, 4u);
                break;
            }
            __nanosleep(64);
        }
        __threadfence();
    }
    __syncthreads();
}

// rs for token k, stream c: 1 / sqrt(mean of R'^2 over the stream + eps), from the slices' square sums
__device__ __forceinline__ float rs_of(const HcArgs& a, int k, int c) {
    float v = 0.f;
    for (int ss = 0; ss < H_SPS; ++ss) v += __ldcg(a.ssp + (size_t) k * H_NS + c * H_SPS + ss);
    return rsqrtf(v / (float) N + a.eps);
}

// the up part's arrays (after the second barrier) in the down part's xs (done before the first): 16 rows fit 48 KB
template <int T> struct HcUp {
    int8_t lq[T][LR];
    float ld[T][LR / 32];
    float rs[T][HC];
    float ms[T][H_UPC];
    float gs[T][HC][H_UPC];
};

// ONE: one grid barrier instead of two: after it every block makes the whole of lo itself (the same sums in the same
// order, so the same bits) from the slices' partials in L2, and block 0 the inject rows; ~T * 77 KB of L2 reads a block,
// so for small windows only
// WALK: the grid is short of H_BLOCKS and each block takes the shares vb = blockIdx.x + k * gridDim.x in turn; else
// vb = blockIdx.x alone, without the loops (the walk costs a register over the 79 of 80 SMs' form, and a stack slot at
// T = 15)
template <int T, bool ONE, bool WALK>
__global__ void __launch_bounds__(H_DT, 1) k_hc(HcArgs a) {
    static_assert(sizeof(HcUp<T>) <= sizeof(float) * T * H_SL && LR % 16 == 0, "the up part's arrays inside xs, aligned");
    __shared__ __align__(16) float xs[T][H_SL];
    __shared__ __align__(16) int8_t xq[T][H_SL];
    __shared__ float xd[T][H_SL / 32];
    __shared__ float red[T][H_DT / 32];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = WALK ? gridDim.x : (unsigned) H_BLOCKS;
    // ---------------- down, for each of the block's shares vb
    int vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) __syncthreads();   // the last share's dots are done with xs / xq / xd
    const int s = vb / H_RG, grp = vb % H_RG;
    const int col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    // thread t < H_SL takes column t of every row, the rows' loads side by side (a row at a time, each cost a memory
    // latency: T of them on the group-0 blocks, which the others then waited for at the first barrier)
    static_assert(H_SL <= H_DT, "a thread per column");
    {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xs[k][t] = r[k] * wn;
        }
        if (grp == 0) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[k][warp] = v;
            }
        }
    }
    __syncthreads();
    if (grp == 0 && t < T) {
        float v = 0.f;
        for (int w = 0; w < H_DT / 32; ++w) v += red[t][w];
        a.ssp[(size_t) t * H_NS + s] = v;
    }
    for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
        const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
        q8_block(xs[k][blk * 32 + lane], &xq[k][blk * 32], &xd[k][blk]);
    }
    __syncthreads();
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, row = grp * H_RPG + t / H_TPRD;
        const int nrows = a.w_inj ? H_ROWS : LR;
        const bool live = t / H_TPRD < H_RPG && row < nrows;
        const int rr = live ? row : 0;
        // the thread's weights to registers, then one pass per row t (rolled: unrolled over T the kernel is tens of KB
        // of code, fetched cold at every launch)
        if (rr < LR) {
            const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            uint2 u[NQ];
            float sc[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                u[q] = __ldg(w2 + q * H_TPRD + j);
                sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
            }
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    acc = fmaf(sc[q] * xd[k][ch / 4], (float) dot8i(u[q], *reinterpret_cast<const int2*>(&xq[k][ch * 8])), acc);
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
            uint4 u[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) u[q] = __ldg(w4 + q * H_TPRD + j);
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ch * 8 + 4]);
                    acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                           bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
    // the up weights of share vb's 32 columns: lane uj < H_UB of column udd takes block uj of each stream's row. The
    // block's first share's are in flight through the reduction (nothing reads them before the barrier, so nothing
    // waits for them); a later share's load after the last share's up part
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    const auto load_up = [&](int vb) {
        if (ulive)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const size_t urow = (size_t) cc * N + vb * H_UPC + udd;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
                wq[cc][0] = __ldg(wp);
                wq[cc][1] = __ldg(wp + 1);
                wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
            }
    };
    load_up(blockIdx.x);
    grid_sync(a.bar, a.err, grid);
    if constexpr (ONE) {
        // ---------------- reduce, in every block: rs, then lo per (token k, lo block b) a warp into lq / ld
        if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &lq[k][r & ~31], &ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        __syncthreads();
    } else {
    // ---------------- reduce: item (token k, lo block b) per warp, then each token's inject rows
    {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = blockIdx.x * (H_DT / 32) + warp; it < ITEMS; it += grid * (H_DT / 32)) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            // every lane runs the same path (q8_block shuffles across the warp); only an inject item's first HC lanes
            // have a row
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
        }
    }
    grid_sync(a.bar, a.err, grid);
    // ---------------- up
    if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
    for (int e = t; e < T * LR / 4; e += H_DT) reinterpret_cast<int*>(&lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += H_DT) ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();
    }
    // ---------------- up, share vb = 32 columns b
    vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) {
        __syncthreads();   // the last share is done with gs / ms
        load_up(vb);
    }
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
    // one pass per row k, rolled (see the down part): the lane's block of lo against its block of each stream's row
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = __dp4a((int) w0.x, x0.x, 0);
            sacc = __dp4a((int) w0.y, x0.y, sacc);
            sacc = __dp4a((int) w0.z, x0.z, sacc);
            sacc = __dp4a((int) w0.w, x0.w, sacc);
            sacc = __dp4a((int) w1.x, x1.x, sacc);
            sacc = __dp4a((int) w1.y, x1.y, sacc);
            sacc = __dp4a((int) w1.z, x1.z, sacc);
            sacc = __dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];   // the sigmoid below, once per element on
        }                                                                      // every lane (here a warp issued it for 2)
    }
    __syncthreads();
    // item (k, c, col): this block's 32 columns of stream c, row k, coalesced along the columns
    const int b = vb;
    for (int e = t; e < T * HC * H_UPC; e += H_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = rprime(a, k, cc, dc);
        if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += H_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }
    if (!a.q8) continue;
    __syncthreads();
    static_assert(H_UPC == 32, "one q8_1 block per token per up block");
    if (warp < T) {
        const float xi = ms[warp][lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        block_q8_1& yq = a.q8[(size_t) warp * (N / 32) + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        yq.qs[lane] = qv;
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) warp * N + b * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) warp * (N / 32) + b] = __half2float(__float2half(dq));
        }
    }
    } while (WALK && (vb += grid) < H_BLOCKS);
}

// one: k_hc's one-barrier form (built for windows of up to 8 rows); grid: the card's, from hc_prepare
template <int T> void hc_launch(const HcArgs& a, cudaStream_t st, bool one, int grid) {
    if constexpr (T <= 8) {
        if (one) {
            if (grid < H_BLOCKS) k_hc<T, true, true><<<grid, H_DT, 0, st>>>(a);
            else k_hc<T, true, false><<<grid, H_DT, 0, st>>>(a);
            return;
        }
    }
    if (grid < H_BLOCKS) k_hc<T, false, true><<<grid, H_DT, 0, st>>>(a);
    else k_hc<T, false, false><<<grid, H_DT, 0, st>>>(a);
}


// Lossless coalesced uint4-staged m16n8k32 INT8 Tensor Core hc_read (sm_80+, zero grid barriers).
#if !FNX_HIP && FNX_ARCH >= 80
__device__ __forceinline__ void hc_mma_m16n8k32_s8(int& d0, int& d1, int& d2, int& d3,
                                                    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1,
                                                    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Kernel 1: R_prime update, exact stream RMS rs[T][4], q8 quantization of xs -> (xq, xd),
// and exact FP32 w_inj partial dots (when w_inj != nullptr) while xs is already in registers!
__global__ void __launch_bounds__(256)
k_hc_prep_tc(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj_prev,
             const float* __restrict__ w_norm, const uint16_t* __restrict__ w_inj, float eps,
             int8_t* __restrict__ xq, float* __restrict__ xd, float* __restrict__ rs_out,
             float* __restrict__ inj_part, int T) {
    const int cc = blockIdx.x, t = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* rrow = R + (size_t) t * D + cc * N;
    const float* brow = bo ? bo + (size_t) t * N : nullptr;
    const float* wnr = w_norm + cc * N;
    const float gate = bo ? 2.0f * sigm(inj_prev[t * HC + cc] / (float) HC) : 0.f;
    int8_t* xqr = xq + (size_t) t * D + cc * N;
    float* xdr = xd + (size_t) t * (D / 32) + cc * (N / 32);

    float ss = 0.f;
    float inj_acc[HC] = {};
    for (int blk = warp; blk < N / 32; blk += 8) {
        const int i = blk * 32 + lane;
        float r = rrow[i];
        if (brow) { r = fmaf(brow[i], gate, r); rrow[i] = r; }
        ss = fmaf(r, r, ss);
        const float x = r * wnr[i];
        if (w_inj) {
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float wv = bf(__ldg(w_inj + (size_t) c * D + cc * N + i));
                inj_acc[c] = fmaf(wv, x, inj_acc[c]);
            }
        }
        const float amax = wmax(fabsf(x));
        const float sc = amax / 127.0f;
        xqr[i] = amax == 0.f ? 0 : (int8_t) roundf(x / sc);
        if (lane == 0) xdr[blk] = sc;
    }
    __shared__ float sh[8];
    __shared__ float shi[HC][8];
    ss = wsum(ss);
    if (lane == 0) sh[warp] = ss;
    if (w_inj) {
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float v = wsum(inj_acc[c]);
            if (lane == 0) shi[c][warp] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sh[w];
        const float rs = rsqrtf(tot / (float) N + eps);
        rs_out[t * HC + cc] = rs;
        if (w_inj) {
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float s = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) s += shi[c][w];
                inj_part[((size_t) cc * T + t) * HC + c] = s * rs;
            }
        }
    }
}

// Kernel 2: Coalesced 128-byte uint4-staged m16n8k32 INT8 TC hc_down
template <int NT>
__global__ void __launch_bounds__(128, 4)
k_hc_down_mma(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
              const int8_t* __restrict__ xq, const float* __restrict__ xd,
              const float* __restrict__ rs, float* __restrict__ lo_part, int T) {
    const int m_tile = blockIdx.x, cc = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, gtid = lane & 3;
    const int m0 = m_tile * 16;

    __shared__ __align__(16) int8_t sw[4][16][128];
    __shared__ uint16_t swd[4][16][4];
    __shared__ __align__(16) int8_t sx[4][NT * 8][128];
    __shared__ float sxd[4][NT * 8][4];

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

    const int ld_r = lane >> 3, ld_c = lane & 7;
    const int kb0 = cc * (N / 32) + warp * (N / 32 / 4);
    const int nsteps = (N / 32 / 4) / 4;

    for (int step = 0; step < nsteps; ++step) {
        const int kb_base = kb0 + step * 4;
        const int kcol = kb_base * 32;
#pragma unroll
        for (int r0 = 0; r0 < 16; r0 += 4) {
            const int r = r0 + ld_r;
            *reinterpret_cast<uint4*>(&sw[warp][r][ld_c * 16]) =
                __ldg(reinterpret_cast<const uint4*>(wq + (size_t) (m0 + r) * D + kcol + ld_c * 16));
        }
        {
            const int sr = lane >> 1, sc = (lane & 1) * 2;
            *reinterpret_cast<uint32_t*>(&swd[warp][sr][sc]) =
                __ldg(reinterpret_cast<const uint32_t*>(wd + (size_t) (m0 + sr) * (D / 32) + kb_base + sc));
        }
        for (int r0 = 0; r0 < T; r0 += 4) {
            const int r = r0 + ld_r;
            if (r < T) {
                *reinterpret_cast<uint4*>(&sx[warp][r][ld_c * 16]) =
                    *reinterpret_cast<const uint4*>(xq + (size_t) r * D + kcol + ld_c * 16);
                if (ld_c < 4) sxd[warp][r][ld_c] = xd[(size_t) r * (D / 32) + kb_base + ld_c];
            }
        }
        __syncwarp();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int off = s * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid][off + 4 * gtid]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid + 8][off + 4 * gtid]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid][off + 16 + 4 * gtid]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid + 8][off + 16 + 4 * gtid]);
            const float wd0 = f16(swd[warp][gid][s]);
            const float wd1 = f16(swd[warp][gid + 8][s]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tr = nt * 8 + gid;
                uint32_t b0 = 0, b1 = 0;
                if (tr < T) {
                    b0 = *reinterpret_cast<const uint32_t*>(&sx[warp][tr][off + 4 * gtid]);
                    b1 = *reinterpret_cast<const uint32_t*>(&sx[warp][tr][off + 16 + 4 * gtid]);
                }
                int d0, d1, d2, d3;
                hc_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                const int tc0 = nt * 8 + 2 * gtid, tc1 = tc0 + 1;
                const float xd0 = tc0 < T ? sxd[warp][tc0][s] : 0.f;
                const float xd1 = tc1 < T ? sxd[warp][tc1][s] : 0.f;
                acc[nt][0] = fmaf(wd0 * xd0, (float) d0, acc[nt][0]);
                acc[nt][1] = fmaf(wd0 * xd1, (float) d1, acc[nt][1]);
                acc[nt][2] = fmaf(wd1 * xd0, (float) d2, acc[nt][2]);
                acc[nt][3] = fmaf(wd1 * xd1, (float) d3, acc[nt][3]);
            }
        }
        __syncwarp();
    }

    __shared__ float sm[4][16][NT * 8];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sm[warp][gid][nt * 8 + 2 * gtid] = acc[nt][0];
        sm[warp][gid][nt * 8 + 2 * gtid + 1] = acc[nt][1];
        sm[warp][gid + 8][nt * 8 + 2 * gtid] = acc[nt][2];
        sm[warp][gid + 8][nt * 8 + 2 * gtid + 1] = acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * T; idx += 128) {
        const int r = idx % 16, tk = idx / 16;
        const float sum = sm[0][r][tk] + sm[1][r][tk] + sm[2][r][tk] + sm[3][r][tk];
        lo_part[((size_t) cc * T + tk) * LR + m0 + r] = sum * rs[tk * HC + cc];
    }
}

// Kernel 2b: reduce 4 streams of lo_part -> silu(sum/4) -> q8 (loq, lod), plus inject_out reduction
__global__ void __launch_bounds__(32)
k_hc_lo_q8(const float* __restrict__ lo_part, const float* __restrict__ inj_part,
           int8_t* __restrict__ loq, float* __restrict__ lod, float* __restrict__ inject_out, int T) {
    const int blk = blockIdx.x, tk = blockIdx.y, lane = threadIdx.x;
    const int r = blk * 32 + lane;
    float s = 0.f;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) s += lo_part[((size_t) cc * T + tk) * LR + r];
    const float v = silu_(s / (float) HC);
    const float amax = wmax(fabsf(v));
    const float sc = amax / 127.0f;
    loq[tk * LR + r] = amax == 0.f ? 0 : (int8_t) roundf(v / sc);
    if (lane == 0) lod[tk * (LR / 32) + blk] = sc;
    if (blk == 0 && inject_out && lane < HC) {
        float is = 0.f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) is += inj_part[((size_t) cc * T + tk) * HC + lane];
        inject_out[tk * HC + lane] = is;
    }
}

// Kernel 3: Coalesced uint4-staged m16n8k32 INT8 TC hc_up + fused mix + q8_1 & split-twin quantization!
template <int NT>
__global__ void __launch_bounds__(128, 2)
k_hc_up_mma(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
            const int8_t* __restrict__ loq, const float* __restrict__ lod,
            const float* __restrict__ R, const float* __restrict__ w_norm, const float* __restrict__ rs,
            float* __restrict__ mixed, block_q8_1* __restrict__ q8,
            int8_t* __restrict__ tq, float* __restrict__ td, int T) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int cc = warp, gid = lane >> 2, gtid = lane & 3;
    const int col0 = b * 32;

    __shared__ __align__(16) int8_t slo[NT * 8][LR];
    __shared__ float slod[NT * 8][LR / 32];
    for (int idx = tid; idx < T * (LR / 16); idx += 128)
        reinterpret_cast<uint4*>(&slo[0][0])[idx] = reinterpret_cast<const uint4*>(loq)[idx];
    for (int idx = tid; idx < T * (LR / 32); idx += 128)
        (&slod[0][0])[idx] = lod[idx];
    __syncthreads();

    union UpSmem { int8_t sw[4][16][LR]; float sm[4][NT * 8][32]; };
    __shared__ __align__(16) UpSmem usm;
    auto& sw = usm.sw;
    auto& sm = usm.sm;
    __shared__ uint16_t swd[4][16][LR / 32];

    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int m0 = cc * N + col0 + mt * 16;
        const uint4* wsrc = reinterpret_cast<const uint4*>(wq + (size_t) m0 * LR);
        uint4* wdst = reinterpret_cast<uint4*>(&sw[warp][0][0]);
#pragma unroll
        for (int q = 0; q < (LR / 32); ++q) wdst[q * 32 + lane] = __ldg(wsrc + q * 32 + lane);
        const uint32_t* dsrc = reinterpret_cast<const uint32_t*>(wd + (size_t) m0 * (LR / 32));
        uint32_t* ddst = reinterpret_cast<uint32_t*>(&swd[warp][0][0]);
        for (int q = lane; q < 16 * (LR / 32) / 2; q += 32) ddst[q] = __ldg(dsrc + q);
        __syncwarp();
#pragma unroll
        for (int kb = 0; kb < LR / 32; ++kb) {
            const int off = kb * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid][off + 4 * gtid]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid + 8][off + 4 * gtid]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid][off + 16 + 4 * gtid]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sw[warp][gid + 8][off + 16 + 4 * gtid]);
            const float wd0 = f16(swd[warp][gid][kb]);
            const float wd1 = f16(swd[warp][gid + 8][kb]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tr = nt * 8 + gid;
                uint32_t b0 = 0, b1 = 0;
                if (tr < T) {
                    b0 = *reinterpret_cast<const uint32_t*>(&slo[tr][off + 4 * gtid]);
                    b1 = *reinterpret_cast<const uint32_t*>(&slo[tr][off + 16 + 4 * gtid]);
                }
                int d0, d1, d2, d3;
                hc_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                const int tc0 = nt * 8 + 2 * gtid, tc1 = tc0 + 1;
                const float ld0 = tc0 < T ? slod[tc0][kb] : 0.f;
                const float ld1 = tc1 < T ? slod[tc1][kb] : 0.f;
                acc[mt][nt][0] = fmaf(wd0 * ld0, (float) d0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(wd0 * ld1, (float) d1, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(wd1 * ld0, (float) d2, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(wd1 * ld1, (float) d3, acc[mt][nt][3]);
            }
        }
        __syncwarp();
    }

    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int c0 = mt * 16 + gid, c1 = c0 + 8;
        const float wn0 = w_norm[cc * N + col0 + c0];
        const float wn1 = w_norm[cc * N + col0 + c1];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int tk0 = nt * 8 + 2 * gtid, tk1 = tk0 + 1;
            if (tk0 < T) {
                const float rsc = rs[tk0 * HC + cc];
                sm[cc][tk0][c0] = sigm(acc[mt][nt][0]) * R[(size_t) tk0 * D + cc * N + col0 + c0] * wn0 * rsc;
                sm[cc][tk0][c1] = sigm(acc[mt][nt][2]) * R[(size_t) tk0 * D + cc * N + col0 + c1] * wn1 * rsc;
            }
            if (tk1 < T) {
                const float rsc = rs[tk1 * HC + cc];
                sm[cc][tk1][c0] = sigm(acc[mt][nt][1]) * R[(size_t) tk1 * D + cc * N + col0 + c0] * wn0 * rsc;
                sm[cc][tk1][c1] = sigm(acc[mt][nt][3]) * R[(size_t) tk1 * D + cc * N + col0 + c1] * wn1 * rsc;
            }
        }
    }
    __syncthreads();

    // Each warp reduces one token's 32 columns -> mixed + fused q8_1 & split twin!
    for (int tk = warp; tk < T; tk += 4) {
        const float val = (sm[0][tk][lane] + sm[1][tk][lane] + sm[2][tk][lane] + sm[3][tk][lane]) * (1.0f / (float) HC);
        mixed[(size_t) tk * N + col0 + lane] = val;
        if (q8) {
            const float amax = wmax(fabsf(val)), smv = wsum(val);
            const float d = amax / 127.0f;
            const int8_t qv = amax == 0.f ? 0 : (int8_t) roundf(val / d);
            block_q8_1& y = q8[(size_t) tk * (N / 32) + b];
            y.qs[lane] = qv;
            if (lane == 0) y.ds = make_half2(__float2half(d), __float2half(smv));
            if (tq) {
                tq[(size_t) tk * N + col0 + lane] = qv;
                if (lane == 0) td[(size_t) tk * (N / 32) + b] = __half2float(__float2half(d));
            }
        }
    }
}

void hc_read_tc_launch(const HcArgs& a, float* scratch, int T, cudaStream_t s) {
    // Partition scratch (hc_scratch_floats(MAXT) >= 210881 floats at MAXT=32; we need <= 136640 floats)
    float* p = scratch;
    int8_t* xq = reinterpret_cast<int8_t*>(p); p += (size_t) T * D / 4;
    float* xd = p; p += (size_t) T * (D / 32);
    float* rs = p; p += (size_t) T * HC;
    float* lo_part = p; p += (size_t) HC * T * LR;
    float* inj_part = p; p += (size_t) HC * T * HC;
    int8_t* loq = reinterpret_cast<int8_t*>(p); p += (size_t) T * LR / 4;
    float* lod = p;

    k_hc_prep_tc<<<dim3(HC, T), 256, 0, s>>>(a.R, a.bo, a.inj_prev, a.w_norm, a.w_inj, a.eps, xq, xd, rs, inj_part, T);
    if (T <= 8) {
        k_hc_down_mma<1><<<dim3(LR / 16, HC), 128, 0, s>>>(a.w_down.q, a.w_down.d, xq, xd, rs, lo_part, T);
        k_hc_lo_q8<<<dim3(LR / 32, T), 32, 0, s>>>(lo_part, inj_part, loq, lod, a.w_inj ? a.inject : nullptr, T);
        k_hc_up_mma<1><<<N / 32, 128, 0, s>>>(a.w_up.q, a.w_up.d, loq, lod, a.R, a.w_norm, rs, a.mixed, a.q8, a.tq, a.td, T);
    } else if (T <= 16) {
        k_hc_down_mma<2><<<dim3(LR / 16, HC), 128, 0, s>>>(a.w_down.q, a.w_down.d, xq, xd, rs, lo_part, T);
        k_hc_lo_q8<<<dim3(LR / 32, T), 32, 0, s>>>(lo_part, inj_part, loq, lod, a.w_inj ? a.inject : nullptr, T);
        k_hc_up_mma<2><<<N / 32, 128, 0, s>>>(a.w_up.q, a.w_up.d, loq, lod, a.R, a.w_norm, rs, a.mixed, a.q8, a.tq, a.td, T);
    } else {
        k_hc_down_mma<4><<<dim3(LR / 16, HC), 128, 0, s>>>(a.w_down.q, a.w_down.d, xq, xd, rs, lo_part, T);
        k_hc_lo_q8<<<dim3(LR / 32, T), 32, 0, s>>>(lo_part, inj_part, loq, lod, a.w_inj ? a.inject : nullptr, T);
        k_hc_up_mma<4><<<N / 32, 128, 0, s>>>(a.w_up.q, a.w_up.d, loq, lod, a.R, a.w_norm, rs, a.mixed, a.q8, a.tq, a.td, T);
    }
}
#endif

}  // namespace
