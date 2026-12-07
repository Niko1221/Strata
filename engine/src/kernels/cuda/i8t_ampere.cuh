// src/kernels/cuda/i8t_ampere.cuh - the sm_80+ int8 tensor-core form of the int8 expert kernels (tile code 6): the same products as i8_kernel, on mma.sync
// m16n8k32 s8.  Included by i8_expert.cuh (inside iq_kernels.cu's anonymous namespace) after i8h_volta.cuh; it uses the tile kernels' decode (i8_load /
// i8_pack / i8_convert), their activation image and their tile tables.  CUDA only; the device code is sm_80+'s, every other architecture compiles a trap.
//
// Why.  Layers whose formats the fused kernels of moe_fused_iq.cu do not take (the K-quant packs of Qwen4-35B-A3B) run their prompt experts on the dp4a tile
// kernels, which leave an RTX 30 card's tensor pipe idle.
//
// Exact, by construction (the argument of i8h_volta.cuh, with integer products).  The weights' int8 codes and the activations' int8 codes go to the int8
// mma, which sums each 32-value sub-block exactly in int32 (a fresh accumulator per sub-block).  The accumulator starts at 0x4B400000 (the bits of 1.5 * 2^23)
// and every sub-block sum s satisfies |s| <= 32 * 127 * 127 < 2^22, so as_float(D) - 1.5 * 2^23 is s, exactly, with one float subtraction (no int-to-float
// conversion, a quarter-rate pipe).  The epilogue then does what the dp4a kernels do with their integer sums, in the same order: t = s m (or s), acc =
// fmaf(t, base * d_x, acc), and for the formats with a minimum acc = fmaf(min, d_x * sum(a), acc), sub-block after sub-block.  t is an integer below 2^24 (the
// dp4a kernels' own bound: IQ4_XS 516,128 x 32 < 2^24), so the float product s * m is the same number as the dp4a kernels' int product: the output is
// bit-identical to i8_kernel's.  Q6_K has two scales per sub-block: its 16-value
// halves run on an m16n8k16 mma each, and the two integer products are summed as the dp4a kernels do.  The other two-scale formats keep the other tiles.
//
// Shape (as i8h_volta.cuh).  A block of 256 threads (8 warps) owns 64 weight rows (gate/up: 32 gate + the same 32 up features) x 64 entries of one expert, K in
// stages of 128 values (4 sub-blocks).  Warp w: rows 16 (w % 4) .. +16 (one m16 tile), entries 32 (w / 4) .. +32 (four n8 tiles).  int8 operands in shared
// memory, K-contiguous rows of 32 + 4 words (conflict-free 32-bit fragment loads); one buffer, the next stage's raw bytes held in registers meanwhile.
//
// The m16n8k32 fragments (PTX ISA, mma.m16n8k32 .row.col, s8 inputs, s32 accumulators), g = lane / 4, q = lane % 4: A a0 = row g, k 4q..4q+3; a1 = row g + 8,
// the same k; a2 / a3 = the same rows, k + 16.  B b0 = column (entry) g, k 4q..4q+3; b1 = k + 16.  D d0, d1 = row g, columns 2q, 2q + 1; d2, d3 = row g + 8.
#pragma once

constexpr int I8T_BM = 64;    // entries of a tile
constexpr int I8T_LD = 36;    // words per shared row: 32 (128 int8 codes) + 4 (bank spread)
constexpr int I8T_RS = 20;    // words per row of the scale records: 4 sub-blocks x {float m0, float -1.5 * 2^23 * m0, base, min} + 4 (the
                              // epilogue's 8 rows of a warp then fall on 8 different 4-bank groups: no conflict on its uint4 loads)
constexpr int I8T_DS = 72;    // floats per sub-block row of the activation scales: 64 entries + 8 (store_a's 4 sub-blocks of a lane group
                              // fall on different banks)
// formats of the sm_80+ form: the one-scale decodes (the minimum formats included), and Q6_K (14), whose two 16-value halves of a sub-block each have
// their own integer scale: it runs each half on an m16n8k16 mma and sums the two integer products as the dp4a kernels do
__host__ __device__ constexpr bool i8t_type(int t) { return (!i8_two_scales(t) || t == 14) && (i8_gu_type(t) || i8_d_type(t)); }

template <int T>
struct I8TSmem {
    static constexpr int GW = i8_gg_type(T) ? 0 : (i8_grid_words(T) + 3) / 4 * 4;   // a big grid is read from global memory (as I8Smem's GG)
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 64 * I8T_LD, SZ_A = I8T_BM * I8T_LD;                 // words
    static constexpr int SZ_R = 64 * I8T_RS, SZ_D = I8T_DS * 4, SZ_S = i8_min_type(T) ? I8T_DS * 4 : 0;
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + SZ_W, o_r = o_a + SZ_A, o_d = o_r + SZ_R, o_s = o_d + SZ_D, o_src = o_s + SZ_S,
                         total = (o_src + I8T_BM + 3) / 4 * 4;
    static constexpr size_t bytes = (size_t) total * 4;
    static_assert(64 * 65 <= SZ_W + SZ_A, "i8t: the gate/up epilogue's 64 x 65 floats must fit the operand buffers");
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// four 8 x 16-byte matrices from shared memory (each lane gives one row address): lane (g, q) gets row g, bytes 4q..4q+3 of each, which is the
// m16n8k32 s8 fragment layout (A: rows g / g + 8 x k halves; B: entries g x k halves), so it replaces 4 scalar fragment loads with one instruction
__device__ __forceinline__ void i8t_ldm4(uint32_t (&r)[4], const uint32_t* p) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// d = a . b + c with c the same int in all four accumulators (the 1.5 * 2^23 offset): c is a separate operand, so no accumulator is set
// before each mma.  Not volatile: a register-only instruction, free to schedule.
__device__ __forceinline__ void i8t_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c));
}
// one 16-value half: A rows 0-7 / 8-15 of k 0-15 (a0, a1), B k 0-15 of an n8 tile (b), C zero: the exact integer sum of the 16 products
__device__ __forceinline__ void i8t_mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}
#endif

template <int T, bool GU>
__global__ void __launch_bounds__(I8_NT, 2)
i8t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
           block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using SM = I8TSmem<T>;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_a = smem + SM::o_a;
    uint32_t* const s_r = smem + SM::o_r;
    float* const s_ad = (float*) (smem + SM::o_d);
    float* const s_as = (float*) (smem + SM::o_s);   // the minimum formats only: d_x * the sum of the 32 activation codes, per (sub-block, entry)
    int* const s_src = (int*) (smem + SM::o_src);
    const uint32_t* const grid_rd = i8_gg_type(T) ? i8_grid_src<T>() : s_grid;

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * I8T_BM;
    const int e_hi = min(grp_start[g + 1], e_lo + I8T_BM);
    const int nv = e_hi - e_lo;
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / I8_KS;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if constexpr (i8_grid_words(T) > 4 && !i8_gg_type(T)) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += I8_NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {   // as i8_kernel's table
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < I8T_BM) s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    __syncthreads();

    // decode thread: row wr of the tile, sub-block wp of the stage (as i8_kernel); activation thread: q8_1 block (tid & 3) of entry (tid >> 2)
    const int wr = tid >> 2, wp = tid & 3;
    uint32_t row_off;
    if constexpr (GU) row_off = (uint32_t) ((wr >= 32 ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 32 + (wr & 31)) * wrb);
    else row_off = (uint32_t) (L.down_off + (size_t) (blockIdx.y * 64 + wr) * wrb);
    const I8Off woff = i8_offs<T>(row_off, wp);
    I8P const abase = I8_GPTR(A);
    uint32_t a_vo;
    {
        const int src = s_src[tid >> 2];
        a_vo = (uint32_t) ((size_t) (src >= 0 ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) (tid & 3) * 36);
    }
    auto store_w = [&](int st, const uint32_t (&r)[I8NR<T>]) {
        uint32_t q[8], w[I8NW<T>];
        int m0, m1;
        float base, minv = 0.0f;
        const int ibs = (st * 4 + wp) & 7;
        i8_pack<T>(r, ibs, w);
        i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ibs, &minv);
        uint4* dst = (uint4*) (s_w + wr * I8T_LD + wp * 8);
        dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
        dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
        // m0 as a float and -1.5 * 2^23 * m0, so the epilogue removes the accumulator's offset and applies m0 in one FFMA (m1: one-scale
        // formats only here).  Both are exact because m0 is a small integer: |m0| <= 64 in the one-scale formats of i8t_pair (Q5_K as Q4_K, IQ3_S below both; IQ4_XS ls - 32 in
        // [-32, 31], Q4_K's 6-bit scales 0..63); exact needs |m0| < 2^22, so a format with wider integer scales must recheck this.
        if constexpr (i8_two_scales(T)) {   // Q6_K: the two integer scales, as the dp4a kernels' record (their epilogue is integer)
            *(uint4*) (s_r + wr * I8T_RS + wp * 4) = make_uint4((uint32_t) m0, (uint32_t) m1, __float_as_uint(base), __float_as_uint(minv));
        } else {
            (void) m1;
            const float m0f = (float) m0;
            *(uint4*) (s_r + wr * I8T_RS + wp * 4) =
                make_uint4(__float_as_uint(m0f), __float_as_uint(-12582912.0f * m0f), __float_as_uint(base), __float_as_uint(minv));
        }
    };
    auto store_a = [&](const uint32_t (&ar)[9]) {
        uint4* d = (uint4*) (s_a + (tid >> 2) * I8T_LD + (tid & 3) * 8);
        d[0] = make_uint4(ar[1], ar[2], ar[3], ar[4]);
        d[1] = make_uint4(ar[5], ar[6], ar[7], ar[8]);
        s_ad[(tid & 3) * I8T_DS + (tid >> 2)] = __uint_as_float(ar[0]);   // [sub-block][entry]: a lane's two adjacent entries in one 8-byte load
        if constexpr (i8_min_type(T)) {   // d_x * the sum of the block's 32 codes (exact integer sum, then one float multiply: i8_kernel's store_a)
            int sum = ggml_cuda_dp4a((int) ar[1], 0x01010101, 0);
#pragma unroll
            for (int k = 2; k < 9; ++k) sum = ggml_cuda_dp4a((int) ar[k], 0x01010101, sum);
            s_as[(tid & 3) * I8T_DS + (tid >> 2)] = __uint_as_float(ar[0]) * (float) sum;
        }
    };

    const int lane = tid & 31, warp = tid >> 5;
    const int gq = lane >> 2, tq = lane & 3;
    const int r0 = 16 * (warp & 3);    // the warp's 16 rows
    const int c0 = 32 * (warp >> 2);   // its 32 entries (four n8 tiles)
    const int ntiles = min(4, max(0, (nv - c0 + 7) >> 3));   // n8 tiles of the warp that hold an entry (uniform per warp)
    // ldmatrix row addresses (lane l: matrix l / 8, row l % 8).  A: matrices {rows 0-7, 8-15} x {k 0-15, 16-31} = a0..a3.  B, two n8 tiles a load:
    // {tile n k 0-15, tile n k 16-31, tile n + 1 k 0-15, tile n + 1 k 16-31} = b0 / b1 of tile n, b0 / b1 of tile n + 1
    const uint32_t* const a_ld = s_w + (r0 + (lane & 7) + 8 * ((lane >> 3) & 1)) * I8T_LD + ((lane >> 4) & 1) * 4;
    const uint32_t* const b_ld = s_a + (c0 + (lane & 7) + 8 * ((lane >> 4) & 1)) * I8T_LD + ((lane >> 3) & 1) * 4;
    float acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
    i8_load<T>(blob, woff, 0, wraw);
    {
        I8P p = abase + a_vo;
#pragma unroll
        for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
    }
    store_w(0, wraw);
    store_a(ar);
    __syncthreads();
    for (int st = 0; st < ns; ++st) {
        if (st + 1 < ns) {   // the next stage's raw bytes into registers while this one computes
            i8_load<T>(blob, woff, st + 1, wraw);
            I8P p = abase + (size_t) (st + 1) * 144 + a_vo;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
        // a warp whose 32 entries all lie past nv (the second half of a tile of at most 32 entries) has no product anyone reads:
        // it skips the stage's loads and mmas (uniform per warp, no barrier inside), its accumulators stay 0 and are never read
        if (ntiles > 0)
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            uint32_t af[4], bf01[4], bf23[4];
            i8t_ldm4(af, a_ld + blk * 8);
            i8t_ldm4(bf01, b_ld + blk * 8);                       // tiles 0, 1 (the rows past nv hold stale codes: their products are not used)
            i8t_ldm4(bf23, b_ld + blk * 8 + 16 * I8T_LD);         // tiles 2, 3
            const uint32_t bq[4][2] = {{bf01[0], bf01[1]}, {bf01[2], bf01[3]}, {bf23[0], bf23[1]}, {bf23[2], bf23[3]}};
            // all four n8 tiles, unpredicated: no branch or warp sync around each mma.  Never out of bounds: a tile past nv reads
            // rows c0 .. c0 + 31 of s_a, which always holds I8T_BM = 64 rows (stale codes past nv, never written from or to global
            // memory); its products are skipped below (n >= ntiles), the down store is masked by col < nv and the gate/up epilogue
            // reads only entries el < nv of F
            int d[4][4], d1[4][4];   // (d1: the second 16-value half's sums, Q6_K only)
            if constexpr (i8_two_scales(T)) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    i8t_mma16(d[n], af[0], af[1], bq[n][0]);    // k 0-15: s0
                    i8t_mma16(d1[n], af[2], af[3], bq[n][1]);   // k 16-31: s1
                }
            } else {
                (void) d1;
#pragma unroll
                for (int n = 0; n < 4; ++n) i8t_mma(d[n], af, bq[n][0], bq[n][1], 0x4B400000);
            }
            // epilogue of the sub-block: the dp4a kernels' arithmetic on the same integers, in the same order
            const uint4 rc0 = *(const uint4*) (s_r + (r0 + gq) * I8T_RS + blk * 4);       // row g
            const uint4 rc1 = *(const uint4*) (s_r + (r0 + gq + 8) * I8T_RS + blk * 4);   // row g + 8
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                if (n >= ntiles) break;   // uniform per warp
                const int ent0 = c0 + 8 * n + 2 * tq;                     // even: the pair ent0, ent0 + 1 in one 8-byte load
                const float2 ad2 = *(const float2*) (s_ad + blk * I8T_DS + ent0);
                float2 as2 = make_float2(0.0f, 0.0f);
                if constexpr (i8_min_type(T)) as2 = *(const float2*) (s_as + blk * I8T_DS + ent0);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 rc = i < 2 ? rc0 : rc1;
                    const float ax = (i & 1) ? ad2.y : ad2.x;
                    // Explicit round-to-nearest intrinsics: no compiler contraction can fold these into another FFMA, so the
                    // sequence is the dp4a kernels' (FMUL rc.z * ax, FFMA t, FFMA min) and the result bits are theirs.
                    // t = the sub-block sum s times m0, rounded once.  The accumulator holds 1.5 * 2^23 + s as a float, so
                    // fma(acc, m0, -1.5 * 2^23 * m0) rounds the exact value s * m0 once: the bits of fsub (exact) then fmul,
                    // in one instruction.  The dp4a kernels' int product is that value, exactly (an integer below 2^24).
                    float t;
                    if constexpr (i8_two_scales(T))   // the dp4a kernels' integer t = s1 m1 + s0 m0 (|s m| < 2^23: exact), converted once
                        t = (float) (__mul24(d1[n][i], (int) rc.y) + __mul24(d[n][i], (int) rc.x));
                    else if constexpr (i8_unit_scale(T)) t = __fsub_rn(__int_as_float(d[n][i]), 12582912.0f);   // the exact sub-block sum
                    else t = __fmaf_rn(__int_as_float(d[n][i]), __uint_as_float(rc.x), __uint_as_float(rc.y));
                    acc[n][i] = __fmaf_rn(t, __fmul_rn(__uint_as_float(rc.z), ax), acc[n][i]);
                    if constexpr (i8_min_type(T)) acc[n][i] = __fmaf_rn(__uint_as_float(rc.w), (i & 1) ? as2.y : as2.x, acc[n][i]);
                }
            }
        }
        if (st + 1 < ns) {
            __syncthreads();
            store_w(st + 1, wraw);
            store_a(ar);
        }
        __syncthreads();
    }

    // epilogues (as i8h_volta.cuh)
    if constexpr (GU) {
        // the 64 rows x 64 entries of sums through shared memory (the weight and activation buffers are free now): F[row][entry]
        float* const F = (float*) s_w;
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r0 + gq + 8 * (i >> 1), col = c0 + 8 * n + 2 * tq + (i & 1);
                F[row * 65 + col] = acc[n][i];
            }
        __syncthreads();
        const int nb = (int) (L.n_ff / 32);
        for (int e8 = 0; e8 < 8; ++e8) {   // warp w: entries 8 w .. 8 w + 7; lane: feature (gate row lane, up row 32 + lane)
            const int el = 8 * warp + e8;
            if (el >= nv) break;   // uniform per warp
            const float gv = F[lane * 65 + el], uv = F[(32 + lane) * 65 + el];
            const float h = (gv / (1.0f + __expf(-gv))) * uv;
            float amax = fabsf(h);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d_inv = 127.0f / amax;
            block_q8_1* hb = hq + (size_t) (e_lo + el) * nb + blockIdx.y;
            hb->qs[lane] = i8_code(h, d_inv, amax);
            if (lane == 0) i8_put_scale(hb, amax, d_inv);
        }
    } else {
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = r0 + gq + 8 * (i >> 1), col = c0 + 8 * n + 2 * tq + (i & 1);
                if (col < nv) out[(size_t) ent_idx[e_lo + col] * L.n_embd + (size_t) blockIdx.y * 64 + row] = acc[n][i];
            }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) tile_off; (void) ent_idx; (void) A; (void) hq; (void) out; (void) L;
    __trap();
#endif
}
