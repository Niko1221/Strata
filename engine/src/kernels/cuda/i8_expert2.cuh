// src/kernels/cuda/i8_expert2.cuh - STRATA_EXPERT_I8E=1: the prompt path's routed experts (native_expert_i8's gate/up and down launches) on a kernel laid out as
// i8e_kernel (i8_dense2.cuh) and hix2's routed A8 GEMM, gfx1030 only.  Included by iq_kernels.cu right after i8_dense2.cuh, inside its anonymous namespace (it reuses
// i8_expert.cuh's I8P / i8_ldw / i8_half / i8_code / i8_put_scale / i8_dot0 / NativeExpertLayout and i8_dense2.cuh's i8e_g4 / i8e_table16 / i8d_lds16).
//
// The call is native_expert_i8's (the same group table: one blob pointer per expert - a resident slot of the VRAM cache or a slot of the stream ring - the
// entry bounds of each expert, the entry -> token / destination tables, the tile table of i8_tiles_kernel, the activation image of native_expert_i8_quantize, the
// H scratch, the output rows): only the two launches change.
//   * Block = 128 threads (4 waves) = one expert x BM (64 or 32) of its entries x 256 weight rows; tile ti -> (expert, entries) as i8_kernel finds it (binary
//     search of tile_off).  Gate/up: lane l of wave w owns feature f = 128 blockIdx.y + 32 w + l, i.e. the gate row f AND the up row f, so SwiGLU needs no
//     exchange and a wave holds exactly the 32 features of one q8_1 block of H (the amax is a 32-lane max).  Down: lane l of wave w owns rows
//     256 blockIdx.y + 64 w + l and + 32.  2 x BM FP32 accumulators per lane.
//   * Activations, the only thing in shared memory: per 128 values of K, BM entries x 128 int8 + {d, d sum(q)} per 32 values, double-buffered (BM 64: 20,480
//     bytes), one barrier per chunk; every read is the same address in every lane (ds_read_b128 broadcast).  Gate/up reads the x rows of the entries' tokens,
//     down the entries' H rows (36-byte {float d; int8 q[32]} blocks, as i8_kernel).
//   * Weights: from the expert's rows straight into registers, 64 values per step and row (16-byte loads, 4-byte alignment), one step of prefetch, decoded once
//     per step for all BM entries (IQ4: hix2's three-v_perm table lookup).
//   * Arithmetic: i8_kernel's, term by term in the same order, so the outputs are its bits.  Per (row, entry, 32 values): 8 v_dot4 into an int32 s, then
//     acc = fma((float) (s m), d_w d_x, acc) (+ fma(min, d_x sum(q_x), acc) for Q4_K / Q5_K / Q5_1), with m the sub-block's integer scale (1 for Q8_0 / IQ4_NL /
//     Q5_1, no multiply).  (float) (s m) is formed as (float) s * (float) m: both factors and the product are integers under 2^24 for every covered format (the
//     largest, IQ4_XS: 32 x 127 x 127 x 32 = 16,516,096), so the float product is exact and equal to the integer one; this replaces i8_kernel's v_mul_i32_i24 /
//     quarter-rate v_mul_lo_u32 (IQ4_XS) by one full-rate v_mul_f32.
//   * Epilogues as i8_kernel: gate/up h = silu(g) u, quantized per 32 features into H (i8_code / i8_put_scale); down FP32 into out[ent_dst[e]].
// Formats: gate/up IQ4_XS (23), Q4_K (12), Q5_K (13), Q8_0 (8), IQ4_NL (20); down IQ4_NL (20), Q5_1 (7), Q4_K (12, a STRATA_Q4_OPT build), Q5_K (13), Q8_0 (8).
// Shapes: n_ff a multiple of 128, n_embd of 256, K of 256 for the 256-value formats; rows and offsets 4-byte aligned.
constexpr int I8X_NT = 128;
__host__ __device__ constexpr bool i8x_type(int t) { return t == 23 || t == 12 || t == 13 || t == 8 || t == 20 || t == 7; }
template <int T> constexpr int I8X_NW = T == 8 ? 17 : T == 20 ? 9 : T == 23 ? 10 : T == 13 ? 20 : 12;   // raw dwords per row and 64-value step (Q4_K, Q5_1: 12)

template <int T>
__device__ __forceinline__ void i8x_load(I8P row, int s, uint32_t (&r)[I8X_NW<T>]) {
    auto ld4 = [&](I8P p, int o) {
        const i8e_g4 v = *(I8PG4) p;
        r[o] = v.x; r[o + 1] = v.y; r[o + 2] = v.z; r[o + 3] = v.w;
    };
    const uint32_t us = (uint32_t) s;
    if constexpr (T == 8) {   // Q8_0: blocks 2 s, 2 s + 1 (68 bytes)
        I8P a = row + 68u * us;
        ld4(a, 0); ld4(a + 16, 4); ld4(a + 32, 8); ld4(a + 48, 12);
        r[16] = i8_ldw(a + 64);
    } else if constexpr (T == 20) {   // IQ4_NL: 36 bytes
        I8P a = row + 36u * us;
        ld4(a, 0); ld4(a + 16, 4);
        r[8] = i8_ldw(a + 32);
    } else if constexpr (T == 7) {   // Q5_1: two 24-byte blocks {d | m, qh, 16 code bytes}
        I8P a = row + 48u * us;
        ld4(a, 0); ld4(a + 16, 4); ld4(a + 32, 8);
    } else if constexpr (T == 23) {   // IQ4_XS: super-block s / 4, sub-blocks 2 (s % 4) and + 1: 32 code bytes, then d | scales_h, scales_l
        I8P b = row + 136u * (us >> 2);
        ld4(b + 8 + 32u * (us & 3u), 0); ld4(b + 24 + 32u * (us & 3u), 4);
        r[8] = i8_ldw(b); r[9] = i8_ldw(b + 4);
    } else if constexpr (T == 12) {   // Q4_K: super-block s / 4 (144 bytes), the 32 code bytes of the sub-block pair, then d | dmin and the 12 scale bytes
        I8P b = row + 144u * (us >> 2);
        ld4(b + 16 + 32u * (us & 3u), 0); ld4(b + 32 + 32u * (us & 3u), 4);
        ld4(b, 8);
    } else {   // Q5_K: super-block s / 4 (176 bytes): 32 code bytes, 32 qh bytes, d | dmin and the 12 scale bytes
        I8P b = row + 176u * (us >> 2);
        ld4(b + 48 + 32u * (us & 3u), 0); ld4(b + 64 + 32u * (us & 3u), 4);
        ld4(b + 16, 8); ld4(b + 32, 12);
        ld4(b, 16);
    }
}

// get_scale_min_k4 of sub-block ib from the 12 scale bytes in words s0..s2 (as i8_pack)
__device__ __forceinline__ void i8x_scale_min(uint32_t s0, uint32_t s1, uint32_t s2, int ib, uint32_t& sc, uint32_t& m) {
    auto sb = [&](int jj) -> uint32_t {
        const int jw = jj >> 2;
        return ((jw == 0 ? s0 : jw == 1 ? s1 : s2) >> (8 * (jj & 3))) & 255u;
    };
    if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
    else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
}

// the step's two sub-blocks: codes q (8 words of 4 int8, natural order), the integer scale as a float mf, the float base and the float minimum, all
// i8_convert's values for the same sub-block
template <int T>
__device__ __forceinline__ void i8x_decode(const uint32_t (&r)[I8X_NW<T>], int s, const uint32_t (&kv)[4], uint32_t (&q)[2][8], float (&mf)[2], float (&base)[2],
                                           float (&mn)[2]) {
    if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[0][k] = __builtin_amdgcn_alignbyte(r[k + 1], r[k], 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[1][k] = r[9 + k];
        base[0] = i8_half(r[0]); base[1] = i8_half(r[8] >> 16);
        mf[0] = mf[1] = 1.0f; mn[0] = mn[1] = 0.0f;
    } else if constexpr (T == 20) {
#pragma unroll
        for (int k = 0; k < 4; ++k) i8e_table16(__builtin_amdgcn_alignbyte(r[k + 1], r[k], 2), kv, q[0][k], q[0][4 + k]);
#pragma unroll
        for (int k = 0; k < 4; ++k) i8e_table16(r[5 + k], kv, q[1][k], q[1][4 + k]);
        base[0] = i8_half(r[0]); base[1] = i8_half(r[4] >> 16);
        mf[0] = mf[1] = 1.0f; mn[0] = mn[1] = 0.0f;
    } else if constexpr (T == 7) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t dm = r[6 * j], qh = r[6 * j + 1];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t w = r[6 * j + 2 + p];
                const uint32_t bl = ((((qh >> (4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
                const uint32_t bh = ((((qh >> (16 + 4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
                q[j][p] = (w & 0x0F0F0F0Fu) | bl;
                q[j][4 + p] = ((w >> 4) & 0x0F0F0F0Fu) | bh;
            }
            base[j] = i8_half(dm);
            mn[j] = i8_half(dm >> 16);
            mf[j] = 1.0f;
        }
    } else if constexpr (T == 23) {
        const int il = s & 3;
        const float d = i8_half(r[8]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ib = 2 * il + j;
            const uint32_t ls = ((r[9] >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) | (((r[8] >> (16 + 2 * ib)) & 3u) << 4);
            mf[j] = (float) ((int) ls - 32);
            base[j] = d;
            mn[j] = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) i8e_table16(r[4 * j + k], kv, q[j][k], q[j][4 + k]);
        }
    } else {   // Q4_K (12) / Q5_K (13)
        constexpr int H = T == 12 ? 8 : 16;   // the word d | dmin; the scale bytes in the next three
        const int il = s & 3;
        const float d = i8_half(r[H]), dmin = i8_half(r[H] >> 16);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ib = 2 * il + j;
            uint32_t sc, m;
            i8x_scale_min(r[H + 1], r[H + 2], r[H + 3], ib, sc, m);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t v = (r[k] >> (4 * j)) & 0x0F0F0F0Fu;
                if constexpr (T == 13) v |= ((r[8 + k] >> ib) & 0x01010101u) << 4;
                q[j][k] = v;
            }
            mf[j] = (float) (int) sc;
            base[j] = d;
            mn[j] = -dmin * (float) m;
        }
    }
}

template <int T, bool GU, int BM>
__global__ void __launch_bounds__(I8X_NT)
i8x_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A, block_q8_1* __restrict__ hq,
           float* __restrict__ out, NativeExpertLayout L) {
    __shared__ __attribute__((aligned(16))) uint32_t s_q[2][BM * 32];   // [buf][entry][32 code words of the chunk]
    __shared__ __attribute__((aligned(16))) uint32_t s_s[2][BM * 8];    // [buf][entry][4 blocks x {d, d sum}]
    __shared__ int s_src[BM];
    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {   // the largest group whose first tile is <= ti (i8_kernel's search)
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * BM;
    const int e_hi = min(grp_start[g + 1], e_lo + BM);
    const int nv = e_hi - e_lo;
    I8P const blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int nck = K / 128;
    const uint32_t wrb = (uint32_t) (GU ? L.gu_row : L.d_row);
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < BM) s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    // the two weight rows of this lane
    int f = 0, ra = 0, rb = 0;
    uint32_t oa, ob;
    if constexpr (GU) {
        f = blockIdx.y * 128 + wave * 32 + lane;
        oa = (uint32_t) f * wrb;
        ob = (uint32_t) L.up_off + (uint32_t) f * wrb;
    } else {
        ra = blockIdx.y * 256 + wave * 64 + lane;
        rb = ra + 32;
        oa = (uint32_t) L.down_off + (uint32_t) ra * wrb;
        ob = (uint32_t) L.down_off + (uint32_t) rb * wrb;
    }
    I8P const wa = blob + oa;
    I8P const wb = blob + ob;
    __syncthreads();
    // activations: thread = (entry tid / 2, blocks 2 (tid % 2), + 1 of the chunk): 72 bytes of its row
    const int ea = tid >> 1, ha = tid & 1;
    const bool a_thr = ea < BM;
    I8P a_row = I8_GPTR(A);
    bool a_ok = false;
    if (a_thr) {
        const int src = s_src[ea];
        a_ok = src >= 0;
        a_row = I8_GPTR(A) + (size_t) (a_ok ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) ha * 72;
    }
    auto load_tile = [&](int ck, int buf) {
        if (!a_thr) return;
        uint32_t ar[18];
        if (a_ok) {
            I8P p = a_row + (size_t) ck * 144;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const i8e_g4 v = *(I8PG4) (p + 16 * i);
                ar[4 * i] = v.x; ar[4 * i + 1] = v.y; ar[4 * i + 2] = v.z; ar[4 * i + 3] = v.w;
            }
            ar[16] = i8_ldw(p + 64); ar[17] = i8_ldw(p + 68);
        } else {
#pragma unroll
            for (int i = 0; i < 18; ++i) ar[i] = 0;
        }
        float sx[2] = {0.0f, 0.0f};
        if constexpr (i8_min_type(T)) {   // d_x * the sum of the block's 32 codes (exact integer sum, then one float multiply), as i8_kernel's store_a
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int sum = ggml_cuda_dp4a((int) ar[9 * j + 1], 0x01010101, 0);
#pragma unroll
                for (int k = 2; k < 9; ++k) sum = ggml_cuda_dp4a((int) ar[9 * j + k], 0x01010101, sum);
                sx[j] = __uint_as_float(ar[9 * j]) * (float) sum;
            }
        }
        uint32_t* dq = &s_q[buf][ea * 32 + ha * 16];
        *(i8d_v4*) (dq + 0) = i8d_v4{ar[1], ar[2], ar[3], ar[4]};
        *(i8d_v4*) (dq + 4) = i8d_v4{ar[5], ar[6], ar[7], ar[8]};
        *(i8d_v4*) (dq + 8) = i8d_v4{ar[10], ar[11], ar[12], ar[13]};
        *(i8d_v4*) (dq + 12) = i8d_v4{ar[14], ar[15], ar[16], ar[17]};
        *(i8d_v4*) (&s_s[buf][ea * 8 + ha * 4]) = i8d_v4{ar[0], __float_as_uint(sx[0]), ar[9], __float_as_uint(sx[1])};
    };

    float acc[BM][2];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m][0] = acc[m][1] = 0.0f;
    uint32_t raw[2][I8X_NW<T>];
    i8x_load<T>(wa, 0, raw[0]);
    i8x_load<T>(wb, 0, raw[1]);
    load_tile(0, 0);
    __syncthreads();
    const int ngr = (nv + 7) >> 3;   // groups of 8 entries holding a real entry (uniform)
    const int ns = 2 * nck;
    for (int ck = 0; ck < nck; ++ck) {
        const int buf = ck & 1;
        if (ck + 1 < nck) load_tile(ck + 1, buf ^ 1);
#pragma unroll 1
        for (int st = 0; st < 2; ++st) {
            const int s = 2 * ck + st;
            uint32_t q[2][2][8];   // [row][sub-block][word]
            float mf[2][2], bs[2][2], mn[2][2];
            i8x_decode<T>(raw[0], s, kv, q[0], mf[0], bs[0], mn[0]);
            i8x_decode<T>(raw[1], s, kv, q[1], mf[1], bs[1], mn[1]);
            if (s + 1 < ns) {
                i8x_load<T>(wa, s + 1, raw[0]);
                i8x_load<T>(wb, s + 1, raw[1]);
            }
            const uint32_t* const aq = &s_q[buf][st * 16];
            const uint32_t* const as = &s_s[buf][st * 4];
#pragma unroll
            for (int gg = 0; gg < BM / 8; ++gg) {
                if (gg < ngr) {
#pragma unroll
                    for (int mi = 0; mi < 8; ++mi) {
                        const int m = 8 * gg + mi;
                        const i8d_v4 a0 = i8d_lds16(aq + m * 32), a1 = i8d_lds16(aq + m * 32 + 4);
                        const i8d_v4 a2 = i8d_lds16(aq + m * 32 + 8), a3 = i8d_lds16(aq + m * 32 + 12);
                        const i8d_v4 sx = i8d_lds16(as + m * 8);   // d0, d0 sum0, d1, d1 sum1
                        const float d0 = __uint_as_float(sx.x), x0 = __uint_as_float(sx.y), d1 = __uint_as_float(sx.z), x1 = __uint_as_float(sx.w);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            int s0 = i8_dot0((int) q[r][0][0], (int) a0.x);
                            s0 = ggml_cuda_dp4a((int) q[r][0][1], (int) a0.y, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][2], (int) a0.z, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][3], (int) a0.w, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][4], (int) a1.x, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][5], (int) a1.y, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][6], (int) a1.z, s0);
                            s0 = ggml_cuda_dp4a((int) q[r][0][7], (int) a1.w, s0);
                            int s1 = i8_dot0((int) q[r][1][0], (int) a2.x);
                            s1 = ggml_cuda_dp4a((int) q[r][1][1], (int) a2.y, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][2], (int) a2.z, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][3], (int) a2.w, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][4], (int) a3.x, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][5], (int) a3.y, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][6], (int) a3.z, s1);
                            s1 = ggml_cuda_dp4a((int) q[r][1][7], (int) a3.w, s1);
                            float t0 = (float) s0, t1 = (float) s1;
                            if constexpr (!i8_unit_scale(T)) { t0 *= mf[r][0]; t1 *= mf[r][1]; }
                            float a = acc[m][r];
                            a = fmaf(t0, bs[r][0] * d0, a);
                            if constexpr (i8_min_type(T)) a = fmaf(mn[r][0], x0, a);
                            a = fmaf(t1, bs[r][1] * d1, a);
                            if constexpr (i8_min_type(T)) a = fmaf(mn[r][1], x1, a);
                            acc[m][r] = a;
                        }
                        (void) x0; (void) x1;
                    }
                }
            }
        }
        __syncthreads();
    }
    if constexpr (GU) {
        const int nb = (int) (L.n_ff / 32);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < nv) {   // uniform
                const float gv = acc[m][0];
                const float h = (gv / (1.0f + __expf(-gv))) * acc[m][1];
                float amax = fabsf(h);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d_inv = 127.0f / amax;
                block_q8_1* hb = hq + (size_t) (e_lo + m) * nb + blockIdx.y * 4 + wave;
                hb->qs[lane] = i8_code(h, d_inv, amax);
                if (lane == 0) i8_put_scale(hb, amax, d_inv);
            }
        }
    } else {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < nv) {
                float* o = out + (size_t) ent_idx[e_lo + m] * L.n_embd;
                o[ra] = acc[m][0];
                o[rb] = acc[m][1];
            }
        }
    }
}

// STRATA_EXPERT_I8E: read once (the test's override wins); the kernel runs only where i8x_takes() says so, i8_kernel / i8b_kernel otherwise
std::atomic<int> g_i8x_force{-1};
bool i8x_on() {
    const int f = g_i8x_force.load(std::memory_order_relaxed);
    if (f >= 0) return f == 1;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_EXPERT_I8E");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
bool i8x_takes(const NativeExpertLayout& L) {
    if (!i8x_type(L.gu_type) || L.gu_type == 7 || !i8x_type(L.d_type)) return false;
    if (L.n_ff % 128 != 0 || L.n_embd % 256 != 0) return false;
    if (i8_block_vals(L.d_type) == 256 && L.n_ff % 256 != 0) return false;
    if ((L.gu_row | L.d_row | L.up_off | L.down_off) & 3) return false;
    if (L.bytes >= ((size_t) 1 << 32)) return false;
    static const bool dev_ok = native_dense_i8_device_ok();
    return dev_ok;
}

template <int T, bool GU, int BM>
void i8x_launch(const I8Args& a, cudaStream_t s) {
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 128 : a.L.n_embd / 256));
    if constexpr (GU)
        i8x_kernel<T, true, BM><<<grid, I8X_NT, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L);
    else
        i8x_kernel<T, false, BM><<<grid, I8X_NT, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L);
    i8_note_launch(GU, 100 + BM, 0);
}
template <bool GU, int BM>
void i8x_dispatch(int t, const I8Args& a, cudaStream_t s) {
    switch (t) {
        case 23: i8x_launch<23, GU, BM>(a, s); break;
        case 12: i8x_launch<12, GU, BM>(a, s); break;
        case 13: i8x_launch<13, GU, BM>(a, s); break;
        case 8: i8x_launch<8, GU, BM>(a, s); break;
        case 20: i8x_launch<20, GU, BM>(a, s); break;
        default:
            if constexpr (!GU) i8x_launch<7, false, BM>(a, s);
            break;
    }
}
// the two launches of native_expert_i8 on this kernel (BM 64, or 32 for experts of under 48 entries on average); tile_off is computed here for its BM
// ph: bit 0 the gate/up launch, bit 1 the down launch (the other one runs on i8_kernel / i8b_kernel: the H blocks are the same bits either way)
void i8x_run(const I8Args& a0, int64_t cap_groups, int64_t cap_entries, cudaStream_t s, int ph = 3) {
    const int bm = cap_entries / cap_groups >= 48 ? 64 : 32;
    I8Args a = a0;
    a.tiles_ub = cap_entries / bm + cap_groups;
    i8_tiles_kernel<<<1, 256, 0, s>>>(a.grp_start, a.n_groups, bm, (int32_t*) a.tile_off);
    if (ph & 1) {
        if (bm == 64) i8x_dispatch<true, 64>(a.L.gu_type, a, s); else i8x_dispatch<true, 32>(a.L.gu_type, a, s);
        check("native_expert_i8/gu (i8e)");
    }
    if (ph & 2) {
        if (bm == 64) i8x_dispatch<false, 64>(a.L.d_type, a, s); else i8x_dispatch<false, 32>(a.L.d_type, a, s);
        check("native_expert_i8/down (i8e)");
    }
}
// The launches the second kernel takes (bit 0 gate/up, bit 1 down).  Measured on device 0 (hip_expert_i8_bench: real Qwen4 / Flash-Next experts, 8 of 256 experts a
// token, calls of 16 experts as prefill.cpp makes them, T 2,048-8,192): this kernel LOSES to i8_kernel / i8b_kernel by 12-31% with uniform routing on every format,
// shape, T and launch split (it only ties or wins by <= 12% with a heavily skewed draw), so STRATA_EXPERT_I8E stays off; it is kept as the measured
// activations-in-LDS / weights-in-registers structure.  research: STRATA_EXPERT_I8E_PH = 1 / 2 forces gate/up / down only (the other launch on the current kernels).
int i8x_phases(const NativeExpertLayout&) {
    static const int forced = [] { const char* v = std::getenv("STRATA_EXPERT_I8E_PH"); return v ? std::atoi(v) & 3 : 0; }();
    return forced ? forced : 3;
}
