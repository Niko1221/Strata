// src/kernels/cuda/i8_expert3.cuh - STRATA_EXPERT_I8L=1: the prompt path's routed experts (native_expert_i8's gate/up and down launches) on dense kernel 1's
// structure (i8_dense.cuh i8d_kernel: weights decoded once per stage into shared memory, an 8 rows x 8 entries register tile per lane), gfx1030 only.  Included by
// iq_kernels.cu right after i8_expert2.cuh, inside its anonymous namespace (it reuses i8_expert2.cuh's i8x_load / i8x_decode / i8x_takes and i8_expert.cuh's
// tile table, I8Args, i8_code / i8_put_scale).
//
// Why (hip_expert_i8_bench, device 0): i8_kernel's tile (64 rows x 64 entries, a 4 x 4 register tile per thread) reads about 24 16-byte LDS words per 128 v_dot4,
// and an LDS read costs 4 WGP clocks whatever its lanes read, so the four SIMDs of a WGP wait on the LDS pipe; i8b_kernel (4 x 16) reads 60 per 512.  Here a lane owns
// 8 weight rows (lane + 32 i: per-lane rows, conflict-free with the 20-dword row stride) and a wave 8 entries (broadcast reads): per 64-value stage 8 x 4 + 8
// record + 8 x 4 + 8 scale reads for 1,024 v_dot4, about 0.086 per dot (dense kernel 1's ratio).
//
// The call is native_expert_i8's (the same group table, tile table of i8_tiles_kernel with 64-entry tiles, activation image, H scratch, output rows).
//   * Block = 256 threads (8 waves) = one expert x 64 of its entries x 256 weight rows.  Gate/up: local row 32 i + l, i < 4 the gate row of feature
//     f = 128 blockIdx.y + 32 i + l, i >= 4 the up row of feature f - 128 (lane l holds gate and up of its 4 features: SwiGLU needs no exchange, and the 32 lanes
//     of row group i are the 32 features of one q8_1 block of H).  Down: row 256 blockIdx.y + 32 i + l.  Wave w owns entries 8 w .. 8 w + 7 of the tile.
//   * Per 64-value stage, double-buffered, one barrier: thread t decodes local row t's two 32-value sub-blocks (i8x_load / i8x_decode: the values i8_kernel's
//     decode produces) into 16 int8 code words and one 16-byte scale record; threads 0..127 stage (entry t / 2, block t % 2) of the activations (36-byte
//     {float d; int8 q[32]} blocks, as i8_kernel: the call's x rows for gate/up, the entries' H rows for down) and d_x sum(q_x) for the minimum formats.
//   * Arithmetic: i8_kernel's, term by term in the same order, so the outputs are its bits.  Per (row, entry, sub-block): 8 v_dot4 into an int32 s, t = s m
//     (v_mul_i32_i24: |s m| < 2^23 for every covered format, i8_kernel's own bound; m = 1 skipped for the unit-scale formats), then
//     acc = fma((float) t, d_w d_x, acc) and, for Q4_K / Q5_K / Q5_1, acc = fma(min, d_x sum(q_x), acc); sub-block 0 then 1 of each stage, stages in K order.
//   * Scale record per (row, stage): unit-scale formats {d_w0, d_w1, min0, min1}; IQ4_XS / Q4_K / Q5_K (one d_w per super-block) {m0 | m1 << 16, d_w, min0, min1}.
// Shared memory 61,696 bytes (two blocks per WGP).  Formats and shapes: i8x_takes's (gate/up IQ4_XS / Q4_K / Q5_K / Q8_0 / IQ4_NL, down IQ4_NL / Q5_1 / Q4_K /
// Q5_K / Q8_0; n_ff a multiple of 128, n_embd of 256).
constexpr int I8L_NT = 256, I8L_BM = 64, I8L_NR = 256, I8L_LD = 20;

template <int T, bool GU>
__global__ void __launch_bounds__(I8L_NT)
i8l_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A, block_q8_1* __restrict__ hq,
           float* __restrict__ out, NativeExpertLayout L, int ab) {
    __shared__ __attribute__((aligned(16))) uint32_t s_w[2][I8L_NR * I8L_LD];   // [buf][row][16 code words + 4 pad]
    __shared__ __attribute__((aligned(16))) uint32_t s_r[2][I8L_NR * 4];        // [buf][row][scale record]
    __shared__ __attribute__((aligned(16))) uint32_t s_a[2][I8L_BM * I8L_LD];   // [buf][entry][16 code words + 4 pad]
    __shared__ __attribute__((aligned(16))) uint32_t s_d[2][I8L_BM * 4];        // [buf][entry][d0, d0 sum0, d1, d1 sum1]
    __shared__ int s_src[I8L_BM];
    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {   // the largest group whose first tile is <= ti (i8_kernel's search)
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * I8L_BM;
    const int e_hi = min(grp_start[g + 1], e_lo + I8L_BM);
    const int nv = e_hi - e_lo;
    I8P const blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / 64;
    const uint32_t wrb = (uint32_t) (GU ? L.gu_row : L.d_row);
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < I8L_BM) s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    // the weight row this thread stages: local row tid (row group tid / 32, lane tid % 32)
    uint32_t woff;
    {
        const int ig = tid >> 5, l = tid & 31;
        if constexpr (GU) {
            const uint32_t f = (uint32_t) (blockIdx.y * 128 + 32 * (ig & 3) + l);
            woff = (ig >= 4 ? (uint32_t) L.up_off : 0u) + f * wrb;
        } else {
            woff = (uint32_t) L.down_off + (uint32_t) (blockIdx.y * 256 + tid) * wrb;
        }
    }
    I8P const wrow = blob + woff;
    __syncthreads();
    // activations: thread = (entry tid / 2, block tid % 2 of the stage's two), the first 128 threads
    const int ea = (tid >> 1) & 63, ba = tid & 1;
    const bool a_thr = tid < 2 * I8L_BM;
    I8P a_row = I8_GPTR(A);
    bool a_ok = false;
    if (a_thr) {
        const int src = s_src[ea];
        a_ok = src >= 0;
        a_row = I8_GPTR(A) + (size_t) (a_ok ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) ba * 36;
    }
    auto load_a = [&](int st, uint32_t (&ar)[9]) {
        if (a_ok) {
            I8P p = a_row + (size_t) st * 72;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
    };
    auto store_a = [&](int buf, const uint32_t (&ar)[9]) {
        if (a_thr) {
            i8d_v4* d = (i8d_v4*) (&s_a[buf][ea * I8L_LD + ba * 8]);
            d[0] = i8d_v4{ar[1], ar[2], ar[3], ar[4]};
            d[1] = i8d_v4{ar[5], ar[6], ar[7], ar[8]};
            float sx = 0.0f;
            if constexpr (i8_min_type(T)) {   // d_x * the sum of the block's 32 codes (exact integer sum, then one float multiply), as i8_kernel's store_a
                int sum = ggml_cuda_dp4a((int) ar[1], 0x01010101, 0);
#pragma unroll
                for (int k = 2; k < 9; ++k) sum = ggml_cuda_dp4a((int) ar[k], 0x01010101, sum);
                sx = __uint_as_float(ar[0]) * (float) sum;
            }
            *(float2*) (&s_d[buf][ea * 4 + 2 * ba]) = make_float2(__uint_as_float(ar[0]), sx);
        }
    };
    auto store_w = [&](int buf, int st, const uint32_t (&raw)[I8X_NW<T>]) {
        uint32_t q[2][8];
        float mf[2], bs[2], mn[2];
        i8x_decode<T>(raw, st, kv, q, mf, bs, mn);
        i8d_v4* d = (i8d_v4*) (&s_w[buf][tid * I8L_LD]);
        d[0] = i8d_v4{q[0][0], q[0][1], q[0][2], q[0][3]};
        d[1] = i8d_v4{q[0][4], q[0][5], q[0][6], q[0][7]};
        d[2] = i8d_v4{q[1][0], q[1][1], q[1][2], q[1][3]};
        d[3] = i8d_v4{q[1][4], q[1][5], q[1][6], q[1][7]};
        uint32_t r0, r1;
        if constexpr (i8_unit_scale(T)) {
            r0 = __float_as_uint(bs[0]);
            r1 = __float_as_uint(bs[1]);
        } else {   // one d_w per super-block (bs[0] == bs[1]); the integer scales as two int16
            r0 = ((uint32_t) (int) mf[0] & 0xFFFFu) | ((uint32_t) (int) mf[1] << 16);
            r1 = __float_as_uint(bs[0]);
        }
        *(i8d_v4*) (&s_r[buf][tid * 4]) = i8d_v4{r0, r1, __float_as_uint(mn[0]), __float_as_uint(mn[1])};
    };

    float acc[8][8];   // [entry j][row i]
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
    uint32_t raw[I8X_NW<T>], ar[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) ar[k] = 0;   // an empty entry stages zeros (d 0, codes 0): its terms are exact zeros and it is never written
    i8x_load<T>(wrow, 0, raw);
    load_a(0, ar);
    store_w(0, 0, raw);
    store_a(0, ar);
    __syncthreads();
    const bool wave_on = 8 * wave < nv;   // uniform per wave
    const int nj = min(8, nv - 8 * wave);
    for (int st = 0; st < ns; ++st) {
        const int buf = st & 1;
        if (st + 1 < ns && !(ab & 1)) { i8x_load<T>(wrow, st + 1, raw); load_a(st + 1, ar); }   // (research STRATA_I8L_AB: 1 no global loads after stage 0)
        if (wave_on && !(ab & 8)) {   // (research: 8 no dot loop)
            const uint32_t* const Wb = s_w[buf];
            const uint32_t* const Ab = s_a[buf];
            i8d_v4 rc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) rc[i] = i8d_lds16(&s_r[buf][(lane + 32 * i) * 4]);
#pragma unroll 1
            for (int sb = 0; sb < 2; ++sb) {
                i8d_v4 wv[8][2];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t* wp = Wb + (lane + 32 * i) * I8L_LD + sb * 8;
                    wv[i][0] = i8d_lds16(wp);
                    wv[i][1] = i8d_lds16(wp + 4);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < nj) {   // uniform per wave
                        const int e = 8 * wave + j;
                        const i8d_v4 a0 = i8d_lds16(Ab + e * I8L_LD + sb * 8);
                        const i8d_v4 a1 = i8d_lds16(Ab + e * I8L_LD + sb * 8 + 4);
                        const float2 dx = *(const float2*) (&s_d[buf][e * 4 + 2 * sb]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int s0 = i8_dot0((int) wv[i][0].x, (int) a0.x);
                            s0 = ggml_cuda_dp4a((int) wv[i][0].y, (int) a0.y, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][0].z, (int) a0.z, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][0].w, (int) a0.w, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].x, (int) a1.x, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].y, (int) a1.y, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].z, (int) a1.z, s0);
                            s0 = ggml_cuda_dp4a((int) wv[i][1].w, (int) a1.w, s0);
                            int t;
                            float bw;
                            if constexpr (i8_unit_scale(T)) {
                                t = s0;
                                bw = __uint_as_float(sb ? rc[i].y : rc[i].x);
                            } else {
                                const int m = sb ? ((int) rc[i].x >> 16) : (int) (int16_t) (rc[i].x & 0xFFFFu);
                                t = __mul24(s0, m);
                                bw = __uint_as_float(rc[i].y);
                            }
                            acc[j][i] = fmaf((float) t, bw * dx.x, acc[j][i]);
                            if constexpr (i8_min_type(T)) acc[j][i] = fmaf(__uint_as_float(sb ? rc[i].w : rc[i].z), dx.y, acc[j][i]);
                        }
                    }
                }
            }
        }
        if (st + 1 < ns) {
            if (!(ab & 2)) store_w(buf ^ 1, st + 1, raw);   // (research: 2 no weight decode / staging after stage 0)
            if (!(ab & 4)) store_a(buf ^ 1, ar);            // (research: 4 no activation staging after stage 0)
        }
        __syncthreads();
    }
    if (!wave_on) return;
    if constexpr (GU) {
        const int nb = (int) (L.n_ff / 32);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < nj) {   // uniform per wave
                const int e = e_lo + 8 * wave + j;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gv = acc[j][i];
                    const float h = (gv / (1.0f + __expf(-gv))) * acc[j][i + 4];
                    float amax = fabsf(h);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float d_inv = 127.0f / amax;
                    block_q8_1* hb = hq + (size_t) e * nb + blockIdx.y * 4 + i;
                    hb->qs[lane] = i8_code(h, d_inv, amax);
                    if (lane == 0) i8_put_scale(hb, amax, d_inv);
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < nj) {
                float* o = out + (size_t) ent_idx[e_lo + 8 * wave + j] * L.n_embd + blockIdx.y * 256 + lane;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[32 * i] = acc[j][i];
            }
        }
    }
}

// STRATA_EXPERT_I8L: read once (the test's override wins)
std::atomic<int> g_i8l_force{-1};
bool i8l_on() {
    const int f = g_i8l_force.load(std::memory_order_relaxed);
    if (f >= 0) return f == 1;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_EXPERT_I8L");
        const bool o = v != nullptr && v[0] == '1';
        if (o) std::fprintf(stderr, "strata prefill: the routed experts run on the i8l kernel (STRATA_EXPERT_I8L=1)\n");
        return o;
    }();
    return on;
}
bool i8l_takes(const NativeExpertLayout& L) { return i8x_takes(L); }
// The launches this kernel takes for a call of `avg` entries an expert (bit 0 gate/up, bit 1 down).  hip_expert_i8_bench on device 0 (real experts, 8 of 256
// (Qwen4) or 512 (Flash-Next) a token, the engine's 16-expert calls, configurations timed interleaved), this kernel's time / i8_kernel's and i8b_kernel's, both
// launches forced: 256 entries an expert 0.71-0.79 (Qwen4 IQ4_XS / Q4_K, Q4_K / Q5_K, Flash-Next IQ4_XS / Q5_1, IQ4_XS / IQ4_NL), 64 0.78-0.84, 32 0.72-0.85,
// 16 0.92-1.14 (mixed), 8 1.06-1.22 (the 64-entry tile mostly empty).  So both launches from 24 entries an expert, none below.  research:
// STRATA_EXPERT_I8L_PH = 1 / 2 / 3 forces the launches, STRATA_EXPERT_I8L_MIN = N moves the floor to N entries an expert.
// STRATA_EXPERT_I8L_TABLE=1 (research, off by default): a floor per launch from the launch's own format and the call's size, from hip_expert_i8_bench (device 0,
// interleaved, min of 11, one launch forced at a time with STRATA_EXPERT_I8L_PH = 1 / 2, real routing uniform and zipf, T = 256 / 384 / 512 / 768 = 8 - 24 entries an
// expert): with 16-expert calls the gate/up launch of IQ4_XS / Q4_K wins from 20 (Flash-Next 15: 1.01 uniform, 0.93 zipf), with 64-expert calls IQ4_XS from 8
// (0.86 - 0.99) and Q4_K from 16 (1.00 / 0.93); the down launch: Q5_K loses at 24 in both sizes (1.02 - 1.04) -> 32, IQ4_NL wins from 16 (16-expert calls) / 8
// (64: 0.95 - 1.00), Q4_K from 24 / 16, Q5_1 from 20 / 24.  A call of more than 16 experts takes the large-call column.
int i8l_table_floor(int type, bool gu, bool big) {
    if (gu) {
        if (type == 23) return big ? 8 : 20;    // IQ4_XS
        if (type == 12) return big ? 16 : 20;   // Q4_K
        return 24;
    }
    switch (type) {
        case 13: return 32;                     // Q5_K
        case 20: return big ? 8 : 16;           // IQ4_NL
        case 12: return big ? 16 : 24;          // Q4_K
        case 7: return big ? 24 : 20;           // Q5_1
        default: return 24;
    }
}
int i8l_phases(const NativeExpertLayout& L, int64_t avg, int64_t groups) {
    static const int forced = [] { const char* v = std::getenv("STRATA_EXPERT_I8L_PH"); return v ? std::atoi(v) & 3 : 0; }();
    static const int min_env = [] { const char* v = std::getenv("STRATA_EXPERT_I8L_MIN"); return v && v[0] ? std::atoi(v) : -1; }();
    static const bool table = [] { const char* v = std::getenv("STRATA_EXPERT_I8L_TABLE"); return v != nullptr && v[0] == '1'; }();
    if (forced) return forced;
    if (table && min_env < 0) {
        const bool big = groups > 16;
        return (avg >= i8l_table_floor(L.gu_type, true, big) ? 1 : 0) | (avg >= i8l_table_floor(L.d_type, false, big) ? 2 : 0);
    }
    const int64_t floor_avg = min_env >= 0 ? min_env : 24;
    return avg >= floor_avg ? 3 : 0;
}
int i8l_ab() {   // research: STRATA_I8L_AB ablation bits (wrong outputs, timing only)
    static const int v = [] { const char* e = std::getenv("STRATA_I8L_AB"); return e ? std::atoi(e) : 0; }();
    return v;
}

template <int T, bool GU>
void i8l_launch(const I8Args& a, cudaStream_t s) {
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 128 : a.L.n_embd / 256));
    if constexpr (GU)
        i8l_kernel<T, true><<<grid, I8L_NT, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, i8l_ab());
    else
        i8l_kernel<T, false><<<grid, I8L_NT, 0, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, i8l_ab());
    i8_note_launch(GU, 200, 0);
}
template <bool GU>
void i8l_dispatch(int t, const I8Args& a, cudaStream_t s) {
    switch (t) {
        case 23: i8l_launch<23, GU>(a, s); break;
        case 12: i8l_launch<12, GU>(a, s); break;
        case 13: i8l_launch<13, GU>(a, s); break;
        case 8: i8l_launch<8, GU>(a, s); break;
        case 20: i8l_launch<20, GU>(a, s); break;
        default: if constexpr (!GU) i8l_launch<7, GU>(a, s); break;
    }
}
// ph: bit 0 the gate/up launch, bit 1 the down launch (the H blocks are i8_kernel's bits, so the other launch may run on the current kernels)
void i8l_run(const I8Args& a0, int64_t cap_groups, int64_t cap_entries, cudaStream_t s, int ph) {
    I8Args a = a0;
    a.tiles_ub = cap_entries / I8L_BM + cap_groups;
    i8_tiles_kernel<<<1, 256, 0, s>>>(a.grp_start, a.n_groups, I8L_BM, (int32_t*) a.tile_off);
    if (ph & 1) { i8l_dispatch<true>(a.L.gu_type, a, s); check("native_expert_i8/gu (i8l)"); }
    if (ph & 2) { i8l_dispatch<false>(a.L.d_type, a, s); check("native_expert_i8/down (i8l)"); }
}
