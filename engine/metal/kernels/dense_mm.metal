// metal/kernels/dense_mm.metal - dense projections for a PROMPT chunk (after quant/units/mma.metal):
//   act_f16    X[t][k] -> half (the matrix units' operand)
//   dq_f16<F>  a quantized matrix -> half rows (ref_quant's values rounded to fp16), once per chunk
//   gemm_f16   Y[t][n] = Xh[t] . Wh[n] (fp32), TM x TN tiles, K dynamic
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

kernel void act_f16(device const float* x [[buffer(0)]], device half* xh [[buffer(1)]], constant uint& n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (gid < n4) {
        ((device half4*)xh)[gid] = half4(((device const float4*)x)[gid]);
        return;
    }
    const uint tail = (n4 << 2) + (gid - n4);
    if (tail < n) xh[tail] = half(x[tail]);
}

struct DqArgs {
    uint n_in;       // values per row
    uint n_out;      // rows
    uint row_bytes;
    uint perm;       // 0: row r -> r; p > 0: row r = c * (n_out / p) + d -> d * p + c (the HC up matrix with the p
                     // streams of an output interleaved, for gemm_hc_up's epilogue)
};

// one thread per unit: grid (units per row / 64, n_out), 64 threads
template <int F>
kernel void dq_f16(device const uchar* W [[buffer(0)]], device half* Wh [[buffer(1)]], constant DqArgs& a [[buffer(2)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, H = UNIT / 2;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int u = int(tg.x) * 64 + tid, r = int(tg.y);
    if (u * UNIT >= int(a.n_in)) return;
    // the unit's chunk origin: a 128-wide chunk holds whole units of every format
    const int k0 = (u * UNIT) / 128 * 128;
    float w[UNIT];
    int p0, p1;
    DW<F>::run(W + ulong(r) * a.row_bytes, u, k0, w, p0, p1, tab);
    const int q = a.perm ? int(a.n_out / a.perm) : 1;
    const int ro = a.perm ? (r % q) * int(a.perm) + r / q : r;
    device half* o = Wh + ulong(ro) * a.n_in + k0;
    for (int j = 0; j < H; ++j) {
        o[p0 + j] = half(w[j]);
        o[p1 + j] = half(w[H + j]);
    }
}

struct GemmArgs { int M, N, K; int pad; };   // Y is M rows of N floats

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Metal 4: keep the upstream MPP tensor implementation and its host names unchanged.
template <int TM, int TN, int SG>
kernel void gemm_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* Y [[buffer(2)]],
                     constant GemmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}
#else
// Metal 3.2 compatibility surface used by prompt.metal's HC-up kernel. MPP's tensor shapes are (inner, outer);
// slice(0, row) advances by one row, and the destination tile is row-major.
template <typename I, int D> struct dextents;
template <typename I> struct dextents<I, 2> {
    I x, y;
    constexpr dextents(I a, I b) : x(a), y(b) {}
};
struct tensor_inline {};

template <typename T, typename E, typename Inline> struct tensor;
template <typename E, typename Inline> struct tensor<device half, E, Inline> {
    device half* p;
    int inner, rows;
    tensor(device half* q, E e) : p(q), inner(int(e.x)), rows(int(e.y)) {}
    tensor(device half* q, E e, int r) : p(q), inner(int(e.x)), rows(r) {}
    tensor slice(int axis, int offset) const {
        const int delta = axis == 0 ? offset * inner : offset;
        return tensor(p + delta, dextents<int32_t, 2>(inner, rows), axis == 0 ? max(0, rows - offset) : rows);
    }
};
template <typename E, typename Inline> struct tensor<threadgroup float, E, Inline> {
    threadgroup float* p;
    int inner, rows;
    tensor(threadgroup float* q, E e) : p(q), inner(int(e.x)), rows(int(e.y)) {}
    tensor(threadgroup float* q, E e, int r) : p(q), inner(int(e.x)), rows(r) {}
    tensor slice(int axis, int offset) const {
        const int delta = axis == 0 ? offset * inner : offset;
        return tensor(p + delta, dextents<int32_t, 2>(inner, rows), axis == 0 ? max(0, rows - offset) : rows);
    }
};

template <typename T> constant T dynamic_length_v = T(-1);
// In MSL 3.2 class-valued template arguments are unavailable. Pack M and N in an int NTTP; dynamic K is -1.
constexpr int matmul2d_descriptor(int m, int n, int k, bool, bool, bool) {
    return m * 1000000 + n * 1000 + k + 1;
}
template <int SG> struct execution_simdgroups { enum { count = SG }; };

// M4 Pro matrix units operate on 8x8 matrices. Four simdgroups cover a 64x64 tile as four 32x32 subtiles;
// larger compile-time tiles are walked in 32x32 pieces, keeping register use bounded for every host variant.
template <int TM, int TN, int SG>
static inline void m3_gemm_tile(device const half* A, device const half* B, device float* Cd, threadgroup float* Ct,
                                int lda, int ldb, int ldc, int m_valid, int n_valid,
                                ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = TN / 32, NT = (TM / 32) * NB;
    for (int it = int(sg); it < NT; it += SG) {
        const int m0 = (it / NB) * 32, n0 = (it % NB) * 32;
        // Full 32x32 blocks use matrix instructions. A ragged edge is computed with scalar fp32 accumulation so
        // neither the device inputs nor the output are read or written outside their declared extents.
        if (m0 + 32 <= m_valid && n0 + 32 <= n_valid) {
            simdgroup_float8x8 acc[4][4];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int k = 0; k < lda; k += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], A + (m0 + 8 * i) * lda + k, lda);
                for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], B + (n0 + 8 * j) * ldb + k, ldb, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    if (Cd != nullptr) simdgroup_store(acc[i][j], Cd + (m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
                    else simdgroup_store(acc[i][j], Ct + (m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
                }
        } else {
            for (int e = int(lane); e < 32 * 32; e += 32) {
                const int r = e / 32, c = e % 32, mr = m0 + r, nc = n0 + c;
                if (mr < m_valid && nc < n_valid) {
                    float sum = 0.0f;
                    for (int k = 0; k < lda; ++k) sum = fma(float(A[mr * lda + k]), float(B[nc * ldb + k]), sum);
                    if (Cd != nullptr) Cd[mr * ldc + nc] = sum;
                    else Ct[mr * ldc + nc] = sum;
                }
            }
        }
    }
}

// Aligned dense dimensions can store 8x8 results straight to device memory. A tile only contains full 8x8
// outputs or padding, so a partial 32x32 host tile never falls back to scalar K loops.
// Fast full-tile path: single-stage 32-K threadgroup staging (8 KiB for 64x64) halves device memory traffic
// while keeping high occupancy on Apple9's 32 KiB threadgroup memory.
template <int TM, int TN, int SG>
static inline void m3_gemm_aligned(device const half* A, device const half* B, device float* C,
                                   threadgroup half* sm_buf, int lda, int ldc,
                                   int m_valid, int n_valid, ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = TN / 32, NT = (TM / 32) * NB;
    constexpr int TK = 32, SA = TK + 8;
    constexpr bool USE_TG = (TM * SA + TN * SA) * 2 <= 16384 && NT == SG;
    if (USE_TG && m_valid == TM && n_valid == TN && (lda & 31) == 0) {
        threadgroup half* As = sm_buf;
        threadgroup half* Bs = sm_buf + TM * SA;
        const int tid = int(sg) * 32 + int(lane);
        const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
        simdgroup_float8x8 acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        constexpr int NTH = SG * 32;
        constexpr int A_VEC = (TM * TK) / 4;
        constexpr int B_VEC = (TN * TK) / 4;
        for (int k0 = 0; k0 < lda; k0 += TK) {
            for (int idx = tid; idx < A_VEC; idx += NTH) {
                const int r = idx >> 3;
                const int c4 = (idx & 7) << 2;
                *(threadgroup half4*)(As + r * SA + c4) = *(device const half4*)(A + r * lda + k0 + c4);
            }
            for (int idx = tid; idx < B_VEC; idx += NTH) {
                const int r = idx >> 3;
                const int c4 = (idx & 7) << 2;
                *(threadgroup half4*)(Bs + r * SA + c4) = *(device const half4*)(B + r * lda + k0 + c4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
                for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], C + (m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
        return;
    }
    for (int it = int(sg); it < NT; it += SG) {
        const int m0 = (it / NB) * 32, n0 = (it % NB) * 32;
        simdgroup_float8x8 acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int k = 0; k < lda; k += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) {
                const int r = m0 + 8 * i;
                simdgroup_load(ma[i], A + min(r, m_valid - 8) * lda + k, lda);
            }
            for (int j = 0; j < 4; ++j) {
                const int c = n0 + 8 * j;
                simdgroup_load(mb[j], B + min(c, n_valid - 8) * lda + k, lda, ulong2(0, 0), true);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    if (m0 + 8 * i < m_valid && n0 + 8 * j < n_valid)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                if (m0 + 8 * i + 8 <= m_valid && n0 + 8 * j + 8 <= n_valid)
                    simdgroup_store(acc[i][j], C + (m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
    }
}

// Fast coalesced half4-reduction path for narrow column tiles (1 <= n_valid < 8, e.g. HC N=260 tail en=4, shared gate N=1).
// Eliminates the 30/32-lane-idle scalar fallback that previously consumed 45% of Metal 3 prefill time.
template <int TM, int TN, int SG>
static inline void m3_gemm_narrow_n(device const half* A, device const half* B, device float* C, int K, int ldc,
                                    int m_valid, int n_valid,
                                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int r = int(sg); r < m_valid; r += SG) {
        device const half* ar = A + ulong(r) * ulong(K);
        float4 acc[7];
        for (int c = 0; c < n_valid; ++c) acc[c] = float4(0.0f);
        for (int k = int(lane) * 4; k < K; k += 128) {
            const float4 xv = float4(*(device const half4*)(ar + k));
            for (int c = 0; c < n_valid; ++c) {
                const float4 wv = float4(*(device const half4*)(B + ulong(c) * ulong(K) + k));
                acc[c] = fma(xv, wv, acc[c]);
            }
        }
        for (int c = 0; c < n_valid; ++c) {
            const float s = simd_sum((acc[c].x + acc[c].y) + (acc[c].z + acc[c].w));
            if (lane == 0) C[ulong(r) * ulong(ldc) + c] = s;
        }
    }
}

// The uncommon K-tail / sub-8 output fallback stays bounds-safe for arbitrary dynamic extents.
template <int TM, int TN, int SG>
static inline void m3_gemm_scalar(device const half* A, device const half* B, device float* C, int K, int ldc,
                                  int m_valid, int n_valid,
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    for (int e = int(sg) * 32 + int(lane); e < TM * TN; e += SG * 32) {
        const int r = e / TN, c = e % TN;
        if (r < m_valid && c < n_valid) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum = fma(float(A[r * K + k]), float(B[c * K + k]), sum);
            C[r * ldc + c] = sum;
        }
    }
}

// Ragged M/N edges use the same matrix instructions. The source tile for a partial output block is shifted back
// to the last complete 8 rows/columns, then only the requested cells are copied out. One 8x8 scratch tile per
// SIMD group is reused for at most seven partial blocks, keeping static threadgroup storage small.
template <int TM, int TN, int SG>
static inline void m3_gemm_ragged(device const half* A, device const half* B, device float* C,
                                  threadgroup float* spill, int lda, int ldc, int m_valid, int n_valid,
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = TN / 32, NT = (TM / 32) * NB, ROUNDS = (NT + SG - 1) / SG;
    threadgroup float* local = spill + int(sg) * 64;
    for (int round = 0; round < ROUNDS; ++round) {
        const int it = round * SG + int(sg);
        const int m0 = (it / NB) * 32, n0 = (it % NB) * 32;
        const int mv = m_valid - m0, nv = n_valid - n0;
        const bool active = it < NT && mv > 0 && nv > 0;
        simdgroup_float8x8 acc[4][4];
        if (active) {
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int k = 0; k < lda; k += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) {
                    const int r = 8 * i;
                    simdgroup_load(ma[i], A + (m0 + min(r, mv - 8)) * lda + k, lda);
                }
                for (int j = 0; j < 4; ++j) {
                    const int c = 8 * j;
                    simdgroup_load(mb[j], B + (n0 + min(c, nv - 8)) * lda + k, lda, ulong2(0, 0), true);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        if (8 * i < mv && 8 * j < nv)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    const int r = 8 * i, c = 8 * j;
                    if (r < mv && c < nv && r + 8 <= mv && c + 8 <= nv)
                        simdgroup_store(acc[i][j], C + (m0 + r) * ldc + n0 + c, ldc);
                }
        }
        const int mt = mv > 0 && mv < 32 && (mv & 7) ? (mv >> 3) : -1;
        const int nt = nv > 0 && nv < 32 && (nv & 7) ? (nv >> 3) : -1;
        for (int slot = 0; slot < 7; ++slot) {
            int ei = -1, ej = -1;
            if (mt >= 0 && nt >= 0) {
                if (slot < 4) { ei = mt; ej = slot; }
                else { ei = slot - 4; if (ei >= mt) ++ei; ej = nt; }
            } else if (mt >= 0 && slot < 4) {
                ei = mt; ej = slot;
            } else if (nt >= 0 && slot < 4) {
                ei = slot; ej = nt;
            }
            const int r = 8 * ei, c = 8 * ej;
            const bool save = active && ei >= 0 && ej >= 0 && r < mv && c < nv && (r + 8 > mv || c + 8 > nv);
            if (save) simdgroup_store(acc[ei][ej], local, 8);
            // Every SIMD group reaches both barriers for every edge slot; only its local copy/store work is conditional.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (save) {
                const int source_r = min(r, mv - 8), source_c = min(c, nv - 8);
                for (int q = int(lane); q < 64; q += 32) {
                    const int rr = q >> 3, cc = q & 7, sr = source_r + rr, sc = source_c + cc;
                    if (sr >= r && sr < min(r + 8, mv) && sc >= c && sc < min(c + 8, nv))
                        C[(m0 + sr) * ldc + n0 + sc] = local[q];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// This deliberately mirrors only the dense matmul surface consumed by prompt.metal's gemm_hc_up, not MPP's
// cooperative tensor API. The window uses the 64x64, four-simdgroup form and the same fp16 operands/fp32 result.
template <int Desc, typename Exec> struct matmul2d {
    enum { M = Desc / 1000000, N = (Desc / 1000) % 1000 };
    template <typename TA, typename TB, typename TC>
    void run_with_ids(TA a, TB b, TC c, ushort sg, ushort lane) const {
        m3_gemm_tile<M, N, Exec::count>(a.p, b.p, nullptr, c.p, a.inner, b.inner, N,
                                       min(M, a.rows), min(N, b.rows), sg, lane);
    }
};
template <int TM, int TN, int SG>
kernel void gemm_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* Y [[buffer(2)]],
                     constant GemmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const int m0 = int(tg.y) * TM, n0 = int(tg.x) * TN;
    constexpr int SA = 40;
    constexpr bool USE_TG = (TM * SA + TN * SA) * 2 <= 16384 && ((TM / 32) * (TN / 32) == SG);
    threadgroup union {
        half sm_buf[USE_TG ? (TM + TN) * SA : 1];
        float spill[SG][64];
    } tg_mem;
    device const half* x = A + m0 * a.K;
    device const half* w = B + n0 * a.K;
    device float* y = Y + m0 * a.N + n0;
    const int mv = a.M - m0, nv = a.N - n0;
    const int em = min(mv, TM), en = min(nv, TN);
    if (en > 0 && en < 8 && a.K > 0 && (a.K & 3) == 0) {
        m3_gemm_narrow_n<TM, TN, SG>(x, w, y, a.K, a.N, em, en, sg, lane);
    } else if (a.K < 0 || (a.K & 7) != 0 || em < 8 || en < 8 || (a.N & 3) != 0) {
        m3_gemm_scalar<TM, TN, SG>(x, w, y, a.K, a.N, em, en, sg, lane);
    } else if ((em & 7) == 0 && (en & 7) == 0) {
        m3_gemm_aligned<TM, TN, SG>(x, w, y, tg_mem.sm_buf, a.K, a.N, em, en, sg, lane);
    } else {
        m3_gemm_ragged<TM, TN, SG>(x, w, y, &tg_mem.spill[0][0], a.K, a.N, em, en, sg, lane);
    }
}
#endif

#define DQ(F) template [[host_name("dq_f16_" #F)]] kernel decltype(dq_f16<F>) dq_f16<F>;
#define DQ_(F) DQ(F)
DQ_(T_F32) DQ_(T_BF16) DQ_(T_Q8_0) DQ_(T_Q4_0) DQ_(T_Q5_0) DQ_(T_IQ4_NL) DQ_(T_IQ4_XS) DQ_(T_Q2_0) DQ_(T_IQ3_XXS) DQ_(T_IQ3_S)
DQ_(T_Q2_K) DQ_(T_Q3_K) DQ_(T_Q4_K) DQ_(T_Q5_K) DQ_(T_Q6_K) DQ_(T_NVFP4)
template [[host_name("gemm_f16_64_64_4")]] kernel decltype(gemm_f16<64, 64, 4>) gemm_f16<64, 64, 4>;
template [[host_name("gemm_f16_128_64_4")]] kernel decltype(gemm_f16<128, 64, 4>) gemm_f16<128, 64, 4>;
template [[host_name("gemm_f16_64_128_4")]] kernel decltype(gemm_f16<64, 128, 4>) gemm_f16<64, 128, 4>;
template [[host_name("gemm_f16_64_32_4")]] kernel decltype(gemm_f16<64, 32, 4>) gemm_f16<64, 32, 4>;
template [[host_name("gemm_f16_128_128_4")]] kernel decltype(gemm_f16<128, 128, 4>) gemm_f16<128, 128, 4>;
template [[host_name("gemm_f16_128_128_8")]] kernel decltype(gemm_f16<128, 128, 8>) gemm_f16<128, 128, 8>;
template [[host_name("gemm_f16_128_64_8")]] kernel decltype(gemm_f16<128, 64, 8>) gemm_f16<128, 64, 8>;
template [[host_name("gemm_f16_64_128_8")]] kernel decltype(gemm_f16<64, 128, 8>) gemm_f16<64, 128, 8>;
template [[host_name("gemm_f16_64_64_8")]] kernel decltype(gemm_f16<64, 64, 8>) gemm_f16<64, 64, 8>;
template [[host_name("gemm_f16_256_64_8")]] kernel decltype(gemm_f16<256, 64, 8>) gemm_f16<256, 64, 8>;
template [[host_name("gemm_f16_64_256_8")]] kernel decltype(gemm_f16<64, 256, 8>) gemm_f16<64, 256, 8>;
template [[host_name("gemm_f16_128_32_4")]] kernel decltype(gemm_f16<128, 32, 4>) gemm_f16<128, 32, 4>;
template [[host_name("gemm_f16_32_128_4")]] kernel decltype(gemm_f16<32, 128, 4>) gemm_f16<32, 128, 4>;
template [[host_name("gemm_f16_64_32_2")]] kernel decltype(gemm_f16<64, 32, 2>) gemm_f16<64, 32, 2>;
template [[host_name("gemm_f16_64_16_2")]] kernel decltype(gemm_f16<64, 16, 2>) gemm_f16<64, 16, 2>;
