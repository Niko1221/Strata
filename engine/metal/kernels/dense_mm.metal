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
// Fast full-tile path: 10 KiB TK=16 ping-pong double-buffered A+B (SA=20: 2*(64+64)*20*2 = 10,240 B -> 3 TGs/core
// on Apple9's 32 KiB TG mem), overlapping next-16K device loads with 32x simdgroup_mma at 1 barrier per K-step.
template <int TM, int TN, int SG>
static inline void m3_gemm_aligned(device const half* A, device const half* B, device float* C,
                                   threadgroup half* sm_buf, int lda, int ldc,
                                   int m_valid, int n_valid, ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = TN / 32, NT = (TM / 32) * NB;
    constexpr int TK = 16, SA = TK + 4;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr bool USE_DB16 = (STAGE * 2 * 2) <= 10240 && NT == SG;
    if (USE_DB16 && m_valid == TM && n_valid == TN && (lda & 15) == 0 && lda > 0) {
        const int tid = int(sg) * 32 + int(lane);
        const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
        simdgroup_float8x8 acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        constexpr int NTH = SG * 32;
        constexpr int A_VEC = (TM * TK) / 4;
        constexpr int B_VEC = (TN * TK) / 4;
        // Preload k0 = 0 into stage 0
        for (int idx = tid; idx < A_VEC; idx += NTH) {
            const int r = idx >> 2, c4 = (idx & 3) << 2;
            *(threadgroup half4*)(sm_buf + r * SA + c4) = *(device const half4*)(A + ulong(r) * lda + c4);
        }
        for (int idx = tid; idx < B_VEC; idx += NTH) {
            const int r = idx >> 2, c4 = (idx & 3) << 2;
            *(threadgroup half4*)(sm_buf + TM * SA + r * SA + c4) = *(device const half4*)(B + ulong(r) * lda + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int st = 0;
        for (int k0 = 0; k0 < lda; k0 += TK) {
            const int nk = k0 + TK, nst = st ^ 1;
            if (nk < lda) {
                threadgroup half* As_n = sm_buf + nst * STAGE;
                threadgroup half* Bs_n = As_n + TM * SA;
                for (int idx = tid; idx < A_VEC; idx += NTH) {
                    const int r = idx >> 2, c4 = (idx & 3) << 2;
                    *(threadgroup half4*)(As_n + r * SA + c4) = *(device const half4*)(A + ulong(r) * lda + nk + c4);
                }
                for (int idx = tid; idx < B_VEC; idx += NTH) {
                    const int r = idx >> 2, c4 = (idx & 3) << 2;
                    *(threadgroup half4*)(Bs_n + r * SA + c4) = *(device const half4*)(B + ulong(r) * lda + nk + c4);
                }
            }
            threadgroup const half* As = sm_buf + st * STAGE;
            threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
                for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            if (nk < lda) threadgroup_barrier(mem_flags::mem_threadgroup);
            st = nst;
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], C + ulong(m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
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
    constexpr int STAGE = (TM + TN) * 20;
    constexpr int SM_ELEMS = ((STAGE * 2 * 2) <= 10240 && (TM / 32) * (TN / 32) == SG) ? (STAGE * 2) : 1;
    threadgroup union {
        half sm_buf[SM_ELEMS];
        float spill[SG][64];
    } tg_mem;
    device const half* x = A + ulong(m0) * a.K;
    device const half* w = B + ulong(n0) * a.K;
    device float* y = Y + ulong(m0) * a.N + n0;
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

// ---- Fused quantized dense prefill GEMM (qmm_f16): eliminates two-pass dq_f16 -> DRAM -> gemm_f16 round-trip.
// 10 KiB TK=16 ping-pong double-buffered A+B (SA=20: 2*(64+64)*20*2 = 10,240 B -> 3 TGs/core on Apple9's 32 KiB TG mem),
// overlapping next-16K A load + quantized B unpack directly with current-16K 32x simdgroup_mma at 1 barrier per K-step.
struct QmmArgs {
    int M, N, K, ldc;
    uint row_bytes;
    int col_off;
};

template <int F, int TN, int SA, int NTH>
static inline void qmm_load_b16(device const uchar* W, uint row_bytes, int n0, int k0,
                                threadgroup half* Bs, int tid) {
    // 2 threads per weight row: each thread decodes 8 elements of the 16-wide K-slice (exact 1 iter when NTH == TN*2).
    const int h = (k0 >> 4) & 1;
    for (int t = tid; t < TN * 2; t += NTH) {
        const int r = t >> 1, p = t & 1;
        device const uchar* row = W + ulong(n0 + r) * row_bytes;
        threadgroup half* dst = Bs + r * SA + p * 8;
        if (F == T_Q8_0) {
            device const uchar* b = row + ulong(k0 >> 5) * 34u;
            const half dh = as_type<half>(*(device const ushort*)b);
            const ushort4 w = ushort4(*(device const packed_ushort4*)(b + 2 + h * 16 + p * 8));
            *(threadgroup half4*)(dst + 0) = half4(as_type<char4>(w.xy)) * dh;
            *(threadgroup half4*)(dst + 4) = half4(as_type<char4>(w.zw)) * dh;
        } else if (F == T_Q5_K) {
            device const uchar* b = row + ulong(k0 >> 8) * 176u;
            const int sub = (k0 >> 5) & 7;
            const int c = sub >> 1, hi = sub & 1;
            const float d = rdh(b), dm = rdh(b + 2);
            float sc, mn;
            scale_min_k4(sub, b + 4, sc, mn);
            const float dd = d * sc, mm = dm * mn;
            device const uchar4* ql4 = (device const uchar4*)(b + 48 + 32 * c + h * 16 + p * 8);
            device const uchar4* qh4 = (device const uchar4*)(b + 16 + h * 16 + p * 8);
            const uchar um = uchar(1u << sub);
#pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                const uchar4 qv = ql4[j], hv = qh4[j];
                const uchar4 lo = hi ? (qv >> 4) : (qv & uchar4(15));
                const uchar4 hb = select(uchar4(0), uchar4(16), (hv & uchar4(um)) != uchar4(0));
                *(threadgroup half4*)(dst + j * 4) = half4(fma(float4(lo + hb), float4(dd), float4(-mm)));
            }
        } else if (F == T_BF16) {
            device const uint4* pv = (device const uint4*)(row + ulong(k0) * 2u + ulong(p) * 16u);
            const uint4 a0 = pv[0];
            *(threadgroup half4*)(dst + 0) = half4(
                half(as_type<float>(a0.x << 16)), half(as_type<float>(a0.x & 0xFFFF0000u)),
                half(as_type<float>(a0.y << 16)), half(as_type<float>(a0.y & 0xFFFF0000u)));
            *(threadgroup half4*)(dst + 4) = half4(
                half(as_type<float>(a0.z << 16)), half(as_type<float>(a0.z & 0xFFFF0000u)),
                half(as_type<float>(a0.w << 16)), half(as_type<float>(a0.w & 0xFFFF0000u)));
        }
    }
}

template <int F, int TM, int TN, int SG>
static inline void qmm_tile_db16(device const half* Ap, device const uchar* W, device float* Cp,
                                 threadgroup half* sm_buf, int n0_blk, int K, int ldc, uint row_bytes,
                                 ushort sg, ushort lane) {
    constexpr int NB = TN / 32, TK = 16, SA = TK + 4, NTH = SG * 32;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr int A_VEC = (TM * TK) / 4;
    const int tid = int(sg) * 32 + int(lane);
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Preload k0 = 0 into stage 0
    for (int idx = tid; idx < A_VEC; idx += NTH) {
        const int r = idx >> 2, c4 = (idx & 3) << 2;
        *(threadgroup half4*)(sm_buf + r * SA + c4) = *(device const half4*)(Ap + ulong(r) * K + c4);
    }
    qmm_load_b16<F, TN, SA, NTH>(W, row_bytes, n0_blk, 0, sm_buf + TM * SA, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = sm_buf + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            for (int idx = tid; idx < A_VEC; idx += NTH) {
                const int r = idx >> 2, c4 = (idx & 3) << 2;
                *(threadgroup half4*)(As_n + r * SA + c4) = *(device const half4*)(Ap + ulong(r) * K + nk + c4);
            }
            qmm_load_b16<F, TN, SA, NTH>(W, row_bytes, n0_blk, nk, Bs_n, tid);
        }
        threadgroup const half* As = sm_buf + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
}

template <int F, int TM, int TN, int SG>
kernel void qmm_f16(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                    device float* Y [[buffer(2)]], constant QmmArgs& a [[buffer(3)]],
                    uint3 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int STAGE = (TM + TN) * 20;
    threadgroup half sm_buf[STAGE * 2];
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    qmm_tile_db16<F, TM, TN, SG>(A + ulong(m0_blk) * a.K, W, Y + ulong(m0_blk) * a.ldc + a.col_off + n0_blk,
                                 sm_buf, n0_blk, a.K, a.ldc, a.row_bytes, sg, lane);
}

static inline void qmm_unpack_q8_16(device const uchar* b, int half_idx, threadgroup half* dst) {
    const half dh = as_type<half>(*(device const ushort*)b);
    device const packed_ushort4* uv = (device const packed_ushort4*)(b + 2 + half_idx * 16);
    const ushort4 w0 = ushort4(uv[0]), w1 = ushort4(uv[1]);
    *(threadgroup half4*)(dst + 0)  = half4(as_type<char4>(w0.xy)) * dh;
    *(threadgroup half4*)(dst + 4)  = half4(as_type<char4>(w0.zw)) * dh;
    *(threadgroup half4*)(dst + 8)  = half4(as_type<char4>(w1.xy)) * dh;
    *(threadgroup half4*)(dst + 12) = half4(as_type<char4>(w1.zw)) * dh;
}

// 16 KiB exact double-buffered TK=32 Q8_0 dense prefill tile (SA=32 -> 2*(64+64)*32*2 = 16,384 B -> 2 TGs/core on M4):
// halves threadgroup barriers (K/32), uses 128-bit ulong2 A loads (2 per thread, zero loop), decodes 16 Q8_0 weights per
// thread with 2x 64-bit loads + native f16x4 multiply, and executes 64 simdgroup_mma ops between barriers.
static inline void qmm_tile_q8_db32(device const half* Ap, device const uchar* W, device float* Cp,
                                    threadgroup half* sm_buf, int n0_blk, int K, int ldc, uint row_bytes,
                                    ushort sg, ushort lane) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, NB = 2;
    constexpr int STAGE = (TM + TN) * SA;   // 4096 halfs = 8192 B
    const int tid = int(sg) * 32 + int(lane);
    const int r = tid >> 1, p = tid & 1, c16 = p << 4;
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
    device const uchar* w_row = W + ulong(n0_blk + r) * row_bytes;
    device const half* a_row = Ap + ulong(r) * K + c16;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Preload k0 = 0 into stage 0
    {
        device const ulong2* asrc = (device const ulong2*)a_row;
        threadgroup ulong2* adst = (threadgroup ulong2*)(sm_buf + r * SA + c16);
        adst[0] = asrc[0];
        adst[1] = asrc[1];
        qmm_unpack_q8_16(w_row, p, sm_buf + TM * SA + r * SA + c16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = sm_buf + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            device const ulong2* asrc = (device const ulong2*)(a_row + nk);
            threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            qmm_unpack_q8_16(w_row + ulong(nk >> 5) * 34u, p, Bs_n + r * SA + c16);
        }
        threadgroup const half* As = sm_buf + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
}

kernel void qmm_f16_8_64_64_4_k32(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                                  device float* Y [[buffer(2)]], constant QmmArgs& a [[buffer(3)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sm_buf[(64 + 64) * 32 * 2];
    const int m0_blk = int(tg.y) * 64, n0_blk = int(tg.x) * 64;
    qmm_tile_q8_db32(A + ulong(m0_blk) * a.K, W, Y + ulong(m0_blk) * a.ldc + a.col_off + n0_blk,
                     sm_buf, n0_blk, a.K, a.ldc, a.row_bytes, sg, lane);
}

// Direct Q8_0 narrow-N GEMV/GEMM for HC inject (n_valid = HC = 4, K = 8192): eliminates dq_f16_8 on hc_inject.
// 4 lanes per 32-element Q8_0 block (8 elements/lane) for coalesced 32-byte reads of A and Winj.
static inline void m3_qmm_narrow_n_q8(device const half* A, device const uchar* Winj, device float* C,
                                      int K, int ldc, int m_valid, int n_valid, uint row_bytes,
                                      ushort sg, ushort lane) {
    const int nb = K >> 5;
    const int b_lane = int(lane >> 2), sub = int(lane & 3);
    for (int r = int(sg); r < m_valid; r += 4) {
        device const half* ar = A + ulong(r) * ulong(K);
        float acc[7];
        for (int c = 0; c < n_valid; ++c) acc[c] = 0.0f;
        for (int bi = b_lane; bi < nb; bi += 8) {
            device const half4* ap = (device const half4*)(ar + (bi << 5) + (sub << 3));
            const float4 x0 = float4(ap[0]), x1 = float4(ap[1]);
            for (int c = 0; c < n_valid; ++c) {
                device const uchar* bp = Winj + ulong(c) * row_bytes + ulong(bi) * 34u;
                const float d = rdh(bp);
                const ushort4 w = ushort4(*(device const packed_ushort4*)(bp + 2 + (sub << 3)));
                const float4 q0 = float4(as_type<char4>(w.xy));
                const float4 q1 = float4(as_type<char4>(w.zw));
                const float4 p = fma(x1, q1, x0 * q0);
                acc[c] = fma(d, (p.x + p.y) + (p.z + p.w), acc[c]);
            }
        }
        for (int c = 0; c < n_valid; ++c) {
            const float s = simd_sum(acc[c]);
            if (lane == 0) C[ulong(r) * ulong(ldc) + c] = s;
        }
    }
}

// Single-dispatch fused HC down (Q8_0, N=LR=256) + HC inject (FP16, N=HC=4) -> Y[M][LR + HC].
#if !(defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400)
kernel void qmm_hc_down_q8_64_64_4(device const half* A [[buffer(0)]], device const uchar* Wdn [[buffer(1)]],
                                   device const half* Winj [[buffer(2)]], device float* Y [[buffer(3)]],
                                   constant QmmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int STAGE = (64 + 64) * 20;
    threadgroup half sm_buf[STAGE * 2];
    const int m0_blk = int(tg.y) * 64, n0_blk = int(tg.x) * 64;
    device const half* Ap = A + ulong(m0_blk) * a.K;
    if (n0_blk < a.N) {
        qmm_tile_db16<T_Q8_0, 64, 64, 4>(Ap, Wdn, Y + ulong(m0_blk) * a.ldc + n0_blk,
                                         sm_buf, n0_blk, a.K, a.ldc, a.row_bytes, sg, lane);
    } else {
        const int en = a.ldc - a.N;
        m3_gemm_narrow_n<64, 64, 4>(Ap, Winj, Y + ulong(m0_blk) * a.ldc + a.N, a.K, a.ldc, 64, en, sg, lane);
    }
}
#endif

// Zero-dq_f16_8 fused HC down (Q8_0 TK=32) + HC inject (direct Q8_0 narrow-N) + gr_epi_down -> lo_h[M][LR], inj[M][HC].
// Aliases float ot[64*64] with half sm[(64+64)*32*2] inside the exact 16 KiB union (zero extra TG mem, 2 TGs/core),
// eliminating all 80 gr_epi_down dispatches, 80 barriers, and FP32 V buffer DRAM round-trips per chunk.
kernel void qmm_hc_down_epi_q8_k32_64_64_4(device const half* A [[buffer(0)]], device const uchar* Wdn [[buffer(1)]],
                                           device const uchar* Winj [[buffer(2)]], device half* lo_h [[buffer(3)]],
                                           device float* inj [[buffer(4)]], constant QmmArgs& a [[buffer(5)]],
                                           uint3 tg [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, STAGE = (TM + TN) * SA;
    threadgroup union {
        float ot[TM * TN];
        half sm[STAGE * 2];
    } u;
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    device const half* Ap = A + ulong(m0_blk) * a.K;
    if (n0_blk < a.N) {
        const int tid = int(sg) * 32 + int(lane);
        const int r = tid >> 1, p = tid & 1, c16 = p << 4;
        const int m0 = (int(sg) / 2) * 32, n0 = (int(sg) % 2) * 32;
        device const uchar* w_row = Wdn + ulong(n0_blk + r) * a.row_bytes;
        device const half* a_row = Ap + ulong(r) * a.K + c16;

        simdgroup_float8x8 acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        {
            device const ulong2* asrc = (device const ulong2*)a_row;
            threadgroup ulong2* adst = (threadgroup ulong2*)(u.sm + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            qmm_unpack_q8_16(w_row, p, u.sm + TM * SA + r * SA + c16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int st = 0;
        for (int k0 = 0; k0 < a.K; k0 += TK) {
            const int nk = k0 + TK, nst = st ^ 1;
            if (nk < a.K) {
                threadgroup half* As_n = u.sm + nst * STAGE;
                threadgroup half* Bs_n = As_n + TM * SA;
                device const ulong2* asrc = (device const ulong2*)(a_row + nk);
                threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
                adst[0] = asrc[0];
                adst[1] = asrc[1];
                qmm_unpack_q8_16(w_row + ulong(nk >> 5) * 34u, p, Bs_n + r * SA + c16);
            }
            threadgroup const half* As = u.sm + st * STAGE;
            threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
                for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            if (nk < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
            st = nst;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], u.ot + (m0 + 8 * i) * TN + n0 + 8 * j, TN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_hc = 1.0f / float(a.ldc - a.N);
        for (int idx4 = tid; idx4 < (TM * TN) / 4; idx4 += 128) {
            const int rr = idx4 >> 4, c4 = (idx4 & 15) << 2;
            const float4 z = *(threadgroup const float4*)(u.ot + rr * TN + c4) * inv_hc;
            *(device half4*)(lo_h + ulong(m0_blk + rr) * a.N + n0_blk + c4) = half4(z / (1.0f + exp(-z)));
        }
    } else {
        const int en = a.ldc - a.N;
        m3_qmm_narrow_n_q8(Ap, Winj, inj + ulong(m0_blk) * en, a.K, en, 64, en, a.row_bytes, sg, lane);
    }
}

static inline void qmm_unpack_bf16_16(device const uchar* p, threadgroup half* dst) {
    device const uint4* pv = (device const uint4*)p;
    const uint4 a0 = pv[0], a1 = pv[1];
    *(threadgroup half4*)(dst + 0)  = half4(half(as_type<float>(a0.x << 16)), half(as_type<float>(a0.x & 0xFFFF0000u)),
                                            half(as_type<float>(a0.y << 16)), half(as_type<float>(a0.y & 0xFFFF0000u)));
    *(threadgroup half4*)(dst + 4)  = half4(half(as_type<float>(a0.z << 16)), half(as_type<float>(a0.z & 0xFFFF0000u)),
                                            half(as_type<float>(a0.w << 16)), half(as_type<float>(a0.w & 0xFFFF0000u)));
    *(threadgroup half4*)(dst + 8)  = half4(half(as_type<float>(a1.x << 16)), half(as_type<float>(a1.x & 0xFFFF0000u)),
                                            half(as_type<float>(a1.y << 16)), half(as_type<float>(a1.y & 0xFFFF0000u)));
    *(threadgroup half4*)(dst + 12) = half4(half(as_type<float>(a1.z << 16)), half(as_type<float>(a1.z & 0xFFFF0000u)),
                                            half(as_type<float>(a1.w << 16)), half(as_type<float>(a1.w & 0xFFFF0000u)));
}

// 16 KiB exact double-buffered TK=32 BF16 dense prefill tile (SA=32, 2 TGs/core, halves barriers & uses ulong2 A loads).
kernel void qmm_f16_30_64_64_4_k32(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                                   device float* Y [[buffer(2)]], constant QmmArgs& a [[buffer(3)]],
                                   uint3 tg [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, STAGE = (TM + TN) * SA;
    threadgroup half sm_buf[STAGE * 2];
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int tid = int(sg) * 32 + int(lane);
    const int r = tid >> 1, p = tid & 1, c16 = p << 4;
    const int m0 = (int(sg) / 2) * 32, n0 = (int(sg) % 2) * 32;
    device const uchar* w_row = W + ulong(n0_blk + r) * a.row_bytes + ulong(c16) * 2u;
    device const half* a_row = A + ulong(m0_blk + r) * a.K + c16;
    device float* Cp = Y + ulong(m0_blk) * a.ldc + a.col_off + n0_blk;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    {
        device const ulong2* asrc = (device const ulong2*)a_row;
        threadgroup ulong2* adst = (threadgroup ulong2*)(sm_buf + r * SA + c16);
        adst[0] = asrc[0];
        adst[1] = asrc[1];
        qmm_unpack_bf16_16(w_row, sm_buf + TM * SA + r * SA + c16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < a.K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < a.K) {
            threadgroup half* As_n = sm_buf + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            device const ulong2* asrc = (device const ulong2*)(a_row + nk);
            threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            qmm_unpack_bf16_16(w_row + ulong(nk) * 2u, Bs_n + r * SA + c16);
        }
        threadgroup const half* As = sm_buf + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * a.ldc + n0 + 8 * j, a.ldc);
}

// Fused pair of two N=32 BF16 matrices (e.g. GDN ssm_alpha + ssm_beta) in one 64x64 TK=32 dispatch:
// reads A once, doubles simdgroups/TG (4 vs 2), halves dispatches and barriers.
kernel void qmm_f16_30_pair_64_64_4_k32(device const half* A [[buffer(0)]], device const uchar* W0 [[buffer(1)]],
                                        device const uchar* W1 [[buffer(2)]], device float* Y [[buffer(3)]],
                                        constant QmmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, STAGE = (TM + TN) * SA;
    threadgroup half sm_buf[STAGE * 2];
    const int m0_blk = int(tg.y) * TM;
    const int tid = int(sg) * 32 + int(lane);
    const int r = tid >> 1, p = tid & 1, c16 = p << 4;
    const int m0 = (int(sg) / 2) * 32, n0 = (int(sg) % 2) * 32;
    device const uchar* w_row = (r < 32 ? W0 + ulong(r) * a.row_bytes : W1 + ulong(r - 32) * a.row_bytes) + ulong(c16) * 2u;
    device const half* a_row = A + ulong(m0_blk + r) * a.K + c16;
    device float* Cp = Y + ulong(m0_blk) * a.ldc + a.col_off;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    {
        device const ulong2* asrc = (device const ulong2*)a_row;
        threadgroup ulong2* adst = (threadgroup ulong2*)(sm_buf + r * SA + c16);
        adst[0] = asrc[0];
        adst[1] = asrc[1];
        qmm_unpack_bf16_16(w_row, sm_buf + TM * SA + r * SA + c16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < a.K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < a.K) {
            threadgroup half* As_n = sm_buf + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            device const ulong2* asrc = (device const ulong2*)(a_row + nk);
            threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            qmm_unpack_bf16_16(w_row + ulong(nk) * 2u, Bs_n + r * SA + c16);
        }
        threadgroup const half* As = sm_buf + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < a.K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * a.ldc + n0 + 8 * j, a.ldc);
}

// Zero-dq_f16_8 fused HC down (Q8_0 TK=32) + HC inject (direct Q8_0 narrow-N) -> Y[M][LR + HC].
kernel void qmm_hc_down_q8_k32_64_64_4(device const half* A [[buffer(0)]], device const uchar* Wdn [[buffer(1)]],
                                       device const uchar* Winj [[buffer(2)]], device float* Y [[buffer(3)]],
                                       constant QmmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sm_buf[(64 + 64) * 32 * 2];
    const int m0_blk = int(tg.y) * 64, n0_blk = int(tg.x) * 64;
    device const half* Ap = A + ulong(m0_blk) * a.K;
    if (n0_blk < a.N) {
        qmm_tile_q8_db32(Ap, Wdn, Y + ulong(m0_blk) * a.ldc + n0_blk,
                         sm_buf, n0_blk, a.K, a.ldc, a.row_bytes, sg, lane);
    } else {
        const int en = a.ldc - a.N;
        m3_qmm_narrow_n_q8(Ap, Winj, Y + ulong(m0_blk) * a.ldc + a.N, a.K, a.ldc, 64, en, a.row_bytes, sg, lane);
    }
}

#define QMM(F, TM, TN, SG) template [[host_name("qmm_f16_" #F "_" #TM "_" #TN "_" #SG)]] kernel decltype(qmm_f16<F, TM, TN, SG>) qmm_f16<F, TM, TN, SG>;
#define QMM_(F, TM, TN, SG) QMM(F, TM, TN, SG)
QMM_(T_Q8_0, 64, 64, 4)
QMM_(T_Q8_0, 64, 32, 2)
QMM_(T_Q5_K, 64, 64, 4)
QMM_(T_BF16, 64, 64, 4)
QMM_(T_BF16, 64, 32, 2)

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
