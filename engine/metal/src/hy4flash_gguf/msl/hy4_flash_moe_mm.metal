// engine/metal/src/hy4flash_gguf/msl/hy4_flash_moe_mm.metal - the routed experts of a PREFILL chunk as a grouped GEMM on the simdgroup
// matrix units.  Prefill may use MMA and a different summation order; fp16 operands are allowed, with fp32
// accumulation.
//
// WHAT IS AND IS NOT THE SAME AS DECODE.  Decode (hy4_flash_moe.metal) is a GEMV per entry whose reduction order is frozen
// for T invariance.  Prefill may sum in another order and (S = half) round each operand once to fp16:
//   * the weights are dequantized with ref_quant's arithmetic in fp32 - the values decode's units multiply by -
//     IQ2_XXS  db * (+-grid), db = d * (0.5 + s) * 0.25;  Q4_K  d1 * q - m1 (d1 = d * sc, m1 = dmin * m) - then
//     stored as S (float: exact; half: one rounding);
//   * the activations are read as fp32 and stored as S the same way; products and sums are fp32;
//   * the clamped SwiGLU, the routing weight applied after the down, and the combine in SLOT order are decode's
//     (the combine is hy4_flash_moe.metal's hy4_flash_moe_combine_latent itself).
// The plan is hy4_flash_moe.metal's (groups = experts with contiguous entries), plus a host-built TILE LIST: one
// (group, first entry) per TM entries of a group.
//
// REUSE.  A threadgroup takes TM entries of one expert x TN outputs and steps K by TK = 32.  Each K step stages the
// tile's x rows and dequantizes TN x 32 weights ONCE into threadgroup memory; the SGM x SGN simdgroups then split the
// TM x TN tile (each TM / SGM rows x TN / SGN columns, (TM / SGM / 8) x (TN / SGN / 8) fp32 8x8 accumulators).  So one
// dequantized weight serves TM entries: TM 64 / 128 at a 4096 chunk (~128 entries an expert) is what moves the
// kernel off the dequantization bound.
//
// Output: each simdgroup stores a finished 8x8 fragment into its own 256 B of threadgroup memory and its 32 lanes
// write the fragment's entries that exist (r < ne), 2 values a lane - no TM x TN output buffer.
#pragma METAL fp contract(off)
#include <metal_simdgroup_matrix>   // simdgroup_float8x8 and friends: named, not inherited from the file order

struct Hy4FlashMmArgs {
    ulong gate_off;     // bytes from an expert's base to its gate matrix (as Hy4FlashMoeArgs)
    ulong up_off;
    ulong down_off;
    ulong gu_stride;
    ulong d_stride;
    uint gu_row;        // bytes per gate/up row
    uint d_row;         // bytes per down row
    uint n_latent;
    uint n_ff;
    uint n_tile;        // tiles in the tile list
    uint off_gexp;      // ints into the plan buffer (hy4_flash_moe.metal's sections)
    uint off_gstart;
    uint off_etok;
    uint off_ew;
    float limit;
};

constant int HY4_FLASH_MM_TK = 32;

// Function constant 60 = 1: ONE running sum over all of K (the default sums each 32-wide K step in a fresh fragment
// and adds it - summation depth 32 + K / 32 instead of K, so more accurate, at the cost of registers).
constant int HY4_FLASH_MM_FLAT [[function_constant(60)]];
constant bool hy4_flash_mm_flat = is_function_constant_defined(HY4_FLASH_MM_FLAT) && HY4_FLASH_MM_FLAT == 1;
static inline void mm_add(thread simdgroup_float8x8& acc, thread simdgroup_float8x8& step) {
    thread auto& a = acc.thread_elements();
    thread auto& b = step.thread_elements();
    a[0] += b[0];
    a[1] += b[1];
}

// ---- 16 consecutive weights, dequantized in fp32, stored as S -------------------------------------------------------
template <int FMT, typename S> struct MmDeq16 {
    static inline void run(device const uchar* row, int k0, threadgroup S* dst, threadgroup const uint*) {
        float w[16];
        Hy4Deq16<FMT>::run(row, k0, w);
        for (int j = 0; j < 16; ++j) dst[j] = S(w[j]);
    }
};

template <typename S> struct MmDeq16<T_IQ2_XXS, S> {
    static inline void run(device const uchar* row, int k0, threadgroup S* dst, threadgroup const uint* tab) {
        device const uchar* b = row + (k0 >> 8) * 66;
        float q[16];
        const float db = deq<T_IQ2_XXS>(b, (k0 & 255) >> 4, q, tab);
        for (int j = 0; j < 16; ++j) dst[j] = S(db * q[j]);
    }
};

template <typename S> struct MmDeq16<T_IQ3_XXS, S> {
    static inline void run(device const uchar* row, int k0, threadgroup S* dst, threadgroup const uint* tab) {
        device const uchar* b = row + (k0 >> 8) * 98;
        float q[16];
        const float db = deq<T_IQ3_XXS>(b, (k0 & 255) >> 4, q, tab);
        for (int j = 0; j < 16; ++j) dst[j] = S(db * q[j]);
    }
};

// x rows of the tile: TM x TK, read as fp32 float4s, stored as S; rows past the tile's entries are zero
template <int TM, typename S, int TK = HY4_FLASH_MM_TK>
static inline void mm_stage_x(device const float* base, device const int* rows, bool by_token, int c, int ne,
                              int width, int k0, threadgroup S* xs, ushort tid, int nt) {
    for (int i = tid; i < TM * TK / 4; i += nt) {
        const int r = i / (TK / 4), q4 = i % (TK / 4);
        float4 v = float4(0.0f);
        if (r < ne) {
            const ulong row = by_token ? (ulong)rows[r] : (ulong)(c + r);
            v = ((device const float4*)(base + row * width + k0))[q4];
        }
        for (int z = 0; z < 4; ++z) xs[4 * i + z] = S(v[z]);
    }
}

// a finished 8x8 fragment (rows r0.., columns n0..) out through the simdgroup's 64 floats: entry rows < ne only
static inline void mm_put8(thread simdgroup_float8x8& f, threadgroup float* scr, ushort lane, int r0, int ne,
                           device float* out, ulong row_stride, int col0, int n_cols, int c,
                           device const int* ew_plan, bool weight) {
    simdgroup_store(f, scr, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int z = 0; z < 2; ++z) {
        const int e = 2 * int(lane) + z, r = r0 + e / 8, col = col0 + e % 8;
        if (r < ne && col < n_cols) {
            float v = scr[e];
            if (weight) v = v * as_type<float>(ew_plan[c + r]);
            out[(ulong)(c + r) * row_stride + col] = v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- gate + up + the clamped SwiGLU ----------------------------------------------------------------------------------
// grid (ceil(n_ff / TN), n_tile); threads SGM * SGN * 32.  tiles[i] = (group, first entry of the tile in the group).
// The threadgroup budget, checked by the compiler instead of by a comment: a tile that does not fit cannot be
// instantiated.  Without it, an over-budget tile compiles and only fails when its pipeline is created.
#define HY4_FLASH_MM_FITS(BYTES) static_assert((BYTES) <= 32768, "the tile's threadgroup memory is over 32 KB")

template <int FMT, int TM, int TN, int SGM, int SGN, typename S>
kernel void hy4_flash_mm_gu(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                      constant Hy4FlashMmArgs& a [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TK = HY4_FLASH_MM_TK, NT = SGM * SGN * 32, MS = TM / SGM, NS = TN / SGN, MF = MS / 8, NF = NS / 8;
    threadgroup uint tab[fmt<FMT>::TAB];
    HY4_FLASH_MM_FITS(sizeof(S) * (TM + 2 * TN) * TK + SGM * SGN * 256 + 4 * fmt<FMT>::TAB);
    threadgroup S xs[TM * TK];
    threadgroup S wg[TN * TK], wu[TN * TK];
    threadgroup float scr[SGM * SGN * 64];
    if (tg.y >= a.n_tile) return;
    if (fmt<FMT>::TAB > 1) load_tab<FMT>(tab, tid, NT);
    const int2 tl = tiles[tg.y];
    if (tl.x < 0) return;   // a padding entry of the tile list (the host fills the tail it did not use)
    const int g = tl.x, c = plan[a.off_gstart + g] + tl.y;
    const int ne = min(TM, plan[a.off_gstart + g + 1] - c);
    device const int* etok = plan + a.off_etok + c;
    device const uchar* E = W + (ulong)plan[a.off_gexp + g] * a.gu_stride;
    const int n0 = int(tg.x) * TN, L = int(a.n_latent);
    const int sm = int(sg) / SGN, sn = int(sg) % SGN;   // this simdgroup's block of the tile
    simdgroup_float8x8 ag[MF][NF], au[MF][NF];
    for (int i = 0; i < MF; ++i)
        for (int j = 0; j < NF; ++j) {
            ag[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            au[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (int k0 = 0; k0 < L; k0 += TK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);   // the previous step's reads are done (and the table is in)
        mm_stage_x<TM, S>(x, etok, true, c, ne, L, k0, xs, tid, NT);
        for (int i = tid; i < 2 * TN * (TK / 16); i += NT) {
            const int mat = i / (TN * (TK / 16)), rem = i % (TN * (TK / 16));
            const int r = rem / (TK / 16), part = rem % (TK / 16);
            const int f = min(n0 + r, int(a.n_ff) - 1);
            device const uchar* row = E + (mat ? a.up_off : a.gate_off) + (ulong)f * a.gu_row;
            MmDeq16<FMT, S>::run(row, k0 + 16 * part, (mat ? wu : wg) + r * TK + 16 * part, tab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sgk[MF][NF], suk[MF][NF];
        if (!hy4_flash_mm_flat)
            for (int i = 0; i < MF; ++i)
                for (int j = 0; j < NF; ++j) {
                    sgk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    suk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_matrix<S, 8, 8> A[MF];
            for (int i = 0; i < MF; ++i) simdgroup_load(A[i], xs + (sm * MS + 8 * i) * TK + kk, TK);
            for (int j = 0; j < NF; ++j) {
                simdgroup_matrix<S, 8, 8> Bg, Bu;   // B[k][n] = w[n][k]: staged rows are outputs, load transposed
                simdgroup_load(Bg, wg + (sn * NS + 8 * j) * TK + kk, TK, ulong2(0, 0), true);
                simdgroup_load(Bu, wu + (sn * NS + 8 * j) * TK + kk, TK, ulong2(0, 0), true);
                for (int i = 0; i < MF; ++i) {
                    if (hy4_flash_mm_flat) {
                        simdgroup_multiply_accumulate(ag[i][j], A[i], Bg, ag[i][j]);
                        simdgroup_multiply_accumulate(au[i][j], A[i], Bu, au[i][j]);
                    } else {
                        simdgroup_multiply_accumulate(sgk[i][j], A[i], Bg, sgk[i][j]);
                        simdgroup_multiply_accumulate(suk[i][j], A[i], Bu, suk[i][j]);
                    }
                }
            }
        }
        if (!hy4_flash_mm_flat)
            for (int i = 0; i < MF; ++i)
                for (int j = 0; j < NF; ++j) {
                    mm_add(ag[i][j], sgk[i][j]);
                    mm_add(au[i][j], suk[i][j]);
                }
    }
    threadgroup float* my = scr + 64 * int(sg);
    for (int i = 0; i < MF; ++i)
        for (int j = 0; j < NF; ++j) {
            thread auto& eg = ag[i][j].thread_elements();
            thread auto& eu = au[i][j].thread_elements();
            for (int t = 0; t < 2; ++t) {   // gate and up fragments share the element layout
                const float g2 = min(eg[t], a.limit), u2 = clamp(eu[t], -a.limit, a.limit);
                eg[t] = hy4_flash_silu(g2) * u2;
            }
            mm_put8(ag[i][j], my, lane, sm * MS + 8 * i, ne, h, a.n_ff, n0 + sn * NS + 8 * j, int(a.n_ff), c, plan,
                    false);
        }
}

// ---- down, with the routing weight applied after the dot ------------------------------------------------------------
// grid (ceil(n_latent / TN), n_tile); threads SGM * SGN * 32.
template <int FMT, int TM, int TN, int SGM, int SGN, typename S>
kernel void hy4_flash_mm_down(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                        device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                        constant Hy4FlashMmArgs& a [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TK = HY4_FLASH_MM_TK, NT = SGM * SGN * 32, MS = TM / SGM, NS = TN / SGN, MF = MS / 8, NF = NS / 8;
    threadgroup uint tab[fmt<FMT>::TAB];
    HY4_FLASH_MM_FITS(sizeof(S) * (TM + TN) * TK + SGM * SGN * 256 + 4 * fmt<FMT>::TAB);
    threadgroup S xs[TM * TK];
    threadgroup S wd[TN * TK];
    threadgroup float scr[SGM * SGN * 64];
    if (tg.y >= a.n_tile) return;
    if (fmt<FMT>::TAB > 1) load_tab<FMT>(tab, tid, NT);
    const int2 tl = tiles[tg.y];
    if (tl.x < 0) return;   // a padding entry of the tile list (the host fills the tail it did not use)
    const int g = tl.x, c = plan[a.off_gstart + g] + tl.y;
    const int ne = min(TM, plan[a.off_gstart + g + 1] - c);
    device const uchar* D = W + (ulong)plan[a.off_gexp + g] * a.d_stride + a.down_off;
    const int n0 = int(tg.x) * TN, F = int(a.n_ff);
    const int sm = int(sg) / SGN, sn = int(sg) % SGN;
    simdgroup_float8x8 ac[MF][NF];
    for (int i = 0; i < MF; ++i)
        for (int j = 0; j < NF; ++j) ac[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < F; k0 += TK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_stage_x<TM, S>(h, plan, false, c, ne, F, k0, xs, tid, NT);
        for (int i = tid; i < TN * (TK / 16); i += NT) {
            const int r = i / (TK / 16), part = i % (TK / 16);
            const int d = min(n0 + r, int(a.n_latent) - 1);
            MmDeq16<FMT, S>::run(D + (ulong)d * a.d_row, k0 + 16 * part, wd + r * TK + 16 * part, tab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sk[MF][NF];
        if (!hy4_flash_mm_flat)
            for (int i = 0; i < MF; ++i)
                for (int j = 0; j < NF; ++j) sk[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_matrix<S, 8, 8> A[MF];
            for (int i = 0; i < MF; ++i) simdgroup_load(A[i], xs + (sm * MS + 8 * i) * TK + kk, TK);
            for (int j = 0; j < NF; ++j) {
                simdgroup_matrix<S, 8, 8> B;
                simdgroup_load(B, wd + (sn * NS + 8 * j) * TK + kk, TK, ulong2(0, 0), true);
                for (int i = 0; i < MF; ++i) {
                    if (hy4_flash_mm_flat) simdgroup_multiply_accumulate(ac[i][j], A[i], B, ac[i][j]);
                    else simdgroup_multiply_accumulate(sk[i][j], A[i], B, sk[i][j]);
                }
            }
        }
        if (!hy4_flash_mm_flat)
            for (int i = 0; i < MF; ++i)
                for (int j = 0; j < NF; ++j) mm_add(ac[i][j], sk[i][j]);
    }
    threadgroup float* my = scr + 64 * int(sg);
    for (int i = 0; i < MF; ++i)
        for (int j = 0; j < NF; ++j)
            mm_put8(ac[i][j], my, lane, sm * MS + 8 * i, ne, ye, a.n_latent, n0 + sn * NS + 8 * j, int(a.n_latent),
                    c, plan + a.off_ew, true);
}

// ---- instantiations: (TM, TN, SGM, SGN, operand type) ---------------------------------------------------------------
// host name hy4_flash_mm_{gu,down}_TM_TN_SGM_SGN_{float,half}.  Threadgroup memory (gate/up, half): TM*64 + TN*128 + SG*256
// + 2176 B; (float) twice the first two terms.
#define HY4_FLASH_MMGU(M, N, A, B, T) template [[host_name("hy4_flash_mm_gu_" #M "_" #N "_" #A "_" #B "_" #T)]] \
                               kernel decltype(hy4_flash_mm_gu<T_IQ2_XXS, M, N, A, B, T>) hy4_flash_mm_gu<T_IQ2_XXS, M, N, A, B, T>;
#define HY4_FLASH_MMDN(M, N, A, B, T) template [[host_name("hy4_flash_mm_down_" #M "_" #N "_" #A "_" #B "_" #T)]] \
                               kernel decltype(hy4_flash_mm_down<T_Q4_K, M, N, A, B, T>) hy4_flash_mm_down<T_Q4_K, M, N, A, B, T>;
#define HY4_FLASH_MM(M, N, A, B, T) HY4_FLASH_MMGU(M, N, A, B, T) HY4_FLASH_MMDN(M, N, A, B, T)
#define HY4_FLASH_MMGU_F_(F, M, N, A, B, T) template [[host_name("hy4_flash_mm_gu_f" #F "_" #M "_" #N "_" #A "_" #B "_" #T)]] \
                               kernel decltype(hy4_flash_mm_gu<F, M, N, A, B, T>) hy4_flash_mm_gu<F, M, N, A, B, T>;
#define HY4_FLASH_MMDN_F_(F, M, N, A, B, T) template [[host_name("hy4_flash_mm_down_f" #F "_" #M "_" #N "_" #A "_" #B "_" #T)]] \
                               kernel decltype(hy4_flash_mm_down<F, M, N, A, B, T>) hy4_flash_mm_down<F, M, N, A, B, T>;
#define HY4_FLASH_MMGU_F(F, M, N, A, B, T) HY4_FLASH_MMGU_F_(F, M, N, A, B, T)
#define HY4_FLASH_MMDN_F(F, M, N, A, B, T) HY4_FLASH_MMDN_F_(F, M, N, A, B, T)
// layouts where the simdgroups split N only
HY4_FLASH_MM(32, 64, 1, 4, float) HY4_FLASH_MM(16, 64, 1, 4, half) HY4_FLASH_MM(8, 64, 1, 4, half) HY4_FLASH_MM(32, 64, 1, 4, half)
// simdgroups split M: one dequantized weight serves TM entries
HY4_FLASH_MM(64, 32, 4, 1, half) HY4_FLASH_MM(64, 64, 4, 2, half) HY4_FLASH_MM(128, 32, 8, 1, half) HY4_FLASH_MM(128, 64, 8, 2, half)
HY4_FLASH_MM(64, 32, 2, 2, half) HY4_FLASH_MM(64, 64, 2, 2, half) HY4_FLASH_MM(128, 32, 4, 2, half) HY4_FLASH_MM(32, 32, 2, 2, half)
HY4_FLASH_MM(64, 32, 4, 1, float) HY4_FLASH_MM(64, 64, 4, 2, float) HY4_FLASH_MM(128, 32, 8, 1, float)
// additional formats: all GSQ-RCO & legacy Hy4.1 routed expert quant formats
#define HY4_FLASH_MMGU_SET(F) \
    HY4_FLASH_MMGU_F(F, 64, 32, 4, 1, half) HY4_FLASH_MMGU_F(F, 64, 64, 4, 2, float) HY4_FLASH_MMGU_F(F, 64, 32, 4, 1, float)
#define HY4_FLASH_MMDN_SET(F) \
    HY4_FLASH_MMDN_F(F, 64, 32, 4, 1, half) HY4_FLASH_MMDN_F(F, 64, 64, 4, 2, float) HY4_FLASH_MMDN_F(F, 64, 32, 4, 1, float)
HY4_FLASH_MMGU_SET(T_Q1_0)    HY4_FLASH_MMDN_SET(T_Q1_0)
HY4_FLASH_MMGU_SET(T_Q2_K)    HY4_FLASH_MMDN_SET(T_Q2_K)
HY4_FLASH_MMGU_SET(T_Q3_K)    HY4_FLASH_MMDN_SET(T_Q3_K)
HY4_FLASH_MMGU_SET(T_Q4_K)
HY4_FLASH_MMGU_SET(T_Q5_K)    HY4_FLASH_MMDN_SET(T_Q5_K)
HY4_FLASH_MMGU_SET(T_Q6_K)    HY4_FLASH_MMDN_SET(T_Q6_K)
                              HY4_FLASH_MMDN_SET(T_IQ2_XXS)
HY4_FLASH_MMGU_SET(T_IQ2_XS)  HY4_FLASH_MMDN_SET(T_IQ2_XS)
HY4_FLASH_MMGU_SET(T_IQ2_S)   HY4_FLASH_MMDN_SET(T_IQ2_S)
HY4_FLASH_MMGU_SET(T_IQ3_XXS) HY4_FLASH_MMDN_SET(T_IQ3_XXS)
HY4_FLASH_MMGU_SET(T_IQ3_S)   HY4_FLASH_MMDN_SET(T_IQ3_S)
HY4_FLASH_MMGU_SET(T_IQ4_NL)  HY4_FLASH_MMDN_SET(T_IQ4_NL)
HY4_FLASH_MMGU_SET(T_IQ4_XS)  HY4_FLASH_MMDN_SET(T_IQ4_XS)
