// ling32_mpp.metal - prefill GEMMs on the M5's neural accelerators (Metal 4 MetalPerformancePrimitives matmul2d), compiled together with ling32_core.metal.
// C[rows_m][n] = X[rows_m][K] . W[n][K]^T with W an S_K matrix.  The weights go to the matrix unit as small EXACT integers (S8: q, S4..S6: 2q - c, odd, exact in fp16) decoded tile by
// tile into threadgroup memory; the group scale (one per row and 64 weights = one K step) is applied to the fp32 group sum, element by element of the accumulator:
//   acc += scale[n] * (X_group . Wint_group^T).   X is split in two fp16 numbers (hi, lo = the rounding remainder), so a product costs two MMAs and has fp32-like accuracy.
// TERMS: 1 = xh only (fast, ~fp16 activations), 2 = xh and xl.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// xh = half(x), xl = half(x - xh).  grid ceil(n / 256), 256 threads
kernel void x_to_half(device const float* x [[buffer(0)]], device half* xh [[buffer(1)]], device half* xl [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    const float v = x[i];
    const half h = half(v);
    xh[i] = h;
    xl[i] = half(v - float(h));
}

// one 64-wide output tile n0 .. n0 + TN of a TM-row tile row0 .. row0 + TM: W [n rows][K] S_K (CODE), X halves (row stride K), C float (row stride ldc)
template <int CODE, int TM, int TN, int SG, int TERMS>
static inline void mm_body(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n0, ushort tid,
                           threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, WPT = TK / TPR;
    constexpr bool PROBE = TERMS >= 10;
    constexpr int SBB = sb_ct_(CODE);
    constexpr float QC = CODE == 8 ? 0.0f : CODE == 4 ? 15.0f : CODE == 5 ? 31.0f : 63.0f;   // S4..S6: weight = (2 b - QC) * eff / 2
    constexpr float ESC = CODE == 8 ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int r = int(tid) / TPR, kq = (int(tid) % TPR) * WPT;
    const bool rvalid = n0 + r < nrows;
    device const uchar* wrow = W + (ulong)(rvalid ? n0 + r : 0) * nsb * SBB;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)xh, dextents<int32_t, 2>(K, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tL((device half*)xl, dextents<int32_t, 2>(K, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(wi, dextents<int32_t, 2>(TK, TN));
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    const uint16_t cap = acc.get_capacity();
    int colof[TM * TN / NTH];
    for (uint16_t i = 0; i < cap; ++i) { acc[i] = 0.0f; colof[i] = acc.is_valid_element(i) ? int(acc.get_multidimensional_index(i)[0]) : 0; }
    for (int ks = 0; ks < K / TK; ++ks) {
        if (!PROBE) {   // PROBE (TERMS >= 10): no weight decode, the tile keeps its first contents (matrix-unit speed without the decoder)
            device const uchar* blk = wrow + (ks >> 2) * SBB;
            const int g = ks & 3;
            if (kq == 0) effs[r] = rvalid ? sk_eff(blk, g) * ESC : 0.0f;
            for (int e = 0; e < WPT; e += 8) {
                float q[8];
                sk_load8_raw<CODE>(blk + 6, g * 64 + kq + e, q);
#pragma unroll
                for (int j = 0; j < 8; ++j) wi[r * TK + kq + e + j] = half(CODE == 8 ? q[j] : 2.0f * q[j] - QC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
        auto tA = tH.template slice<TK, TM>(ks * TK, row0);
        op.run(tA, tW, tmp);
        if ((TERMS % 10) >= 2) {
            auto tAl = tL.template slice<TK, TM>(ks * TK, row0);
            op.run(tAl, tW, tmp);
        }
        for (uint16_t i = 0; i < cap; ++i) acc[i] += tmp[i] * effs[colof[i]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(ldc, 1 << 30));
    acc.store(tC.slice(n0, row0));
}

// mm_body for a group of up to two TM-row tiles (rows row0 .. row0 + TM and row0 + TM .. row0 + 2 TM, n2 = 1 or 2 of them, uniform in the threadgroup) of ONE weight tile: the decoded weights
// of every K step serve both tiles (the grouped experts are decode-bound at TM = 16)
template <int CODE, int TM, int TN, int SG, int TERMS>
static inline void mm_body_g(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n2, int n0, ushort tid,
                             threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, WPT = TK / TPR;
    constexpr int SBB = sb_ct_(CODE);
    constexpr float QC = CODE == 8 ? 0.0f : CODE == 4 ? 15.0f : CODE == 5 ? 31.0f : 63.0f;
    constexpr float ESC = CODE == 8 ? 1.0f : 0.5f;
    const int nsb = K >> 8;
    const int r = int(tid) / TPR, kq = (int(tid) % TPR) * WPT;
    const bool rvalid = n0 + r < nrows;
    device const uchar* wrow = W + (ulong)(rvalid ? n0 + r : 0) * nsb * SBB;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)xh, dextents<int32_t, 2>(K, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tL((device half*)xl, dextents<int32_t, 2>(K, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW(wi, dextents<int32_t, 2>(TK, TN));
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    auto acc2 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    const uint16_t cap = acc.get_capacity();
    int colof[TM * TN / NTH];
    for (uint16_t i = 0; i < cap; ++i) { acc[i] = 0.0f; acc2[i] = 0.0f; colof[i] = acc.is_valid_element(i) ? int(acc.get_multidimensional_index(i)[0]) : 0; }
    for (int ks = 0; ks < K / TK; ++ks) {
        {
            device const uchar* blk = wrow + (ks >> 2) * SBB;
            const int g = ks & 3;
            if (kq == 0) effs[r] = rvalid ? sk_eff(blk, g) * ESC : 0.0f;
            for (int e = 0; e < WPT; e += 8) {
                float q[8];
                sk_load8_raw<CODE>(blk + 6, g * 64 + kq + e, q);
#pragma unroll
                for (int j = 0; j < 8; ++j) wi[r * TK + kq + e + j] = half(CODE == 8 ? q[j] : 2.0f * q[j] - QC);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
        {
            auto tA = tH.template slice<TK, TM>(ks * TK, row0);
            op.run(tA, tW, tmp);
            if (TERMS >= 2) { auto tAl = tL.template slice<TK, TM>(ks * TK, row0); op.run(tAl, tW, tmp); }
        }
        for (uint16_t i = 0; i < cap; ++i) acc[i] += tmp[i] * effs[colof[i]];
        if (n2 > 1) {
            for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
            auto tA = tH.template slice<TK, TM>(ks * TK, row0 + TM);
            op.run(tA, tW, tmp);
            if (TERMS >= 2) { auto tAl = tL.template slice<TK, TM>(ks * TK, row0 + TM); op.run(tAl, tW, tmp); }
            for (uint16_t i = 0; i < cap; ++i) acc2[i] += tmp[i] * effs[colof[i]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(ldc, 1 << 30));
    acc.store(tC.slice(n0, row0));
    if (n2 > 1) acc2.store(tC.slice(n0, row0 + TM));
}

// decode the 64-wide K step ks of the weight tile into wi (TN x 64 halves) and its group scales into effs
template <int CODE, int TN, int NTH>
static inline void mm_decode_(device const uchar* wrow, int ks, bool rvalid, int r, int kq, threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, TPR = NTH / TN, WPT = TK / TPR, SBB = sb_ct_(CODE);
    constexpr float QC = CODE == 8 ? 0.0f : CODE == 4 ? 15.0f : CODE == 5 ? 31.0f : 63.0f;
    constexpr float ESC = CODE == 8 ? 1.0f : 0.5f;
    device const uchar* blk = wrow + (ks >> 2) * SBB;
    const int g = ks & 3;
    if (kq == 0) effs[r] = rvalid ? sk_eff(blk, g) * ESC : 0.0f;
    for (int e = 0; e < WPT; e += 8) {
        float q[8];
        sk_load8_raw<CODE>(blk + 6, g * 64 + kq + e, q);
#pragma unroll
        for (int j = 0; j < 8; ++j) wi[r * TK + kq + e + j] = half(CODE == 8 ? q[j] : 2.0f * q[j] - QC);
    }
}

// the same product with the weight tile double-buffered: the decode of step ks + 1 is issued before the matrix products of step ks, one barrier per step instead of two
template <int CODE, int TM, int TN, int SG, int TERMS>
kernel void mm_dense_db(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]], device const half* xl [[buffer(2)]], device float* C [[buffer(3)]],
                        constant int& nrows [[buffer(4)]], constant int& K [[buffer(5)]], constant int& N [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, SBB = sb_ct_(CODE);
    threadgroup half wi2[2 * TN * 64];
    threadgroup float effs2[2 * TN];
    const int row0 = int(tg.y) * TM, n0 = int(tg.x) * TN;
    const int nsb = K >> 8;
    const int r = int(tid) / TPR, kq = (int(tid) % TPR) * (TK / TPR);
    const bool rvalid = n0 + r < nrows;
    device const uchar* wrow = W + (ulong)(rvalid ? n0 + r : 0) * nsb * SBB;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)xh, dextents<int32_t, 2>(K, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tL((device half*)xl, dextents<int32_t, 2>(K, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(wi2, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(wi2 + TN * 64, dextents<int32_t, 2>(TK, TN));
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), float>();
    const uint16_t cap = acc.get_capacity();
    int colof[TM * TN / NTH];
    for (uint16_t i = 0; i < cap; ++i) { acc[i] = 0.0f; colof[i] = acc.is_valid_element(i) ? int(acc.get_multidimensional_index(i)[0]) : 0; }
    const int nks = K / TK;
    mm_decode_<CODE, TN, NTH>(wrow, 0, rvalid, r, kq, wi2, effs2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int ks = 0; ks < nks; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < nks) mm_decode_<CODE, TN, NTH>(wrow, ks + 1, rvalid, r, kq, wi2 + (cur ^ 1) * TN * 64, effs2 + (cur ^ 1) * TN);
        for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
        auto tA = tH.template slice<TK, TM>(ks * TK, row0);
        if (cur == 0) op.run(tA, tW0, tmp); else op.run(tA, tW1, tmp);
        if (TERMS >= 2) {
            auto tAl = tL.template slice<TK, TM>(ks * TK, row0);
            if (cur == 0) op.run(tAl, tW0, tmp); else op.run(tAl, tW1, tmp);
        }
        threadgroup const float* ef = effs2 + cur * TN;
        for (uint16_t i = 0; i < cap; ++i) acc[i] += tmp[i] * ef[colof[i]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(nrows, 1 << 30));
    acc.store(tC.slice(n0, row0));
}
template [[host_name("mm_db_8_2")]] kernel decltype(mm_dense_db<8, 64, 64, 4, 2>) mm_dense_db<8, 64, 64, 4, 2>;
template [[host_name("mm_db_8_2_128")]] kernel decltype(mm_dense_db<8, 128, 64, 4, 2>) mm_dense_db<8, 128, 64, 4, 2>;
template [[host_name("mm_db_5_2")]] kernel decltype(mm_dense_db<5, 64, 64, 4, 2>) mm_dense_db<5, 64, 64, 4, 2>;
template [[host_name("mm_db_5_2_128")]] kernel decltype(mm_dense_db<5, 128, 64, 4, 2>) mm_dense_db<5, 128, 64, 4, 2>;

template <int CODE, int TM, int TN, int SG, int TERMS>
kernel void mm_dense(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]], device const half* xl [[buffer(2)]], device float* C [[buffer(3)]],
                     constant int& rows [[buffer(4)]], constant int& K [[buffer(5)]], constant int& N [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half wi[TN * 64];
    threadgroup float effs[TN];
    mm_body<CODE, TM, TN, SG, TERMS>(W, rows, xh, xl, C, rows, K, int(tg.y) * TM, int(tg.x) * TN, tid, wi, effs);
}
#define MMD(C, T) template [[host_name("mm_dense_" #C "_" #T)]] kernel decltype(mm_dense<C, 64, 64, 4, T>) mm_dense<C, 64, 64, 4, T>; \
                  template [[host_name("mm_dense_" #C "_" #T "_128")]] kernel decltype(mm_dense<C, 128, 64, 4, T>) mm_dense<C, 128, 64, 4, T>;
template [[host_name("mm_probe_8_2_128")]] kernel decltype(mm_dense<8, 128, 64, 4, 12>) mm_dense<8, 128, 64, 4, 12>;
template [[host_name("mm_probe_8_2_64")]] kernel decltype(mm_dense<8, 64, 64, 4, 12>) mm_dense<8, 64, 64, 4, 12>;
MMD(4, 1) MMD(4, 2) MMD(5, 1) MMD(5, 2) MMD(6, 1) MMD(6, 2) MMD(8, 1) MMD(8, 2)

// ------------------------------------------------------------------------------------------------ routed experts for prompt chunks: pairs grouped by expert
// moe_plan: one threadgroup of 512 threads.  idx [P] expert of every pair.  Every expert gets ceil(count / TM) tiles of TM rows (padded with -1).
//   srt_pair [row] = pair (or -1), pos [pair] = its row, row_exp [row] = expert, tiles [tile] = (expert, row0), meta: [0..2] = indirect grid of the row kernels (prows, 1, 1) as threadgroups
//   of 256 rows... (see below), [3..5] = grid (1, ntiles, 1) for 1 column tile (the host sets x), [8] = ntiles, [9] = prows
kernel void moe_plan(device const int* idx [[buffer(0)]], constant int& P [[buffer(1)]], constant int& TMr [[buffer(2)]], device int* srt_pair [[buffer(3)]], device int* pos [[buffer(4)]],
                     device int* row_exp [[buffer(5)]], device int2* tiles [[buffer(6)]], device uint* meta [[buffer(7)]], constant int& gx_gu [[buffer(8)]], constant int& gx_dn [[buffer(9)]], constant int& G [[buffer(10)]],
                     uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[512];
    threadgroup atomic_int fill[512];
    threadgroup int sr[512], st[512];
    if (t < 512) { atomic_store_explicit(&cnt[t], 0, memory_order_relaxed); atomic_store_explicit(&fill[t], 0, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(t); i < P; i += 512) atomic_fetch_add_explicit(&cnt[idx[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cv = atomic_load_explicit(&cnt[t], memory_order_relaxed);
    const int nt = (cv + TMr - 1) / TMr, rows = nt * TMr, ng = (nt + G - 1) / G;   // ng groups of up to G tiles (G = 1 or 2) share one threadgroup
    sr[t] = rows;
    st[t] = ng;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = 1; d < 512; d <<= 1) {
        int a = 0, b = 0;
        if (int(t) >= d) { a = sr[t - d]; b = st[t - d]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sr[t] += a;
        st[t] += b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int roff = sr[t] - rows, toff = st[t] - ng;
    if (t == 511) {
        meta[0] = (uint(sr[t]) + 255u) / 256u; meta[1] = 1; meta[2] = 1;          // row kernels: 256 rows per threadgroup (not used: they run one row per threadgroup below)
        meta[3] = uint(gx_gu); meta[4] = uint(st[t]); meta[5] = 1;                // gate/up matmul grid
        meta[6] = uint(gx_dn); meta[7] = uint(st[t]); meta[8] = 1;                // down matmul grid
        meta[9] = uint(sr[t]); meta[10] = 1; meta[11] = 1;                        // one threadgroup per sorted row
        meta[12] = uint(st[t]); meta[13] = uint(sr[t]);
    }
    for (int j = 0; j < ng; ++j) tiles[toff + j] = int2(int(t), (roff + j * G * TMr) | ((min(G, nt - j * G) - 1) << 28));   // row0 and (tiles in the group - 1) << 28
    for (int r = 0; r < rows; ++r) { srt_pair[roff + r] = -1; row_exp[roff + r] = int(t); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    sr[t] = roff;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(t); i < P; i += 512) {
        const int e = idx[i];
        const int s = atomic_fetch_add_explicit(&fill[e], 1, memory_order_relaxed);
        const int row = sr[e] + s;
        srt_pair[row] = i;
        pos[i] = row;
    }
}
// XS[row] = hi / lo halves of fa[token of the row's pair] (zero rows for padding).  One threadgroup per sorted row (indirect grid meta[9..11]), 256 threads
kernel void moe_gather(device const float* fa [[buffer(0)]], device const int* srt_pair [[buffer(1)]], device half* xh [[buffer(2)]], device half* xl [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int p = srt_pair[row];
    for (int k = int(tid); k < L32_D; k += 256) {
        const float v = p >= 0 ? fa[(ulong)(p / L32_TOPK) * L32_D + k] : 0.0f;
        const half h = half(v);
        xh[(ulong)row * L32_D + k] = h;
        xl[(ulong)row * L32_D + k] = half(v - float(h));
    }
}

template <int CODE, int TM, int SG, int TERMS>
static inline void moe_mm_tile(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n2, int n0, ushort tid,
                               threadgroup half* wi, threadgroup float* effs) {
    mm_body_g<CODE, TM, 64, SG, TERMS>(W, nrows, xh, xl, C, ldc, K, row0, n2, n0, tid, wi, effs);
}

// gate / up: GU[row][2I] = XS[row] . Wgu(e)^T.  grid (2I / 64, ntiles) (indirect meta[3..5]), 128 threads
template <int TM, int TERMS>
kernel void moe_mm_gu(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const half* xh [[buffer(2)]], device const half* xl [[buffer(3)]],
                      device float* GU [[buffer(4)]], device const int2* tiles [[buffer(5)]], constant int& layer_base [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half wi[64 * 64];
    threadgroup float effs[64];
    const int2 tl = tiles[tg.y];
    const ExpertDesc ed = desc[layer_base + tl.x];
    device const uchar* W = sec4 + ed.off + 2 * L32_I;
    const int n0 = int(tg.x) * 64;
    switch (ed.gu_code) {
        case 4: moe_mm_tile<4, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 5: moe_mm_tile<5, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 6: moe_mm_tile<6, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        default: moe_mm_tile<8, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
    }
}
// down: YE[row][D] = ACT[row] . Wdn(e)^T.  grid (D / 64, ntiles) (indirect meta[6..8])
template <int TM, int TERMS>
kernel void moe_mm_dn(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const half* ah [[buffer(2)]], device const half* al [[buffer(3)]],
                      device float* YE [[buffer(4)]], device const int2* tiles [[buffer(5)]], constant int& layer_base [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half wi[64 * 64];
    threadgroup float effs[64];
    const int2 tl = tiles[tg.y];
    const ExpertDesc ed = desc[layer_base + tl.x];
    device const uchar* W = sec4 + ed.off + ed.dn_off;
    const int n0 = int(tg.x) * 64;
    switch (ed.dn_code) {
        case 4: moe_mm_tile<4, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 5: moe_mm_tile<5, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 6: moe_mm_tile<6, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        default: moe_mm_tile<8, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
    }
}
#define MOEMM(TM, T) template [[host_name("moe_mm_gu_" #TM "_" #T)]] kernel decltype(moe_mm_gu<TM, T>) moe_mm_gu<TM, T>; \
                     template [[host_name("moe_mm_dn_" #TM "_" #T)]] kernel decltype(moe_mm_dn<TM, T>) moe_mm_dn<TM, T>;
MOEMM(16, 2) MOEMM(32, 2) MOEMM(16, 1) MOEMM(32, 1)

// ACT = swiglu(GU) / S_xd -> FWHT-128 -> halves hi / lo, one threadgroup per sorted row (indirect meta[9..11]), (I/128)*32 threads.  Padding rows (pair < 0) give zeros.
kernel void moe_act_rows(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const int* row_exp [[buffer(2)]], device const int* srt_pair [[buffer(3)]],
                         device const float* GU [[buffer(4)]], device half* ah [[buffer(5)]], device half* al [[buffer(6)]], constant int& layer_base [[buffer(7)]], constant float& lim [[buffer(8)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    const int p = srt_pair[row];
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p >= 0) {
        device const half* sxd = (device const half*)(sec4 + desc[layer_base + row_exp[row]].off);
        device const float* g = GU + (ulong)row * 2 * L32_I;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = int(b) * 128 + int(lane) * 4 + i;
            v[i] = swiglu1(g[e], g[L32_I + e], lim) / float(sxd[e]);
        }
    }
    fwht128_simd(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half h = half(v[i]);
        const ulong at = (ulong)row * L32_I + b * 128 + lane * 4 + i;
        ah[at] = h;
        al[at] = half(v[i] - float(h));
    }
}
