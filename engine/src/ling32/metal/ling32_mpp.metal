// ling32_mpp.metal - prefill GEMMs on the M5's neural accelerators (Metal 4 MetalPerformancePrimitives matmul2d), compiled together with ling32_core.metal.
// C[rows_m][n] = X[rows_m][K] . W[n][K]^T with W an S_K matrix.  The weights go to the matrix unit as small EXACT integers (S8: q, S4..S6: 2q - c, odd, exact in fp16) decoded tile by
// tile into threadgroup memory; the group scale (one per row and 64 weights = one K step) is applied to the fp32 group sum, element by element of the accumulator:
//   acc += scale[n] * (X_group . Wint_group^T).   X is split in two fp16 numbers (hi, lo = the rounding remainder), so a product costs two MMAs and has fp32-like accuracy.
// TERMS: 1 = xh only (fast, ~fp16 activations), 2 = xh and xl.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// the odd centre of a code: weight = (2 q - QC) * scale / 2 (S2: q - 1.5, S3: q - 3.5, S4: q - 7.5, S5: q - 15.5, S6: q - 31.5; S8: q)
constexpr float sk_qc_(int c) { return c == 2 ? 3.0f : c == 3 ? 7.0f : c == 4 ? 15.0f : c == 5 ? 31.0f : c == 6 ? 63.0f : 0.0f; }

// xh = half(x), xl = half(x - xh).  grid ceil(n / 256), 256 threads
kernel void x_to_half(device const float* x [[buffer(0)]], device half* xh [[buffer(1)]], device half* xl [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    const float v = x[i];
    const half h = half(v);
    xh[i] = h;
    xl[i] = half(v - float(h));
}

// 8 consecutive weights of a payload as EXACT small integers in half (S8: q, S4..S6: 2q - c) with two 8-byte threadgroup stores (dst 8-byte aligned).
// The version in use: bits -> float -> half (vector stores).  The packed-bit version below is bit-identical but measured no faster (8K prompt reading, 5 pairs: 913.0 vs 923.2 tok/s): the expert
// decode is bound by reading the weights from memory (about 1.9 GB per layer and chunk), not by the instructions.
template <int CODE>
static inline void sk_store8_half(device const uchar* pl, int idx0, threadgroup half* dst) {
    constexpr float QC = sk_qc_(CODE);
    constexpr float SC = CODE == 8 ? 1.0f : 2.0f;
    float q[8];
    sk_load8_raw<CODE>(pl, idx0, q);
    *(threadgroup half4*)dst = half4(float4(SC * q[0] - QC, SC * q[1] - QC, SC * q[2] - QC, SC * q[3] - QC));
    *(threadgroup half4*)(dst + 4) = half4(float4(SC * q[4] - QC, SC * q[5] - QC, SC * q[6] - QC, SC * q[7] - QC));
}
// Packed-bit version: a pair of weights is built as one half2 straight from the bits.  The half 1024 + q (q < 1024) has the bit pattern 0x6400 | q, so OR-ing the 4..6 bit value into the low
// bits of each 16-bit lane of 0x64006400 gives (1024 + q0, 1024 + q1); minus 1024 is exact, 2q - c in half is exact (small integers).  S8 (signed bytes): lane = 0x6400 | (byte ^ 0x80),
// minus 1152.  About 3 integer / half2 operations per weight instead of 10-14 (shift, mask, int -> float, float fma, float -> half).  The values are the same integers: bit-identical.
template <int CODE>
static inline void sk_store8_half_packed(device const uchar* pl, int idx0, threadgroup half* dst) {
    constexpr half QCh = half(sk_qc_(CODE));
    half2 r[4];
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + idx0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint x = uint(p[i]) ^ 0x8080u;
            const uint w = 0x64006400u | (x & 0xFFu) | ((x & 0xFF00u) << 8);
            r[i] = as_type<half2>(w) - half2(1152.0h);
        }
    } else {
        device const ushort* p = (device const ushort*)(pl + (idx0 >> 1));
        const uint v = uint(p[0]) | (uint(p[1]) << 16);
        uint hb = 0;
        if (CODE == 5) hb = uint(pl[128 + (idx0 >> 3)]);
        if (CODE == 6) hb = uint(*(device const ushort*)(pl + 128 + (idx0 >> 2)));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint w = 0x64006400u | ((v >> (8 * k)) & 0xFu) | (((v >> (8 * k + 4)) & 0xFu) << 16);
            if (CODE == 5) w |= (((hb >> (2 * k)) & 1u) << 4) | (((hb >> (2 * k + 1)) & 1u) << 20);
            if (CODE == 6) w |= (((hb >> (4 * k)) & 3u) << 4) | (((hb >> (4 * k + 2)) & 3u) << 20);
            const half2 q = as_type<half2>(w) - half2(1024.0h);
            r[k] = fma(q, half2(2.0h), half2(-QCh));
        }
    }
    *(threadgroup half4*)dst = half4(r[0], r[1]);
    *(threadgroup half4*)(dst + 4) = half4(r[2], r[3]);
}
// unit check of the two versions on a random payload (BENCH_DEC): thread t decodes the 8 weights idx0 = 8 t; out_old / out_new = the half bit patterns.  grid 1 x 32 threads
template <int CODE>
kernel void dec_check(device const uchar* pl [[buffer(0)]], device ushort* out_old [[buffer(1)]], device ushort* out_new [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    threadgroup half tmp[8 * 32];
    if (t >= 32) return;
    sk_store8_half<CODE>(pl, int(t) * 8, tmp + t * 8);
    for (int j = 0; j < 8; ++j) out_old[t * 8 + j] = as_type<ushort>(tmp[t * 8 + j]);
    sk_store8_half_packed<CODE>(pl, int(t) * 8, tmp + t * 8);
    for (int j = 0; j < 8; ++j) out_new[t * 8 + j] = as_type<ushort>(tmp[t * 8 + j]);
}
template [[host_name("dec_check_4")]] kernel decltype(dec_check<4>) dec_check<4>;
template [[host_name("dec_check_5")]] kernel decltype(dec_check<5>) dec_check<5>;
template [[host_name("dec_check_6")]] kernel decltype(dec_check<6>) dec_check<6>;
template [[host_name("dec_check_8")]] kernel decltype(dec_check<8>) dec_check<8>;

// one 64-wide output tile n0 .. n0 + TN of a TM-row tile row0 .. row0 + TM: W [n rows][K] S_K (CODE), X halves (row stride K), C float (row stride ldc)
template <int CODE, int TM, int TN, int SG, int TERMS>
static inline void mm_body(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n0, ushort tid,
                           threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, WPT = TK / TPR;
    constexpr bool PROBE = TERMS >= 10;
    constexpr int SBB = sb_ct_(CODE);
    constexpr float QC = sk_qc_(CODE);   // S4..S6: weight = (2 b - QC) * eff / 2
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
                sk_store8_half<CODE>(blk + 6, g * 64 + kq + e, wi + r * TK + kq + e);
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
#ifndef MOE_PROBE
#define MOE_PROBE 0
#endif

// mm_body for a group of up to two TM-row tiles (rows row0 .. row0 + TM and row0 + TM .. row0 + 2 TM, n2 = 1 or 2 of them, uniform in the threadgroup) of ONE weight tile: the decoded weights
// of every K step serve both tiles (the grouped experts are decode-bound at TM = 16)
template <int CODE, int TM, int TN, int SG, int TERMS>
static inline void mm_body_g(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n2, int n0, ushort tid,
                             threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, WPT = TK / TPR;
    constexpr int SBB = sb_ct_(CODE);
    constexpr float QC = sk_qc_(CODE);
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
    auto acc3 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    auto acc4 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    auto tmp = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW), float>();
    const uint16_t cap = acc.get_capacity();
    int colof[TM * TN / NTH];
    for (uint16_t i = 0; i < cap; ++i) { acc[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f; acc4[i] = 0.0f; colof[i] = acc.is_valid_element(i) ? int(acc.get_multidimensional_index(i)[0]) : 0; }
    for (int ks = 0; ks < K / TK; ++ks) {
        if (!MOE_PROBE) {   // MOE_PROBE (experiment, env L32_MOE_PROBE): no weight decode
            device const uchar* blk = wrow + (ks >> 2) * SBB;
            const int g = ks & 3;
            if (kq == 0) effs[r] = rvalid ? sk_eff(blk, g) * ESC : 0.0f;
            for (int e = 0; e < WPT; e += 8) {
                sk_store8_half<CODE>(blk + 6, g * 64 + kq + e, wi + r * TK + kq + e);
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
        if (n2 > 2) {
            for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
            auto tA = tH.template slice<TK, TM>(ks * TK, row0 + 2 * TM);
            op.run(tA, tW, tmp);
            if (TERMS >= 2) { auto tAl = tL.template slice<TK, TM>(ks * TK, row0 + 2 * TM); op.run(tAl, tW, tmp); }
            for (uint16_t i = 0; i < cap; ++i) acc3[i] += tmp[i] * effs[colof[i]];
        }
        if (n2 > 3) {
            for (uint16_t i = 0; i < cap; ++i) tmp[i] = 0.0f;
            auto tA = tH.template slice<TK, TM>(ks * TK, row0 + 3 * TM);
            op.run(tA, tW, tmp);
            if (TERMS >= 2) { auto tAl = tL.template slice<TK, TM>(ks * TK, row0 + 3 * TM); op.run(tAl, tW, tmp); }
            for (uint16_t i = 0; i < cap; ++i) acc4[i] += tmp[i] * effs[colof[i]];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(ldc, 1 << 30));
    acc.store(tC.slice(n0, row0));
    if (n2 > 1) acc2.store(tC.slice(n0, row0 + TM));
    if (n2 > 2) acc3.store(tC.slice(n0, row0 + 2 * TM));
    if (n2 > 3) acc4.store(tC.slice(n0, row0 + 3 * TM));
}

// decode the 64-wide K step ks of the weight tile into wi (TN x 64 halves) and its group scales into effs
template <int CODE, int TN, int NTH>
static inline void mm_decode_(device const uchar* wrow, int ks, bool rvalid, int r, int kq, threadgroup half* wi, threadgroup float* effs) {
    constexpr int TK = 64, TPR = NTH / TN, WPT = TK / TPR, SBB = sb_ct_(CODE);
    constexpr float QC = sk_qc_(CODE);
    constexpr float ESC = CODE == 8 ? 1.0f : 0.5f;
    device const uchar* blk = wrow + (ks >> 2) * SBB;
    const int g = ks & 3;
    if (kq == 0) effs[r] = rvalid ? sk_eff(blk, g) * ESC : 0.0f;
    for (int e = 0; e < WPT; e += 8) {
        sk_store8_half<CODE>(blk + 6, g * 64 + kq + e, wi + r * TK + kq + e);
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
                     device int2* tiles2 [[buffer(11)]], constant int& TB [[buffer(12)]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_int cnt[512];
    threadgroup atomic_int fill[512];
    threadgroup int sr[512], st[512], sb[512];
    if (t < 512) { atomic_store_explicit(&cnt[t], 0, memory_order_relaxed); atomic_store_explicit(&fill[t], 0, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(t); i < P; i += 512) atomic_fetch_add_explicit(&cnt[idx[i]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int cv = atomic_load_explicit(&cnt[t], memory_order_relaxed);
    // an expert with TB or more rows gets nbg full TB-row tiles (the big kernels, no padding), the rest nt tiles of TMr rows in ng groups of up to G tiles (one threadgroup each)
    const int nbg = TB > 0 ? cv / TB : 0, rem = cv - nbg * TB;
    const int nt = (rem + TMr - 1) / TMr, rows = nbg * TB + nt * TMr, ng = (nt + G - 1) / G;
    sr[t] = rows;
    st[t] = ng;
    sb[t] = nbg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = 1; d < 512; d <<= 1) {
        int a = 0, b = 0, c = 0;
        if (int(t) >= d) { a = sr[t - d]; b = st[t - d]; c = sb[t - d]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sr[t] += a;
        st[t] += b;
        sb[t] += c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int roff = sr[t] - rows, toff = st[t] - ng, boff = sb[t] - nbg;
    if (t == 511) {
        meta[0] = (uint(sr[t]) + 255u) / 256u; meta[1] = 1; meta[2] = 1;          // row kernels: 256 rows per threadgroup (not used: they run one row per threadgroup below)
        meta[3] = uint(gx_gu); meta[4] = uint(st[t]); meta[5] = 1;                // gate/up matmul grid
        meta[6] = uint(gx_dn); meta[7] = uint(st[t]); meta[8] = 1;                // down matmul grid
        meta[9] = uint(sr[t]); meta[10] = 1; meta[11] = 1;                        // one threadgroup per sorted row
        meta[12] = uint(st[t]); meta[13] = uint(sr[t]);
        meta[14] = uint(gx_gu); meta[15] = uint(sb[t]); meta[16] = 1;             // gate/up grid of the big tiles
        meta[17] = uint(gx_dn); meta[18] = uint(sb[t]); meta[19] = 1;             // down grid of the big tiles
    }
    for (int j = 0; j < nbg; ++j) tiles2[boff + j] = int2(int(t), roff + j * TB);
    for (int j = 0; j < ng; ++j) tiles[toff + j] = int2(int(t), (roff + nbg * TB + j * G * TMr) | ((min(G, nt - j * G) - 1) << 28));   // row0 and (tiles in the group - 1) << 28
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
        case 2: moe_mm_tile<2, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 3: moe_mm_tile<3, TM, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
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
        case 2: moe_mm_tile<2, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 3: moe_mm_tile<3, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 4: moe_mm_tile<4, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 5: moe_mm_tile<5, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        case 6: moe_mm_tile<6, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
        default: moe_mm_tile<8, TM, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y & 0x0fffffff, (tl.y >> 28) + 1, n0, tid, wi, effs); break;
    }
}

// the big tiles of an expert (TB = 64 rows, one tile of the dense kernel's shape: mm_body with TM = 64): gate / up and down.  grid (columns / 64, nbig) (indirect meta[14..] / meta[17..]), 128 threads
template <int CODE, int SG, int TERMS>
static inline void moe_mm_tile1(device const uchar* W, int nrows, device const half* xh, device const half* xl, device float* C, int ldc, int K, int row0, int n0, ushort tid,
                                threadgroup half* wi, threadgroup float* effs) {
    mm_body<CODE, 64, 64, SG, TERMS>(W, nrows, xh, xl, C, ldc, K, row0, n0, tid, wi, effs);
}
template <int TERMS>
kernel void moe_mm_gu_big(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const half* xh [[buffer(2)]], device const half* xl [[buffer(3)]],
                          device float* GU [[buffer(4)]], device const int2* tiles [[buffer(5)]], constant int& layer_base [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half wi[64 * 64];
    threadgroup float effs[64];
    const int2 tl = tiles[tg.y];
    const ExpertDesc ed = desc[layer_base + tl.x];
    device const uchar* W = sec4 + ed.off + 2 * L32_I;
    const int n0 = int(tg.x) * 64;
    switch (ed.gu_code) {
        case 2: moe_mm_tile1<2, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
        case 3: moe_mm_tile1<3, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
        case 4: moe_mm_tile1<4, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
        case 5: moe_mm_tile1<5, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
        case 6: moe_mm_tile1<6, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
        default: moe_mm_tile1<8, 4, TERMS>(W, 2 * L32_I, xh, xl, GU, 2 * L32_I, L32_D, tl.y, n0, tid, wi, effs); break;
    }
}
template <int TERMS>
kernel void moe_mm_dn_big(device const uchar* sec4 [[buffer(0)]], device const ExpertDesc* desc [[buffer(1)]], device const half* ah [[buffer(2)]], device const half* al [[buffer(3)]],
                          device float* YE [[buffer(4)]], device const int2* tiles [[buffer(5)]], constant int& layer_base [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half wi[64 * 64];
    threadgroup float effs[64];
    const int2 tl = tiles[tg.y];
    const ExpertDesc ed = desc[layer_base + tl.x];
    device const uchar* W = sec4 + ed.off + ed.dn_off;
    const int n0 = int(tg.x) * 64;
    switch (ed.dn_code) {
        case 2: moe_mm_tile1<2, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
        case 3: moe_mm_tile1<3, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
        case 4: moe_mm_tile1<4, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
        case 5: moe_mm_tile1<5, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
        case 6: moe_mm_tile1<6, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
        default: moe_mm_tile1<8, 4, TERMS>(W, L32_D, ah, al, YE, L32_D, L32_I, tl.y, n0, tid, wi, effs); break;
    }
}
template [[host_name("moe_mm_gu_big_2")]] kernel decltype(moe_mm_gu_big<2>) moe_mm_gu_big<2>;
template [[host_name("moe_mm_dn_big_2")]] kernel decltype(moe_mm_dn_big<2>) moe_mm_dn_big<2>;
template [[host_name("moe_mm_gu_big_1")]] kernel decltype(moe_mm_gu_big<1>) moe_mm_gu_big<1>;
template [[host_name("moe_mm_dn_big_1")]] kernel decltype(moe_mm_dn_big<1>) moe_mm_dn_big<1>;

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

// ------------------------------------------------------------------------------------------------ prefill attention on the matrix unit (fp16 hi / lo, 3 products per fp32-like product)
// Q rows (token t, head h) = row t * H + h of [qabs 512 | rope part of q 64] as halves qh (hi) and ql (lo = remainder).  grid N * H, 64 threads
kernel void mla_q_halves(device const float* qabs [[buffer(0)]], device const float* q [[buffer(1)]], device half* qh [[buffer(2)]], device half* ql [[buffer(3)]],
                         device const int* d_pos0 [[buffer(4)]], constant int& absmin [[buffer(5)]], constant int& Nq [[buffer(6)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq <= absmin) return;   // the expanded-form kernels handle this chunk
    constexpr int W = L32_KVL + L32_ROPE;
    for (int k = int(tid); k < W; k += 64) {
        const float v = k < L32_KVL ? qabs[(ulong)row * L32_KVL + k] : q[(ulong)row * (L32_NOPE + L32_ROPE) + L32_NOPE + (k - L32_KVL)];
        const half hv = half(v);
        qh[(ulong)row * W + k] = hv;
        ql[(ulong)row * W + k] = half(v - float(hv));
    }
}

// One threadgroup (8 simdgroups) = ONE token with all its H = 32 heads (32 rows): the keys are shared by the heads, so every key tile is used by 32 rows.
//   S = Q K^T over the 576 dims (9 steps of 64, products Qh Kh + Qh Kl + Ql Kh), online softmax in threadgroup memory (P scaled by 4096 so that the halves do not lose the small weights),
//   O += P V (V = the first 512 dims of the key rows, 4 column groups of 128 dims, the same 3 products), O stays in the registers of the matrix unit (cooperative tensors).
// kh / kl: the latent cache rows as halves (hi, lo), row stride 576.  grid N, 256 threads
#ifndef MLA_MPP_TS
#define MLA_MPP_TS 3   // fp16 products of the scores S = Q K^T per fp32-like product (3 = hi*hi + hi*lo + lo*hi; 2 loses accuracy: fails the goldens)
#endif
#ifndef MLA_MPP_TP
#define MLA_MPP_TP 3   // the same for O = P V
#endif
#ifndef MLA_MPP_TERMS_UNUSED
#define MLA_MPP_TERMS_UNUSED 3   // fp16 products per fp32-like product in the prefill attention (3 = hi*hi + hi*lo + lo*hi; 2 / 1 only for timing experiments: they lose accuracy)
#endif
#ifndef MLA_MPP_KB
#define MLA_MPP_KB 128
#endif
kernel void mla_attn_mpp(device const half* qh [[buffer(0)]], device const half* ql [[buffer(1)]], device const half* kh [[buffer(2)]], device const half* kl [[buffer(3)]],
                         device const int* d_pos0 [[buffer(4)]], device float* ctx [[buffer(5)]], constant float& scale [[buffer(6)]],
                         constant int& absmin [[buffer(7)]], constant int& Nq [[buffer(8)]],
                         uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq <= absmin) return;   // the expanded-form kernels handle this chunk
    constexpr int W = L32_KVL + L32_ROPE, KB = MLA_MPP_KB, KPT = MLA_MPP_KB / 8, TM = 32, SGN = 8, NTH = SGN * 32, DC = 128, NDS = W / 64;
    constexpr float PSC = 4096.0f;
    threadgroup float Ss[TM * KB];
    threadgroup half* Ph = (threadgroup half*)Ss;   // P (hi, lo halves) overwrites S in place (every thread has read its scores into registers before the barrier)
    threadgroup half* Pl = Ph + TM * KB;
    threadgroup float mrow[TM], lrow[TM], corr[TM];
    threadgroup int changed;
    const int lim = *d_pos0 + int(t);               // the last key this token sees
    const int nkb = (lim + KB) / KB;                // blocks of 64 keys
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh((device half*)qh, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQl((device half*)ql, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKh((device half*)kh, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKl((device half*)kl, dextents<int32_t, 2>(W, 1 << 30));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Ss, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPh(Ph, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPl(Pl, dextents<int32_t, 2>(KB, TM));
    constexpr auto descS = matmul2d_descriptor(TM, KB, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descP = matmul2d_descriptor(TM, DC, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SGN>> opS;
    matmul2d<descP, execution_simdgroups<SGN>> opP;
    auto tAq0 = tQh.slice<64, TM>(0, int(t) * TM);
    auto tBk0 = tKh.slice<64, KB>(0, 0);
    auto tAp0 = tPh.slice<KB, TM>(0, 0);
    auto tBv0 = tKh.slice<DC, KB>(0, 0);
    auto S = opS.get_destination_cooperative_tensor<decltype(tAq0), decltype(tBk0), float>();
    auto O0 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O1 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O2 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O3 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    const uint16_t capS = S.get_capacity(), capO = O0.get_capacity();
    int rowO[TM * DC / NTH], colO[TM * DC / NTH];
    for (uint16_t i = 0; i < capO; ++i) {
        O0[i] = 0.0f; O1[i] = 0.0f; O2[i] = 0.0f; O3[i] = 0.0f;
        rowO[i] = O0.is_valid_element(i) ? int(O0.get_multidimensional_index(i)[1]) : 0;
        colO[i] = O0.is_valid_element(i) ? int(O0.get_multidimensional_index(i)[0]) : 0;
    }
    if (tid < TM) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * KB;
        for (uint16_t i = 0; i < capS; ++i) S[i] = 0.0f;
        for (int ds = 0; ds < NDS; ++ds) {
            auto aH = tQh.slice<64, TM>(ds * 64, int(t) * TM);
            auto aL = tQl.slice<64, TM>(ds * 64, int(t) * TM);
            auto bH = tKh.slice<64, KB>(ds * 64, k0);
            auto bL = tKl.slice<64, KB>(ds * 64, k0);
            opS.run(aH, bH, S);
#if MLA_MPP_TS >= 2
            opS.run(aH, bL, S);
#endif
#if MLA_MPP_TS >= 3
            opS.run(aL, bH, S);
#endif
        }
        S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // online softmax: 8 threads per row, 8 keys each
            const int r = int(tid) >> 3, c0 = (int(tid) & 7) * KPT;
            float sv[KPT];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                sv[j] = (k0 + c0 + j <= lim) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 4; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            threadgroup_barrier(mem_flags::mem_threadgroup);   // all scores are in registers: P may overwrite S
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const float p = exp(sv[j] - mnew);
                ps += p;
                const half hp = half(p * PSC);
                Ph[r * KB + c0 + j] = hp;
                Pl[r * KB + c0 + j] = half(p * PSC - float(hp));
            }
            for (ushort o = 4; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 7) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch = 0;
            for (int r = 0; r < TM; ++r) ch |= corr[r] != 1.0f;
            changed = ch;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
            for (uint16_t i = 0; i < capO; ++i) {
                const float cr = corr[rowO[i]];
                O0[i] *= cr; O1[i] *= cr; O2[i] *= cr; O3[i] *= cr;
            }
        }
        {
            auto pH = tPh.slice<KB, TM>(0, 0);
            auto pL = tPl.slice<KB, TM>(0, 0);
            auto v0H = tKh.slice<DC, KB>(0 * DC, k0);  auto v0L = tKl.slice<DC, KB>(0 * DC, k0);
            opP.run(pH, v0H, O0);
#if MLA_MPP_TP >= 2
            opP.run(pH, v0L, O0);
#endif
#if MLA_MPP_TP >= 3
            opP.run(pL, v0H, O0);
#endif
            auto v1H = tKh.slice<DC, KB>(1 * DC, k0);  auto v1L = tKl.slice<DC, KB>(1 * DC, k0);
            opP.run(pH, v1H, O1);
#if MLA_MPP_TP >= 2
            opP.run(pH, v1L, O1);
#endif
#if MLA_MPP_TP >= 3
            opP.run(pL, v1H, O1);
#endif
            auto v2H = tKh.slice<DC, KB>(2 * DC, k0);  auto v2L = tKl.slice<DC, KB>(2 * DC, k0);
            opP.run(pH, v2H, O2);
#if MLA_MPP_TP >= 2
            opP.run(pH, v2L, O2);
#endif
#if MLA_MPP_TP >= 3
            opP.run(pL, v2H, O2);
#endif
            auto v3H = tKh.slice<DC, KB>(3 * DC, k0);  auto v3L = tKl.slice<DC, KB>(3 * DC, k0);
            opP.run(pH, v3H, O3);
#if MLA_MPP_TP >= 2
            opP.run(pH, v3L, O3);
#endif
#if MLA_MPP_TP >= 3
            opP.run(pL, v3H, O3);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < capO; ++i) {
        if (!O0.is_valid_element(i)) continue;
        const float inv = 1.0f / (PSC * lrow[rowO[i]]);
        device float* out = ctx + ((ulong)t * TM + rowO[i]) * L32_KVL + colO[i];
        out[0 * DC] = O0[i] * inv;
        out[1 * DC] = O1[i] * inv;
        out[2 * DC] = O2[i] * inv;
        out[3 * DC] = O3[i] * inv;
    }
}

// Split-K decode / verify variant of mla_attn_mpp: grid (N, S), split sp covers the keys [sp * kc, (sp + 1) * kc) (kc a multiple of the block, 256 here) of one token and ALL 32 heads, so every cache row is
// read once per layer (the 4-head / 8-head decode kernels read it 8 / 4 times).  part[((t * H + h) * S + sp) * (KVL + 2)] = acc[KVL], m, l; mla_attn_combine finishes.  reg_lo: used from this position on.
kernel void mla_attn_mpps(device const half* qh [[buffer(0)]], device const half* ql [[buffer(1)]], device const half* kh [[buffer(2)]], device const half* kl [[buffer(3)]],
                         device const int* d_pos0 [[buffer(4)]], device float* part [[buffer(5)]], constant float& scale [[buffer(6)]],
                          constant int& NSP [[buffer(7)]], constant int& kc [[buffer(8)]], constant int& reg_lo [[buffer(9)]],
                          uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, KB = MLA_MPP_KB, KPT = MLA_MPP_KB / 8, TM = 32, SGN = 8, NTH = SGN * 32, DC = 128, NDS = W / 64;
    constexpr float PSC = 4096.0f;
    threadgroup float Ss[TM * KB];
    threadgroup half* Ph = (threadgroup half*)Ss;   // P (hi, lo halves) overwrites S in place (every thread has read its scores into registers before the barrier)
    threadgroup half* Pl = Ph + TM * KB;
    threadgroup float mrow[TM], lrow[TM], corr[TM];
    threadgroup int changed;
    if (*d_pos0 < reg_lo) return;                   // the context regime of this kernel pair (the other kernels handle the shorter contexts)
    const int t = int(gid.x), sp = int(gid.y);
    const int lim = *d_pos0 + t;                    // the last key this token sees
    const int k_lo = sp * kc;
    if (k_lo > lim) return;                         // an empty split: nothing written, the combine reads only the splits that hold keys
    const int k_hi = min(lim + 1, k_lo + kc);
    const int kb0 = k_lo / KB, kb1 = (k_hi + KB - 1) / KB;   // the blocks of this split (kc is a multiple of KB)
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh((device half*)qh, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQl((device half*)ql, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKh((device half*)kh, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKl((device half*)kl, dextents<int32_t, 2>(W, 1 << 30));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Ss, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPh(Ph, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPl(Pl, dextents<int32_t, 2>(KB, TM));
    constexpr auto descS = matmul2d_descriptor(TM, KB, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descP = matmul2d_descriptor(TM, DC, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SGN>> opS;
    matmul2d<descP, execution_simdgroups<SGN>> opP;
    auto tAq0 = tQh.slice<64, TM>(0, int(t) * TM);
    auto tBk0 = tKh.slice<64, KB>(0, 0);
    auto tAp0 = tPh.slice<KB, TM>(0, 0);
    auto tBv0 = tKh.slice<DC, KB>(0, 0);
    auto S = opS.get_destination_cooperative_tensor<decltype(tAq0), decltype(tBk0), float>();
    auto O0 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O1 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O2 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    auto O3 = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    const uint16_t capS = S.get_capacity(), capO = O0.get_capacity();
    int rowO[TM * DC / NTH], colO[TM * DC / NTH];
    for (uint16_t i = 0; i < capO; ++i) {
        O0[i] = 0.0f; O1[i] = 0.0f; O2[i] = 0.0f; O3[i] = 0.0f;
        rowO[i] = O0.is_valid_element(i) ? int(O0.get_multidimensional_index(i)[1]) : 0;
        colO[i] = O0.is_valid_element(i) ? int(O0.get_multidimensional_index(i)[0]) : 0;
    }
    if (tid < TM) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kb = kb0; kb < kb1; ++kb) {
        const int k0 = kb * KB;
        for (uint16_t i = 0; i < capS; ++i) S[i] = 0.0f;
        for (int ds = 0; ds < NDS; ++ds) {
            auto aH = tQh.slice<64, TM>(ds * 64, int(t) * TM);
            auto aL = tQl.slice<64, TM>(ds * 64, int(t) * TM);
            auto bH = tKh.slice<64, KB>(ds * 64, k0);
            auto bL = tKl.slice<64, KB>(ds * 64, k0);
            opS.run(aH, bH, S);
            opS.run(aH, bL, S);
            opS.run(aL, bH, S);
        }
        S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // online softmax: 8 threads per row, 8 keys each
            const int r = int(tid) >> 3, c0 = (int(tid) & 7) * KPT;
            float sv[KPT];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                sv[j] = (k0 + c0 + j <= lim) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 4; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            threadgroup_barrier(mem_flags::mem_threadgroup);   // all scores are in registers: P may overwrite S
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const float p = exp(sv[j] - mnew);
                ps += p;
                const half hp = half(p * PSC);
                Ph[r * KB + c0 + j] = hp;
                Pl[r * KB + c0 + j] = half(p * PSC - float(hp));
            }
            for (ushort o = 4; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 7) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch = 0;
            for (int r = 0; r < TM; ++r) ch |= corr[r] != 1.0f;
            changed = ch;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
            for (uint16_t i = 0; i < capO; ++i) {
                const float cr = corr[rowO[i]];
                O0[i] *= cr; O1[i] *= cr; O2[i] *= cr; O3[i] *= cr;
            }
        }
        {
            auto pH = tPh.slice<KB, TM>(0, 0);
            auto pL = tPl.slice<KB, TM>(0, 0);
            auto v0H = tKh.slice<DC, KB>(0 * DC, k0);  auto v0L = tKl.slice<DC, KB>(0 * DC, k0);
            opP.run(pH, v0H, O0); opP.run(pH, v0L, O0); opP.run(pL, v0H, O0);
            auto v1H = tKh.slice<DC, KB>(1 * DC, k0);  auto v1L = tKl.slice<DC, KB>(1 * DC, k0);
            opP.run(pH, v1H, O1); opP.run(pH, v1L, O1); opP.run(pL, v1H, O1);
            auto v2H = tKh.slice<DC, KB>(2 * DC, k0);  auto v2L = tKl.slice<DC, KB>(2 * DC, k0);
            opP.run(pH, v2H, O2); opP.run(pH, v2L, O2); opP.run(pL, v2H, O2);
            auto v3H = tKh.slice<DC, KB>(3 * DC, k0);  auto v3L = tKl.slice<DC, KB>(3 * DC, k0);
            opP.run(pH, v3H, O3); opP.run(pH, v3L, O3); opP.run(pL, v3H, O3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the unnormalised partial result of this split: acc = sum exp(s - m) v (O holds it times PSC), m, l of every head
    for (uint16_t i = 0; i < capO; ++i) {
        if (!O0.is_valid_element(i)) continue;
        device float* out = part + (((ulong)t * TM + rowO[i]) * NSP + sp) * (L32_KVL + 2) + colO[i];
        out[0 * DC] = O0[i] * (1.0f / PSC);
        out[1 * DC] = O1[i] * (1.0f / PSC);
        out[2 * DC] = O2[i] * (1.0f / PSC);
        out[3 * DC] = O3[i] * (1.0f / PSC);
    }
    if (tid < TM) {
        device float* po = part + (((ulong)t * TM + tid) * NSP + sp) * (L32_KVL + 2);
        po[L32_KVL] = mrow[tid];
        po[L32_KVL + 1] = lrow[tid];
    }
}

// ------------------------------------------------------------------------------------------------ EXPANDED-form MLA attention for prompt chunks (the design of the CUDA engine's ling32_mla_exp.cu)
// The absorbed form (mla_attn_mpp) costs 2 x (576 + 512) flops per (query, key, head).  The latent cache is projected ONCE per chunk into per-head keys K_nope = c . wk_b^T (128 wide) and values V = c . wv_b^T (128 wide);
// attention then runs with 192-deep scores (128 nope + the 64 rope dims of the shared k_pe, read straight from the cache) and a 128-wide value: 2 x (192 + 128) = 640 flops (3.4 x fewer) plus the projection (about 13 %).
// The same function of the same inputs (re-associated).  Precision: every product is the three-term fp16 split (hi * hi + hi * lo + lo * hi, fp32 accumulation) as in mla_attn_mpp; the bf16 projection weights are
// converted once to fp16 x 256 (exact), so a projection term has two products (c_hi w, c_lo w), scaled back by 1/256.  Used while pos0 + N <= cap (the workspace holds the keys / values of the whole context, [H][cap][128]
// hi / lo planes each); longer contexts keep the absorbed kernels (they exit when pos0 + N <= absmin, these exit when pos0 + N > cap).

kernel void bf16_to_f16s(device const ushort* src [[buffer(0)]], device half* dst [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    dst[i] = half(bf16f_(src[i]) * 256.0f);
}

// q [N * H][192] (fp32, rope part already rotated) -> hi / lo halves in the layout [H][NR][192] (a head's tokens are contiguous rows).  grid N * H, 64 threads
kernel void mla_q_halves_e(device const float* q [[buffer(0)]], device half* qh [[buffer(1)]], device half* ql [[buffer(2)]], constant int& NR [[buffer(3)]], device const int* d_pos0 [[buffer(4)]],
                           constant int& cap [[buffer(5)]], constant int& Nq [[buffer(6)]], uint th [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (*d_pos0 + Nq > cap) return;
    constexpr int QD = L32_NOPE + L32_ROPE;
    const int t = int(th) / L32_H, h = int(th) % L32_H;
    const ulong r = (ulong)h * NR + t;
    for (int d = int(tid); d < QD; d += 64) {
        const float v = q[(ulong)th * QD + d];
        const half hv = half(v);
        qh[r * QD + d] = hv;
        ql[r * QD + d] = half(v - float(hv));
    }
}

// K_nope / V of the keys [64 kt, 64 kt + 64) of head h: acc = c . W^T over the 512 latent dims (c hi / lo from the cache halves, W = fp16 x 256), stored as hi / lo planes [h][key][128].  grid (cap / 64, H, 2), 128 threads
kernel void mla_proj_kv(device const half* ch [[buffer(0)]], device const half* cl [[buffer(1)]], device const half* wk16 [[buffer(2)]], device const half* wv16 [[buffer(3)]],
                        device half* Kh [[buffer(4)]], device half* Kl [[buffer(5)]], device half* Vh [[buffer(6)]], device half* Vl [[buffer(7)]], device const int* d_pos0 [[buffer(8)]],
                        constant int& Nq [[buffer(9)]], constant int& cap [[buffer(10)]], uint3 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, DN = 128;
    const int key0 = int(gid.x) * 64, h = int(gid.y), which = int(gid.z);
    if (*d_pos0 + Nq > cap || key0 >= *d_pos0 + Nq) return;
    device half* w = (device half*)((which == 0 ? wk16 : wv16) + (ulong)h * DN * L32_KVL);
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tAh((device half*)ch, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tAl((device half*)cl, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW(w, dextents<int32_t, 2>(L32_KVL, DN));
    constexpr auto desc = matmul2d_descriptor(64, DN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a0 = tAh.slice<64, 64>(0, key0);
    auto b0 = tW.slice<64, DN>(0, 0);
    auto acc = op.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    const uint16_t capA = acc.get_capacity();
    for (uint16_t i = 0; i < capA; ++i) acc[i] = 0.0f;
    for (int ds = 0; ds < L32_KVL / 64; ++ds) {
        auto aH = tAh.slice<64, 64>(ds * 64, key0);
        auto aL = tAl.slice<64, 64>(ds * 64, key0);
        auto bW = tW.slice<64, DN>(ds * 64, 0);
        op.run(aH, bW, acc);
        op.run(aL, bW, acc);
    }
    device half* oh = which == 0 ? Kh : Vh;
    device half* ol = which == 0 ? Kl : Vl;
    for (uint16_t i = 0; i < capA; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const int row = int(acc.get_multidimensional_index(i)[1]), col = int(acc.get_multidimensional_index(i)[0]);
        const float v = acc[i] * (1.0f / 256.0f);
        const half hv = half(v);
        const ulong at = ((ulong)h * cap + key0 + row) * DN + col;
        oh[at] = hv;
        ol[at] = half(v - float(hv));
    }
}

// The attention: one threadgroup (8 simdgroups) = 64 query rows (tokens t0 .. t0 + 63) of ONE head; keys in blocks of 64: S = Q K^T over 192 dims (the 128 nope dims from the projected keys, the 64 rope dims from the cache
// halves), online softmax in threadgroup memory (P x 4096 as in mla_attn_mpp), O += P V (128 wide, one cooperative tensor).  out av[t][h][128] = O / l * sigmoid(gate).  grid (ceil(N / 64), H), 256 threads
kernel void mla_attn_exp(device const half* qh [[buffer(0)]], device const half* ql [[buffer(1)]], device const half* Kh [[buffer(2)]], device const half* Kl [[buffer(3)]],
                         device const half* Vh [[buffer(4)]], device const half* Vl [[buffer(5)]], device const half* ch [[buffer(6)]], device const half* cl [[buffer(7)]],
                         device const int* d_pos0 [[buffer(8)]], device const float* gate [[buffer(9)]], device float* av [[buffer(10)]], constant float& scale [[buffer(11)]],
                         constant int& Nq [[buffer(12)]], constant int& NR [[buffer(13)]], constant int& cap [[buffer(14)]],
                         uint2 gid [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int W = L32_KVL + L32_ROPE, QD = L32_NOPE + L32_ROPE, KB = 64, KPT = KB / 4, TM = 64, SGN = 8, NTH = SGN * 32, DC = 128;
    constexpr float PSC = 4096.0f;
    const int pos0 = *d_pos0;
    if (pos0 + Nq > cap) return;
    const int t0 = int(gid.x) * 64, h = int(gid.y);
    threadgroup float Ss[TM * KB];
    threadgroup half* Ph = (threadgroup half*)Ss;   // P (hi, lo halves) overwrites S in place (every thread has read its scores into registers before the barrier)
    threadgroup half* Pl = Ph + TM * KB;
    threadgroup float mrow[TM], lrow[TM], corr[TM];
    threadgroup int changed;
    const int maxlim = pos0 + min(t0 + TM - 1, Nq - 1);   // the last key any row of this tile sees
    const int nkb = (maxlim + KB) / KB;
    const int qrow = h * NR + t0;                          // the first query row of this tile in qh / ql
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh((device half*)qh, dextents<int32_t, 2>(QD, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQl((device half*)ql, dextents<int32_t, 2>(QD, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKh((device half*)Kh, dextents<int32_t, 2>(DC, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKl((device half*)Kl, dextents<int32_t, 2>(DC, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tVh((device half*)Vh, dextents<int32_t, 2>(DC, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tVl((device half*)Vl, dextents<int32_t, 2>(DC, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tCh((device half*)ch, dextents<int32_t, 2>(W, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tCl((device half*)cl, dextents<int32_t, 2>(W, 1 << 30));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(Ss, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPh(Ph, dextents<int32_t, 2>(KB, TM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPl(Pl, dextents<int32_t, 2>(KB, TM));
    constexpr auto descS = matmul2d_descriptor(TM, KB, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descP = matmul2d_descriptor(TM, DC, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descS, execution_simdgroups<SGN>> opS;
    matmul2d<descP, execution_simdgroups<SGN>> opP;
    auto tAq0 = tQh.slice<64, TM>(0, qrow);
    auto tBk0 = tKh.slice<64, KB>(0, 0);
    auto tAp0 = tPh.slice<KB, TM>(0, 0);
    auto tBv0 = tVh.slice<DC, KB>(0, 0);
    auto S = opS.get_destination_cooperative_tensor<decltype(tAq0), decltype(tBk0), float>();
    auto O = opP.get_destination_cooperative_tensor<decltype(tAp0), decltype(tBv0), float>();
    const uint16_t capS = S.get_capacity(), capO = O.get_capacity();
    int rowO[TM * DC / NTH], colO[TM * DC / NTH];
    for (uint16_t i = 0; i < capO; ++i) {
        O[i] = 0.0f;
        rowO[i] = O.is_valid_element(i) ? int(O.get_multidimensional_index(i)[1]) : 0;
        colO[i] = O.is_valid_element(i) ? int(O.get_multidimensional_index(i)[0]) : 0;
    }
    if (tid < TM) { mrow[tid] = -FLT_MAX; lrow[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int hrow = h * cap;   // the first row of head h in the key / value planes
    for (int kb = 0; kb < nkb; ++kb) {
        const int k0 = kb * KB;
        for (uint16_t i = 0; i < capS; ++i) S[i] = 0.0f;
        for (int ds = 0; ds < 2; ++ds) {   // the nope dims: projected keys
            auto aH = tQh.slice<64, TM>(ds * 64, qrow);
            auto aL = tQl.slice<64, TM>(ds * 64, qrow);
            auto bH = tKh.slice<64, KB>(ds * 64, hrow + k0);
            auto bL = tKl.slice<64, KB>(ds * 64, hrow + k0);
            opS.run(aH, bH, S);
            opS.run(aH, bL, S);
            opS.run(aL, bH, S);
        }
        {   // the rope dims: the shared k_pe, the columns 512 .. 575 of the cache halves
            auto aH = tQh.slice<64, TM>(2 * 64, qrow);
            auto aL = tQl.slice<64, TM>(2 * 64, qrow);
            auto bH = tCh.slice<64, KB>(L32_KVL, k0);
            auto bL = tCl.slice<64, KB>(L32_KVL, k0);
            opS.run(aH, bH, S);
            opS.run(aH, bL, S);
            opS.run(aL, bH, S);
        }
        S.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // online softmax: 4 threads per row, 16 keys each
            const int r = int(tid) >> 2, c0 = (int(tid) & 3) * KPT;
            const int lim = pos0 + t0 + r;                // the last key this row sees
            const bool rok = t0 + r < Nq;
            float sv[KPT];
            float mb = -FLT_MAX;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                sv[j] = (rok && k0 + c0 + j <= lim) ? Ss[r * KB + c0 + j] * scale : -INFINITY;
                mb = max(mb, sv[j]);
            }
            for (ushort o = 2; o >= 1; o >>= 1) mb = max(mb, simd_shuffle_xor(mb, o));
            threadgroup_barrier(mem_flags::mem_threadgroup);   // all scores are in registers: P may overwrite S
            const float mold = mrow[r];
            const float mnew = max(mold, mb);
            float ps = 0.0f;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                const float p = exp(sv[j] - mnew);
                ps += p;
                const half hp = half(p * PSC);
                Ph[r * KB + c0 + j] = hp;
                Pl[r * KB + c0 + j] = half(p * PSC - float(hp));
            }
            for (ushort o = 2; o >= 1; o >>= 1) ps += simd_shuffle_xor(ps, o);
            if ((tid & 3) == 0) {
                const float cr = exp(mold - mnew);
                corr[r] = cr;
                lrow[r] = lrow[r] * cr + ps;
                mrow[r] = mnew;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int ch2 = 0;
            for (int r = 0; r < TM; ++r) ch2 |= corr[r] != 1.0f;
            changed = ch2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (changed) {
            for (uint16_t i = 0; i < capO; ++i) O[i] *= corr[rowO[i]];
        }
        {
            auto pH = tPh.slice<KB, TM>(0, 0);
            auto pL = tPl.slice<KB, TM>(0, 0);
            auto vH = tVh.slice<DC, KB>(0, hrow + k0);
            auto vL = tVl.slice<DC, KB>(0, hrow + k0);
            opP.run(pH, vH, O);
            opP.run(pH, vL, O);
            opP.run(pL, vH, O);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < capO; ++i) {
        if (!O.is_valid_element(i)) continue;
        const int t = t0 + rowO[i];
        if (t >= Nq) continue;
        const float inv = 1.0f / (PSC * lrow[rowO[i]]);
        const int th = t * L32_H + h;
        av[(ulong)th * DC + colO[i]] = O[i] * inv * sigmoidf_(gate[th]);
    }
}
