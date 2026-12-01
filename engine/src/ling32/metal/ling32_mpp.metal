// ling32_mpp.metal - prefill GEMMs on the M5's neural accelerators (Metal 4 MetalPerformancePrimitives matmul2d), compiled together with ling32_core.metal.
// C[N][rows] = X[N][K] . W[rows][K]^T with W an S_K matrix.  The weights go to the matrix unit as small EXACT integers (S8: q, S4..S6: 2q - c, odd, exact in fp16) decoded tile by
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

template <int CODE, int TM, int TN, int SG, int TERMS>
kernel void mm_dense(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]], device const half* xl [[buffer(2)]], device float* C [[buffer(3)]],
                     constant int& rows [[buffer(4)]], constant int& K [[buffer(5)]], constant int& N [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TK = 64, NTH = SG * 32, TPR = NTH / TN, WPT = TK / TPR;
    constexpr int SBB = sb_ct_(CODE);
    constexpr float QC = CODE == 8 ? 0.0f : CODE == 4 ? 15.0f : CODE == 5 ? 31.0f : 63.0f;   // S4..S6: weight = (2 b - QC) * eff / 2
    constexpr float ESC = CODE == 8 ? 1.0f : 0.5f;
    threadgroup half wi[TN * TK];
    threadgroup float effs[TN];
    const int n0 = int(tg.x) * TN, row0 = int(tg.y) * TM, nsb = K >> 8;
    const int r = int(tid) / TPR, kq = (int(tid) % TPR) * WPT;
    const bool rvalid = n0 + r < rows;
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
        auto tA = tH.template slice<TK, TM>(ks * TK, row0);
        op.run(tA, tW, tmp);
        if (TERMS >= 2) {
            auto tAl = tL.template slice<TK, TM>(ks * TK, row0);
            op.run(tAl, tW, tmp);
        }
        for (uint16_t i = 0; i < cap; ++i) acc[i] += tmp[i] * effs[colof[i]];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(rows, 1 << 30));
    acc.store(tC.slice(n0, row0));
}
#define MMD(C, T) template [[host_name("mm_dense_" #C "_" #T)]] kernel decltype(mm_dense<C, 64, 64, 4, T>) mm_dense<C, 64, 64, 4, T>;
MMD(4, 1) MMD(4, 2) MMD(5, 1) MMD(5, 2) MMD(6, 1) MMD(6, 2) MMD(8, 1) MMD(8, 2)
