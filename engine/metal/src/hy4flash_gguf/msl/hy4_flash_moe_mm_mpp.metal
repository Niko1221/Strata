// engine/metal/src/hy4flash_gguf/msl/hy4_flash_moe_mm_mpp.metal - Metal 4 MPP matmul2d routed-expert grouped GEMM.
//
// Compiled ONLY when probe_moe_mpp() confirms Metal 4 + cooperative-tensor K4 support (Apple M5+).
// M1-M4 Macs leave this file out of the library and run hy4_flash_moe_mm.metal's pure Metal 3 simdgroup_matrix
// kernels instead, avoiding any MetalPerformancePrimitives header/compile failure on macOS 15 or M1-M4 GPUs.
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template <int FMT, int TM, int TN, int SG, typename S, int TKP>
kernel void hy4_flash_mm2_gu(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                       constant Hy4FlashMmArgs& a [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TK = TKP, NT = SG * 32;
    HY4_FLASH_MM_FITS(sizeof(S) * (TM + 2 * TN) * TK + 4 * fmt<FMT>::TAB);
    threadgroup uint tab[fmt<FMT>::TAB];
    threadgroup S xs[TM * TK];
    threadgroup S wg[TN * TK], wu[TN * TK];
    if (tg.y >= a.n_tile) return;
    if (fmt<FMT>::TAB > 1) load_tab<FMT>(tab, tid, NT);
    const int2 tl = tiles[tg.y];
    if (tl.x < 0) return;   // a padding entry of the tile list (the host fills the tail it did not use)
    const int g = tl.x, c = plan[a.off_gstart + g] + tl.y;
    const int ne = min(TM, plan[a.off_gstart + g + 1] - c);
    device const int* etok = plan + a.off_etok + c;
    device const uchar* E = W + (ulong)plan[a.off_gexp + g] * a.gu_stride;
    const int n0 = int(tg.x) * TN, L = int(a.n_latent);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    constexpr auto desc_acc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    matmul2d<desc_acc, execution_simdgroups<SG>> op_acc;
    tensor<threadgroup S, dextents<int32_t, 2>, tensor_inline> tA(xs, dextents<int32_t, 2>(TK, TM));
    tensor<threadgroup S, dextents<int32_t, 2>, tensor_inline> tG(wg, dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup S, dextents<int32_t, 2>, tensor_inline> tU(wu, dextents<int32_t, 2>(TK, TN));
    auto accg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto accu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    for (uint16_t i = 0; i < accg.get_capacity(); ++i)
        if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }
    for (int k0 = 0; k0 < L; k0 += TK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_stage_x<TM, S, TK>(x, etok, true, c, ne, L, k0, xs, tid, NT);
        for (int i = tid; i < 2 * TN * (TK / 16); i += NT) {
            const int mat = i / (TN * (TK / 16)), rem = i % (TN * (TK / 16));
            const int r = rem / (TK / 16), part = rem % (TK / 16);
            const int f = min(n0 + r, int(a.n_ff) - 1);
            device const uchar* row = E + (mat ? a.up_off : a.gate_off) + (ulong)f * a.gu_row;
            MmDeq16<FMT, S>::run(row, k0 + 16 * part, (mat ? wu : wg) + r * TK + 16 * part, tab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hy4_flash_mm_flat) {
            op_acc.run(tA, tG, accg);
            op_acc.run(tA, tU, accu);
        } else {
            auto pg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
            auto pu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
            op.run(tA, tG, pg);
            op.run(tA, tU, pu);
            for (uint16_t i = 0; i < pg.get_capacity(); ++i)
                if (pg.is_valid_element(i)) { accg[i] += pg[i]; accu[i] += pu[i]; }
        }
    }
    for (uint16_t i = 0; i < accg.get_capacity(); ++i)
        if (accg.is_valid_element(i)) {
            const auto ix = accg.get_multidimensional_index(i);   // (column, row) in the TM x TN tile
            const int col = int(ix[0]), r = int(ix[1]);
            const float g2 = min(accg[i], a.limit), u2 = clamp(accu[i], -a.limit, a.limit);
            if (r < ne && n0 + col < int(a.n_ff)) h[(ulong)(c + r) * a.n_ff + n0 + col] = hy4_flash_silu(g2) * u2;
        }
}

template <int FMT, int TM, int TN, int SG, typename S, int TKP>
kernel void hy4_flash_mm2_down(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                         device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                         constant Hy4FlashMmArgs& a [[buffer(4)]], device const int2* tiles [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TK = TKP, NT = SG * 32;
    HY4_FLASH_MM_FITS(sizeof(S) * (TM + TN) * TK + 4 * fmt<FMT>::TAB);
    threadgroup uint tab[fmt<FMT>::TAB];
    threadgroup S xs[TM * TK];
    threadgroup S wd[TN * TK];
    if (tg.y >= a.n_tile) return;
    if (fmt<FMT>::TAB > 1) load_tab<FMT>(tab, tid, NT);
    const int2 tl = tiles[tg.y];
    if (tl.x < 0) return;   // a padding entry of the tile list (the host fills the tail it did not use)
    const int g = tl.x, c = plan[a.off_gstart + g] + tl.y;
    const int ne = min(TM, plan[a.off_gstart + g + 1] - c);
    device const uchar* D = W + (ulong)plan[a.off_gexp + g] * a.d_stride + a.down_off;
    const int n0 = int(tg.x) * TN, F = int(a.n_ff);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false);
    constexpr auto desc_acc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    matmul2d<desc_acc, execution_simdgroups<SG>> op_acc;
    tensor<threadgroup S, dextents<int32_t, 2>, tensor_inline> tA(xs, dextents<int32_t, 2>(TK, TM));
    tensor<threadgroup S, dextents<int32_t, 2>, tensor_inline> tB(wd, dextents<int32_t, 2>(TK, TN));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (int k0 = 0; k0 < F; k0 += TK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_stage_x<TM, S, TK>(h, plan, false, c, ne, F, k0, xs, tid, NT);
        for (int i = tid; i < TN * (TK / 16); i += NT) {
            const int r = i / (TK / 16), part = i % (TK / 16);
            const int d = min(n0 + r, int(a.n_latent) - 1);
            MmDeq16<FMT, S>::run(D + (ulong)d * a.d_row, k0 + 16 * part, wd + r * TK + 16 * part, tab);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (hy4_flash_mm_flat) op_acc.run(tA, tB, acc);
        else {
            auto p = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            op.run(tA, tB, p);
            for (uint16_t i = 0; i < p.get_capacity(); ++i)
                if (p.is_valid_element(i)) acc[i] += p[i];
        }
    }
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const int col = int(ix[0]), r = int(ix[1]);
            if (r < ne && n0 + col < int(a.n_latent))
                ye[(ulong)(c + r) * a.n_latent + n0 + col] = acc[i] * as_type<float>(plan[a.off_ew + c + r]);
        }
}

// host name hy4_flash_mm2_{gu,down}_TM_TN_SG_{half,float}[_kTK] (TK 32 has no suffix)
#define HY4_FLASH_MM2GU_(M, N, G, T, K, NM) template [[host_name("hy4_flash_mm2_gu_" #M "_" #N "_" #G "_" #T NM)]] \
                                     kernel decltype(hy4_flash_mm2_gu<T_IQ2_XXS, M, N, G, T, K>) hy4_flash_mm2_gu<T_IQ2_XXS, M, N, G, T, K>;
#define HY4_FLASH_MM2DN_(M, N, G, T, K, NM) template [[host_name("hy4_flash_mm2_down_" #M "_" #N "_" #G "_" #T NM)]] \
                                     kernel decltype(hy4_flash_mm2_down<T_Q4_K, M, N, G, T, K>) hy4_flash_mm2_down<T_Q4_K, M, N, G, T, K>;
#define HY4_FLASH_MM2(M, N, G, T) HY4_FLASH_MM2GU_(M, N, G, T, 32, "") HY4_FLASH_MM2DN_(M, N, G, T, 32, "")
#define HY4_FLASH_MM2K(M, N, G, T, K) HY4_FLASH_MM2GU_(M, N, G, T, K, "_k" #K) HY4_FLASH_MM2DN_(M, N, G, T, K, "_k" #K)
#define HY4_FLASH_MM2GU_F_(F, M, N, G, T, K, NM) template [[host_name("hy4_flash_mm2_gu_f" #F "_" #M "_" #N "_" #G "_" #T NM)]] \
                                     kernel decltype(hy4_flash_mm2_gu<F, M, N, G, T, K>) hy4_flash_mm2_gu<F, M, N, G, T, K>;
#define HY4_FLASH_MM2DN_F_(F, M, N, G, T, K, NM) template [[host_name("hy4_flash_mm2_down_f" #F "_" #M "_" #N "_" #G "_" #T NM)]] \
                                     kernel decltype(hy4_flash_mm2_down<F, M, N, G, T, K>) hy4_flash_mm2_down<F, M, N, G, T, K>;
#define HY4_FLASH_MM2GU_F(F, M, N, G, T) HY4_FLASH_MM2GU_F_(F, M, N, G, T, 32, "")
#define HY4_FLASH_MM2DN_F(F, M, N, G, T) HY4_FLASH_MM2DN_F_(F, M, N, G, T, 32, "")
#define HY4_FLASH_MM2GU_FK(F, M, N, G, T, K) HY4_FLASH_MM2GU_F_(F, M, N, G, T, K, "_k" #K)
#define HY4_FLASH_MM2DN_FK(F, M, N, G, T, K) HY4_FLASH_MM2DN_F_(F, M, N, G, T, K, "_k" #K)

HY4_FLASH_MM2(64, 32, 4, half) HY4_FLASH_MM2(64, 64, 4, half) HY4_FLASH_MM2(32, 32, 2, half) HY4_FLASH_MM2(16, 32, 1, half)
HY4_FLASH_MM2(32, 64, 2, half) HY4_FLASH_MM2(128, 32, 4, half) HY4_FLASH_MM2(128, 64, 4, half) HY4_FLASH_MM2(64, 32, 2, half)
HY4_FLASH_MM2(64, 32, 4, float) HY4_FLASH_MM2(64, 64, 4, float) HY4_FLASH_MM2(32, 32, 2, float) HY4_FLASH_MM2(128, 32, 4, float)
HY4_FLASH_MM2(16, 32, 1, float) HY4_FLASH_MM2(32, 64, 2, float)
HY4_FLASH_MM2K(64, 32, 4, half, 64) HY4_FLASH_MM2K(64, 64, 4, half, 64) HY4_FLASH_MM2K(32, 32, 2, half, 64)
HY4_FLASH_MM2K(32, 32, 2, float, 64) HY4_FLASH_MM2K(32, 64, 2, half, 64)

// additional Hy4.1 formats: legacy (IQ2_CH, Q4_K_M, Q3_K) + all GSQ-RCO routed expert quant types (TK=32 & TK=64 half)
#define HY4_FLASH_MM2GU_ALL(F) \
    HY4_FLASH_MM2GU_F(F, 64, 32, 4, half) HY4_FLASH_MM2GU_F(F, 64, 64, 4, half) \
    HY4_FLASH_MM2GU_FK(F, 64, 32, 4, half, 64) HY4_FLASH_MM2GU_FK(F, 64, 64, 4, half, 64) \
    HY4_FLASH_MM2GU_F(F, 64, 64, 4, float) HY4_FLASH_MM2GU_F(F, 64, 32, 4, float)
#define HY4_FLASH_MM2DN_ALL(F) \
    HY4_FLASH_MM2DN_F(F, 64, 32, 4, half) HY4_FLASH_MM2DN_F(F, 64, 64, 4, half) \
    HY4_FLASH_MM2DN_FK(F, 64, 32, 4, half, 64) HY4_FLASH_MM2DN_FK(F, 64, 64, 4, half, 64) \
    HY4_FLASH_MM2DN_F(F, 64, 64, 4, float) HY4_FLASH_MM2DN_F(F, 64, 32, 4, float)

HY4_FLASH_MM2GU_ALL(T_Q1_0)    HY4_FLASH_MM2DN_ALL(T_Q1_0)
HY4_FLASH_MM2GU_ALL(T_Q2_K)    HY4_FLASH_MM2DN_ALL(T_Q2_K)
HY4_FLASH_MM2GU_ALL(T_Q3_K)    HY4_FLASH_MM2DN_ALL(T_Q3_K)
HY4_FLASH_MM2GU_ALL(T_Q4_K)
HY4_FLASH_MM2GU_ALL(T_Q5_K)    HY4_FLASH_MM2DN_ALL(T_Q5_K)
HY4_FLASH_MM2GU_ALL(T_Q6_K)    HY4_FLASH_MM2DN_ALL(T_Q6_K)
                               HY4_FLASH_MM2DN_ALL(T_IQ2_XXS)
HY4_FLASH_MM2GU_ALL(T_IQ2_XS)  HY4_FLASH_MM2DN_ALL(T_IQ2_XS)
HY4_FLASH_MM2GU_ALL(T_IQ2_S)   HY4_FLASH_MM2DN_ALL(T_IQ2_S)
HY4_FLASH_MM2GU_ALL(T_IQ3_XXS) HY4_FLASH_MM2DN_ALL(T_IQ3_XXS)
HY4_FLASH_MM2GU_ALL(T_IQ3_S)   HY4_FLASH_MM2DN_ALL(T_IQ3_S)
HY4_FLASH_MM2GU_ALL(T_IQ4_NL)  HY4_FLASH_MM2DN_ALL(T_IQ4_NL)
HY4_FLASH_MM2GU_ALL(T_IQ4_XS)  HY4_FLASH_MM2DN_ALL(T_IQ4_XS)
#endif
