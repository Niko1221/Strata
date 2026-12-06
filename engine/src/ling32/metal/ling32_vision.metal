// ling32_vision.metal - the Ling-3.2-Air picture encoder (qwen3_moe_vit: 27 blocks, hidden 1152, 16 heads x 72, ffn 4304, merger + 2 linear layers) on the Metal GPU.
// Compiled on its own (ling32_metal_vision_gpu.hpp), with the prelude  VIT_D VIT_H VIT_HD VIT_HDP (head dim padded to a multiple of 16) VIT_NF (rope frequencies per axis).
//
// Matrix products run on the M5's neural accelerators (Metal 4 MetalPerformancePrimitives matmul2d).  Weights are BF16 widened to fp16 (exact, but for values below 6e-5), activations are
// split in two fp16 numbers (hi, lo = the rounding remainder) and a product costs two or three MMAs with an fp32 accumulator: fp32-like accuracy, the form of the engine's prefill GEMMs.
//   X . W^T  with W [N][K] fp16 (K a multiple of 64, N rows padded to a multiple of the tile), X as xh / xl [M][K] fp16.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// products per matrix multiplication of the attention: 3 = hi.hi + lo.hi + hi.lo (fp32-like), 2 = the second operand in one half only (hi.hi + lo.hi for Q.K^T, hi.hi + hi.lo for P.V)
#ifndef VIT_QK_TERMS
#define VIT_QK_TERMS 3
#endif
#ifndef VIT_PV_TERMS
#define VIT_PV_TERMS 3
#endif

inline float vit_tg_sum(float v, threadgroup float* sm, uint tid, uint n) {
    v = simd_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < (n >> 5); ++i) t += sm[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
inline float vit_tg_max(float v, threadgroup float* sm, uint tid, uint n) {
    v = simd_max(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = sm[0];
    for (uint i = 1; i < (n >> 5); ++i) t = max(t, sm[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// erf: Abramowitz-Stegun 7.1.26 refined by one Newton-free rational correction is not needed here; max abs error 1.5e-7 (the GELU outputs are ~1)
inline float vit_erf(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f, a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
inline float vit_gelu_tanh(float x) { return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float vit_gelu_erf(float x) { return 0.5f * x * (1.0f + vit_erf(x * 0.7071067811865476f)); }

// LayerNorm of every row of x [rows][VIT_D] (fp32) into halves (hi, lo).  grid rows, 256 threads
kernel void vit_ln(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]], device half* oh [[buffer(3)]], device half* ol [[buffer(4)]],
                   constant float& eps [[buffer(5)]], uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    device const float* xr = x + (ulong)r * VIT_D;
    float s = 0.0f;
    for (int i = int(tid); i < VIT_D; i += 256) s += xr[i];
    const float mu = vit_tg_sum(s, sm, tid, 256) / float(VIT_D);
    float v = 0.0f;
    for (int i = int(tid); i < VIT_D; i += 256) { const float d = xr[i] - mu; v += d * d; }
    const float inv = 1.0f / sqrt(vit_tg_sum(v, sm, tid, 256) / float(VIT_D) + eps);
    for (int i = int(tid); i < VIT_D; i += 256) {
        const float y = (xr[i] - mu) * inv * w[i] + b[i];
        const half h = half(y);
        oh[(ulong)r * VIT_D + i] = h;
        ol[(ulong)r * VIT_D + i] = half(y - float(h));
    }
}

// C = X . W^T (+ bias) with the epilogue MODE:  0 store fp32 (Cf),  1 Cf += (the residual stream),  2 GELU(tanh) into halves (Oh, Ol),  3 GELU(erf) into halves.
// TERMS 2: Xh.W + Xl.W.  grid (ceil(N / TN), ceil(M / TM)), 32 * SG threads.  Rows of X beyond M read zeros (padded buffers); outputs only for r < M, c < N.  ldo: row stride of the outputs.
template <int TM, int TN, int SG, int MODE>
kernel void vit_gemm(device const half* xh [[buffer(0)]], device const half* xl [[buffer(1)]], device const half* W [[buffer(2)]], device const float* bias [[buffer(3)]],
                     device float* Cf [[buffer(4)]], device half* Oh [[buffer(5)]], device half* Ol [[buffer(6)]],
                     constant int& K [[buffer(7)]], constant int& N [[buffer(8)]], constant int& M [[buffer(9)]], constant int& ldo [[buffer(10)]],
                     uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int TK = 64;
    const int n0 = int(tg.x) * TN, row0 = int(tg.y) * TM;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)xh, dextents<int32_t, 2>(K, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tL((device half*)xl, dextents<int32_t, 2>(K, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tW((device half*)(W + (ulong)n0 * K), dextents<int32_t, 2>(K, TN));
    auto tA0 = tH.template slice<TK, TM>(0, row0);
    auto tB0 = tW.template slice<TK, TN>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
    for (int ks = 0; ks < K / TK; ++ks) {
        auto tB = tW.template slice<TK, TN>(ks * TK, 0);
        auto tA = tH.template slice<TK, TM>(ks * TK, row0);
        op.run(tA, tB, acc);
        auto tAl = tL.template slice<TK, TM>(ks * TK, row0);
        op.run(tAl, tB, acc);
    }
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const int c = n0 + int(idx[0]), r = row0 + int(idx[1]);
        if (c >= N || r >= M) continue;
        float v = acc[i] + bias[c];
        const ulong o = (ulong)r * ldo + c;
        if (MODE == 0) Cf[o] = v;
        else if (MODE == 1) Cf[o] += v;
        else {
            v = MODE == 2 ? vit_gelu_tanh(v) : vit_gelu_erf(v);
            const half h = half(v);
            Oh[o] = h;
            Ol[o] = half(v - float(h));
        }
    }
}
#define VIT_GEMM(TM, TN, SG, MODE) template [[host_name("vit_gemm_" #TM "_" #TN "_" #MODE)]] kernel decltype(vit_gemm<TM, TN, SG, MODE>) vit_gemm<TM, TN, SG, MODE>;
VIT_GEMM(64, 64, 4, 0)
VIT_GEMM(64, 64, 4, 1)
VIT_GEMM(64, 64, 4, 2)
VIT_GEMM(64, 64, 4, 3)

// q / k / v of one patch out of the qkv row [3 * VIT_D] (fp32): the 2-D rope on q and k (row angles on the first VIT_NF dims of a half head, column angles on the next VIT_NF; dim j pairs with j + VIT_HD / 2),
// then q, k as halves hi / lo [head][Sp][VIT_HDP] and v transposed [head][VIT_HDP][Sp].  Padding stays zero (the buffers are zeroed).  grid S, 128 threads
kernel void vit_qkv_prep(device const float* qkv [[buffer(0)]], device const float* cs [[buffer(1)]], device const float* sn [[buffer(2)]], device const int* prow [[buffer(3)]], device const int* pcol [[buffer(4)]],
                         device half* qh [[buffer(5)]], device half* ql [[buffer(6)]], device half* kh [[buffer(7)]], device half* kl [[buffer(8)]], device half* vh [[buffer(9)]], device half* vl [[buffer(10)]],
                         constant int& Sp [[buffer(11)]], uint s [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int HALF = VIT_HD / 2;
    device const float* row = qkv + (ulong)s * 3 * VIT_D;
    for (int t = int(tid); t < 2 * VIT_H * HALF; t += 128) {   // (q | k, head, j < HALF)
        const int part = t / (VIT_H * HALF), hh = (t / HALF) % VIT_H, j = t % HALF;
        device const float* v = row + part * VIT_D + hh * VIT_HD;
        const int pos = j < VIT_NF ? prow[s] : pcol[s];
        const float co = cs[pos * VIT_NF + (j % VIT_NF)], si = sn[pos * VIT_NF + (j % VIT_NF)];
        const float a = v[j], b = v[j + HALF];
        const float o0 = a * co - b * si, o1 = b * co + a * si;
        device half* dh = (part == 0 ? qh : kh) + ((ulong)hh * Sp + s) * VIT_HDP;
        device half* dl = (part == 0 ? ql : kl) + ((ulong)hh * Sp + s) * VIT_HDP;
        const half h0 = half(o0), h1 = half(o1);
        dh[j] = h0; dl[j] = half(o0 - float(h0));
        dh[j + HALF] = h1; dl[j + HALF] = half(o1 - float(h1));
    }
    for (int t = int(tid); t < VIT_H * VIT_HD; t += 128) {
        const int hh = t / VIT_HD, d = t % VIT_HD;
        const float x = row[2 * VIT_D + hh * VIT_HD + d];
        const half h = half(x);
        vh[((ulong)hh * VIT_HDP + d) * Sp + s] = h;
        vl[((ulong)hh * VIT_HDP + d) * Sp + s] = half(x - float(h));
    }
}

// scores of one block of QB query rows against all Sp keys: Sc[head][r][key] = Q . K^T (unscaled), Q and K as hi / lo halves: Qh.Kh + Ql.Kh + Qh.Kl.
// grid (Sp / TN, QB / TM, VIT_H), 32 * SG threads.  q0: first query row of the block.
template <int TM, int TN, int SG>
kernel void vit_qk(device const half* qh [[buffer(0)]], device const half* ql [[buffer(1)]], device const half* kh [[buffer(2)]], device const half* kl [[buffer(3)]], device float* Sc [[buffer(4)]],
                   constant int& Sp [[buffer(5)]], constant int& q0 [[buffer(6)]], constant int& QB [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]]) {
    constexpr int TK = VIT_HDP;
    const int n0 = int(tg.x) * TN, row0 = int(tg.y) * TM, hh = int(tg.z);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const ulong qo = ((ulong)hh * Sp + q0 + row0) * VIT_HDP, ko = ((ulong)hh * Sp + n0) * VIT_HDP;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQh((device half*)(qh + qo), dextents<int32_t, 2>(TK, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQl((device half*)(ql + qo), dextents<int32_t, 2>(TK, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKh((device half*)(kh + ko), dextents<int32_t, 2>(TK, TN));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tKl((device half*)(kl + ko), dextents<int32_t, 2>(TK, TN));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tQh), decltype(tKh), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
    op.run(tQh, tKh, acc);
    op.run(tQl, tKh, acc);
    if (VIT_QK_TERMS >= 3) op.run(tQh, tKl, acc);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Sc + ((ulong)hh * QB + row0) * Sp, dextents<int32_t, 2>(Sp, TM));
    acc.store(tC.slice(n0, 0));
}
template [[host_name("vit_qk_64_64")]] kernel decltype(vit_qk<64, 64, 4>) vit_qk<64, 64, 4>;

// softmax rows (unnormalised): P = exp((s - max) * scale) as halves hi / lo (zero for keys >= S), inv[head][row] = 1 / sum.  grid (QB, VIT_H), 256 threads
kernel void vit_softmax(device const float* Sc [[buffer(0)]], device half* ph [[buffer(1)]], device half* pl [[buffer(2)]], device float* inv [[buffer(3)]],
                        constant int& Sp [[buffer(4)]], constant int& S [[buffer(5)]], constant int& QB [[buffer(6)]], constant float& scale [[buffer(7)]],
                        uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong base = ((ulong)g.y * QB + g.x) * Sp;
    device const float* s = Sc + base;
    float mx = -INFINITY;
    for (int j = int(tid); j < S; j += 256) mx = max(mx, s[j]);
    mx = vit_tg_max(mx, sm, tid, 256);
    float sum = 0.0f;
    for (int j = int(tid); j < Sp; j += 256) {
        float e = 0.0f;
        if (j < S) e = exp((s[j] - mx) * scale);
        sum += e;
        const half h = half(e);
        ph[base + j] = h;
        if (VIT_PV_TERMS >= 3) pl[base + j] = half(e - float(h));
    }
    sum = vit_tg_sum(sum, sm, tid, 256);
    if (tid == 0) inv[g.y * QB + g.x] = 1.0f / sum;
}

// O = P . V per head for the block of QB query rows: Ph.Vh + Pl.Vh + Ph.Vl (V transposed [head][VIT_HDP][Sp]); the row scale inv is applied and the result goes as halves (hi / lo) into the
// attention output att [Sp][VIT_D] (columns head * VIT_HD ...).  grid (1, QB / TM, VIT_H), 32 * SG threads.
template <int TM, int TN, int SG>
kernel void vit_pv(device const half* ph [[buffer(0)]], device const half* pl [[buffer(1)]], device const half* vh [[buffer(2)]], device const half* vl [[buffer(3)]], device const float* inv [[buffer(4)]],
                   device half* ah [[buffer(5)]], device half* al [[buffer(6)]], constant int& Sp [[buffer(7)]], constant int& S [[buffer(8)]], constant int& q0 [[buffer(9)]], constant int& QB [[buffer(10)]],
                   uint3 tg [[threadgroup_position_in_grid]]) {
    constexpr int TK = 64;
    const int row0 = int(tg.y) * TM, hh = int(tg.z);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    const ulong po = ((ulong)hh * QB + row0) * Sp, vo = (ulong)hh * VIT_HDP * Sp;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tPh((device half*)(ph + po), dextents<int32_t, 2>(Sp, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tPl((device half*)(pl + po), dextents<int32_t, 2>(Sp, TM));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tVh((device half*)(vh + vo), dextents<int32_t, 2>(Sp, TN));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tVl((device half*)(vl + vo), dextents<int32_t, 2>(Sp, TN));
    auto tA0 = tPh.template slice<TK, TM>(0, 0);
    auto tB0 = tVh.template slice<TK, TN>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    const uint16_t cap = acc.get_capacity();
    for (uint16_t i = 0; i < cap; ++i) acc[i] = 0.0f;
    for (int ks = 0; ks < Sp / TK; ++ks) {
        auto bh = tVh.template slice<TK, TN>(ks * TK, 0);
        auto bl = tVl.template slice<TK, TN>(ks * TK, 0);
        auto ah_ = tPh.template slice<TK, TM>(ks * TK, row0 * 0);
        auto al_ = tPl.template slice<TK, TM>(ks * TK, row0 * 0);
        op.run(ah_, bh, acc);
        if (VIT_PV_TERMS >= 3) op.run(al_, bh, acc);
        op.run(ah_, bl, acc);
    }
    for (uint16_t i = 0; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const int c = int(idx[0]), r = row0 + int(idx[1]);
        if (c >= VIT_HD || q0 + r >= S) continue;
        const float v = acc[i] * inv[hh * QB + r];
        const half h = half(v);
        const ulong o = (ulong)(q0 + r) * VIT_D + hh * VIT_HD + c;
        ah[o] = h;
        al[o] = half(v - float(h));
    }
}
template [[host_name("vit_pv_64_80")]] kernel decltype(vit_pv<64, 80, 4>) vit_pv<64, 80, 4>;

// debug: copy n floats.  grid ceil(n / 256), 256 threads
kernel void vit_copy(device const float* s [[buffer(0)]], device float* d [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (int(i) < n) d[i] = s[i];
}
