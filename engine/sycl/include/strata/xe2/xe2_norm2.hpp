// SPDX-License-Identifier: MIT
// xe2_norm2.hpp - what happens to the residual stream between two layers, in one launch: x += delta, RMS norm, times the norm's weights, quantization to int8 activations.
//   s = x + delta (written back to x);  v = s * weight / sqrt(mean(s^2) + eps);  v -> int8 blocks with their scales
// As separate launches these are three trips through VRAM or L2 and three launch overheads before every matrix product.  Here a value is loaded once and stays in registers.
//
// One work-group per token, one thread per 256 values; the threads exchange one number (their sum of squares) through local memory.
// Output: the activation layout of xe2_gemm2.hpp (Layout2::Batch), or the one of the first-generation decode kernels in xe2_core.hpp (Layout2::Token).
#pragma once
#include "xe2_gemm2.hpp"

namespace strata::xe2 {

enum class Layout2 : int { Batch, Token };
struct Norm2Args {
    float* x;                          // [M][K], the residual stream: read, and written if delta is given
    const float* delta;                // [M][K], what the last layer adds; may be null
    const float* weight;               // [K], the norm's weights; may be null
    uint8_t* act;                      // act2_bytes(M, K) or M * act_tok_stride(K)
    int M, K;                          // K a multiple of 32, at most 64 * 256
    float eps;
};
constexpr int norm2_width(int K) { return (K + 255) / 256; }           // threads per work-group; one group per token
constexpr int norm2_slm(int K) { return norm2_width(K) * 16; }

/// store the first n of 256 values
XE2_FN void store_values_cut(float* x, es::simd<float, 256>& v, int n) {
    if (n >= 256) { urange<4>([&](auto i) XE2_LAMBDA { st<float, 64>(reinterpret_cast<uint8_t*>(x + 64 * i), es::simd<float, 64>(v.template select<64, 1>(64 * i))); }); return; }
    urange<8>([&](auto i) XE2_LAMBDA { if (32 * i < n) st<float, 32>(reinterpret_cast<uint8_t*>(x + 32 * i), es::simd<float, 32>(v.template select<32, 1>(32 * i))); });
}
template <Act T, Layout2 Out> XE2_FN void norm2_thread(const Norm2Args& a, int m, int b, const Slm& slm) {
    const int nb = norm2_width(a.K), n = a.K - b * 256;
    float* x = a.x + (size_t) m * a.K + b * 256;
    es::simd<float, 256> v = load_values_cut(x, n);
    if (a.delta) { v += load_values_cut(a.delta + (size_t) m * a.K + b * 256, n); store_values_cut(x, v, n); }
    es::simd<float, 16> sq(0.0f);                                        // 16 partial sums, added up in pairs: less rounding than one long chain
    urange<16>([&](auto i) XE2_LAMBDA { es::simd<float, 16> r = v.template select<16, 1>(16 * i); sq = mul_add<16>(r, r, sq); });
    slm.template store<float, 4>((uint32_t) (b * 16), es::simd<float, 4>(es::simd<float, 4>(sq.template select<4, 1>(0)) + es::simd<float, 4>(sq.template select<4, 1>(4)) + es::simd<float, 4>(sq.template select<4, 1>(8)) + es::simd<float, 4>(sq.template select<4, 1>(12))));
    es::barrier();
    es::simd<float, 4> all(0.0f);
    for (int i = 0; i < nb; ++i) all += slm.template load<float, 4>((uint32_t) (i * 16));
    const float mean = ((float) all[0] + (float) all[1] + ((float) all[2] + (float) all[3])) * (1.0f / (float) a.K);
    es::simd<float, 1> r(mean + a.eps); r = es::inv(es::simd<float, 1>(es::sqrt(r)));
    v = v * (float) r[0];
    if (a.weight) v = v * load_values_cut(a.weight + b * 256, n);
    es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
    quantize256<T>(v, q, d, rec);
    if constexpr (Out == Layout2::Token) {
        uint8_t* out = a.act + (size_t) m * act_tok_stride(T, a.K);
        st<uint32_t, 64>(out + b * 256, es::simd<uint32_t, 64>(q.template bit_cast_view<uint32_t>()));
        if constexpr (T != Act::Q8_K) st<float, 8>(out + nb * 256 + b * 32, d); else st<uint32_t, 8>(out + nb * 256 + b * 32, rec);
    } else {
        uint8_t* out = a.act + (size_t) (m / kTokGroup) * act2_stride(T, a.K) + (size_t) b * act2_block(T); const int k = m % kTokGroup;
        urange<8>([&](auto s) XE2_LAMBDA { st<uint32_t, 8>(out + s * 1024 + k * 32, es::simd<uint32_t, 8>(q.template bit_cast_view<uint32_t>().template select<8, 1>(8 * s))); });
        if constexpr (T != Act::Q8_K) urange<8>([&](auto s) XE2_LAMBDA { st<float, 1>(out + 8192 + s * 128 + k * 4, es::simd<float, 1>(d.template select<1, 1>(s))); });
        else {
            es::simd<uint32_t, 8> h = half_sums(rec);
            st<uint32_t, 8>(out + 8192 + k * 32, h); st<float, 1>(out + 9216 + k * 4, es::simd<float, 1>(d.template select<1, 1>(0)));
        }
    }
}

}  // namespace strata::xe2