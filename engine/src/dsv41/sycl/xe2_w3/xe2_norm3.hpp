// SPDX-License-Identifier: MIT
// xe2_norm3.hpp - everything between two layers in one launch: residual update, RMS norm, int8 quantization.  For plain residuals and for hyper-connections.
//
//   one stream     x += sum_j scale[j] * add[j];                                          s = x
//   S streams      r = sum_j scale[j] * add[j];  x_i' = sum_t mix[i][t] * x_t + gain[i] * r;  s = sum_i read[i] * x_i'
//   both           v = s * weight / sqrt(mean(s^2) + eps);   v -> int8 blocks with their scales, and if wanted v itself as floats
//
// A value is loaded once and stays in registers until its int8 form is written: one trip through memory where separate launches need three to seven.
// One work-group per token, one thread per 256 values.  The threads exchange one number, their sum of squares, through local memory.
//
// Output (Out3): the batch layout of xe2_gemm2.hpp, the token layout of the first-generation decode kernels, or plain blocks for kernels that take those:
//   Q8_1  36 bytes per 32 values: fp16 d, fp16 d * sum(q), int8 q[32]        Q8_0  34 bytes: fp16 d, int8 q[32]        Q8_K  292 bytes per 256: float d, int8 q[256], int16 sums of 16
#pragma once
#include "xe2_fp16.hpp"
#include "xe2_norm2.hpp"

namespace strata::xe2 {

enum class Out3 : int { Batch, Token, Q8_0, Q8_1, Q8_K };
struct Norm3Args {
    float* x;                          // the residual: value i of stream s of token m is x[((size_t) m * tok_step + s * stream_step) * K + i].  Updated in place
    const float* add[4];               // [M][K] each: what the last layers add.  Null entries are skipped
    float scale[4];                    // factor of each of them, 1 for a plain sum
    const float* coef;                 // several streams: mix[S][S], gain[S], read[S].  The same for all tokens, or one set per token
    const float* weight;               // [K], the norm's weights; may be null
    float* v;                          // [M][K], the normalized values as floats for whoever wants them; may be null
    uint8_t* act;                      // out3_bytes(out, T, M, K)
    int M, K;                          // K a multiple of 32 (Q8_0 blocks: 64, Q8_K: 256), at most 64 * 256
    int streams;                       // 1, 2 or 4
    int tok_step, stream_step;         // in units of K: {streams, 1} for x[M][S][K], {1, M} for x[S][M][K]
    int coef_step;                     // floats from one token's coefficients to the next one's; 0: one set for all
    float eps;
};
constexpr int coef3_count(int streams) { return streams * streams + 2 * streams; }
constexpr size_t out3_row(Out3 o, int K) { return o == Out3::Q8_0 ? (size_t) K / 32 * 34 : o == Out3::Q8_1 ? (size_t) K / 32 * 36 : (size_t) K / 256 * 292; }      // plain blocks, bytes per token
constexpr size_t out3_bytes(Out3 o, Act t, int M, int K) { return o == Out3::Batch ? act2_bytes(t, M, K) : o == Out3::Token ? act_tok_stride(t, K) * M : out3_row(o, K) * M; }
constexpr int out3_multiple(Out3 o, Act t) { return t == Act::Q8_K ? 256 : o == Out3::Q8_0 ? 64 : 32; }                         // what K has to be a multiple of

/// 256 values -> plain blocks, `n` of them
template <Out3 O> XE2_FN void put_blocks(uint8_t* out, es::simd<float, 256>& v, int n) {
    if constexpr (O == Out3::Q8_K) {
        es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec, sums;
        quantize256<Act::Q8_K>(v, q, d, rec);
        urange<16>([&](auto i) XE2_LAMBDA { sums.template bit_cast_view<int16_t>().template select<1, 1>(i) = (int16_t) sum_of<16>(es::simd<int, 16>(q.template select<16, 1>(16 * i))); });
        st<float, 1>(out, es::simd<float, 1>(d.template select<1, 1>(0))); st<uint32_t, 64>(out + 4, es::simd<uint32_t, 64>(q.template bit_cast_view<uint32_t>())); st<uint32_t, 8>(out + 260, sums);
    } else {
        constexpr int B = O == Out3::Q8_1 ? 18 : 17;                     // 16-bit words of a block
        es::simd<uint32_t, B * 4> blk; es::simd<float, 256> av = es::abs(v); es::simd<float, 16> ds(0.0f);                      // d of 8 blocks, then d * sum(q)
        urange<8>([&](auto s) XE2_LAMBDA {
            const float top = es::hmax<float>(es::simd<float, 32>(av.template select<32, 1>(32 * s)));
            es::simd<float, 1> d(0.0f), id(0.0f);
            if (top > 1e-30f) { d = es::simd<float, 1>(top) * (1.0f / 127.0f); id = es::inv(d); }
            es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(es::simd<float, 32>(v.template select<32, 1>(32 * s)) * (float) id[0]));
            blk.template bit_cast_view<int8_t>().template select<32, 1>((B * s + B - 16) * 2) = q;
            ds.template select<1, 1>(s) = d;
            if constexpr (O == Out3::Q8_1) ds.template select<1, 1>(8 + s) = d * (float) sum_of<32>(q);
        });
        es::simd<uint32_t, 16> h = fp16_bits<16>(ds);
        blk.template bit_cast_view<uint16_t>().template select<8, B>(0) = es::simd<uint32_t, 8>(h.template select<8, 1>(0));
        if constexpr (O == Out3::Q8_1) blk.template bit_cast_view<uint16_t>().template select<8, B>(1) = es::simd<uint32_t, 8>(h.template select<8, 1>(8));
        constexpr int PAIR = B, ALL = 4 * B;                             // two blocks are B dwords
        if (n >= 256) { st<uint32_t, 64>(out, es::simd<uint32_t, 64>(blk.template select<64, 1>(0))); st<uint32_t, ALL - 64>(out + 256, es::simd<uint32_t, ALL - 64>(blk.template select<ALL - 64, 1>(64))); }
        else urange<4>([&](auto p) XE2_LAMBDA {
            if (64 * p + 32 < n) { st<uint32_t, 16>(out + p * PAIR * 4, es::simd<uint32_t, 16>(blk.template select<16, 1>(PAIR * p))); st<uint32_t, PAIR - 16>(out + p * PAIR * 4 + 64, es::simd<uint32_t, PAIR - 16>(blk.template select<PAIR - 16, 1>(PAIR * p + 16))); }
            else if constexpr (O == Out3::Q8_1) { if (64 * p < n) { st<uint32_t, 8>(out + p * PAIR * 4, es::simd<uint32_t, 8>(blk.template select<8, 1>(PAIR * p))); st<uint32_t, 1>(out + p * PAIR * 4 + 32, es::simd<uint32_t, 1>(blk.template select<1, 1>(PAIR * p + 8))); } }
        });
    }
}
template <Act T, Out3 O> XE2_FN void out3_put(uint8_t* act, int m, int b, int K, es::simd<float, 256>& v) {
    const int nb = norm2_width(K), n = K - b * 256;
    if constexpr (O == Out3::Batch || O == Out3::Token) {
        es::simd<int8_t, 256> q; es::simd<float, 8> d; es::simd<uint32_t, 8> rec;
        quantize256<T>(v, q, d, rec);
        if constexpr (O == Out3::Token) {
            uint8_t* out = act + (size_t) m * act_tok_stride(T, K);
            st<uint32_t, 64>(out + b * 256, es::simd<uint32_t, 64>(q.template bit_cast_view<uint32_t>()));
            if constexpr (T != Act::Q8_K) st<float, 8>(out + nb * 256 + b * 32, d); else st<uint32_t, 8>(out + nb * 256 + b * 32, rec);
        } else {
            uint8_t* out = act + (size_t) (m / kTokGroup) * act2_stride(T, K) + (size_t) b * act2_block(T); const int k = m % kTokGroup;
            urange<8>([&](auto s) XE2_LAMBDA { st<uint32_t, 8>(out + s * 1024 + k * 32, es::simd<uint32_t, 8>(q.template bit_cast_view<uint32_t>().template select<8, 1>(8 * s))); });
            if constexpr (T != Act::Q8_K) urange<8>([&](auto s) XE2_LAMBDA { st<float, 1>(out + 8192 + s * 128 + k * 4, es::simd<float, 1>(d.template select<1, 1>(s))); });
            else { es::simd<uint32_t, 8> h = half_sums(rec); st<uint32_t, 8>(out + 8192 + k * 32, h); st<float, 1>(out + 9216 + k * 4, es::simd<float, 1>(d.template select<1, 1>(0))); }
        }
    } else put_blocks<O>(act + (size_t) m * out3_row(O, K) + (size_t) b * (O == Out3::Q8_K ? 292 : O == Out3::Q8_1 ? 288 : 272), v, n);
}

/// y += x * f, one rounding per value
template <int N> XE2_FN void add_times(es::simd<float, N>& y, es::simd<float, N>& x, float f) {
    urange<N / 16>([&](auto i) XE2_LAMBDA { y.template select<16, 1>(16 * i) = mul_add<16>(es::simd<float, 16>(x.template select<16, 1>(16 * i)), es::simd<float, 16>(f), es::simd<float, 16>(y.template select<16, 1>(16 * i))); });
}
/// 64 values, or 32 and zeros after them
XE2_FN es::simd<float, 64> load64_cut(const float* x, int n) {
    es::simd<float, 64> v(0.0f);
    if (n >= 64) v = ld_cached<float, 64>(reinterpret_cast<const uint8_t*>(x)); else v.template select<32, 1>(0) = ld_cached<float, 32>(reinterpret_cast<const uint8_t*>(x));
    return v;
}
XE2_FN void store64_cut(float* x, es::simd<float, 64> v, int n) {
    if (n >= 64) st<float, 64>(reinterpret_cast<uint8_t*>(x), v); else st<float, 32>(reinterpret_cast<uint8_t*>(x), es::simd<float, 32>(v.template select<32, 1>(0)));
}
/// one stream: x += the terms.  v: the new values
XE2_FN void update_one(const Norm3Args& a, int m, int b, int n, es::simd<float, 256>& v) {
    float* x = a.x + (size_t) m * a.tok_step * a.K + b * 256; bool changed = false;
    v = load_values_cut(x, n);
    urange<4>([&](auto j) XE2_LAMBDA { if (a.add[j]) { es::simd<float, 256> t = load_values_cut(a.add[j] + (size_t) m * a.K + b * 256, n); add_times<256>(v, t, a.scale[j]); changed = true; } });
    if (changed) store_values_cut(x, v, n);
}
/// several streams: mixed with each other and with the terms, 64 values at a time.  v: what the next layer reads
template <int S> XE2_FN void update_mixed(const Norm3Args& a, int m, int b, int n, es::simd<float, 256>& v) {
    constexpr int NC = S == 4 ? 32 : 8;                                  // coef3_count(S), in whole registers or half of one
    float* x = a.x + (size_t) m * a.tok_step * a.K + b * 256; const size_t next = (size_t) a.stream_step * a.K;
    urange<S>([&](auto s) XE2_LAMBDA { urange<4>([&](auto c) XE2_LAMBDA { if (c > 0 && 64 * c < n) pf<Prefetch::L1, 64>(reinterpret_cast<const uint8_t*>(x + s * next + 64 * c)); }); });       // the rest is on its way while the first piece is used
    urange<4>([&](auto j) XE2_LAMBDA { if (a.add[j]) urange<4>([&](auto c) XE2_LAMBDA { if (c > 0 && 64 * c < n) pf<Prefetch::L1, 64>(reinterpret_cast<const uint8_t*>(a.add[j] + (size_t) m * a.K + b * 256 + 64 * c)); }); });
    es::simd<float, NC> k; { const uint8_t* p = reinterpret_cast<const uint8_t*>(a.coef + (size_t) m * a.coef_step); if constexpr (S == 4) { k.template select<16, 1>(0) = ld_cached<float, 16>(p); k.template select<8, 1>(16) = ld_cached<float, 8>(p + 64); } else k = ld_cached<float, 8>(p); }
    v = 0.0f;
    urange<4>([&](auto c) XE2_LAMBDA {
        const int left = n - 64 * c;
        if (left > 0) {
            es::simd<float, 64 * S> in; es::simd<float, 64> r(0.0f), sum(0.0f);
            urange<S>([&](auto s) XE2_LAMBDA { in.template select<64, 1>(64 * s) = load64_cut(x + s * next + 64 * c, left); });
            urange<4>([&](auto j) XE2_LAMBDA { if (a.add[j]) { es::simd<float, 64> t = load64_cut(a.add[j] + (size_t) m * a.K + b * 256 + 64 * c, left); add_times<64>(r, t, a.scale[j]); } });
            urange<S>([&](auto i) XE2_LAMBDA {
                es::simd<float, 64> y = r * (float) k[S * S + i];
                urange<S>([&](auto t) XE2_LAMBDA { es::simd<float, 64> z = in.template select<64, 1>(64 * t); add_times<64>(y, z, k[S * i + t]); });
                store64_cut(x + i * next + 64 * c, y, left);
                add_times<64>(sum, y, k[S * S + S + i]);
            });
            v.template select<64, 1>(64 * c) = sum;
        }
    });
}
template <Act T, Out3 O, int S> XE2_FN void norm3_thread(const Norm3Args& a, int m, int b, const Slm& slm) {
    const int nb = norm2_width(a.K), n = a.K - b * 256;
    es::simd<float, 256> v;
    if constexpr (S == 1) update_one(a, m, b, n, v); else update_mixed<S>(a, m, b, n, v);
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
    if (a.v) store_values_cut(a.v + (size_t) m * a.K + b * 256, v, n);
    out3_put<T, O>(a.act, m, b, a.K, v);
}

}  // namespace strata::xe2
