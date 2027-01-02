// b70_xmx_esimd.dp.cpp - Pure-ESIMD 0.000000-ULP INT8 XMX (`dpas<8, 8, int32_t>`) kernels for Intel Arc Pro B70 (Xe2 BMG-G31):
//   1. Q8_0 dense/shared/HC MMVQ (bit-exact to Wide32Q8 LPB=2 + XOR 16,8,4,2,1 tree)
//   2. Q6_K LM head MMVQ - both raw GGUF & planar (bit-exact to native_mmvq_q6k_wide/planar_kernel)
//   3. Grouped MoE Gate/Up & Down for IQ4_XS (23), Q4_K (12), Q3_K (11), Q2_K (10) (bit-exact to KqSplit<TY> + lanes_sum<LN>)
//
// Isolated in a pure-ESIMD translation unit (matching esimd_moe.dp.cpp) for clean Xe2 AOT SPIR-V splitting and fast builds.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define B70_W2_GRF_PROP 1
#else
#define B70_W2_GRF_PROP 0
#endif
#include "strata/sycl_queue.hpp"

#include <cstdint>
#include <cstdlib>
#ifdef STRATA_Q4_LITE
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#endif
#include <utility>

namespace strata::kernels {
namespace {

namespace es = sycl::ext::intel::esimd;
#ifdef STRATA_Q4_LITE
#define GGML_TABLE_BEGIN(type, name, size) static const type name[size] = {
#define GGML_TABLE_END() };
#include "../../prefill/iq_tables.inc"
#include "../../prefill/iq2xxs_grid.inc"
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
#include "../iq2xs_host_tables_gen.inc"
#endif

struct Q81BlockRaw {
    uint16_t ds[2];
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36);

template <int L>
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, L> iq4_lut(es::simd<uint32_t, L> q) {
    constexpr uint32_t table[] = {
        0x81818181u, 0x98989898u, 0xadadadadu, 0xbfbfbfbfu,
        0xcfcfcfcfu, 0xddddddddu, 0xeaeaeaeau, 0xf6f6f6f6u,
        0x01010101u, 0x0d0d0d0du, 0x19191919u, 0x26262626u,
        0x35353535u, 0x45454545u, 0x59595959u, 0x71717171u};
    constexpr auto sel = (es::bfn_t::x & ~es::bfn_t::z) | (es::bfn_t::y & es::bfn_t::z);
    es::simd<uint32_t, L> mask[4], a[8], b[4], c[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<uint32_t, L> bit = (q >> i) & 0x01010101u;
        mask[i] = (bit << 8) - bit;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = es::bfn<sel>(es::simd<uint32_t, L>(table[2 * i]), es::simd<uint32_t, L>(table[2 * i + 1]), mask[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = es::bfn<sel>(a[2 * i], a[2 * i + 1], mask[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) c[i] = es::bfn<sel>(b[2 * i], b[2 * i + 1], mask[2]);
    return es::bfn<sel>(c[0], c[1], mask[3]);
}

#define B70_SUM_I8_WORD(W) \
    ((int32_t)(int8_t)((W) & 0xff) + (int32_t)(int8_t)(((W) >> 8) & 0xff) + \
     (int32_t)(int8_t)(((W) >> 16) & 0xff) + (int32_t)(int8_t)(((W) >> 24) & 0xff))

// Combine hi16(LO) and lo16(HI) via Xe2 BFN so LLVM never synthesizes spirv.llvm_fshl_v16i32 (which breaks IGC VLD).
#define B70_COMBINE_HI_LO_16(LO, HI) \
    es::bfn<(es::bfn_t::x | es::bfn_t::y)>(es::simd<uint32_t, 16>((LO) >> 16), es::simd<uint32_t, 16>((HI) << 16), (LO))

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> q3_sc_byte(const es::simd<uint32_t, 16> sc_w[3], int idx) {
    return (sc_w[idx >> 2] >> ((idx & 3) * 8)) & 0xffu;
}

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int32_t, 16> q3_scale(const es::simd<uint32_t, 16> sc_w[3], int is) {
    es::simd<uint32_t, 16> us;
    if (is < 4) us = (q3_sc_byte(sc_w, is) & 0xfu) | (((q3_sc_byte(sc_w, is + 8) >> 0) & 3u) << 4);
    else if (is < 8) us = (q3_sc_byte(sc_w, is) & 0xfu) | (((q3_sc_byte(sc_w, is + 4) >> 2) & 3u) << 4);
    else if (is < 12) us = (q3_sc_byte(sc_w, is - 8) >> 4) | (((q3_sc_byte(sc_w, is) >> 4) & 3u) << 4);
    else us = (q3_sc_byte(sc_w, is - 8) >> 4) | (((q3_sc_byte(sc_w, is - 4) >> 6) & 3u) << 4);
    return es::simd<int32_t, 16>(us) - 32;
}

#define B70_REDUCE_AND_STORE_8(LN_VAL, SID, N_ENT, E_BASE, ENT_DST, DST_BASE, R_BASE, N_OUT_STRIDE, IS_DOWN_VAL, VALID_MASK, ACC) \
    do { \
        for (int _j = 0; _j < 8; ++_j) \
            es::slm_block_store<float, 16>(((SID) * 8 + _j) * 64, (ACC)[_j]); \
        es::barrier(); \
        if ((SID) < (N_ENT)) { \
            es::simd<float, 16> _p[(LN_VAL)]; \
            for (int _v = 0; _v < (LN_VAL); ++_v) _p[_v] = es::slm_block_load<float, 16>((_v * 8 + (SID)) * 64); \
            for (int _off = (LN_VAL) / 2; _off > 0; _off >>= 1) { \
                for (int _v = 0; _v < _off; ++_v) _p[_v] += _p[_v + _off]; \
            } \
            const size_t _row_idx = (IS_DOWN_VAL) ? (size_t) (ENT_DST)[(E_BASE) + (SID)] : (size_t) ((E_BASE) + (SID)); \
            float* _yt = (DST_BASE) + _row_idx * (size_t) (N_OUT_STRIDE); \
            es::simd<uint32_t, 16> _offs(uint32_t(R_BASE) * 4u, 4u); \
            es::scatter<float, 16>(_yt, _offs, _p[0], (VALID_MASK) != 0u); \
        } \
        es::barrier(); \
    } while (0)

// =========================================================================
// 1. Q8_0 Dense / Shared / HC MMVQ (Wide32Q8 LPB=2)
// =========================================================================
template <int NT> class B70Q8XmxKernel;
template <int NT>
void launch_q8_xmx(const uint8_t* weights, const Q81BlockRaw* acts, float* y,
                   int KB, int N, int ncols, sycl::queue* q) {
#pragma clang fp contract(off)
    // Fully unrolled NT=8/16 keeps acc[2][NT] 100% in Xe2 GRFs (zero scratch spill, 7.3x faster).
    static_assert(NT == 8 || NT == 16);
    constexpr int WG = 16;
    const uint32_t RB = uint32_t(KB) * 34u;
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((N + 15) / 16);
    q->parallel_for<B70Q8XmxKernel<NT>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<32 * NT * 16 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_tile = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int base = (int) it.get_group(1) * 16;
            const int sid = (int) it.get_local_id(1);
            const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(weights);
            es::simd<uint32_t, 16> row(base, 1);
            auto valid = row < uint32_t(N);
            es::simd<uint32_t, 16> safe_row = row;
            safe_row.merge(uint32_t(N - 1), !valid);
            es::simd<uint32_t, 16> row_off = safe_row * RB;
            es::simd<float, 16> acc[2][NT];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e) acc[half][e] = 0.f;
            }
            const bool odd_lane = (sid & 1) != 0;
            for (int kb = sid; kb < KB; kb += 16) {
                const uint32_t blk_off = uint32_t(kb) * 34u;
                es::simd<float, 16> d;
                es::simd<uint32_t, 128> bw;
                if (!odd_lane) {
                    es::simd<uint32_t, 16> wv[9];
#pragma unroll
                    for (int k = 0; k < 9; ++k)
                        wv[k] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(k * 4)));
                    es::simd<uint16_t, 16> dh = wv[0] & 0xffffu;
                    d = dh.template bit_cast_view<sycl::half>().read();
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        bw.template select<16, 1>(k * 16) = B70_COMBINE_HI_LO_16(wv[k], wv[k + 1]);
                } else {
                    auto dw0 = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off - 2u));
                    es::simd<uint16_t, 16> dh = dw0 >> 16;
                    d = dh.template bit_cast_view<sycl::half>().read();
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        bw.template select<16, 1>(k * 16) =
                            es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 2u + uint32_t(k * 4)));
                }
                es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();
#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    es::simd<int32_t, 64> aw = 0;
                    es::simd<float, 4> act_scale = 0.f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_tile) {
                            const uint8_t* raw = reinterpret_cast<const uint8_t*>(acts + (size_t) (t0 + e0 + e) * KB + kb);
                            es::simd<uint32_t, 8> offsets(4, 4);
                            auto u = es::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), offsets);
                            aw.template select<4, 1>(e * 16) = u.template select<4, 1>(0);
                            aw.template select<4, 1>(e * 16 + 12) = u.template select<4, 1>(4);
                            es::simd<uint16_t, 1> dsbits = reinterpret_cast<const uint16_t*>(raw)[0];
                            es::simd<float, 1> dsval = dsbits.template bit_cast_view<sycl::half>().read();
                            act_scale[e] = dsval[0];
                        }
                    }
                    es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                    es::simd<int32_t, 128> zero = 0;
                    auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float ds = act_scale[e];
                        const es::simd<float, 16> factor = d * ds;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            es::simd<int32_t, 16> ci = dots.template select<16, 1>(e * 32 + half * 16);
                            es::simd<float, 16> dot = ci;
                            // Mask the product before accumulating. Masking the sum lets
                            // the ESIMD backend fuse the multiply and add, while the
                            // single-row Wide32Q8 path rounds the product first.
                            es::simd<float, 16> term = factor * dot;
                            term.merge(0.f, !valid);
                            acc[half][e0 + e] += term;
                        }
                    }
                }
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int e = 0; e < NT; ++e)
                    es::slm_block_store<float, 16>(((sid * 2 + half) * NT + e) * 64, acc[half][e]);
            }
            es::barrier();
            if (sid < T_tile) {
                es::simd<float, 16> p[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    p[v] = es::slm_block_load<float, 16>((v * NT + sid) * 64) +
                           es::slm_block_load<float, 16>(((v + 16) * NT + sid) * 64);
#pragma unroll
                for (int off = 8; off; off >>= 1) {
#pragma unroll
                    for (int v = 0; v < off; ++v) p[v] += p[v + off];
                }
                float* yt = y + (size_t) (t0 + sid) * (size_t) N;
                es::scatter<float, 16>(yt, row * 4u, p[0], valid);
            }
        });
}

// =========================================================================
// 2. Q6_K LM Head MMVQ (raw GGUF + planar, fully unrolled NT=16, 0-ULP)
// =========================================================================
template <int NT> class B70Q6KXmxKernel;
template <int NT>
void launch_q6k_raw_xmx(const uint8_t* weights, const Q81BlockRaw* acts, float* y,
                        int blocks_per_row, int N, int ncols, sycl::queue* q) {
#pragma clang fp contract(off)
    static_assert(NT == 8 || NT == 16);
    constexpr int WG = 32;
    const uint32_t RB = uint32_t(blocks_per_row) * 210u;
    const int x_stride = blocks_per_row * 8;
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((N + 15) / 16);
    q->parallel_for<B70Q6KXmxKernel<NT>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<32 * NT * 16 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_tile = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int base = (int) it.get_group(1) * 16;
            const int lane = (int) it.get_local_id(1);
            const int g = lane & 7;
            const int sub = lane >> 3;
            const int vh_shift = 2 * ((g & 3) >> 1);
            const int qh4_idx = 2 * (g >> 2) + (g & 1);
            const int scale_offset = 8 * (g >> 2) + (g & 3);
            const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
            const int u_int4 = g & 1;
            const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(weights);
            es::simd<uint32_t, 16> row(base, 1);
            auto valid = row < uint32_t(N);
            es::simd<uint32_t, 16> safe_row = row;
            safe_row.merge(uint32_t(N - 1), !valid);
            es::simd<uint32_t, 16> row_off = safe_row * RB;
            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int e = 0; e < NT; ++e) acc[e] = 0.f;
            const bool odd_blk = (sub & 1) != 0;
            for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
                const uint32_t blk_off = uint32_t(kbx) * 210u;
                const int kby = kbx * 8;
                es::simd<uint32_t, 16> vl[4], vh[4];
                if (!odd_blk) {
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        vl[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(16 * g + 4 * p)));
                        vh[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(128 + 16 * qh4_idx + 4 * p)));
                    }
                } else {
                    es::simd<uint32_t, 16> wl[5], wh[5];
#pragma unroll
                    for (int p = 0; p < 5; ++p) {
                        wl[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(16 * g + 4 * p) - 2u));
                        wh[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(128 + 16 * qh4_idx + 4 * p) - 2u));
                    }
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        vl[p] = B70_COMBINE_HI_LO_16(wl[p], wl[p + 1]);
                        vh[p] = B70_COMBINE_HI_LO_16(wh[p], wh[p + 1]);
                    }
                }
                es::simd<uint16_t, 16> dh;
                if (!odd_blk) dh = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 208u)) & 0xffffu;
                else dh = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 206u)) >> 16;
                es::simd<float, 16> d = dh.template bit_cast_view<sycl::half>().read();
                const uint32_t sc0_b = blk_off + 192u + uint32_t(scale_offset);
                const uint32_t sc1_b = sc0_b + 4u;
                auto sw0 = es::gather<uint32_t, 16>(w_u32, row_off + (sc0_b & ~3u));
                auto sw1 = es::gather<uint32_t, 16>(w_u32, row_off + (sc1_b & ~3u));
                es::simd<uint32_t, 16> sb0 = (sw0 >> ((sc0_b & 3u) * 8u)) & 0xffu;
                es::simd<uint32_t, 16> sb1 = (sw1 >> ((sc1_b & 3u) * 8u)) & 0xffu;
                es::simd<int32_t, 16> sc0_i = es::simd<int32_t, 16>(sb0 ^ 0x80u) - 128;
                es::simd<int32_t, 16> sc1_i = es::simd<int32_t, 16>(sb1 ^ 0x80u) - 128;
                es::simd<float, 16> dsc0 = d * es::simd<float, 16>(sc0_i);
                es::simd<float, 16> dsc1 = d * es::simd<float, 16>(sc1_i);

                es::simd<uint32_t, 128> bw;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const es::simd<uint32_t, 16> vhs = vh[p] >> vh_shift;
                    es::simd<uint32_t, 16> r0 = (vl[p] & 0x0f0f0f0fu) | ((vhs << 4) & 0x30303030u);
                    es::simd<uint32_t, 16> r1 = ((vl[p] >> 4) & 0x0f0f0f0fu) | (((vhs >> 4) << 4) & 0x30303030u);
                    es::simd<int8_t, 64> b0 = r0.template bit_cast_view<int8_t>() - int8_t(32);
                    es::simd<int8_t, 64> b1 = r1.template bit_cast_view<int8_t>() - int8_t(32);
                    bw.template select<16, 1>(p * 16) = b0.template bit_cast_view<uint32_t>();
                    bw.template select<16, 1>((4 + p) * 16) = b1.template bit_cast_view<uint32_t>();
                }
                es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();
#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    es::simd<int32_t, 64> aw = 0;
                    float ds0[4] = {}, ds1[4] = {};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_tile) {
                            const Q81BlockRaw* xb = acts + (size_t) (t0 + e0 + e) * x_stride + kby + bq8_offset;
                            const uint8_t* raw0 = reinterpret_cast<const uint8_t*>(&xb[0]);
                            const uint8_t* raw1 = reinterpret_cast<const uint8_t*>(&xb[2]);
                            es::simd<uint32_t, 4> off4(uint32_t(4 + 16 * u_int4), 4);
                            aw.template select<4, 1>(e * 16) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw0), off4);
                            aw.template select<4, 1>(e * 16 + 12) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw1), off4);
                            es::simd<uint16_t, 1> d0b = reinterpret_cast<const uint16_t*>(raw0)[0];
                            es::simd<uint16_t, 1> d1b = reinterpret_cast<const uint16_t*>(raw1)[0];
                            es::simd<float, 1> d0f = d0b.template bit_cast_view<sycl::half>().read();
                            es::simd<float, 1> d1f = d1b.template bit_cast_view<sycl::half>().read();
                            ds0[e] = d0f[0];
                            ds1[e] = d1f[0];
                        }
                    }
                    es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                    es::simd<int32_t, 128> zero = 0;
                    auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const es::simd<float, 16> s0 = dots.template select<16, 1>(e * 32);
                        const es::simd<float, 16> s1 = dots.template select<16, 1>(e * 32 + 16);
                        const es::simd<float, 16> p0 = (dsc0 * ds0[e]) * s0;
                        const es::simd<float, 16> p1 = (dsc1 * ds1[e]) * s1;
                        es::simd<float, 16> term = p0 + p1;
                        term.merge(0.f, !valid);
                        const es::simd<float, 16> next = acc[e0 + e] + term;
                        acc[e0 + e].merge(next, valid);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < NT; ++e)
                es::slm_block_store<float, 16>((lane * NT + e) * 64, acc[e]);
            es::barrier();
            if (lane < T_tile) {
                es::simd<float, 16> p[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    p[v] = es::slm_block_load<float, 16>((v * NT + lane) * 64) +
                           es::slm_block_load<float, 16>(((v + 16) * NT + lane) * 64);
#pragma unroll
                for (int off = 8; off; off >>= 1) {
#pragma unroll
                    for (int v = 0; v < off; ++v) p[v] += p[v + off];
                }
                float* yt = y + (size_t) (t0 + lane) * (size_t) N;
                es::scatter<float, 16>(yt, row * 4u, p[0], valid);
            }
        });
}

template <int NT> class B70Q6KPlanarXmxKernel;
template <int NT>
void launch_q6k_planar_xmx(const uint8_t* qlp, const uint8_t* qhp, const uint8_t* scp, const void* dp,
                           int n_in, int N, const Q81BlockRaw* acts, float* y, int ncols, sycl::queue* q) {
#pragma clang fp contract(off)
    static_assert(NT == 8 || NT == 16);
    constexpr int WG = 32;
    const int blocks_per_row = n_in / 256;
    const int x_stride = blocks_per_row * 8;
    const uint32_t* ql_u32 = reinterpret_cast<const uint32_t*>(qlp);
    const uint32_t* qh_u32 = reinterpret_cast<const uint32_t*>(qhp);
    const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(scp);
    const uint32_t* dp_u32 = reinterpret_cast<const uint32_t*>(dp);
    const size_t t_tiles = (size_t) ((ncols + NT - 1) / NT);
    const size_t n_tiles = (size_t) ((N + 15) / 16);
    q->parallel_for<B70Q6KPlanarXmxKernel<NT>>(
        sycl::nd_range<2>({t_tiles, n_tiles * WG}, {1, WG}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<32 * NT * 16 * 4>();
            const int t0 = (int) it.get_group(0) * NT;
            const int T_tile = (t0 + NT <= ncols) ? NT : (ncols - t0);
            const int base = (int) it.get_group(1) * 16;
            const int lane = (int) it.get_local_id(1);
            const int g = lane & 7;
            const int sub = lane >> 3;
            const int vh_shift = 2 * ((g & 3) >> 1);
            const int qh4_idx = 2 * (g >> 2) + (g & 1);
            const int bq8_offset = 4 * (g >> 2) + ((g & 3) >> 1);
            const int u_int4 = g & 1;
            es::simd<uint32_t, 16> row(base, 1);
            auto valid = row < uint32_t(N);
            es::simd<uint32_t, 16> safe_row = row;
            safe_row.merge(uint32_t(N - 1), !valid);
            es::simd<uint32_t, 16> row_bi = safe_row * uint32_t(blocks_per_row);
            es::simd<float, 16> acc[NT];
#pragma unroll
            for (int e = 0; e < NT; ++e) acc[e] = 0.f;
            for (int kbx = sub; kbx < blocks_per_row; kbx += 4) {
                const int kby = kbx * 8;
                es::simd<uint32_t, 16> bi = row_bi + uint32_t(kbx);
                es::simd<uint32_t, 16> ql_base = bi * 128u + uint32_t(16 * g);
                es::simd<uint32_t, 16> qh_base = bi * 64u + uint32_t(16 * qh4_idx);
                es::simd<uint32_t, 128> bw;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    auto vl = es::gather<uint32_t, 16>(ql_u32, ql_base + uint32_t(4 * p));
                    auto vh = es::gather<uint32_t, 16>(qh_u32, qh_base + uint32_t(4 * p)) >> vh_shift;
                    es::simd<uint32_t, 16> r0 = (vl & 0x0f0f0f0fu) | ((vh << 4) & 0x30303030u);
                    es::simd<uint32_t, 16> r1 = ((vl >> 4) & 0x0f0f0f0fu) | (((vh >> 4) << 4) & 0x30303030u);
                    es::simd<int8_t, 64> b0 = r0.template bit_cast_view<int8_t>() - int8_t(32);
                    es::simd<int8_t, 64> b1 = r1.template bit_cast_view<int8_t>() - int8_t(32);
                    bw.template select<16, 1>(p * 16) = b0.template bit_cast_view<uint32_t>();
                    bw.template select<16, 1>((4 + p) * 16) = b1.template bit_cast_view<uint32_t>();
                }
                es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();
                es::simd<uint32_t, 16> d_boff = bi * 2u;
                auto dw = es::gather<uint32_t, 16>(dp_u32, d_boff & ~3u);
                es::simd<uint16_t, 16> dh = (dw >> ((d_boff & 2u) * 8u)) & 0xffffu;
                es::simd<float, 16> d = dh.template bit_cast_view<sycl::half>().read();
                const uint32_t sc_g_off = uint32_t(2 * g);
                auto sw = es::gather<uint32_t, 16>(sc_u32, bi * 16u + (sc_g_off & ~3u));
                es::simd<uint32_t, 16> s2 = (sw >> ((sc_g_off & 2u) * 8u)) & 0xffffu;
                es::simd<int32_t, 16> sc0_i = es::simd<int32_t, 16>((s2 & 0xffu) ^ 0x80u) - 128;
                es::simd<int32_t, 16> sc1_i = es::simd<int32_t, 16>(((s2 >> 8) & 0xffu) ^ 0x80u) - 128;
                es::simd<float, 16> dsc0 = d * es::simd<float, 16>(sc0_i);
                es::simd<float, 16> dsc1 = d * es::simd<float, 16>(sc1_i);

#pragma unroll
                for (int e0 = 0; e0 < NT; e0 += 4) {
                    es::simd<int32_t, 64> aw = 0;
                    float ds0[4] = {}, ds1[4] = {};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        if (e0 + e < T_tile) {
                            const Q81BlockRaw* xb = acts + (size_t) (t0 + e0 + e) * x_stride + kby + bq8_offset;
                            const uint8_t* raw0 = reinterpret_cast<const uint8_t*>(&xb[0]);
                            const uint8_t* raw1 = reinterpret_cast<const uint8_t*>(&xb[2]);
                            es::simd<uint32_t, 4> off4(uint32_t(4 + 16 * u_int4), 4);
                            aw.template select<4, 1>(e * 16) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw0), off4);
                            aw.template select<4, 1>(e * 16 + 12) =
                                es::gather<int32_t, 4>(reinterpret_cast<const int32_t*>(raw1), off4);
                            es::simd<uint16_t, 1> d0b = reinterpret_cast<const uint16_t*>(raw0)[0];
                            es::simd<uint16_t, 1> d1b = reinterpret_cast<const uint16_t*>(raw1)[0];
                            es::simd<float, 1> d0f = d0b.template bit_cast_view<sycl::half>().read();
                            es::simd<float, 1> d1f = d1b.template bit_cast_view<sycl::half>().read();
                            ds0[e] = d0f[0];
                            ds1[e] = d1f[0];
                        }
                    }
                    es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                    es::simd<int32_t, 128> zero = 0;
                    auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const es::simd<float, 16> s0 = dots.template select<16, 1>(e * 32);
                        const es::simd<float, 16> s1 = dots.template select<16, 1>(e * 32 + 16);
                        const es::simd<float, 16> p0 = (dsc0 * ds0[e]) * s0;
                        const es::simd<float, 16> p1 = (dsc1 * ds1[e]) * s1;
                        es::simd<float, 16> term = p0 + p1;
                        term.merge(0.f, !valid);
                        const es::simd<float, 16> next = acc[e0 + e] + term;
                        acc[e0 + e].merge(next, valid);
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < NT; ++e)
                es::slm_block_store<float, 16>((lane * NT + e) * 64, acc[e]);
            es::barrier();
            if (lane < T_tile) {
                es::simd<float, 16> p[16];
#pragma unroll
                for (int v = 0; v < 16; ++v)
                    p[v] = es::slm_block_load<float, 16>((v * NT + lane) * 64) +
                           es::slm_block_load<float, 16>(((v + 16) * NT + lane) * 64);
#pragma unroll
                for (int off = 8; off; off >>= 1) {
#pragma unroll
                    for (int v = 0; v < off; ++v) p[v] += p[v + off];
                }
                float* yt = y + (size_t) (t0 + lane) * (size_t) N;
                es::scatter<float, 16>(yt, row * 4u, p[0], valid);
            }
        });
}

// =========================================================================
// 3. Grouped MoE Gate/Up & Down (IQ4_XS=23, Q4_K=12, Q3_K=11, Q2_K=10)
// =========================================================================
template <int LN, bool IS_DOWN> class B70MoeIQ4XS;
template <int LN, bool IS_DOWN>
void launch_moe_iq4xs(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_idx, const Q81BlockRaw* xq,
                      int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                      int64_t up_off, int64_t down_off, float* out0, float* out1) {
#pragma clang fp contract(off)
    const int n_in = IS_DOWN ? (int) n_ff : (int) n_embd;
    const int n_rows_total = IS_DOWN ? (int) n_embd : (int) (2 * n_ff);
    const int n_out_stride = IS_DOWN ? (int) n_embd : (int) n_ff;
    const int nb = n_in / 256, xb = n_in / 32;
    const uint32_t RB = IS_DOWN ? (uint32_t) d_row : (uint32_t) gu_row;
    const size_t n_tiles = (size_t) ((n_rows_total + 15) / 16);
    s->parallel_for<B70MoeIQ4XS<LN, IS_DOWN>>(
        sycl::nd_range<2>({(size_t) groups, n_tiles * LN}, {1, (size_t) LN}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<LN * 8 * 16 * 4>();
            const int ng = *n_groups;
            const int g0 = (int) it.get_group(0);
            if (g0 >= ng) return;
            const int sid = (int) it.get_local_id(1);
            const int base = (int) it.get_group(1) * 16;
            const bool is_up = !IS_DOWN && (base >= (int) n_ff);
            const int r_base = is_up ? (base - (int) n_ff) : base;
            const int n_lim = IS_DOWN ? (int) n_embd : (int) n_ff;
            es::simd<uint32_t, 16> rvec(uint32_t(r_base), 1u);
            es::simd<uint32_t, 16> valid_mask = 0u;
            valid_mask.merge(1u, rvec < uint32_t(n_lim));
            es::simd<uint32_t, 16> safe_r = rvec;
            safe_r.merge(uint32_t(n_lim - 1), rvec >= uint32_t(n_lim));
            es::simd<uint32_t, 16> row_off = safe_r * RB;
            float* dst_base = IS_DOWN ? out0 : (is_up ? out1 : out0);
            const size_t w_base_off = IS_DOWN ? (size_t) down_off : (is_up ? (size_t) up_off : 0);

            for (int g = g0; g < ng; g += (int) it.get_group_range(0)) {
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_base_off;
                const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wbase);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += 8) {
                    const int n_ent = (e + 8 <= e1) ? 8 : (e1 - e);
                    es::simd<float, 16> acc[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
                    for (int k = sid; k < nb * 8; k += LN) {
                        const int kbx = k / 8, part = k % 8;
                        const uint32_t blk_off = uint32_t(kbx) * 136u;
                        auto dh = es::gather<uint32_t, 16>(w_u32, row_off + blk_off);
                        auto sl = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 4u));
                        es::simd<uint16_t, 16> dbits = dh & 0xffffu;
                        es::simd<float, 16> dw = dbits.template bit_cast_view<sycl::half>().read();
                        es::simd<uint32_t, 16> ls = ((sl >> (4 * part)) & 15u) | (((dh >> (16 + 2 * part)) & 3u) << 4);
                        es::simd<int32_t, 16> ls_m32 = es::simd<int32_t, 16>(ls) - 32;
                        es::simd<uint32_t, 64> packed;
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            packed.template select<16, 1>(p * 16) =
                                es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 8u + uint32_t(part * 16 + p * 4)));
                        auto lo = iq4_lut<64>(packed & 0x0f0f0f0fu);
                        auto hi = iq4_lut<64>((packed >> 4) & 0x0f0f0f0fu);
                        es::simd<uint32_t, 128> bw;
                        bw.template select<64, 1>(0) = lo;
                        bw.template select<64, 1>(64) = hi;
                        es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();

                        es::simd<int32_t, 64> aw = 0;
                        float act_ds[8] = {};
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < n_ent) {
                                const int tok_i = IS_DOWN ? (e + j) : ent_idx[e + j];
                                const uint8_t* raw = reinterpret_cast<const uint8_t*>(xq + (size_t) tok_i * xb + k);
                                es::simd<uint32_t, 8> off8(4u, 4u);
                                aw.template select<8, 1>(j * 8) =
                                    es::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), off8);
                                es::simd<uint16_t, 1> dsb = reinterpret_cast<const uint16_t*>(raw)[0];
                                es::simd<float, 1> dsf = dsb.template bit_cast_view<sycl::half>().read();
                                act_ds[j] = dsf[0];
                            }
                        }
                        es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                        es::simd<int32_t, 128> zero = 0;
                        auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < n_ent) {
                                es::simd<int32_t, 16> ci = dots.template select<16, 1>(j * 16);
                                es::simd<int32_t, 16> scaled_i = ci * ls_m32;
                                es::simd<float, 16> d = dw * act_ds[j];
                                es::simd<float, 16> term = d * es::simd<float, 16>(scaled_i);
                                term.merge(0.f, valid_mask == 0u);
                                acc[j] += term;
                            }
                        }
                    }
                    B70_REDUCE_AND_STORE_8(LN, sid, n_ent, e, ent_idx, dst_base, r_base, n_out_stride, IS_DOWN, valid_mask, acc);
                }
            }
        });
}

template <int LN, bool IS_DOWN> class B70MoeQ4K;
template <int LN, bool IS_DOWN>
void launch_moe_q4k(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_idx, const Q81BlockRaw* xq,
                    int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                    int64_t up_off, int64_t down_off, float* out0, float* out1) {
#pragma clang fp contract(off)
    const int n_in = IS_DOWN ? (int) n_ff : (int) n_embd;
    const int n_rows_total = IS_DOWN ? (int) n_embd : (int) (2 * n_ff);
    const int n_out_stride = IS_DOWN ? (int) n_embd : (int) n_ff;
    const int nb = n_in / 256, xb = n_in / 32;
    const uint32_t RB = IS_DOWN ? (uint32_t) d_row : (uint32_t) gu_row;
    const size_t n_tiles = (size_t) ((n_rows_total + 15) / 16);
    s->parallel_for<B70MoeQ4K<LN, IS_DOWN>>(
        sycl::nd_range<2>({(size_t) groups, n_tiles * LN}, {1, (size_t) LN}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<LN * 8 * 16 * 4>();
            const int ng = *n_groups;
            const int g0 = (int) it.get_group(0);
            if (g0 >= ng) return;
            const int sid = (int) it.get_local_id(1);
            const int base = (int) it.get_group(1) * 16;
            const bool is_up = !IS_DOWN && (base >= (int) n_ff);
            const int r_base = is_up ? (base - (int) n_ff) : base;
            const int n_lim = IS_DOWN ? (int) n_embd : (int) n_ff;
            es::simd<uint32_t, 16> rvec(uint32_t(r_base), 1u);
            es::simd<uint32_t, 16> valid_mask = 0u;
            valid_mask.merge(1u, rvec < uint32_t(n_lim));
            es::simd<uint32_t, 16> safe_r = rvec;
            safe_r.merge(uint32_t(n_lim - 1), rvec >= uint32_t(n_lim));
            es::simd<uint32_t, 16> row_off = safe_r * RB;
            float* dst_base = IS_DOWN ? out0 : (is_up ? out1 : out0);
            const size_t w_base_off = IS_DOWN ? (size_t) down_off : (is_up ? (size_t) up_off : 0);

            for (int g = g0; g < ng; g += (int) it.get_group_range(0)) {
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_base_off;
                const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wbase);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += 8) {
                    const int n_ent = (e + 8 <= e1) ? 8 : (e1 - e);
                    es::simd<float, 16> acc[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
                    for (int k = sid; k < nb * 16; k += LN) {
                        const int kbx = k / 16, rem = k % 16;
                        const int bq8_offset = 2 * (rem / 4);
                        const int jgrp = bq8_offset / 2;
                        const int jm = jgrp & 1;
                        const int q4_sub = rem % 4;
                        const uint32_t blk_off = uint32_t(kbx) * 144u;
                        auto dm_w = es::gather<uint32_t, 16>(w_u32, row_off + blk_off);
                        es::simd<uint16_t, 16> d_h = dm_w & 0xffffu;
                        es::simd<uint16_t, 16> m_h = dm_w >> 16;
                        es::simd<float, 16> dm_x = d_h.template bit_cast_view<sycl::half>().read();
                        es::simd<float, 16> dm_y = m_h.template bit_cast_view<sycl::half>().read();

                        auto sc_w0 = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 4u));
                        auto sc_w1 = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 8u));
                        auto sc_w2 = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 12u));
                        es::simd<uint32_t, 16> s0 = jm ? (sc_w0 >> 16) : (sc_w0 & 0xffffu);
                        es::simd<uint32_t, 16> s2 = jm ? (sc_w1 >> 16) : (sc_w1 & 0xffffu);
                        es::simd<uint32_t, 16> s4 = jm ? (sc_w2 >> 16) : (sc_w2 & 0xffffu);
                        es::simd<uint32_t, 16> aux0, aux1;
                        if (jgrp < 2) {
                            aux0 = s0 & 0x3f3fu;
                            aux1 = s2 & 0x3f3fu;
                        } else {
                            aux0 = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
                            aux1 = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
                        }
                        es::simd<int32_t, 16> sc0 = aux0 & 0xffu;
                        es::simd<int32_t, 16> sc1 = (aux0 >> 8) & 0xffu;
                        es::simd<int32_t, 16> m0 = aux1 & 0xffu;
                        es::simd<int32_t, 16> m1 = (aux1 >> 8) & 0xffu;

                        const uint32_t q4_off = blk_off + 16u + uint32_t(16 * bq8_offset + 4 * q4_sub);
                        auto v0 = es::gather<uint32_t, 16>(w_u32, row_off + q4_off);
                        auto v1 = es::gather<uint32_t, 16>(w_u32, row_off + (q4_off + 16u));
                        es::simd<uint32_t, 128> bw = 0u;
                        bw.template select<16, 1>(0) = v0 & 0x0f0f0f0fu;
                        bw.template select<16, 1>(16) = v1 & 0x0f0f0f0fu;
                        bw.template select<16, 1>(64) = (v0 >> 4) & 0x0f0f0f0fu;
                        bw.template select<16, 1>(80) = (v1 >> 4) & 0x0f0f0f0fu;
                        es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();

#pragma unroll
                        for (int j0 = 0; j0 < 8; j0 += 4) {
                            if (j0 >= n_ent) break;
                            es::simd<int32_t, 64> aw = 0;
                            float d8_0[4] = {}, d8_1[4] = {};
                            int32_t dot2_0[4] = {}, dot2_1[4] = {};
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    const int tok_i = IS_DOWN ? (e + j0 + jj) : ent_idx[e + j0 + jj];
                                    const Q81BlockRaw* bq8 = xq + (size_t) tok_i * xb + kbx * 8 + bq8_offset;
                                    const int32_t* q8_0 = reinterpret_cast<const int32_t*>(bq8[0].qs);
                                    const int32_t* q8_1 = reinterpret_cast<const int32_t*>(bq8[1].qs);
                                    const int32_t u00 = q8_0[q4_sub], u01 = q8_0[q4_sub + 4];
                                    const int32_t u10 = q8_1[q4_sub], u11 = q8_1[q4_sub + 4];
                                    aw[jj * 16 + 0] = u00;
                                    aw[jj * 16 + 1] = u01;
                                    aw[jj * 16 + 12] = u10;
                                    aw[jj * 16 + 13] = u11;
                                    dot2_0[jj] = B70_SUM_I8_WORD(u00) + B70_SUM_I8_WORD(u01);
                                    dot2_1[jj] = B70_SUM_I8_WORD(u10) + B70_SUM_I8_WORD(u11);
                                    es::simd<uint16_t, 1> d0b = bq8[0].ds[0];
                                    es::simd<uint16_t, 1> d1b = bq8[1].ds[0];
                                    es::simd<float, 1> d0f = d0b.template bit_cast_view<sycl::half>().read();
                                    es::simd<float, 1> d1f = d1b.template bit_cast_view<sycl::half>().read();
                                    d8_0[jj] = d0f[0];
                                    d8_1[jj] = d1f[0];
                                }
                            }
                            es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                            es::simd<int32_t, 128> zero = 0;
                            auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    es::simd<int32_t, 16> d1_0 = dots.template select<16, 1>(jj * 32);
                                    es::simd<int32_t, 16> d1_1 = dots.template select<16, 1>(jj * 32 + 16);
                                    es::simd<float, 16> sumf_d = es::simd<float, 16>(d1_0 * sc0) * d8_0[jj] +
                                                                 es::simd<float, 16>(d1_1 * sc1) * d8_1[jj];
                                    es::simd<float, 16> sumf_m = es::simd<float, 16>(m0 * dot2_0[jj]) * d8_0[jj] +
                                                                 es::simd<float, 16>(m1 * dot2_1[jj]) * d8_1[jj];
                                    es::simd<float, 16> term = dm_x * sumf_d - dm_y * sumf_m;
                                    term.merge(0.f, valid_mask == 0u);
                                    acc[j0 + jj] += term;
                                }
                            }
                        }
                    }
                    B70_REDUCE_AND_STORE_8(LN, sid, n_ent, e, ent_idx, dst_base, r_base, n_out_stride, IS_DOWN, valid_mask, acc);
                }
            }
        });
}

template <int LN, bool IS_DOWN> class B70MoeQ3K;
template <int LN, bool IS_DOWN>
void launch_moe_q3k(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_idx, const Q81BlockRaw* xq,
                    int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                    int64_t up_off, int64_t down_off, float* out0, float* out1) {
#pragma clang fp contract(off)
    const int n_in = IS_DOWN ? (int) n_ff : (int) n_embd;
    const int n_rows_total = IS_DOWN ? (int) n_embd : (int) (2 * n_ff);
    const int n_out_stride = IS_DOWN ? (int) n_embd : (int) n_ff;
    const int nb = n_in / 256, xb = n_in / 32;
    const uint32_t RB = IS_DOWN ? (uint32_t) d_row : (uint32_t) gu_row;
    const size_t n_tiles = (size_t) ((n_rows_total + 15) / 16);
    s->parallel_for<B70MoeQ3K<LN, IS_DOWN>>(
        sycl::nd_range<2>({(size_t) groups, n_tiles * LN}, {1, (size_t) LN}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<LN * 8 * 16 * 4>();
            const int ng = *n_groups;
            const int g0 = (int) it.get_group(0);
            if (g0 >= ng) return;
            const int sid = (int) it.get_local_id(1);
            const int base = (int) it.get_group(1) * 16;
            const bool is_up = !IS_DOWN && (base >= (int) n_ff);
            const int r_base = is_up ? (base - (int) n_ff) : base;
            const int n_lim = IS_DOWN ? (int) n_embd : (int) n_ff;
            es::simd<uint32_t, 16> rvec(uint32_t(r_base), 1u);
            es::simd<uint32_t, 16> valid_mask = 0u;
            valid_mask.merge(1u, rvec < uint32_t(n_lim));
            es::simd<uint32_t, 16> safe_r = rvec;
            safe_r.merge(uint32_t(n_lim - 1), rvec >= uint32_t(n_lim));
            es::simd<uint32_t, 16> row_off = safe_r * RB;
            float* dst_base = IS_DOWN ? out0 : (is_up ? out1 : out0);
            const size_t w_base_off = IS_DOWN ? (size_t) down_off : (is_up ? (size_t) up_off : 0);

            for (int g = g0; g < ng; g += (int) it.get_group_range(0)) {
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_base_off;
                const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wbase);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += 8) {
                    const int n_ent = (e + 8 <= e1) ? 8 : (e1 - e);
                    es::simd<float, 16> acc[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
                    for (int k = sid; k < nb * 8; k += LN) {
                        const int kbx = k / 8, iqs = k % 8;
                        const int n_half = iqs >> 2, j2 = iqs & 3, shift = 2 * j2;
                        const uint32_t blk_off = uint32_t(kbx) * 110u;
                        const bool odd_blk = (kbx & 1) != 0;
                        es::simd<uint32_t, 16> hm_w[8], qs_w[8];
                        if (!odd_blk) {
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                hm_w[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(p * 4)));
                                qs_w[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 32u + uint32_t(n_half * 32 + p * 4)));
                            }
                        } else {
                            es::simd<uint32_t, 16> hw[9], qw[9];
#pragma unroll
                            for (int p = 0; p < 9; ++p) {
                                hw[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + uint32_t(p * 4) - 2u));
                                qw[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 32u + uint32_t(n_half * 32 + p * 4) - 2u));
                            }
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                hm_w[p] = B70_COMBINE_HI_LO_16(hw[p], hw[p + 1]);
                                qs_w[p] = B70_COMBINE_HI_LO_16(qw[p], qw[p + 1]);
                            }
                        }
                        es::simd<uint32_t, 128> bw;
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            es::simd<uint32_t, 16> ql = (qs_w[p] >> shift) & 0x03030303u;
                            es::simd<uint32_t, 16> hm = (hm_w[p] >> iqs) & 0x01010101u;
                            bw.template select<16, 1>(p * 16) = ql | ((hm ^ 0x01010101u) * 0xFCu);
                        }
                        es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();

                        es::simd<uint32_t, 16> sc_w[3];
                        es::simd<uint16_t, 16> dh;
                        if (!odd_blk) {
#pragma unroll
                            for (int p = 0; p < 3; ++p)
                                sc_w[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 96u + uint32_t(p * 4)));
                            dh = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 108u)) & 0xffffu;
                        } else {
                            es::simd<uint32_t, 16> sw[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p)
                                sw[p] = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 94u + uint32_t(p * 4)));
#pragma unroll
                            for (int p = 0; p < 3; ++p) sc_w[p] = B70_COMBINE_HI_LO_16(sw[p], sw[p + 1]);
                            dh = sw[3] >> 16;
                        }
                        es::simd<float, 16> d3 = dh.template bit_cast_view<sycl::half>().read();
                        es::simd<int32_t, 16> s0 = q3_scale(sc_w, 2 * iqs + 0);
                        es::simd<int32_t, 16> s1 = q3_scale(sc_w, 2 * iqs + 1);

#pragma unroll
                        for (int j0 = 0; j0 < 8; j0 += 4) {
                            if (j0 >= n_ent) break;
                            es::simd<int32_t, 64> aw = 0;
                            float act_ds[4] = {};
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    const int tok_i = IS_DOWN ? (e + j0 + jj) : ent_idx[e + j0 + jj];
                                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(xq + (size_t) tok_i * xb + k);
                                    es::simd<uint32_t, 8> off8(4u, 4u);
                                    auto u = es::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), off8);
                                    aw.template select<4, 1>(jj * 16) = u.template select<4, 1>(0);
                                    aw.template select<4, 1>(jj * 16 + 12) = u.template select<4, 1>(4);
                                    es::simd<uint16_t, 1> dsb = reinterpret_cast<const uint16_t*>(raw)[0];
                                    es::simd<float, 1> dsf = dsb.template bit_cast_view<sycl::half>().read();
                                    act_ds[jj] = dsf[0];
                                }
                            }
                            es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                            es::simd<int32_t, 128> zero = 0;
                            auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    es::simd<int32_t, 16> si0 = dots.template select<16, 1>(jj * 32);
                                    es::simd<int32_t, 16> si1 = dots.template select<16, 1>(jj * 32 + 16);
                                    es::simd<int32_t, 16> sumi = si0 * s0 + si1 * s1;
                                    es::simd<float, 16> term = (d3 * act_ds[jj]) * es::simd<float, 16>(sumi);
                                    term.merge(0.f, valid_mask == 0u);
                                    acc[j0 + jj] += term;
                                }
                            }
                        }
                    }
                    B70_REDUCE_AND_STORE_8(LN, sid, n_ent, e, ent_idx, dst_base, r_base, n_out_stride, IS_DOWN, valid_mask, acc);
                }
            }
        });
}

template <int LN, bool IS_DOWN> class B70MoeQ2K;
template <int LN, bool IS_DOWN>
void launch_moe_q2k(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* n_groups, const int32_t* ent_idx, const Q81BlockRaw* xq,
                    int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                    int64_t up_off, int64_t down_off, float* out0, float* out1) {
#pragma clang fp contract(off)
    const int n_in = IS_DOWN ? (int) n_ff : (int) n_embd;
    const int n_rows_total = IS_DOWN ? (int) n_embd : (int) (2 * n_ff);
    const int n_out_stride = IS_DOWN ? (int) n_embd : (int) n_ff;
    const int nb = n_in / 256, xb = n_in / 32;
    const uint32_t RB = IS_DOWN ? (uint32_t) d_row : (uint32_t) gu_row;
    const size_t n_tiles = (size_t) ((n_rows_total + 15) / 16);
    s->parallel_for<B70MoeQ2K<LN, IS_DOWN>>(
        sycl::nd_range<2>({(size_t) groups, n_tiles * LN}, {1, (size_t) LN}),
        [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
            es::slm_init<LN * 8 * 16 * 4>();
            const int ng = *n_groups;
            const int g0 = (int) it.get_group(0);
            if (g0 >= ng) return;
            const int sid = (int) it.get_local_id(1);
            const int base = (int) it.get_group(1) * 16;
            const bool is_up = !IS_DOWN && (base >= (int) n_ff);
            const int r_base = is_up ? (base - (int) n_ff) : base;
            const int n_lim = IS_DOWN ? (int) n_embd : (int) n_ff;
            es::simd<uint32_t, 16> rvec(uint32_t(r_base), 1u);
            es::simd<uint32_t, 16> valid_mask = 0u;
            valid_mask.merge(1u, rvec < uint32_t(n_lim));
            es::simd<uint32_t, 16> safe_r = rvec;
            safe_r.merge(uint32_t(n_lim - 1), rvec >= uint32_t(n_lim));
            es::simd<uint32_t, 16> row_off = safe_r * RB;
            float* dst_base = IS_DOWN ? out0 : (is_up ? out1 : out0);
            const size_t w_base_off = IS_DOWN ? (size_t) down_off : (is_up ? (size_t) up_off : 0);

            for (int g = g0; g < ng; g += (int) it.get_group_range(0)) {
                const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_base_off;
                const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(wbase);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += 8) {
                    const int n_ent = (e + 8 <= e1) ? 8 : (e1 - e);
                    es::simd<float, 16> acc[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
                    for (int k = sid; k < nb * 8; k += LN) {
                        const int kbx = k / 8, iqs = k % 8;
                        const int n_half = iqs >> 2, j2 = iqs & 3, shift = 2 * j2;
                        const uint32_t blk_off = uint32_t(kbx) * 84u;
                        auto dm_w = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 80u));
                        es::simd<uint16_t, 16> d_h = dm_w & 0xffffu;
                        es::simd<uint16_t, 16> m_h = dm_w >> 16;
                        es::simd<float, 16> dm_x = d_h.template bit_cast_view<sycl::half>().read();
                        es::simd<float, 16> dm_y = m_h.template bit_cast_view<sycl::half>().read();

                        const uint32_t sc_word_off = blk_off + uint32_t((2 * iqs) & ~3);
                        auto scw = es::gather<uint32_t, 16>(w_u32, row_off + sc_word_off);
                        const uint32_t sc_shift = uint32_t(((2 * iqs) & 2) * 8);
                        es::simd<uint32_t, 16> sc0 = (scw >> sc_shift) & 0xffu;
                        es::simd<uint32_t, 16> sc1 = (scw >> (sc_shift + 8u)) & 0xffu;
                        es::simd<int32_t, 16> s0 = sc0 & 0xfu, m0 = sc0 >> 4;
                        es::simd<int32_t, 16> s1 = sc1 & 0xfu, m1 = sc1 >> 4;

                        es::simd<uint32_t, 128> bw;
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            auto qw = es::gather<uint32_t, 16>(w_u32, row_off + (blk_off + 16u + uint32_t(n_half * 32 + p * 4)));
                            bw.template select<16, 1>(p * 16) = (qw >> shift) & 0x03030303u;
                        }
                        es::simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>();

#pragma unroll
                        for (int j0 = 0; j0 < 8; j0 += 4) {
                            if (j0 >= n_ent) break;
                            es::simd<int32_t, 64> aw = 0;
                            float act_ds[4] = {};
                            int32_t sumu0[4] = {}, sumu1[4] = {};
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    const int tok_i = IS_DOWN ? (e + j0 + jj) : ent_idx[e + j0 + jj];
                                    const uint8_t* raw = reinterpret_cast<const uint8_t*>(xq + (size_t) tok_i * xb + k);
                                    es::simd<uint32_t, 8> off8(4u, 4u);
                                    auto u = es::gather<int32_t, 8>(reinterpret_cast<const int32_t*>(raw), off8);
                                    aw.template select<4, 1>(jj * 16) = u.template select<4, 1>(0);
                                    aw.template select<4, 1>(jj * 16 + 12) = u.template select<4, 1>(4);
                                    int32_t su0 = 0, su1 = 0;
#pragma unroll
                                    for (int q = 0; q < 4; ++q) {
                                        su0 += B70_SUM_I8_WORD(u[q]);
                                        su1 += B70_SUM_I8_WORD(u[q + 4]);
                                    }
                                    sumu0[jj] = su0;
                                    sumu1[jj] = su1;
                                    es::simd<uint16_t, 1> dsb = reinterpret_cast<const uint16_t*>(raw)[0];
                                    es::simd<float, 1> dsf = dsb.template bit_cast_view<sycl::half>().read();
                                    act_ds[jj] = dsf[0];
                                }
                            }
                            es::simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>();
                            es::simd<int32_t, 128> zero = 0;
                            auto dots = es::xmx::dpas<8, 8, int32_t>(zero, B, A);
#pragma unroll
                            for (int jj = 0; jj < 4; ++jj) {
                                if (j0 + jj < n_ent) {
                                    es::simd<int32_t, 16> si0 = dots.template select<16, 1>(jj * 32);
                                    es::simd<int32_t, 16> si1 = dots.template select<16, 1>(jj * 32 + 16);
                                    es::simd<int32_t, 16> sumi = si0 * s0 + si1 * s1;
                                    es::simd<int32_t, 16> sumu = m0 * sumu0[jj] + m1 * sumu1[jj];
                                    es::simd<float, 16> term = act_ds[jj] * (dm_x * es::simd<float, 16>(sumi) - dm_y * es::simd<float, 16>(sumu));
                                    term.merge(0.f, valid_mask == 0u);
                                    acc[j0 + jj] += term;
                                }
                            }
                        }
                    }
                    B70_REDUCE_AND_STORE_8(LN, sid, n_ent, e, ent_idx, dst_base, r_base, n_out_stride, IS_DOWN, valid_mask, acc);
                }
            }
        });
}

#undef B70_REDUCE_AND_STORE_8

// =========================================================================
// 4. Cleanroom Wave-2 GRF128 (0 B spills) Verify GEMM (Q4_K, Q5_K, IQ4_XS),
//    1-Pass ESIMD Q8_1 Quantizers & 1-Pass ESIMD Weighted RMSNorm
// =========================================================================
namespace w2 {

#define B70W2_FN inline __attribute__((always_inline)) SYCL_ESIMD_FUNCTION
#define B70W2_LAMBDA SYCL_ESIMD_FUNCTION
namespace sx = sycl::ext::oneapi::experimental;

constexpr int kBiasBits = 0x4B400000;
constexpr float kBiasVal = 12582912.0f;
constexpr float kHalfMax = 65504.0f;

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_W2_B70");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

template <class F, int... I>
B70W2_FN void urange_(F&& f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}
template <int N, class F>
B70W2_FN void urange(F&& f) {
    urange_(f, std::make_integer_sequence<int, N>{});
}

template <class T, int N, int Al = 4>
B70W2_FN es::simd<T, N> ld_cached(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::cached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
B70W2_FN es::simd<T, N> ld_past(const uint8_t* p) {
    constexpr sx::properties h{
        es::cache_hint_L1<es::cache_hint::uncached>,
        es::cache_hint_L2<es::cache_hint::cached>,
        es::alignment<Al>};
    return es::block_load<T, N>(reinterpret_cast<const T*>(p), h);
}

template <class T, int N, int Al = 4>
B70W2_FN void st_vec(uint8_t* p, es::simd<T, N> v) {
    constexpr sx::properties h{es::alignment<Al>};
    es::block_store<T, N>(reinterpret_cast<T*>(p), v, h);
}

template <int N>
B70W2_FN es::simd<float, N> mul_add(es::simd<float, N> a, es::simd<float, N> b, es::simd<float, N> c) {
    return es::simd<float, N>(__builtin_elementwise_fma(a.data(), b.data(), c.data()));
}

template <int N>
B70W2_FN es::simd<float, N> fp16_to_f32(es::simd<uint16_t, N> d16) {
    es::simd<uint32_t, N> h = d16;
    es::simd<uint32_t, N> m = h & 0x7FFFu;
    es::simd<uint32_t, N> sub = m | 0x3F000000u;
    es::simd<float, N> fs = es::simd<float, N>(sub.template bit_cast_view<float>()) - 0.5f;
    es::simd<uint32_t, N> bits = (m << 13) + 0x38000000u;
    bits.merge(es::simd<uint32_t, N>(fs.template bit_cast_view<uint32_t>()), m < 0x400u);
    bits = bits | ((h & 0x8000u) << 16);
    return es::simd<float, N>(bits.template bit_cast_view<float>());
}

B70W2_FN float half_bits_to_f32(uint16_t h) {
    es::simd<uint16_t, 1> v(h);
    es::simd<float, 1> f = v.template bit_cast_view<sycl::half>().read();
    return f[0];
}

template <class T>
B70W2_FN T sum32_tree(es::simd<T, 32> v) {
    es::simd<T, 16> s16 = es::simd<T, 16>(v.template select<16, 1>(0)) + es::simd<T, 16>(v.template select<16, 1>(16));
    es::simd<T, 8>  s8  = es::simd<T, 8>(s16.template select<8, 1>(0)) + es::simd<T, 8>(s16.template select<8, 1>(8));
    es::simd<T, 4>  s4  = es::simd<T, 4>(s8.template select<4, 1>(0))  + es::simd<T, 4>(s8.template select<4, 1>(4));
    return (static_cast<T>(s4[0]) + static_cast<T>(s4[1])) + (static_cast<T>(s4[2]) + static_cast<T>(s4[3]));
}

B70W2_FN uint16_t f32_to_half_clamped(float x) {
    if (x > kHalfMax) x = kHalfMax;
    else if (x < -kHalfMax) x = -kHalfMax;
    es::simd<sycl::half, 1> h(x);
    return static_cast<uint16_t>(h.template bit_cast_view<uint16_t>().read()[0]);
}

template <int R, bool WUnsigned>
B70W2_FN es::simd<int, 16 * R> dpas_i8_bias(es::simd<uint32_t, 128> w, es::simd<int8_t, 32 * R> a) {
    using T = es::xmx::dpas_argument_type;
    if constexpr (WUnsigned) {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::u8, T::s8>(es::simd<int, 16 * R>(kBiasBits), w, a);
    } else {
        return es::xmx::dpas<8, R, int, int, uint32_t, int8_t, T::s8, T::s8>(es::simd<int, 16 * R>(kBiasBits), w, a);
    }
}

B70W2_FN void k4_sc_min_v16(int ib, es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1, es::simd<uint32_t, 16> w2,
                            es::simd<float, 16>& sc_f, es::simd<float, 16>& mn_f) {
    es::simd<uint32_t, 16> sc, mn;
    if (ib < 4) {
        const uint32_t sh = static_cast<uint32_t>(8 * ib);
        sc = (w0 >> sh) & 0x3Fu;
        mn = (w1 >> sh) & 0x3Fu;
    } else {
        const uint32_t sh = static_cast<uint32_t>(8 * (ib & 3));
        es::simd<uint32_t, 16> b0 = (w0 >> sh) & 0xFFu;
        es::simd<uint32_t, 16> b1 = (w1 >> sh) & 0xFFu;
        es::simd<uint32_t, 16> b2 = (w2 >> sh) & 0xFFu;
        sc = (b2 & 0x0Fu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
    sc_f = es::simd<int, 16>(sc);
    mn_f = es::simd<int, 16>(mn);
}

B70W2_FN void store_rows16(float* y, es::simd<float, 16> v, int r0, int N) {
    if (r0 + 16 <= N) {
        st_vec<float, 16, 4>(reinterpret_cast<uint8_t*>(y + r0), v);
    } else {
        urange<16>([&](auto i) B70W2_LAMBDA {
            if (r0 + i.value < N) y[r0 + i.value] = v[i.value];
        });
    }
}

// ---- Wave-2 Verify GEMM: Q4_K (TY=12), Q5_K (TY=13), IQ4_XS (TY=23) ----
template <int TY, int R, int S> class KW2VerifyDense;

template <int TY, int R, int S>
void launch_w2_verify_dense(sycl::queue& q, const uint8_t* w, const Q81BlockRaw* acts,
                            float* y, int N, int K, int ncols) {
    static_assert(TY == 12 || TY == 13 || TY == 23);
    static_assert(R == 4 || R == 8);
    static_assert(S == 1 || S == 4);
    constexpr uint32_t kBlkB = (TY == 12) ? 144u : ((TY == 13) ? 176u : 136u);
    const int nb256 = K >> 8;
    const int nb32 = K >> 5;
    const size_t ld = static_cast<size_t>(nb256) * kBlkB;
    const size_t n_tiles = static_cast<size_t>((N + 15) >> 4);
    const size_t t_tiles = static_cast<size_t>((ncols + R - 1) / R);
#if B70_W2_GRF_PROP
    auto props = sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q.parallel_for<KW2VerifyDense<TY, R, S>>(
        sycl::nd_range<2>({t_tiles, n_tiles * static_cast<size_t>(S)}, {1, static_cast<size_t>(S)}),
#if B70_W2_GRF_PROP
        props,
#endif
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            if constexpr (S > 1) es::slm_init<S * R * 16 * 4>();
            const int t0 = static_cast<int>(it.get_group(0)) * R;
            const int T_tile = (t0 + R <= ncols) ? R : (ncols - t0);
            const int r0 = static_cast<int>(it.get_group(1)) * 16;
            const int part = static_cast<int>(it.get_local_id(1));
            const int sb0 = (nb256 * part) / S;
            const int sb1 = (nb256 * (part + 1)) / S;

            es::simd<float, 16 * R> acc(0.0f);

            for (int sb = sb0; sb < sb1; ++sb) {
                const size_t sb_off = static_cast<size_t>(sb) * kBlkB;
                if constexpr (TY == 12 || TY == 13) {
                    es::simd<uint16_t, 16> dh, mh;
                    es::simd<uint32_t, 16> w0, w1, w2;
                    urange<16>([&](auto i) B70W2_LAMBDA {
                        const int rr = (r0 + i.value < N) ? (r0 + i.value) : (N - 1);
                        es::simd<uint32_t, 4> hdr = ld_past<uint32_t, 4, 4>(w + static_cast<size_t>(rr) * ld + sb_off);
                        const uint32_t dm = hdr[0];
                        dh[i.value] = static_cast<uint16_t>(dm & 0xFFFFu);
                        mh[i.value] = static_cast<uint16_t>(dm >> 16);
                        w0[i.value] = hdr[1];
                        w1[i.value] = hdr[2];
                        w2[i.value] = hdr[3];
                    });
                    es::simd<float, 16> d = fp16_to_f32<16>(dh);
                    es::simd<float, 16> dmin = fp16_to_f32<16>(mh);

                    es::simd<uint32_t, 128> qh_all;
                    if constexpr (TY == 13) {
                        urange<16>([&](auto i) B70W2_LAMBDA {
                            const int rr = (r0 + i.value < N) ? (r0 + i.value) : (N - 1);
                            es::simd<uint32_t, 8> qhv = ld_past<uint32_t, 8, 4>(w + static_cast<size_t>(rr) * ld + sb_off + 16u);
                            urange<8>([&](auto k) B70W2_LAMBDA {
                                qh_all[16 * k.value + i.value] = qhv[k.value];
                            });
                        });
                    }

                    constexpr uint32_t kQsBase = (TY == 13) ? 48u : 16u;
                    for (int p = 0; p < 4; ++p) {
                        es::simd<uint32_t, 128> qs_pair;
                        urange<16>([&](auto i) B70W2_LAMBDA {
                            const int rr = (r0 + i.value < N) ? (r0 + i.value) : (N - 1);
                            es::simd<uint32_t, 8> qv = ld_past<uint32_t, 8, 4>(
                                w + static_cast<size_t>(rr) * ld + sb_off + kQsBase + static_cast<size_t>(p) * 32u);
                            urange<8>([&](auto k) B70W2_LAMBDA {
                                qs_pair[16 * k.value + i.value] = qv[k.value];
                            });
                        });

                        urange<2>([&](auto hi) B70W2_LAMBDA {
                            const int ib = 2 * p + hi.value;
                            const uint32_t qsh = static_cast<uint32_t>(hi.value * 4);
                            es::simd<float, 16> sc_f, mn_f;
                            k4_sc_min_v16(ib, w0, w1, w2, sc_f, mn_f);
                            es::simd<float, 16> sw = d * sc_f;
                            es::simd<float, 16> mw = dmin * mn_f;

                            es::simd<uint32_t, 128> bw;
                            if constexpr (TY == 12) {
                                bw = (qs_pair >> qsh) & 0x0F0F0F0Fu;
                            } else {
                                bw = ((qs_pair >> qsh) & 0x0F0F0F0Fu) |
                                     (((qh_all >> static_cast<uint32_t>(ib)) & 0x01010101u) << 4);
                            }

                            es::simd<int8_t, 32 * R> av(0);
                            es::simd<float, R> da(0.0f);
                            es::simd<float, R> sumq(0.0f);
                            const int kb = sb * 8 + ib;
                            urange<R>([&](auto r) B70W2_LAMBDA {
                                if (r.value < T_tile) {
                                    const Q81BlockRaw* bq8 = acts + static_cast<size_t>(t0 + r.value) * static_cast<size_t>(nb32) + static_cast<size_t>(kb);
                                    da[r.value] = half_bits_to_f32(bq8->ds[0]);
                                    es::simd<uint32_t, 8> q8w = ld_cached<uint32_t, 8, 4>(reinterpret_cast<const uint8_t*>(bq8->qs));
                                    es::simd<int8_t, 32> q8b = q8w.template bit_cast_view<int8_t>();
                                    av.template select<32, 1>(32 * r.value) = q8b;
                                    sumq[r.value] = static_cast<float>(sum32_tree<int>(es::simd<int, 32>(q8b)));
                                }
                            });

                            es::simd<int, 16 * R> raw = dpas_i8_bias<R, true>(bw, av);
                            es::simd<float, 16 * R> bf = raw.template bit_cast_view<float>();
                            urange<R>([&](auto r) B70W2_LAMBDA {
                                const float dar = da[r.value];
                                const float dsq = dar * sumq[r.value];
                                es::simd<float, 16> cur = acc.template select<16, 1>(16 * r.value);
                                es::simd<float, 16> dot = es::simd<float, 16>(bf.template select<16, 1>(16 * r.value)) - kBiasVal;
                                cur = mul_add<16>(dot, sw * dar, mul_add<16>(-mw, es::simd<float, 16>(dsq), cur));
                                acc.template select<16, 1>(16 * r.value) = cur;
                            });
                        });
                    }
                } else {  // TY == 23 (IQ4_XS)
                    es::simd<uint16_t, 16> dh;
                    es::simd<uint32_t, 16> sh, sl;
                    urange<16>([&](auto i) B70W2_LAMBDA {
                        const int rr = (r0 + i.value < N) ? (r0 + i.value) : (N - 1);
                        es::simd<uint32_t, 2> hdr = ld_past<uint32_t, 2, 4>(w + static_cast<size_t>(rr) * ld + sb_off);
                        dh[i.value] = static_cast<uint16_t>(hdr[0] & 0xFFFFu);
                        sh[i.value] = hdr[0] >> 16;
                        sl[i.value] = hdr[1];
                    });
                    es::simd<float, 16> d = fp16_to_f32<16>(dh);

                    for (int ib = 0; ib < 8; ++ib) {
                        es::simd<uint32_t, 16> ls = ((sl >> static_cast<uint32_t>(4 * ib)) & 0x0Fu) |
                                                    (((sh >> static_cast<uint32_t>(2 * ib)) & 3u) << 4);
                        es::simd<float, 16> sw = d * es::simd<float, 16>(es::simd<int, 16>(ls) - 32);

                        es::simd<uint32_t, 64> packed;
                        urange<16>([&](auto i) B70W2_LAMBDA {
                            const int rr = (r0 + i.value < N) ? (r0 + i.value) : (N - 1);
                            es::simd<uint32_t, 4> qv = ld_past<uint32_t, 4, 4>(
                                w + static_cast<size_t>(rr) * ld + sb_off + 8u + static_cast<size_t>(ib) * 16u);
                            urange<4>([&](auto k) B70W2_LAMBDA {
                                packed[16 * k.value + i.value] = qv[k.value];
                            });
                        });
                        es::simd<uint32_t, 128> bw;
                        bw.template select<64, 1>(0)  = iq4_lut<64>(packed & 0x0F0F0F0Fu);
                        bw.template select<64, 1>(64) = iq4_lut<64>((packed >> 4) & 0x0F0F0F0Fu);

                        es::simd<int8_t, 32 * R> av(0);
                        es::simd<float, R> da(0.0f);
                        const int kb = sb * 8 + ib;
                        urange<R>([&](auto r) B70W2_LAMBDA {
                            if (r.value < T_tile) {
                                const Q81BlockRaw* bq8 = acts + static_cast<size_t>(t0 + r.value) * static_cast<size_t>(nb32) + static_cast<size_t>(kb);
                                da[r.value] = half_bits_to_f32(bq8->ds[0]);
                                es::simd<uint32_t, 8> q8w = ld_cached<uint32_t, 8, 4>(reinterpret_cast<const uint8_t*>(bq8->qs));
                                av.template select<32, 1>(32 * r.value) = q8w.template bit_cast_view<int8_t>();
                            }
                        });

                        es::simd<int, 16 * R> raw = dpas_i8_bias<R, false>(bw, av);
                        es::simd<float, 16 * R> bf = raw.template bit_cast_view<float>();
                        urange<R>([&](auto r) B70W2_LAMBDA {
                            const float dar = da[r.value];
                            es::simd<float, 16> cur = acc.template select<16, 1>(16 * r.value);
                            es::simd<float, 16> dot = es::simd<float, 16>(bf.template select<16, 1>(16 * r.value)) - kBiasVal;
                            acc.template select<16, 1>(16 * r.value) = mul_add<16>(dot, sw * dar, cur);
                        });
                    }
                }
            }

            if constexpr (S == 1) {
                urange<R>([&](auto r) B70W2_LAMBDA {
                    if (r.value < T_tile) {
                        store_rows16(y + static_cast<size_t>(t0 + r.value) * static_cast<size_t>(N),
                                     es::simd<float, 16>(acc.template select<16, 1>(16 * r.value)), r0, N);
                    }
                });
            } else {
                urange<R>([&](auto r) B70W2_LAMBDA {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((part * R + r.value) * 64),
                                                   es::simd<float, 16>(acc.template select<16, 1>(16 * r.value)));
                });
                es::barrier();
                if (part == 0) {
                    urange<R>([&](auto r) B70W2_LAMBDA {
                        if (r.value < T_tile) {
                            es::simd<float, 16> s = es::slm_block_load<float, 16>(static_cast<uint32_t>(r.value * 64));
                            urange<S - 1>([&](auto p) B70W2_LAMBDA {
                                s += es::slm_block_load<float, 16>(static_cast<uint32_t>(((p.value + 1) * R + r.value) * 64));
                            });
                            store_rows16(y + static_cast<size_t>(t0 + r.value) * static_cast<size_t>(N), s, r0, N);
                        }
                    });
                }
            }
        });
}

template <int TY>
bool dispatch_w2_verify(const void* weights, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
    if (!enabled() || ncols < 2 || n_out <= 0 || n_in <= 0 || (n_in & 255) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    auto* q = strata::q_of(stream);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* acts = static_cast<const Q81BlockRaw*>(x_q8_1);
    const int nb256 = n_in >> 8;
    const int n_tiles = (n_out + 15) >> 4;
    const int R_pick = (ncols <= 4) ? 4 : 8;
    const int t_tiles = (ncols + R_pick - 1) / R_pick;
    const bool use_s4 = (n_tiles * t_tiles < 512) && (nb256 >= 8);
    if (R_pick == 4) {
        if (use_s4) launch_w2_verify_dense<TY, 4, 4>(*q, w, acts, y, n_out, n_in, ncols);
        else        launch_w2_verify_dense<TY, 4, 1>(*q, w, acts, y, n_out, n_in, ncols);
    } else {
        if (use_s4) launch_w2_verify_dense<TY, 8, 4>(*q, w, acts, y, n_out, n_in, ncols);
        else        launch_w2_verify_dense<TY, 8, 1>(*q, w, acts, y, n_out, n_in, ncols);
    }
    return true;
}

// ---- Wave-2 1-Pass ESIMD GRF128 Q8_1 Quantizers ----
B70W2_FN void quant32_q81_exact(es::simd<float, 32> v, Q81BlockRaw* dst) {
    const float amax = es::hmax<float>(es::abs(v));
    const float sum = sum32_tree<float>(v);
    float d = amax / 127.0f;
    if (d > kHalfMax) d = kHalfMax;
    es::simd<int8_t, 32> qb(0);
    if (amax > 0.0f && d > 0.0f) {
        es::simd<float, 32> y = v / d;
        es::simd<float, 32> adj(0.5f);
        adj.merge(es::simd<float, 32>(-0.5f), y < 0.0f);
        es::simd<int, 32> qi = es::convert<int>(y + adj);
        qi = es::max<int>(es::min<int>(qi, 127), -127);
        qb = es::convert<int8_t>(qi);
    }
    dst->ds[0] = f32_to_half_clamped(d);
    dst->ds[1] = f32_to_half_clamped(sum);
    st_vec<uint32_t, 8, 4>(reinterpret_cast<uint8_t*>(dst->qs),
                           es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
}

class KW2QuantQ81;
class KW2SwigluQ81;
class KW2RmsNormW;

B70W2_FN es::simd<float, 256> ld256_f32(const float* p) {
    es::simd<float, 256> v;
    urange<4>([&](auto i) B70W2_LAMBDA {
        v.template select<64, 1>(64 * i.value) = ld_cached<float, 64, 4>(reinterpret_cast<const uint8_t*>(p + 64 * i.value));
    });
    return v;
}

B70W2_FN void st256_f32(float* p, es::simd<float, 256>& v) {
    urange<4>([&](auto i) B70W2_LAMBDA {
        st_vec<float, 64, 4>(reinterpret_cast<uint8_t*>(p + 64 * i.value),
                             es::simd<float, 64>(v.template select<64, 1>(64 * i.value)));
    });
}

}  // namespace w2
#ifdef STRATA_Q4_LITE
// =========================================================================
// 5. Grouped MoE for the grid formats: IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ2_S (22), gate/up and down.
//    Bit-exact to IqFast<TY> / Multi<TY> + lanes_sum<8>.  A thread takes 16 rows of one expert: the codes come in with
//    gathers, the grid from SLM, and one DPAS multiplies the 32 signed weights of a part by up to 4 activation rows.
// =========================================================================
constexpr auto kS8 = es::xmx::dpas_argument_type::s8;
template <int TY> constexpr int iq_words = TY == 16 ? 16 : TY == 17 ? 18 : TY == 22 ? 20 : 24;   // dwords of a block after its half scale
template <int TY> constexpr int iq_grid_words = TY == 16 ? 512 : TY == 17 ? 1024 : TY == 22 ? 2048 : 256;
template <int TY> constexpr int iq_sign_words = TY == 22 ? 512 : 256;   // sign code -> 8 bytes, 0xFF where the weight is negative

SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> iq_hi_lo(es::simd<uint32_t, 16> lo, es::simd<uint32_t, 16> hi) {   // lo >> 16 | hi << 16
    return B70_COMBINE_HI_LO_16(lo, hi);
}
// ((v >> at) << 3) & mask: a code's byte offset in a table of 8-byte entries
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<uint32_t, 16> iq_field(es::simd<uint32_t, 16> v, int at, uint32_t mask) {
    if (at == 0) return (v << 3) & mask;
    return (v >> (at - 3)) & mask;
}
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<int, 16> iq_div(es::simd<int, 16> v, int sh) {   // v / 2^sh towards zero, as the C division
    return (v + ((v >> 31) & ((1 << sh) - 1))) >> sh;
}
SYCL_ESIMD_FUNCTION ESIMD_INLINE es::simd<float, 16> iq_half(es::simd<uint32_t, 16> v) {
    es::simd<uint16_t, 16> h = v;
    es::simd<float, 16> f = h.template bit_cast_view<sycl::half>().read();
    return f;
}
// `skip` is false for every row; a merge on it keeps the product and the sum apart, two roundings as in the SYCL kernels
template <int TY, int E>
SYCL_ESIMD_FUNCTION ESIMD_INLINE void iq_rows(const uint32_t* w, es::simd<uint32_t, 16> row, int nb, es::simd_mask<16> skip, const Q81BlockRaw* const* xs, es::simd<float, 16>* out) {
#pragma clang fp contract(off)
    constexpr int M = iq_words<TY>, N = 2 * M + 1, N8 = N / 8, REM = N - 8 * N8;
    constexpr bool TWO = TY == 17 || TY == 22;   // a scale for each half of the 32 weights
    es::simd<float, 16 * E> acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int p = 0; p < nb / 2; ++p) {   // two blocks: N whole dwords, the first block's words 2 bytes off, the second's aligned
        es::simd<uint32_t, 16 * N> D;
        const uint32_t at = (uint32_t) (p * N * 4);
#pragma unroll
        for (int i = 0; i < N8; ++i)
            D.template select<128, 1>(128 * i) = es::gather<uint32_t, 128, 8>(w, row + (at + 32u * i), es::simd_mask<16>(1), es::simd<uint32_t, 128>(0));
        if constexpr (REM >= 4) D.template select<64, 1>(128 * N8) = es::gather<uint32_t, 64, 4>(w, row + (at + 32u * N8), es::simd_mask<16>(1), es::simd<uint32_t, 64>(0));
        D.template select<16, 1>(16 * (N - 1)) = es::gather<uint32_t, 16>(w, row + (at + 4u * (N - 1)));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<uint32_t, 16> d32 = h ? es::simd<uint32_t, 16>(D.template select<16, 1>(16 * M) >> 16) : es::simd<uint32_t, 16>(D.template select<16, 1>(0) & 0xFFFFu);
            es::simd<float, 16> d = iq_half(d32);
            es::simd<uint32_t, 16 * M> W;
            if (h == 0) {
#pragma unroll
                for (int j = 0; j < M; ++j) W.template select<16, 1>(16 * j) = iq_hi_lo((D.template select<16, 1>(16 * j)), (D.template select<16, 1>(16 * j + 16)));
            } else W = D.template select<16 * M, 1>(16 * (M + 1));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                es::simd<uint32_t, 128> B;
                es::simd<uint32_t, 16> q0 = W.template select<16, 1>(16 * (TY == 22 ? i : 2 * i)), q1 = W.template select<16, 1>(16 * (TY == 22 ? 8 + i : 2 * i + 1)), aux = 0u;
                if constexpr (TY == 18) aux = W.template select<16, 1>(16 * (16 + i));
                if constexpr (TY == 22) aux = (W.template select<16, 1>(16 * (16 + i / 4)) >> (8 * (i & 3))) & 0xFFu;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    es::simd<uint32_t, 32> g;
                    es::simd<uint32_t, 16> sa;   // byte offsets: of the sign code
                    if constexpr (TY == 18) {
                        es::simd<uint32_t, 16> c = (k < 2 ? q0 : q1) >> (16 * (k & 1));
                        es::simd<uint32_t, 16> a0 = (c & 0xFFu) << 2, a1 = (c >> 6) & 0x3FCu;
                        g.template select<16, 1>(0) = es::slm_gather<uint32_t, 16>(a0);
                        g.template select<16, 1>(16) = es::slm_gather<uint32_t, 16>(a1);
                        sa = iq_field(aux, 7 * k, 0x3F8u);
                    } else {
                        es::simd<uint32_t, 16> a;
                        if constexpr (TY == 16) {
                            a = iq_field(q0, 8 * k, 0x7F8u);
                            sa = iq_field(q1, 7 * k, 0x3F8u);
                        } else if constexpr (TY == 17) {
                            es::simd<uint32_t, 16> c = k < 2 ? q0 : q1;
                            a = iq_field(c, 16 * (k & 1), 0xFF8u);
                            sa = (c >> (16 * (k & 1) + 6)) & 0x3F8u;
                        } else {
                            a = iq_field(q0, 8 * k, 0x7F8u) | ((aux << (11 - 2 * k)) & 0x1800u);
                            sa = iq_field(q1, 8 * k, 0x7F8u);
                        }
                        g = es::slm_gather<uint32_t, 32, 2>(a);
                    }
                    es::simd<uint32_t, 32> neg = es::slm_gather<uint32_t, 32, 2>(sa + (uint32_t) (iq_grid_words<TY> * 4));
                    es::simd<uint32_t, 32> one = neg & 0x01010101u;
                    B.template select<32, 1>(32 * k) = (g ^ neg) + one;
                }
                constexpr int R = TWO ? 2 * E : E;
                es::simd<uint32_t, 8 * R> A = 0u;
                es::simd<float, E> ds;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    const uint32_t* y = reinterpret_cast<const uint32_t*>(xs[e] + (2 * p + h) * 8 + i);
                    es::simd<uint32_t, 8> v = es::block_load<uint32_t, 8>(y + 1, es::properties{es::alignment<4>});
                    if constexpr (TWO) {
                        A.template select<4, 1>(16 * e) = v.template select<4, 1>(0);
                        A.template select<4, 1>(16 * e + 12) = v.template select<4, 1>(4);
                    } else A.template select<8, 1>(8 * e) = v;
                    es::simd<uint16_t, 1> dh = (uint16_t) (y[0] & 0xFFFFu);
                    es::simd<float, 1> df = dh.template bit_cast_view<sycl::half>().read();
                    ds[e] = df[0];
                }
                es::simd<int, 16 * R> dot = es::xmx::dpas<8, R, int, int, int, int, kS8, kS8>(
                    es::simd<int, 16 * R>(0), es::simd<int, 128>(B.template bit_cast_view<int>()), es::simd<int, 8 * R>(A.template bit_cast_view<int>()));
                es::simd<int16_t, 16> a, b;
                if constexpr (TY == 16) a = es::simd<uint32_t, 16>((q1 >> 27) | 1u);
                else if constexpr (TY == 18) a = es::simd<uint32_t, 16>(aux >> 28);
                else {
                    es::simd<uint32_t, 16> sc = W.template select<16, 1>(16 * ((TY == 17 ? 16 : 18) + i / 4)) >> (8 * (i & 3));
                    a = es::simd<uint32_t, 16>(sc & 15u);
                    b = es::simd<uint32_t, 16>((sc >> 4) & 15u);
                }
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    es::simd<int, 16> v;
                    if constexpr (TWO) {
                        es::simd<int, 16> s0 = dot.template select<16, 1>(32 * e), s1 = dot.template select<16, 1>(32 * e + 16);
                        v = iq_div(s0 * a + s1 * b + iq_div(s0 + s1, 1), 2);
                    } else {
                        es::simd<int, 16> s = dot.template select<16, 1>(16 * e);
                        if constexpr (TY == 16) v = iq_div(s * a, 3);
                        else v = iq_div(s * a + iq_div(s, 1), 1);
                    }
                    const float de = ds[e];
                    es::simd<float, 16> dd = d * de;
                    es::simd<float, 16> term = dd * es::simd<float, 16>(v);
                    term.merge(0.f, skip);
                    acc[i].template select<16, 1>(16 * e) += term;
                }
            }
        }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < o; ++i) acc[i] += acc[i + o];
#pragma unroll
    for (int e = 0; e < E; ++e) out[e] = acc[0].template select<16, 1>(16 * e);
}
template <int TY, bool DOWN> class IqGroupedXmx;
template <int TY, bool DOWN>
void launch_iq_grouped(unsigned groups, sycl::queue* s, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                       const int32_t* ent, const Q81BlockRaw* xq, int64_t n_embd, int64_t n_ff, int64_t row_bytes, int64_t up_off, int64_t down_off,
                       float* out0, float* out1, const uint32_t* grid, const uint32_t* signs) {
    constexpr int WG = 16, GW = iq_grid_words<TY> / WG, SW = iq_sign_words<TY> / WG;
    const int rows = (int) (DOWN ? n_embd : 2 * n_ff), n_in = (int) (DOWN ? n_ff : n_embd), nb = n_in / 256, xb = n_in / 32;
    s->parallel_for<IqGroupedXmx<TY, DOWN>>(
        sycl::nd_range<2>({(size_t) groups, (size_t) rows / 16}, {1, WG}),
        w2::sx::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            es::slm_init<(iq_grid_words<TY> + iq_sign_words<TY>) * 4>();
            const int ng = *n_groups, g0 = (int) it.get_group(0);
            if (g0 >= ng) return;
            const int l = (int) it.get_local_id(1);
            if constexpr (GW > 64) {
                es::slm_block_store<uint32_t, 64>((uint32_t) l * GW * 4, es::block_load<uint32_t, 64>(grid + l * GW, es::properties{es::alignment<64>}));
                es::slm_block_store<uint32_t, 64>((uint32_t) l * GW * 4 + 256, es::block_load<uint32_t, 64>(grid + l * GW + 64, es::properties{es::alignment<64>}));
            } else es::slm_block_store<uint32_t, GW>((uint32_t) l * GW * 4, es::block_load<uint32_t, GW>(grid + l * GW, es::properties{es::alignment<64>}));
            es::slm_block_store<uint32_t, SW>((uint32_t) (iq_grid_words<TY> + l * SW) * 4, es::block_load<uint32_t, SW>(signs + l * SW, es::properties{es::alignment<64>}));
            es::barrier();
            const int r0 = (int) it.get_global_id(1) * 16;
            const bool is_up = !DOWN && r0 >= (int) n_ff;
            const int r = is_up ? r0 - (int) n_ff : r0;
            const size_t off = DOWN ? (size_t) down_off : is_up ? (size_t) up_off : 0;
            float* dst = is_up ? out1 : out0;
            es::simd<uint32_t, 16> row = es::simd<uint32_t, 16>((uint32_t) r, 1u) * (uint32_t) row_bytes;
            const es::simd_mask<16> skip = es::simd<uint32_t, 16>((uint32_t) r0, 1u) >= (uint32_t) rows;
            for (int g = g0; g < ng; g += (int) it.get_group_range(0)) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + off);
                const int e1 = grp_start[g + 1];
                for (int e = grp_start[g]; e < e1;) {
                    const int n = e1 - e >= 4 ? 4 : e1 - e;
                    const Q81BlockRaw* xs[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) xs[j] = xq + (size_t) (DOWN ? e + (j < n ? j : 0) : ent[e + (j < n ? j : 0)]) * xb;
                    es::simd<float, 16> o[4];
                    if (n == 1) iq_rows<TY, 1>(w, row, nb, skip, xs, o);
                    else if (n == 2) iq_rows<TY, 2>(w, row, nb, skip, xs, o);
                    else iq_rows<TY, 4>(w, row, nb, skip, xs, o);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (j < n) es::block_store<float, 16>(dst + (size_t) (DOWN ? ent[e + j] : e + j) * (size_t) (DOWN ? n_embd : n_ff) + r, o[j], es::properties{es::alignment<4>});
                    e += n;
                }
            }
        });
}
#endif
}  // namespace

bool b70_esimd_q4k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    return w2::dispatch_w2_verify<12>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool b70_esimd_q5k_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    return w2::dispatch_w2_verify<13>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool b70_esimd_iq4xs_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    return w2::dispatch_w2_verify<23>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

#ifdef STRATA_Q4_LITE
bool b70_wave2_enabled() { return w2::enabled(); }
#endif

bool b70_esimd_quantize_q8_1(const float* x, void* x_q8_1, int n_total, void* stream) {
    if (!w2::enabled() || !x || !x_q8_1 || n_total < 4096 || (n_total & 31) != 0) return false;
    auto* q = strata::q_of(stream);
    const size_t n_blks = static_cast<size_t>(n_total >> 5);
    constexpr size_t WG = 32;
    const size_t gs = ((n_blks + WG - 1u) / WG) * WG;
    auto* dst = static_cast<Q81BlockRaw*>(x_q8_1);
#if B70_W2_GRF_PROP
    auto props = w2::sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q->parallel_for<w2::KW2QuantQ81>(
        sycl::nd_range<1>(gs, WG),
#if B70_W2_GRF_PROP
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t b = it.get_global_id(0);
            if (b >= n_blks) return;
            es::simd<float, 32> v = w2::ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(x + b * 32u));
            w2::quant32_q81_exact(v, dst + b);
        });
    return true;
}

bool b70_esimd_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_total, void* stream) {
    if (!w2::enabled() || !gate || !up || !x_q8_1 || n_total < 4096 || (n_total & 31) != 0) return false;
    auto* q = strata::q_of(stream);
    const size_t n_blks = static_cast<size_t>(n_total >> 5);
    constexpr size_t WG = 32;
    const size_t gs = ((n_blks + WG - 1u) / WG) * WG;
    auto* dst = static_cast<Q81BlockRaw*>(x_q8_1);
#if B70_W2_GRF_PROP
    auto props = w2::sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q->parallel_for<w2::KW2SwigluQ81>(
        sycl::nd_range<1>(gs, WG),
#if B70_W2_GRF_PROP
        props,
#endif
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t b = it.get_global_id(0);
            if (b >= n_blks) return;
            es::simd<float, 32> g = w2::ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(gate + b * 32u));
            es::simd<float, 32> u = w2::ld_cached<float, 32, 4>(reinterpret_cast<const uint8_t*>(up + b * 32u));
            es::simd<float, 32> v = (g / (1.0f + es::exp(-g))) * u;
            w2::quant32_q81_exact(v, dst + b);
        });
    return true;
}

bool b70_esimd_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                 int n_cols, int n_rows, int n_tok, float epsilon, void* stream) {
    if (!w2::enabled() || !input || !gamma || !output || n_cols < 256 || (n_cols & 255) != 0) return false;
    const int nb = n_cols >> 8;
    if (nb < 1 || nb > 64 || n_rows <= 0 || n_tok <= 0) return false;
    auto* q = strata::q_of(stream);
#if B70_W2_GRF_PROP
    auto props = w2::sx::properties{sycl::ext::intel::experimental::grf_size<128>};
#endif
    q->parallel_for<w2::KW2RmsNormW>(
        sycl::nd_range<2>({static_cast<size_t>(n_tok), static_cast<size_t>(n_rows) * static_cast<size_t>(nb)},
                          {1, static_cast<size_t>(nb)}),
#if B70_W2_GRF_PROP
        props,
#endif
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            es::slm_init<64 * 16>();
            const int tok = static_cast<int>(it.get_group(0));
            const int r = static_cast<int>(it.get_group(1));
            const int b = static_cast<int>(it.get_local_id(1));
            const size_t row = static_cast<size_t>(tok) * static_cast<size_t>(n_rows) + static_cast<size_t>(r);
            const size_t off = row * static_cast<size_t>(n_cols) + static_cast<size_t>(b) * 256u;
            const size_t goff = static_cast<size_t>(r) * static_cast<size_t>(n_cols) + static_cast<size_t>(b) * 256u;

            es::simd<float, 256> v = w2::ld256_f32(input + off);
            es::simd<float, 16> sq(0.0f);
            w2::urange<16>([&](auto i) B70W2_LAMBDA {
                es::simd<float, 16> s = v.template select<16, 1>(16 * i.value);
                sq = w2::mul_add<16>(s, s, sq);
            });
            es::simd<float, 4> p4 =
                es::simd<float, 4>(sq.template select<4, 1>(0)) +
                es::simd<float, 4>(sq.template select<4, 1>(4)) +
                es::simd<float, 4>(sq.template select<4, 1>(8)) +
                es::simd<float, 4>(sq.template select<4, 1>(12));
            es::slm_block_store<float, 4>(static_cast<uint32_t>(b * 16), p4);
            es::barrier();
            es::simd<float, 4> all(0.0f);
            for (int i = 0; i < nb; ++i) all += es::slm_block_load<float, 4>(static_cast<uint32_t>(i * 16));
            const float mean = ((static_cast<float>(all[0]) + static_cast<float>(all[1])) +
                                (static_cast<float>(all[2]) + static_cast<float>(all[3]))) / static_cast<float>(n_cols);
            es::simd<float, 1> rv(mean + epsilon);
            rv = es::inv(es::simd<float, 1>(es::sqrt(rv)));
            const float scale = static_cast<float>(rv[0]);
            es::simd<float, 256> gv = w2::ld256_f32(gamma + goff);
            v = (scale * v) * gv;
            w2::st256_f32(output + off, v);
        });
    return true;
}

bool b70_esimd_q8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 4 || n_out <= 0 || n_in <= 0 || (n_in % 64) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const int KB = n_in / 32;
    if (uint64_t(n_out) * uint64_t(KB) * 34ull >= (1ull << 31)) return false;
    auto* q = strata::q_of(stream);
    if (ncols <= 8) launch_q8_xmx<8>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, KB, n_out, ncols, q);
    else launch_q8_xmx<16>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, KB, n_out, ncols, q);
    return true;
}

bool b70_esimd_q6k_raw_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 4 || n_out <= 0 || n_in <= 0 || (n_in % 512) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const int blocks_per_row = n_in / 256;
    if (uint64_t(n_out) * uint64_t(blocks_per_row) * 210ull >= (1ull << 31)) return false;
    auto* q = strata::q_of(stream);
    if (ncols <= 8) launch_q6k_raw_xmx<8>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, blocks_per_row, n_out, ncols, q);
    else launch_q6k_raw_xmx<16>(static_cast<const uint8_t*>(weights), static_cast<const Q81BlockRaw*>(x_q8_1), y, blocks_per_row, n_out, ncols, q);
    return true;
}

bool b70_esimd_q6k_planar_mmvq(const uint8_t* ql, const uint8_t* qh, const uint8_t* sc, const void* d_half,
                               int n_in, int n_out, const void* x_q8_1, float* y, int ncols, void* stream) {
    if (ncols < 4 || n_out <= 0 || n_in <= 0 || (n_in % 512) != 0) return false;
    const int blocks_per_row = n_in / 256;
    if (uint64_t(n_out) * uint64_t(blocks_per_row) * 128ull >= (1ull << 31)) return false;
    auto* q = strata::q_of(stream);
    if (ncols <= 8) launch_q6k_planar_xmx<8>(ql, qh, sc, d_half, n_in, n_out, static_cast<const Q81BlockRaw*>(x_q8_1), y, ncols, q);
    else launch_q6k_planar_xmx<16>(ql, qh, sc, d_half, n_in, n_out, static_cast<const Q81BlockRaw*>(x_q8_1), y, ncols, q);
    return true;
}

bool b70_esimd_moe_dispatch(int ty, int ln, bool is_down, unsigned groups, void* stream,
                            const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_idx, const void* xq,
                            int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                            int64_t up_off, int64_t down_off, float* out0, float* out1) {
    auto* s = strata::q_of(stream);
    const auto* xqr = static_cast<const Q81BlockRaw*>(xq);
    if (ty == 23) {
        if (ln == 8 && !is_down) { launch_moe_iq4xs<8, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 8 && is_down)  { launch_moe_iq4xs<8, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && !is_down){ launch_moe_iq4xs<16, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && is_down) { launch_moe_iq4xs<16, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
    } else if (ty == 12) {
        if (ln == 8 && !is_down) { launch_moe_q4k<8, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 8 && is_down)  { launch_moe_q4k<8, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && !is_down){ launch_moe_q4k<16, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && is_down) { launch_moe_q4k<16, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
    } else if (ty == 11) {
        if (ln == 8 && !is_down) { launch_moe_q3k<8, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 8 && is_down)  { launch_moe_q3k<8, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && !is_down){ launch_moe_q3k<16, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && is_down) { launch_moe_q3k<16, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
    } else if (ty == 10) {
        if (ln == 8 && !is_down) { launch_moe_q2k<8, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 8 && is_down)  { launch_moe_q2k<8, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && !is_down){ launch_moe_q2k<16, false>(groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
        if (ln == 16 && is_down) { launch_moe_q2k<16, true> (groups, s, grp_ptr, grp_start, n_groups, ent_idx, xqr, n_embd, n_ff, gu_row, d_row, up_off, down_off, out0, out1); return true; }
    }
    return false;
}

#ifdef STRATA_Q4_LITE
bool esimd_iq_grouped(int ty, bool is_down, unsigned groups, void* stream, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent, const void* xq, int64_t n_embd, int64_t n_ff, int64_t gu_row, int64_t d_row,
                      int64_t up_off, int64_t down_off, float* out0, float* out1) {
    const int64_t row = is_down ? d_row : gu_row;
    if ((ty != 16 && ty != 17 && ty != 18 && ty != 22) || (is_down ? n_ff : n_embd) % 512 != 0 || n_embd % 256 != 0 || n_ff % 128 != 0 ||
        ((row | up_off | down_off) & 3) != 0) return false;
    auto* q = strata::q_of(stream);
    // the four grids, one after the other: 16, 17, 22, 18 (host memory written here: a launch may be inside a graph being recorded)
    static std::mutex mu;
    static std::unordered_map<sycl::context, uint32_t*> grids;
    const uint32_t *grid, *signs;
    {
        std::lock_guard<std::mutex> lk(mu);
        uint32_t*& t = grids[q->get_context()];
        if (!t) {
            t = sycl::aligned_alloc_host<uint32_t>(64, 512 + 1024 + 2048 + 256 + 256 + 512, *q);
            if (!t) return false;
            std::memcpy(t, iq2xxs_grid, 2048);
            std::memcpy(t + 512, host_iq2xs_grid, 4096);
            std::memcpy(t + 1536, iq2s_grid, 8192);
            std::memcpy(t + 3584, iq3xxs_grid, 1024);
            auto* sg = reinterpret_cast<uint8_t*>(t + 3840);   // the 7-bit codes (their eighth sign is the parity), then the 8-bit ones
            for (int i = 0; i < 128; ++i) for (int j = 0; j < 8; ++j) sg[8 * i + j] = (host_ksigns_iq2xs[i] >> j) & 1 ? 0xFF : 0;
            for (int i = 0; i < 256; ++i) for (int j = 0; j < 8; ++j) sg[1024 + 8 * i + j] = (i >> j) & 1 ? 0xFF : 0;
        }
        grid = t + (ty == 16 ? 0 : ty == 17 ? 512 : ty == 22 ? 1536 : 3584);
        signs = t + (ty == 22 ? 4096 : 3840);
    }
    const auto* x = static_cast<const Q81BlockRaw*>(xq);
    auto run = [&](auto t) {
        constexpr int TY = decltype(t)::value;
        if (is_down) launch_iq_grouped<TY, true>(groups, q, grp_ptr, grp_start, n_groups, ent, x, n_embd, n_ff, row, up_off, down_off, out0, out1, grid, signs);
        else launch_iq_grouped<TY, false>(groups, q, grp_ptr, grp_start, n_groups, ent, x, n_embd, n_ff, row, up_off, down_off, out0, out1, grid, signs);
    };
    if (ty == 16) run(std::integral_constant<int, 16>{});
    else if (ty == 17) run(std::integral_constant<int, 17>{});
    else if (ty == 18) run(std::integral_constant<int, 18>{});
    else run(std::integral_constant<int, 22>{});
    return true;
}
#endif

}  // namespace strata::kernels
