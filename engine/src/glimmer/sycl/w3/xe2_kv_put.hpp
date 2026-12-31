// SPDX-License-Identifier: MIT
// xe2_kv_put.hpp - writes 32 dimensions of a new cell into a KV cache tile, for every cell format the attention kernels read.
//
// The bytes are those of the writers that came with the attention kernels (kv_append, KvQ4_0::append, KvQ5_0::append).  Here the values come from registers, one cell at a time, so the
// thread that computes them can also store them: no launch and no trip through memory in between.
//
// A thread owns 32 dimensions of one tile, for keys or for values:   open  ->  put for each new cell  ->  close.  How much of the old tile it needs depends on the format:
//   K of Q8_0, K of Q4_0, fp16    a cell is a row of whole bytes: nothing
//   V of Q8_0                     a cell is a column of bytes: with one or two new cells they are written alone, else the old tile is read, changed and written
//   V of Q4_0, K and V of Q5_0    cells share bytes: read, changed and written.  If every cell of the tile is new, the old one is not read
#pragma once
#include "xe2_fp16.hpp"
#include "xe2_kv_q4_0.hpp"
#include "xe2_kv_q5_0.hpp"

namespace strata::xe2 {

/// the format of xe2_attn.hpp, with the same interface as the others
struct KvQ8_0 {
    static constexpr int CELLS = 16;
    static constexpr size_t tile_bytes(int D) { return kv_tile_bytes(D); }
    static constexpr size_t head_stride(int D, int cap) { return kv_head_stride(D, cap); }
    static constexpr size_t bytes(int HKV, int D, int cap) { return kv_bytes(HKV, D, cap); }
};
/// plain fp16 rows: value d of cell c of head g is number c * cell_step + g * head_step + d.  A "tile" is 16 cells
struct KvF16 { static constexpr int CELLS = 16; };

#if defined(STRATA_XE2_HOST_MODEL)
/// byte i -> p + 16 i
XE2_FN void put_column16(uint8_t* p, es::simd<int8_t, 32> v) { for (int i = 0; i < 32; ++i) { es::check_access(p + 16 * i, 1, 1, 1); p[16 * i] = (uint8_t) v.v[i]; } }
#else
XE2_FN void put_column16(uint8_t* p, es::simd<int8_t, 32> v) {
    es::scatter<uint8_t, 32>(p, es::simd<uint32_t, 32>(0u, 16u), es::simd<uint8_t, 32>(v.template bit_cast_view<uint8_t>()), sx::properties{es::cache_hint_L1<es::cache_hint::write_through>, es::cache_hint_L2<es::cache_hint::write_back>});
}
#endif

/// where the 32 dimensions of a thread are, and how many cells of the tile are new
struct KvPlace { uint8_t* base; int tile, b, D, fresh; size_t cell_step; };       // base: the tile; fp16: value 0 of cell 0 of this head, and the bytes from one cell to the next
template <class F, bool V> struct KvPut;

template <bool V> struct KvPut<KvF16, V> {
    uint8_t* row; size_t step;
    XE2_FN void open(const KvPlace& p) { step = p.cell_step; row = p.base + (size_t) p.tile * 16 * step + p.b * 64; }
    XE2_FN void put(int c, es::simd<float, 32> x) {
        es::simd<uint32_t, 32> h = fp16_bits<32>(x); es::simd<uint32_t, 16> w = es::simd<uint32_t, 16>(h.template select<16, 2>(0)) | (es::simd<uint32_t, 16>(h.template select<16, 2>(1)) << 16);
        st<uint32_t, 16>(row + (size_t) c * step, w);
    }
    XE2_FN void close() {}
};
template <bool V> struct KvPut<KvQ8_0, V> {
    uint8_t *scale, *data; es::simd<uint32_t, V ? 128 : 1> old; bool few; float top;      // top: the largest scale
    XE2_FN void open(const KvPlace& p) {
        scale = p.base + p.b * 32; data = p.base + p.D + p.b * 512; few = p.fresh <= 2; top = 0.0f; old = 0u;
        if constexpr (V) { if (!few && p.fresh < 16) urange<2>([&](auto i) XE2_LAMBDA { old.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(data + 256 * i); }); }
    }
    XE2_FN void put(int c, es::simd<float, 32> x) {
        const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x)));
        es::simd<float, 1> d(amax * (1.0f / 127.0f)), id1(0.0f);
        if (amax > 1e-30f) id1 = es::inv(d); else d = 0.0f;
        es::simd<int, 32> q = es::rnde<float>(es::simd<float, 32>(x * (float) id1[0])); es::simd<int8_t, 32> qb = q; es::simd<uint32_t, 1> bits = d.template bit_cast_view<uint32_t>();
        st_u16(scale + c * 2, (uint16_t) bits_to_fp16((uint32_t) bits[0]));
        if constexpr (!V) st<uint32_t, 8>(data + c * 32, es::simd<uint32_t, 8>(qb.template bit_cast_view<uint32_t>()));
        else { top = d[0] > top ? (float) d[0] : top; if (few) put_column16(data + c, qb); else old.template bit_cast_view<int8_t>().template select<32, 16>(c) = qb; }
    }
    XE2_FN void close() { if constexpr (V) if (!few) urange<2>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(data + 256 * i, es::simd<uint32_t, 64>(old.template select<64, 1>(64 * i))); }); }
};
template <bool V> struct KvPut<KvQ4_0, V> {
    uint8_t *scale, *data; es::simd<uint32_t, V ? 128 : 1> old;
    XE2_FN void open(const KvPlace& p) {
        scale = p.base + p.b * 64; data = p.base + KvQ4_0::data_at(p.D, p.b); old = 0u;
        if constexpr (V) { if (p.fresh < KvQ4_0::CELLS) urange<2>([&](auto i) XE2_LAMBDA { old.template select<64, 1>(64 * i) = ld_shared<uint32_t, 64>(data + 256 * i); }); }
    }
    XE2_FN void put(int c, es::simd<float, 32> x) {
        const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x))); float d = 0.0f, id1 = 0.0f;
        if (amax > 1e-30f) {
            d = (first_is_negative(x, amax) ? -amax : amax) * -0.125f;
            const float r = es::inv(es::simd<float, 1>(d))[0]; id1 = fma1(fma1(-d, r, 1.0f), r, r);                              // one Newton step: 1 / d as a correctly rounded division gives it
        }
        es::simd<int, 32> q = es::simd<float, 32>(es::simd<float, 32>(x * id1) + 8.5f);
        q.merge(es::simd<int, 32>(15), q > 15);
        es::simd<int, 32> qs = q ^ 8; es::simd<uint32_t, 32> s4 = qs.template bit_cast_view<uint32_t>();
        st_u16(scale + c * 2, KvQ4_0::half_bits(d));
        if constexpr (!V) {                                              // 32 values -> 16 bytes
            es::simd<uint32_t, 4> w(0u); urange<8>([&](auto j) XE2_LAMBDA { w = w | (es::simd<uint32_t, 4>(s4.template select<4, 8>(j)) << (4 * j)); });
            st<uint32_t, 4>(data + c * 16, w);
        } else {                                                         // one column: dword c / 8 of every row
            const int sh = c % 8 * 4; es::simd<uint32_t, 32> col = old.template select<32, 4>(c / 8);
            old.template select<32, 4>(c / 8) = es::simd<uint32_t, 32>((col & ~(15u << sh)) | (s4 << sh));
        }
    }
    XE2_FN void close() { if constexpr (V) urange<2>([&](auto i) XE2_LAMBDA { st<uint32_t, 64>(data + 256 * i, es::simd<uint32_t, 64>(old.template select<64, 1>(64 * i))); }); }
};
template <bool V> struct KvPut<KvQ5_0, V> {
    uint8_t *scale, *data; KvQ5_0::Scales sc; es::simd<uint32_t, 256> w;       // int8 [32 rows][32 columns]
    XE2_FN void open(const KvPlace& p) {
        scale = p.base + KvQ5_0::scales_at(p.b); data = p.base + KvQ5_0::codes_at(p.D, p.b); sc = 0u; w = 0u;
        if (p.fresh < KvQ5_0::CELLS) {
            sc = ld_shared<uint32_t, 16>(scale); KvQ5_0::Codes codes = ld_shared_run<KvQ5_0::CODES / 4>(data);
            urange<2>([&](auto h) XE2_LAMBDA { w.template select<128, 1>(128 * h) = KvQ5_0::expand(codes.template select<80, 1>(80 * h)); });
        }
    }
    XE2_FN void put(int c, es::simd<float, 32> x) {
        const float amax = es::hmax<float>(es::simd<float, 32>(es::abs(x))), top = first_is_negative(x, amax) ? -amax : amax;
        es::simd<float, 1> d(top * -0.0625f), id1(0.0f);
        if (amax > 1e-30f) { es::simd<float, 1> y = es::inv(d), rest = mul_add<1>(es::simd<float, 1>(d * -1.0f), y, es::simd<float, 1>(1.0f)); id1 = mul_add<1>(y, rest, y); }
        es::simd<int, 32> q = es::simd<float, 32>(es::simd<float, 32>(x * (float) id1[0]) + 16.5f);
        q.merge(es::simd<int, 32>(31), es::simd<int, 32>(31) < q);
        es::simd<uint8_t, 32> v = es::simd<int, 32>((q << 3) ^ 128); es::simd<uint32_t, 1> bits = d.template bit_cast_view<uint32_t>();
        sc.template bit_cast_view<uint16_t>().template select<1, 1>(c) = (uint16_t) bits_to_fp16((uint32_t) bits[0]);
        if constexpr (V) w.template bit_cast_view<uint8_t>().template select<32, 32>(c) = v; else w.template bit_cast_view<uint8_t>().template select<32, 1>(c * 32) = v;
    }
    XE2_FN void close() {
        KvQ5_0::Codes codes; urange<2>([&](auto h) XE2_LAMBDA { codes.template select<80, 1>(80 * h) = KvQ5_0::pack(w.template select<128, 1>(128 * h)); });
        st<uint32_t, 16>(scale, sc); st_run<KvQ5_0::CODES / 4>(data, codes);
    }
};

}  // namespace strata::xe2
