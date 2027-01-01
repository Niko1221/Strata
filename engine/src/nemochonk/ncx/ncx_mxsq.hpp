// ncx_mxsq.hpp - C_MXFP4_SQ scales after the nibbles: u16/row (bit15 ? wide-row index : base exp), 2-bit codes (K/128 B/row), wide rows (K/32 B), pad 64
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NCX_MXSQ_FN __host__ __device__ __forceinline__
#else
#define NCX_MXSQ_FN inline
#endif

namespace ncx {

NCX_MXSQ_FN uint32_t mxsq_scale_bytes(uint32_t rows, uint32_t K, uint32_t nwide) {
    return (2u * rows + rows * (K >> 7) + nwide * (K >> 5) + 63u) & ~63u;
}

NCX_MXSQ_FN int mxsq_exp(const uint8_t* sq, int rows, int K, int row, int b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const uint32_t h = *reinterpret_cast<const uint16_t*>(sq + 2 * row);
#else
    const uint32_t h = (uint32_t)sq[2 * row] | ((uint32_t)sq[2 * row + 1] << 8);
#endif
    const uint8_t* codes = sq + 2 * (size_t)rows;
    const uint32_t c = codes[(size_t)row * (size_t)(K >> 7) + (size_t)(b >> 2)];
    const int e = (int)(h & 0xFFu) + (int)((c >> (2 * (b & 3))) & 3u);
    if (h & 0x8000u) return codes[(size_t)rows * (size_t)(K >> 7) + (size_t)(h & 0x7FFFu) * (size_t)(K >> 5) + (size_t)b];
    return e;
}

struct MxsqLut {
    uint32_t v[256];
    constexpr MxsqLut() : v() {
        for (int i = 0; i < 256; ++i) v[i] = (uint32_t)(i & 3) | ((uint32_t)((i >> 2) & 3) << 8) | ((uint32_t)((i >> 4) & 3) << 16) | ((uint32_t)((i >> 6) & 3) << 24);
    }
};
inline constexpr MxsqLut kMxsqLut{};

inline void mxsq_expand_rows(const uint8_t* sq, int rows, int K, int r0, int n, uint8_t* out) {
    const int nb = K >> 5, cb = K >> 7;
    const uint8_t* codes = sq + 2 * (size_t)rows;
    for (int i = 0; i < n; ++i) {
        const int r = r0 + i;
        const uint32_t h = (uint32_t)sq[2 * r] | ((uint32_t)sq[2 * r + 1] << 8);
        uint8_t* o = out + (size_t)i * (size_t)nb;
        if (h & 0x8000u) {
            std::memcpy(o, codes + (size_t)rows * (size_t)cb + (size_t)(h & 0x7FFFu) * (size_t)nb, (size_t)nb);
            continue;
        }
        const uint32_t bb = (h & 0xFFu) * 0x01010101u;
        const uint8_t* c = codes + (size_t)r * (size_t)cb;
        for (int k = 0; k < cb; ++k) {
            const uint32_t v = kMxsqLut.v[c[k]] + bb;
            std::memcpy(o + 4 * k, &v, 4);
        }
    }
}

inline bool mxsq_row_wide(const uint8_t* p, int nb, uint8_t* base) {
    uint8_t mn = p[0], mx = p[0];
    for (int b = 1; b < nb; ++b) {
        mn = p[b] < mn ? p[b] : mn;
        mx = p[b] > mx ? p[b] : mx;
    }
    *base = mn;
    return mx - mn > 3;
}

inline uint32_t mxsq_count_wide(const uint8_t* s, int rows, int K) {
    const int nb = K >> 5;
    uint32_t w = 0;
    uint8_t mn;
    for (int r = 0; r < rows; ++r) w += mxsq_row_wide(s + (size_t)r * (size_t)nb, nb, &mn) ? 1u : 0u;
    return w;
}

inline uint32_t mxsq_pack(const uint8_t* s, int rows, int K, uint8_t* dst) {
    const int nb = K >> 5, cb = K >> 7;
    uint8_t* codes = dst + 2 * (size_t)rows;
    uint8_t* wide = codes + (size_t)rows * (size_t)cb;
    std::memset(codes, 0, (size_t)rows * (size_t)cb);
    uint32_t nw = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* p = s + (size_t)r * (size_t)nb;
        uint8_t mn;
        uint32_t h;
        if (mxsq_row_wide(p, nb, &mn)) {
            std::memcpy(wide + (size_t)nw * (size_t)nb, p, (size_t)nb);
            h = 0x8000u | nw++;
        } else {
            h = mn;
            uint8_t* c = codes + (size_t)r * (size_t)cb;
            for (int b = 0; b < nb; ++b) c[b >> 2] |= (uint8_t)((p[b] - mn) << (2 * (b & 3)));
        }
        dst[2 * r] = (uint8_t)h;
        dst[2 * r + 1] = (uint8_t)(h >> 8);
    }
    const size_t used = 2 * (size_t)rows + (size_t)rows * (size_t)cb + (size_t)nw * (size_t)nb;
    std::memset(dst + used, 0, mxsq_scale_bytes((uint32_t)rows, (uint32_t)K, nw) - used);
    return nw;
}

// C_MXFP4_SQ3 scales: [B u8][n2 u16][pad][hdr u8/row: mode<<6 | base-B][T1: K/256 B/row, 1-bit codes or u16 index][T2: 2-bit rows][T3: raw rows][pad 64]
NCX_MXSQ_FN uint32_t mxs3_bytes(uint32_t R, uint32_t K, uint32_t n2, uint32_t n3) {
    return (4u + R + R * (K >> 8) + n2 * (K >> 7) + n3 * (K >> 5) + 63u) & ~63u;
}

NCX_MXSQ_FN int mxs3_exp(const uint8_t* sq, int R, int K, int row, int blk) {
    const uint8_t* t1 = sq + 4 + R;
    const uint32_t h = sq[4 + row];
    const uint8_t* slot = t1 + (size_t)row * (size_t)(K >> 8);
    if ((h >> 6) == 0) return (int)sq[0] + (int)(h & 63u) + ((slot[blk >> 3] >> (blk & 7)) & 1);
    const uint32_t idx = (uint32_t)slot[0] | ((uint32_t)slot[1] << 8);
    const uint8_t* t2 = t1 + (size_t)R * (size_t)(K >> 8);
    if ((h >> 6) == 1) return (int)sq[0] + (int)(h & 63u) + ((t2[(size_t)idx * (size_t)(K >> 7) + (size_t)(blk >> 2)] >> (2 * (blk & 3))) & 3);
    const uint32_t n2 = (uint32_t)sq[1] | ((uint32_t)sq[2] << 8);
    return t2[(size_t)n2 * (size_t)(K >> 7) + (size_t)idx * (size_t)(K >> 5) + (size_t)blk];
}

inline bool mxs3_plan(const uint8_t* s, int R, int K, uint32_t* n2, uint32_t* n3) {
    const int nb = K >> 5;
    int B = 255;
    for (size_t i = 0; i < (size_t)R * nb; ++i) B = s[i] < B ? s[i] : B;
    *n2 = *n3 = 0;
    for (int r = 0; r < R; ++r) {
        uint8_t mn;
        const uint8_t* p = s + (size_t)r * nb;
        if (mxsq_row_wide(p, nb, &mn)) { ++*n3; continue; }
        if (mn - B > 63) return false;
        uint8_t mx = p[0];
        for (int b = 1; b < nb; ++b) mx = p[b] > mx ? p[b] : mx;
        if (mx - mn > 1) ++*n2;
    }
    return *n2 < 65536 && *n3 < 65536;
}

inline uint32_t mxs3_pack(const uint8_t* s, int R, int K, uint8_t* dst) {
    const int nb = K >> 5, c1 = K >> 8, c2 = K >> 7;
    uint32_t n2, n3;
    mxs3_plan(s, R, K, &n2, &n3);
    const uint32_t total = mxs3_bytes((uint32_t)R, (uint32_t)K, n2, n3);
    std::memset(dst, 0, total);
    int B = 255;
    for (size_t i = 0; i < (size_t)R * nb; ++i) B = s[i] < B ? s[i] : B;
    dst[0] = (uint8_t)B;
    dst[1] = (uint8_t)n2;
    dst[2] = (uint8_t)(n2 >> 8);
    uint8_t* t1 = dst + 4 + R;
    uint8_t* t2 = t1 + (size_t)R * c1;
    uint8_t* t3 = t2 + (size_t)n2 * c2;
    uint32_t i2 = 0, i3 = 0;
    for (int r = 0; r < R; ++r) {
        const uint8_t* p = s + (size_t)r * nb;
        uint8_t* slot = t1 + (size_t)r * c1;
        uint8_t mn;
        if (mxsq_row_wide(p, nb, &mn)) {
            dst[4 + r] = 2u << 6;
            slot[0] = (uint8_t)i3;
            slot[1] = (uint8_t)(i3 >> 8);
            std::memcpy(t3 + (size_t)i3++ * nb, p, (size_t)nb);
            continue;
        }
        uint8_t mx = p[0];
        for (int b = 1; b < nb; ++b) mx = p[b] > mx ? p[b] : mx;
        if (mx - mn <= 1) {
            dst[4 + r] = (uint8_t)(mn - B);
            for (int b = 0; b < nb; ++b) slot[b >> 3] |= (uint8_t)((p[b] - mn) << (b & 7));
        } else {
            dst[4 + r] = (uint8_t)((1u << 6) | (uint32_t)(mn - B));
            slot[0] = (uint8_t)i2;
            slot[1] = (uint8_t)(i2 >> 8);
            uint8_t* c = t2 + (size_t)i2++ * c2;
            for (int b = 0; b < nb; ++b) c[b >> 2] |= (uint8_t)((p[b] - mn) << (2 * (b & 3)));
        }
    }
    return total;
}

struct MxsqLut8 {
    uint64_t v[256];
    constexpr MxsqLut8() : v() {
        for (int i = 0; i < 256; ++i)
            for (int k = 0; k < 8; ++k) v[i] |= (uint64_t)((i >> k) & 1) << (8 * k);
    }
};
inline constexpr MxsqLut8 kMxsqLut8{};

inline void mxs3_expand_rows(const uint8_t* sq, int R, int K, int r0, int n, uint8_t* out) {
    const int nb = K >> 5, c1 = K >> 8, c2 = K >> 7;
    const uint8_t* t1 = sq + 4 + R;
    const uint8_t* t2 = t1 + (size_t)R * c1;
    const uint8_t* t3 = t2 + (size_t)((uint32_t)sq[1] | ((uint32_t)sq[2] << 8)) * c2;
    for (int i = 0; i < n; ++i) {
        const int r = r0 + i;
        const uint32_t h = sq[4 + r];
        const uint32_t base = (uint32_t)sq[0] + (h & 63u);
        const uint8_t* slot = t1 + (size_t)r * c1;
        uint8_t* o = out + (size_t)i * nb;
        if ((h >> 6) == 0) {
            const uint64_t bb = (uint64_t)base * 0x0101010101010101ull;
            for (int k = 0; k < c1; ++k) {
                const uint64_t v = kMxsqLut8.v[slot[k]] + bb;
                std::memcpy(o + 8 * k, &v, 8);
            }
            continue;
        }
        const uint32_t idx = (uint32_t)slot[0] | ((uint32_t)slot[1] << 8);
        if ((h >> 6) == 1) {
            const uint8_t* c = t2 + (size_t)idx * c2;
            const uint32_t bb = base * 0x01010101u;
            for (int k = 0; k < c2; ++k) {
                const uint32_t v = kMxsqLut.v[c[k]] + bb;
                std::memcpy(o + 4 * k, &v, 4);
            }
        } else {
            std::memcpy(o, t3 + (size_t)idx * nb, (size_t)nb);
        }
    }
}

// C_MXFP4_SQD (w1 only): u64 live bitmap[64] + u16 live-before prefix[64] (640 B), live rows' nibbles, C_MXFP4_SQ scales of the live rows
constexpr uint32_t MXD_MAP = 640;

inline int mxd_live_map(const uint8_t* w2nib, uint64_t* bm) {
    uint8_t live[4096] = {};
    for (int r = 0; r < 768; ++r) {
        const uint8_t* p = w2nib + (size_t)r * 2048;
        for (int c = 0; c < 2048; ++c) {
            live[2 * c] |= (uint8_t)(p[c] & 7u);
            live[2 * c + 1] |= (uint8_t)((p[c] >> 4) & 7u);
        }
    }
    int n = 0;
    for (int w = 0; w < 64; ++w) {
        uint64_t b = 0;
        for (int k = 0; k < 64; ++k)
            if (live[w * 64 + k]) b |= 1ull << k;
        bm[w] = b;
        n += __builtin_popcountll(b);
    }
    return n;
}

inline uint32_t mxd_count_wide(const uint8_t* w1, const uint64_t* bm) {
    uint32_t nw = 0;
    uint8_t mn;
    for (int r = 0; r < 4096; ++r)
        if ((bm[r >> 6] >> (r & 63)) & 1ull) nw += mxsq_row_wide(w1 + 4096u * 384u + (size_t)r * 24, 24, &mn) ? 1u : 0u;
    return nw;
}

inline uint32_t mxd_w1_bytes(int nlive, uint32_t nwide) { return MXD_MAP + (uint32_t)nlive * 384u + mxsq_scale_bytes((uint32_t)nlive, 768, nwide); }

inline int mxd_gather_scales(const uint8_t* w1, const uint64_t* bm, std::vector<uint8_t>& sc) {
    int n = 0;
    for (int w = 0; w < 64; ++w) n += __builtin_popcountll(bm[w]);
    sc.resize((size_t)n * 24);
    int s = 0;
    for (int r = 0; r < 4096; ++r)
        if ((bm[r >> 6] >> (r & 63)) & 1ull) std::memcpy(sc.data() + (size_t)s++ * 24, w1 + 4096u * 384u + (size_t)r * 24, 24);
    return n;
}

inline uint32_t mxd_pack_w1(const uint8_t* w1, const uint64_t* bm, uint8_t* dst, bool v3 = false) {
    uint16_t pf[64];
    int n = 0;
    for (int w = 0; w < 64; ++w) {
        pf[w] = (uint16_t)n;
        n += __builtin_popcountll(bm[w]);
    }
    std::memcpy(dst, bm, 512);
    std::memcpy(dst + 512, pf, 128);
    std::vector<uint8_t> sc((size_t)n * 24);
    int s = 0;
    for (int r = 0; r < 4096; ++r)
        if ((bm[r >> 6] >> (r & 63)) & 1ull) {
            std::memcpy(dst + MXD_MAP + (size_t)s * 384, w1 + (size_t)r * 384, 384);
            std::memcpy(sc.data() + (size_t)s * 24, w1 + 4096u * 384u + (size_t)r * 24, 24);
            ++s;
        }
    if (v3) return MXD_MAP + (uint32_t)n * 384u + mxs3_pack(sc.data(), n, 768, dst + MXD_MAP + (size_t)n * 384);
    const uint32_t nw = mxsq_pack(sc.data(), n, 768, dst + MXD_MAP + (size_t)n * 384);
    return mxd_w1_bytes(n, nw);
}

}  // namespace ncx
