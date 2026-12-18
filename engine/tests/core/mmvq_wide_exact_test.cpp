// tests/core/mmvq_wide_exact_test.cpp - GPU-free 0-ULP verification of STRATA_MMVQ_WIDE_EXACT=1
// (engine/include/strata/kernels/mmvq_wide_exact.hpp + native_mmvq_multi_kernel / s26ts::tsum<16>).
//
// 1. Contract & env parse: strict "1" parsing (rejects "2" and any other value -> 0), eligible dense GGML types
//    {8, 12, 13, 14, 23}, ROWS=1 policy, STRATA_VERIFY_MAX_T / MAX_NCOLS bounds, g_multi_exact requirement, SMEM &
//    tsum<16> formulas.
// 2. Bit-exact s26ts::tsum<16> (ROWS=1, NCOLS=9..16) vs warp_sum across wide-range non-associative floats, signed
//    zeros (-0.0f / +0.0f), subnormals, +-Inf, and NaNs.
// 3. Full kernel-level emulation of native_mmvq_multi_kernel for Q8_0 and Q6_K across NCOLS=9..16, ROWS=1,
//    TS=false & TS=true, aligned & small-K n_in, odd n_out (1, 3, 17, 255) with OOB write canaries, verifying
//    bit-for-bit equality against ncols=1 and stock chunked <=8 splits.
// 4. Negative controls: reversed warp reduction order triggers bit-mismatch detector; unguarded extra block write
//    triggers OOB canary detector.
#include "strata/kernels/mmvq_wide_exact.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);       \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
            ++g_fail;                                                       \
            if (g_fail > 20) std::exit(1);                                  \
        }                                                                   \
    } while (0)

inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline bool float_same_bits_or_nan(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return fbits(a) == fbits(b);
}

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t b = 0;
    if (exp == 0u) {
        if (mant == 0u) b = sign;
        else {
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            b = sign | (uint32_t(e + 127) << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 0x1fu) {
        b = sign | 0x7f800000u | (mant << 13);
    } else {
        b = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline uint16_t f32_to_fp16(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const uint32_t exp = (b >> 23) & 0xffu;
    const uint32_t mant = b & 0x007fffffu;
    if (exp == 0xffu) return uint16_t(sign | (mant ? (0x7e00u | (mant >> 13)) : 0x7c00u));
    const int u = int(exp) - 127;
    if (u > 15) return uint16_t(sign | 0x7c00u);
    if (u >= -14) {
        const uint32_t hm = mant >> 13, rem = mant & 0x1fffu;
        uint32_t r = sign | (uint32_t(u + 15) << 10) | hm;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) r += 1u;
        return uint16_t(r);
    }
    if (u < -25) return uint16_t(sign);
    const uint32_t sig = 0x00800000u | mant;
    const int sh = -1 - u;
    const uint32_t hm = sig >> sh, half = 1u << (sh - 1), rem = sig & ((1u << sh) - 1u);
    uint32_t r = sign | hm;
    if (rem > half || (rem == half && (hm & 1u))) r += 1u;
    return uint16_t(r);
}

inline int dp4a_host(int a, int b, int c) {
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = int8_t((uint32_t(a) >> (8 * i)) & 0xffu);
        const int8_t sb = int8_t((uint32_t(b) >> (8 * i)) & 0xffu);
        acc += int(sa) * int(sb);
    }
    return acc;
}

// ---- Host mirrors of warp_sum and s26ts::tsum<P> (s26_tsum.cuh) ----
constexpr int WARP = 32;
constexpr int WARPS = 4;

inline constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }
inline int tsum_token(int P, int lane) {
    const int L = log2c(P);
    int tok = 0;
    for (int b = 0; b < L; ++b) tok = (tok << 1) | ((lane >> (4 - b)) & 1);
    return tok;
}
inline int tsum_lane(int P, int tok) {
    const int L = log2c(P);
    int lane = 0;
    for (int b = 0; b < L; ++b) lane |= ((tok >> (L - 1 - b)) & 1) << (4 - b);
    return lane;
}

inline std::array<float, WARP> warp_sum_host(std::array<float, WARP> x) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        std::array<float, WARP> nxt{};
        for (int l = 0; l < WARP; ++l) nxt[l] = x[l] + x[l ^ offset];
        x = nxt;
    }
    return x;
}

template <int P>
inline std::array<float, WARP> tsum_host(std::array<std::array<float, P>, WARP> v) {
    int cnt = P;
    int off = 16;
    while (cnt > 1) {
        const int H = cnt / 2;
        std::array<std::array<float, P>, WARP> nxt = v;
        for (int lane = 0; lane < WARP; ++lane) {
            const bool hi = (lane & off) != 0;
            const int partner = lane ^ off;
            const bool phi = (partner & off) != 0;
            for (int j = 0; j < H; ++j) {
                const float keep = hi ? v[lane][j + H] : v[lane][j];
                const float psend = phi ? v[partner][j] : v[partner][j + H];
                nxt[lane][j] = keep + psend;
            }
        }
        v = nxt;
        cnt = H;
        off >>= 1;
    }
    std::array<float, WARP> cur{};
    for (int l = 0; l < WARP; ++l) cur[l] = v[l][0];
    while (off >= 1) {
        std::array<float, WARP> nxt{};
        for (int l = 0; l < WARP; ++l) nxt[l] = cur[l] + cur[l ^ off];
        cur = nxt;
        off >>= 1;
    }
    return cur;
}

// ---- 1. Contract & env parsing ----
void test_contract() {
    CHECK(k::mmvq_wide_exact_parse("1") == 1, "parse 1");
    const char* off[] = {nullptr, "", "0", "2", "01", "02", "3", "-1", "1 ", "2 ", "1x", "true", "yes"};
    for (const char* s : off) CHECK(k::mmvq_wide_exact_parse(s) == 0, "parse off [%s]", s ? s : "null");

    for (int t = 0; t <= 45; ++t) {
        const bool want = (t == 8 || t == 12 || t == 13 || t == 14 || t == 23);
        CHECK(k::mmvq_wide_exact_type_ok(t) == want, "type_ok(%d)", t);
        CHECK(k::mmvq_wide_exact_rows(0, t) == 0, "mode 0 -> 0");
        CHECK(k::mmvq_wide_exact_rows(1, t) == (want ? 1 : 0), "mode 1 rows(%d)", t);
        CHECK(k::mmvq_wide_exact_rows(2, t) == 0, "mode 2 rejected -> 0");
        CHECK(k::mmvq_wide_exact_rows(3, t) == 0, "mode 3 -> 0");
        CHECK(k::mmvq_wide_exact_rows(-1, t) == 0, "mode -1 -> 0");
    }
    for (int nc = 1; nc <= 20; ++nc) {
        CHECK(!k::mmvq_wide_exact_eligible(0, true, 8, nc, 16), "off always declined");
        CHECK(!k::mmvq_wide_exact_eligible(2, true, 8, nc, 16), "mode 2 always declined");
        CHECK(!k::mmvq_wide_exact_eligible(1, false, 8, nc, 16), "!multi_exact always declined");
        CHECK(!k::mmvq_wide_exact_eligible(1, true, 42, nc, 16), "Q2_0 declined");
        CHECK(!k::mmvq_wide_exact_eligible(1, true, 11, nc, 16), "Q3_K declined");
        CHECK(!k::mmvq_wide_exact_eligible(1, true, 8, nc, 8), "MAX_NCOLS=8 declined");
        CHECK(k::mmvq_wide_exact_eligible(1, true, 8, nc, 12) == (nc >= 9 && nc <= 12), "MAX_NCOLS=12 nc=%d", nc);
        CHECK(k::mmvq_wide_exact_eligible(1, true, 14, nc, 16) == (nc >= 9 && nc <= 16), "MAX_NCOLS=16 nc=%d", nc);
    }
    CHECK(k::mmvq_wide_exact_smem_bytes(16, 1) == 6144, "ROWS=1 NCOLS=16 SMEM == 6 KiB");
    CHECK(k::mmvq_wide_exact_smem_bytes(16) == 6144, "default ROWS=1 NCOLS=16 SMEM == 6 KiB");
    for (int nc = 9; nc <= 16; ++nc) {
        CHECK(k::mmvq_wide_exact_tsum_p(nc, 1) == 16, "ROWS=1 P==16");
        CHECK(k::mmvq_wide_exact_tsum_p(nc) == 16, "default ROWS=1 P==16");
    }
}

// ---- 2. Bit-exact s26ts::tsum<16> vs warp_sum ----
template <int P>
void test_tsum_exact_p() {
    std::array<bool, WARP> seen{};
    for (int tok = 0; tok < P; ++tok) {
        const int l = tsum_lane(P, tok);
        CHECK(l >= 0 && l < WARP, "lane in range");
        CHECK(!seen[l], "distinct output lanes");
        seen[l] = true;
        CHECK(tsum_token(P, l) == tok, "token/lane inverse P=%d tok=%d", P, tok);
    }
    std::mt19937 rng(20261214 + P);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> expd(-40, 40);

    auto run_case = [&](const std::array<std::array<float, P>, WARP>& in, const char* tag) {
        const auto got = tsum_host<P>(in);
        for (int tok = 0; tok < P; ++tok) {
            std::array<float, WARP> col{};
            for (int l = 0; l < WARP; ++l) col[l] = in[l][tok];
            const auto ref = warp_sum_host(col);
            const int out_lane = tsum_lane(P, tok);
            CHECK(float_same_bits_or_nan(got[out_lane], ref[0]),
                  "tsum<%d> bit mismatch (%s) tok=%d: got=0x%08x ref=0x%08x",
                  P, tag, tok, fbits(got[out_lane]), fbits(ref[0]));
            // Verify every lane carrying tok gets the same bits
            for (int l = 0; l < WARP; ++l) {
                if (tsum_token(P, l) == tok) {
                    CHECK(float_same_bits_or_nan(got[l], ref[l]),
                          "tsum<%d> lane %d mismatch (%s)", P, l, tag);
                }
            }
        }
    };

    // Random wide-magnitude non-associative floats (200 trials)
    for (int tr = 0; tr < 200; ++tr) {
        std::array<std::array<float, P>, WARP> in{};
        for (int l = 0; l < WARP; ++l)
            for (int k_ = 0; k_ < P; ++k_) in[l][k_] = std::ldexp(nd(rng), expd(rng));
        run_case(in, "wide-random");
    }
    // All -0.0f (must preserve -0.0f bit!)
    {
        std::array<std::array<float, P>, WARP> in{};
        for (int l = 0; l < WARP; ++l)
            for (int k_ = 0; k_ < P; ++k_) in[l][k_] = -0.0f;
        run_case(in, "all-neg-zero");
        const auto got = tsum_host<P>(in);
        for (int tok = 0; tok < P; ++tok) CHECK(fbits(got[tsum_lane(P, tok)]) == 0x80000000u, "-0.0 preserved");
    }
    // Mixed -0.0f and single +0.0f at every lane
    for (int pos = 0; pos < WARP; ++pos) {
        std::array<std::array<float, P>, WARP> in{};
        for (int l = 0; l < WARP; ++l)
            for (int k_ = 0; k_ < P; ++k_) in[l][k_] = (l == pos) ? +0.0f : -0.0f;
        run_case(in, "mixed-signed-zero");
    }
    // Subnormals, +-Inf, +Inf + -Inf (NaN), quiet NaN
    {
        std::array<std::array<float, P>, WARP> in{};
        const float specials[] = {
            std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
            1e-40f, -1e-40f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), 0.0f, -0.0f, 1.0f
        };
        for (int l = 0; l < WARP; ++l)
            for (int k_ = 0; k_ < P; ++k_)
                in[l][k_] = specials[(l * 3 + k_) % (sizeof(specials) / sizeof(specials[0]))];
        run_case(in, "subnormal-inf-nan");
    }
}

// ---- 3. Full kernel-level emulation of native_mmvq_multi_kernel (Q8_0 & Q6_K) ----
struct HostQ81Block {
    uint16_t d = 0, s = 0;
    int8_t qs[32] = {};
};
struct HostQ80Block {
    uint16_t d = 0;
    int8_t qs[32] = {};
};
struct HostQ6KBlock {
    uint8_t ql[128] = {};
    uint8_t qh[64] = {};
    int8_t scales[16] = {};
    uint16_t d = 0;
};

struct HostQ80Traits {
    using Block = HostQ80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;  // BPI = 32
    static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    static W load(const Block* w, int iqs) {
        W r{};
        for (int i = 0; i < 2; ++i) std::memcpy(&r.v[i], w->qs + 4 * (iqs + i), 4);
        r.d0 = fp16_to_f32(w->d);
        return r;
    }
    static float apply(const W& r, const HostQ81Block* x, int iqs) {
        int sumi = 0;
        for (int i = 0; i < 2; ++i) {
            int u = 0;
            std::memcpy(&u, x->qs + 4 * (iqs + i), 4);
            sumi = dp4a_host(r.v[i], u, sumi);
        }
        return r.d0 * fp16_to_f32(x->d) * float(sumi);
    }
};

struct HostQ6KTraits {
    using Block = HostQ6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;  // BPI = 4
    static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh, sc0, sc1; float d; int bq8_offset; };
    static W load(const Block* w, int iqs) {
        W r{};
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        std::memcpy(&r.vl, w->ql + 4 * iqs, 4);
        int vh_raw = 0;
        std::memcpy(&vh_raw, w->qh + 4 * (8 * (iqs / 16) + (iqs % 8)), 4);
        r.vh = vh_raw >> vh_shift;
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = fp16_to_f32(w->d);
        return r;
    }
    static float apply(const W& r, const HostQ81Block* x, int iqs) {
        int u[2];
        float d8[2];
        for (int i = 0; i < 2; ++i) {
            std::memcpy(&u[i], x[r.bq8_offset + 2 * i].qs + 4 * (iqs % 8), 4);
            d8[i] = fp16_to_f32(x[r.bq8_offset + 2 * i].d);
        }
        // Exact mirror of q6_q8_dot_sc (native_mmvq.cu): 2 sub-blocks (4 bytes each), 6-bit signed q - 32
        float sumf = 0.0f;
        const int sc[2] = {r.sc0, r.sc1};
        for (int sb = 0; sb < 2; ++sb) {
            const int vl4 = (r.vl >> (4 * sb)) & 0x0f0f0f0f;
            const int vh4 = ((r.vh >> (4 * sb)) & 0x03030303) << 4;
            int q6_packed = 0;
            for (int b = 0; b < 4; ++b) {
                const int q6 = (((vl4 >> (8 * b)) & 0x0f) | ((vh4 >> (8 * b)) & 0x30)) - 32;
                q6_packed |= (int(uint8_t(int8_t(q6))) << (8 * b));
            }
            const int dot = dp4a_host(q6_packed, u[sb], 0);
            sumf += d8[sb] * float(sc[sb] * dot);
        }
        return r.d * sumf;
    }
};

// Exact host mirror of native_mmvq_multi_kernel<F, NCOLS, WARPS=4, ROWS, TS, false>
template <typename F, int NCOLS, int ROWS, bool TS, bool REVERSE_WARPS_NEG = false, bool DROP_ROW_GUARD_NEG = false>
void emulate_multi(const typename F::Block* w, const HostQ81Block* x, float* y, int n_in, int n_out) {
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / 32;
    const int n_blocks = (n_out + ROWS - 1) / ROWS;
    for (int bxi = 0; bxi < n_blocks; ++bxi) {
        const int row0 = ROWS * bxi;
        float partial[WARPS][NCOLS][ROWS][WARP]{};
        for (int wy = 0; wy < WARPS; ++wy) {
            for (int wx = 0; wx < WARP; ++wx) {
                const int tid = WARP * wy + wx;
                float tmp[NCOLS][ROWS]{};
                int kbx = tid / F::T;
                // Mirror kPdlPrefetch first block peel + main loop (identical sequence of kbx!)
                for (; kbx < blocks_per_row; kbx += F::BPI) {
                    const int kby = kbx * F::KBY;
                    const int kqs = F::kqs(tid);
                    for (int i = 0; i < ROWS; ++i) {
                        if (row0 + i < n_out) {
                            const auto wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
                            for (int j = 0; j < NCOLS; ++j)
                                tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                        }
                    }
                }
                for (int j = 0; j < NCOLS; ++j)
                    for (int i = 0; i < ROWS; ++i) partial[wy][j][i][wx] = tmp[j][i];
            }
        }
        // Warp 0 reduction
        float w0[NCOLS][ROWS][WARP]{};
        for (int wx = 0; wx < WARP; ++wx) {
            for (int j = 0; j < NCOLS; ++j) {
                for (int i = 0; i < ROWS; ++i) {
                    float acc = REVERSE_WARPS_NEG ? partial[WARPS - 1][j][i][wx] : partial[0][j][i][wx];
                    if constexpr (REVERSE_WARPS_NEG) {
                        for (int l = WARPS - 2; l >= 0; --l) acc += partial[l][j][i][wx];
                    } else {
                        for (int l = 1; l < WARPS; ++l) acc += partial[l][j][i][wx];
                    }
                    w0[j][i][wx] = acc;
                }
            }
        }
        if constexpr (TS) {
            constexpr int V = NCOLS * ROWS;
            constexpr int P = k::mmvq_wide_exact_tsum_p(NCOLS, ROWS);
            std::array<std::array<float, P>, WARP> v{};
            for (int wx = 0; wx < WARP; ++wx) {
                for (int j = 0; j < NCOLS; ++j)
                    for (int i = 0; i < ROWS; ++i) v[wx][j * ROWS + i] = w0[j][i][wx];
                for (int kk = V; kk < P; ++kk) v[wx][kk] = 0.0f;
            }
            const auto sums = tsum_host<P>(v);
            for (int wx = 0; wx < WARP; ++wx) {
                const int kk = tsum_token(P, wx);
                const int j = kk / ROWS, i = kk % ROWS;
                if (wx == tsum_lane(P, kk) && kk < V && (DROP_ROW_GUARD_NEG || row0 + i < n_out))
                    y[std::size_t(j) * n_out + row0 + i] = sums[wx];
            }
        } else {
            for (int j = 0; j < NCOLS; ++j) {
                for (int i = 0; i < ROWS; ++i) {
                    std::array<float, WARP> lane_v{};
                    for (int wx = 0; wx < WARP; ++wx) lane_v[wx] = w0[j][i][wx];
                    const auto res = warp_sum_host(lane_v);
                    if (DROP_ROW_GUARD_NEG || row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = res[i];
                }
            }
        }
    }
}

template <typename F>
void emulate_chunked_le8(const typename F::Block* w, const HostQ81Block* x, float* y, int n_in, int n_out, int ncols) {
    const int x_stride = n_in / 32;
    int c0 = 0;
    while (c0 < ncols) {
        const int rem = ncols - c0;
        const int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
        const HostQ81Block* xc = x + std::size_t(c0) * x_stride;
        float* yc = y + std::size_t(c0) * n_out;
        switch (chunk) {
            case 2: emulate_multi<F, 2, 2, false>(w, xc, yc, n_in, n_out); break;
            case 3: emulate_multi<F, 3, 2, false>(w, xc, yc, n_in, n_out); break;
            case 4: emulate_multi<F, 4, 2, false>(w, xc, yc, n_in, n_out); break;
            case 5: emulate_multi<F, 5, 2, false>(w, xc, yc, n_in, n_out); break;
            case 6: emulate_multi<F, 6, 2, false>(w, xc, yc, n_in, n_out); break;
            case 7: emulate_multi<F, 7, 2, false>(w, xc, yc, n_in, n_out); break;
            case 8: emulate_multi<F, 8, 2, false>(w, xc, yc, n_in, n_out); break;
            default: std::abort();
        }
        c0 += chunk;
    }
}

template <typename F, int NCOLS>
void check_ncols_rows1(const typename F::Block* w, const HostQ81Block* x, int n_in, int n_out, const char* tag) {
    const std::size_t out_n = std::size_t(NCOLS) * std::size_t(n_out);
    constexpr float kCanary = -123456.75f;
    constexpr std::size_t kPad = 16;

    std::vector<float> ref_col1(out_n + kPad, kCanary);
    std::vector<float> ref_split(out_n + kPad, kCanary);
    std::vector<float> got_r1_f(out_n + kPad, kCanary);
    std::vector<float> got_r1_t(out_n + kPad, kCanary);

    const int x_stride = n_in / 32;
    for (int j = 0; j < NCOLS; ++j)
        emulate_multi<F, 1, 1, false>(w, x + std::size_t(j) * x_stride, ref_col1.data() + std::size_t(j) * n_out, n_in, n_out);
    emulate_chunked_le8<F>(w, x, ref_split.data(), n_in, n_out, NCOLS);
    emulate_multi<F, NCOLS, 1, false>(w, x, got_r1_f.data(), n_in, n_out);
    emulate_multi<F, NCOLS, 1, true>(w, x, got_r1_t.data(), n_in, n_out);

    for (std::size_t i = 0; i < out_n; ++i) {
        CHECK(float_same_bits_or_nan(ref_split[i], ref_col1[i]), "%s nc=%d split!=col1 at %zu", tag, NCOLS, i);
        CHECK(float_same_bits_or_nan(got_r1_f[i], ref_col1[i]), "%s nc=%d r1_f!=col1 at %zu", tag, NCOLS, i);
        CHECK(float_same_bits_or_nan(got_r1_t[i], ref_col1[i]), "%s nc=%d r1_t!=col1 at %zu", tag, NCOLS, i);
    }
    for (std::size_t p = 0; p < kPad; ++p) {
        CHECK(fbits(got_r1_f[out_n + p]) == fbits(kCanary), "%s nc=%d r1_f OOB canary", tag, NCOLS);
        CHECK(fbits(got_r1_t[out_n + p]) == fbits(kCanary), "%s nc=%d r1_t OOB canary", tag, NCOLS);
    }
}

template <typename F>
void run_ncols_sweep(const typename F::Block* w, const HostQ81Block* x, int n_in, int n_out, const char* tag) {
    check_ncols_rows1<F, 9>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 10>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 11>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 12>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 13>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 14>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 15>(w, x, n_in, n_out, tag);
    check_ncols_rows1<F, 16>(w, x, n_in, n_out, tag);
}

void test_q80_and_q6k_emulation() {
    std::mt19937 rng(2026121401u);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::normal_distribution<float> sdist(0.0f, 0.5f);

    auto make_x = [&](int n_in, int special_mode) {
        const int nb = n_in / 32;
        std::vector<HostQ81Block> x(std::size_t(16) * nb);
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (special_mode == 1) x[i].d = 0x8000u;  // -0.0f
            else if (special_mode == 2 && i % 11 == 0) x[i].d = 0x0001u;  // f16 subnormal
            else if (special_mode == 3 && i == 5) x[i].d = 0x7c00u;  // +Inf
            else if (special_mode == 3 && i == 17) x[i].d = 0x7e00u;  // NaN
            else x[i].d = f32_to_fp16(sdist(rng));
            for (int j = 0; j < 32; ++j) x[i].qs[j] = int8_t(qdist(rng));
        }
        return x;
    };

    // Q8_0: aligned (n_in=2048), small-K (n_in=256, 512), odd n_out (1, 3, 17, 255), plus special values
    const int q80_shapes[][2] = {{2048, 1}, {2048, 3}, {2048, 17}, {512, 5}, {256, 7}, {1024, 255}};
    for (const auto& sh : q80_shapes) {
        const int n_in = sh[0], n_out = sh[1];
        std::vector<HostQ80Block> w(std::size_t(n_out) * (n_in / 32));
        for (auto& blk : w) {
            blk.d = f32_to_fp16(sdist(rng));
            for (int j = 0; j < 32; ++j) blk.qs[j] = int8_t(qdist(rng));
        }
        const auto x = make_x(n_in, 0);
        run_ncols_sweep<HostQ80Traits>(w.data(), x.data(), n_in, n_out, "Q8_0");
    }
    // Q8_0 special values (-0.0f, subnormals, Inf/NaN)
    for (int sm = 1; sm <= 3; ++sm) {
        const int n_in = 1024, n_out = 5;
        std::vector<HostQ80Block> w(std::size_t(n_out) * (n_in / 32));
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i].d = (sm == 1) ? uint16_t(0x8000u) : f32_to_fp16(sdist(rng));
            for (int j = 0; j < 32; ++j) w[i].qs[j] = int8_t(qdist(rng));
        }
        const auto x = make_x(n_in, sm);
        run_ncols_sweep<HostQ80Traits>(w.data(), x.data(), n_in, n_out, "Q8_0-special");
    }

    // Q6_K: aligned (n_in=2048), small-K (n_in=512), odd n_out (1, 3, 17)
    const int q6k_shapes[][2] = {{2048, 1}, {2048, 3}, {2048, 17}, {512, 5}};
    for (const auto& sh : q6k_shapes) {
        const int n_in = sh[0], n_out = sh[1];
        std::vector<HostQ6KBlock> w(std::size_t(n_out) * (n_in / 256));
        for (auto& blk : w) {
            blk.d = f32_to_fp16(sdist(rng));
            for (int j = 0; j < 128; ++j) blk.ql[j] = uint8_t(rng() & 0xffu);
            for (int j = 0; j < 64; ++j) blk.qh[j] = uint8_t(rng() & 0xffu);
            for (int j = 0; j < 16; ++j) blk.scales[j] = int8_t(qdist(rng));
        }
        const auto x = make_x(n_in, 0);
        run_ncols_sweep<HostQ6KTraits>(w.data(), x.data(), n_in, n_out, "Q6_K");
    }

    // ---- 4. Explicit Negative Controls ----
    // Neg-1: reversing cross-warp reduction order (3,2,1,0 vs 0,1,2,3) MUST produce bit mismatches
    {
        const int n_in = 2048, n_out = 17;
        std::vector<HostQ80Block> w(std::size_t(n_out) * (n_in / 32));
        for (auto& blk : w) {
            blk.d = f32_to_fp16(std::ldexp(sdist(rng), int(rng() % 12) - 6));
            for (int j = 0; j < 32; ++j) blk.qs[j] = int8_t(qdist(rng));
        }
        const auto x = make_x(n_in, 0);
        std::vector<float> ref(std::size_t(16) * n_out), bad(std::size_t(16) * n_out);
        emulate_multi<HostQ80Traits, 16, 1, false, false>(w.data(), x.data(), ref.data(), n_in, n_out);
        emulate_multi<HostQ80Traits, 16, 1, false, true>(w.data(), x.data(), bad.data(), n_in, n_out);
        int diffs = 0;
        for (std::size_t i = 0; i < ref.size(); ++i)
            if (!float_same_bits_or_nan(ref[i], bad[i])) ++diffs;
        CHECK(diffs > 0, "negative control 1: reversed warp order must trigger bit-mismatch detector");
    }
    // Neg-2: dropping row0 + i < n_out guard on odd n_out=3 under multi-row chunking MUST corrupt OOB canary
    {
        const int n_in = 256, n_out = 3;
        std::vector<HostQ80Block> w(std::size_t(n_out) * (n_in / 32));
        const auto x = make_x(n_in, 0);
        constexpr float kCanary = -123456.75f;
        const std::size_t out_n = std::size_t(16) * n_out;
        std::vector<float> buf(out_n + 4, kCanary);
        emulate_multi<HostQ80Traits, 16, 2, true, false, true>(w.data(), x.data(), buf.data(), n_in, n_out);
        CHECK(fbits(buf[out_n]) != fbits(kCanary),
              "negative control 2: unguarded odd n_out must corrupt OOB canary");
    }
}

}  // namespace

int main() {
    test_contract();
    test_tsum_exact_p<16>();
    test_q80_and_q6k_emulation();
    if (g_fail) return 1;
    std::puts("PASS: mmvq_wide_exact_test (contract, mode=2 rejected, tsum<16> bit-exactness, Q8_0 & Q6_K NCOLS=9..16 ROWS=1 0-ULP, odd n_out, negative controls)");
    return 0;
}
