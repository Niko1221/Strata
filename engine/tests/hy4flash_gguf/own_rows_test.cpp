// Strata's own CPU row kernels (cpu/own_rows.hpp) against a float64 oracle written from FORMAT-SPEC.md and the activation
// rule of own/act_format.hpp.  No ggml, no model, no GPU.
//
//  1. the oracle's block decoders reproduce the golden vectors of the spec bit for bit (real Q4_K / Q6_K / Q8_0 blocks);
//  2. the half conversion is exact for every binary16 pattern;
//  3. for every tier this CPU has: the activation quantiser equals the reference quantize_act_block bit for bit; a row
//     of the golden blocks and of random and synthetic edge blocks is within 1e-5 * (sum |w a| + min-term magnitude + tiny)
//     of the float64 value; the tiers equal each other bit for bit; a token's row is the same alone and in a window of
//     any width, and in any row sub-range;
//  4. shape limits are rejected with a message.
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"

#include "own_rows_oracle.hpp"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace cpu = strata::hy4_flash::cpu;

static int g_fail = 0, g_checks = 0;
static void check(bool ok, const char* fmt, ...) {
    ++g_checks;
    char msg[300];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", msg);
    }
}

static bool same_bits(const void* a, const void* b, std::size_t n) { return std::memcmp(a, b, n) == 0; }

// ---- 1: golden vectors --------------------------------------------------------------------------------------------------
static std::vector<std::uint8_t> read_file(const std::string& path) {
    std::vector<std::uint8_t> v;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        std::uint8_t buf[4096];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) v.insert(v.end(), buf, buf + n);
        std::fclose(f);
    }
    return v;
}
static std::vector<double> read_expected(const std::string& path) {
    std::vector<double> v;
    if (FILE* f = std::fopen(path.c_str(), "r")) {
        char line[128];
        while (std::fgets(line, sizeof line, f)) v.push_back(std::strtod(line, nullptr));
        std::fclose(f);
    }
    return v;
}

struct Golden { const char* file; int type; };
static std::vector<std::pair<std::string, std::pair<int, std::vector<std::uint8_t>>>> g_golden;   // name -> (type, bytes)

static void test_golden() {
    const Golden list[] = {{"q4k_gate", rows::kTypeQ4_K}, {"q4k_down", rows::kTypeQ4_K}, {"q6k_down", rows::kTypeQ6_K},
                           {"q8_0_ffn", rows::kTypeQ8_0}, {"q8_0_embd", rows::kTypeQ8_0}};
    for (const Golden& g : list) {
        const std::string base = std::string(STRATA_FORMAT_VECTORS_DIR) + "/" + g.file;
        const auto bytes = read_file(base + ".bin");
        const auto want = read_expected(base + ".expected.txt");
        const std::size_t bb = rows::block_bytes(g.type);
        const int be = rows::block_elems(g.type);
        const bool shape = !bytes.empty() && bytes.size() % bb == 0 && want.size() == bytes.size() / bb * be;
        check(shape, "golden %s: file shape (%zu bytes, %zu values)", g.file, bytes.size(), want.size());
        if (!shape) continue;
        bool exact = true;
        std::vector<double> y(static_cast<std::size_t>(be));
        for (std::size_t b = 0; b < bytes.size() / bb; ++b) {
            dequant_block(g.type, bytes.data() + b * bb, y.data());
            for (int i = 0; i < be; ++i) exact &= y[i] == want[b * be + i];
        }
        check(exact, "golden %s: oracle decode equals the spec's float64 values exactly", g.file);
        g_golden.push_back({g.file, {g.type, bytes}});
    }
}

// ---- 2: half --------------------------------------------------------------------------------------------------------------
static void test_half() {
    bool ok = true;
    for (std::uint32_t h = 0; h < 65536; ++h) {
        if (((h >> 10) & 31) == 31) continue;   // inf / NaN: not in valid weights
        const float f = rows::half_to_float(static_cast<std::uint16_t>(h));
        ok &= static_cast<double>(f) == half_d(static_cast<std::uint16_t>(h));
    }
    check(ok, "half_to_float is exact for every finite binary16 (subnormals included)");

    // Exhaustive 256-byte scale check for MXFP4 (E8M0) and NVFP4 (UE4M3) via single-block dot with a.d=1, a.q[0]=1, w0=1 (nibble 1 -> kvalues_fp4[1]=1).
    const rows::Kernels& S = rows::scalar_kernels();
    ActBlock act2[2] = {};
    act2[0].d = 1.0f;
    act2[0].s = 1.0f;
    act2[0].q[0] = 1;
    const void* ap[1] = {act2};
    bool mx_ok = true, nv_ok = true;
    for (int raw = 0; raw < 256; ++raw) {
        std::uint8_t mxb[17] = {};
        mxb[0] = static_cast<std::uint8_t>(raw);
        mxb[1] = 0x01u;
        float out = 0.0f;
        float* op[1] = {&out};
        S.for_type(rows::kTypeMXFP4)(mxb, 17, 32, ap, 1, 0, 1, op);
        const float want = std::ldexp(0.5f, raw - 127);
        mx_ok &= same_bits(&out, &want, 4);

        std::uint8_t nvb[36] = {};
        nvb[0] = static_cast<std::uint8_t>(raw);
        nvb[4] = 0x01u;
        out = 0.0f;
        S.for_type(rows::kTypeNVFP4)(nvb, 36, 64, ap, 1, 0, 1, op);
        const int e = (raw >> 3) & 15, m = raw & 7;
        const float want_nv = (e == 0) ? (0.5f * std::ldexp(static_cast<float>(m), -9))
                            : (e == 15 && m == 7) ? 0.0f
                            : (0.5f * std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7));
        nv_ok &= same_bits(&out, &want_nv, 4);
    }
    check(mx_ok, "MXFP4 E8M0 scale bit-exact to ldexp(0.5f, e-127) for all 256 byte values");
    check(nv_ok, "NVFP4 UE4M3 scale bit-exact to 0.5*ldexp for all 256 byte values");
}

// ---- 3: per tier --------------------------------------------------------------------------------------------------------
struct Stats { double worst = 0; int rows = 0; };

static void quantiser_checks(const rows::Kernels& K, const char* name) {
    Rng r{777};
    bool eq = true;
    int blocks = 0;
    for (int fam = 0; fam < kFamilies; ++fam)
        for (const std::int64_t k : {32, 64, 1536}) {
            const auto x = make_act(k, r, fam);
            std::vector<ActBlock> got(static_cast<std::size_t>(k / 32)), want(got.size());
            K.quant(x.data(), k, got.data());
            for (std::int64_t b = 0; b < k / 32; ++b) own::quantize_act_block(x.data() + 32 * b, &want[b]);
            eq &= same_bits(got.data(), want.data(), got.size() * sizeof(ActBlock));
            blocks += static_cast<int>(k / 32);
        }
    check(eq, "tier %s: activation quantiser equals quantize_act_block bit for bit (%d blocks)", name, blocks);
    // an all-zero block, negative zeros, and a block below the flush threshold
    std::vector<float> z(96, 0.0f);
    z[3] = -0.0f;
    for (int i = 64; i < 96; ++i) z[i] = (i & 1) ? 1e-40f : -1e-40f;
    std::vector<ActBlock> a(3), s(3);
    K.quant(z.data(), 96, a.data());
    rows::scalar_kernels().quant(z.data(), 96, s.data());
    check(same_bits(a.data(), s.data(), sizeof(ActBlock) * 3) && a[0].d == 0 && a[0].s == 0 && a[2].d == 0,
          "tier %s: zero and tiny blocks give d = 0, s = 0, integers 0 (like the scalar tier)", name);
}

static double ue4m3_half_d(std::uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return 0.5 * std::ldexp(static_cast<double>(m), -9);
    if (e == 15 && m == 7) return 0.0;
    return 0.5 * std::ldexp(1.0 + static_cast<double>(m) / 8.0, e - 7);
}

static std::uint32_t le32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

static std::vector<std::uint8_t> make_row_ext(int type, std::int64_t k, Rng& r, int hstyle, int edge) {
    if (type == rows::kTypeQ8_0 || type == rows::kTypeQ4_K || type == rows::kTypeQ6_K)
        return make_row(type, k, r, hstyle, edge);
    const std::size_t bb = rows::block_bytes(type), nb = static_cast<std::size_t>(k / rows::block_elems(type));
    std::vector<std::uint8_t> row(nb * bb);
    for (std::size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row.data() + b * bb;
        for (std::size_t i = 0; i < bb; ++i) p[i] = static_cast<std::uint8_t>(r.next());
        if (edge == 1) std::memset(p, 0x00, bb);
        else if (edge == 2) std::memset(p, 0xFF, bb);
        else if (edge == 3) {
            for (std::size_t i = 0; i < bb; ++i) p[i] = (i & 1) ? 0xAAu : 0x55u;
        }
        const std::uint16_t d = make_half(r, hstyle + static_cast<int>(b));
        const std::uint16_t d2 = make_half(r, hstyle + static_cast<int>(b) + 3);
        auto put = [&](std::size_t at, std::uint16_t h) { p[at] = h & 255; p[at + 1] = h >> 8; };
        switch (type) {
            case rows::kTypeQ2_K:   put(80, d); put(82, d2); break;
            case rows::kTypeQ3_K:   put(108, d); break;
            case rows::kTypeQ5_K:   put(0, d); put(2, d2); break;
            case rows::kTypeIQ2_XXS:
            case rows::kTypeIQ2_XS:
            case rows::kTypeIQ2_S:
            case rows::kTypeIQ3_XXS:
            case rows::kTypeIQ3_S:
            case rows::kTypeIQ4_XS:
            case rows::kTypeQ1_0: put(0, d); break;
            case rows::kTypeMXFP4: {
                // Safe finite E8M0 exponents covering subnormals (0, 1), min normal (2), typical, and large.
                static constexpr std::uint8_t kSafeExp[6] = {127, 0, 1, 2, 140, 118};
                const int s = (hstyle + static_cast<int>(b)) % 6;
                p[0] = (s == 0) ? static_cast<std::uint8_t>(118 + (r.next() % 20)) : kSafeExp[s];
                break;
            }
            case rows::kTypeNVFP4: {
                // Cover normal, subnormal (e=0), 0x7F (special zero), high-bit-set (0x80|...), and max (0x7E).
                static constexpr std::uint8_t kEdgeSc[6] = {0x38, 0x05, 0x7F, 0xFF, 0x7E, 0xB8};
                for (int j = 0; j < 4; ++j) {
                    const int s = (hstyle + static_cast<int>(b) + j) % 6;
                    p[j] = (edge == 0 && s == 0) ? static_cast<std::uint8_t>(r.next()) : kEdgeSc[s];
                }
                break;
            }
            default: break;
        }
    }
    return row;
}

static double oracle_dot_ext(int type, const std::uint8_t* row, std::int64_t k, const ActBlock* a, double* mag) {
    if (type == rows::kTypeQ8_0 || type == rows::kTypeQ4_K || type == rows::kTypeQ6_K)
        return oracle_dot(type, row, k, a, mag);
    double sum = 0.0, m = 0.0;
    const int be = rows::block_elems(type);
    const std::size_t bb = rows::block_bytes(type);
    const std::uint64_t* g_iq2xxs = rows::tables::iq2xxs_grid();
    const std::uint64_t* g_iq2xs = rows::tables::iq2xs_grid();
    const std::uint64_t* g_iq2s = rows::tables::iq2s_grid();
    const std::uint32_t* g_iq3xxs = rows::tables::iq3xxs_grid();
    const std::uint32_t* g_iq3s = rows::tables::iq3s_grid();
    const std::uint8_t* ksigns = rows::tables::ksigns_iq2xs();
    const std::int8_t* kiq4 = rows::tables::kvalues_iq4nl();
    const std::int8_t* kfp4 = rows::tables::kvalues_fp4();

    for (std::int64_t blk = 0; blk < k / be; ++blk) {
        const std::uint8_t* b = row + static_cast<std::size_t>(blk) * bb;
        if (type == rows::kTypeIQ2_S) {
            const double d = half_d(le16(b));
            const std::uint8_t *qs = b + 2, *signs = b + 34, *qh = b + 66, *scales = b + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const double db0 = d * (0.5 + (scales[ib] & 0x0Fu)) * 0.25;
                const double db1 = d * (0.5 + (scales[ib] >> 4)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const int idx = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
                    const std::uint64_t g64 = g_iq2s[idx];
                    const std::uint8_t sn = signs[4 * ib + l];
                    const double sc = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const double w = sc * static_cast<double>((g64 >> (8 * j)) & 0xFFu) * (((sn >> j) & 1u) ? -1.0 : 1.0);
                        const double t = w * (static_cast<double>(x.d) * x.q[8 * l + j]);
                        sum += t;
                        m += std::fabs(t);
                    }
                }
            }
        } else if (type == rows::kTypeIQ3_S) {
            const double d = half_d(le16(b));
            const std::uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const int sc_nib = (ib & 1) ? (scales[ib >> 1] >> 4) : (scales[ib >> 1] & 0x0Fu);
                const double db = d * (1.0 + 2.0 * sc_nib);
                for (int l = 0; l < 4; ++l) {
                    const int idx1 = qs[8 * ib + 2 * l] | ((qh[ib] << (8 - 2 * l)) & 0x100);
                    const int idx2 = qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 0x100);
                    const std::uint32_t g1 = g_iq3s[idx1], g2 = g_iq3s[idx2];
                    const std::uint8_t sn = signs[4 * ib + l];
                    for (int j = 0; j < 4; ++j) {
                        const double w1 = db * static_cast<double>((g1 >> (8 * j)) & 0xFFu) * (((sn >> j) & 1u) ? -1.0 : 1.0);
                        const double w2 = db * static_cast<double>((g2 >> (8 * j)) & 0xFFu) * (((sn >> (4 + j)) & 1u) ? -1.0 : 1.0);
                        const double t1 = w1 * (static_cast<double>(x.d) * x.q[8 * l + j]);
                        const double t2 = w2 * (static_cast<double>(x.d) * x.q[8 * l + 4 + j]);
                        sum += t1 + t2;
                        m += std::fabs(t1) + std::fabs(t2);
                    }
                }
            }
        } else if (type == rows::kTypeIQ3_XXS) {
            const double d = half_d(le16(b));
            const std::uint8_t *qs = b + 2, *sas = b + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const std::uint32_t aux32 = le32(sas + 4 * ib);
                const double db = d * (0.5 + static_cast<double>(aux32 >> 28)) * 0.5;
                for (int l = 0; l < 4; ++l) {
                    const std::uint32_t g1 = g_iq3xxs[qs[8 * ib + 2 * l]];
                    const std::uint32_t g2 = g_iq3xxs[qs[8 * ib + 2 * l + 1]];
                    const std::uint8_t sn = ksigns[(aux32 >> (7 * l)) & 127u];
                    for (int j = 0; j < 4; ++j) {
                        const double w1 = db * static_cast<double>((g1 >> (8 * j)) & 0xFFu) * (((sn >> j) & 1u) ? -1.0 : 1.0);
                        const double w2 = db * static_cast<double>((g2 >> (8 * j)) & 0xFFu) * (((sn >> (4 + j)) & 1u) ? -1.0 : 1.0);
                        const double t1 = w1 * (static_cast<double>(x.d) * x.q[8 * l + j]);
                        const double t2 = w2 * (static_cast<double>(x.d) * x.q[8 * l + 4 + j]);
                        sum += t1 + t2;
                        m += std::fabs(t1) + std::fabs(t2);
                    }
                }
            }
        } else if (type == rows::kTypeIQ4_XS) {
            const double d = half_d(le16(b));
            const std::uint16_t sh = le16(b + 2);
            const std::uint8_t *sl = b + 4, *qs = b + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) | (((sh >> (2 * ib)) & 3u) << 4);
                const double dl = d * static_cast<double>(ls - 32);
                const std::uint8_t* q = qs + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    const double t0 = dl * kiq4[q[j] & 0x0Fu] * (static_cast<double>(x.d) * x.q[j]);
                    const double t1 = dl * kiq4[q[j] >> 4] * (static_cast<double>(x.d) * x.q[j + 16]);
                    sum += t0 + t1;
                    m += std::fabs(t0) + std::fabs(t1);
                }
            }
        } else if (type == rows::kTypeIQ2_XXS) {
            const double d = half_d(le16(b));
            const std::uint8_t* qs = b + 2;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const std::uint32_t aux0 = le32(qs + 8 * ib), aux1 = le32(qs + 8 * ib + 4);
                const double db = d * (0.5 + static_cast<double>(aux1 >> 28)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const std::uint64_t g64 = g_iq2xxs[(aux0 >> (8 * l)) & 0xFFu];
                    const std::uint8_t sn = ksigns[(aux1 >> (7 * l)) & 127u];
                    for (int j = 0; j < 8; ++j) {
                        const double w = db * static_cast<double>((g64 >> (8 * j)) & 0xFFu) * (((sn >> j) & 1u) ? -1.0 : 1.0);
                        const double t = w * (static_cast<double>(x.d) * x.q[8 * l + j]);
                        sum += t;
                        m += std::fabs(t);
                    }
                }
            }
        } else if (type == rows::kTypeIQ2_XS) {
            const double d = half_d(le16(b));
            const std::uint8_t *qs = b + 2, *scales = b + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const double db0 = d * (0.5 + (scales[ib] & 0x0Fu)) * 0.25;
                const double db1 = d * (0.5 + (scales[ib] >> 4)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const std::uint16_t q16 = le16(qs + 8 * ib + 2 * l);
                    const std::uint64_t g64 = g_iq2xs[q16 & 511u];
                    const std::uint8_t sn = ksigns[q16 >> 9];
                    const double sc = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j) {
                        const double w = sc * static_cast<double>((g64 >> (8 * j)) & 0xFFu) * (((sn >> j) & 1u) ? -1.0 : 1.0);
                        const double t = w * (static_cast<double>(x.d) * x.q[8 * l + j]);
                        sum += t;
                        m += std::fabs(t);
                    }
                }
            }
        } else if (type == rows::kTypeQ2_K) {
            const std::uint8_t *sc = b, *qs = b + 16;
            const double d = half_d(le16(b + 80)), dmin = half_d(le16(b + 82));
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const int n128 = ib >> 2, sub = ib & 3;
                const std::uint8_t* q = qs + 32 * n128;
                const int sc0 = sc[2 * ib] & 0x0Fu, m0 = sc[2 * ib] >> 4;
                const int sc1 = sc[2 * ib + 1] & 0x0Fu, m1 = sc[2 * ib + 1] >> 4;
                double s0 = 0, s1 = 0, qsum0 = 0, qsum1 = 0, wa = 0;
                for (int l = 0; l < 16; ++l) {
                    const int q0 = (q[l] >> (2 * sub)) & 3;
                    const int q1 = (q[l + 16] >> (2 * sub)) & 3;
                    s0 += q0 * x.q[l];
                    s1 += q1 * x.q[l + 16];
                    qsum0 += x.q[l];
                    qsum1 += x.q[l + 16];
                    wa += std::fabs((d * sc0 * q0 - dmin * m0) * (static_cast<double>(x.d) * x.q[l]));
                    wa += std::fabs((d * sc1 * q1 - dmin * m1) * (static_cast<double>(x.d) * x.q[l + 16]));
                }
                const double pos = d * static_cast<double>(x.d) * (s0 * sc0 + s1 * sc1);
                const double mint = dmin * static_cast<double>(x.d) * (qsum0 * m0 + qsum1 * m1);
                sum += pos - mint;
                m += wa + std::fabs(pos) + std::fabs(mint);
            }
        } else if (type == rows::kTypeQ3_K) {
            const std::uint8_t *hm = b, *qs = b + 32;
            std::uint32_t aux[4] = {le32(b + 96), le32(b + 100), le32(b + 104), 0};
            const std::uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu, tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const std::int8_t* scales = reinterpret_cast<const std::int8_t*>(aux);
            const double d_all = half_d(le16(b + 108));
            for (int ib = 0; ib < 8; ++ib) {
                const ActBlock& x = a[blk * 8 + ib];
                const int n128 = ib >> 2, sub = ib & 3;
                const std::uint8_t* q = qs + 32 * n128;
                const std::uint8_t mask = static_cast<std::uint8_t>(1u << (4 * n128 + sub));
                const int sc0 = scales[2 * ib] - 32, sc1 = scales[2 * ib + 1] - 32;
                for (int l = 0; l < 16; ++l) {
                    const int w0 = ((q[l] >> (2 * sub)) & 3) - ((hm[l] & mask) ? 0 : 4);
                    const int w1 = ((q[l + 16] >> (2 * sub)) & 3) - ((hm[l + 16] & mask) ? 0 : 4);
                    const double t0 = d_all * sc0 * w0 * (static_cast<double>(x.d) * x.q[l]);
                    const double t1 = d_all * sc1 * w1 * (static_cast<double>(x.d) * x.q[l + 16]);
                    sum += t0 + t1;
                    m += std::fabs(t0) + std::fabs(t1);
                }
            }
        } else if (type == rows::kTypeQ5_K) {
            const double d = half_d(le16(b)), dmin = half_d(le16(b + 2));
            const std::uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
            for (int j = 0; j < 8; ++j) {
                int s, mn;
                if (j < 4) { s = sc[j] & 63; mn = sc[j + 4] & 63; }
                else { s = (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4); mn = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                const int g = j >> 1, hh = j & 1;
                const std::uint8_t hm = static_cast<std::uint8_t>(1u << j);
                const ActBlock& x = a[blk * 8 + j];
                double isum = 0, wa = 0;
                for (int l = 0; l < 32; ++l) {
                    const int qb = hh ? (ql[32 * g + l] >> 4) : (ql[32 * g + l] & 15);
                    const int qv = qb + ((qh[l] & hm) ? 16 : 0);
                    isum += static_cast<double>(qv) * x.q[l];
                    const double w = d * s * qv - dmin * mn;
                    wa += std::fabs(w * (static_cast<double>(x.d) * x.q[l]));
                }
                const double mint = dmin * mn * act_sum_term(x);
                sum += d * s * x.d * isum - mint;
                m += wa + std::fabs(mint);
            }
        } else if (type == rows::kTypeMXFP4) {
            const double d = std::ldexp(0.5, static_cast<int>(b[0]) - 127);
            const ActBlock& x = a[blk];
            for (int j = 0; j < 16; ++j) {
                const double t0 = d * kfp4[b[1 + j] & 0x0Fu] * (static_cast<double>(x.d) * x.q[j]);
                const double t1 = d * kfp4[b[1 + j] >> 4] * (static_cast<double>(x.d) * x.q[j + 16]);
                sum += t0 + t1;
                m += std::fabs(t0) + std::fabs(t1);
            }
        } else if (type == rows::kTypeNVFP4) {
            const std::uint8_t *ds = b, *qs = b + 4;
            for (int h = 0; h < 2; ++h) {
                const double d0 = ue4m3_half_d(ds[2 * h]), d1 = ue4m3_half_d(ds[2 * h + 1]);
                const std::uint8_t* q = qs + 16 * h;
                const ActBlock& x = a[blk * 2 + h];
                for (int j = 0; j < 8; ++j) {
                    const double t0 = d0 * kfp4[q[j] & 0x0Fu] * (static_cast<double>(x.d) * x.q[j]);
                    const double t1 = d0 * kfp4[q[j] >> 4] * (static_cast<double>(x.d) * x.q[j + 8]);
                    const double t2 = d1 * kfp4[q[j + 8] & 0x0Fu] * (static_cast<double>(x.d) * x.q[j + 16]);
                    const double t3 = d1 * kfp4[q[j + 8] >> 4] * (static_cast<double>(x.d) * x.q[j + 24]);
                    sum += t0 + t1 + t2 + t3;
                    m += std::fabs(t0) + std::fabs(t1) + std::fabs(t2) + std::fabs(t3);
                }
            }
        } else if (type == rows::kTypeQ1_0) {
            const double d = half_d(le16(b));
            for (int g = 0; g < 4; ++g) {
                const ActBlock& x = a[blk * 4 + g];
                for (int l = 0; l < 32; ++l) {
                    const int bit = (b[2 + g * 4 + (l >> 3)] >> (l & 7)) & 1;
                    const double t = (bit ? d : -d) * (static_cast<double>(x.d) * x.q[l]);
                    sum += t;
                    m += std::fabs(t);
                }
            }
        }
    }
    *mag = m;
    return sum;
}

static void row_checks(const rows::Kernels& K, const char* name, Stats& st) {
    const rows::Kernels& S = rows::scalar_kernels();
    Rng r{4242};
    const int types[] = {
        rows::kTypeQ4_K,    rows::kTypeQ6_K,    rows::kTypeQ8_0,
        rows::kTypeIQ2_S,   rows::kTypeIQ3_S,   rows::kTypeIQ4_XS,  rows::kTypeQ5_K,
        rows::kTypeIQ2_XXS, rows::kTypeIQ2_XS,  rows::kTypeIQ3_XXS, rows::kTypeQ2_K,
        rows::kTypeQ3_K,    rows::kTypeMXFP4,   rows::kTypeNVFP4,   rows::kTypeQ1_0,
    };
    for (const int type : types) {
        std::vector<std::int64_t> ks;
        if (type == rows::kTypeQ8_0) ks = {32, 96, 192, 288, 1536};
        else if (type == rows::kTypeMXFP4) ks = {32, 96, 1024, 1536};
        else if (type == rows::kTypeNVFP4) ks = {64, 192, 1536, 2112};
        else if (type == rows::kTypeQ1_0) ks = {128, 256, 384, 1536, 2048};
        else if (type == rows::kTypeQ4_K || type == rows::kTypeQ6_K) ks = {256, 1536, 2048};
        else ks = {256, 768, 1536, 2048};
        for (const std::int64_t k : ks) {
            const std::size_t rb = rows::row_bytes(type, k);
            constexpr int kRows = 15;
            for (int edge = 0; edge < 4; ++edge) {
                std::vector<std::uint8_t> w;
                for (int i = 0; i < kRows; ++i) {
                    const auto row = make_row_ext(type, k, r, i, edge);
                    w.insert(w.end(), row.begin(), row.end());
                }
                // activations: nt = 11 tokens of different families (more than one chunk of kMaxTokens)
                constexpr int kNt = 11;
                std::vector<std::vector<ActBlock>> act(kNt);
                std::vector<const void*> ap(kNt);
                for (int t = 0; t < kNt; ++t) {
                    const auto x = make_act(k, r, (t + edge) % kFamilies);
                    act[t].resize(static_cast<std::size_t>(k / 32));
                    S.quant(x.data(), k, act[t].data());
                    ap[t] = act[t].data();
                }
                std::vector<std::vector<float>> got(kNt, std::vector<float>(kRows)), want(kNt, std::vector<float>(kRows));
                std::vector<float*> gp(kNt), wp(kNt);
                for (int t = 0; t < kNt; ++t) { gp[t] = got[t].data(); wp[t] = want[t].data(); }
                const rows::DotRowsFn fn_k = K.for_type_tier(type);
                const rows::DotRowsFn fn_s = S.for_type_tier(type);
                check(fn_k != nullptr && fn_s != nullptr, "tier %s: for_type_tier(%d) is non-null", name, type);
                if (!fn_k || !fn_s) continue;
                fn_k(w.data(), rb, k, ap.data(), kNt, 0, kRows, gp.data());
                fn_s(w.data(), rb, k, ap.data(), kNt, 0, kRows, wp.data());
                bool tiers_equal = true, invariant = true, subrange = true;
                for (int t = 0; t < kNt; ++t) tiers_equal &= same_bits(got[t].data(), want[t].data(), kRows * 4);
                check(tiers_equal, "tier %s vs scalar: type %d K=%lld edge %d bitwise", name, type, static_cast<long long>(k), edge);
                // oracle bound
                for (int t = 0; t < kNt; ++t)
                    for (int i = 0; i < kRows; ++i) {
                        double mag = 0;
                        const double o = oracle_dot_ext(type, w.data() + i * rb, k, act[t].data(), &mag);
                        const double bound = 1e-5 * (mag + 1e-30);
                        const double e = std::fabs(static_cast<double>(got[t][i]) - o);
                        st.worst = std::fmax(st.worst, e / (mag + 1e-30));
                        ++st.rows;
                        if (!(e <= bound)) {
                            check(false, "tier %s type %d K=%lld edge %d token %d row %d: %g vs oracle %g (|err| %g > %g)", name, type,
                                  static_cast<long long>(k), edge, t, i, static_cast<double>(got[t][i]), o, e, bound);
                            goto next_config;
                        }
                    }
                check(true, "oracle");
                // window invariance: each token alone, and a row sub-range
                for (int t = 0; t < kNt; ++t) {
                    std::vector<float> one(kRows);
                    float* op[1] = {one.data()};
                    const void* a1[1] = {ap[t]};
                    fn_k(w.data(), rb, k, a1, 1, 0, kRows, op);
                    invariant &= same_bits(one.data(), got[t].data(), kRows * 4);
                }
                {
                    std::vector<float> sub(kRows, -1.0f);
                    float* op[1] = {sub.data()};
                    const void* a1[1] = {ap[3]};
                    fn_k(w.data(), rb, k, a1, 1, 5, 10, op);
                    for (int i = 5; i < 10; ++i) subrange &= same_bits(&sub[i], &got[3][i], 4);
                    for (int i = 0; i < kRows; ++i) if (i < 5 || i >= 10) subrange &= sub[i] == -1.0f;
                }
                check(invariant, "tier %s: type %d K=%lld edge %d token alone == token in a window of %d (memcmp)", name, type,
                      static_cast<long long>(k), edge, kNt);
                check(subrange, "tier %s: type %d K=%lld edge %d row sub-range matches and writes only its rows", name, type,
                      static_cast<long long>(k), edge);
            next_config:;
            }
        }
    }
    check(K.for_type(rows::kTypeIQ4_NL) != nullptr, "tier %s: for_type(IQ4_NL=20) dispatches scalar fallback", name);
    check(K.for_type(1) == nullptr, "tier %s: for_type(F16=1) returns nullptr", name);
    check(K.for_type(-1) == nullptr, "tier %s: for_type(-1) returns nullptr", name);
    check(K.for_type_tier(rows::kTypeIQ4_NL) == nullptr, "tier %s: for_type_tier(IQ4_NL=20) returns nullptr", name);
    // Opt-in gating check: without STRATA_HY4_FLASH_CPU_IQ_SIMD=1, for_type on PR #11407 formats dispatches to scalar.
    const bool simd_on = rows::iq_simd_enabled();
    for (const int t : {rows::kTypeIQ2_S, rows::kTypeIQ3_S, rows::kTypeIQ4_XS, rows::kTypeQ5_K, rows::kTypeMXFP4, rows::kTypeNVFP4}) {
        const rows::DotRowsFn want_fn = (K.tier == rows::Tier::Scalar || simd_on) ? K.for_type_tier(t) : S.for_type_tier(t);
        check(K.for_type(t) == want_fn, "tier %s: for_type(%d) matches opt-in IQ_SIMD=%d policy", name, t, simd_on ? 1 : 0);
    }
}

static void golden_rows(const rows::Kernels& K, const char* name, Stats& st) {
    Rng r{99};
    for (const auto& g : g_golden) {
        const int type = g.second.first;
        const auto& bytes = g.second.second;
        const std::int64_t k = static_cast<std::int64_t>(bytes.size() / rows::block_bytes(type)) * rows::block_elems(type);
        for (int fam = 0; fam < kFamilies; ++fam) {
            const auto x = make_act(k, r, fam);
            std::vector<ActBlock> a(static_cast<std::size_t>(k / 32));
            K.quant(x.data(), k, a.data());
            const void* ap[1] = {a.data()};
            float out = 0;
            float* op[1] = {&out};
            K.for_type(type)(bytes.data(), bytes.size(), k, ap, 1, 0, 1, op);
            double mag = 0;
            const double o = oracle_dot(type, bytes.data(), k, a.data(), &mag);
            const double e = std::fabs(static_cast<double>(out) - o);
            st.worst = std::fmax(st.worst, e / (mag + 1e-30));
            ++st.rows;
            check(e <= 1e-5 * (mag + 1e-30), "tier %s golden %s family %d: %g vs %g", name, g.first.c_str(), fam, static_cast<double>(out), o);
        }
    }
}

// ---- 4: limits ----------------------------------------------------------------------------------------------------------
static void test_limits() {
    cpu::NativeFmt f;
    std::string err;
    check(cpu::native_fmt(12, 14, 1536, 1536, f, err) && f.bytes == 1536u * 864 * 2 + 1536u * 1260 &&
              f.up_off == 1536u * 864 && f.down_off == 2 * f.up_off && f.act_bytes == 48 * 40 && f.h_bytes == 48 * 40,
          "native_fmt Q4_K/Q6_K 1536 x 1536 layout");
    check(cpu::native_fmt(8, 8, 1536, 1536, f, err) && f.gu_row == 48 * 34, "native_fmt Q8_0/Q8_0 layout");
    bool rejected = !cpu::native_fmt(12, 14, 1536, 1792, f, err);
    check(rejected && err.find("1792") != std::string::npos, "ff above 1536 rejected: %s", err.c_str());
    rejected = !cpu::native_fmt(12, 14, 1500, 1536, f, err);
    check(rejected && !err.empty(), "dim not a multiple of 256 rejected: %s", err.c_str());
    check(!cpu::native_fmt(12, 14, 1536, 1568, f, err) && !err.empty(), "ff not a multiple of 256 (K-quant down) rejected");
    check(cpu::native_fmt(8, 8, 1536, 1504, f, err), "Q8_0 widths need only multiples of 32");
    check(!cpu::native_fmt(8, 8, 1536, 1510, f, err), "Q8_0 width not a multiple of 32 rejected");
    check(cpu::native_fmt(13, 14, 1536, 1536, f, err) && f.gu_row == 6u * 176, "Q5_K/Q6_K plane accepted");
    check(cpu::native_fmt(22, 21, 1536, 1536, f, err) && f.gu_row == 6u * 82 && f.d_row == 6u * 110,
          "IQ2_S/IQ3_S plane accepted");
    check(cpu::native_fmt(22, 18, 21, 1536, 1536, f, err) && f.gu_type == 22 && f.effective_up_type() == 18 &&
              f.gu_row == 6u * 82 && f.effective_up_row() == 6u * 98 && f.d_row == 6u * 110 &&
              f.up_off == 1536u * 6u * 82 && f.down_off == f.up_off + 1536u * 6u * 98 &&
              f.bytes == f.down_off + 1536u * 6u * 110,
          "mixed IQ2_S/IQ3_XXS/IQ3_S plane accepted");
    // Exercise native_gu_rows with distinct gate and up quant types (IQ2_S gate + IQ3_XXS up).
    {
        cpu::NativeFmt mf{};
        std::string merr;
        const bool ok = cpu::native_fmt(22, 18, 21, 256, 256, mf, merr);
        check(ok, "mixed 256x256 native_fmt: %s", merr.c_str());
        if (ok) {
            Rng mr{1234};
            std::vector<std::uint8_t> blob(mf.bytes, 0);
            for (int r = 0; r < 256; ++r) {
                const auto gr = make_row_ext(22, 256, mr, r, 0);
                const auto ur = make_row_ext(18, 256, mr, r + 5, 0);
                std::memcpy(blob.data() + static_cast<std::size_t>(r) * mf.gu_row, gr.data(), mf.gu_row);
                std::memcpy(blob.data() + mf.up_off + static_cast<std::size_t>(r) * mf.up_row, ur.data(), mf.up_row);
            }
            const auto x = make_act(256, mr, 0);
            std::vector<ActBlock> act(8);
            cpu::native_quant_act(mf, x.data(), act.data());
            const void* ap[1] = {act.data()};
            std::vector<float> ff_out(256, 0.0f), g_ref(256, 0.0f), u_ref(256, 0.0f);
            float* fp[1] = {ff_out.data()};
            float* gp[1] = {g_ref.data()};
            float* up[1] = {u_ref.data()};
            cpu::native_gu_rows(mf, blob.data(), ap, 1, fp, 0, 256);
            rows::best().for_type(22)(blob.data(), mf.gu_row, 256, ap, 1, 0, 256, gp);
            rows::best().for_type(18)(blob.data() + mf.up_off, mf.up_row, 256, ap, 1, 0, 256, up);
            bool eq = true;
            for (int r = 0; r < 256; ++r) {
                volatile float want = (g_ref[r] / (1.0f + std::exp(-g_ref[r]))) * u_ref[r];
                eq &= std::fabs(ff_out[r] - want) <= 1e-4f * (std::fabs(want) + 1e-6f);
            }
            check(eq, "native_gu_rows mixed gate=IQ2_S up=IQ3_XXS matches separate gate/up dots");
        }
    }
    check(cpu::native_fmt(23, 13, 1536, 1536, f, err) && f.gu_row == 6u * 136 && f.d_row == 6u * 176,
          "IQ4_XS/Q5_K plane accepted");
    check(cpu::native_fmt(39, 40, 1536, 1536, f, err) && f.gu_row == 48u * 17 && f.d_row == 24u * 36,
          "MXFP4/NVFP4 plane accepted");
    check(cpu::native_fmt(41, 41, 1536, 1536, f, err) && f.gu_row == 12u * 18 && f.d_row == 12u * 18,
          "Q1_0 plane accepted");
    check(!cpu::native_fmt(41, 41, 1536, 1472, f, err), "Q1_0 width not a multiple of 128 rejected");
    check(!cpu::native_fmt(40, 40, 1536, 1504, f, err), "NVFP4 width not a multiple of 64 rejected");
    err.clear();
    check(cpu::native_fmt(20, 14, 1536, 1536, f, err) && f.gu_row == 48u * 18,
          "IQ4_NL/Q6_K plane accepted: %s", err.c_str());
    err.clear();
    check(!cpu::native_fmt(12, 1, 1536, 1536, f, err) && err.find("only Q4_K, Q6_K and Q8_0") == std::string::npos,
          "F16 down plane rejected with updated message: %s", err.c_str());
    rejected = !cpu::native_fmt(12, 14, 3328, 1536, f, err);
    check(rejected && err.find("buffers") != std::string::npos, "an activation over the pool buffers rejected: %s", err.c_str());
    check(!cpu::native_fmt(12, 14, 0, 1536, f, err), "zero dim rejected");
}

int main() {
    test_golden();
    test_half();
    const rows::Tier tiers[] = {rows::Tier::Scalar, rows::Tier::Avx2, rows::Tier::AvxVnni, rows::Tier::Vnni};
    const char* names[] = {"scalar", "avx2", "avxvnni", "vnni"};
    for (int i = 0; i < 4; ++i) {
        if (!rows::available(tiers[i])) {
            std::printf("SKIP tier %s (not available on this CPU or build)\n", names[i]);
            continue;
        }
        const rows::Kernels& K = rows::kernels(tiers[i]);
        Stats st;
        quantiser_checks(K, names[i]);
        row_checks(K, names[i], st);
        golden_rows(K, names[i], st);
        std::printf("TIER %s: %d row products vs float64, worst |err| / (sum|wa| + min term) = %.3g (bound 1e-5)\n", names[i],
                    st.rows, st.worst);
    }
    test_limits();
    std::printf("best tier on this CPU: %s\n", rows::best().name);
    std::printf("SUMMARY checks=%d fail=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
