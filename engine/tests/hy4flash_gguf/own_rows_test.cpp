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

static void row_checks(const rows::Kernels& K, const char* name, Stats& st) {
    const rows::Kernels& S = rows::scalar_kernels();
    Rng r{4242};
    const int types[] = {rows::kTypeQ4_K, rows::kTypeQ6_K, rows::kTypeQ8_0};
    for (const int type : types) {
        std::vector<std::int64_t> ks = type == rows::kTypeQ8_0 ? std::vector<std::int64_t>{32, 96, 192, 288, 1536}
                                                               : std::vector<std::int64_t>{256, 1536, 2048};
        for (const std::int64_t k : ks) {
            const std::size_t rb = rows::row_bytes(type, k);
            constexpr int kRows = 12;
            for (int edge = 0; edge < 4; ++edge) {
                std::vector<std::uint8_t> w;
                for (int i = 0; i < kRows; ++i) {
                    const auto row = make_row(type, k, r, i, edge);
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
                K.for_type(type)(w.data(), rb, k, ap.data(), kNt, 0, kRows, gp.data());
                S.for_type(type)(w.data(), rb, k, ap.data(), kNt, 0, kRows, wp.data());
                bool tiers_equal = true, invariant = true, subrange = true;
                for (int t = 0; t < kNt; ++t) tiers_equal &= same_bits(got[t].data(), want[t].data(), kRows * 4);
                check(tiers_equal, "tier %s vs scalar: type %d K=%lld edge %d bitwise", name, type, static_cast<long long>(k), edge);
                // oracle bound
                for (int t = 0; t < kNt; ++t)
                    for (int i = 0; i < kRows; ++i) {
                        double mag = 0;
                        const double o = oracle_dot(type, w.data() + i * rb, k, act[t].data(), &mag);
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
                    K.for_type(type)(w.data(), rb, k, a1, 1, 0, kRows, op);
                    invariant &= same_bits(one.data(), got[t].data(), kRows * 4);
                }
                {
                    std::vector<float> sub(kRows, -1.0f);
                    float* op[1] = {sub.data()};
                    const void* a1[1] = {ap[3]};
                    K.for_type(type)(w.data(), rb, k, a1, 1, 5, 9, op);
                    for (int i = 5; i < 9; ++i) subrange &= same_bits(&sub[i], &got[3][i], 4);
                    for (int i = 0; i < kRows; ++i) if (i < 5 || i >= 9) subrange &= sub[i] == -1.0f;
                }
                check(invariant, "tier %s: type %d K=%lld edge %d token alone == token in a window of %d (memcmp)", name, type,
                      static_cast<long long>(k), edge, kNt);
                check(subrange, "tier %s: type %d K=%lld edge %d row sub-range matches and writes only its rows", name, type,
                      static_cast<long long>(k), edge);
            next_config:;
            }
        }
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
    rejected = !cpu::native_fmt(13, 14, 1536, 1536, f, err);
    check(rejected && !err.empty(), "Q5_K plane rejected: %s", err.c_str());
    check(!cpu::native_fmt(12, 1, 1536, 1536, f, err), "F16 down plane rejected");
    rejected = !cpu::native_fmt(12, 14, 3328, 1536, f, err);
    check(rejected && err.find("buffers") != std::string::npos, "an activation over the pool buffers rejected: %s", err.c_str());
    check(!cpu::native_fmt(12, 14, 0, 1536, f, err), "zero dim rejected");
}

int main() {
    test_golden();
    test_half();
    const rows::Tier tiers[] = {rows::Tier::Scalar, rows::Tier::Avx2, rows::Tier::Vnni};
    const char* names[] = {"scalar", "avx2", "vnni"};
    for (int i = 0; i < 3; ++i) {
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
