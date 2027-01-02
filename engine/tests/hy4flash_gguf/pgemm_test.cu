// Strata's own prompt GEMM (src/hy4flash_gguf/pgemm): float64 oracle, format golden vectors, bit-identity tests.
//
//  1. FORMAT-SPEC golden vectors: the host dequantiser written from the spec reproduces the six real files bit for bit,
//     plus synthetic edge blocks (sc = m = 63, nibbles 0 / 15, Q6_K scales -128 / 127 and q = -32 / 31, subnormal and
//     maximal half d).
//  2. The device activation quantiser (rule E) produces the host reference's bytes, including the all-zero block and a
//     +/- tie at the maximum; quantize_scatter writes the plain call's bytes.
//  3. Products against the float64 semantics of rule E: max |kernel - oracle| <= 1e-5 * (sum |terms| + tiny) for dense
//     (n = 1), routed experts (n = 8..64, empty groups, row counts 1..300, permuted ids, strided / misaligned experts) and
//     grouped per-head shapes (K = 192 and 512), for Q4_K, Q6_K and Q8_0.
//  4. Bit identity: one row alone vs among others, every tile configuration and both integer paths (tensor core / dp4a),
//     two launches, shifted/strided weight layouts.
// `--bench` prints timings of 1024-token-chunk shapes (not part of ctest).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "pgemm/dense_gemm.hpp"
#include "pgemm/prompt_gemm.hpp"
#include "pgemm_ref.hpp"

namespace P = strata::hy4_flash::pgemm;
namespace own = strata::hy4_flash::own;
using pgref::Rng;

#ifndef STRATA_PGEMM_VECTORS
#define STRATA_PGEMM_VECTORS "format-vectors"
#endif

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) {                                                                   \
            std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);           \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

static const char* tname(int t) { return t == 8 ? "Q8_0" : (t == 12 ? "Q4_K" : (t == 41 ? "Q1_0" : "Q6_K")); }

// ------------------------------------------------------------------------------------------------ golden vectors

static void test_vectors() {
    std::printf("[1] FORMAT-SPEC golden vectors (host dequantiser, bit-exact float64)\n");
    struct V { const char* base; int type; };
    const V vs[] = {{"q4k_gate", 12}, {"q4k_down", 12}, {"q6k_down", 14}, {"q8_0_ffn", 8}, {"q8_0_embd", 8}};
    for (const V& v : vs) {
        std::vector<uint8_t> bin;
        std::vector<double> exp;
        const std::string dir = STRATA_PGEMM_VECTORS;
        if (!pgref::read_file(dir + "/" + v.base + ".bin", bin) || !pgref::read_doubles(dir + "/" + v.base + ".expected.txt", exp)) {
            check(false, std::string(v.base) + ": files readable from " + dir);
            continue;
        }
        const int nblk = static_cast<int>(bin.size() / pgref::block_bytes(v.type));
        std::vector<double> got;
        for (int b = 0; b < nblk; ++b) {
            double y[256];
            pgref::dequant_block(v.type, bin.data() + static_cast<size_t>(b) * pgref::block_bytes(v.type), y);
            got.insert(got.end(), y, y + pgref::block_elems(v.type));
        }
        bool same = got.size() == exp.size();
        size_t bad = 0;
        for (size_t i = 0; same && i < got.size(); ++i)
            if (std::memcmp(&got[i], &exp[i], 8) != 0 && !(got[i] == 0 && exp[i] == 0)) ++bad;
        check(same && bad == 0, std::string(v.base) + " (" + tname(v.type) + ", " + std::to_string(got.size()) + " values) == expected, " +
                                     std::to_string(bad) + " differ");
    }
    {
        std::vector<uint8_t> bin;
        std::vector<double> exp;
        const std::string dir = STRATA_PGEMM_VECTORS;
        bool ok = pgref::read_file(dir + "/bf16_out.bin", bin) && pgref::read_doubles(dir + "/bf16_out.expected.txt", exp) &&
                  exp.size() == bin.size() / 2;
        size_t bad = 0;
        for (size_t i = 0; ok && i < exp.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(pgref::rd16(bin.data() + 2 * i)) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            if (static_cast<double>(f) != exp[i]) ++bad;
        }
        check(ok && bad == 0, "bf16_out (BF16, 32 values) == expected");
    }
    // synthetic edge blocks, closed form
    {
        uint8_t b[144] = {};
        pgref::wr16(b, 0x3c00);
        pgref::wr16(b + 2, 0x3c00);
        std::memset(b + 4, 0xff, 12);
        std::memset(b + 16, 0xff, 128);
        double y[256];
        pgref::dequant_block(12, b, y);
        bool ok = true;
        for (int i = 0; i < 256; ++i) ok = ok && y[i] == 63.0 * 15 - 63.0;
        std::memset(b + 16, 0x00, 128);
        pgref::dequant_block(12, b, y);
        for (int i = 0; i < 256; ++i) ok = ok && y[i] == -63.0;
        check(ok, "Q4_K sc = m = 63, nibbles 15 and 0: 882 and -63");
    }
    {
        uint8_t b[210] = {};
        pgref::wr16(b + 208, 0x3c00);
        for (int i = 0; i < 16; ++i) b[192 + i] = (i & 1) ? 0x7f : 0x80;
        std::memset(b, 0xff, 128);
        std::memset(b + 128, 0xff, 64);
        double y[256];
        pgref::dequant_block(14, b, y);
        bool ok = true;
        for (int i = 0; i < 256; ++i) {
            const int s = (i / 128) * 8 + ((i % 128) / 32) * 2 + (i % 32) / 16;
            ok = ok && y[i] == ((s & 1) ? 127.0 * 31 : -128.0 * 31);
        }
        std::memset(b, 0, 192);
        pgref::dequant_block(14, b, y);
        for (int i = 0; i < 256; ++i) {
            const int s = (i / 128) * 8 + ((i % 128) / 32) * 2 + (i % 32) / 16;
            ok = ok && y[i] == ((s & 1) ? 127.0 * -32 : -128.0 * -32);
        }
        check(ok, "Q6_K scales -128 / 127 with q = 31 and q = -32");
    }
    {
        uint8_t b[34] = {};
        pgref::wr16(b, 0x0001);
        b[2] = 127;
        b[3] = 0x80;
        double y[32];
        pgref::dequant_block(8, b, y);
        bool ok = y[0] == 127.0 * std::ldexp(1.0, -24) && y[1] == -128.0 * std::ldexp(1.0, -24);
        pgref::wr16(b, 0x7bff);
        pgref::dequant_block(8, b, y);
        ok = ok && y[0] == 127.0 * 65504.0;
        check(ok, "Q8_0 subnormal half d (2^-24) and maximal half d (65504)");
    }
    {
        uint8_t b[18] = {};
        pgref::wr16(b, 0x3c00);
        for (int i = 0; i < 16; ++i) b[2 + i] = 0xAAu; // odd bits 1 (+1), even bits 0 (-1)
        double y[128];
        pgref::dequant_block(41, b, y);
        bool ok = true;
        for (int i = 0; i < 128; ++i) ok = ok && y[i] == ((i & 1) ? 1.0 : -1.0);
        pgref::wr16(b, 0x0001);
        pgref::dequant_block(41, b, y);
        ok = ok && y[0] == -std::ldexp(1.0, -24) && y[1] == std::ldexp(1.0, -24);
        check(ok, "Q1_0 sign bits (0xAA -> -1/+1) and subnormal half d (2^-24)");
    }
}

// ------------------------------------------------------------------------------------------------ helpers

template <class T>
static T* dup(const std::vector<T>& h) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 4)));
    if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(p);
}

static void gen_x(Rng& r, float* x, int64_t K, int mode, int64_t row) {
    // row scale spans 4 decades, a few outliers, whole zero blocks, a mean offset on some rows
    const double scale = std::pow(10.0, r.uni() * 4.0 - 2.0);
    const double mean = (row % 5 == 0) ? 2.0 * scale : 0.0;
    for (int64_t k = 0; k < K; ++k) {
        double u1 = std::max(r.uni(), 1e-12), u2 = r.uni();
        double g = std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2);
        double v = mean + scale * g;
        if (r.u() % 53 == 0) v *= 30.0;
        x[k] = static_cast<float>(v);
    }
    if (mode == 1) {
        // edge rows (cycled): zero row, tie at the maximum, tiny, huge, one-hot, constant
        switch (row % 6) {
            case 0: std::fill(x, x + K, 0.f); break;
            case 1:
                for (int64_t k = 0; k < K; ++k) x[k] = (k % 32 == 3) ? 2.5f : ((k % 32 == 17) ? -2.5f : x[k] * 0.01f);
                break;
            case 2: for (int64_t k = 0; k < K; ++k) x[k] *= 1e-28f; break;
            case 3: for (int64_t k = 0; k < K; ++k) x[k] *= 1e8f; break;
            case 4:
                for (int64_t k = 0; k < K; ++k) x[k] = (k % 32 == 31) ? 1.f : 0.f;
                break;
            default: std::fill(x, x + K, -0.75f); break;
        }
    }
    // some all-zero blocks anywhere
    for (int64_t b = 0; b < K / 32; ++b)
        if (r.u() % 37 == 0) std::fill(x + b * 32, x + b * 32 + 32, 0.f);
}

struct Case {
    std::string name;
    int type = 8;
    int n = 1;
    int64_t w_rows = 16, K = 256;
    std::vector<int> counts;
    int ld_pad = 0, w_off = 0, gap = 0;
    bool permute = true;
    int wmode = 0;   // 0 ordinary, 1 per-row styles (edge blocks)
    int xmode = 0;   // 0 ordinary, 1 edge rows
};

struct Data {
    Case c;
    size_t mbytes = 0, stride = 0;
    int64_t R = 0, ld = 0, max_rows = 0;
    std::vector<uint8_t> W;   // n matrices at `stride`
    std::vector<own::ActBlock> A;
    std::vector<int32_t> bounds, ids;
    uint8_t* dwbase = nullptr;
    const uint8_t* dw = nullptr;
    float* dx = nullptr;
    void* dxq = nullptr;
    int32_t *dbounds = nullptr, *dids = nullptr;
    float* ddst = nullptr;
    std::vector<float> X;
};

static const float kSentinel = 7.77e30f;

static void make_data(Data& d, const Case& c, uint64_t seed) {
    d.c = c;
    Rng r(seed);
    d.mbytes = P::matrix_bytes(c.type, c.w_rows, c.K);
    d.stride = d.mbytes + static_cast<size_t>(c.gap);
    d.W.assign(d.stride * static_cast<size_t>(c.n), 0);
    for (int z = 0; z < c.n; ++z) {
        std::vector<uint8_t> m;
        if (c.wmode == 0) {
            m = pgref::random_matrix(r, c.type, c.w_rows, c.K, 0);
        } else {
            m.resize(d.mbytes);
            const size_t rb = pgref::row_bytes(c.type, c.K);
            for (int64_t j = 0; j < c.w_rows; ++j) {
                std::vector<uint8_t> row = pgref::random_matrix(r, c.type, 1, c.K, static_cast<int>(j % 3));
                std::memcpy(m.data() + static_cast<size_t>(j) * rb, row.data(), rb);
            }
        }
        std::memcpy(d.W.data() + static_cast<size_t>(z) * d.stride, m.data(), d.mbytes);
    }
    d.bounds.assign(c.n + 1, 0);
    for (int z = 0; z < c.n; ++z) d.bounds[z + 1] = d.bounds[z] + c.counts[z];
    d.R = d.bounds[c.n];
    d.max_rows = *std::max_element(c.counts.begin(), c.counts.end());
    d.ids.resize(d.R);
    std::iota(d.ids.begin(), d.ids.end(), 0);
    if (c.permute) std::shuffle(d.ids.begin(), d.ids.end(), r.g);
    d.X.resize(static_cast<size_t>(d.R * c.K));
    for (int64_t i = 0; i < d.R; ++i) gen_x(r, &d.X[static_cast<size_t>(i * c.K)], c.K, c.xmode, i);
    d.A = pgref::quantize_rows(d.X.data(), nullptr, c.K, c.K, d.R);
    d.ld = c.w_rows + c.ld_pad;

    const size_t wbytes = static_cast<size_t>(c.w_off) + d.stride * static_cast<size_t>(c.n - 1) + d.mbytes;
    CK(cudaMalloc(reinterpret_cast<void**>(&d.dwbase), wbytes));
    CK(cudaMemset(d.dwbase, 0, wbytes));
    CK(cudaMemcpy(d.dwbase + c.w_off, d.W.data(), wbytes - c.w_off, cudaMemcpyHostToDevice));
    d.dw = d.dwbase + c.w_off;
    d.dx = dup(d.X);
    CK(cudaMalloc(&d.dxq, P::q8_bytes(d.R, c.K)));
    P::quantize(d.dx, nullptr, d.dxq, c.type, c.K, c.K, d.R, nullptr);
    d.dbounds = dup(d.bounds);
    d.dids = dup(d.ids);
    CK(cudaMalloc(reinterpret_cast<void**>(&d.ddst), static_cast<size_t>(d.R * d.ld) * 4));
    CK(cudaDeviceSynchronize());
}

static void free_data(Data& d) {
    cudaFree(d.dwbase);
    cudaFree(d.dx);
    cudaFree(d.dxq);
    cudaFree(d.dbounds);
    cudaFree(d.dids);
    cudaFree(d.ddst);
}

static P::Product product_of(const Data& d, const uint8_t* w) {
    P::Product p;
    p.w = w;
    p.type = d.c.type;
    p.w_rows = d.c.w_rows;
    p.w_cols = d.c.K;
    p.expert_bytes = d.stride;
    p.n = d.c.n;
    p.xq = d.dxq;
    p.bounds = d.dbounds;
    p.ids = d.dids;
    p.total_rows = d.R;
    p.max_rows = d.max_rows;
    p.dst = d.ddst;
    p.ld_dst = d.ld;
    return p;
}

static std::vector<float> launch(Data& d, int path, int cfg, const uint8_t* w = nullptr, size_t stride = 0) {
    P::test_force(path, cfg);
    std::vector<float> s(static_cast<size_t>(d.R * d.ld), kSentinel);
    CK(cudaMemcpy(d.ddst, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
    P::Context ctx;
    P::Product p = product_of(d, w ? w : d.dw);
    if (stride) p.expert_bytes = stride;
    if (!ctx.can_run(p)) {
        std::printf("  can_run refused the product\n");
        ++g_fail;
        return s;
    }
    ctx.run(p, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(s.data(), d.ddst, s.size() * 4, cudaMemcpyDeviceToHost));
    P::test_force(0, -1);
    return s;
}

static bool same_bits(const Data& d, const std::vector<float>& a, const std::vector<float>& b, size_t* nbad = nullptr) {
    size_t bad = 0;
    for (int64_t r = 0; r < d.R; ++r)
        for (int64_t j = 0; j < d.c.w_rows; ++j) {
            const size_t i = static_cast<size_t>(r * d.ld + j);
            if (std::memcmp(&a[i], &b[i], 4) != 0) ++bad;
        }
    if (nbad) *nbad = bad;
    return bad == 0;
}

// ------------------------------------------------------------------------------------------------ the oracle check

static int matrix_of(const Data& d, int64_t r) {
    int z = static_cast<int>(std::upper_bound(d.bounds.begin(), d.bounds.end(), static_cast<int32_t>(r)) - d.bounds.begin()) - 1;
    return z;
}

struct Worst {
    double rel = 0;
    size_t checked = 0, unwritten = 0, bad_pad = 0, nonfinite = 0;
};

static Worst oracle_check(const Data& d, const std::vector<float>& out, Rng& rr, size_t max_samples) {
    Worst w;
    const int64_t nb = (d.c.K + 31) / 32;
    const bool all = static_cast<size_t>(d.R * d.c.w_rows) <= max_samples;
    std::vector<std::pair<int64_t, int64_t>> pts;
    if (all) {
        for (int64_t r = 0; r < d.R; ++r)
            for (int64_t j = 0; j < d.c.w_rows; ++j) pts.emplace_back(r, j);
    } else {
        for (size_t i = 0; i < max_samples; ++i)
            pts.emplace_back(static_cast<int64_t>(rr.u() % static_cast<uint32_t>(d.R)), static_cast<int64_t>(rr.u() % static_cast<uint32_t>(d.c.w_rows)));
        pts.emplace_back(0, 0);
        pts.emplace_back(d.R - 1, d.c.w_rows - 1);
        pts.emplace_back(0, d.c.w_rows - 1);
        pts.emplace_back(d.R - 1, 0);
        for (int z = 0; z < d.c.n; ++z)   // the first and last row of every non-empty matrix
            if (d.c.counts[z] > 0) {
                pts.emplace_back(d.bounds[z], d.c.w_rows - 1);
                pts.emplace_back(d.bounds[z + 1] - 1, 0);
            }
    }
    const size_t rbytes = pgref::row_bytes(d.c.type, d.c.K);
    for (const auto& pt : pts) {
        const int64_t r = pt.first, j = pt.second;
        const int z = matrix_of(d, r);
        const uint8_t* wrow = d.W.data() + static_cast<size_t>(z) * d.stride + static_cast<size_t>(j) * rbytes;
        const pgref::Dot o = pgref::oracle_dot(d.c.type, wrow, d.c.K, &d.A[static_cast<size_t>(r * nb)]);
        const float k = out[static_cast<size_t>(d.ids[r] * d.ld + j)];
        if (!std::isfinite(k)) {
            ++w.nonfinite;
            continue;
        }
        const double err = std::fabs(static_cast<double>(k) - o.val);
        const double rel = err / (o.mag + 1e-30);
        if (err > 1e-30 && rel > w.rel) w.rel = rel;
        if (err > 1e-5 * (o.mag + 1e-30)) w.rel = std::max(w.rel, rel);
        ++w.checked;
    }
    for (int64_t r = 0; r < d.R; ++r) {
        for (int64_t j = 0; j < d.c.w_rows; ++j)
            if (out[static_cast<size_t>(r * d.ld + j)] == kSentinel) ++w.unwritten;
        for (int64_t j = d.c.w_rows; j < d.ld; ++j)
            if (out[static_cast<size_t>(r * d.ld + j)] != kSentinel) ++w.bad_pad;
    }
    return w;
}

static bool g_quick = false;   // --quick: only the small cases (for compute-sanitizer)
static void run_case(const Case& c, uint64_t seed, bool identity_tests) {
    if (g_quick) {
        int64_t R = 0;
        for (int v : c.counts) R += v;
        if (c.w_rows * c.K * c.n > (4ll << 20) || R * c.K > (4ll << 20)) return;
    }
    Data d;
    make_data(d, c, seed);
    const std::vector<float> out = launch(d, 0, -1);
    Rng rr(seed ^ 0x9e3779b97f4a7c15ull);
    const Worst w = oracle_check(d, out, rr, 3000);
    char buf[256];
    std::snprintf(buf, sizeof buf, "%-34s %s n=%-3d rows=%-5lld K=%-5lld R=%-6lld checked=%-6zu worst rel %.2e", c.name.c_str(), tname(c.type), c.n,
                  static_cast<long long>(c.w_rows), static_cast<long long>(c.K), static_cast<long long>(d.R), w.checked, w.rel);
    check(w.rel <= 1e-5 && w.nonfinite == 0 && w.unwritten == 0 && w.bad_pad == 0, buf);
    if (w.nonfinite || w.unwritten || w.bad_pad)
        std::printf("    nonfinite %zu unwritten %zu padding touched %zu\n", w.nonfinite, w.unwritten, w.bad_pad);

    if (identity_tests) {
        // two launches, every tile configuration, the dp4a path: all bit-identical
        bool all = true;
        std::string which;
        const int forced[][2] = {{0, -1}, {0, 0}, {0, 1}, {0, 2}, {1, -1}, {1, 0}, {1, 2}};
        for (const auto& f : forced) {
            const std::vector<float> o2 = launch(d, f[0], f[1]);
            size_t nbad = 0;
            if (!same_bits(d, out, o2, &nbad)) {
                all = false;
                which += " (path " + std::to_string(f[0]) + " cfg " + std::to_string(f[1]) + ": " + std::to_string(nbad) + " differ)";
            }
        }
        check(all, std::string("  ") + c.name + ": two launches, cfg 0/1/2 and the dp4a path are bit-identical" + which);

        // one row alone vs among the others
        bool alone = true;
        Rng r2(seed + 5);
        const int trials = 24;
        int tested = 0;
        for (int t = 0; t < trials; ++t) {
            const int64_t r = static_cast<int64_t>(r2.u() % static_cast<uint32_t>(d.R));
            const int z = matrix_of(d, r);
            const size_t rb = own::act_row_bytes(c.K);
            std::vector<int32_t> b1 = {0, 1}, i1 = {0};
            int32_t* db = dup(b1);
            int32_t* di = dup(i1);
            float* dd = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&dd), static_cast<size_t>(c.w_rows) * 4));
            P::Product p;
            p.w = d.dw + static_cast<size_t>(z) * d.stride;
            p.type = c.type;
            p.w_rows = c.w_rows;
            p.w_cols = c.K;
            p.expert_bytes = d.stride;
            p.n = 1;
            p.xq = static_cast<const uint8_t*>(d.dxq) + static_cast<size_t>(r) * rb;
            p.bounds = db;
            p.ids = di;
            p.total_rows = 1;
            p.max_rows = 1;
            p.dst = dd;
            p.ld_dst = c.w_rows;
            P::Context ctx;
            ctx.run(p, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<float> row(static_cast<size_t>(c.w_rows));
            CK(cudaMemcpy(row.data(), dd, row.size() * 4, cudaMemcpyDeviceToHost));
            for (int64_t j = 0; j < c.w_rows; ++j)
                if (std::memcmp(&row[static_cast<size_t>(j)], &out[static_cast<size_t>(d.ids[r] * d.ld + j)], 4) != 0) alone = false;
            cudaFree(db);
            cudaFree(di);
            cudaFree(dd);
            ++tested;
        }
        check(alone, std::string("  ") + c.name + ": " + std::to_string(tested) + " rows alone == the same rows among the batch, bit for bit");

        // the same bytes at another address / stride (shifted by 2, gap added): identical
        {
            const size_t stride2 = d.mbytes + 66;
            std::vector<uint8_t> big(stride2 * static_cast<size_t>(c.n - 1) + d.mbytes + 2, 0);
            for (int z = 0; z < c.n; ++z) std::memcpy(big.data() + 2 + static_cast<size_t>(z) * stride2, d.W.data() + static_cast<size_t>(z) * d.stride, d.mbytes);
            uint8_t* dbig = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&dbig), big.size()));
            CK(cudaMemcpy(dbig, big.data(), big.size(), cudaMemcpyHostToDevice));
            const std::vector<float> o2 = launch(d, 0, -1, dbig + 2, stride2);
            check(same_bits(d, out, o2), std::string("  ") + c.name + ": weights moved to another stride and a 2-byte offset: identical");
            cudaFree(dbig);
        }
    }
    free_data(d);
}

// ------------------------------------------------------------------------------------------------ quantiser

static void test_quantizer() {
    std::printf("[2] activation quantiser (rule E) vs the host reference\n");
    Rng r(77);
    for (int64_t cols : {32, 192, 1536, 100, 8192}) {
        const int64_t rows = 41, ld = cols + 7, src_rows = 60;
        std::vector<float> x(static_cast<size_t>(src_rows * ld));
        for (int64_t i = 0; i < src_rows; ++i) gen_x(r, &x[static_cast<size_t>(i * ld)], cols, 1, i);
        std::vector<int32_t> ids(static_cast<size_t>(rows));
        for (auto& v : ids) v = static_cast<int32_t>(r.u() % src_rows);
        const auto ref = pgref::quantize_rows(x.data(), ids.data(), cols, ld, rows);
        float* dx = dup(x);
        int32_t* di = dup(ids);
        void* dq = nullptr;
        CK(cudaMalloc(&dq, P::q8_bytes(rows, cols)));
        P::quantize(dx, di, dq, 12, cols, ld, rows, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got(P::q8_bytes(rows, cols));
        CK(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost));
        check(got.size() == ref.size() * 40 && std::memcmp(got.data(), ref.data(), got.size()) == 0,
              "cols " + std::to_string(cols) + ": gathered rows, device bytes == host reference (d, s, q), " + std::to_string(rows) + " rows");
        cudaFree(dx);
        cudaFree(di);
        cudaFree(dq);
    }
    {   // zero block, ties, the +/-127 edge
        const int NB = 8;
        std::vector<float> x(32 * NB, 0.f);
        for (int i = 0; i < 32; ++i) x[32 + i] = (i == 0) ? 3.f : ((i == 1) ? -3.f : 0.1f * i);
        for (int i = 0; i < 32; ++i) x[64 + i] = (i % 2 ? -1.f : 1.f) * 0.5f * (i + 1);      // exact .5 products at id = 127/amax
        for (int i = 0; i < 32; ++i) x[96 + i] = (i == 31) ? -1.f : 1.f / 3.f;
        for (int i = 0; i < 32; ++i) x[128 + i] = (i % 3 == 0 ? -1.f : 0.4f) * 1e-35f;       // amax = 1e-35: flushed (d = s = 0, q = 0)
        for (int i = 0; i < 32; ++i) x[160 + i] = (i == 5 ? -1.f : 0.3f * (i % 4)) * 1e-30f;  // amax exactly the threshold: live
        for (int i = 0; i < 32; ++i) x[192 + i] = (i == 5 ? -1.f : 0.3f * (i % 4)) * std::nextafter(1e-30f, 0.f);   // just below: flushed
        for (int i = 0; i < 32; ++i) x[224 + i] = (i == 9 ? 1.f : -0.2f * (i % 5)) * 3e-30f;   // just above: live
        const auto ref = pgref::quantize_rows(x.data(), nullptr, 32, 32, NB);
        float* dx = dup(x);
        void* dq = nullptr;
        CK(cudaMalloc(&dq, 40 * NB));
        P::quantize(dx, nullptr, dq, 8, 32, 32, NB, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got(40 * NB);
        CK(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost));
        bool zero_ok = true;
        for (int i = 0; i < 40; ++i) zero_ok = zero_ok && got[i] == 0;
        for (int b : {4, 6}) for (int i = 0; i < 40; ++i) zero_ok = zero_ok && got[40 * b + i] == 0;   // the flushed blocks
        bool live_ok = got[40 * 5 + 8] != 0 || got[40 * 5 + 9] != 0 || got[40 * 5 + 10] != 0;
        check(std::memcmp(got.data(), ref.data(), got.size()) == 0 && zero_ok && live_ok,
              "all-zero block, +/- tie at the maximum, halfway values, amax 1e-35 / below / at / above the 1e-30 flush threshold: bytes == host");
        cudaFree(dx);
        cudaFree(dq);
    }
    {   // scatter
        const int64_t cols = 512, tokens = 29;
        const int k = 4;
        std::vector<float> x(static_cast<size_t>(tokens * cols));
        for (int64_t i = 0; i < tokens; ++i) gen_x(r, &x[static_cast<size_t>(i * cols)], cols, 0, i);
        std::vector<int32_t> src(static_cast<size_t>(tokens * k)), slot(static_cast<size_t>(tokens * k));
        std::vector<int32_t> perm(src.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), r.g);
        // output row i belongs to entry perm[i]; the entry's token is perm[i] / k
        for (size_t i = 0; i < perm.size(); ++i) {
            src[i] = perm[i] / k;
            slot[static_cast<size_t>(perm[i])] = static_cast<int32_t>(i);
        }
        float* dx = dup(x);
        int32_t* ds = dup(src);
        int32_t* dl = dup(slot);
        const size_t bytes = P::q8_bytes(tokens * k, cols);
        void *a = nullptr, *b = nullptr;
        CK(cudaMalloc(&a, bytes));
        CK(cudaMalloc(&b, bytes));
        CK(cudaMemset(a, 0xAB, bytes));
        CK(cudaMemset(b, 0xCD, bytes));
        P::quantize(dx, ds, a, 12, cols, cols, tokens * k, nullptr);
        P::quantize_scatter(dx, dl, ds, b, 12, cols, cols, tokens, k, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> ha(bytes), hb(bytes);
        CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
        check(ha == hb, "quantize_scatter (29 tokens x 4 picks, shuffled slots) writes the same bytes as quantize");
        cudaFree(dx); cudaFree(ds); cudaFree(dl); cudaFree(a); cudaFree(b);
    }
    {   // iota
        int32_t* d = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&d), 100000 * 4));
        P::iota(d, 100000, nullptr);
        std::vector<int32_t> h(100000);
        CK(cudaMemcpy(h.data(), d, 400000, cudaMemcpyDeviceToHost));
        bool ok = true;
        for (int i = 0; i < 100000; ++i) ok = ok && h[i] == i;
        check(ok, "iota");
        cudaFree(d);
    }
}

// ------------------------------------------------------------------------------------------------ own dequantisers and DenseGemm

static float to_f32(double v) { return static_cast<float>(v); }
static double via_half(double v) { return pgref::half_to_double(pgref::float_to_half(to_f32(v))); }

static void test_dequant() {
    std::printf("[4] own dequantisers (dense_gemm.hpp) vs the golden vectors\n");
    struct V { const char* base; int type; int cols; };
    const V vs[] = {{"q4k_gate", 12, 256}, {"q4k_down", 12, 256}, {"q6k_down", 14, 256}, {"q8_0_ffn", 8, 32}, {"q8_0_embd", 8, 32}};
    const std::string dir = STRATA_PGEMM_VECTORS;
    for (const V& v : vs) {
        std::vector<uint8_t> bin;
        std::vector<double> exp;
        if (!pgref::read_file(dir + "/" + v.base + ".bin", bin) || !pgref::read_doubles(dir + "/" + v.base + ".expected.txt", exp)) {
            check(false, std::string(v.base) + ": files readable");
            continue;
        }
        const int64_t total = static_cast<int64_t>(exp.size());
        const int64_t rows = total / v.cols;   // every block its own row, plus a window [row0, row0 + nrows)
        void* dw = nullptr;
        CK(cudaMalloc(&dw, bin.size()));
        CK(cudaMemcpy(dw, bin.data(), bin.size(), cudaMemcpyHostToDevice));
        const int64_t row0 = 1, nr = rows - 2;
        float* d32 = nullptr;
        uint16_t* d16 = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&d32), static_cast<size_t>(nr * v.cols) * 4));
        CK(cudaMalloc(reinterpret_cast<void**>(&d16), static_cast<size_t>(nr * v.cols) * 2));
        const bool ok1 = P::dequant_f32(v.type, dw, row0, nr, v.cols, d32, nullptr);
        const bool ok2 = P::dequant_f16(v.type, dw, row0, nr, v.cols, d16, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> h32(static_cast<size_t>(nr * v.cols));
        std::vector<uint16_t> h16(h32.size());
        CK(cudaMemcpy(h32.data(), d32, h32.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h16.data(), d16, h16.size() * 2, cudaMemcpyDeviceToHost));
        size_t bad32 = 0, bad16 = 0;
        for (int64_t i = 0; i < nr * v.cols; ++i) {
            const double e = exp[static_cast<size_t>(row0 * v.cols + i)];
            const float ef = to_f32(e);
            if (std::memcmp(&h32[static_cast<size_t>(i)], &ef, 4) != 0 && !(ef == 0 && h32[static_cast<size_t>(i)] == 0)) ++bad32;
            const uint16_t eh = pgref::float_to_half(ef);
            if (h16[static_cast<size_t>(i)] != eh && !((eh & 0x7fff) == 0 && (h16[static_cast<size_t>(i)] & 0x7fff) == 0)) ++bad16;
        }
        check(ok1 && ok2 && bad32 == 0 && bad16 == 0,
              std::string(v.base) + " rows [1," + std::to_string(rows - 1) + "): float32 == float32(expected), fp16 == fp16(float32(expected)); " +
                  std::to_string(bad32) + " / " + std::to_string(bad16) + " differ of " + std::to_string(nr * v.cols));
        cudaFree(dw); cudaFree(d32); cudaFree(d16);
    }
    {   // BF16 and F16/F32 passthrough
        std::vector<uint8_t> bin;
        std::vector<double> exp;
        const std::string dir2 = STRATA_PGEMM_VECTORS;
        bool ok = pgref::read_file(dir2 + "/bf16_out.bin", bin) && pgref::read_doubles(dir2 + "/bf16_out.expected.txt", exp);
        void* dw = nullptr;
        float* d32 = nullptr;
        CK(cudaMalloc(&dw, 64));
        CK(cudaMalloc(reinterpret_cast<void**>(&d32), 128));
        CK(cudaMemcpy(dw, bin.data(), 64, cudaMemcpyHostToDevice));
        ok = ok && P::dequant_f32(30, dw, 0, 1, 32, d32, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> h(32);
        CK(cudaMemcpy(h.data(), d32, 128, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 32 && ok; ++i) ok = static_cast<double>(h[static_cast<size_t>(i)]) == exp[static_cast<size_t>(i)];
        check(ok, "bf16_out (BF16) -> float32 == expected");
        cudaFree(dw); cudaFree(d32);
    }
    {   // synthetic edge blocks: extremes, subnormal / max d
        Rng r(99);
        for (int type : {12, 14, 8, 41}) {
            const int64_t K = type == 8 ? 128 : (type == 41 ? 256 : 512), rows = 24;
            std::vector<uint8_t> m(P::matrix_bytes(type, rows, K));
            const size_t rb = pgref::row_bytes(type, K);
            for (int64_t j = 0; j < rows; ++j) {
                std::vector<uint8_t> row = pgref::random_matrix(r, type, 1, K, static_cast<int>(j % 3));
                std::memcpy(m.data() + static_cast<size_t>(j) * rb, row.data(), rb);
            }
            void* dw = nullptr;
            float* d32 = nullptr;
            CK(cudaMalloc(&dw, m.size() + 2));
            CK(cudaMemcpy(static_cast<uint8_t*>(dw) + 2, m.data(), m.size(), cudaMemcpyHostToDevice));   // 2-byte aligned weights
            CK(cudaMalloc(reinterpret_cast<void**>(&d32), static_cast<size_t>(rows * K) * 4));
            const bool ok0 = P::dequant_f32(type, static_cast<uint8_t*>(dw) + 2, 0, rows, K, d32, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<float> h(static_cast<size_t>(rows * K));
            CK(cudaMemcpy(h.data(), d32, h.size() * 4, cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (int64_t j = 0; j < rows; ++j)
                for (int64_t kb = 0; kb < K / pgref::block_elems(type); ++kb) {
                    double y[256];
                    pgref::dequant_block(type, m.data() + static_cast<size_t>(j) * rb + static_cast<size_t>(kb) * pgref::block_bytes(type), y);
                    for (int i = 0; i < pgref::block_elems(type); ++i) {
                        const float ef = to_f32(y[i]);
                        const float g = h[static_cast<size_t>(j * K + kb * pgref::block_elems(type) + i)];
                        if (std::memcmp(&g, &ef, 4) != 0 && !(g == 0 && ef == 0)) ++bad;
                    }
                }
            check(ok0 && bad == 0, std::string("edge blocks (extremes, subnormal / 65504 d), ") + tname(type) + ": float32 == float32(float64 oracle), " + std::to_string(bad) + " differ");
            cudaFree(dw); cudaFree(d32);
        }
    }
}

/// Dense product through DenseGemm (own dequantise to fp16 + cuBLAS) against the float64 product of the fp16-ROUNDED inputs (weights
/// rounded float32 -> fp16, activations rounded to fp16, both exactly as the device does), and its distance from the exact product,
/// next to the int8 kernel's.
/// BOUND 3e-5 x sum|terms| (the other products in this file keep 1e-5), with this reason: cuBLAS accumulates the fp16 products in fp32
/// inside the tensor cores over K; against the float64 product of the same rounded inputs the worst case seen on z440 (RTX A4000, sm_86)
/// is 1.04e-5 of sum|terms|, for Q4_K, 1536 rows, K = 1536, 33 tokens (a Q4_K weight is a difference of two large nearly equal parts, so
/// sum|terms| is large against the sum and fp32 rounding shows up more); the Q8_0 and Q6_K cases are all <= 1.3e-6. The bound is a
/// property of the fp32 accumulation inside cuBLAS, not of our dequantiser (which is bit-exact against the golden vectors, test [4]).
static void test_dense_cublas() {
    std::printf("[5] DenseGemm (own dequantise + cuBLAS fp16, fp32 accumulate): bound 3e-5 x sum|terms| of the fp16-rounded inputs (fp32 accumulation inside cuBLAS)\n");
    struct C { int type; int64_t rows, K; int T; int64_t scratch_rows; };
    const C cs[] = {{8, 1536, 3072, 20, 1536}, {8, 512, 192, 70, 512}, {8, 3072, 1536, 64, 1000}, {12, 1536, 1536, 33, 1536},
                    {14, 1536, 1536, 33, 700}, {41, 1536, 1536, 33, 1536}, {8, 130, 96, 9, 130}, {8, 3072, 8192, 40, 3072}, {8, 13824, 3072, 17, 13824}};
    uint64_t seed = 31000;
    for (const C& c : cs) {
        Case cc;
        cc.name = "dense";
        cc.type = c.type;
        cc.n = 1;
        cc.w_rows = c.rows;
        cc.K = c.K;
        cc.counts = {c.T};
        cc.permute = false;
        cc.w_off = 2;   // weights 2-byte aligned only
        Data d;
        make_data(d, cc, seed++);
        // fp16 activations (host rounding, then upload)
        std::vector<uint16_t> xh(d.X.size());
        for (size_t i = 0; i < xh.size(); ++i) xh[i] = pgref::float_to_half(d.X[i]);
        uint16_t* dxh = dup(xh);
        std::uint16_t* scratch = nullptr;
        const int64_t selems = c.scratch_rows * c.K;
        CK(cudaMalloc(reinterpret_cast<void**>(&scratch), static_cast<size_t>(selems) * 2));
        void* ws = nullptr;
        CK(cudaMalloc(&ws, 32u << 20));
        float* dy = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&dy), static_cast<size_t>(c.T * c.rows) * 4));
        P::DenseGemm g;
        std::string err;
        const bool init = g.init_external(nullptr, scratch, selems, ws, 32u << 20, err);
        const bool ran = init && g.native(dxh, c.type, d.dw, dy, c.T, c.rows, c.K);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(static_cast<size_t>(c.T * c.rows));
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        // the int8 kernel on the same data, for the comparison
        const std::vector<float> yi = launch(d, 0, -1);
        const size_t rbytes = pgref::row_bytes(c.type, c.K);
        const int be = pgref::block_elems(c.type);
        Rng rr(seed);
        double worst_bound = 0, worst_f16 = 0, worst_i8 = 0, s2_f16 = 0, s2_i8 = 0;
        int n = 0;
        const int samples = 1500;
        std::vector<double> yw(static_cast<size_t>(c.K));
        for (int s = 0; s < samples; ++s) {
            const int64_t t = rr.u() % static_cast<uint32_t>(c.T), j = rr.u() % static_cast<uint32_t>(c.rows);
            const uint8_t* wrow = d.W.data() + static_cast<size_t>(j) * rbytes;
            for (int64_t kb = 0; kb < c.K / be; ++kb) pgref::dequant_block(c.type, wrow + static_cast<size_t>(kb) * pgref::block_bytes(c.type), &yw[static_cast<size_t>(kb * be)]);
            double o = 0, mag = 0, ex = 0, exmag = 0;
            for (int64_t i = 0; i < c.K; ++i) {
                const double wv = via_half(yw[static_cast<size_t>(i)]);
                const double xv = pgref::half_to_double(xh[static_cast<size_t>(t * c.K + i)]);
                o += wv * xv;
                mag += std::fabs(wv * xv);
                const double e = yw[static_cast<size_t>(i)] * static_cast<double>(d.X[static_cast<size_t>(t * c.K + i)]);
                ex += e;
                exmag += std::fabs(e);
            }
            const double got = y[static_cast<size_t>(t * c.rows + j)];
            worst_bound = std::max(worst_bound, std::fabs(got - o) / (mag + 1e-30));
            const double ef16 = std::fabs(got - ex) / (exmag + 1e-30);
            const double ei8 = std::fabs(static_cast<double>(yi[static_cast<size_t>(t * d.ld + j)]) - ex) / (exmag + 1e-30);
            worst_f16 = std::max(worst_f16, ef16);
            worst_i8 = std::max(worst_i8, ei8);
            s2_f16 += ef16 * ef16;
            s2_i8 += ei8 * ei8;
            ++n;
        }
        char buf[300];
        std::snprintf(buf, sizeof buf, "%s rows=%-5lld K=%-5lld T=%-3d scratch=%lld rows: vs fp16-rounded inputs %.2e; vs exact: fp16 path max %.1e rms %.1e, int8 path max %.1e rms %.1e",
                      tname(c.type), static_cast<long long>(c.rows), static_cast<long long>(c.K), c.T, static_cast<long long>(c.scratch_rows), worst_bound,
                      worst_f16, std::sqrt(s2_f16 / n), worst_i8, std::sqrt(s2_i8 / n));
        check(ran && worst_bound <= 3e-5, buf);
        cudaFree(dxh); cudaFree(scratch); cudaFree(ws); cudaFree(dy);
        free_data(d);
    }
}

// ------------------------------------------------------------------------------------------------ cases

static std::vector<int> counts_random(Rng& r, int n, int maxc, int empty_every) {
    std::vector<int> c(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        c[static_cast<size_t>(i)] = (empty_every > 0 && i % empty_every == 1) ? 0 : r.range(1, maxc);
    }
    return c;
}

static void test_products() {
    std::printf("[3] products vs the float64 semantics of rule E (|kernel - oracle| <= 1e-5 * sum|terms|)\n");
    uint64_t seed = 1000;
    Rng cr(4242);
    for (int type : {8, 12, 14, 41}) {
        const int t = type;
        auto mk = [&](const char* name, int n, int64_t rows, int64_t K, std::vector<int> counts, int ld_pad = 0, int w_off = 0, int gap = 0,
                      bool perm = true, int wmode = 0, int xmode = 0) {
            Case c;
            c.name = name;
            c.type = t;
            c.n = n;
            c.w_rows = rows;
            c.K = K;
            c.counts = counts;
            c.ld_pad = ld_pad;
            c.w_off = w_off;
            c.gap = gap;
            c.permute = perm;
            c.wmode = wmode;
            c.xmode = xmode;
            return c;
        };
        // dense, n = 1
        run_case(mk("dense rows16 T1", 1, 16, 256, {1}, 0, 0, 0, false), seed++, false);
        run_case(mk("dense rows16 T7", 1, 16, 512, {7}, 0, 0, 0, false), seed++, false);
        run_case(mk("dense rows100 T130", 1, 100, 512, {130}, 3, 0, 0, false), seed++, true);
        run_case(mk("dense rows1536 T7 (K1536)", 1, 1536, 1536, {7}, 0, 0, 0, false), seed++, false);
        run_case(mk("dense rows3072 T64 (K1536)", 1, 3072, 1536, {64}, 0, 2, 0, false), seed++, true);
        run_case(mk("dense rows16384 T33 (K1536)", 1, 16384, 1536, {33}, 0, 0, 0, false), seed++, false);
        run_case(mk("dense rows1024 T300 (K1536)", 1, 1024, 1536, {300}, 0, 0, 0, false), seed++, false);
        if (t == 8) {
            run_case(mk("dense K32 rows16 T5", 1, 16, 32, {5}, 0, 0, 0, false), seed++, true);
            run_case(mk("dense K96 rows48 T40", 1, 48, 96, {40}, 0, 2, 0, false), seed++, true);
            run_case(mk("dense K128 rows128 T20 (indexer)", 1, 128, 128, {20}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K192 rows512 T70", 1, 512, 192, {70}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K3072 rows1536 T300", 1, 1536, 3072, {300}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K8192 rows3072 T40", 1, 3072, 8192, {40}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K16384 rows3072 T40", 1, 3072, 16384, {40}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K13824 rows256 T20", 1, 256, 13824, {20}, 0, 0, 0, false), seed++, false);
            run_case(mk("dense K3072 rows13824 T64", 1, 13824, 3072, {64}, 0, 0, 0, false), seed++, false);
        }
        if (t == 41) {
            run_case(mk("dense K128 rows16 T5", 1, 16, 128, {5}, 0, 0, 0, false), seed++, true);
            run_case(mk("dense K384 rows48 T40", 1, 48, 384, {40}, 0, 2, 0, false), seed++, true);
        }
        // routed experts
        run_case(mk("experts n8 rows1536", 8, 1536, 1536, {0, 1, 17, 64, 300, 5, 0, 33}), seed++, true);
        run_case(mk("experts n64 (empties, 2-byte shift)", 64, 1536, 1536, counts_random(cr, 64, 300, 5), 5, 2, 2), seed++, t == 12);
        run_case(mk("experts n16 K256 rows256", 16, 256, 256, counts_random(cr, 16, 40, 4), 0, 0, 0), seed++, false);
        // grouped per-head shapes (only Q8_0 occurs, the others are checked too: K = 512 is fine for all, 192 only Q8_0)
        if (t == 8) {
            run_case(mk("grouped heads32 K192 rows512", 32, 512, 192, std::vector<int>(32, 70), 0, 0, 0, false), seed++, true);
            run_case(mk("grouped heads64 K192 rows512 T1024", 64, 512, 192, std::vector<int>(64, 1024), 0, 0, 0, false), seed++, false);
        }
        run_case(mk("grouped heads32 K512 rows256", 32, 256, 512, std::vector<int>(32, 70), 0, 0, 0, false), seed++, true);
        // synthetic edge blocks and edge activation rows
        run_case(mk("edge blocks/rows", 1, 66, 512, {24}, 1, 0, 0, true, 1, 1), seed++, true);
        run_case(mk("edge blocks/rows, 3 experts", 3, 66, 768, {12, 0, 25}, 0, 2, 2, true, 1, 1), seed++, false);
    }
}

// ------------------------------------------------------------------------------------------------ bench

template <class F>
static float time_ms(int reps, F&& fn) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    fn();
    CK(cudaDeviceSynchronize());
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / reps;
}

// ---- the baseline of the bench: Strata's own dequantise-to-fp16 kernel + one cuBLAS GEMM per matrix (pgemm::DenseGemm).
// The fp16 activation image is built once outside the timing (the engine shares it between projections), as the int8
// image is for the product above.
__global__ void f2h_k(const float* x, __half* y, long n) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

template <class D>
static float dense_baseline_ms(const D& d, P::DenseGemm& g, __half* xh, int reps) {
    const Case& c = d.c;
    const long maxr = *std::max_element(c.counts.begin(), c.counts.end());
    f2h_k<<<static_cast<unsigned>((maxr * c.K + 255) / 256), 256>>>(d.dx, xh, maxr * c.K);
    auto once = [&] {
        for (int z = 0; z < c.n; ++z) {
            const long rows_z = d.bounds[z + 1] - d.bounds[z];
            if (rows_z == 0) continue;
            g.native(reinterpret_cast<const uint16_t*>(xh), c.type, d.dw + static_cast<size_t>(z) * d.stride,
                     d.ddst + static_cast<long>(d.bounds[z]) * d.ld, static_cast<int>(rows_z), c.w_rows, c.K);
        }
    };
    return time_ms(reps, once);
}


static const char* g_only = nullptr;
static int g_cfg_only = -2, g_reps = 10;
static void bench() {
    std::printf("[bench] prefill chunk of 1024 tokens, one launch per product (GEMM only; quantise shown separately)\n");
    struct B { const char* name; int type; int n; int64_t rows, K; int per; };
    const B bs[] = {
        {"experts gate/up Q4_K 512x(32 rows) 1536x1536", 12, 512, 1536, 1536, 32},
        {"experts down Q6_K 512x(32 rows) 1536x1536", 14, 512, 1536, 1536, 32},
        {"experts down Q4_K 512x(32 rows) 1536x1536", 12, 512, 1536, 1536, 32},
        {"dense Q8_0 ffn_gate  3072 -> 13824 T1024", 8, 1, 13824, 3072, 1024},
        {"dense Q8_0 ffn_down 13824 -> 3072  T1024", 8, 1, 3072, 13824, 1024},
        {"dense Q8_0 attn_q_b 1024 -> 16384 T1024", 8, 1, 16384, 1024, 1024},
        {"dense Q8_0 attn_output 16384 -> 3072 T1024", 8, 1, 3072, 16384, 1024},
        {"dense Q8_0 attn_q_a 3072 -> 1024 T1024", 8, 1, 1024, 3072, 1024},
        {"grouped Q8_0 attn_k_b 64 heads K192 rows512 T1024", 8, 64, 512, 192, 1024},
        {"grouped Q8_0 attn_v_b 64 heads K512 rows256 T1024", 8, 64, 256, 512, 1024},
        {"sweep ffn_gate 3072-13824 T=9", 8, 1, 13824, 3072, 9},
        {"sweep ffn_gate 3072-13824 T=16", 8, 1, 13824, 3072, 16},
        {"sweep ffn_gate 3072-13824 T=32", 8, 1, 13824, 3072, 32},
        {"sweep ffn_gate 3072-13824 T=64", 8, 1, 13824, 3072, 64},
        {"sweep ffn_gate 3072-13824 T=128", 8, 1, 13824, 3072, 128},
        {"sweep ffn_gate 3072-13824 T=256", 8, 1, 13824, 3072, 256},
        {"sweep ffn_gate 3072-13824 T=512", 8, 1, 13824, 3072, 512},
        {"sweep q_a 3072-1024 T=9", 8, 1, 1024, 3072, 9},
        {"sweep q_a 3072-1024 T=16", 8, 1, 1024, 3072, 16},
        {"sweep q_a 3072-1024 T=32", 8, 1, 1024, 3072, 32},
        {"sweep q_a 3072-1024 T=64", 8, 1, 1024, 3072, 64},
        {"sweep q_a 3072-1024 T=128", 8, 1, 1024, 3072, 128},
        {"sweep q_a 3072-1024 T=256", 8, 1, 1024, 3072, 256},
        {"sweep q_a 3072-1024 T=512", 8, 1, 1024, 3072, 512},
        {"sweep shexp 1536-3072 T=9", 8, 1, 3072, 1536, 9},
        {"sweep shexp 1536-3072 T=16", 8, 1, 3072, 1536, 16},
        {"sweep shexp 1536-3072 T=32", 8, 1, 3072, 1536, 32},
        {"sweep shexp 1536-3072 T=64", 8, 1, 3072, 1536, 64},
        {"sweep shexp 1536-3072 T=128", 8, 1, 3072, 1536, 128},
        {"sweep shexp 1536-3072 T=256", 8, 1, 3072, 1536, 256},
        {"sweep shexp 1536-3072 T=512", 8, 1, 3072, 1536, 512},
        {"sweep attn_out 16384-3072 T=9", 8, 1, 3072, 16384, 9},
        {"sweep attn_out 16384-3072 T=16", 8, 1, 3072, 16384, 16},
        {"sweep attn_out 16384-3072 T=32", 8, 1, 3072, 16384, 32},
        {"sweep attn_out 16384-3072 T=64", 8, 1, 3072, 16384, 64},
        {"sweep attn_out 16384-3072 T=128", 8, 1, 3072, 16384, 128},
        {"sweep attn_out 16384-3072 T=256", 8, 1, 3072, 16384, 256},
        {"sweep attn_out 16384-3072 T=512", 8, 1, 3072, 16384, 512},

    };
    for (const B& b : bs) {
        if (g_only && !std::strstr(b.name, g_only)) continue;
        Case c;
        c.name = b.name;
        c.type = b.type;
        c.n = b.n;
        c.w_rows = b.rows;
        c.K = b.K;
        c.counts.assign(static_cast<size_t>(b.n), b.per);
        c.permute = false;
        Data d;
        // cheap data: random weights only for the first matrix, replicated (timings do not depend on values)
        d.c = c;
        Rng r(5);
        d.mbytes = P::matrix_bytes(c.type, c.w_rows, c.K);
        d.stride = d.mbytes;
        std::vector<uint8_t> m = pgref::random_matrix(r, c.type, c.w_rows, c.K, 0);
        CK(cudaMalloc(reinterpret_cast<void**>(&d.dwbase), d.stride * static_cast<size_t>(c.n)));
        for (int z = 0; z < c.n; ++z) CK(cudaMemcpy(d.dwbase + static_cast<size_t>(z) * d.stride, m.data(), d.mbytes, cudaMemcpyHostToDevice));
        d.dw = d.dwbase;
        d.bounds.assign(c.n + 1, 0);
        for (int z = 0; z < c.n; ++z) d.bounds[z + 1] = d.bounds[z] + c.counts[z];
        d.R = d.bounds[c.n];
        d.max_rows = b.per;
        d.ld = c.w_rows;
        std::vector<float> x(static_cast<size_t>(std::min<int64_t>(d.R, 4096) * c.K));
        for (int64_t i = 0; i < std::min<int64_t>(d.R, 4096); ++i) gen_x(r, &x[static_cast<size_t>(i * c.K)], c.K, 0, i);
        // activation rows beyond the first 4096 reuse them through ids
        std::vector<int32_t> gather(static_cast<size_t>(d.R));
        for (int64_t i = 0; i < d.R; ++i) gather[static_cast<size_t>(i)] = static_cast<int32_t>(i % std::min<int64_t>(d.R, 4096));
        d.dx = dup(x);
        int32_t* dg = dup(gather);
        CK(cudaMalloc(&d.dxq, P::q8_bytes(d.R, c.K)));
        d.dbounds = dup(d.bounds);
        std::vector<int32_t> idn(static_cast<size_t>(d.R));
        std::iota(idn.begin(), idn.end(), 0);
        d.dids = dup(idn);
        CK(cudaMalloc(reinterpret_cast<void**>(&d.ddst), static_cast<size_t>(d.R * d.ld) * 4));
        const float tq = time_ms(10, [&] { P::quantize(d.dx, dg, d.dxq, c.type, c.K, c.K, d.R, nullptr); });
        P::Context ctx;
        P::Product p = product_of(d, d.dw);
        const double flops = 2.0 * d.R * c.w_rows * c.K;
        for (int cfg : {-1, 0, 1, 2}) {
            if (g_cfg_only != -2 && cfg != g_cfg_only) continue;
            P::test_force(0, cfg);
            const float ms = time_ms(g_reps, [&] { ctx.run(p, nullptr); });
            std::printf("  %-52s cfg %2d  %8.3f ms  %7.1f Gop/s  (quantise %.3f ms, %lld rows)\n", b.name, cfg, ms, flops / ms / 1e6, tq,
                        static_cast<long long>(d.R));
        }
        P::test_force(1, -1);
        if (g_cfg_only == -2)
        {
            const float ms = time_ms(5, [&] { ctx.run(p, nullptr); });
            std::printf("  %-52s dp4a    %8.3f ms  %7.1f Gop/s\n", b.name, ms, flops / ms / 1e6);
        }
        P::test_force(0, -1);
        if (g_cfg_only == -2 || g_cfg_only == -1) {
            P::DenseGemm g;
            std::string err;
            std::uint16_t* wh = nullptr;
            __half* xh = nullptr;
            const std::int64_t welems = c.w_rows * c.K;
            CK(cudaMalloc(reinterpret_cast<void**>(&wh), static_cast<size_t>(welems) * 2));
            CK(cudaMalloc(reinterpret_cast<void**>(&xh), static_cast<size_t>(b.per) * c.K * 2));
            g.init_external(nullptr, wh, welems, nullptr, 0, err);
            const float ms = dense_baseline_ms(d, g, xh, 3);
            std::printf("  %-52s dequantise + cuBLAS fp16 %8.3f ms  %7.1f Gop/s\n", b.name, ms, flops / ms / 1e6);
            cudaFree(wh);
            cudaFree(xh);
        }
        cudaFree(dg);
        free_data(d);
    }
}

// ------------------------------------------------------------------------------------------------ --table: end-to-end error note

/// For each Hy4 dense shape (CLEAN-INTERFACES 1.3), T = 1024 activation rows of two families (gaussian, heavy-tailed t(2.5) clipped
/// at +-1000), random Q8_0 weights: the error of the dense fp16 path (own dequantise + cuBLAS) and of the int8 path (rule E) against
/// the float64 product of the ORIGINAL float activations and the exact float64 dequantised weights, as |err| / sum|w x| (max and rms
/// over 300 random outputs per row of the table). No pass/fail; the numbers are for the end-to-end gate to judge.
static void table_mode() {
    struct S { const char* name; int type; int64_t rows, K; };
    const S shapes[] = {
        {"attn_q_a", 8, 1024, 3072},        {"attn_q_b (32 heads)", 8, 8192, 1024}, {"attn_q_b (64 heads)", 8, 16384, 1024},
        {"attn_kv_a_mqa", 8, 576, 3072},    {"attn_gate (32 heads)", 8, 8192, 3072}, {"attn_gate (64 heads)", 8, 16384, 3072},
        {"attn_output (32 heads)", 8, 3072, 8192}, {"attn_output (64 heads)", 8, 3072, 16384},
        {"shexp gate/up, routed_down", 8, 1536, 3072}, {"shexp down, routed_up", 8, 3072, 1536},
        {"dense ffn gate/up", 8, 13824, 3072}, {"dense ffn down", 8, 3072, 13824}, {"engram_kv", 8, 1536 * 10, 1536},
        {"(Q4_K 1536x1536)", 12, 1536, 1536}, {"(Q6_K 1536x1536)", 14, 1536, 1536},
    };
    const int T = 1024, samples = 300;
    const char* fam[] = {"gaussian", "heavy t(2.5)"};
    std::printf("[table] |err| / sum|w x| against the float64 product of the original float activations and the exact dequantised weights, T = %d,\n"
                "        %d random outputs per row; fp16 = own dequantise to fp16 + cuBLAS (inputs rounded to fp16), int8 = prompt GEMM (rule E)\n", T, samples);
    std::printf("%-40s %6s %6s %-13s | %-23s | %-23s\n", "shape", "K", "rows", "activations", "fp16 path max / rms", "int8 path max / rms");
    Rng rng(777);
    std::mt19937_64 g(4321);
    std::normal_distribution<double> nd(0, 1);
    std::student_t_distribution<double> td(2.5);
    for (const S& s : shapes) {
        std::vector<uint8_t> W = pgref::random_matrix(rng, s.type, s.rows, s.K, 0);
        uint8_t* dw = nullptr;
        CK(cudaMalloc(reinterpret_cast<void**>(&dw), W.size()));
        CK(cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice));
        const size_t rbytes = pgref::row_bytes(s.type, s.K);
        for (int f = 0; f < 2; ++f) {
            std::vector<float> X(static_cast<size_t>(T) * s.K);
            for (auto& v : X) v = static_cast<float>(f == 0 ? nd(g) : std::max(-1000.0, std::min(1000.0, td(g))));
            float* dx = dup(X);
            __half* dxh = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&dxh), X.size() * 2));
            f2h_k<<<static_cast<unsigned>((X.size() + 255) / 256), 256>>>(dx, dxh, static_cast<long>(X.size()));
            void* dxq = nullptr;
            CK(cudaMalloc(&dxq, P::q8_bytes(T, s.K)));
            P::quantize(dx, nullptr, dxq, s.type, s.K, s.K, T, nullptr);
            std::vector<int32_t> hb = {0, T};
            int32_t* db = dup(hb);
            std::vector<int32_t> idn(static_cast<size_t>(T));
            std::iota(idn.begin(), idn.end(), 0);
            int32_t* did = dup(idn);
            float *d16 = nullptr, *d8 = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&d16), static_cast<size_t>(T) * s.rows * 4));
            CK(cudaMalloc(reinterpret_cast<void**>(&d8), static_cast<size_t>(T) * s.rows * 4));
            std::uint16_t* scratch = nullptr;
            const int64_t selems = std::min<int64_t>(s.rows * s.K, 64ll << 20);
            CK(cudaMalloc(reinterpret_cast<void**>(&scratch), static_cast<size_t>(selems) * 2));
            void* ws = nullptr;
            CK(cudaMalloc(&ws, 32u << 20));
            P::DenseGemm dg;
            std::string err;
            dg.init_external(nullptr, scratch, selems, ws, 32u << 20, err);
            const bool ok16 = dg.native(reinterpret_cast<const uint16_t*>(dxh), s.type, dw, d16, T, s.rows, s.K);
            P::Context ctx;
            P::Product p;
            p.w = dw; p.type = s.type; p.w_rows = s.rows; p.w_cols = s.K; p.expert_bytes = W.size(); p.n = 1; p.xq = dxq;
            p.bounds = db; p.ids = did; p.total_rows = T; p.max_rows = T; p.dst = d8; p.ld_dst = s.rows;
            ctx.run(p, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<float> y16(static_cast<size_t>(T) * s.rows), y8(y16.size());
            CK(cudaMemcpy(y16.data(), d16, y16.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y8.data(), d8, y8.size() * 4, cudaMemcpyDeviceToHost));
            double mx16 = 0, mx8 = 0, s16 = 0, s8 = 0;
            std::vector<double> yw(static_cast<size_t>(s.K));
            const int be = pgref::block_elems(s.type);
            for (int k = 0; k < samples; ++k) {
                const int64_t t = rng.u() % static_cast<uint32_t>(T), j = rng.u() % static_cast<uint32_t>(s.rows);
                for (int64_t kb = 0; kb < s.K / be; ++kb)
                    pgref::dequant_block(s.type, W.data() + static_cast<size_t>(j) * rbytes + static_cast<size_t>(kb) * pgref::block_bytes(s.type), &yw[static_cast<size_t>(kb * be)]);
                double ex = 0, mag = 0;
                for (int64_t i = 0; i < s.K; ++i) {
                    const double e = yw[static_cast<size_t>(i)] * static_cast<double>(X[static_cast<size_t>(t * s.K + i)]);
                    ex += e;
                    mag += std::fabs(e);
                }
                const double e16 = std::fabs(static_cast<double>(y16[static_cast<size_t>(t * s.rows + j)]) - ex) / (mag + 1e-300);
                const double e8 = std::fabs(static_cast<double>(y8[static_cast<size_t>(t * s.rows + j)]) - ex) / (mag + 1e-300);
                mx16 = std::max(mx16, e16); mx8 = std::max(mx8, e8);
                s16 += e16 * e16; s8 += e8 * e8;
            }
            if (!ok16) std::printf("   (the fp16 path refused this shape)\n");
            std::printf("%-40s %6lld %6lld %-13s | %9.2e / %9.2e | %9.2e / %9.2e\n", s.name, static_cast<long long>(s.K), static_cast<long long>(s.rows), fam[f],
                        mx16, std::sqrt(s16 / samples), mx8, std::sqrt(s8 / samples));
            cudaFree(dx); cudaFree(dxh); cudaFree(dxq); cudaFree(db); cudaFree(did); cudaFree(d16); cudaFree(d8); cudaFree(scratch); cudaFree(ws);
        }
        cudaFree(dw);
    }
}

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        std::printf("pgemm_test: no CUDA device, skipping\n");
        return 77;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("pgemm_test on %s (sm_%d%d), built()=%d fits(Q4_K,1536)=%d\n", prop.name, prop.major, prop.minor, P::built(), P::fits(12, 1536));
    if (!P::built()) {
        std::printf("pgemm_test: the prompt GEMM needs sm_61 or newer, skipping\n");
        return 77;
    }
    bool bench_mode = false, table_flag = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench_mode = true;
        else if (std::string(argv[i]) == "--quick") g_quick = true;
        else if (std::string(argv[i]) == "--table") table_flag = true;
        else if (std::string(argv[i]) == "--only" && i + 1 < argc) g_only = argv[++i];
        else if (std::string(argv[i]) == "--cfg" && i + 1 < argc) g_cfg_only = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--reps" && i + 1 < argc) g_reps = std::atoi(argv[++i]);
    if (table_flag) {
        table_mode();
        return 0;
    }
    if (bench_mode) {
        bench();
        return 0;
    }
    test_vectors();
    test_quantizer();
    test_products();
    test_dequant();
    test_dense_cublas();
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "all ok", g_fail);
    return g_fail ? 1 : 0;
}
