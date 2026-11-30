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

static const char* tname(int t) { return t == 8 ? "Q8_0" : (t == 12 ? "Q4_K" : "Q6_K"); }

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

static void run_case(const Case& c, uint64_t seed, bool identity_tests) {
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
        std::vector<float> x(32 * 4, 0.f);
        for (int i = 0; i < 32; ++i) x[32 + i] = (i == 0) ? 3.f : ((i == 1) ? -3.f : 0.1f * i);
        for (int i = 0; i < 32; ++i) x[64 + i] = (i % 2 ? -1.f : 1.f) * 0.5f * (i + 1);      // exact .5 products at id = 127/amax
        for (int i = 0; i < 32; ++i) x[96 + i] = (i == 31) ? -1.f : 1.f / 3.f;
        const auto ref = pgref::quantize_rows(x.data(), nullptr, 32, 32, 4);
        float* dx = dup(x);
        void* dq = nullptr;
        CK(cudaMalloc(&dq, 160));
        P::quantize(dx, nullptr, dq, 8, 32, 32, 4, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> got(160);
        CK(cudaMemcpy(got.data(), dq, 160, cudaMemcpyDeviceToHost));
        bool zero_ok = true;
        for (int i = 0; i < 40; ++i) zero_ok = zero_ok && got[i] == 0;
        check(std::memcmp(got.data(), ref.data(), 160) == 0 && zero_ok, "all-zero block (d = 0, s = 0, q = 0), +/- tie at the maximum, halfway values: bytes == host");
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
    for (int type : {8, 12, 14}) {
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

// ---- the dequantise + cuBLAS (fp16 tensor cores, fp32 accumulate) baseline of the bench: weights are dequantised to
// fp16 on every call (as a per-chunk fallback must), the activation rows are converted to fp16, then one GEMM per matrix.
// The dequantiser is element-wise and written from FORMAT-SPEC.md; it is not tuned.
__global__ void dq_half_k(const uint8_t* w, int type, long rows, long K, __half* out) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * K) return;
    const long row = i / K, k = i % K;
    float v;
    auto h2f = [](const uint8_t* p) { return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | (p[1] << 8)))); };
    if (type == 8) {
        const uint8_t* b = w + (row * (K / 32) + k / 32) * 34;
        v = h2f(b) * static_cast<float>(static_cast<int8_t>(b[2 + k % 32]));
    } else if (type == 12) {
        const uint8_t* b = w + (row * (K / 256) + k / 256) * 144;
        const int e = static_cast<int>(k % 256), j = e / 32, g = j / 2, h = j & 1, l = e % 32;
        const int q = h == 0 ? (b[16 + 32 * g + l] & 15) : (b[16 + 32 * g + l] >> 4);
        const uint8_t* sc = b + 4;
        int s, m;
        if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
        else { s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6); m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6); }
        v = h2f(b) * static_cast<float>(s) * static_cast<float>(q) - h2f(b + 2) * static_cast<float>(m);
    } else {
        const uint8_t* b = w + (row * (K / 256) + k / 256) * 210;
        const int e = static_cast<int>(k % 256), n = e / 128, r = e % 128, p = r / 32, l = r % 32;
        const int lo = p < 2 ? (b[64 * n + 32 * (p & 1) + l] & 15) : (b[64 * n + 32 * (p & 1) + l] >> 4);
        const int hi = (b[128 + 32 * n + l] >> (2 * p)) & 3;
        const int sc = static_cast<int8_t>(b[192 + 8 * n + 2 * p + l / 16]);
        v = h2f(b + 208) * static_cast<float>(sc) * static_cast<float>(lo + 16 * hi - 32);
    }
    out[i] = __float2half(v);
}
__global__ void f2h_k(const float* x, __half* y, long n) {
    const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

template <class D>
static float cublas_baseline_ms(const D& d, cublasHandle_t h, __half* wh, __half* xh, int reps) {
    const Case& c = d.c;
    const float one = 1.f, zero = 0.f;
    auto once = [&] {
        for (int z = 0; z < c.n; ++z) {
            const long rows_z = d.bounds[z + 1] - d.bounds[z];
            if (rows_z == 0) continue;
            const long tot = static_cast<long>(c.w_rows) * c.K;
            dq_half_k<<<static_cast<unsigned>((tot + 255) / 256), 256>>>(d.dw + static_cast<size_t>(z) * d.stride, c.type, c.w_rows, c.K, wh);
            f2h_k<<<static_cast<unsigned>((rows_z * c.K + 255) / 256), 256>>>(d.dx, xh, rows_z * c.K);
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(c.w_rows), static_cast<int>(rows_z), static_cast<int>(c.K), &one, wh,
                         CUDA_R_16F, static_cast<int>(c.K), xh, CUDA_R_16F, static_cast<int>(c.K), &zero,
                         d.ddst + static_cast<long>(d.bounds[z]) * d.ld, CUDA_R_32F, static_cast<int>(d.ld), CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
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
        if (g_cfg_only == -2) {
            cublasHandle_t h;
            cublasCreate(&h);
            __half *wh = nullptr, *xh = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(&wh), static_cast<size_t>(c.w_rows) * c.K * 2));
            CK(cudaMalloc(reinterpret_cast<void**>(&xh), static_cast<size_t>(b.per) * c.K * 2));
            const float ms = cublas_baseline_ms(d, h, wh, xh, 3);
            std::printf("  %-52s dequantise + cuBLAS fp16 %8.3f ms  %7.1f Gop/s\n", b.name, ms, flops / ms / 1e6);
            cudaFree(wh);
            cudaFree(xh);
            cublasDestroy(h);
        }
        cudaFree(dg);
        free_data(d);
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
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench_mode = true;
        else if (std::string(argv[i]) == "--only" && i + 1 < argc) g_only = argv[++i];
        else if (std::string(argv[i]) == "--cfg" && i + 1 < argc) g_cfg_only = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--reps" && i + 1 < argc) g_reps = std::atoi(argv[++i]);
    if (bench_mode) {
        bench();
        return 0;
    }
    test_vectors();
    test_quantizer();
    test_products();
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "all ok", g_fail);
    return g_fail ? 1 : 0;
}
