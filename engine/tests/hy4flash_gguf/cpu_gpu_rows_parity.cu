// A CPU expert row and a GPU decode row of the same expert must be the same float, bit for bit (which experts run where depends on
// timing; the model's logits move with a rounding difference in a few activation integers).  Checks:
//   * own_expf / own_silu (own/swiglu_math.hpp): host and device give the same bits over a dense sweep, and stay within 3 ulp of the
//     double-precision exponential;
//   * the rule-E quantiser: the decode image the GPU makes equals the host ActBlock row (q, d, s);
//   * the matrix-vector product: every available CPU tier (scalar, AVX2, VNNI) against own::mmvq on the GPU, for Q4_K, Q6_K, Q8_0, the
//     activation families and the edge blocks of own_rows_oracle.hpp, 1 to 9 tokens;
//   * the clamped SwiGLU quantiser: the GPU image of h = silu(min(g,c)) * clamp(u,-c,c) against the host formula with own_silu.
// usage: cpu_gpu_rows_parity     (exit 77: no GPU)
#include "own_rows_oracle.hpp"

#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/swiglu_math.hpp"
#include "own/act_quant.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                                  \
    do {                                                                                                                  \
        ++g_checks;                                                                                                       \
        if (!(cond)) {                                                                                                    \
            ++g_fail;                                                                                                     \
            if (g_fail <= 40) { std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
        }                                                                                                                 \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

template <class T> struct Dev {
    T* p = nullptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc(reinterpret_cast<void**>(&p), (count ? count : 1) * sizeof(T)), "malloc"); ck(cudaMemset(p, 0, (count ? count : 1) * sizeof(T)), "zero"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void put(const std::vector<T>& v) { ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "put"); }
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "get"); return v; }
};

__global__ void expf_k(const float* x, float* e, float* s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { e[i] = own::own_expf(x[i]); s[i] = own::own_silu(x[i]); }
}

std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

bool same_bits(float a, float b) { return std::isnan(a) ? std::isnan(b) : bits(a) == bits(b); }

void test_exp(cudaStream_t st) {
    std::vector<float> x;
    for (int i = 0; i < 600000; ++i) x.push_back(-95.0f + 190.0f * static_cast<float>(i) / 600000.0f);
    Rng rng{7};
    for (int i = 0; i < 400000; ++i) x.push_back(static_cast<float>(rng.gauss() * 3.0));
    for (float v : {0.0f, -0.0f, 1.0f, -1.0f, 10.0f, -10.0f, 88.5f, 88.7f, 89.0f, -87.4f, -87.6f, -200.0f, 1e-8f, -1e-8f}) x.push_back(v);
    x.push_back(std::numeric_limits<float>::infinity());
    x.push_back(-std::numeric_limits<float>::infinity());
    x.push_back(std::numeric_limits<float>::quiet_NaN());
    const int n = static_cast<int>(x.size());
    Dev<float> dx(n), de(n), ds(n);
    dx.put(x);
    expf_k<<<(n + 255) / 256, 256, 0, st>>>(dx.p, de.p, ds.p, n);
    ck(cudaStreamSynchronize(st), "expf_k");
    const auto ge = de.get(), gs = ds.get();
    double worst_ulp = 0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const float he = own::own_expf(x[i]), hs = own::own_silu(x[i]);
        if (!same_bits(he, ge[i])) { if (bad++ < 5) std::fprintf(stderr, "expf x=%.9g host %.9g device %.9g\n", x[i], he, ge[i]); }
        if (!same_bits(hs, gs[i])) { if (bad++ < 5) std::fprintf(stderr, "silu x=%.9g host %.9g device %.9g\n", x[i], hs, gs[i]); }
        if (std::isfinite(x[i]) && x[i] > -87.0f && x[i] < 88.0f) {
            const double ref = std::exp(static_cast<double>(x[i]));
            const double ulp = std::ldexp(1.0, std::ilogb(ref) - 23);
            worst_ulp = std::max(worst_ulp, std::fabs(he - ref) / ulp);
        }
    }
    CHECK(bad == 0, "own_expf / own_silu: %d host/device mismatches", bad);
    CHECK(worst_ulp <= 3.0, "own_expf worst error %.2f ulp", worst_ulp);
    std::printf("exp: %d points, host = device bit for bit, worst %.2f ulp\n", n, worst_ulp);
}

void test_quant(cudaStream_t st) {
    Rng rng{11};
    for (int family = 0; family < kFamilies; ++family) {
        const int K = 1536, cols = 3;
        std::vector<float> x;
        for (int c = 0; c < cols; ++c) { auto v = make_act(K, rng, family); x.insert(x.end(), v.begin(), v.end()); }
        Dev<float> dx(x.size());
        dx.put(x);
        Dev<char> img(own::act_size(K, cols));
        own::quantize_act(dx.p, img.p, K, cols, st);
        ck(cudaStreamSynchronize(st), "quantize_act");
        const auto g = img.get();
        const size_t row = own::act_row_size(K), dsz = own::row_dsz(K);
        int bad = 0;
        for (int c = 0; c < cols; ++c) {
            std::vector<own::ActBlock> hb(K / 32);
            rows::best().quant(x.data() + static_cast<size_t>(c) * K, K, hb.data());
            for (int b = 0; b < K / 32; ++b) {
                const char* col = g.data() + c * row;
                float d, s;
                std::memcpy(&d, col + K + 4 * b, 4);
                std::memcpy(&s, col + K + dsz + 4 * b, 4);
                if (std::memcmp(col + 32 * b, hb[b].q, 32) != 0 || !same_bits(d, hb[b].d) || !same_bits(s, hb[b].s)) ++bad;
            }
        }
        CHECK(bad == 0, "quantiser family %d: %d blocks differ between the device image and the host row", family, bad);
    }
    std::printf("quantiser: device image = host rows\n");
}

std::vector<std::uint8_t> make_row_ext(int type, std::int64_t k, Rng& r, int hstyle, int edge) {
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
            case rows::kTypeIQ4_NL:
            case rows::kTypeIQ4_XS:
            case rows::kTypeQ1_0: put(0, d); break;
            case rows::kTypeMXFP4: {
                static constexpr std::uint8_t kSafeExp[6] = {127, 0, 1, 2, 140, 118};
                const int s = (hstyle + static_cast<int>(b)) % 6;
                p[0] = (s == 0) ? static_cast<std::uint8_t>(118 + (r.next() % 20)) : kSafeExp[s];
                break;
            }
            case rows::kTypeNVFP4: {
                static constexpr std::uint8_t kEdgeSc[6] = {0x38, 0x05, 0x7F, 0xFF, 0x7E, 0xB8};
                for (int j = 0; j < 4; ++j) {
                    const int s = (hstyle + static_cast<int>(b) + j) % 6;
                    p[j] = (edge <= 0 && s == 0) ? static_cast<std::uint8_t>(r.next()) : kEdgeSc[s];
                }
                break;
            }
            default: break;
        }
    }
    return row;
}

void test_rows(cudaStream_t st) {
    struct Case { int type, K, n_out; };
    const Case cases[] = {
        {rows::kTypeQ4_K, 1536, 48}, {rows::kTypeQ4_K, 3072, 24}, {rows::kTypeQ4_K, 256, 16},
        {rows::kTypeQ6_K, 1536, 48}, {rows::kTypeQ6_K, 3072, 24}, {rows::kTypeQ6_K, 256, 16},
        {rows::kTypeQ8_0, 3072, 48}, {rows::kTypeQ8_0, 1536, 48}, {rows::kTypeQ8_0, 96, 16}, {rows::kTypeQ8_0, 288, 16},
        {rows::kTypeIQ2_S, 256, 16}, {rows::kTypeIQ2_S, 768, 24}, {rows::kTypeIQ2_S, 1536, 48},
        {rows::kTypeIQ3_S, 256, 16}, {rows::kTypeIQ3_S, 768, 24}, {rows::kTypeIQ3_S, 1536, 48},
        {rows::kTypeIQ4_NL, 32, 16}, {rows::kTypeIQ4_NL, 256, 24}, {rows::kTypeIQ4_NL, 1536, 32},
        {rows::kTypeIQ4_XS, 256, 16}, {rows::kTypeIQ4_XS, 768, 24}, {rows::kTypeIQ4_XS, 1536, 48},
        {rows::kTypeQ5_K, 256, 16}, {rows::kTypeQ5_K, 768, 24}, {rows::kTypeQ5_K, 1536, 48},
        {rows::kTypeIQ2_XXS, 256, 16}, {rows::kTypeIQ2_XXS, 1536, 32},
        {rows::kTypeIQ2_XS, 256, 16}, {rows::kTypeIQ2_XS, 1536, 32},
        {rows::kTypeIQ3_XXS, 256, 16}, {rows::kTypeIQ3_XXS, 1536, 32},
        {rows::kTypeQ2_K, 256, 16}, {rows::kTypeQ2_K, 1536, 32},
        {rows::kTypeQ3_K, 256, 16}, {rows::kTypeQ3_K, 1536, 32},
        {rows::kTypeMXFP4, 32, 16}, {rows::kTypeMXFP4, 96, 16}, {rows::kTypeMXFP4, 1536, 32},
        {rows::kTypeNVFP4, 64, 16}, {rows::kTypeNVFP4, 192, 16}, {rows::kTypeNVFP4, 1536, 32}, {rows::kTypeNVFP4, 2112, 24},
        {rows::kTypeQ1_0, 128, 16}, {rows::kTypeQ1_0, 256, 24}, {rows::kTypeQ1_0, 384, 16}, {rows::kTypeQ1_0, 1536, 48}, {rows::kTypeQ1_0, 3072, 24},
    };
    std::vector<rows::Tier> tiers = {rows::Tier::Scalar};
    if (rows::available(rows::Tier::Avx2)) tiers.push_back(rows::Tier::Avx2);
    if (rows::available(rows::Tier::Vnni)) tiers.push_back(rows::Tier::Vnni);
    for (rows::Tier tier : tiers) {
        CHECK(rows::kernels(tier).for_type(rows::kTypeIQ4_NL) != nullptr,
              "tier %s: for_type(IQ4_NL=20) must be supported", rows::kernels(tier).name);
        CHECK(rows::kernels(tier).for_type(rows::kTypeQ1_0) != nullptr,
              "tier %s: for_type(Q1_0=41) must be supported", rows::kernels(tier).name);
        CHECK(rows::kernels(tier).for_type(99) == nullptr,
              "tier %s: for_type(99) must return nullptr", rows::kernels(tier).name);
    }
    Rng rng{23};
    long long compared = 0;
    for (const Case& c : cases) {
        for (int ncols : {1, 2, 5, 9}) {
            for (int edge = -1; edge <= 3; ++edge) {
                for (int family = 0; family < kFamilies; family += (edge < 0 ? 1 : 4)) {
                    const size_t rb = rows::row_bytes(c.type, c.K);
                    std::vector<std::uint8_t> w(rb * c.n_out);
                    for (int r = 0; r < c.n_out; ++r) {
                        auto row = make_row_ext(c.type, c.K, rng, r + family, edge);
                        std::memcpy(w.data() + r * rb, row.data(), rb);
                    }
                    std::vector<float> x;
                    for (int t = 0; t < ncols; ++t) { auto v = make_act(c.K, rng, (family + t) % kFamilies); x.insert(x.end(), v.begin(), v.end()); }
                    Dev<std::uint8_t> dw(w.size());
                    dw.put(w);
                    Dev<float> dx(x.size());
                    dx.put(x);
                    Dev<char> img(own::act_size(c.K, ncols));
                    own::quantize_act(dx.p, img.p, c.K, ncols, st);
                    Dev<float> dy(static_cast<size_t>(ncols) * c.n_out);
                    own::mmvq(c.type, dw.p, img.p, dy.p, c.K, c.n_out, ncols, st);
                    ck(cudaStreamSynchronize(st), "mmvq");
                    const auto gy = dy.get();
                    for (rows::Tier tier : tiers) {
                        const rows::Kernels& k = rows::kernels(tier);
                        const rows::DotRowsFn fn = (c.type == rows::kTypeIQ4_NL) ? k.for_type(c.type) : k.for_type_tier(c.type);
                        CHECK(fn != nullptr, "type %d tier %s: for_type_tier returned nullptr", c.type, k.name);
                        if (!fn) continue;
                        std::vector<std::vector<own::ActBlock>> act(ncols, std::vector<own::ActBlock>(c.K / 32));
                        std::vector<const void*> ap(ncols);
                        std::vector<std::vector<float>> out(ncols, std::vector<float>(c.n_out));
                        std::vector<float*> op(ncols);
                        for (int t = 0; t < ncols; ++t) {
                            k.quant(x.data() + static_cast<size_t>(t) * c.K, c.K, act[t].data());
                            ap[t] = act[t].data();
                            op[t] = out[t].data();
                        }
                        fn(w.data(), rb, c.K, ap.data(), ncols, 0, c.n_out, op.data());
                        int bad = 0;
                        for (int t = 0; t < ncols; ++t)
                            for (int r = 0; r < c.n_out; ++r) {
                                ++compared;
                                if (!same_bits(out[t][r], gy[static_cast<size_t>(t) * c.n_out + r])) {
                                    if (bad++ < 3) std::fprintf(stderr, "type %d K %d edge %d family %d tier %s row %d tok %d: cpu %.9g gpu %.9g\n", c.type, c.K, edge, family, k.name, r, t, out[t][r], gy[static_cast<size_t>(t) * c.n_out + r]);
                                }
                            }
                        CHECK(bad == 0, "type %d K %d ncols %d edge %d family %d tier %s: %d outputs differ from the GPU", c.type, c.K, ncols, edge, family, k.name, bad);
                    }
                }
            }
        }
    }
    std::printf("rows: %lld outputs compared (CPU tiers x GPU), tiers:", compared);
    for (rows::Tier t : tiers) std::printf(" %s", rows::kernels(t).name);
    std::printf("\n");
}

void test_swiglu(cudaStream_t st) {
    Rng rng{31};
    const int n = 1536;
    const float clamp = 10.0f;
    for (int family = 0; family < kFamilies; ++family) {
        auto g = make_act(n, rng, family), u = make_act(n, rng, (family + 3) % kFamilies);
        Dev<float> dg(n), du(n);
        dg.put(g);
        du.put(u);
        Dev<char> img(own::act_size(n, 1));
        own::swiglu_clamp_quantize_act(dg.p, du.p, img.p, n, 1, clamp, st);
        ck(cudaStreamSynchronize(st), "swiglu");
        const auto gi = img.get();
        std::vector<float> h(n);
        for (int i = 0; i < n; ++i) {
            const float ge = std::fmin(g[i], clamp), ue = std::fmax(-clamp, std::fmin(u[i], clamp));
            volatile float v = own::own_silu(ge) * ue;
            h[i] = v;
        }
        std::vector<own::ActBlock> hb(n / 32);
        rows::best().quant(h.data(), n, hb.data());
        const size_t dsz = own::row_dsz(n);
        int bad = 0;
        for (int b = 0; b < n / 32; ++b) {
            float d, s;
            std::memcpy(&d, gi.data() + n + 4 * b, 4);
            std::memcpy(&s, gi.data() + n + dsz + 4 * b, 4);
            if (std::memcmp(gi.data() + 32 * b, hb[b].q, 32) != 0 || !same_bits(d, hb[b].d) || !same_bits(s, hb[b].s)) ++bad;
        }
        CHECK(bad == 0, "swiglu family %d: %d blocks of the GPU image differ from the host", family, bad);
    }
    std::printf("swiglu: GPU image = host formula\n");
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU\n"); return 77; }
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    test_exp(st);
    test_quant(st);
    test_rows(st);
    test_swiglu(st);
    std::printf("cpu_gpu_rows_parity: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
