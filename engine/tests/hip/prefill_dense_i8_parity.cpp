// STRATA_DENSE_I8: Gemm::native's int8 dense route (src/prefill/gemm_dense_i8.cu, src/kernels/cuda/i8_dense.cuh) against the FP16 route it replaces, on the real
// GGUF matrices of a model, gfx1030 only.
//
//     hip_prefill_dense_i8_parity <dense.gguf> [--all]        (or STRATA_DENSE_I8_GGUF=<dense.gguf>; neither: exit 77)
//
// Per dense projection class of the file (the first tensor of every (format, N, K) among the names the prompt path sends through Gemm::native; --all: every
// such tensor), for chunks of T = 16 (under STRATA_DENSE_I8_MIN_T: both routes must be the FP16 path, bit for bit), 64, 200 and 1000 tokens of FP16
// activations (normal, every 61st channel x12, token 3 all zero), Y with a row stride of N + 5:
//   * int8 vs a host emulation of its arithmetic (the activations quantized as the kernel does, the weights by ggml's to_float, sums in double) on 12 sampled
//     tokens: relative L2 <= 1e-4 - the kernel computes what it claims;
//   * int8 vs the exact product (float activations): relative L2 <= 3e-2, and int8 vs the FP16 route over the whole output: relative L2 <= 3e-2 (the measured
//     values are printed next to the FP16 route's own distance from exact);
//   * the zero token gives exact zeros, the 5 columns past N keep their sentinel, two runs are bitwise equal;
//   * a beta = 1 call (not taken) is bitwise the FP16 route's; a format or shape the route refuses is bitwise the FP16 route's;
//   * no state between calls: the same X buffer rewritten after a call and a fallback in between gives bitwise what a fresh Gemm gives for the new contents;
//   * a Gemm whose scratch holds only 40 token rows of the image (several passes per call) gives bitwise the large-scratch result.
// Every check runs for STRATA_DENSE_I8=1 (the first kernel) and =2 (the second kernel where it takes the matrix, i8_dense2.cuh); where the second kernel takes
// it, its output must also be bitwise the first kernel's (same scale products, same fma order, exact integer sums).
// Exit 0 all passed, 1 a failure, 2 a setup error, 77 no file or no gfx1030.
#include <hip/hip_runtime.h>

#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/dense_i8.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

#define HCHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++g_fail; std::printf("  FAIL %s\n", what.c_str()); }
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t bytes) { HCHECK(hipMalloc(&p, bytes ? bytes : 16)); }
    ~Dev() { if (p) (void) hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

bool dense_name(const std::string& n) {
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                                     ".attn_output.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    if (n.rfind("blk.", 0) != 0) return false;
    if (n == "blk.1.ple_key.weight") return true;
    for (const char* s : suffixes) if (n.size() > std::strlen(s) && n.compare(n.size() - std::strlen(s), std::strlen(s), s) == 0) return true;
    return false;
}

double rel_l2(const float* a, const double* b, size_t n) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; ++i) { const double e = a[i] - b[i]; d += e * e; r += b[i] * b[i]; }
    return std::sqrt(d / std::max(r, 1e-300));
}

// the activation image's numbers on the host (i8_dense.cuh, i8d_quant_f16_kernel): per 32 values d_inv = 127 / amax, q = roundf(x d_inv), d = 1 / d_inv
std::vector<float> q8_emulate(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    for (size_t o = 0; o < x.size(); o += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[o + i]));
        if (amax == 0.0f) { std::fill(y.begin() + o, y.begin() + o + 32, 0.0f); continue; }
        const float d_inv = 127.0f / amax, d = 1.0f / d_inv;
        for (int i = 0; i < 32; ++i) y[o + i] = (float) (int8_t) std::roundf(x[o + i] * d_inv) * d;
    }
    return y;
}

struct Case {
    std::string name;
    int type;
    int64_t N, K;
    const uint8_t* host;
    size_t bytes;
};

// one product through Gemm::native with the route forced on or off; Y has row stride N + 5, prefilled with a sentinel
std::vector<float> run(strata::prefill::Gemm& gemm, hipStream_t s, int mode, const Case& c, const void* dw, const void* dx, int64_t T, float beta = 0.0f,
                       const std::vector<float>* init = nullptr) {
    const int64_t ldy = c.N + 5;
    std::vector<float> y = init ? *init : std::vector<float>((size_t) T * ldy, -777.25f);
    Dev dy(y.size() * 4);
    HCHECK(hipMemcpyAsync(dy.p, y.data(), y.size() * 4, hipMemcpyHostToDevice, s));
    strata::kernels::native_dense_i8_set_mode(mode);
    gemm.native((const uint16_t*) dx, c.type, dw, (float*) dy.p, T, c.N, c.K, ldy, beta);
    HCHECK(hipStreamSynchronize(s));
    HCHECK(hipMemcpy(y.data(), dy.p, y.size() * 4, hipMemcpyDeviceToHost));
    return y;
}

std::vector<float> make_x(int64_t T, int64_t K, uint32_t seed, std::vector<uint16_t>& bits) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * K);
    bits.resize(x.size());
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k) {
            float v = t == 3 ? 0.0f : nd(rng) * (k % 61 == 7 ? 12.0f : 1.0f);
            const ggml_fp16_t h = ggml_fp32_to_fp16(v);
            bits[(size_t) t * K + k] = h;
            x[(size_t) t * K + k] = ggml_fp16_to_fp32(h);
        }
    return x;
}

void check_case(const Case& c, hipStream_t s) {
    const auto* tr = ggml_get_type_traits((ggml_type) c.type);
    const char* refusal = strata::kernels::native_dense_i8_refusal(c.type, c.N, c.K);
    const bool gen2 = strata::kernels::native_dense_i8_gen2_takes(c.type, c.N, c.K, nullptr);
    std::printf("%s  %s  N=%lld K=%lld  %s\n", c.name.c_str(), ggml_type_name((ggml_type) c.type), (long long) c.N, (long long) c.K,
                refusal ? refusal : gen2 ? "int8 route (mode 2: 2nd kernel)" : "int8 route (mode 2: 1st kernel)");
    std::vector<float> wf((size_t) c.N * c.K);
    const size_t row = c.bytes / (size_t) c.N;
    for (int64_t r = 0; r < c.N; ++r) tr->to_float(c.host + (size_t) r * row, wf.data() + (size_t) r * c.K, c.K);
    Dev dw(c.bytes);
    HCHECK(hipMemcpy(dw.p, c.host, c.bytes, hipMemcpyHostToDevice));
    const int64_t Tmax = 1000;
    Dev dx((size_t) Tmax * c.K * 2);
    std::string err;
    strata::prefill::Gemm gemm, small;
    if (!gemm.init(s, std::max<int64_t>(c.N * c.K, (int64_t) 1 << 20), err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
    // 40 token rows of the larger image (K / 32 x 36 or K x 1.25 bytes each) - and at least one weight row for the FP16 path's slices
    const int64_t img_row = (int64_t) std::max(strata::kernels::native_dense_i8_x_row_bytes(c.K), strata::kernels::native_dense_i8_x2_row_bytes(c.K));
    if (!small.init(s, std::max<int64_t>(40 * img_row / 2, c.K), err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
    gemm.set_f16_io(true);   // as the prompt path on gfx103x (prompt_f16)
    small.set_f16_io(true);
    const int64_t ldy = c.N + 5;
    for (const int64_t T : {(int64_t) 16, (int64_t) 64, (int64_t) 200, Tmax}) {
        std::vector<uint16_t> xb;
        const std::vector<float> x = make_x(T, c.K, 1234u + (uint32_t) T, xb);
        HCHECK(hipMemcpy(dx.p, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
        const std::vector<float> yoff = run(gemm, s, 0, c, dw.p, dx.p, T);
        std::vector<float> yon1;
        for (const int mode : {1, 2}) {
            const std::vector<float> yon = run(gemm, s, mode, c, dw.p, dx.p, T);
            const std::string tag = c.name + " T=" + std::to_string(T) + " mode " + std::to_string(mode) + (mode == 2 ? (gen2 ? " (2nd kernel)" : " (1st kernel)") : "");
            const bool taken = refusal == nullptr && T >= strata::kernels::native_dense_i8_min_t();
            if (!taken) {
                expect(std::memcmp(yon.data(), yoff.data(), yon.size() * 4) == 0, tag + ": not taken, must be the FP16 route bit for bit");
                std::printf("  T=%-5lld mode %d  FP16 route on both (%s)\n", (long long) T, mode, refusal ? refusal : "under STRATA_DENSE_I8_MIN_T");
                continue;
            }
            if (mode == 1) yon1 = yon;
            else expect(std::memcmp(yon.data(), yon1.data(), yon.size() * 4) == 0, tag + ": not bitwise the first kernel's output");
            // sentinel, finiteness, zero token
            bool sentinel = true, finite = true, zero = true;
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t n = c.N; n < ldy; ++n) sentinel = sentinel && yon[(size_t) t * ldy + n] == -777.25f;
                for (int64_t n = 0; n < c.N; ++n) {
                    finite = finite && std::isfinite(yon[(size_t) t * ldy + n]);
                    if (t == 3) zero = zero && yon[(size_t) t * ldy + n] == 0.0f;
                }
            }
            expect(sentinel, tag + ": a column past N was written");
            expect(finite, tag + ": a non-finite output");
            expect(zero, tag + ": the all-zero token is not exactly zero");
            // host references on sampled tokens
            std::vector<int64_t> pick = {0, 1, 2, 4, T / 3, T / 2, T - 2, T - 1};
            for (int64_t t = 5; (int64_t) pick.size() < 12 && t < T; t += std::max<int64_t>(1, T / 5)) pick.push_back(t);
            const std::vector<float> xq = q8_emulate(x);
            std::vector<float> got, got_off;
            std::vector<double> ref_q, ref_f;
            for (const int64_t t : pick) {
                for (int64_t n = 0; n < c.N; ++n) {
                    const float* w = wf.data() + (size_t) n * c.K;
                    double aq = 0, af = 0;
                    for (int64_t k = 0; k < c.K; ++k) {
                        aq += (double) w[k] * xq[(size_t) t * c.K + k];
                        af += (double) w[k] * x[(size_t) t * c.K + k];
                    }
                    ref_q.push_back(aq);
                    ref_f.push_back(af);
                    got.push_back(yon[(size_t) t * ldy + n]);
                    got_off.push_back(yoff[(size_t) t * ldy + n]);
                }
            }
            const double e_q = rel_l2(got.data(), ref_q.data(), got.size());
            const double e_f = rel_l2(got.data(), ref_f.data(), got.size());
            const double e_off = rel_l2(got_off.data(), ref_f.data(), got_off.size());
            std::vector<double> yoffd;
            std::vector<float> yonv;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t n = 0; n < c.N; ++n) { yoffd.push_back(yoff[(size_t) t * ldy + n]); yonv.push_back(yon[(size_t) t * ldy + n]); }
            const double e_vs = rel_l2(yonv.data(), yoffd.data(), yonv.size());
            std::printf("  T=%-5lld mode %d%s  int8 vs its emulation %.2e  int8 vs exact %.2e  FP16 route vs exact %.2e  int8 vs FP16 route %.2e%s\n", (long long) T,
                        mode, mode == 2 ? (gen2 ? " (2nd)" : " (1st)") : "      ", e_q, e_f, e_off, e_vs, mode == 2 ? "  bitwise = mode 1" : "");
            expect(e_q <= 1e-4, tag + ": int8 vs its host emulation");
            expect(e_f <= 3e-2, tag + ": int8 vs exact");
            expect(e_vs <= 3e-2, tag + ": int8 vs the FP16 route");
            // determinism, and the several-pass Gemm
            expect(std::memcmp(run(gemm, s, mode, c, dw.p, dx.p, T).data(), yon.data(), yon.size() * 4) == 0, tag + ": two runs differ");
            expect(std::memcmp(run(small, s, mode, c, dw.p, dx.p, T).data(), yon.data(), yon.size() * 4) == 0, tag + ": the 40-row scratch differs");
            // beta = 1 is not taken: the FP16 route's bits
            std::vector<float> base((size_t) T * ldy);
            for (size_t i = 0; i < base.size(); ++i) base[i] = (float) (i % 13) * 0.0625f;
            expect(std::memcmp(run(gemm, s, mode, c, dw.p, dx.p, T, 1.0f, &base).data(), run(gemm, s, 0, c, dw.p, dx.p, T, 1.0f, &base).data(), base.size() * 4) == 0,
                   tag + ": beta = 1 is not the FP16 route bit for bit");
        }
    }
    // no state between calls: X1, a fallback (beta = 1), the same buffer rewritten with X2 -> what a fresh Gemm gives for X2
    for (const int mode : {1, 2}) {
        if (refusal != nullptr) break;
        const int64_t T = 200;
        std::vector<uint16_t> b1, b2;
        (void) make_x(T, c.K, 77u, b1);
        (void) make_x(T, c.K, 78u, b2);
        HCHECK(hipMemcpy(dx.p, b1.data(), b1.size() * 2, hipMemcpyHostToDevice));
        const std::vector<float> y1 = run(gemm, s, mode, c, dw.p, dx.p, T);
        std::vector<float> base((size_t) T * ldy, 0.5f);
        (void) run(gemm, s, mode, c, dw.p, dx.p, T, 1.0f, &base);
        HCHECK(hipMemcpy(dx.p, b2.data(), b2.size() * 2, hipMemcpyHostToDevice));
        const std::vector<float> y2 = run(gemm, s, mode, c, dw.p, dx.p, T);
        strata::prefill::Gemm fresh;
        if (!fresh.init(s, std::max<int64_t>(c.N * c.K, (int64_t) 1 << 20), err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
        fresh.set_f16_io(true);
        const std::vector<float> y2f = run(fresh, s, mode, c, dw.p, dx.p, T);
        expect(std::memcmp(y2.data(), y2f.data(), y2.size() * 4) == 0,
               c.name + " mode " + std::to_string(mode) + ": a rewritten X gave other bits than a fresh Gemm (stale state)");
        expect(std::memcmp(y1.data(), y2.data(), y1.size() * 4) != 0, c.name + " mode " + std::to_string(mode) + ": two different X gave the same output");
    }
    strata::kernels::native_dense_i8_set_mode(-1);
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* path = argc > 1 && argv[1][0] != '-' ? argv[1] : std::getenv("STRATA_DENSE_I8_GGUF");
    bool all = false;
    for (int i = 1; i < argc; ++i) all = all || std::strcmp(argv[i], "--all") == 0;
    if (path == nullptr || path[0] == '\0') {
        std::printf("hip_prefill_dense_i8_parity: no GGUF given (argument or STRATA_DENSE_I8_GGUF): skipped\n");
        return 77;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { std::printf("no HIP device: skipped\n"); return 77; }
    hipDeviceProp_t p{};
    HCHECK(hipGetDeviceProperties(&p, 0));
    if (!strata::kernels::native_dense_i8_device_ok()) { std::printf("device 0 is %s, not gfx1030: skipped\n", p.gcnArchName); return 77; }
    hipStream_t s;
    HCHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    try {
        strata::GgufFile g(path);
        std::map<std::tuple<int, int64_t, int64_t>, int> seen;
        int ran = 0;
        for (const auto& t : g.tensors()) {
            if (!dense_name(t.name) || t.shape.size() != 2) continue;
            if (t.type == 0 || t.type == 1 || t.type == 30) continue;   // F32 / F16 / BF16 (e.g. Qwen4's ple_key): the prompt path's BF16 paths, not Gemm::native
            const auto* tr = ggml_get_type_traits((ggml_type) t.type);
            if (tr == nullptr || tr->to_float == nullptr || tr->blck_size <= 0) continue;
            const Case c{t.name, (int) t.type, (int64_t) t.shape[1], (int64_t) t.shape[0], g.tensor_data(t),
                         ggml_row_size((ggml_type) t.type, (int64_t) t.shape[0]) * (size_t) t.shape[1]};
            if (!all && seen[{c.type, c.N, c.K}]++ > 0) continue;
            check_case(c, s);
            ++ran;
        }
        if (ran == 0) { std::fprintf(stderr, "no dense projection in %s\n", path); return 2; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hip_prefill_dense_i8_parity: %s\n", e.what());
        return 2;
    }
    HCHECK(hipStreamDestroy(s));
    std::printf(g_fail ? "%d checks FAILED\n" : "all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
