// engine/tests/dsv41/ds4_lora_cuda_test.cu - Cleanroom GGUF v3 LoRA parser + GPU/host Rank-R parity test.
#include "ds4_lora.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
int g_failures = 0;
#define CHECK(c, m, ...) do { if (!(c)) { std::fprintf(stderr, "FAIL [%s:%d]: " m "\n", __FILE__, __LINE__, ##__VA_ARGS__); ++g_failures; } } while (0)
#define CK(c) do { cudaError_t _e = (c); if (_e != cudaSuccess) { std::fprintf(stderr, "GPU ERROR: %s\n", cudaGetErrorString(_e)); std::exit(1); } } while (0)

template <class T> struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(const std::vector<T>& v) : n(v.size()) {
        CK(cudaMalloc(&p, n * sizeof(T)));
        CK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void upload(const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> download() const { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
    ~DevBuf() { if (p) cudaFree(p); }
};

template <class T> void wr(std::FILE* f, const T& v) { std::fwrite(&v, sizeof(T), 1, f); }
void wr_str(std::FILE* f, const std::string& s) { wr<uint64_t>(f, s.size()); std::fwrite(s.data(), 1, s.size(), f); }

void test_gguf_parser() {
    const std::string path = "ds4_lora_test_tmp.gguf";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "cannot create temp GGUF");
    if (!f) return;
    const std::vector<float> vf32 = {1.25f, -0.5f, 2.0f, -3.5f}, vf16 = {0.5f, -1.0f, 0.25f, 4.0f}, vbf16 = {1.0f, -2.0f, 0.5f, 3.0f};
    std::fwrite("GGUF", 1, 4, f); wr<uint32_t>(f, 3); wr<uint64_t>(f, 3); wr<uint64_t>(f, 2);
    wr_str(f, "adapter.lora_alpha"); wr<uint32_t>(f, 6); wr<float>(f, 8.0f);
    wr_str(f, "general.alignment");  wr<uint32_t>(f, 4); wr<uint32_t>(f, 32);
    auto hdr = [&](const char* nm, uint32_t tt, uint64_t off) {
        wr_str(f, nm); wr<uint32_t>(f, 2); wr<uint64_t>(f, 2); wr<uint64_t>(f, 2); wr<uint32_t>(f, tt); wr<uint64_t>(f, off);
    };
    hdr("t_f32", 0, 0); hdr("t_f16", 1, 32); hdr("t_bf16", 30, 64);
    const int64_t pos = strata::ds4::lora::tell64(f);
    for (int64_t i = 0; i < ((pos + 31) / 32) * 32 - pos; ++i) std::fputc(0, f);
    std::fwrite(vf32.data(), 4, 4, f); for (int i = 0; i < 16; ++i) std::fputc(0, f);
    for (float v : vf16) wr<uint16_t>(f, strata::kernels::f16_from_f32(v));
    for (int i = 0; i < 24; ++i) std::fputc(0, f);
    for (float v : vbf16) { uint32_t b = 0; std::memcpy(&b, &v, 4); wr<uint16_t>(f, (uint16_t) (b >> 16)); }
    std::fclose(f);

    strata::ds4::lora::GgufLora lg; std::string err;
    CHECK(strata::ds4::lora::parse_gguf_lora(path, lg, err), "parse: %s", err.c_str());
    CHECK(std::fabs(lg.alpha - 8.0f) < 1e-6f && lg.tensors.size() == 3, "meta mismatch");
    if (std::FILE* rf = std::fopen(path.c_str(), "rb")) {
        auto chk = [&](const char* nm, const std::vector<float>& ref) {
            std::vector<float> got;
            CHECK(strata::ds4::lora::read_tensor_f32(rf, lg, lg.tensors[nm], 4, got, err), "%s: %s", nm, err.c_str());
            for (size_t i = 0; i < 4; ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-5f, "%s[%zu]", nm, i);
        };
        chk("t_f32", vf32); chk("t_f16", vf16); chk("t_bf16", vbf16);
        std::fclose(rf);
    }
    std::remove(path.c_str());
    std::printf("  [LoRA GGUF v3 parser F32/F16/BF16] PASS\n");
}

void ref_add(const float* x, const float* a, const float* b, float* y, int K, int N, int R, double sc) {
    std::vector<double> pr(R, 0.0);
    for (int c = 0; c < R; ++c)
        for (int k = 0; k < K; ++k) pr[c] += (double) x[k] * (double) a[c * K + k];
    for (int j = 0; j < N; ++j) {
        double d = 0.0;
        for (int c = 0; c < R; ++c) d += (pr[c] * sc) * (double) b[j * R + c];
        y[j] += (float) d;
    }
}

float max_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

void test_rank_parity(int R) {
    using namespace strata::ds4::lora;
    std::mt19937 rng(42 + R);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int T = 4, K = 288, N = 320, n_exp = 8, k_exp = 6;
    const float sc = 1.5f / (float) R;

    auto fill = [&](std::vector<float>& v) { for (float& x : v) x = dist(rng); };
    std::vector<float> hx(T * K), ha(R * K), hb(N * R), hy(T * N);
    fill(hx); fill(ha); fill(hb); fill(hy);

    // 1. Dense kernel
    std::vector<float> href = hy;
    for (int t = 0; t < T; ++t) ref_add(&hx[t * K], ha.data(), hb.data(), &href[t * N], K, N, R, sc);
    DevBuf<float> dx(hx), da(ha), db(hb), dy(hy);
    add_dense(dx.p, Site{da.p, db.p, R, sc}, dy.p, T, K, N, nullptr);
    CK(cudaDeviceSynchronize());
    float e = max_diff(dy.download(), href);
    CHECK(e < 1e-5f, "add_dense rank=%d err=%g", R, e);
    std::printf("  [LoRA add_dense rank=%d] max_err=%.3e PASS\n", R, e);

    // 2. Window routed experts + host CPU-lane helper
    std::vector<float> hxg(T * 8 * K), hrw(T * 8, 0.0f), hea(n_exp * R * K), heb(n_exp * N * R);
    std::vector<int> hridx(T * 8, 0);
    fill(hxg); fill(hea); fill(heb);
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < k_exp; ++p) { hridx[t * 8 + p] = (t * 3 + p) % n_exp; hrw[t * 8 + p] = 0.1f + 0.05f * p; }
    href = hy;
    for (int t = 0; t < T; ++t)
        for (int p = 0; p < k_exp; ++p) {
            const int ex = hridx[t * 8 + p];
            ref_add(&hxg[(t * 8 + p) * K], &hea[ex * R * K], &heb[ex * N * R], &href[t * N], K, N, R, (double) hrw[t * 8 + p] * sc);
        }
    DevBuf<float> dxg(hxg), drw(hrw), dea(hea), deb(heb);
    DevBuf<int> dridx(hridx);
    dy.upload(hy);
    Site s_exp{dea.p, deb.p, R, sc};
    add_win_exps(dxg.p, dridx.p, drw.p, s_exp, dy.p, T, k_exp, n_exp, K, N, nullptr);
    CK(cudaDeviceSynchronize());
    e = max_diff(dy.download(), href);
    CHECK(e < 1e-5f, "add_win_exps rank=%d err=%g", R, e);
    std::printf("  [LoRA add_win_exps rank=%d] max_err=%.3e PASS\n", R, e);

    std::vector<float> hcpu(hy.begin(), hy.begin() + N), hcpu_ref = hcpu;
    add_cpu_exp_row(hxg.data(), hea.data(), heb.data(), hcpu.data(), hridx[0], K, N, R, sc);
    ref_add(hxg.data(), &hea[hridx[0] * R * K], &heb[hridx[0] * N * R], hcpu_ref.data(), K, N, R, sc);
    e = max_diff(hcpu, hcpu_ref);
    CHECK(e < 1e-5f, "add_cpu_exp_row rank=%d err=%g", R, e);
    std::printf("  [LoRA add_cpu_exp_row rank=%d] max_err=%.3e PASS\n", R, e);

    // 3. Chunked prefill run_set FP16 kernel
    const int nrows = 5, i0 = 1, n_slots = 3, row0 = 2;
    const std::vector<int> hbounds = {2, 4, 5, 7}, hv2e = {7, 3, 0, 5, 2, 1, 4, 6};
    std::vector<uint16_t> hh16(nrows * K);
    std::vector<float> hy2(nrows * N), hx16(nrows * K);
    for (size_t i = 0; i < hh16.size(); ++i) { hh16[i] = strata::kernels::f16_from_f32(dist(rng)); hx16[i] = strata::kernels::f32_from_f16(hh16[i]); }
    fill(hy2);
    std::vector<float> href2 = hy2;
    for (int r = 0; r < nrows; ++r) {
        int sl = 0; while (sl + 1 < n_slots && hbounds[sl + 1] <= row0 + r) ++sl;
        const int ex = hv2e[i0 + sl];
        ref_add(&hx16[r * K], &hea[ex * R * K], &heb[ex * N * R], &href2[r * N], K, N, R, sc);
    }
    DevBuf<uint16_t> dh16(hh16);
    DevBuf<int> dbnd(hbounds), dv2e(hv2e);
    DevBuf<float> dy2(hy2);
    add_set_f16(dh16.p, dbnd.p, i0, n_slots, row0, dv2e.p, s_exp, dy2.p, nrows, n_exp, K, N, nullptr);
    CK(cudaDeviceSynchronize());
    e = max_diff(dy2.download(), href2);
    CHECK(e < 1e-5f, "add_set_f16 rank=%d err=%g", R, e);
    std::printf("  [LoRA add_set_f16 rank=%d] max_err=%.3e PASS\n", R, e);
}
}   // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    std::printf("Running strata-dsv41 cleanroom LoRA GGUF + GPU kernel parity tests...\n");
    test_gguf_parser();
    test_rank_parity(1);
    test_rank_parity(4);
    if (g_failures > 0) { std::fprintf(stderr, "FAILED: %d error(s)\n", g_failures); return 1; }
    std::printf("ALL ds4_lora_cuda_test CHECKS PASSED!\n");
    return 0;
}
