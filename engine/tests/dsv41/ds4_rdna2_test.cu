// Standalone HIP comparison of the RDNA2 prompt tiles and slab weight reuse.
#include "ds4_iq.cuh"
#include "ds4_kernels.cuh"
#include "strata/kernels/f16_bits.hpp"
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace iq = strata::ds4::gguf::iq;
using strata::kernels::f16_from_f32;
std::mt19937 rng(1030);

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); std::exit(1); } } while (0)
#define CK(call) do { const cudaError_t rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #call, cudaGetErrorString(rc)); std::exit(1); } } while (0)

template <class T>
struct Buffer {
    T* p = nullptr;
    size_t bytes;
    explicit Buffer(size_t n) : bytes(n * sizeof(T)) {
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemset(p, 0xff, bytes));
    }
    explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
        CK(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice));
    }
    ~Buffer() { CK(cudaFree(p)); }
    void compare(const Buffer& other) const {
        std::vector<T> a(bytes / sizeof(T)), b(a.size());
        CK(cudaMemcpy(a.data(), p, bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), other.p, bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < a.size(); ++i) {
            if constexpr (sizeof(T) == 2) CHECK((a[i] & 0x7c00) != 0x7c00);
            else CHECK(std::isfinite(a[i]));
            if (std::memcmp(&a[i], &b[i], sizeof(T))) {
                std::fprintf(stderr, "mismatch at element %zu: old %g new %g\n", i, (double) a[i], (double) b[i]);
                std::exit(1);
            }
        }
    }
};

void toggle(const char* key, int mode) {
#ifdef _WIN32
    CHECK(_putenv_s(key, mode ? "1" : "0") == 0);
#else
    CHECK(setenv(key, mode ? "1" : "0", 1) == 0);
#endif
}

template <class F>
void bench(const char* name, F run, const char* key = nullptr) {
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    float ms[2] = {};
    for (int mode : {0, 1, 1, 0}) {
        if (key) toggle(key, mode);
        run(mode);
        CK(cudaEventRecord(start, nullptr));
        for (int i = 0; i < 5; ++i) run(mode);
        CK(cudaEventRecord(end, nullptr));
        CK(cudaEventSynchronize(end));
        CK(cudaGetLastError());
        float elapsed;
        CK(cudaEventElapsedTime(&elapsed, start, end));
        ms[mode] += elapsed / 10;
    }
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
    std::printf("  %s old %.4f ms new %.4f ms\n", name, ms[0], ms[1]);
}

// Keep random block codes, but supply finite, small half scales.
std::vector<uint8_t> weights(int type, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    for (auto& b : v) b = (uint8_t) rng();
    const int block = iq::block_bytes(type);
    for (size_t i = 0; i < bytes; i += block) {
        const float scale = type == iq::kIQ1_M ? 0.01f : 0.0002f;
        const uint16_t d = f16_from_f32(std::uniform_real_distribution<float>(0.5f, 1.0f)(rng) * scale);
        if (type == iq::kIQ1_M) {
            for (int j = 0; j < 4; ++j) {
                auto& hi = v[i + 49 + 2 * j];
                hi = (uint8_t) ((hi & 15) | (((d >> (4 * j)) & 15) << 4));
            }
        } else {
            std::memcpy(&v[i], &d, 2);
            if (type == iq::kQ5_K) std::memcpy(&v[i + 2], &d, 2);
        }
    }
    return v;
}

void experts(int type, int D, int FF, const std::vector<int>& counts, int down = 0) {
    if (!down) down = type;
    std::vector<int> bounds{37};   // a set starting inside the sorted rows
    for (int n : counts) bounds.push_back(bounds.back() + n);
    const int rows = bounds.back() - bounds.front();
    std::printf("%s/%s D=%d FF=%d rows=%d\n", iq::name(type), iq::name(down), D, FF, rows);
    std::vector<int> idx(rows);
    for (int& r : idx) r = (int) (rng() % rows);
    std::vector<float> x((size_t) rows * D);
    for (float& f : x) f = std::uniform_real_distribution<float>(-1, 1)(rng);
    const size_t matrix = FF * iq::row_bytes(type, D);
    const size_t stride = 2 * matrix + D * iq::row_bytes(down, FF);
    std::vector<uint8_t> blobs;
    blobs.reserve(stride * counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        auto gu = weights(type, 2 * matrix), dn = weights(down, stride - 2 * matrix);
        blobs.insert(blobs.end(), gu.begin(), gu.end());
        blobs.insert(blobs.end(), dn.begin(), dn.end());
    }
    Buffer<uint8_t> w(blobs);
    Buffer<int> b(bounds), ix(idx);
    Buffer<float> in(x), old_y((size_t) rows * D), new_y((size_t) rows * D);
    Buffer<uint16_t> old_h((size_t) rows * FF), new_h((size_t) rows * FF);
    iq::SetArgs a;
    a.wbase = w.p;
    a.stride = stride;
    a.tr[1] = matrix;
    a.tr[2] = 2 * matrix;
    a.tg = type;
    a.td = down;
    a.bounds = b.p;
    a.row0 = bounds.front();
    a.n_exp = (int) counts.size();
    a.max_rows = *std::max_element(counts.begin(), counts.end());
    a.n_embd = D;
    a.n_ff = FF;
    a.limit = 7;
    a.xf = in.p;
    a.idx = ix.p;
    a.ldx = D;
    a.ldo = FF;
    bench("gate+up", [&](int mode) {
        a.h = mode ? new_h.p : old_h.p;
        CHECK(iq::set_gate_up(a, nullptr));
    }, "DS4_RDNA2_PROMPT");
    old_h.compare(new_h);
    a.ldx = FF;
    a.ldo = D;
    a.xh = old_h.p;
    bench("down", [&](int mode) {
        a.y = mode ? new_y.p : old_y.p;
        CHECK(iq::set_down(a, nullptr));
    }, "DS4_RDNA2_PROMPT");
    old_y.compare(new_y);
}

// Same dequantizer, tile cursor and T,N GEMM as the prompt. Exercise both
// buffers and a miss. The last slab has just one row in the small test.
void projection(cublasHandle_t blas, int T, int N, int K, int cols, int capacity) {
    std::printf("Q5_K T=%d N=%d K=%d columns/tile=%d\n", T, N, K, cols);
    const size_t ld = iq::row_bytes(iq::kQ5_K, K), cap = (size_t) capacity * K;
    Buffer<uint8_t> w(weights(iq::kQ5_K, N * ld));
    std::vector<uint16_t> x((size_t) T * K);
    for (auto& h : x) h = f16_from_f32(std::uniform_real_distribution<float>(-1, 1)(rng));
    Buffer<uint16_t> in(x), tmp((size_t) cols * K), a(cap), b(cap);
    Buffer<float> old_y((size_t) T * N), new_y((size_t) T * N);
    const float one = 1, zero = 0;
    bench("slabs", [&](int mode) {
        float* y = mode ? new_y.p : old_y.p;
        int hits = 0;
        for (int r = 0; r < T; r += 256) {
            iq::SlabWeights saved{{a.p, b.p}, {cap, cap}, r == 0};
            for (int c = 0; c < N; c += cols) {
                const int n = std::min(cols, N - c);
                uint16_t* dst = tmp.p;
                if (!mode || saved.prepare((size_t) n * K, dst))
                    CHECK(iq::dequant_rows(iq::kQ5_K, w.p + c * ld, ld, K, n, dst, false, nullptr));
                else ++hits;
                CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, std::min(256, T - r), K,
                                   &one, dst, CUDA_R_16F, K, in.p + r * K, CUDA_R_16F, K,
                                   &zero, y + r * N + c, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS);
            }
        }
        // Both cases have whole tiles per buffer. The small one must also
        // miss on the last two tiles of every slab.
        if (mode) CHECK(hits == ((T - 1) / 256) * std::min((N + cols - 1) / cols, 2 * (capacity / cols)));
    });
    old_y.compare(new_y);
}
// Replay the cursor for the reported prompt, then the suffix with the
// same borrowed capacity. A's eighth group is the first tile in y.
void layout() {
    const size_t cap = 7233 * 5120 * 2;
    Buffer<uint16_t> x(cap), y(cap);
    for (int T : {7233, 2668}) for (int r = 0; r < T; r += 256) {
        iq::SlabWeights s{{x.p, y.p}, {cap, cap}, r == 0};
        size_t at[2] = {};
        auto tile = [&](int pool, size_t n) {
            uint16_t* dst = nullptr;
            CHECK(s.prepare(n, dst) == (r == 0));
            CHECK(dst == (pool ? y.p : x.p) + at[pool]);
            at[pool] += n;
            CHECK(at[pool] <= cap);
        };
        for (int c = 0; c < 32768; c += 6528) tile(0, std::min(6528, 32768 - c) * 1280);
        for (int g = 0; g < 8; ++g) tile(g == 7, 1024 * 4096);
        for (int b = 0; b < 5; ++b) tile(1, 1024 * 8192);
    }
}

void sparse(int T, int heads, int p0, int t0, int ratio) {
    using namespace strata::ds4;
    constexpr int d = 512, cap = 512;
    AttnRows a{};
    a.gen = 1;
    a.win = 128;
    a.R = ratio;
    a.kcap = cap;
    a.p0 = p0;
    a.t0 = t0;
    std::printf("sparse T=%d heads=%d p0=%d t0=%d R=%d\n", T, heads, p0, t0, ratio);
    std::vector<float> q(T * heads * d), sink(heads);
    for (float& v : q) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (float& v : sink) v = std::uniform_real_distribution<float>(-3, 3)(rng);
    std::vector<uint16_t> win((a.win + t0 + T) * d);
    for (auto& h : win) h = (uint16_t) ((rng() & 0x807f) | 0x3f00);
    std::vector<int> sel(T * cap);
    for (int& i : sel) i = rng() % cap;
    std::vector<uint8_t> kv(cap * kv_row_bytes(kKvFp4, d));
    for (size_t i = 0; i < kv.size(); ++i)
        kv[i] = (uint8_t) (i % kv_row_bytes(kKvFp4, d) < d / 2 ? rng() : rng() % 57);
    Buffer<float> in(q), sk(sink), ref(q.size()), out(q.size());
    Buffer<uint16_t> window(win);
    Buffer<uint8_t> packed(kv);
    Buffer<int> idx(sel);
    bench("packed G=8", [&](int mode) {
        sparse_attn(in.p, window.p, packed.p, idx.p, cap, a, sk.p, heads, d, T, 1 / std::sqrt(float(d)),
                    mode ? out.p : ref.p, nullptr, kKvFp4, 8);
    }, "DS4_RDNA2_PROMPT");
    ref.compare(out);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices || !iq::device_is_rdna2()) {
        std::fprintf(stderr, "SKIP: select a gfx103x device\n");
        return 77;
    }
    toggle("STRATA_DS4_NO_LIGHT", 1);
    for (int type : {iq::kIQ1_M, iq::kIQ2_XXS, iq::kIQ2_XS}) {
        // The 1-row expert shares the launch with longer ones, so it really
        // runs the new tile. A whole set of <= 16 rows uses the old tile.
        experts(type, 512, 256, {1, 0, 15, 16});
        experts(type, 512, 256, {0, 16, 17, 1}, iq::kIQ1_M);
        experts(type, 512, 256, {1, 0, 15, 16, 17, 63, 64, 65, 129});
        experts(type, 5120, 2304, {135, 128, 101});
    }
    layout();
    toggle("DS4_FAST_ATTN", 0);
    sparse(1, 8, 0, 0, 0);
    sparse(67, 8, 0, 0, 0);   // window sizes across all three stage boundaries and 64
    sparse(73, 8, 0, 0, 4);   // mixed window and packed rows, partial tiles
    sparse(65, 64, 4096, 256, 128);
    sparse(256, 64, 4096, 256, 4);
    cublasHandle_t blas;
    CHECK(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
    projection(blas, 513, 385, 1280, 128, 128);
    projection(blas, 1027, 32768, 1280, 6528, 19584);
    std::puts("Experts, cache and sparse outputs finite and bit-identical");
    CHECK(cublasDestroy(blas) == CUBLAS_STATUS_SUCCESS);
    std::puts("PASS");
}
