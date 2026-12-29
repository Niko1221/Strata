// Standalone HIP test. Compile for gfx1030 and link with glimmer_hip_quant.cu.
#include "hip/glimmer_hip_quant.cuh"
#include "hip/glimmer_hip_kernels.cuh"
#include "hip/glimmer_rdna2_i8.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                                    \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

template <class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { CHECK(hipMalloc(&ptr, n * sizeof(T)) == hipSuccess); }
    ~Buffer() { hipFree(ptr); }
    Buffer(const Buffer&) = delete;
    void upload(const std::vector<T>& src) {
        CHECK(hipMemcpy(ptr, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
    }
    void read(std::vector<T>& dst) {
        CHECK(hipMemcpy(dst.data(), ptr, dst.size() * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
    }
};

static void projections(std::mt19937& rng) {
    constexpr int K = 1024, N = 192, T = 132;
    CHECK(!rdna2::prompt::supported(18, K, N - 1));
    CHECK(!rdna2::prompt::supported(18, K - 32, N));
    CHECK(!rdna2::prompt::supported(12, K, N));
    Buffer<float> x(K * T), actual(T * N);
    Buffer<__half> deq(K * N);
    Buffer<uint8_t> w(N * K), rp(N * K), q(T * K / 32 * 36);
    std::vector<float> hx(K * T), a(T * N);
    std::vector<double> b(T * N);
    for (auto& v : hx)
        v = (int(rng() % 65536) - 32768) / 65536.f;
    x.upload(hx);
    glimmer_quantize_q8_1(x.ptr, q.ptr, K, T, 0);
    std::vector<uint8_t> packed(T * K / 32 * 36);
    q.read(packed);
    std::vector<double> act(T * K);
    for (int i = 0; i < T * K; ++i) {
        const auto* block = packed.data() + (i / 32) * 36;
        __half scale;
        std::memcpy(&scale, block, 2);
        act[i] = double(__half2float(scale)) * static_cast<int8_t>(block[4 + i % 32]);
    }
    // Q4_K is reserved for the DFlash projection. Compare to the direct
    // kernel, including the asymmetric correction from the Q8_1 block sum.
    {
        std::vector<uint8_t> data(N * (K / 256) * 144);
        for (auto& v : data)
            v = rng() % 256;
        for (size_t i = 0; i < data.size(); i += 144) {
            data[i] = data[i + 2] = 0;
            data[i + 1] = 0x18;
            data[i + 3] = 0x1c;
        }
        w.upload(data);
        std::vector<float> ref(T * N);
        for (int rows : {65, 128, 131}) {
            CHECK(glimmer_gemv_q8_1(12, w.ptr, q.ptr, actual.ptr, K, N, rows, nullptr, false));
            actual.read(ref);
            CHECK(hipMemset(actual.ptr, 0xff, T * N * sizeof(float)) == hipSuccess);
            rdna2::prompt::launch(12, w.ptr, q.ptr, actual.ptr, K, N, rows, 0);
            CHECK(hipGetLastError() == hipSuccess);
            actual.read(a);
            double diff = 0, norm = 0;
            for (int i = 0; i < rows * N; ++i) {
                const double delta = double(a[i]) - ref[i];
                diff += delta * delta;
                norm += double(ref[i]) * ref[i];
            }
            CHECK(norm > 0 && diff / norm < 1e-10);
            for (int i = rows * N; i < T * N; ++i)
                CHECK(std::isnan(a[i]));
            std::printf("Q4_K T%d relative L2 %.6g\n", rows, std::sqrt(diff / norm));
        }
    }
    // Use power-of-two scales so the original dequantized weights fit exactly in FP16.
    for (auto [qt, bs] :
         std::vector<std::pair<int, int>>{{11, 110}, {16, 66}, {17, 74}, {18, 98}, {21, 110}, {22, 82}, {23, 136}}) {
        std::vector<uint8_t> data(N * (K / 256) * bs);
        for (auto& v : data)
            v = rng() % 256;
        for (size_t i = 0; i < data.size(); i += bs) {
            const int off = qt == 11 ? 108 : 0;
            // IQ4_XS signed code times the subscale must fit the 11-bit FP16 significand.
            if (qt == 23) {
                data[i + 2] = 0x66;
                data[i + 3] = 0x99;
            }
            data[i + off] = 0;
            data[i + off + 1] = 0x18 + 4 * (rng() % 3);
        }
        w.upload(data);
        const int dst = glimmer_repack_target_qtype(qt);
        if (dst)
            CHECK(glimmer_repack_iq_gpu(qt, w.ptr, dst, rp.ptr, K, N, 0));
        CHECK(glimmer_dequant_tile_fp16(qt, w.ptr, deq.ptr, 0, N, K, 0));
        std::vector<__half> halfs(K * N);
        deq.read(halfs);
        std::vector<double> weights(K * N);
        for (int i = 0; i < K * N; ++i)
            weights[i] = __half2float(halfs[i]);
        for (int t = 0; t < T; ++t)
            for (int n = 0; n < N; ++n) {
                double dot = 0;
                for (int j = 0; j < K; ++j)
                    dot += act[t * K + j] * weights[n * K + j];
                b[t * N + n] = dot;
            }
        for (int fmt : {qt, dst}) {
            if (!fmt)
                continue;
            CHECK(rdna2::prompt::supported(fmt, K, N));
            for (int rows : {65, 128, 131}) {
                CHECK(hipMemset(actual.ptr, 0xff, T * N * 4) == hipSuccess);
                rdna2::prompt::launch(fmt, fmt == qt ? w.ptr : rp.ptr, q.ptr, actual.ptr, K, N, rows, 0);
                CHECK(hipGetLastError() == hipSuccess);
                actual.read(a);
                double diff = 0, norm = 0;
                for (int i = 0; i < rows * N; ++i) {
                    const double delta = double(a[i]) - b[i];
                    diff += delta * delta;
                    norm += double(b[i]) * b[i];
                }
                for (int i = rows * N; i < T * N; ++i)
                    CHECK(std::isnan(a[i]));
                std::printf("Q%d -> Q%d T%d relative L2 %.6g\n", qt, fmt, rows, std::sqrt(diff / norm));
                CHECK(norm > 0 && diff / norm < 1e-10);
            }
        }
    }
}

static void attention(std::mt19937& rng) {
    constexpr int T = 129, H = 32, KV = 2, D = 128, cap = 389;
    Buffer<float> q(T * H * D), out(T * H * D);
    Buffer<int> pos(1);
    Buffer<uint8_t> k(cap * KV * D * 2), v(cap * KV * D * 2);
    std::vector<float> host(T * H * D), a(host.size()), b(host.size());
    for (auto& f : host)
        f = (int(rng() % 1024) - 512) / 512.f;
    q.upload(host);
    const dim3 grid((T + 3) / 4, 2 * KV);
    for (bool nv : {false, true}) {
        // Bound both the FP16 exponents and the E4M3 scales.
        for (auto* buf : {&k, &v}) {
            std::vector<uint8_t> bytes(cap * KV * D * 2);
            for (size_t i = 0; i < bytes.size(); ++i) {
                bytes[i] = rng() % 256;
                if (nv && i % 9 == 0)
                    bytes[i] = 32 + rng() % 24;
                if (!nv && i % 2)
                    bytes[i] = (bytes[i] & 128) | (48 + rng() % 12);
            }
            buf->upload(bytes);
        }
        for (int win : {0, 127}) {
            pos.upload({win ? 371 : 0});
            auto run = [&]<bool Reg>(std::vector<float>& values) {
                CHECK(hipMemset(out.ptr, 0xff, host.size() * 4) == hipSuccess);
                if (nv)
                    kernels::k_gqa_flash_prefill_qad<true, Reg>
                        <<<grid, 256>>>(q.ptr, k.ptr, v.ptr, out.ptr, pos.ptr, T, H, KV, D, win, cap, 0.08838835f);
                else
                    kernels::k_gqa_flash_prefill<Reg><<<grid, 256>>>(q.ptr, reinterpret_cast<__half*>(k.ptr),
                                                                     reinterpret_cast<__half*>(v.ptr), out.ptr, pos.ptr,
                                                                     T, H, KV, D, win, cap, 0.08838835f);
                CHECK(hipGetLastError() == hipSuccess);
                out.read(values);
            };
            run.template operator()<false>(a);
            run.template operator()<true>(b);
            for (float f : a)
                CHECK(std::isfinite(f));
            CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
            std::printf("%s window %d bitwise match\n", nv ? "NVFP4" : "FP16", win);
        }
    }
}

int main() {
    hipDeviceProp_t prop{};
    CHECK(hipGetDeviceProperties(&prop, 0) == hipSuccess);
    if (std::strncmp(prop.gcnArchName, "gfx1030", 7) != 0)
        return 77;
    std::mt19937 rng(391);
    projections(rng);
    attention(rng);
    return 0;
}
