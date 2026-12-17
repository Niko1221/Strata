// STRATA_DENSE_I8 microbenchmark (gfx1030): the dense int8 kernels against each other and against the FP16 path on a model's real matrices.
//
//     hip_dense_i8_bench <dense.gguf> [T ...]          (default T = 256 1024 4096 8192)
//
// Per (format, N, K) of the GGUF's dense projections (the first tensor of each) and T: the minimum over repeats of
//   k1      native_dense_i8 (i8d_kernel) alone, on an image quantized beforehand
//   k1+q    native_dense_i8_quantize_f16 + native_dense_i8
//   k2      native_dense_i8_gen2 (i8e_kernel) alone        k2+q   native_dense_i8_quantize2_f16 + native_dense_i8_gen2
//   fp16    Gemm::native with the route off (the production FP16 path: weight dequant to FP16 + rocBLAS, prompt_f16 I/O)
// times in microseconds (hipEvent around each launch group; each measured call is preceded by an identical warm call), and the achieved dot4 rate of
// k1 / k2 as a fraction of the v_dot4 rate measured on the card at start (cal_dot4: 8 independent chains per lane).  STRATA_BENCH_REPS (default 15).
#include <hip/hip_runtime.h>

#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/dense_i8.hpp"
#include "strata/prefill/gemm.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#define HCHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace sk = strata::kernels;
static double g_peak = 1.0;   // measured v_dot4 rate (cal_dot4)

static bool dense_name(const std::string& n) {
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight", ".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                                     ".attn_output.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
    if (n.rfind("blk.", 0) != 0) return false;
    for (const char* s : suffixes) if (n.size() > std::strlen(s) && n.compare(n.size() - std::strlen(s), std::strlen(s), s) == 0) return true;
    return false;
}

// ---- calibration kernels: what one WGP really does per clock on this card (measured, not from the data sheet)
// 8 independent v_dot4 chains per lane
__global__ void __launch_bounds__(256) cal_dot4(int iters, int* out) {
    int a = (int) threadIdx.x * 0x01010101, b = 0x02030405;
    int c0 = 0, c1 = 1, c2 = 2, c3 = 3, c4 = 4, c5 = 5, c6 = 6, c7 = 7;
    for (int i = 0; i < iters; ++i) {
        asm volatile("v_dot4_i32_i8 %0, %8, %9, %0\n v_dot4_i32_i8 %1, %8, %9, %1\n v_dot4_i32_i8 %2, %8, %9, %2\n v_dot4_i32_i8 %3, %8, %9, %3\n"
                     "v_dot4_i32_i8 %4, %8, %9, %4\n v_dot4_i32_i8 %5, %8, %9, %5\n v_dot4_i32_i8 %6, %8, %9, %6\n v_dot4_i32_i8 %7, %8, %9, %7"
                     : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7) : "v"(a), "v"(b));
    }
    if (c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 == 0x7fffffff) out[0] = 1;
}
// 8 ds_read_b128 per iteration; BC: every lane the same address (broadcast), else lane * 16 (contiguous, conflict-free)
template <bool BC>
__global__ void __launch_bounds__(256) cal_lds(int iters, int* out) {
    __shared__ __attribute__((aligned(16))) uint32_t sm[256 * 4 + 32 * 4];
    for (int i = threadIdx.x; i < 256 * 4 + 128; i += 256) sm[i] = i;
    __syncthreads();
    const uint32_t addr = (uint32_t) (uintptr_t) (BC ? &sm[(threadIdx.x >> 5) * 4] : &sm[(threadIdx.x & 31) * 4 + (threadIdx.x >> 5) * 4]);
    uint32_t x = 0;
    for (int i = 0; i < iters; ++i) {
        uint32_t r[32];
        asm volatile("ds_read_b128 %0, %8\n ds_read_b128 %1, %8 offset:16\n ds_read_b128 %2, %8 offset:32\n ds_read_b128 %3, %8 offset:48\n"
                     "ds_read_b128 %4, %8 offset:64\n ds_read_b128 %5, %8 offset:80\n ds_read_b128 %6, %8 offset:96\n ds_read_b128 %7, %8 offset:112\n s_waitcnt lgkmcnt(0)"
                     : "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[0]), "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[4]),
                       "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[8]), "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[12]),
                       "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[16]), "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[20]),
                       "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[24]), "=v"(*(__attribute__((ext_vector_type(4))) uint32_t*) &r[28])
                     : "v"(addr));
        x ^= r[0] ^ r[5] ^ r[10] ^ r[15] ^ r[16] ^ r[21] ^ r[26] ^ r[31];
    }
    if (x == 0x12345678u) out[0] = 1;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { std::printf("usage: hip_dense_i8_bench <dense.gguf> [T ...]\n"); return 77; }
    std::vector<int64_t> Ts;
    for (int i = 2; i < argc; ++i) Ts.push_back(std::atoll(argv[i]));
    if (Ts.empty()) Ts = {256, 1024, 4096, 8192};
    const int reps = std::getenv("STRATA_BENCH_REPS") ? std::atoi(std::getenv("STRATA_BENCH_REPS")) : 15;
    const bool k3_only = std::getenv("STRATA_BENCH_K3") != nullptr && std::getenv("STRATA_BENCH_K3")[0] == '1';
    if (!sk::native_dense_i8_device_ok()) { std::printf("not a gfx1030: skipped\n"); return 77; }
    hipDeviceProp_t prop{};
    HCHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s: %d WGPs (multiProcessorCount; 2 CUs = 4 SIMD32 each), clock %.0f MHz\n", prop.gcnArchName, prop.multiProcessorCount, prop.clockRate / 1e3);
    hipStream_t s;
    HCHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    HCHECK(hipEventCreate(&e0));
    HCHECK(hipEventCreate(&e1));
    {
        int* dout = nullptr;
        HCHECK(hipMalloc(&dout, 64));
        const int blocks = prop.multiProcessorCount * 16, iters = 20000;
        auto cal = [&](auto launch) {
            float best = 1e30f;
            for (int r = 0; r < 5; ++r) {
                launch();
                HCHECK(hipEventRecord(e0, s));
                launch();
                HCHECK(hipEventRecord(e1, s));
                HCHECK(hipEventSynchronize(e1));
                float ms = 0;
                HCHECK(hipEventElapsedTime(&ms, e0, e1));
                best = std::min(best, ms);
            }
            return best * 1e-3;
        };
        const double td = cal([&] { cal_dot4<<<blocks, 256, 0, s>>>(iters, dout); });
        const double dps = (double) blocks * 256 * iters * 8 / td;
        const double tb = cal([&] { cal_lds<true><<<blocks, 256, 0, s>>>(iters / 4, dout); });
        const double tn = cal([&] { cal_lds<false><<<blocks, 256, 0, s>>>(iters / 4, dout); });
        const double wave_reads = (double) blocks * 8 * (iters / 4) * 8;   // wave-level ds_read_b128 instructions
        std::printf("measured: v_dot4 %.2f Tdot4/s (= %.2f per WGP per clock at %.0f MHz; 4 SIMD32 x 32 lanes = 128 if full rate)\n", dps / 1e12,
                    dps / prop.multiProcessorCount / (prop.clockRate * 1e3), prop.clockRate / 1e3);
        std::printf("measured: ds_read_b128 broadcast %.2f G wave-reads/s (%.2f WGP clocks each), contiguous %.2f G/s (%.2f WGP clocks each)\n",
                    wave_reads / tb / 1e9, prop.multiProcessorCount * (prop.clockRate * 1e3) / (wave_reads / tb), wave_reads / tn / 1e9,
                    prop.multiProcessorCount * (prop.clockRate * 1e3) / (wave_reads / tn));
        g_peak = dps;
        hipFree(dout);
    }
    auto time_us = [&](const std::function<void()>& f) {
        float best = 1e30f;
        for (int r = 0; r < reps; ++r) {
            f();   // warm (same inputs)
            HCHECK(hipEventRecord(e0, s));
            f();
            HCHECK(hipEventRecord(e1, s));
            HCHECK(hipEventSynchronize(e1));
            float ms = 0;
            HCHECK(hipEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        return best * 1000.0f;
    };
    strata::GgufFile g(argv[1]);
    std::map<std::tuple<int, int64_t, int64_t>, int> seen;
    const int64_t Tmax = *std::max_element(Ts.begin(), Ts.end());
    std::printf("%-26s %-6s %6s %6s %6s | %9s %9s %9s %9s %9s | %6s %6s | %5s %5s\n", "tensor", "type", "N", "K", "T", "k1 us", "k1+q us", "k2 us", "k2+q us", "fp16 us",
                "k1 %pk", "k2 %pk", "k2/k1", "k1/16");
    for (const auto& t : g.tensors()) {
        if (!dense_name(t.name) || t.shape.size() != 2 || t.type == 0 || t.type == 1 || t.type == 30) continue;
        const int type = (int) t.type;
        const int64_t N = (int64_t) t.shape[1], K = (int64_t) t.shape[0];
        if (seen[{type, N, K}]++ > 0) continue;
        if (sk::native_dense_i8_refusal(type, N, K) != nullptr) continue;
        const size_t wbytes = ggml_row_size((ggml_type) type, K) * (size_t) N;
        void* dw = nullptr;
        HCHECK(hipMalloc(&dw, wbytes));
        HCHECK(hipMemcpy(dw, g.tensor_data(t), wbytes, hipMemcpyHostToDevice));
        std::vector<uint16_t> xb((size_t) Tmax * K);
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : xb) v = ggml_fp32_to_fp16(nd(rng));
        void *dx = nullptr, *dy = nullptr, *dq1 = nullptr, *dq2 = nullptr;
        HCHECK(hipMalloc(&dx, xb.size() * 2));
        HCHECK(hipMemcpy(dx, xb.data(), xb.size() * 2, hipMemcpyHostToDevice));
        HCHECK(hipMalloc(&dy, (size_t) Tmax * N * 4));
        HCHECK(hipMalloc(&dq1, (size_t) Tmax * sk::native_dense_i8_x_row_bytes(K)));
        HCHECK(hipMalloc(&dq2, (size_t) Tmax * sk::native_dense_i8_x2_row_bytes(K)));
        const bool g2 = sk::native_dense_i8_gen2_takes(type, N, K, dw);
        strata::prefill::Gemm gemm;
        std::string err;
        if (!gemm.init(s, std::max<int64_t>(N * K, (int64_t) 1 << 20), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        gemm.set_f16_io(true);
        for (const int64_t T : Ts) {
            const uint16_t* X = (const uint16_t*) dx;
            sk::native_dense_i8_quantize_f16(X, K, T, K, dq1, s);
            if (k3_only) {
                // STRATA_BENCH_K3=1: kernel 1 (STRATA_DENSE_I8=1) against its =3 form, interleaved rep by rep after a 0.3 s warm-up; outputs compared bitwise
                std::vector<float> y1((size_t) T * N), y3((size_t) T * N);
                sk::native_dense_i8_set_mode(1);
                sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s);
                HCHECK(hipStreamSynchronize(s));   // (s is a non-blocking stream: the copy below does not wait for it)
                HCHECK(hipMemcpy(y1.data(), dy, y1.size() * 4, hipMemcpyDeviceToHost));
                HCHECK(hipMemset(dy, 0xFF, y1.size() * 4));
                HCHECK(hipDeviceSynchronize());
                sk::native_dense_i8_set_mode(3);
                sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s);
                HCHECK(hipStreamSynchronize(s));
                HCHECK(hipMemcpy(y3.data(), dy, y3.size() * 4, hipMemcpyDeviceToHost));
                const bool same = std::memcmp(y1.data(), y3.data(), y1.size() * 4) == 0;
                auto one = [&](int mode) {
                    sk::native_dense_i8_set_mode(mode);
                    HCHECK(hipEventRecord(e0, s));
                    sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s);
                    HCHECK(hipEventRecord(e1, s));
                    HCHECK(hipEventSynchronize(e1));
                    float ms = 0;
                    HCHECK(hipEventElapsedTime(&ms, e0, e1));
                    return ms * 1000.0f;
                };
                {
                    hipEvent_t w0;
                    HCHECK(hipEventCreate(&w0));
                    HCHECK(hipEventRecord(w0, s));
                    for (float el = 0; el < 300.0f;) {
                        sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s);
                        HCHECK(hipEventRecord(e1, s));
                        HCHECK(hipEventSynchronize(e1));
                        HCHECK(hipEventElapsedTime(&el, w0, e1));
                    }
                    hipEventDestroy(w0);
                }
                std::vector<float> t1, t3;
                for (int r = 0; r < reps; ++r) { t1.push_back(one(1)); t3.push_back(one(3)); }
                std::sort(t1.begin(), t1.end());
                std::sort(t3.begin(), t3.end());
                const double dots = (double) T * N * K / 4;
                std::printf("%-26s %-6s %6lld %6lld %6lld | k1 %9.1f med %9.1f | k3 %9.1f med %9.1f | k3/k1 min %.3f med %.3f | k1 %4.1f%% k3 %4.1f%% pk | %s\n",
                            t.name.c_str(), ggml_type_name((ggml_type) type), (long long) N, (long long) K, (long long) T, t1[0], t1[t1.size() / 2], t3[0],
                            t3[t3.size() / 2], t3[0] / t1[0], t3[t3.size() / 2] / t1[t1.size() / 2], 100.0 * dots / (t1[0] * 1e-6) / g_peak,
                            100.0 * dots / (t3[0] * 1e-6) / g_peak, same ? "bitwise" : "DIFFER");
                sk::native_dense_i8_set_mode(-1);
                continue;
            }
            if (g2) sk::native_dense_i8_quantize2_f16(X, K, T, K, dq2, s);
            HCHECK(hipStreamSynchronize(s));
            const float k1 = time_us([&] { sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s); });
            const float k1q = time_us([&] { sk::native_dense_i8_quantize_f16(X, K, T, K, dq1, s); sk::native_dense_i8(type, dw, dq1, (float*) dy, T, N, K, N, s); });
            float k2 = 0, k2q = 0;
            if (g2) {
                k2 = time_us([&] { sk::native_dense_i8_gen2(type, dw, dq2, (float*) dy, T, N, K, N, s); });
                k2q = time_us([&] { sk::native_dense_i8_quantize2_f16(X, K, T, K, dq2, s); sk::native_dense_i8_gen2(type, dw, dq2, (float*) dy, T, N, K, N, s); });
            }
            sk::native_dense_i8_set_mode(0);
            const float f16 = time_us([&] { gemm.native(X, type, dw, (float*) dy, T, N, K, N, 0.0f); });
            sk::native_dense_i8_set_mode(-1);
            const double dots = (double) T * N * K / 4;
            std::printf("%-26s %-6s %6lld %6lld %6lld | %9.1f %9.1f %9.1f %9.1f %9.1f | %5.1f%% %5.1f%% | %5.2f %5.2f\n", t.name.c_str(), ggml_type_name((ggml_type) type),
                        (long long) N, (long long) K, (long long) T, k1, k1q, k2, k2q, f16, 100.0 * dots / (k1 * 1e-6) / g_peak, g2 ? 100.0 * dots / (k2 * 1e-6) / g_peak : 0.0,
                        g2 ? k2 / k1 : 0.0, k1 / f16);
        }
        hipFree(dw); hipFree(dx); hipFree(dy); hipFree(dq1); hipFree(dq2);
    }
    return 0;
}
