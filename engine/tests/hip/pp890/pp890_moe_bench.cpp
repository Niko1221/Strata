// pp890_moe_bench.cpp - PP890-MOE microbenchmark (gfx1150 / Radeon 890M; gfx11 WMMA).
//
// Real expert tiles (a layer of a native GGUF: gate / up / down tensors, [256 experts][rows][K] in the engine's blob layout), a synthetic
// skewed routing of T tokens x top-8 over 256 experts, and
//   path A = the current prompt experts of the gfx1150 table: per expert dequantize gate/up and down to FP16, pf_gemm (wmma_gemm.cu),
//            SwiGLU pass, pf_gemm (the Qwen4-35B-A3B shape: n_embd 2048, n_ff 512)
//   path B = src/prefill/moe_pp890.cuh: fused decode -> LDS -> WMMA kernels, SwiGLU in the gate/up epilogue
// checked against a naive FP32 reference on a few experts (max abs, relative RMS), timed with hipEvents.
//
// build (mini PC, lane tools):  see build_pp890_moe.cmd.   run: pp890_moe_bench.exe --gguf <trunk40.gguf> --gate N --up N --down N [options]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../../../src/prefill/wmma_gemm.h"
#ifdef PP890_WITH_ENGINE   // the engine's own fused experts (moe_fused.cu / moe_fused_iq.cu objects linked in): the reference arm
#include "strata/prefill/moe_fused_iq.hpp"
#endif

#ifndef GRID_PER_WGP
#define GRID_PER_WGP 2   // blocks per WGP of the persistent launches (-DGRID_PER_WGP=n)
#endif
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorName(e_), __FILE__, __LINE__, #x); std::exit(2); } } while (0)

// ---- the engine's names the kernel header expects -------------------------------------------------------------------------
namespace bench {
constexpr int kMaxBatch = 256;
constexpr int kTileRows = 64;
constexpr int kMoeEmbd = 2048;
constexpr int kMoeFF = 512;
struct Batch { int e0 = 0, e1 = 0; const uint8_t* blob[kMaxBatch] = {}; };
struct NativeGeom { int gu_type = 21, d_type = 21; size_t gu_row = 0, d_row = 0, up_off = 0, down_off = 0; };
struct Tables { int32_t *cnt, *off, *fill, *ts; int2* tiles; };
__device__ const uint32_t pp_iq3s_grid_dev[512] = {
#include "pp890_iq3s_grid.inc"
};
#define PP890_IQ3S_GRID (bench::pp_iq3s_grid_dev)
#include "../../../src/prefill/moe_pp890.cuh"
}  // namespace bench
using namespace bench;

// ---- path A: the engine's dequantize kernels (iq_kernels.cu dq_iq3_s, dequant_gu_kernel / dequant_flat_kernel), same arithmetic ----
__device__ const uint8_t kmask_iq2xs_d[8] = {1, 2, 4, 8, 16, 32, 64, 128};
__device__ __forceinline__ void dq_iq3_s_dev(const uint8_t* blk, __half* y, int tid) {
    const int il = tid / 8, ib = tid % 8;
    __half* yy = y + 32 * ib + 8 * il;
    const uint8_t* qs = blk + 2 + 8 * ib;
    const uint8_t qh = blk[66 + ib];
    const uint32_t* gr = pp_iq3s_grid_dev;
    const uint32_t g1 = gr[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)];
    const uint32_t g2 = gr[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)];
    const float d = __half2float(*reinterpret_cast<const __half*>(blk)) * (1 + 2 * ((blk[106 + ib / 2] >> (4 * (ib % 2))) & 0xf));
    const uint8_t signs = blk[74 + 4 * ib + il];
    for (int j = 0; j < 4; ++j) {
        yy[j + 0] = __float2half(d * (float) ((g1 >> (8 * j)) & 255) * ((signs & kmask_iq2xs_d[j + 0]) ? -1.f : 1.f));
        yy[j + 4] = __float2half(d * (float) ((g2 >> (8 * j)) & 255) * ((signs & kmask_iq2xs_d[j + 4]) ? -1.f : 1.f));
    }
}
// gate / up of one expert -> interleaved rows 2r + parity of dst [2 n_ff][n_embd]
__global__ void dequant_gu_kernel(const uint8_t* gate, const uint8_t* up, int64_t per_row, __half* dst) {
    const int64_t i = blockIdx.x;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    dq_iq3_s_dev((parity ? up : gate) + i * 110, dst + ((2 * r + parity) * per_row + c) * 256, threadIdx.x);
}
__global__ void dequant_flat_kernel(const uint8_t* src, __half* dst) {
    const int64_t i = blockIdx.x;
    dq_iq3_s_dev(src + i * 110, dst + i * 256, threadIdx.x);
}
__global__ void gather_rows_kernel(const __half* __restrict__ x, const int32_t* __restrict__ src, __half* __restrict__ xs, int64_t rows, int cols) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint4* s = reinterpret_cast<const uint4*>(x + (size_t) src[r] * cols);
    uint4* d = reinterpret_cast<uint4*>(xs + (size_t) r * cols);
    for (int i = threadIdx.x; i < cols / 8; i += blockDim.x) d[i] = s[i];
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, __half* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kMoeFF) return;
    const int64_t r = i / kMoeFF, k = i % kMoeFF;
    const float g = gu[r * (2 * kMoeFF) + 2 * k], u = gu[r * (2 * kMoeFF) + 2 * k + 1];
    h16[i] = __float2half(fminf(fmaxf(g / (1.0f + __expf(-g)) * u, -65504.f), 65504.f));
}

// ---- naive FP32 references (dq = the path A dequantized FP16 weights of one expert) ----
// H[r][j] = silu(gate_j . x_r) * (up_j . x_r), gate row j = dq row 2j, up row = 2j + 1
__global__ void ref_gu_kernel(const __half* __restrict__ xs, const __half* __restrict__ dq, float* __restrict__ href, int nr) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= kMoeFF || r >= nr) return;
    float g = 0.f, u = 0.f;
    const __half* x = xs + (size_t) r * kMoeEmbd;
    const __half* wg = dq + (size_t) (2 * j) * kMoeEmbd;
    const __half* wu = dq + (size_t) (2 * j + 1) * kMoeEmbd;
    for (int k = 0; k < kMoeEmbd; ++k) { const float xv = __half2float(x[k]); g += xv * __half2float(wg[k]); u += xv * __half2float(wu[k]); }
    href[(size_t) r * kMoeFF + j] = g / (1.0f + expf(-g)) * u;
}
// D[r][n] = sum_k H[r][k] * dqd[n][k]
__global__ void ref_d_kernel(const __half* __restrict__ h, const __half* __restrict__ dqd, float* __restrict__ dref, int nr) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (n >= kMoeEmbd || r >= nr) return;
    float a = 0.f;
    const __half* hr = h + (size_t) r * kMoeFF;
    const __half* w = dqd + (size_t) n * kMoeFF;
    for (int k = 0; k < kMoeFF; ++k) a += __half2float(hr[k]) * __half2float(w[k]);
    dref[(size_t) r * kMoeEmbd + n] = a;
}

// ---- helpers ----
struct Ev {
    hipEvent_t a, b;
    Ev() { CK(hipEventCreate(&a)); CK(hipEventCreate(&b)); }
    void start() { CK(hipEventRecord(a, 0)); }
    float stop() { CK(hipEventRecord(b, 0)); CK(hipEventSynchronize(b)); float ms = 0; CK(hipEventElapsedTime(&ms, a, b)); return ms; }
};
static std::vector<uint8_t> read_at(const std::string& path, uint64_t off, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    f.seekg((std::streamoff) off);
    std::vector<uint8_t> v(n);
    f.read((char*) v.data(), (std::streamsize) n);
    if ((size_t) f.gcount() != n) { std::fprintf(stderr, "short read at %llu\n", (unsigned long long) off); std::exit(1); }
    return v;
}
static float h2f(uint16_t h) { __half x; std::memcpy(&x, &h, 2); return __half2float(x); }
struct Err { double max_abs = 0, rms_err = 0, rms_ref = 0; };
static void acc_err(Err& e, const float* a, const float* ref, size_t n) {
    double s = 0, r = 0;
    for (size_t i = 0; i < n; ++i) { const double d = (double) a[i] - ref[i]; e.max_abs = std::max(e.max_abs, std::fabs(d)); s += d * d; r += (double) ref[i] * ref[i]; }
    e.rms_err += s; e.rms_ref += r;
}
static void print_err(const char* what, const Err& e) {
    std::printf("  %-34s max_abs %.4g  rel_rms %.3e  (ref rms %.4g)\n", what, e.max_abs, std::sqrt(e.rms_err / std::max(1e-300, e.rms_ref)), std::sqrt(e.rms_ref));
}

#include "bench_variants.inc"

int main(int argc, char** argv) {
    std::string gguf;
    uint64_t gate_off = 0, up_off = 0, down_off = 0;
    int T = 4096, K = 8, E = 256, iters = 5, nverify = 6, dm16 = 0;
    double skew = 0.6;
    unsigned seed = 1;
    bool synthetic = false;   // random valid IQ3_S blocks (scale d ~ 3e-4: weights ~ 0.03) instead of a GGUF layer
    int only = 7;   // bitmask: 1 path A timing, 2 the PP890 kernel variants, 4 the engine experts_native arm
    for (int i = 1; i < argc; ++i) {
        auto is = [&](const char* s) { return std::strcmp(argv[i], s) == 0; };
        if (is("--gguf")) gguf = argv[++i];
        else if (is("--gate")) gate_off = std::strtoull(argv[++i], nullptr, 10);
        else if (is("--up")) up_off = std::strtoull(argv[++i], nullptr, 10);
        else if (is("--down")) down_off = std::strtoull(argv[++i], nullptr, 10);
        else if (is("--tokens")) T = std::atoi(argv[++i]);
        else if (is("--iters")) iters = std::atoi(argv[++i]);
        else if (is("--skew")) skew = std::atof(argv[++i]);
        else if (is("--seed")) seed = (unsigned) std::atoi(argv[++i]);
        else if (is("--verify")) nverify = std::atoi(argv[++i]);
        else if (is("--dm16")) dm16 = std::atoi(argv[++i]);
        else if (is("--only")) only = std::atoi(argv[++i]);
        else if (is("--synthetic")) synthetic = true;
        else { std::fprintf(stderr, "unknown arg %s\n", argv[i]); return 1; }
    }
    hipDeviceProp_t prop{};
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("device %s %s, %d CUs(WGPs), clock %d MHz, LDS/block %zu\n", prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.clockRate / 1000, prop.sharedMemPerBlock);

    constexpr size_t GU_ROW = (kMoeEmbd / 256) * 110, D_ROW = (kMoeFF / 256) * 110;
    constexpr size_t GATE_BYTES = (size_t) kMoeFF * GU_ROW, DOWN_BYTES = (size_t) kMoeEmbd * D_ROW;   // per expert, per tensor
    static_assert(GATE_BYTES == DOWN_BYTES, "blob slices");
    const size_t BLOB = 3 * GATE_BYTES;
    std::printf("loading %d experts x %zu bytes from %s\n", E, BLOB, gguf.c_str());
    std::vector<uint8_t> hblob((size_t) E * BLOB);
    if (synthetic) {
        std::mt19937 wr(seed * 7919u + 11u);
        for (auto& b : hblob) b = (uint8_t) wr();
        for (size_t blk = 0; blk < hblob.size() / 110; ++blk) {   // every slice is a whole number of 110-byte IQ3_S blocks; d = a small half
            const float d = 3e-4f * (0.5f + (float) (wr() & 1023) / 1023.0f);
            __half h = __float2half(d);
            std::memcpy(&hblob[blk * 110], &h, 2);
        }
    } else {
        auto g = read_at(gguf, gate_off, (size_t) E * GATE_BYTES);
        auto u = read_at(gguf, up_off, (size_t) E * GATE_BYTES);
        auto d = read_at(gguf, down_off, (size_t) E * DOWN_BYTES);
        for (int e = 0; e < E; ++e) {
            std::memcpy(&hblob[(size_t) e * BLOB], &g[(size_t) e * GATE_BYTES], GATE_BYTES);
            std::memcpy(&hblob[(size_t) e * BLOB + GATE_BYTES], &u[(size_t) e * GATE_BYTES], GATE_BYTES);
            std::memcpy(&hblob[(size_t) e * BLOB + 2 * GATE_BYTES], &d[(size_t) e * DOWN_BYTES], DOWN_BYTES);
        }
    }
    uint8_t* d_blob = nullptr;
    CK(hipMalloc(&d_blob, hblob.size()));
    CK(hipMemcpy(d_blob, hblob.data(), hblob.size(), hipMemcpyHostToDevice));

    // ---- routing: expert popularity exp(N(0, skew)), top-K per token by Gumbel-top-k ----
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> logit(E);
    for (auto& z : logit) z = skew * nd(rng);
    std::vector<std::vector<int>> rows_of(E);
    std::vector<int32_t> hids((size_t) T * K);   // the expert of every (token, k) pair, as the router writes them
    std::uniform_real_distribution<double> ud(1e-12, 1.0);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<double, int>> sc(E);
        for (int e = 0; e < E; ++e) sc[e] = {logit[e] - std::log(-std::log(ud(rng))), e};
        std::partial_sort(sc.begin(), sc.begin() + K, sc.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (int k = 0; k < K; ++k) { rows_of[sc[k].second].push_back(t); hids[(size_t) t * K + k] = sc[k].second; }
    }
    std::vector<int32_t> off(E + 1, 0), cnt(E), hsrc;
    for (int e = 0; e < E; ++e) { cnt[e] = (int) rows_of[e].size(); off[e + 1] = off[e] + cnt[e]; for (int t : rows_of[e]) hsrc.push_back(t); }
    const int64_t NR = off[E];
    {
        std::vector<int> c = cnt; std::sort(c.begin(), c.end());
        std::printf("routing: %d tokens x top-%d over %d experts: rows %lld, per expert min %d p50 %d p90 %d max %d (skew %.2f)\n", T, K, E, (long long) NR, c[0], c[E / 2], c[E * 9 / 10], c[E - 1], skew);
    }
    // tables as fused::group writes them: ts = first 64-row tile of each expert, tiles = {expert, first row}
    std::vector<int32_t> ts(E + 1, 0);
    std::vector<int2> tiles;
    for (int e = 0; e < E; ++e) {
        ts[e] = (int) tiles.size();
        const int nt = (cnt[e] + kTileRows - 1) / kTileRows;
        for (int i = 0; i < nt; ++i) tiles.push_back(make_int2(e, off[e] + i * kTileRows));
    }
    ts[E] = (int) tiles.size();
    tiles.push_back(make_int2(E - 1, off[E]));   // pad: an odd tile count reads one past (h11p pairs tiles)
    tiles.push_back(make_int2(E - 1, off[E]));
    Tables tb{};
    {
        // scratch like the engine: cnt, off, fill, ts, then tiles
        const size_t tiles_at = ((size_t) (4 * E + 2) * 4 + 15) / 16 * 16;
        uint8_t* scratch = nullptr;
        CK(hipMalloc(&scratch, tiles_at + tiles.size() * sizeof(int2)));
        int32_t* p = (int32_t*) scratch;
        tb = {p, p + E, p + 2 * E + 1, p + 3 * E + 1, (int2*) (scratch + tiles_at)};
        CK(hipMemcpy(tb.cnt, cnt.data(), E * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(tb.off, off.data(), (E + 1) * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(tb.ts, ts.data(), (E + 1) * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(tb.tiles, tiles.data(), tiles.size() * sizeof(int2), hipMemcpyHostToDevice));
    }
    int32_t* d_src = nullptr;
    CK(hipMalloc(&d_src, NR * 4));
    CK(hipMemcpy(d_src, hsrc.data(), NR * 4, hipMemcpyHostToDevice));

    // ---- activations ----
    std::vector<uint16_t> hx((size_t) T * kMoeEmbd);
    for (auto& v : hx) { __half h = __float2half((float) nd(rng)); std::memcpy(&v, &h, 2); }
    __half* d_x = nullptr;
    CK(hipMalloc(&d_x, hx.size() * 2));
    CK(hipMemcpy(d_x, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));

    // ---- buffers ----
    __half *d_xs, *d_dqgu, *d_dqd, *d_h_a, *d_h_b;
    float *d_gu, *d_dm_a, *d_dm_b;
    CK(hipMalloc(&d_xs, (size_t) NR * kMoeEmbd * 2));
    CK(hipMalloc(&d_dqgu, (size_t) E * 2 * kMoeFF * kMoeEmbd * 2));
    CK(hipMalloc(&d_dqd, (size_t) E * kMoeEmbd * kMoeFF * 2));
    CK(hipMalloc(&d_gu, (size_t) NR * 2 * kMoeFF * 4));
    CK(hipMalloc(&d_h_a, (size_t) NR * kMoeFF * 2));
    CK(hipMalloc(&d_h_b, (size_t) NR * kMoeFF * 2));
    CK(hipMalloc(&d_dm_a, (size_t) NR * kMoeEmbd * 4));
    CK(hipMalloc(&d_dm_b, (size_t) NR * kMoeEmbd * 4));
    CK(hipMemset(d_h_a, 0, (size_t) NR * kMoeFF * 2));
    CK(hipMemset(d_h_b, 0, (size_t) NR * kMoeFF * 2));
    CK(hipMemset(d_dm_a, 0, (size_t) NR * kMoeEmbd * 4));
    CK(hipMemset(d_dm_b, 0, (size_t) NR * kMoeEmbd * 4));
    rocblas_handle rb;
    if (rocblas_create_handle(&rb) != rocblas_status_success) { std::fprintf(stderr, "rocblas\n"); return 2; }
    auto small_gemm = [&](const __half* X, const __half* W, float* Y, int64_t Tn, int64_t N, int64_t Kk) {
        const float al = 1.f, be = 0.f;
        rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, (rocblas_int) N, (rocblas_int) Tn, (rocblas_int) Kk, &al, W, rocblas_datatype_f16_r, (rocblas_int) Kk,
                        X, rocblas_datatype_f16_r, (rocblas_int) Kk, &be, Y, rocblas_datatype_f32_r, (rocblas_int) N, Y, rocblas_datatype_f32_r, (rocblas_int) N, rocblas_datatype_f32_r,
                        rocblas_gemm_algo_standard, 0, 0);
    };

    // ======== path A ========
    float tA[7] = {0};
    auto run_a = [&](bool timed) {
        Ev ev;
        ev.start();
        gather_rows_kernel<<<(unsigned) NR, 256>>>(d_x, d_src, d_xs, NR, kMoeEmbd);
        float t = ev.stop(); if (timed) tA[0] += t;
        ev.start();
        for (int e = 0; e < E; ++e) {
            const uint8_t* bl = d_blob + (size_t) e * BLOB;
            dequant_gu_kernel<<<dim3(kMoeFF * (kMoeEmbd / 256), 2), 32>>>(bl, bl + GATE_BYTES, kMoeEmbd / 256, d_dqgu + (size_t) e * 2 * kMoeFF * kMoeEmbd);
        }
        t = ev.stop(); if (timed) tA[1] += t;
        ev.start();
        for (int e = 0; e < E; ++e) {
            const uint8_t* bl = d_blob + (size_t) e * BLOB;
            dequant_flat_kernel<<<(unsigned) ((size_t) kMoeEmbd * kMoeFF / 256), 32>>>(bl + 2 * GATE_BYTES, d_dqd + (size_t) e * kMoeEmbd * kMoeFF);
        }
        t = ev.stop(); if (timed) tA[2] += t;
        ev.start();
        for (int e = 0; e < E; ++e) {
            if (cnt[e] == 0) continue;
            const __half* X = d_xs + (size_t) off[e] * kMoeEmbd;
            const __half* W = d_dqgu + (size_t) e * 2 * kMoeFF * kMoeEmbd;
            float* Y = d_gu + (size_t) off[e] * 2 * kMoeFF;
            if (!strata_pf_gemm_f16((const uint16_t*) X, (const uint16_t*) W, Y, cnt[e], 2 * kMoeFF, kMoeEmbd, 2 * kMoeFF, 0.f)) small_gemm(X, W, Y, cnt[e], 2 * kMoeFF, kMoeEmbd);
        }
        t = ev.stop(); if (timed) tA[3] += t;
        ev.start();
        swiglu_il_kernel<<<(unsigned) ((NR * kMoeFF + 255) / 256), 256>>>(d_gu, d_h_a, NR);
        t = ev.stop(); if (timed) tA[4] += t;
        ev.start();
        for (int e = 0; e < E; ++e) {
            if (cnt[e] == 0) continue;
            const __half* X = d_h_a + (size_t) off[e] * kMoeFF;
            const __half* W = d_dqd + (size_t) e * kMoeEmbd * kMoeFF;
            float* Y = d_dm_a + (size_t) off[e] * kMoeEmbd;
            if (!strata_pf_gemm_f16((const uint16_t*) X, (const uint16_t*) W, Y, cnt[e], kMoeEmbd, kMoeFF, kMoeEmbd, 0.f)) small_gemm(X, W, Y, cnt[e], kMoeEmbd, kMoeFF);
        }
        t = ev.stop(); if (timed) tA[5] += t;
    };
    const double flop = 2.0 * (double) NR * ((double) 2 * kMoeFF * kMoeEmbd + (double) kMoeEmbd * kMoeFF);
    {
        run_a(false);
        if (only & 1) for (int i = 0; i < iters; ++i) run_a(true);
        for (float& v : tA) v /= iters;
        tA[6] = tA[0] + tA[1] + tA[2] + tA[3] + tA[4] + tA[5];
        if (only & 1) std::printf("path A (dequant f16 + pf_gemm), ms per layer: gather %.2f  dq_gu %.2f  dq_d %.2f  gemm_gu %.2f  swiglu %.2f  gemm_d %.2f  | total %.2f  (GEMM only %.2f)  eff %.2f TFLOPS\n",
                    tA[0], tA[1], tA[2], tA[3], tA[4], tA[5], tA[6], tA[3] + tA[5], flop / (tA[6] * 1e9));
    }

#include "bench_tail.inc"
