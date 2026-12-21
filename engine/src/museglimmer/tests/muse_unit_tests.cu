// engine/src/museglimmer/tests/muse_unit_tests.cu - self-contained unit tests for the strata-muse kernels that
// muse_impl.cuh declares and the serve engine (muse_engine.cu) runs: GPU only, synthetic data, no model file.
//
// Ported from the upstream engine's engine/src/glimmer/tests/glimmer_unit_tests.cu, added by Strata PR #10460 (suite
// entry #70) by @zacharyblasczyk.  This file keeps the assertions that are reachable without the full engine; the
// upstream suite's SWA causal-isolation/wraparound, prefix/draft KV eviction, TopK-16 selector-chain, Leviathan/ZE
// verify and loader checks need a loaded Model/State or the reference path and stay upstream.
//
// Covered here:
//   * deq32<T> block readers for Q2_K, Q3_K and IQ2_XS against strata::quant::dequant_row (ggml's arithmetic), two
//     256-value superblocks per type so every sub-block index of a row is touched;  plus Q4_0 (18-byte blocks)
//     bitwise against the same reference with edge nibbles and a denormal scale;
//   * the q8/q4 KV cell layout: kv8_stride/kv4_stride, K/V separation, the fp16 scales at the documented offset,
//     the q4 nibble packing, and ring wraparound through k_append8_b/k_append4_b and the kv8_ld/kv4_ld accessors;
//   * the split-KV stage-2 online-softmax merge (k_gqa_attention_q8_split_s2): the exp(m - max)/l_s merge, the
//     -INFINITY/0 empty-split contract (whose part_o is never read), the all-empty zero result, the 64-split
//     maximum and the attention gate.
//
// Build (compile check; no CMake target is added here):
//   nvcc -arch=sm_89 -I engine/include -c engine/src/museglimmer/tests/muse_unit_tests.cu -o muse_unit_tests.o
// The file defines STRATA_RTX30_CUDA itself (the CUDA backend's fence, cmake/backends/cuda.cmake), so no
// build-system define is needed.  A runnable link needs the engine TUs that muse_impl.cuh's (unused) host code
// references - dense_i8_tc and the GGUF reader - plus src/quant/dequant.cpp for dequant_row; the test itself has no
// other input.
//
// Exit code: 0 every check passed, 1 a check failed, 77 no CUDA device.
#ifndef STRATA_RTX30_CUDA
#define STRATA_RTX30_CUDA 1   // the CUDA backend's fence: muse_impl.cuh uses the dense_i8_tc prefill API it gates
#endif
#include "../muse_impl.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

bool ut_expect(bool ok, const char* expr, int line) {
    if (!ok) {
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, expr);
        ++g_failures;
    }
    return ok;
}

/// First difference of a flat expected row is reported; NaNs never compare equal.  `cell` is only a label.
bool ut_row_close(const std::vector<float>& got, const std::vector<float>& want, double tol, const char* what,
                  int line, int cell = -1) {
    char where[128];
    if (cell >= 0) std::snprintf(where, sizeof where, "%s[cell %d]", what, cell);
    else std::snprintf(where, sizeof where, "%s", what);
    if (got.size() != want.size()) {
        std::printf("FAIL %s:%d: %s: %zu values, expected %zu\n", __FILE__, line, where, got.size(), want.size());
        ++g_failures;
        return false;
    }
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double a = got[i], b = want[i];
        const double lim = tol * std::max(1.0, std::fabs(b));
        if (!(a == b) && !(std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= lim)) {
            if (bad++ == 0) first = i;
        }
    }
    if (bad != 0) {
        std::printf("FAIL %s:%d: %s: %zu/%zu values differ (first at %zu: got %.9g want %.9g)\n", __FILE__, line,
                    where, bad, want.size(), first, (double) got[first], (double) want[first]);
        ++g_failures;
        return false;
    }
    return true;
}

/// Launch + device synchronisation check (the launch error is only observable after a sync).
bool ut_cuda(const char* what, int line) {
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL %s:%d: %s: %s\n", __FILE__, line, what, cudaGetErrorString(e));
        ++g_failures;
        return false;
    }
    return true;
}

#define UT_CHECK(expr) ut_expect((expr), #expr, __LINE__)
#define UT_CUDA(what) ut_cuda((what), __LINE__)

/// A device buffer with the host-side upload/download helpers these tests need.
template <class T>
struct UtBuf {
    T* p = nullptr;
    size_t n = 0;

    UtBuf() = default;
    UtBuf(const UtBuf&) = delete;
    UtBuf& operator=(const UtBuf&) = delete;
    ~UtBuf() { if (p != nullptr) cudaFree(p); }

    bool alloc(size_t count) {
        n = count;
        return cudaMalloc((void**) &p, count * sizeof(T)) == cudaSuccess;
    }
    bool upload(const std::vector<T>& src) const {
        return n == src.size() && cudaMemcpy(p, src.data(), n * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    bool download(std::vector<T>& dst) const {
        dst.resize(n);
        return cudaMemcpy(dst.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    bool memset0() { return cudaMemset(p, 0, n * sizeof(T)) == cudaSuccess; }
};

bool ut_alloc_failed(const char* name) {
    std::printf("FAIL %s: device allocation or copy failed\n", name);
    ++g_failures;
    return false;
}

/// A finite fp16 scale in [2^-10, 2^-5): random mantissa, exponent 5..9.
uint16_t ut_sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

// ---- deq32 block readers ----------------------------------------------------------------------------------------

template <int QT>
__global__ void k_ut_deq32(const uint8_t* row, int nchunks, float* out) {
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < nchunks; c += gridDim.x * blockDim.x)
        deq32<QT>(row, c, out + 32 * c);
}

/// One row of random blocks with finite fp16 scales, decoded by deq32 on the device and by dequant_row on the host.
/// The reference follows ggml's arithmetic in the same order; the tolerance only absorbs a different FMA-contraction
/// choice at a trailing multiply-subtract (the readers themselves must agree to a few ulps, and a wrong sub-block,
/// scale nibble or grid table is off by whole percent).
template <int QT>
bool ut_deq32_case(const char* name, strata::quant::Type type, int block_bytes, const std::vector<int>& scale_bytes,
                   std::mt19937& rng) {
    const int before = g_failures;
    constexpr int kValues = 512;   // two 256-value superblocks: every sub-block index of the row is touched
    constexpr int kBlocks = kValues / 256;
    std::vector<uint8_t> row((size_t) kBlocks * block_bytes);
    for (auto& b : row) b = (uint8_t) (rng() & 0xffu);
    for (int i = 0; i < kBlocks; ++i)
        for (int off : scale_bytes) {
            const uint16_t h = ut_sane_half(rng);
            std::memcpy(row.data() + (size_t) i * block_bytes + off, &h, 2);
        }
    const strata::quant::TypeInfo* info = strata::quant::type_info(type);
    UT_CHECK(info != nullptr && info->blck == 256 && (int) info->bytes == block_bytes);

    std::vector<float> want(kValues);
    if (!strata::quant::dequant_row(type, row.data(), want.data(), kValues)) {
        std::printf("FAIL %s: dequant_row does not handle the type\n", name);
        ++g_failures;
        return false;
    }

    UtBuf<uint8_t> d_row;
    UtBuf<float> d_out;
    if (!d_row.alloc(row.size()) || !d_row.upload(row) || !d_out.alloc(kValues)) return ut_alloc_failed(name);
    k_ut_deq32<QT><<<1, 128>>>(d_row.p, kValues / 32, d_out.p);
    std::vector<float> got;
    if (!UT_CUDA(name) || !d_out.download(got)) return false;
    ut_row_close(got, want, 1e-5, name, __LINE__);
    if (g_failures == before) std::printf("[ OK ] %s\n", name);
    return g_failures == before;
}

bool ut_deq32_parity() {
    std::mt19937 rng(20261221u);
    const bool q2 = ut_deq32_case<T_Q2_K>("deq32 Q2_K vs dequant_row", strata::quant::Type::Q2_K, 84, {80, 82}, rng);
    const bool q3 = ut_deq32_case<T_Q3_K>("deq32 Q3_K vs dequant_row", strata::quant::Type::Q3_K, 110, {108}, rng);
    const bool iq = ut_deq32_case<T_IQ2_XS>("deq32 IQ2_XS vs dequant_row", strata::quant::Type::IQ2_XS, 74, {0}, rng);
    const bool q4m = ut_deq32_case<T_Q4_M>("deq32 Q4_M vs dequant_row", strata::quant::Type::Q4_M, 132, {128, 130}, rng);
    return q2 && q3 && iq && q4m;
}

// ---- q8 / q4 KV cells -------------------------------------------------------------------------------------------

/// k_append8_b's arithmetic as the host sees it: amax over each 32-value group, an fp16 scale, round-to-nearest
/// int8.  Returns the value kv8_ld reconstructs, the stored quant byte and the stored scale bits, so the raw cell
/// layout can be checked without going through the accessor.
void ut_kv8_row_ref(const float* x, int nv, std::vector<float>& vals, std::vector<int8_t>& qs,
                    std::vector<uint16_t>& scales) {
    vals.assign(nv, 0.f);
    qs.assign(nv, 0);
    scales.assign(nv / 32, 0);
    for (int g = 0; g < nv / 32; ++g) {
        const float* xg = x + 32 * g;
        float ax = 0.f;
        for (int l = 0; l < 32; ++l) ax = fmaxf(ax, fabsf(xg[l]));
        const float d = fmaxf(ax, 1e-8f) / 127.f;
        const __half dh = __float2half(d);
        scales[g] = __half_as_ushort(dh);
        for (int l = 0; l < 32; ++l) {
            const int8_t q = (int8_t) lrintf(xg[l] / d);
            qs[32 * g + l] = q;
            vals[32 * g + l] = (float) q * __half2float(dh);
        }
    }
}

/// k_append4_b's arithmetic: the same amax and fp16 scale, amax / 7, clamped 0..15 with the +8 bias.
void ut_kv4_row_ref(const float* x, int nv, std::vector<float>& vals, std::vector<int>& qs,
                    std::vector<uint16_t>& scales) {
    vals.assign(nv, 0.f);
    qs.assign(nv, 0);
    scales.assign(nv / 32, 0);
    for (int g = 0; g < nv / 32; ++g) {
        const float* xg = x + 32 * g;
        float ax = 0.f;
        for (int l = 0; l < 32; ++l) ax = fmaxf(ax, fabsf(xg[l]));
        const float d = fmaxf(ax, 1e-8f) / 7.f;
        const __half dh = __float2half(d);
        scales[g] = __half_as_ushort(dh);
        for (int l = 0; l < 32; ++l) {
            const int q = std::min(15, std::max(0, (int) lrintf(xg[l] / d) + 8));
            qs[32 * g + l] = q;
            vals[32 * g + l] = (float) (q - 8) * __half2float(dh);
        }
    }
}

__global__ void k_ut_read_kv8(const int8_t* kc, const int8_t* vc, int stride, int nv, float* out_k, float* out_v) {
    const int c = blockIdx.x, i = threadIdx.x;
    if (i >= nv) return;
    out_k[(size_t) c * nv + i] = kv8_ld(kc + (size_t) c * stride, nv, i);
    out_v[(size_t) c * nv + i] = kv8_ld(vc + (size_t) c * stride, nv, i);
}

__global__ void k_ut_read_kv4(const uint8_t* kc, const uint8_t* vc, int stride, int nv, float* out_k,
                              float* out_v) {
    const int c = blockIdx.x, i = threadIdx.x;
    if (i >= nv) return;
    out_k[(size_t) c * nv + i] = kv4_ld(kc + (size_t) c * stride, nv, i);
    out_v[(size_t) c * nv + i] = kv4_ld(vc + (size_t) c * stride, nv, i);
}

/// The row that wrote `cell` last (k_append8_b/k_append4_b fill grid.y rows in order).
int ut_last_writer(int cell, int pos0, int rows, int ring) {
    for (int t = rows - 1; t >= 0; --t)
        if ((pos0 + t) % ring == cell) return t;
    return -1;
}

std::vector<float> ut_slice(const std::vector<float>& v, int cell, int nv) {
    return std::vector<float>(v.begin() + (size_t) cell * nv, v.begin() + (size_t) (cell + 1) * nv);
}

/// q8 cells: 272 bytes at HKV 2 / D 128 = q[256] then 8 fp16 scales, and the ring index k_append8_b applies.
bool ut_kv8_cells() {
    const int before = g_failures;
    constexpr int HKV = 2, D = 128, nv = HKV * D;
    const int stride = kv8_stride(HKV, D);
    UT_CHECK(stride == 272);          // q[256] + (256/32) fp16 scales
    UT_CHECK(stride % 16 == 0);       // split-KV stage 1 loads char4/float4 from a cell
    UT_CHECK(kv8_stride(1, 64) == 68);

    // Ring wraparound: positions 5..12 over 8 cells land on 5,6,7,0,1,2,3,4 - positions 8..12 wrap to cells 0..4.
    // Every cell has exactly one writer, so the expected row is deterministic (two writers for one cell would race:
    // block order is not defined).
    constexpr int ring = 8, rows = 8, pos0 = 5;
    std::mt19937 rng(20261222u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> k((size_t) rows * nv), v((size_t) rows * nv);
    for (auto& x : k) x = u(rng);
    for (auto& x : v) x = u(rng);

    UtBuf<int8_t> dk, dv;
    UtBuf<float> d_k, d_v, d_ok, d_ov;
    if (!dk.alloc((size_t) ring * stride) || !dv.alloc((size_t) ring * stride) || !d_k.alloc(k.size()) ||
        !d_v.alloc(v.size()) || !d_ok.alloc((size_t) ring * nv) || !d_ov.alloc((size_t) ring * nv))
        return ut_alloc_failed("kv8 ring");
    if (!dk.memset0() || !dv.memset0() || !d_k.upload(k) || !d_v.upload(v)) return ut_alloc_failed("kv8 ring");
    k_append8_b<<<dim3(HKV * D / 32, rows), 32>>>(dk.p, dv.p, d_k.p, d_v.p, pos0, HKV, D, ring);
    if (!UT_CUDA("k_append8_b ring")) return false;
    k_ut_read_kv8<<<ring, nv>>>(dk.p, dv.p, stride, nv, d_ok.p, d_ov.p);
    if (!UT_CUDA("k_ut_read_kv8 ring")) return false;

    std::vector<float> got_k, got_v;
    std::vector<int8_t> raw_k, raw_v;
    if (!d_ok.download(got_k) || !d_ov.download(got_v) || !dk.download(raw_k) || !dv.download(raw_v))
        return ut_alloc_failed("kv8 ring");

    for (int c = 0; c < ring; ++c) {
        const int t = ut_last_writer(c, pos0, rows, ring);
        UT_CHECK(t >= 0);
        if (t < 0) continue;
        std::vector<float> want_k, want_v;
        std::vector<int8_t> qk, qv;
        std::vector<uint16_t> sk, sv;
        ut_kv8_row_ref(k.data() + (size_t) t * nv, nv, want_k, qk, sk);
        ut_kv8_row_ref(v.data() + (size_t) t * nv, nv, want_v, qv, sv);
        ut_row_close(ut_slice(got_k, c, nv), want_k, 0.0, "kv8 K value", __LINE__, c);
        ut_row_close(ut_slice(got_v, c, nv), want_v, 0.0, "kv8 V value", __LINE__, c);

        // The raw cell must be q[0..nv) followed by the fp16 scales: the layout k_attn8 and stage 1 rely on.
        const uint8_t* kc = reinterpret_cast<const uint8_t*>(raw_k.data()) + (size_t) c * stride;
        const uint8_t* vc = reinterpret_cast<const uint8_t*>(raw_v.data()) + (size_t) c * stride;
        bool layout_ok = true;
        for (int g = 0; g < nv / 32; ++g) {
            uint16_t hk = 0, hv = 0;
            std::memcpy(&hk, kc + nv + 2 * g, 2);
            std::memcpy(&hv, vc + nv + 2 * g, 2);
            layout_ok = layout_ok && hk == sk[g] && hv == sv[g];
            for (int l = 0; l < 32; ++l) {
                layout_ok = layout_ok && kc[32 * g + l] == (uint8_t) qk[32 * g + l];
                layout_ok = layout_ok && vc[32 * g + l] == (uint8_t) qv[32 * g + l];
            }
        }
        if (!layout_ok) {
            std::printf("FAIL %s:%d: kv8 cell %d does not match the writer's raw layout (K/V quants or scales)\n",
                        __FILE__, __LINE__, c);
            ++g_failures;
        }
    }

    // ring = 0: the absolute position is the cell index; untouched cells stay zero.
    constexpr int cells2 = 16, rows2 = 2, pos2 = 13;
    std::vector<float> k2((size_t) rows2 * nv), v2((size_t) rows2 * nv);
    for (auto& x : k2) x = u(rng);
    for (auto& x : v2) x = u(rng);
    UtBuf<int8_t> dk2, dv2;
    UtBuf<float> d_k2, d_v2, d_ok2, d_ov2;
    if (!dk2.alloc((size_t) cells2 * stride) || !dv2.alloc((size_t) cells2 * stride) || !d_k2.alloc(k2.size()) ||
        !d_v2.alloc(v2.size()) || !d_ok2.alloc((size_t) cells2 * nv) || !d_ov2.alloc((size_t) cells2 * nv))
        return ut_alloc_failed("kv8 absolute");
    if (!dk2.memset0() || !dv2.memset0() || !d_k2.upload(k2) || !d_v2.upload(v2))
        return ut_alloc_failed("kv8 absolute");
    k_append8_b<<<dim3(HKV * D / 32, rows2), 32>>>(dk2.p, dv2.p, d_k2.p, d_v2.p, pos2, HKV, D, 0);
    if (!UT_CUDA("k_append8_b absolute")) return false;
    k_ut_read_kv8<<<cells2, nv>>>(dk2.p, dv2.p, stride, nv, d_ok2.p, d_ov2.p);
    if (!UT_CUDA("k_ut_read_kv8 absolute")) return false;
    std::vector<float> got_k2, got_v2;
    if (!d_ok2.download(got_k2) || !d_ov2.download(got_v2)) return ut_alloc_failed("kv8 absolute");

    const std::vector<float> zeros(nv, 0.f);
    for (int c = 0; c < cells2; ++c) {
        if (c == pos2 || c == pos2 + 1) {
            const int t = c - pos2;
            std::vector<float> want_k, want_v;
            std::vector<int8_t> qk, qv;
            std::vector<uint16_t> sk, sv;
            ut_kv8_row_ref(k2.data() + (size_t) t * nv, nv, want_k, qk, sk);
            ut_kv8_row_ref(v2.data() + (size_t) t * nv, nv, want_v, qv, sv);
            ut_row_close(ut_slice(got_k2, c, nv), want_k, 0.0, "kv8 K value (ring 0)", __LINE__, c);
            ut_row_close(ut_slice(got_v2, c, nv), want_v, 0.0, "kv8 V value (ring 0)", __LINE__, c);
        } else {
            ut_row_close(ut_slice(got_k2, c, nv), zeros, 0.0, "kv8 untouched K cell", __LINE__, c);
            ut_row_close(ut_slice(got_v2, c, nv), zeros, 0.0, "kv8 untouched V cell", __LINE__, c);
        }
    }

    if (g_failures == before) std::printf("[ OK ] kv8 cell addressing (stride, K/V, scales, ring)\n");
    return g_failures == before;
}

/// q4 cells: 144 bytes at HKV 2 / D 128 = packed nibbles (low nibble = even index) then 8 fp16 scales.
bool ut_kv4_cells() {
    const int before = g_failures;
    constexpr int HKV = 2, D = 128, nv = HKV * D;
    const int stride = kv4_stride(HKV, D);
    UT_CHECK(stride == 144);          // nv/2 packed bytes + (256/32) fp16 scales
    UT_CHECK(stride % 16 == 0);
    UT_CHECK(kv4_stride(1, 64) == 36);

    constexpr int ring = 8, rows = 8, pos0 = 5;
    std::mt19937 rng(20261223u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> k((size_t) rows * nv), v((size_t) rows * nv);
    for (auto& x : k) x = u(rng);
    for (auto& x : v) x = u(rng);

    UtBuf<uint8_t> dk, dv;
    UtBuf<float> d_k, d_v, d_ok, d_ov;
    if (!dk.alloc((size_t) ring * stride) || !dv.alloc((size_t) ring * stride) || !d_k.alloc(k.size()) ||
        !d_v.alloc(v.size()) || !d_ok.alloc((size_t) ring * nv) || !d_ov.alloc((size_t) ring * nv))
        return ut_alloc_failed("kv4 ring");
    if (!dk.memset0() || !dv.memset0() || !d_k.upload(k) || !d_v.upload(v)) return ut_alloc_failed("kv4 ring");
    k_append4_b<<<dim3(HKV * D / 32, rows), 32>>>(dk.p, dv.p, d_k.p, d_v.p, pos0, HKV, D, ring);
    if (!UT_CUDA("k_append4_b ring")) return false;
    k_ut_read_kv4<<<ring, nv>>>(dk.p, dv.p, stride, nv, d_ok.p, d_ov.p);
    if (!UT_CUDA("k_ut_read_kv4 ring")) return false;

    std::vector<float> got_k, got_v;
    std::vector<uint8_t> raw_k, raw_v;
    if (!d_ok.download(got_k) || !d_ov.download(got_v) || !dk.download(raw_k) || !dv.download(raw_v))
        return ut_alloc_failed("kv4 ring");

    for (int c = 0; c < ring; ++c) {
        const int t = ut_last_writer(c, pos0, rows, ring);
        UT_CHECK(t >= 0);
        if (t < 0) continue;
        std::vector<float> want_k, want_v;
        std::vector<int> qk, qv;
        std::vector<uint16_t> sk, sv;
        ut_kv4_row_ref(k.data() + (size_t) t * nv, nv, want_k, qk, sk);
        ut_kv4_row_ref(v.data() + (size_t) t * nv, nv, want_v, qv, sv);
        ut_row_close(ut_slice(got_k, c, nv), want_k, 0.0, "kv4 K value", __LINE__, c);
        ut_row_close(ut_slice(got_v, c, nv), want_v, 0.0, "kv4 V value", __LINE__, c);

        // The raw cell must be the packed nibbles (even index in the low nibble) followed by the fp16 scales.
        const uint8_t* kc = raw_k.data() + (size_t) c * stride;
        const uint8_t* vc = raw_v.data() + (size_t) c * stride;
        bool layout_ok = true;
        for (int g = 0; g < nv / 32; ++g) {
            uint16_t hk = 0, hv = 0;
            std::memcpy(&hk, kc + nv / 2 + 2 * g, 2);
            std::memcpy(&hv, vc + nv / 2 + 2 * g, 2);
            layout_ok = layout_ok && hk == sk[g] && hv == sv[g];
            for (int l = 0; l < 32; ++l) {
                const uint8_t kb = kc[16 * g + l / 2], vb = vc[16 * g + l / 2];
                const int kq = (l & 1) ? (kb >> 4) : (kb & 15);
                const int vq = (l & 1) ? (vb >> 4) : (vb & 15);
                layout_ok = layout_ok && kq == qk[32 * g + l] && vq == qv[32 * g + l];
            }
        }
        if (!layout_ok) {
            std::printf("FAIL %s:%d: kv4 cell %d does not match the writer's raw layout (nibbles or scales)\n",
                        __FILE__, __LINE__, c);
            ++g_failures;
        }
    }

    // ring = 0: absolute position (k_append4_b's other branch), untouched cells stay zero.
    constexpr int cells2 = 16, rows2 = 2, pos2 = 13;
    std::vector<float> k2((size_t) rows2 * nv), v2((size_t) rows2 * nv);
    for (auto& x : k2) x = u(rng);
    for (auto& x : v2) x = u(rng);
    UtBuf<uint8_t> dk2, dv2;
    UtBuf<float> d_k2, d_v2, d_ok2, d_ov2;
    if (!dk2.alloc((size_t) cells2 * stride) || !dv2.alloc((size_t) cells2 * stride) || !d_k2.alloc(k2.size()) ||
        !d_v2.alloc(v2.size()) || !d_ok2.alloc((size_t) cells2 * nv) || !d_ov2.alloc((size_t) cells2 * nv))
        return ut_alloc_failed("kv4 absolute");
    if (!dk2.memset0() || !dv2.memset0() || !d_k2.upload(k2) || !d_v2.upload(v2))
        return ut_alloc_failed("kv4 absolute");
    k_append4_b<<<dim3(HKV * D / 32, rows2), 32>>>(dk2.p, dv2.p, d_k2.p, d_v2.p, pos2, HKV, D, 0);
    if (!UT_CUDA("k_append4_b absolute")) return false;
    k_ut_read_kv4<<<cells2, nv>>>(dk2.p, dv2.p, stride, nv, d_ok2.p, d_ov2.p);
    if (!UT_CUDA("k_ut_read_kv4 absolute")) return false;
    std::vector<float> got_k2, got_v2;
    if (!d_ok2.download(got_k2) || !d_ov2.download(got_v2)) return ut_alloc_failed("kv4 absolute");

    const std::vector<float> zeros(nv, 0.f);
    for (int c = 0; c < cells2; ++c) {
        if (c == pos2 || c == pos2 + 1) {
            const int t = c - pos2;
            std::vector<float> want_k, want_v;
            std::vector<int> qk, qv;
            std::vector<uint16_t> sk, sv;
            ut_kv4_row_ref(k2.data() + (size_t) t * nv, nv, want_k, qk, sk);
            ut_kv4_row_ref(v2.data() + (size_t) t * nv, nv, want_v, qv, sv);
            ut_row_close(ut_slice(got_k2, c, nv), want_k, 0.0, "kv4 K value (ring 0)", __LINE__, c);
            ut_row_close(ut_slice(got_v2, c, nv), want_v, 0.0, "kv4 V value (ring 0)", __LINE__, c);
        } else {
            ut_row_close(ut_slice(got_k2, c, nv), zeros, 0.0, "kv4 untouched K cell", __LINE__, c);
            ut_row_close(ut_slice(got_v2, c, nv), zeros, 0.0, "kv4 untouched V cell", __LINE__, c);
        }
    }

    if (g_failures == before) std::printf("[ OK ] kv4 cell addressing (stride, K/V, nibbles, scales, ring)\n");
    return g_failures == before;
}

// ---- split-KV stage 2 -------------------------------------------------------------------------------------------

/// The stage-2 merge in double precision: w_s = exp(m_s - max m), denom = sum l_s w_s, out = sum o_s w_s / denom,
/// then the attention gate.  An empty split (-INFINITY, l 0) has w_s 0 and its part_o is never looked at.
std::vector<float> ut_split_ref(const std::vector<float>& o, const std::vector<float>& m,
                                const std::vector<float>& l, const std::vector<float>* gate, int T, int H, int D,
                                int splits) {
    const double ninf = -std::numeric_limits<double>::infinity();
    std::vector<float> out((size_t) T * H * D);
    for (int row = 0; row < T; ++row)
        for (int h = 0; h < H; ++h) {
            const size_t base = ((size_t) row * H + h) * splits;
            double mx = ninf;
            for (int s = 0; s < splits; ++s) mx = std::max(mx, (double) m[base + s]);
            std::vector<double> w(splits, 0.0);
            double denom = 0.0;
            if (mx > ninf)
                for (int s = 0; s < splits; ++s)
                    if ((double) m[base + s] > ninf) {
                        w[s] = std::exp((double) m[base + s] - mx);
                        denom += (double) l[base + s] * w[s];
                    }
            for (int d = 0; d < D; ++d) {
                double v = 0.0;
                for (int s = 0; s < splits; ++s)
                    if (w[s] != 0.0) v += (double) o[(base + s) * D + d] * w[s];
                double r = denom > 0.0 ? v / denom : 0.0;
                if (gate != nullptr) r *= 1.0 / (1.0 + std::exp(-(double) (*gate)[((size_t) row * H + h) * D + d]));
                out[((size_t) row * H + h) * D + d] = (float) r;
            }
        }
    return out;
}

bool ut_split_case(const char* name, int T, int H, int D, int splits, int empty_split, bool all_empty,
                   bool with_gate, std::mt19937& rng) {
    const int before = g_failures;
    std::uniform_real_distribution<float> um(-2.f, 2.f), ul(0.5f, 4.f), uv(-1.f, 1.f), ug(-2.f, 2.f);
    std::vector<float> o((size_t) T * H * splits * D), m((size_t) T * H * splits), l((size_t) T * H * splits);
    for (int row = 0; row < T; ++row)
        for (int h = 0; h < H; ++h)
            for (int s = 0; s < splits; ++s) {
                const size_t idx = ((size_t) row * H + h) * splits + s;
                const bool empty = all_empty || s == empty_split;
                m[idx] = empty ? -std::numeric_limits<float>::infinity() : um(rng);
                l[idx] = empty ? 0.f : ul(rng);
                // 12345 is the empty split's garbage: the merge must never read it.
                for (int d = 0; d < D; ++d) o[idx * D + d] = empty ? 12345.f : l[idx] * uv(rng);
            }
    std::vector<float> gate;
    if (with_gate) {
        gate.resize((size_t) T * H * D);
        for (auto& x : gate) x = ug(rng);
    }
    const std::vector<float> want = ut_split_ref(o, m, l, with_gate ? &gate : nullptr, T, H, D, splits);

    UtBuf<float> d_o, d_m, d_l, d_g, d_out;
    if (!d_o.alloc(o.size()) || !d_m.alloc(m.size()) || !d_l.alloc(l.size()) || !d_out.alloc((size_t) T * H * D))
        return ut_alloc_failed(name);
    if (!d_o.upload(o) || !d_m.upload(m) || !d_l.upload(l)) return ut_alloc_failed(name);
    const float* gate_p = nullptr;
    if (with_gate) {
        if (!d_g.alloc(gate.size()) || !d_g.upload(gate)) return ut_alloc_failed(name);
        gate_p = d_g.p;
    }
    k_gqa_attention_q8_split_s2<<<dim3(H, T), 128>>>(d_o.p, d_m.p, d_l.p, d_out.p, gate_p, H, D, splits);
    std::vector<float> got;
    if (!UT_CUDA(name) || !d_out.download(got)) return false;
    // The kernel accumulates up to 64 terms in float; the reference does the same order in double.  A wrong weight,
    // denominator or gate is off by whole percent, so 1e-4 still fails it.
    ut_row_close(got, want, 1e-4, name, __LINE__);
    if (g_failures == before) std::printf("[ OK ] %s\n", name);
    return g_failures == before;
}

bool ut_split_stage2() {
    const int before = g_failures;
    UT_CHECK(kv_splits_max(32, 2, 128) == 64);   // the stage-2 shared arrays hold 64 splits
    UT_CHECK(kv_splits_max(16, 2, 128) == 0);
    std::mt19937 rng(20261224u);
    ut_split_case("split-KV s2 merge (7 splits, one empty, no gate)", 2, 4, 128, 7, 2, false, false, rng);
    ut_split_case("split-KV s2 merge with attention gate", 2, 4, 128, 7, 4, false, true, rng);
    ut_split_case("split-KV s2 all splits empty (zero output)", 1, 2, 128, 5, -1, true, false, rng);
    ut_split_case("split-KV s2 64 splits (stage-2 maximum)", 1, 2, 128, 64, -1, false, true, rng);
    return g_failures == before;
}

// ---- deq32 Q4_0 (18-byte blocks) --------------------------------------------------------------------------------

/// deq32<T_Q4_0> against strata::quant::dequant_row (ggml's dequantize_row_q4_0), bitwise: four blocks with edge
/// nibbles (0 and 15), scales 1.0 / -1.0 and a denormal fp16 scale.  ggml packs values 0..15 in the LOW nibbles of
/// qs[0..15] and 16..31 in the HIGH nibbles - not an even/odd interleave - so a wrong mapping permutes whole halves
/// of every block and fails the bit comparison at value 0.
bool ut_deq32_q4_0() {
    const int before = g_failures;
    constexpr int kBlocks = 4, kValues = 32 * kBlocks;
    const strata::quant::TypeInfo* info = strata::quant::type_info(strata::quant::Type::Q4_0);
    UT_CHECK(info != nullptr && info->blck == 32 && info->bytes == 18);
    UT_CHECK(row_bytes_of(T_Q4_0, 64) == 36);   // (n / 32) * 18 row bookkeeping

    std::vector<uint8_t> row(kBlocks * 18);
    const uint16_t one = 0x3c00, minus_one = 0xbc00, denorm = 0x0001;
    // block 0: d = 1.0, qs[j] alternating 0x0F / 0xF0: every value is an edge (nibble 0 or 15)
    std::memcpy(row.data() + 0 * 18, &one, 2);
    for (int j = 0; j < 16; ++j) row[0 * 18 + 2 + j] = (uint8_t) ((j & 1) ? 0xF0 : 0x0F);
    // block 1: d = 1.0, qs[j] = j | (15 - j) << 4: all 16 low nibbles 0..15, all 16 high nibbles 15..0
    std::memcpy(row.data() + 1 * 18, &one, 2);
    for (int j = 0; j < 16; ++j) row[1 * 18 + 2 + j] = (uint8_t) (j | ((15 - j) << 4));
    // block 2: d = -1.0, qs[j] = 0x00, 0x11, ... 0xFF (both nibbles sweep 0..15 together)
    std::memcpy(row.data() + 2 * 18, &minus_one, 2);
    for (int j = 0; j < 16; ++j) row[2 * 18 + 2 + j] = (uint8_t) (j * 0x11);
    // block 3: denormal scale (fp16 m=1, e=0 = 2^-24; a normal f32), edge nibbles again
    std::memcpy(row.data() + 3 * 18, &denorm, 2);
    for (int j = 0; j < 16; ++j) row[3 * 18 + 2 + j] = (uint8_t) ((j & 1) ? 0xF0 : 0x0F);

    std::vector<float> want(kValues);
    if (!strata::quant::dequant_row(strata::quant::Type::Q4_0, row.data(), want.data(), kValues)) {
        std::printf("FAIL %s: dequant_row does not handle Q4_0\n", __FILE__);
        ++g_failures;
        return false;
    }

    UtBuf<uint8_t> d_row;
    UtBuf<float> d_out;
    if (!d_row.alloc(row.size()) || !d_row.upload(row) || !d_out.alloc(kValues)) return ut_alloc_failed("deq32 Q4_0");
    k_ut_deq32<T_Q4_0><<<1, 128>>>(d_row.p, kValues / 32, d_out.p);   // 4 chunks: every 18-byte block of the row
    std::vector<float> got;
    if (!UT_CUDA("deq32 Q4_0") || !d_out.download(got)) return false;

    for (int i = 0; i < kValues; ++i) {   // bitwise: includes the sign of zero
        uint32_t ga = 0, wb = 0;
        std::memcpy(&ga, &got[i], 4);
        std::memcpy(&wb, &want[i], 4);
        if (ga != wb) {
            std::printf("FAIL %s:%d: deq32 Q4_0: value %d differs bit-wise: got %.9g (0x%08x) want %.9g (0x%08x)\n",
                        __FILE__, __LINE__, i, (double) got[i], ga, (double) want[i], wb);
            ++g_failures;
            break;
        }
    }
    if (g_failures == before) std::printf("[ OK ] deq32 Q4_0 vs dequant_row (bit-exact, edge nibbles, denormal scale)\n");
    return g_failures == before;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    ut_deq32_parity();
    ut_deq32_q4_0();
    ut_kv8_cells();
    ut_kv4_cells();
    ut_split_stage2();
    if (g_failures != 0) {
        std::printf("%d muse unit check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all muse unit checks passed\n");
    return 0;
}
