// tests/cuda/native_expert_down_ref_test.cpp - native_expert_grouped (gate/up, SwiGLU, q8_1 of H, down) against ggml's own
// dequantization, for the down formats of the i-quant expert packs: the IQ2_XXS / IQ2_XS / IQ2_S downs of Unsloth's
// Qwen4-35B-A3B UD-IQ2_* files (FF 512) next to the down types the engine already had (IQ3_XXS, IQ4_NL, IQ3_S,
// IQ4_XS, Q4_K), which calibrate the check.  Synthetic blobs, no model.  Exit 0 pass, 1 fail, 77 no CUDA device.
//
// Reference, per entry (expert e, token t), in double:
//   x  = token t's q8_1 activation as the kernels read it (d * q per 32 values, from the device's own quantization)
//   g  = Wg_e . x,  u = Wu_e . x            (Wg_e / Wu_e: ggml's to_float of the blob's gate / up rows)
//   h  = silu(g) * u
//   y  = Wd_e . h                           (ref)     and  Wd_e . q8_1(h)  (ref_q: H rounded to int8 per 32 values on the host)
// The kernels round H to q8_1 themselves, so the output is not bitwise anything on the host; its error against `ref` must be
// in line with the error of the down types that were already supported (at most kRatio times the worst of them) and under
// kCeil, and against `ref_q` (the same rounding, done on the host) it must be small (kCeilQ): that one catches a wrong
// decoding of the down weights even where the q8_1 rounding of H would hide it.
#include "strata/kernels/iq_kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

const char* name_of(int t) { return ggml_type_name((ggml_type) t); }

int block_values(int t) { return t == 20 || t == 8 ? 32 : 256; }

// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale at the start of every block
// (2^-13 .. 2^-6; Q4_K: d and dmin 2^-14 .. 2^-11, its 6-bit sub-scales multiply them by up to 63).  Random bytes are
// valid codes for every format here (every grid index is in range), as in native_grouped_parity.
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const int e = t == 12 ? 1 + ex(rng) % 4 : ex(rng);
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
        std::memcpy(&w[o], &h, 2);
        if (t == 12) {
            const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 2], &m, 2);
        }
    }
    return w;
}

// `rows` rows of a matrix of format t with n values per row, dequantized by ggml
std::vector<float> to_float(int t, const uint8_t* m, int64_t rows, int64_t n) {
    const auto* tr = ggml_get_type_traits((ggml_type) t);
    const size_t rb = k::iq_row_bytes(t, n);
    std::vector<float> out((size_t) rows * n);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(m + (size_t) r * rb, out.data() + (size_t) r * n, n);
    return out;
}

// q8_1 (36 bytes per 32 values: half2 {d, d * sum}, then 32 int8) back to floats
std::vector<float> from_q8_1(const std::vector<uint8_t>& q, int64_t rows, int64_t n) {
    std::vector<float> x((size_t) rows * n);
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < n / 32; ++b) {
            const uint8_t* blk = q.data() + ((size_t) r * (n / 32) + b) * 36;
            ggml_fp16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = ggml_fp16_to_fp32(dh);
            for (int i = 0; i < 32; ++i) x[(size_t) r * n + b * 32 + i] = d * (float) (int8_t) blk[4 + i];
        }
    return x;
}

// the q8_1 rounding of one row on the host: per 32 values d = amax / 127 (stored as fp16), q = round(v / d)
void round_q8_1(std::vector<double>& v) {
    for (size_t b = 0; b < v.size(); b += 32) {
        double amax = 0;
        for (size_t i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[b + i]));
        const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16((float) (amax / 127.0)));
        for (size_t i = 0; i < 32; ++i) v[b + i] = d == 0.f ? 0.0 : std::nearbyint(v[b + i] / (amax / 127.0)) * (double) d;
    }
}

struct Err {
    double rms = 0, worst = 0;      // ref:   RMS error / RMS of the reference; the worst row's max |error| / its max |ref|
    double rms_q = 0;               // ref_q: the same RMS ratio
    size_t nonfinite = 0;
};

constexpr double kRatio = 2.0;      // a new down type may be at most this many times worse than the worst calibration type
constexpr double kCeil = 5e-2;      // ... and never above this (RMS against ref)
constexpr double kCeilQ = 1e-2;     // RMS against ref_q (H rounded on the host as the kernels round it)

Err run(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    const int E = 8, T = 16, cap = T * 2;
    const k::NativeExpertLayout L = k::native_expert_layout(gu, dt, H, FF);
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;

    // the experts' blobs: [gate rows | up rows] (format gu, H values each), then the down rows (format dt, FF values each)
    std::vector<std::vector<uint8_t>> blob(E);
    uint8_t* d_blobs = nullptr;
    ck(cudaMalloc(&d_blobs, slot * E), "malloc blobs");
    for (int e = 0; e < E; ++e) {
        blob[e] = random_rows(gu, 2 * FF, H, rng);
        const auto down = random_rows(dt, H, FF, rng);
        blob[e].insert(blob[e].end(), down.begin(), down.end());
        if (blob[e].size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob[e].size(), L.bytes); std::exit(2); }
        ck(cudaMemcpy(d_blobs + slot * e, blob[e].data(), L.bytes, cudaMemcpyHostToDevice), "blob");
    }

    // T tokens' activations, quantized to q8_1 on the device (what the kernels read) and read back for the reference
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    float* d_x = nullptr;
    uint8_t* d_xq = nullptr;
    const size_t xq_bytes = (size_t) T * (H / 32) * 36;
    ck(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    ck(cudaMalloc(&d_xq, xq_bytes), "malloc xq");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    k::quantize_q8_1_rows(d_x, T, H, d_xq, s);
    ck(cudaStreamSynchronize(s), "quantize");
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), d_xq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const std::vector<float> xf = from_q8_1(xq, T, H);

    // routing: each token to 2 distinct experts; entries grouped by expert (one group per expert used), output row = entry
    std::vector<std::vector<int>> by_exp(E);
    std::uniform_int_distribution<int> pick(0, E - 1);
    for (int t = 0; t < T; ++t) {
        const int a = pick(rng);
        int b = pick(rng);
        while (b == a) b = pick(rng);
        by_exp[a].push_back(t);
        by_exp[b].push_back(t);
    }
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start(1, 0), tok, dst, exp_of;
    for (int e = 0; e < E; ++e) {
        if (by_exp[e].empty()) continue;
        ptr.push_back((unsigned long long) (d_blobs + slot * e));
        for (int t : by_exp[e]) { tok.push_back(t); exp_of.push_back(e); dst.push_back((int32_t) dst.size()); }
        start.push_back((int32_t) tok.size());
    }
    const int n_groups = (int) ptr.size();
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_n = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    ck(cudaMalloc(&d_ptr, cap * 8), "malloc ptr");
    ck(cudaMalloc(&d_start, (cap + 1) * 4), "malloc start");
    ck(cudaMalloc(&d_n, 4), "malloc n");
    ck(cudaMalloc(&d_dst, cap * 4), "malloc dst");
    ck(cudaMalloc(&d_tok, cap * 4), "malloc tok");
    ck(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
    ck(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(d_n, &n_groups, 4, cudaMemcpyHostToDevice), "n");
    ck(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst");
    ck(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");

    const size_t scr_bytes = k::native_expert_scratch_bytes(cap, FF);
    void* d_scr = nullptr;
    float* d_out = nullptr;
    ck(cudaMalloc(&d_scr, scr_bytes), "malloc scratch");
    ck(cudaMalloc(&d_out, (size_t) cap * H * 4), "malloc out");
    ck(cudaMemset(d_out, 0xFF, (size_t) cap * H * 4), "memset out");
    k::native_expert_grouped(L, d_ptr, d_start, d_n, d_dst, d_tok, cap, cap, d_xq, d_scr, d_out, s);
    ck(cudaStreamSynchronize(s), "native_expert_grouped");
    const int n_ent = (int) tok.size();
    std::vector<float> out((size_t) n_ent * H);
    ck(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost), "out");

    // the reference, entry by entry
    Err r;
    double se = 0, sr = 0, se_q = 0, sr_q = 0;
    std::vector<std::vector<float>> wg(E), wu(E), wd(E);
    for (int e = 0; e < E; ++e) {
        if (by_exp[e].empty()) continue;
        wg[e] = to_float(gu, blob[e].data(), FF, H);
        wu[e] = to_float(gu, blob[e].data() + L.up_off, FF, H);
        wd[e] = to_float(dt, blob[e].data() + L.down_off, H, FF);
    }
    for (int i = 0; i < n_ent; ++i) {
        const int e = exp_of[i], t = tok[i];
        const float* xt = xf.data() + (size_t) t * H;
        std::vector<double> h(FF);
        for (int64_t f = 0; f < FF; ++f) {
            double g = 0, u = 0;
            const float* rg = wg[e].data() + (size_t) f * H;
            const float* ru = wu[e].data() + (size_t) f * H;
            for (int64_t c = 0; c < H; ++c) { g += (double) rg[c] * xt[c]; u += (double) ru[c] * xt[c]; }
            h[f] = g / (1.0 + std::exp(-g)) * u;
        }
        std::vector<double> hq = h;
        round_q8_1(hq);
        double worst_err = 0, worst_ref = 0;
        for (int64_t o = 0; o < H; ++o) {
            const float* rd = wd[e].data() + (size_t) o * FF;
            double y = 0, yq = 0;
            for (int64_t f = 0; f < FF; ++f) { y += (double) rd[f] * h[f]; yq += (double) rd[f] * hq[f]; }
            const double got = out[(size_t) dst[i] * H + o];
            if (!std::isfinite(got)) { ++r.nonfinite; continue; }
            se += (got - y) * (got - y); sr += y * y;
            se_q += (got - yq) * (got - yq); sr_q += yq * yq;
            worst_err = std::max(worst_err, std::fabs(got - y));
            worst_ref = std::max(worst_ref, std::fabs(y));
        }
        r.worst = std::max(r.worst, worst_ref > 0 ? worst_err / worst_ref : 0.0);
    }
    r.rms = sr > 0 ? std::sqrt(se / sr) : 1.0;
    r.rms_q = sr_q > 0 ? std::sqrt(se_q / sr_q) : 1.0;

    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_n);
    cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_scr); cudaFree(d_out);
    return r;
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("native_expert_down_ref_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(7787);
    const int64_t H = 2048, FF = 512;                       // Qwen4-35B-A3B's expert shape
    const int calib[] = {18, 20, 21, 23, 12};               // IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS, Q4_K downs (already supported)
    const int fresh[] = {16, 17, 22};                       // IQ2_XXS, IQ2_XS, IQ2_S downs
    for (int gu : {16, 17, 22}) {                           // the gate/up types of the UD-IQ2_* files
        double worst_calib = 0;
        for (int dt : calib) {
            if (!k::native_expert_supported(gu, dt, H, FF)) { std::printf("%-8s/%-8s not supported by this build, skipped\n", name_of(gu), name_of(dt)); continue; }
            const Err r = run(gu, dt, H, FF, s, rng);
            worst_calib = std::max(worst_calib, r.rms);
            const bool bad = r.nonfinite || r.rms > kCeil || r.rms_q > kCeilQ;
            std::printf("%-8s/%-8s %lld x %lld  rms %.3e  worst row %.3e  vs host-rounded H %.3e  (calibration)%s\n", name_of(gu), name_of(dt),
                        (long long) H, (long long) FF, r.rms, r.worst, r.rms_q, bad ? "  FAIL" : "");
            g_fail += bad;
        }
        for (int dt : fresh) {
            if (!k::native_expert_supported(gu, dt, H, FF)) {
                std::printf("%-8s/%-8s not supported by this build  FAIL\n", name_of(gu), name_of(dt));
                ++g_fail;
                continue;
            }
            const Err r = run(gu, dt, H, FF, s, rng);
            const bool bad = r.nonfinite || r.rms > kCeil || r.rms_q > kCeilQ || (worst_calib > 0 && r.rms > kRatio * worst_calib);
            std::printf("%-8s/%-8s %lld x %lld  rms %.3e  worst row %.3e  vs host-rounded H %.3e  (calibration worst %.3e)%s\n", name_of(gu),
                        name_of(dt), (long long) H, (long long) FF, r.rms, r.worst, r.rms_q, worst_calib, bad ? "  FAIL" : "");
            g_fail += bad;
        }
    }
    std::printf("native_expert_down_ref_test: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
