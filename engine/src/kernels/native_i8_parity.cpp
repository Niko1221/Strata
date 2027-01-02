// src/kernels/native_i8_parity.cpp - native_expert_i8 (our own int8 dot-product tile kernels, src/kernels/cuda/i8_expert.cuh) against
// native_expert_grouped on the same synthetic blobs and the same q8_1 activations.  GPU, no model.
//
//     build/native_i8_parity              the checks (a ctest)
//     STRATA_EXPERT_I8=1 STRATA_EXPERT_I8_KQUANTS=1 build/native_i8_parity --q3k
//     build/native_i8_parity --q3k-off    require rejection in both roles
//
// Both paths compute the same quantized dot (int8 weights x q8_1 activations, the formats' own scales): they differ only where the grouped
// kernels truncate an integer division inside the dot (IQ2_XS / IQ2_S / IQ2_XXS / IQ3_XXS: `/ 8`, `/ 4`, `/ 2`) and in the order of the float
// sums, so the two outputs agree to a small relative RMS (checked below 5e-3 per call; the error of either against FP32 is about 1.5e-2,
// bench: tests/cuda/prefill_expert_paths_bench.cpp).  Per call: every output row of an active entry is finite and written, rows no entry
// maps to are untouched (the NaN pattern is still there), and three runs of the same call give the same bits (the tile order never changes a sum).
// Every gate/up format of the kernel with both down formats; groups of 0, 1, 31..33, 47..49, 63..65 and 130 entries (zero-entry groups too),
// the three tile sizes (STRATA_I8_TM = 2, 3, 4), scattered destinations, random tokens, stale scratch.
#include "strata/core/rdna23_opt.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0, g_run = 0, g_skipped = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    ck(cudaDeviceSynchronize(), "memset sync");   // (a legacy-stream memset may still be queued when the first kernel of the non-blocking stream runs: it zeroed the activations)
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 42: return "Q2_0";
        case 23: return "IQ4_XS";
        case 19: return "IQ1_S";
        case 29: return "IQ1_M";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }

// `rows` rows of `n` values of format t: random bytes (every code is valid for these formats), then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {   // the fp16 scale starts the block: 2^-13 .. 2^-6
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        if (t == 29) {   // IQ1_M: the fp16 scale is spread over the top nibbles of the block's four 16-bit scale words (bytes 48..55)
            for (int i = 0; i < 4; ++i) w[o + 48 + 2 * i + 1] = (uint8_t) ((w[o + 48 + 2 * i + 1] & 0x0F) | (((h >> (4 * i)) & 15) << 4));
            continue;
        }
        if (t == 10) {   // Q2_K puts half d and half dmin at bytes 80..83 (the end of the 84-byte super-block).
            if (o % (32 * rb) < 2 * bs) {
                // Adversarial scales/minima: alternating 15/0 across 16-value halves so a wrong 32-value sum fails loudly.
                for (int j = 0; j < 16; ++j) w[o + j] = (j & 1) ? 0x0Fu : 0xF0u;
                for (int j = 16; j < 80; ++j) w[o + j] = (uint8_t) ((j & 3) * 0x55);
            }
            const uint16_t h2 = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + bs - 4], &h, 2);
            std::memcpy(&w[o + bs - 2], &h2, 2);
            continue;
        }
        if (t == 11 || t == 14) {   // Q3_K and Q6_K put d at the end of the block.
            if (t == 11 && o % (32 * rb) < 2 * bs) {
                // Both alignments, all mask planes and low codes, alternating -32 and +31 scales.
                for (int j = 0; j < 32; ++j) w[o + j] = (uint8_t) ((j & 4) ? 0x55 : 0xaa);
                for (int j = 0; j < 64; ++j) w[o + 32 + j] = (uint8_t) ((j & 3) * 0x55);
                for (int j = 0; j < 12; ++j) w[o + 96 + j] = (j & 1) ? 255 : 0;
            }
            std::memcpy(&w[o + bs - 2], &h, 2);
            continue;
        }
        std::memcpy(&w[o], &h, 2);
        if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m, the second fp16 of the block, either sign
            const uint16_t h2 = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 2], &h2, 2);
        }
    }
    return w;
}

struct Setup {
    k::NativeExpertLayout L;
    int T, cap, n_blobs;
    size_t slot;
    uint8_t *blobs, *xq, *xq8, *scr;   // xq: the q8_1 image of native_expert_grouped; xq8: native_expert_i8's own image (FP32 scales)
    size_t scr_bytes, out_floats;
    float* out;
    unsigned long long* ptr;
    int32_t *start, *n, *dst, *tok;
    int active_lo = 0, active_hi = 0;
    std::vector<int32_t> dst_h;

    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng, cudaStream_t s) {
        L = k::native_expert_layout(gu, dt, H, FF);
        T = tokens;
        cap = T * k_per_token;
        n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            auto blob = random_rows(gu, 2 * FF, H, rng);
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpyAsync(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice, s), "blob");
            ck(cudaStreamSynchronize(s), "blob sync");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        if (gu == 10 || dt == 10 || gu == 11 || dt == 11) std::fill_n(x.begin(), H, 0.f);
        if ((gu == 10 || dt == 10) && T > 1) {
            // Opposing 16-value halves (sum0 = +max, sum1 = -max, sum0 + sum1 = 0) to catch any broken 32-value min sum.
            for (int64_t c = 0; c < H; ++c) x[(size_t) H + (size_t) c] = (c & 31) < 16 ? 1.f : -1.f;
        }
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        xq8 = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::native_expert_i8_quantize(dx, T, H, xq8, s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(xq8); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // groups of these sizes from entry `base` on, each its own blob; every other entry row of `out` is a destination nobody uses
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng, cudaStream_t s) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) (p.size() % (size_t) n_blobs)));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        active_lo = base;
        active_hi = st.back();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);   // scattered rows of `out`
        dst_h = ds;
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpyAsync(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice, s), "ptr");
        ck(cudaMemcpyAsync(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice, s), "start");
        ck(cudaMemcpyAsync(n, &ng, 4, cudaMemcpyHostToDevice, s), "n");
        ck(cudaMemcpyAsync(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice, s), "dst");
        ck(cudaMemcpyAsync(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice, s), "tok");
        ck(cudaStreamSynchronize(s), "plan_sizes h2d");
        return ng;
    }
    std::vector<float> result(bool i8, int junk, cudaStream_t s) {
        ck(cudaMemsetAsync(out, 0xFF, out_floats * 4, s), "memset");   // (on the same stream: a legacy-stream cudaMemset is not ordered against a non-blocking stream)
        ck(cudaMemsetAsync(scr, junk, scr_bytes, s), "memset");
        if (i8) k::native_expert_i8(L, ptr, start, n, dst, tok, cap, cap, xq8, scr, out, s);
        else k::native_expert_grouped(L, ptr, start, n, dst, tok, cap, cap, xq, scr, out, s, 0);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

uint64_t hash_bits(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    return h;
}

// The prompt path's call for a layer the CPU share took experts of (include/strata/prefill/share_own_rule.hpp): the GPU's experts sit in the first `rows_local` rows of the layer's
// rows in groups of 16, the CPU's experts' rows are the LAST block [rows_local, cap) of the layer's output and nobody on the GPU writes them.  Each group is one launch exactly as
// i8grp::run makes it: bounds relative to the group's first row r0, the entry-to-place table the identity from there, the rows' tokens src + r0, the scratch at r0 * (2 * FF) floats,
// the output at out + r0 * H.  Checked against native_expert_grouped on the same layout: the GPU rows are finite and agree (relative RMS under 5e-3), the CPU block is untouched
// (the 0xFF pattern) in both, and a second run gives the same bits.
void check_carved(const Setup& S, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng, int tm, int& bad, double& worst, int& calls) {
    const int E = 20;   // experts of the GPU's part (some with no rows)
    std::uniform_int_distribution<int> cnt_d(0, 14), tk(0, S.T - 1);
    std::vector<int> order, cnt(E), off(E);
    int rows_local = 0;
    for (int e = 0; e < E; ++e) {
        cnt[(size_t) e] = cnt_d(rng);
        off[(size_t) e] = rows_local;
        rows_local += cnt[(size_t) e];
        if (cnt[(size_t) e] > 0) order.push_back(e);
    }
    const int rows_cpu = std::min(S.cap - rows_local, 57);   // the CPU's block after them
    if (rows_cpu <= 0 || order.empty()) return;
    const size_t gu_row = (size_t) 2 * FF;
    uint8_t* scr_i8 = dalloc<uint8_t>((size_t) S.cap * gu_row * 4);
    uint8_t* scr_ref = dalloc<uint8_t>(k::native_expert_scratch_bytes(S.cap, FF));
    float* out_i8 = dalloc<float>((size_t) S.cap * (size_t) H);
    float* out_ref = dalloc<float>((size_t) S.cap * (size_t) H);
    std::vector<int32_t> ident((size_t) S.cap), tok_h((size_t) S.cap);
    std::iota(ident.begin(), ident.end(), 0);
    for (auto& t : tok_h) t = tk(rng);
    int32_t* d_ident = dalloc<int32_t>((size_t) S.cap);
    int32_t* d_tok = dalloc<int32_t>((size_t) S.cap);
    ck(cudaMemcpyAsync(d_ident, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice, s), "ident");
    ck(cudaMemcpyAsync(d_tok, tok_h.data(), tok_h.size() * 4, cudaMemcpyHostToDevice, s), "tok");
    ck(cudaStreamSynchronize(s), "carved init h2d");
    std::vector<std::vector<float>> got(2);   // two runs of the i8 side
    std::vector<float> ref_h;
    for (int pass = 0; pass < 3; ++pass) {   // 0, 1: the int8 kernel (twice), 2: the grouped reference
        const bool i8 = pass < 2;
        float* out = i8 ? out_i8 : out_ref;
        ck(cudaMemsetAsync(out, 0xFF, (size_t) S.cap * (size_t) H * 4, s), "memset out");
        ck(cudaMemsetAsync(i8 ? scr_i8 : scr_ref, pass == 1 ? 0x7F : 0, i8 ? (size_t) S.cap * gu_row * 4 : k::native_expert_scratch_bytes(S.cap, FF), s), "memset scr");
        ck(cudaStreamSynchronize(s), "memset sync");
        for (size_t a = 0; a < order.size(); a += 16) {
            const size_t b = std::min(order.size(), a + 16);
            const int ne = (int) (b - a);
            const int r0 = off[(size_t) order[a]];
            const int nr = off[(size_t) order[b - 1]] + cnt[(size_t) order[b - 1]] - r0;
            std::vector<unsigned long long> p((size_t) ne);
            std::vector<int32_t> st((size_t) ne + 1);
            for (int i = 0; i < ne; ++i) {
                p[(size_t) i] = (unsigned long long) (S.blobs + S.slot * (size_t) (order[a + (size_t) i] % S.n_blobs));
                st[(size_t) i] = off[(size_t) order[a + (size_t) i]] - r0;
            }
            st[(size_t) ne] = nr;
            ck(cudaMemcpyAsync(S.ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice, s), "ptr");
            ck(cudaMemcpyAsync(S.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice, s), "start");
            ck(cudaMemcpyAsync(S.n, &ne, 4, cudaMemcpyHostToDevice, s), "n");
            ck(cudaStreamSynchronize(s), "carved chunk h2d");
            if (i8) k::native_expert_i8(S.L, S.ptr, S.start, S.n, d_ident, d_tok + r0, ne, nr, S.xq8, scr_i8 + (size_t) r0 * gu_row * 4, out + (size_t) r0 * (size_t) H, s);
            else k::native_expert_grouped(S.L, S.ptr, S.start, S.n, d_ident, d_tok + r0, ne, nr, S.xq, scr_ref, out + (size_t) r0 * (size_t) H, s, 0);
            ck(cudaStreamSynchronize(s), "carved sync");
        }
        std::vector<float> o((size_t) S.cap * (size_t) H);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "carved out");
        if (i8) got[(size_t) pass] = std::move(o); else ref_h = std::move(o);
    }
    ++calls;
    bool fail = false;
    if (hash_bits(got[0]) != hash_bits(got[1])) { std::printf("  carved tm %d: the bits changed between runs  FAIL\n", tm); fail = true; }
    double e2 = 0, r2 = 0;
    for (int r = 0; r < S.cap && !fail; ++r)
        for (int64_t col = 0; col < H; ++col) {
            const size_t i = (size_t) r * (size_t) H + (size_t) col;
            uint32_t ua, ur;
            std::memcpy(&ua, &got[0][i], 4);
            std::memcpy(&ur, &ref_h[i], 4);
            if (r >= rows_local) {   // the CPU's block: nobody wrote it
                if (ua != 0xFFFFFFFFu || ur != 0xFFFFFFFFu) { std::printf("  carved tm %d: row %d of the CPU's block was written  FAIL\n", tm, r); fail = true; break; }
                continue;
            }
            if (!std::isfinite(got[0][i]) || !std::isfinite(ref_h[i])) { std::printf("  carved tm %d: row %d col %lld is not finite  FAIL\n", tm, r, (long long) col); fail = true; break; }
            const double d = (double) got[0][i] - (double) ref_h[i];
            e2 += d * d;
            r2 += (double) ref_h[i] * (double) ref_h[i];
        }
    const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    worst = std::max(worst, rel);
    if (!fail && r2 == 0) { std::printf("  carved tm %d: nothing was written  FAIL\n", tm); fail = true; }
    if (!fail && rel > 5e-3) { std::printf("  carved tm %d: relative RMS against grouped %.3e > 5e-3  FAIL\n", tm, rel); fail = true; }
    bad += fail;
    cudaFree(scr_i8); cudaFree(scr_ref); cudaFree(out_i8); cudaFree(out_ref); cudaFree(d_ident); cudaFree(d_tok);
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    const bool kquant = gu == 10 || dt == 10 || gu == 11 || dt == 11;
    const int tokens = 40, kpt = 8;   // cap 320 entries
    // A pair the device does not cover (its smallest tile does not fit the shared memory per block, or the layout is out of range) is skipped, not an error;
    // the earlier pass of another pair may have left a pretended limit in the environment, so ask with the device's own.
#ifdef _WIN32
    _putenv_s("STRATA_I8_SMEM_LIMIT", "0");
#else
    setenv("STRATA_I8_SMEM_LIMIT", "0", 1);
#endif
    if (!k::native_expert_i8_supported(k::native_expert_layout(gu, dt, H, FF))) {
        std::printf("%-8s/%-7s %5lld x %4lld  skipped: not covered on this device\n", name_of(gu), name_of(dt), (long long) H, (long long) FF);
        if (kquant) ++g_fail;   // every requested Q2_K / Q3_K row is required
        ++g_skipped;
        return;
    }
    ++g_run;
    Setup S(gu, dt, H, FF, tokens, kpt, 12, rng, s);
    const std::vector<std::vector<int>> plans = {
        {},                                                // no groups at all
        {1, 0, 31, 32, 33},                                // zero-entry group in the middle
        {47, 48, 49, 0, 63, 64, 65},
        {130, 5},
        {64, 64, 64, 64, 64},
        {200, 5, 63, 0, 33},                               // a group of two 128-entry tiles (the second one partly empty)
        {128, 129, 17},
    };
    int calls = 0, bad = 0;
    double worst = 0;
    // (tile code, shared-memory limit to pretend: 0 = the device's own).  Tile code 8 is variant B (128 entries); with a 48 KB limit (a Pascal card) the
    // call must fall to a tile that fits, or the format is unsupported there (then the pass is skipped).
    std::vector<std::pair<int, int>> tiles{{2, 0}, {3, 0}, {4, 0}, {8, 0}, {8, 49152}, {4, 49152}};
    if (kquant) tiles.emplace_back(5, 0);
    for (const auto& tl : tiles) {
        const int tm = tl.first;
#ifdef _WIN32
        _putenv_s("STRATA_I8_TM", std::to_string(tm).c_str());
        _putenv_s("STRATA_I8_SMEM_LIMIT", std::to_string(tl.second).c_str());
#else
        setenv("STRATA_I8_TM", std::to_string(tm).c_str(), 1);
        setenv("STRATA_I8_SMEM_LIMIT", std::to_string(tl.second).c_str(), 1);
#endif
        if (tl.second && !k::native_expert_i8_supported(S.L)) {
            if (kquant) ++bad;
            continue;
        }
        bool checked_launch = false;
        for (const int base : {0, 9}) {
            for (const auto& sizes : plans) {
                int total = 0;
                for (int m : sizes) total += m;
                if (base + total > S.cap) continue;
                S.plan_sizes(sizes, base, rng, s);
                set_env("STRATA_I8_N8", "0");   // the 16-entry slices: the reference of the bit check below, whatever the class default is
                const auto ref = S.result(false, 0x00, s);
                const auto a = S.result(true, 0x00, s);
                const auto b = S.result(true, 0x7F, s);
                const auto c = S.result(true, 0x00, s);
                ++calls;
                bool fail = false;
                if (hash_bits(a) != hash_bits(b) || hash_bits(a) != hash_bits(c)) { std::printf("  tm %d base %d: the bits changed between runs  FAIL\n", tm, base); fail = true; }
                if (kquant && total && !checked_launch) {
                    checked_launch = true;
                    const auto launch = k::native_expert_i8_last_launch();
                    const size_t limit = k::native_expert_i8_smem_limit();
                    std::printf("  requested %d limit %zu -> tile %d gu %zu (%d) down %zu (%d)\n", tm, limit,
                                launch.tile, launch.gu_bytes, launch.gu_err, launch.down_bytes, launch.down_err);
                    // All required pairs fit tile 3 in 48 KiB. Tile 4 needs 49,168 B
                    // for Q3_K without activation sums, or 51,216 B when either side has activation sums (Q2_K / Q4_K / Q5_K / Q5_1).
                    // #11154: with STRATA_RDNA23=1 on supported RDNA2/RDNA3 cards, Q3_K pairs take tile 8 (51,712 B or 53,760 B with min).
                    const bool has_min = gu == 10 || dt == 10 || gu == 12 || dt == 12 || gu == 13 || dt == 13 || dt == 7;
                    const size_t t8_need = has_min ? 53760u : 51712u;
                    const bool want_t8 = tm >= 8 && strata::core::rdna23_active() &&
                                         k::i8_tile8_allowed(gu, dt, true) && limit >= t8_need;
                    const int expected = tm <= 3 ? tm : want_t8 ? 8 : limit >= (has_min ? 51216u : 49168u) ? 4 : 3;
                    if (launch.tile != expected || launch.gu_err || launch.down_err ||
                        launch.gu_bytes > limit || launch.down_bytes > limit) {
                        std::printf("  expected tile %d within %zu bytes  FAIL\n", expected, limit);
                        fail = true;
                    }
                }
                if (tm <= 4 || kquant) {   // tile codes 2-4 also run as 8-entry slices (STRATA_I8_N8=1): the same terms in the same order, so the same bits
                    set_env("STRATA_I8_N8", "1");
                    const auto d8 = S.result(true, 0x7F, s);
                    set_env("STRATA_I8_N8", "0");
                    if (hash_bits(a) != hash_bits(d8)) { std::printf("  tm %d base %d: 8-entry slices (N8) changed the bits  FAIL\n", tm, base); fail = true; }
                }
                std::vector<char> active((size_t) S.cap, 0);
                for (int e = S.active_lo; e < S.active_hi; ++e) active[(size_t) S.dst_h[(size_t) e]] = 1;
                double e2 = 0, r2 = 0;
                for (int r = 0; r < S.cap && !fail; ++r) {
                    for (int64_t col = 0; col < H; ++col) {
                        const size_t i = (size_t) r * (size_t) H + (size_t) col;
                        uint32_t ua;
                        std::memcpy(&ua, &a[i], 4);
                        if (!active[(size_t) r]) {
                            if (ua != 0xFFFFFFFFu) { std::printf("  tm %d: row %d (no entry) was written  FAIL\n", tm, r); fail = true; break; }
                            continue;
                        }
                        if (!std::isfinite(a[i]) || !std::isfinite(ref[i])) { std::printf("  tm %d: row %d col %lld is not finite  FAIL\n", tm, r, (long long) col); fail = true; break; }
                        const double d = (double) a[i] - (double) ref[i];
                        e2 += d * d;
                        r2 += (double) ref[i] * (double) ref[i];
                    }
                }
                const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0;
                worst = std::max(worst, rel);
                if (!fail && (r2 == 0 && total > 0)) {
                    double mr = 0, ma = 0;
                    size_t nzr = 0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        if (std::isfinite(ref[i])) mr = std::max(mr, (double) std::fabs(ref[i]));
                        if (std::isfinite(a[i])) ma = std::max(ma, (double) std::fabs(a[i]));
                        nzr += ref[i] != 0.0f && std::isfinite(ref[i]);
                    }
                    std::printf("  tm %d base %d: nothing was written  FAIL (entries %d, active rows %d; max |grouped| %.3e, max |i8| %.3e, non-zero finite grouped %zu)\n", tm, base,
                                total, (int) std::count(active.begin(), active.end(), (char) 1), mr, ma, nzr);
                    fail = true;
                }
                if (!fail && rel > 5e-3) { std::printf("  tm %d base %d: relative RMS against grouped %.3e > 5e-3  FAIL\n", tm, base, rel); fail = true; }
                bad += fail;
            }
        }
    }
    set_env("STRATA_I8_SMEM_LIMIT", "0");
    for (const int tm : {2, 3, 4, 8}) {   // the carved layer of a CPU share (check_carved), the device's own limit
        set_env("STRATA_I8_TM", std::to_string(tm).c_str());
        check_carved(S, H, FF, s, rng, tm, bad, worst, calls);
    }
    std::printf("%-8s/%-7s %5lld x %4lld  %d calls: %s (worst relative RMS against grouped %.3e)\n", name_of(gu), name_of(dt), (long long) H,
                (long long) FF, calls, bad ? "FAIL" : "ok", worst);
    g_fail += bad;
}

// Test support before the usual skip logic. These are the new pairs from the
// Q3_K and Q4_K_S packs whose other projection already has a decoder.
int check_q3k(bool enabled, bool prompt, cudaStream_t s, std::mt19937& rng) {
    const auto layout = [](int gu, int dt) { return k::native_expert_layout(gu, dt, 2048, 512); };
    const auto reject = [](const k::NativeExpertLayout& l) {
        if (k::native_expert_i8_supported(l)) {
            std::fprintf(stderr, "unexpected support for %d/%d at %lld x %lld\n", l.gu_type, l.d_type, (long long) l.n_embd, (long long) l.n_ff);
            ++g_fail;
        }
    };
    reject(layout(10, 11));
    reject(layout(11, 10));
    reject(k::native_expert_layout(11, 42, 2560, 512));
    auto partial = layout(42, 11);
    partial.n_ff = 640;   // do not ask the layout builder to form a partial block
    reject(partial);
    auto special = layout(11, 11);
    special.gu_nib = true;
    reject(special);
    special.gu_nib = false;
    special.tail_off = 1;
    reject(special);
    special.tail_off = 0;
    special.had_block = 32;
    reject(special);
    special.had_block = 0;
    special.bytes = size_t(1) << 32;
    reject(special);
    const bool q4_down = k::native_expert_i8_supported(layout(42, 12));
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
    if (enabled && !q4_down) {
        std::fprintf(stderr, "missing CUDA Q4_K down control\n");
        ++g_fail;
    }
#endif
    for (const auto& pair : std::vector<std::pair<int, int>>{{11, 11}, {11, 12}, {11, 42}, {11, 23}, {23, 11}, {42, 11}}) {
        const auto l = layout(pair.first, pair.second);
        const bool want = enabled && (pair.second != 12 || q4_down);
        const bool supported = k::native_expert_i8_supported(l);
        const bool routed = k::native_expert_i8_prompt(l, 256);
        std::printf("Q3_K %d/%d support %d prompt %d expected %d/%d\n", pair.first, pair.second, supported, routed, want, want && prompt);
        if (supported != want || routed != (want && prompt) || k::native_expert_i8_prompt(l, 255)) ++g_fail;
        if (want && prompt && supported) check(pair.first, pair.second, 2048, 512, s, rng);
    }
    std::printf("native_i8_parity Q3_K: %s (%d rows, %d skipped)\n", g_fail ? "FAILED" : "all ok", g_run, g_skipped);
    return g_fail ? 1 : 0;
}

// Test Q2_K (+ Q3_K) support and parity under STRATA_EXPERT_I8_KQUANTS=2.
int check_q2k(bool enabled, bool prompt, cudaStream_t s, std::mt19937& rng) {
    const auto layout = [](int gu, int dt) { return k::native_expert_layout(gu, dt, 2048, 512); };
    const auto reject = [](const k::NativeExpertLayout& l) {
        if (k::native_expert_i8_supported(l)) {
            std::fprintf(stderr, "unexpected support for %d/%d at %lld x %lld\n", l.gu_type, l.d_type, (long long) l.n_embd, (long long) l.n_ff);
            ++g_fail;
        }
    };
    reject(k::native_expert_layout(10, 42, 2560, 512));
    auto partial = layout(42, 10);
    partial.n_ff = 640;   // do not ask the layout builder to form a partial block
    reject(partial);
    auto special = layout(10, 10);
    special.gu_nib = true;
    reject(special);
    special.gu_nib = false;
    special.tail_off = 1;
    reject(special);
    special.tail_off = 0;
    special.had_block = 32;
    reject(special);
    special.had_block = 0;
    special.bytes = size_t(1) << 32;
    reject(special);
    const bool q4_down = k::native_expert_i8_supported(layout(42, 12));
    for (const auto& pair : std::vector<std::pair<int, int>>{{10, 10}, {10, 11}, {11, 10}, {13, 10}, {42, 10}, {10, 12}, {10, 23}, {11, 23}, {11, 11}}) {
        const auto l = layout(pair.first, pair.second);
        const bool want = enabled && (pair.second != 12 || q4_down);
        const bool supported = k::native_expert_i8_supported(l);
        const bool routed = k::native_expert_i8_prompt(l, 256);
        std::printf("Q2_K %d/%d support %d prompt %d expected %d/%d\n", pair.first, pair.second, supported, routed, want, want && prompt);
        if (supported != want || routed != (want && prompt) || k::native_expert_i8_prompt(l, 255)) ++g_fail;
        if (want && prompt && supported) check(pair.first, pair.second, 2048, 512, s, rng);
    }
    std::printf("native_i8_parity Q2_K: %s (%d rows, %d skipped)\n", g_fail ? "FAILED" : "all ok", g_run, g_skipped);
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU device: skipped\n"); return 77; }
    {   // for the log: what the device reports (the call's own limit is one of its own to find: i8_smem_limit)
        int dev = 0, a = 0, b = 0, mj = 0, mn = 0;
        cudaGetDevice(&dev);
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        cudaDeviceGetAttribute(&a, hipDeviceAttributeMaxSharedMemoryPerBlock, dev);
#else
        cudaDeviceGetAttribute(&a, cudaDevAttrMaxSharedMemoryPerBlock, dev);
#endif
        cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
        cudaFree(nullptr);
        std::printf("device: sm_%d%d, shared memory per block %d bytes, opt-in %d bytes\n", mj, mn, a, b);
        // to stderr (the result lines on stdout stay the same on every card): the limit the call uses, and which sizes an empty kernel really launches with (1 yes, 0 refused,
        // -1 not available): 49152 = 48 KB, then the sizes the iteration-3 and later tiles of IQ2_S ask for (TM 2 / 3 / 4: 41,088 / 46,272 / 51,456 bytes; later sources 51,328 / 56,512 / 61,696)
        std::fprintf(stderr, "i8 shared-memory limit used by the call: %zu bytes\n", k::native_expert_i8_smem_limit());
        std::fprintf(stderr, "empty-kernel launch with dynamic shared memory:");
        for (const size_t sz : {(size_t) 41088, (size_t) 46272, (size_t) 49152, (size_t) 49408, (size_t) 51328, (size_t) 51456, (size_t) 56512, (size_t) 61696, (size_t) 65536})
            std::fprintf(stderr, " %zu %s", sz, k::native_expert_i8_probe_launch(sz) == 1 ? "ok" : k::native_expert_i8_probe_launch(sz) == 0 ? "REFUSED" : "n/a");
        std::fprintf(stderr, "\n");
    }
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261112);
    if (argc > 1) {
        if (!std::strcmp(argv[1], "--q3k")) return check_q3k(true, true, s, rng);
        if (!std::strcmp(argv[1], "--q3k-off")) return check_q3k(false, false, s, rng);
        if (!std::strcmp(argv[1], "--q3k-prompt-off")) return check_q3k(true, false, s, rng);
        if (!std::strcmp(argv[1], "--q2k")) return check_q2k(true, true, s, rng);
        if (!std::strcmp(argv[1], "--q2k-off")) return check_q2k(false, false, s, rng);
        if (!std::strcmp(argv[1], "--q2k-prompt-off")) return check_q2k(true, false, s, rng);
        return 2;
    }
    for (const int gu : {16, 17, 18, 21, 22})
        for (const int dt : {20, 42}) {
            check(gu, dt, 512, 256, s, rng);
            if (gu == 22 || dt == 42 || gu == 18) check(gu, dt, 2560, 640, s, rng);
        }
    // second wave: gate/up IQ4_XS, IQ1_M and Q2_0, down Q5_0 and Q8_0 (after the first-wave rows, so those lines keep their place)
    for (const auto& pr : std::vector<std::pair<int, int>>{{23, 20}, {23, 42}, {23, 6}, {19, 20}, {19, 42}, {19, 8}, {29, 20}, {29, 42}, {29, 8}, {16, 6}, {21, 8}, {22, 6}, {22, 8}, {42, 42}, {42, 20}, {42, 6}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2560, 640, s, rng);
    }
    // third wave: the K-quants Q4_K, Q5_K, Q6_K as gate/up and Q5_1 as down (the UD-Q4_K_XL / Q6_K_XL pairs and mixes of them with the earlier formats)
    for (const auto& pr : std::vector<std::pair<int, int>>{{12, 7}, {12, 8}, {13, 7}, {13, 8}, {14, 8}, {14, 7}, {12, 20}, {12, 42}, {13, 20}, {14, 20}, {14, 42}, {16, 7}, {23, 7}, {42, 7}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2560, 640, s, rng);
    }
    // fourth wave: the Qwen3.6 sets (n_embd 2048, n_ff 512): UD-Q4_K_XL's Q4_K / Q5_K, Q4_K / Q6_K, Q5_K / Q6_K (Q5_K and Q6_K as down), UD-Q6_K_XL's Q6_K / Q8_0 and its one
    // Q8_0 / Q8_0 layer, and the smaller shapes of the same pairs
    for (const auto& pr : std::vector<std::pair<int, int>>{{12, 13}, {12, 14}, {13, 14}, {14, 13}, {14, 14}, {8, 8}, {8, 13}, {16, 13}, {23, 14}, {14, 8}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2048, 512, s, rng);
    }
    // Q4_K as the down format (Ornith-1.5-35B Q4_K_M: Q4_K gate/up with Q4_K down in 20 of 41 layers, Q6_K in the rest), at the Qwen3.6 shape and a small one.
    // In a q4_lite build these rows run only where native_expert_i8_supported() lets Q4_K down through (q4_opt_lossy(), or gfx1030 / 1031 / 1032; skipped elsewhere).
    for (const auto& pr : std::vector<std::pair<int, int>>{{12, 12}, {13, 12}, {14, 12}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2048, 512, s, rng);
    }
    // fifth wave: i-quant downs (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS) at q4_lite shape (n_embd 2048, n_ff 512: GSQ-RCO and UD-IQ3_S pairs)
    for (const auto& pr : std::vector<std::pair<int, int>>{{16, 16}, {17, 17}, {18, 18}, {21, 21}, {22, 22}, {21, 23}, {19, 16}, {29, 21}}) {
        check(pr.first, pr.second, 512, 256, s, rng);
        check(pr.first, pr.second, 2048, 512, s, rng);
    }
    if (g_run == 0) { std::printf("native_i8_parity: nothing ran (%d skipped: not covered on this device)\n", g_skipped); return 77; }
    if (g_skipped) std::printf("native_i8_parity: %d format rows skipped: not covered on this device\n", g_skipped);
    std::printf("native_i8_parity: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
