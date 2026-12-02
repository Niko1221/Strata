// src/kernels/rdna_mmvq_parity.cpp - upstream's RDNA3 decode GEMVs (rdna_mmvq.cu: rdna_q6k_mmvq for Q6_K, rdna_kq_mmvq for
// Q4_K / Q5_K / IQ4_XS / IQ3_S, the two-matrix rdna_*_mmvq2 launches, and the Q8_0 WMMA verify GEMV rdna_q80_wmma_mmvq) against a
// float64 host reference; the same check of native_mmvq's generic kernels is the control.  Re-targeted from the pancake test
// (MOD_PLAN.md item 93) to the v0.2.23 kernels, which carry STRATA_RDNA_Q6K / STRATA_HIP_FAST_DEC themselves.
//
//   rdna_mmvq_parity          (ctest, STRATA_RDNA_Q6K=1)  the RDNA kernels, called directly and through native_mmvq
//   rdna_mmvq_parity --native (ctest rdna_mmvq_parity_native, STRATA_RDNA_Q6K=0)  native_mmvq's generic kernels; the direct RDNA
//                             calls must decline (the switch keeps them off)
//
// The reference: the weights dequantized on the host (strata::quant::dequant_row, ggml's arithmetic) times the activations as
// the kernels see them (each q8_1 block's int8 codes times its fp16 scale), summed in double.  Random weight blocks (every byte
// random except the fp16 scales, set to normal values) and normal activations; three shapes (2560 x 1000, 4096 x 257: n_out
// not a multiple of the 8 rows a block takes, 256 x 8) and every column count 1..16.  The kernels sum in fp32 in their own
// orders, so the check is bounded: finite, max |diff| within 1e-4 of the column's largest reference magnitude (both sides
// meet the same bound, so the RDNA and generic outputs are within 2e-4 of each other), and two runs bitwise equal.  Also:
//   * native_mmvq's output is bitwise the direct RDNA call's wherever the RDNA kernel takes it (native_mmvq dispatches to it);
//   * the two-matrix launches are bitwise the two one-matrix launches (n_out a multiple of 8; they decline otherwise);
//   * a column's result does not depend on how many columns ride along: required of the generic exact layout (the multi_exact
//     contract mmvq_multi_parity checks on CUDA only), reported for the RDNA kernels and IQ3_S's iq_mmvq (no claim there).
// Q4_K / Q5_K are taken from 4 columns (STRATA_RDNA_KQ_ALL is unset here); the WMMA GEMV from 8 columns and 64 rows, and only
// on a gfx11 matrix-core device it must take them (elsewhere it may hand them to the Unsloth kernel or decline: reported).
// Exit 77 (skip): no device, a wave64 device, or the RDNA kernels are not built here (CUDA, gfx906).  GPU, synthetic, no model.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/quant/dequant.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv / unsetenv
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace strata::kernels {   // rdna_mmvq.cu (declared there and in native_mmvq.cu, not in a header)
bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2,
                    int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2,
                   float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
}  // namespace strata::kernels

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
struct Fmt {
    int type;
    const char* name;
    int block_elems, bytes;   // per block
    int d_off[2];             // fp16 fields to make normal (-1: none)
    int rdna_min_cols;        // the RDNA kernel takes this many columns and more (up to 16)
};
constexpr Fmt kFmts[] = {
    {12, "Q4_K", 256, 144, {0, 2}, 4},
    {13, "Q5_K", 256, 176, {0, 2}, 4},
    {14, "Q6_K", 256, 210, {208, -1}, 1},
    {23, "IQ4_XS", 256, 136, {0, -1}, 1},
    {21, "IQ3_S", 256, 110, {0, -1}, 1},
    {8, "Q8_0", 32, 34, {0, -1}, 8},   // the WMMA verify GEMV (rdna_q80_wmma_mmvq)
};
struct Shape { int n_in, n_out; };
constexpr Shape kShapes[] = {{2560, 1000}, {4096, 257}, {256, 8}};
constexpr int kMaxCols = 16;
constexpr int kOut2 = 512;   // the second matrix of the two-matrix launches
constexpr double kTol = 1e-4;

uint16_t sane_half(std::mt19937& rng) {   // a normal fp16 in +-[2^-10, 2^-5)
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {   // subnormal or zero
        float f = std::ldexp((float) m, -24);
        return s ? -f : f;
    }
    if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint8_t> random_weights(std::mt19937& rng, const Fmt& f, int n_in, int n_out) {
    const size_t nb = (size_t) n_out * (n_in / f.block_elems);
    std::vector<uint8_t> w(nb * f.bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < nb; ++blk)
        for (int off : f.d_off)
            if (off >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(w.data() + blk * f.bytes + off, &h, 2);
            }
    return w;
}
// ref[c * n_out + i] = sum_k w[i][k] * x[c][k] in double, the weights dequantized on the host, x = the q8_1 codes * fp16 scales
std::vector<double> reference(const Fmt& f, const std::vector<uint8_t>& w, const std::vector<uint8_t>& q8, int n_in, int n_out, int ncols) {
    std::vector<double> xd((size_t) ncols * n_in);
    for (int c = 0; c < ncols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q8.data() + ((size_t) c * (n_in / 32) + b) * 36;   // half2 ds (d low), int8 qs[32]
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const double d = half_to_float(dh);
            for (int j = 0; j < 32; ++j) xd[(size_t) c * n_in + b * 32 + j] = d * (double) (int8_t) blk[4 + j];
        }
    std::vector<double> ref((size_t) ncols * n_out, 0.0);
    std::vector<float> row(n_in);
    const size_t row_bytes = (size_t) (n_in / f.block_elems) * f.bytes;
    for (int i = 0; i < n_out; ++i) {
        if (!strata::quant::dequant_row((strata::quant::Type) f.type, w.data() + (size_t) i * row_bytes, row.data(), n_in))
            throw std::runtime_error("dequant_row does not handle this type");
        for (int c = 0; c < ncols; ++c) {
            double s = 0.0;
            const double* xc = xd.data() + (size_t) c * n_in;
            for (int kk = 0; kk < n_in; ++kk) s += (double) row[kk] * xc[kk];
            ref[(size_t) c * n_out + i] = s;
        }
    }
    return ref;
}
// max over the columns of max |y - ref| / max |ref| (of that column); false when an output is not finite
bool rel_err(const std::vector<float>& y, const std::vector<double>& ref, int n_out, int ncols, double& rel) {
    rel = 0.0;
    bool finite = true;
    for (int c = 0; c < ncols; ++c) {
        double mref = 0.0, md = 0.0;
        for (int i = 0; i < n_out; ++i) {
            const size_t j = (size_t) c * n_out + i;
            finite = finite && std::isfinite(y[j]);
            mref = std::fmax(mref, std::fabs(ref[j]));
            md = std::fmax(md, std::fabs((double) y[j] - ref[j]));
        }
        rel = std::fmax(rel, md / (mref > 0 ? mref : 1.0));
    }
    return finite;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

enum Path { kNative, kDirect };
// one call (native_mmvq or the direct RDNA function) -> its outputs (NaN-filled first: a row never written fails); taken = the
// RDNA function accepted the call
std::vector<float> call(Path p, const Fmt& f, const void* dw, const void* dq, float* dy, int n_in, int n_out, int T, cudaStream_t st,
                        bool& taken) {
    const size_t ny = (size_t) T * n_out;
    ck(cudaMemset(dy, 0xff, ny * 4), "memset y");
    taken = true;
    if (p == kNative) k::native_mmvq(f.type, dw, dq, dy, n_in, n_out, T, st);
    else if (f.type == 14) taken = k::rdna_q6k_mmvq(dw, dq, dy, n_in, n_out, T, st);
    else if (f.type == 8) taken = k::rdna_q80_wmma_mmvq(dw, dq, dy, n_in, n_out, T, st);
    else taken = k::rdna_kq_mmvq(f.type, dw, dq, dy, n_in, n_out, T, st);
    ck(cudaGetLastError(), "launch");
    ck(cudaStreamSynchronize(st), "gemv");
    std::vector<float> y(ny);
    ck(cudaMemcpy(y.data(), dy, ny * 4, cudaMemcpyDeviceToHost), "d2h y");
    return y;
}

}  // namespace

int main(int argc, char** argv) {
    const bool native_mode = argc > 1 && std::strcmp(argv[1], "--native") == 0;
    unsetenv("STRATA_RDNA_KQ_ALL");   // rdna_kq_mmvq2 reads it on every call: Q4_K / Q5_K from 4 columns
    unsetenv("STRATA_RDNA_Q80_WMMA");
    k::native_mmvq_set_rdna_wave(0);   // the generic side is the generic kernels (STRATA_RDNA_MMVQ_WAVE=3 is bitwise them anyway)
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    if (prop.warpSize != 32) {
        std::printf("SKIP: wave%d device (the RDNA GEMVs are wave32 only)\n", prop.warpSize);
        return 77;
    }
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    std::printf("SKIP: the RDNA GEMVs are not built here (CUDA or gfx906)\n");
    return 77;
#endif
    const bool rdna = k::rdna_q6k_enabled();
    if (native_mode == rdna) {
        std::printf("%s mode needs STRATA_RDNA_Q6K=%d (the RDNA kernels are %s)  FAIL\n", native_mode ? "--native" : "the default",
                    native_mode ? 0 : 1, rdna ? "on" : "off");
        return 1;
    }
    const bool wmma_card = k::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
    std::printf("%s: %s (device %s)\n", native_mode ? "control" : "RDNA kernels",
                native_mode ? "native_mmvq's generic kernels against the float64 reference" : "rdna_mmvq.cu against the float64 reference",
                prop.gcnArchName);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, cases = 0, info_colvar = 0;
    for (const Shape& sh : kShapes) {
        const size_t qcol = k::native_q8_1_bytes(sh.n_in, 1);
        std::vector<float> x((size_t) kMaxCols * sh.n_in);
        for (auto& v : x) v = nd(rng);
        float* dx = nullptr;
        void* dq = nullptr;
        float* dy = nullptr;
        float* dy2 = nullptr;
        ck(cudaMalloc((void**) &dx, x.size() * 4), "malloc x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMalloc(&dq, qcol * kMaxCols), "malloc q");
        ck(cudaMalloc((void**) &dy, (size_t) kMaxCols * std::max(sh.n_out, kOut2) * 4), "malloc y");
        ck(cudaMalloc((void**) &dy2, (size_t) kMaxCols * kOut2 * 4), "malloc y2");
        for (int c0 = 0; c0 < kMaxCols; c0 += 8)   // 8 columns a call fits any build's MAX_NCOLS
            k::native_quantize_q8_1(dx + (size_t) c0 * sh.n_in, (uint8_t*) dq + qcol * (size_t) c0, sh.n_in, std::min(8, kMaxCols - c0), st);
        ck(cudaStreamSynchronize(st), "quantize");
        std::vector<uint8_t> q8(qcol * kMaxCols);
        ck(cudaMemcpy(q8.data(), dq, q8.size(), cudaMemcpyDeviceToHost), "d2h q8");
        for (const Fmt& f : kFmts) {
            if (sh.n_in % f.block_elems != 0) continue;
            const std::vector<uint8_t> w = random_weights(rng, f, sh.n_in, sh.n_out);
            const std::vector<uint8_t> w2 = random_weights(rng, f, sh.n_in, kOut2);
            std::vector<double> ref, ref2;
            try {
                ref = reference(f, w, q8, sh.n_in, sh.n_out, kMaxCols);
                ref2 = reference(f, w2, q8, sh.n_in, kOut2, kMaxCols);
            } catch (const std::exception& e) {
                std::printf("%s: %s  FAIL\n", f.name, e.what());
                ++bad;
                continue;
            }
            void* dw = nullptr;
            void* dw2 = nullptr;
            ck(cudaMalloc(&dw, w.size()), "malloc w");
            ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "h2d w");
            ck(cudaMalloc(&dw2, w2.size()), "malloc w2");
            ck(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d w2");
            // single-column outputs of each column, for the column-count check (generic: required; RDNA: reported)
            std::vector<std::vector<float>> one(kMaxCols);
            for (int c = 0; c < kMaxCols; ++c) {
                ck(cudaMemset(dy, 0xff, (size_t) sh.n_out * 4), "memset y");
                k::native_mmvq(f.type, dw, (const uint8_t*) dq + qcol * (size_t) c, dy, sh.n_in, sh.n_out, 1, st);
                ck(cudaStreamSynchronize(st), "one");
                one[c].resize(sh.n_out);
                ck(cudaMemcpy(one[c].data(), dy, (size_t) sh.n_out * 4, cudaMemcpyDeviceToHost), "d2h one");
            }
            const int t0 = f.type == 8 ? 8 : 1;   // Q8_0: only the WMMA verify GEMV's columns are under test here
            for (int T = t0; T <= kMaxCols; ++T) {
                ++cases;
                bool tk_native = true, tk = false, tk_b = false;
                std::vector<float> yn, yr, yr2;
                try {
                    yn = call(kNative, f, dw, dq, dy, sh.n_in, sh.n_out, T, st, tk_native);
                    yr = call(kDirect, f, dw, dq, dy, sh.n_in, sh.n_out, T, st, tk);
                    yr2 = call(kDirect, f, dw, dq, dy, sh.n_in, sh.n_out, T, st, tk_b);
                } catch (const std::exception& e) {
                    std::printf("%-6s %dx%d cols %d: %s  FAIL\n", f.name, sh.n_in, sh.n_out, T, e.what());
                    ++bad;
                    continue;
                }
                const bool expect = !native_mode && T >= f.rdna_min_cols && !(f.type == 8 && sh.n_out < 64);
                const bool must = expect && (f.type != 8 || wmma_card);
                std::vector<std::string> notes;
                bool ok = true;
                double rn = 0.0;
                const bool fin_n = rel_err(yn, ref, sh.n_out, T, rn);
                ok = ok && fin_n && rn < kTol;
                if (native_mode && tk) { ok = false; notes.push_back("the RDNA kernel ran with STRATA_RDNA_Q6K=0"); }
                if (must && !tk) { ok = false; notes.push_back("the RDNA kernel declined"); }
                if (!expect && tk && !native_mode) notes.push_back("the RDNA kernel took a call outside the expected range");
                double rr = 0.0;
                if (tk) {
                    const bool fin_r = rel_err(yr, ref, sh.n_out, T, rr);
                    const bool det = tk_b && same_bits(yr, yr2);
                    ok = ok && fin_r && rr < kTol && det;
                    if (!det) notes.push_back("two runs DIFFER");
                    if (!same_bits(yn, yr)) {   // native_mmvq must dispatch to the RDNA kernel wherever it takes the call
                        ok = false;
                        notes.push_back("native_mmvq is not the RDNA kernel's output");
                    }
                } else if (expect && !must) {
                    notes.push_back("the WMMA GEMV declined (not a gfx11 matrix-core card)");
                }
                // the column count, where the T-column call and the one-column calls ran the same kernel family: the generic
                // exact layout must not depend on it (control mode); the RDNA kernels that also take one column are reported
                const bool same_family = native_mode || (tk && f.rdna_min_cols == 1);
                int cdiff = 0;
                for (int c = 0; same_family && c < T; ++c)
                    if (std::memcmp(yn.data() + (size_t) c * sh.n_out, one[c].data(), (size_t) sh.n_out * 4) != 0) ++cdiff;
                if (cdiff != 0) {
                    if (native_mode && f.type != 21) {   // IQ3_S's generic kernel is iq_mmvq, outside native_mmvq's multi_exact contract
                        ok = false;
                        notes.push_back("generic: a column depends on the column count");
                    } else {
                        ++info_colvar;
                        notes.push_back("INFO: a column depends on the column count");
                    }
                }
                // the two-matrix launch (n_out a multiple of 8 only), bitwise the two one-matrix launches
                if (tk && f.type != 8) {
                    ck(cudaMemset(dy, 0xff, (size_t) T * sh.n_out * 4), "memset y");
                    ck(cudaMemset(dy2, 0xff, (size_t) T * kOut2 * 4), "memset y2");
                    const bool tk2 = f.type == 14 ? k::rdna_q6k_mmvq2(dw, dq, dy, sh.n_in, sh.n_out, T, st, dw2, dy2, kOut2)
                                                  : k::rdna_kq_mmvq2(f.type, dw, dq, dy, sh.n_in, sh.n_out, T, st, dw2, dy2, kOut2);
                    ck(cudaGetLastError(), "launch2");
                    ck(cudaStreamSynchronize(st), "gemv2");
                    if (tk2 != (sh.n_out % 8 == 0)) {
                        ok = false;
                        notes.push_back(tk2 ? "the two-matrix launch took n_out % 8 != 0" : "the two-matrix launch declined");
                    }
                    if (tk2) {
                        std::vector<float> a((size_t) T * sh.n_out), b((size_t) T * kOut2);
                        ck(cudaMemcpy(a.data(), dy, a.size() * 4, cudaMemcpyDeviceToHost), "d2h a");
                        ck(cudaMemcpy(b.data(), dy2, b.size() * 4, cudaMemcpyDeviceToHost), "d2h b");
                        bool t2 = false;
                        const std::vector<float> b1 = call(kDirect, f, dw2, dq, dy, sh.n_in, kOut2, T, st, t2);
                        double r2 = 0.0;
                        const bool f2 = rel_err(b, ref2, kOut2, T, r2);
                        if (!same_bits(a, yr) || !t2 || !same_bits(b, b1) || !f2 || r2 >= kTol) {
                            ok = false;
                            notes.push_back("the two-matrix launch is not the two one-matrix launches");
                        }
                    }
                }
                std::string note;
                for (const auto& n : notes) note += ", " + n;
                char rbuf[48] = "";
                if (tk) std::snprintf(rbuf, sizeof(rbuf), ", rdna %.3g", rr);
                if (!ok || T == t0 || T == kMaxCols || !notes.empty())
                    std::printf("%-6s %4dx%-4d cols %2d: max relative difference native_mmvq %.3g%s%s  %s\n", f.name, sh.n_in, sh.n_out,
                                T, rn, rbuf, note.c_str(), ok ? "ok" : "FAIL");
                if (!ok) ++bad;
            }
            ck(cudaFree(dw), "free w");
            ck(cudaFree(dw2), "free w2");
        }
        ck(cudaFree(dx), "free x");
        ck(cudaFree(dq), "free q");
        ck(cudaFree(dy), "free y");
        ck(cudaFree(dy2), "free y2");
    }
    ck(cudaStreamDestroy(st), "stream destroy");
    std::printf("%s: %d of %d cases within %.0e of the float64 reference (%s)%s\n", bad ? "FAIL" : "PASS", cases - bad, cases, kTol,
                native_mode ? "native_mmvq generic" : "rdna_mmvq.cu", info_colvar ? " (see the INFO lines: column-count dependence)" : "");
    return bad ? 1 : 0;
}
