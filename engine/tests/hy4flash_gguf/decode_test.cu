// Tests of the own decode kernels (own_decode.hpp): the float64 oracle of FORMAT-SPEC.md plus rule E, golden vectors,
// synthetic edge blocks, every variant of the matvec family against its single-column / grouped reference bit for bit,
// the SwiGLU quantisers, the combine, the dequantiser, the BF16 matvec and a graph-capture check.
// usage: decode_test [format-vectors dir]      (exit 77: no GPU)
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace own = strata::hy4_flash::own;

namespace {

int g_checks = 0, g_fail = 0;
#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_fail;                                                                \
            if (g_fail <= 40) { std::fprintf(stderr, "FAIL %s:%d ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } \
        }                                                                            \
    } while (0)

void ck(cudaError_t e, const char* what = "") {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

struct Dev {
    void* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { ck(cudaMalloc(&p, bytes ? bytes : 1), "malloc"); ck(cudaMemset(p, 0, bytes ? bytes : 1), "zero"); }   // zeroed: initcheck must only see the kernels' own reads
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
    template <class T> void put(const std::vector<T>& v, size_t off_bytes = 0) {
        ck(cudaMemcpy(static_cast<char*>(p) + off_bytes, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "put");
    }
    template <class T> std::vector<T> get(size_t count, size_t off_bytes = 0) const {
        std::vector<T> v(count);
        ck(cudaMemcpy(v.data(), static_cast<const char*>(p) + off_bytes, count * sizeof(T), cudaMemcpyDeviceToHost), "get");
        return v;
    }
    void fill(int byte) { ck(cudaMemset(p, byte, n), "memset"); }
};

cudaStream_t g_stream;
std::mt19937 g_rng(12345);
uint32_t rnd() { return g_rng(); }
int g_ov = 0;   // rows a warp forced on the matvec kernels (0: automatic)
void set_ov(int r) { g_ov = r; own::mmvq_set_rows_per_warp(r); }
float urand() { return (rnd() >> 8) * (1.0f / 16777216.0f); }
float nrand() {
    static std::normal_distribution<float> nd(0.f, 1.f);
    return nd(g_rng);
}

// --------------------------------------------------------------------------- format helpers (written from FORMAT-SPEC)

double half_d(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}
uint16_t half_bits(float f) { return __half_as_ushort(__float2half(f)); }

struct Fmt { int elems, bytes; };
Fmt fmt_of(int type) {
    switch (type) {
        case own::kTypeQ8_0:    return {32, 34};
        case own::kTypeQ2_K:    return {256, 84};
        case own::kTypeQ3_K:    return {256, 110};
        case own::kTypeQ4_K:    return {256, 144};
        case own::kTypeQ5_K:    return {256, 176};
        case own::kTypeQ6_K:    return {256, 210};
        case own::kTypeIQ2_XXS: return {256, 66};
        case own::kTypeIQ2_XS:  return {256, 74};
        case own::kTypeIQ3_XXS: return {256, 98};
        case own::kTypeIQ4_NL:  return {32, 18};
        case own::kTypeIQ3_S:   return {256, 110};
        case own::kTypeIQ2_S:   return {256, 82};
        case own::kTypeIQ4_XS:  return {256, 136};
        case own::kTypeMXFP4:   return {32, 17};
        case own::kTypeNVFP4:   return {64, 36};
        case own::kTypeQ1_0:    return {128, 18};
        default:                return {256, 210};
    }
}
size_t row_bytes(int type, int K) { return (size_t) (K / fmt_of(type).elems) * fmt_of(type).bytes; }
const char* type_name(int type) {
    switch (type) {
        case own::kTypeQ8_0:    return "Q8_0";
        case own::kTypeQ2_K:    return "Q2_K";
        case own::kTypeQ3_K:    return "Q3_K";
        case own::kTypeQ4_K:    return "Q4_K";
        case own::kTypeQ5_K:    return "Q5_K";
        case own::kTypeQ6_K:    return "Q6_K";
        case own::kTypeIQ2_XXS: return "IQ2_XXS";
        case own::kTypeIQ2_XS:  return "IQ2_XS";
        case own::kTypeIQ3_XXS: return "IQ3_XXS";
        case own::kTypeIQ4_NL:  return "IQ4_NL";
        case own::kTypeIQ3_S:   return "IQ3_S";
        case own::kTypeIQ2_S:   return "IQ2_S";
        case own::kTypeIQ4_XS:  return "IQ4_XS";
        case own::kTypeMXFP4:   return "MXFP4";
        case own::kTypeNVFP4:   return "NVFP4";
        case own::kTypeQ1_0:    return "Q1_0";
        default:                return "UNKNOWN";
    }
}

double ue4m3_half_d(uint8_t raw) {
    const int e = (raw >> 3) & 0x0F, m = raw & 7;
    if (e == 0) return 0.5 * std::ldexp((double) m, -9);
    if (e == 15 && m == 7) return 0.0;
    return 0.5 * std::ldexp(1.0 + (double) m / 8.0, e - 7);
}

/// Per element: the weight-side value without the minimum term (wq), and per 16-block the minimum coefficient dmin*m
/// (Q2_K, Q4_K, Q5_K; 0 otherwise). y_i = wq_i - mn[i/16].
void parts_ref(int type, const uint8_t* row, int K, std::vector<double>& wq, std::vector<double>& mn) {
    wq.assign(K, 0.0);
    mn.assign(K / 16, 0.0);
    const Fmt f = fmt_of(type);
    for (int b = 0; b < K / f.elems; ++b) {
        const uint8_t* p = row + (size_t) b * f.bytes;
        if (type == own::kTypeQ8_0) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int i = 0; i < 32; ++i) wq[32 * b + i] = d * (int8_t) p[2 + i];
        } else if (type == own::kTypeQ2_K) {
            const double d = half_d(p[80] | (p[81] << 8)), dmin = half_d(p[82] | (p[83] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                const int n128 = ib >> 2, sub = ib & 3;
                const uint8_t* q = p + 16 + 32 * n128;
                const int sc0 = p[2 * ib] & 15, m0 = p[2 * ib] >> 4;
                const int sc1 = p[2 * ib + 1] & 15, m1 = p[2 * ib + 1] >> 4;
                mn[16 * b + 2 * ib] = dmin * m0;
                mn[16 * b + 2 * ib + 1] = dmin * m1;
                for (int l = 0; l < 16; ++l) {
                    wq[256 * b + 32 * ib + l] = d * sc0 * ((q[l] >> (2 * sub)) & 3);
                    wq[256 * b + 32 * ib + 16 + l] = d * sc1 * ((q[l + 16] >> (2 * sub)) & 3);
                }
            }
        } else if (type == own::kTypeQ3_K) {
            const double d = half_d(p[108] | (p[109] << 8));
            const uint8_t* sc_p = p + 96;
            for (int ib = 0; ib < 8; ++ib) {
                const int n128 = ib >> 2, sub = ib & 3;
                const uint8_t* q = p + 32 + 32 * n128;
                const uint8_t hm_bit = (uint8_t) (1u << ib);
                for (int h16 = 0; h16 < 2; ++h16) {
                    const int is = 2 * ib + h16;
                    const unsigned lo4 = (is < 8) ? (sc_p[is] & 15u) : (sc_p[is - 8] >> 4);
                    const unsigned hi2 = (sc_p[8 + (is & 3)] >> (2 * (is >> 2))) & 3u;
                    const int sc = (int) (lo4 | (hi2 << 4)) - 32;
                    for (int l = 0; l < 16; ++l) {
                        const int l32 = 16 * h16 + l;
                        const int qv = ((q[l32] >> (2 * sub)) & 3) - ((p[l32] & hm_bit) ? 0 : 4);
                        wq[256 * b + 32 * ib + l32] = d * sc * qv;
                    }
                }
            }
        } else if (type == own::kTypeQ4_K || type == own::kTypeQ5_K) {
            const double d = half_d(p[0] | (p[1] << 8)), dmin = half_d(p[2] | (p[3] << 8));
            const uint8_t* s = p + 4;
            const uint8_t* qh = (type == own::kTypeQ5_K) ? (p + 16) : nullptr;
            const uint8_t* qs = (type == own::kTypeQ5_K) ? (p + 48) : (p + 16);
            for (int j = 0; j < 8; ++j) {
                int sc, m;
                if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
                else { sc = (s[j + 4] & 15) + 16 * (s[j - 4] >> 6); m = (s[j + 4] >> 4) + 16 * (s[j] >> 6); }
                mn[16 * b + 2 * j] = dmin * m;
                mn[16 * b + 2 * j + 1] = dmin * m;
                for (int l = 0; l < 32; ++l) {
                    const int g = j / 2, h = j & 1;
                    int q = h ? (qs[32 * g + l] >> 4) : (qs[32 * g + l] & 15);
                    if (qh != nullptr && (qh[l] & (1u << j))) q += 16;
                    wq[256 * b + 32 * j + l] = d * sc * q;
                }
            }
        } else if (type == own::kTypeIQ2_XXS) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux0, aux1;
                std::memcpy(&aux0, p + 2 + 8 * ib, 4);
                std::memcpy(&aux1, p + 6 + 8 * ib, 4);
                const double db = d * (0.5 + (double) (aux1 >> 28)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                    const uint8_t sn = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                    for (int k = 0; k < 8; ++k) {
                        const int gv = (int) ((g64 >> (8 * k)) & 0xFFu);
                        wq[256 * b + 32 * ib + 8 * l + k] = db * ((sn & (1u << k)) ? -gv : gv);
                    }
                }
            }
        } else if (type == own::kTypeIQ2_XS) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc = p[66 + ib];
                const double db0 = d * (0.5 + (double) (sc & 15)) * 0.25;
                const double db1 = d * (0.5 + (double) (sc >> 4)) * 0.25;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t q16 = p[2 + 8 * ib + 2 * l] | (uint16_t(p[2 + 8 * ib + 2 * l + 1]) << 8);
                    const uint64_t g64 = iq2xs_grid[q16 & 511u];
                    const uint8_t sn = ksigns_iq2xs[q16 >> 9];
                    const double db = l < 2 ? db0 : db1;
                    for (int k = 0; k < 8; ++k) {
                        const int gv = (int) ((g64 >> (8 * k)) & 0xFFu);
                        wq[256 * b + 32 * ib + 8 * l + k] = db * ((sn & (1u << k)) ? -gv : gv);
                    }
                }
            }
        } else if (type == own::kTypeIQ3_XXS) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux32;
                std::memcpy(&aux32, p + 66 + 4 * ib, 4);
                const double db = d * (0.5 + (double) (aux32 >> 28)) * 0.5;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sn = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                    for (int h4 = 0; h4 < 2; ++h4) {
                        const uint32_t g32 = iq3xxs_grid[p[2 + 8 * ib + 2 * l + h4]];
                        for (int k = 0; k < 4; ++k) {
                            const int gv = (int) ((g32 >> (8 * k)) & 0xFFu);
                            wq[256 * b + 32 * ib + 8 * l + 4 * h4 + k] = db * ((sn & (1u << (4 * h4 + k))) ? -gv : gv);
                        }
                    }
                }
            }
        } else if (type == own::kTypeIQ4_NL) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int j = 0; j < 16; ++j) {
                wq[32 * b + j] = d * kvalues_iq4nl[p[2 + j] & 15];
                wq[32 * b + 16 + j] = d * kvalues_iq4nl[p[2 + j] >> 4];
            }
        } else if (type == own::kTypeIQ3_S) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                const int sc_nib = (ib & 1) ? (p[106 + (ib >> 1)] >> 4) : (p[106 + (ib >> 1)] & 15);
                const double db = d * (1.0 + 2.0 * sc_nib);
                const unsigned qh_b = p[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t sn = p[74 + 4 * ib + l];
                    for (int h4 = 0; h4 < 2; ++h4) {
                        const unsigned idx = p[2 + 8 * ib + 2 * l + h4] | ((qh_b << (8 - 2 * l - h4)) & 0x100u);
                        const uint32_t g32 = iq3s_grid[idx];
                        for (int k = 0; k < 4; ++k) {
                            const int gv = (int) ((g32 >> (8 * k)) & 0xFFu);
                            wq[256 * b + 32 * ib + 8 * l + 4 * h4 + k] = db * ((sn & (1u << (4 * h4 + k))) ? -gv : gv);
                        }
                    }
                }
            }
        } else if (type == own::kTypeIQ2_S) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sc = p[74 + ib];
                const double db0 = d * (0.5 + (double) (sc & 15)) * 0.25;
                const double db1 = d * (0.5 + (double) (sc >> 4)) * 0.25;
                const unsigned qh_b = p[66 + ib];
                for (int l = 0; l < 4; ++l) {
                    const unsigned idx = p[2 + 4 * ib + l] | ((qh_b << (8 - 2 * l)) & 0x300u);
                    const uint64_t g64 = iq2s_grid[idx];
                    const uint8_t sn = p[34 + 4 * ib + l];
                    const double db = l < 2 ? db0 : db1;
                    for (int k = 0; k < 8; ++k) {
                        const int gv = (int) ((g64 >> (8 * k)) & 0xFFu);
                        wq[256 * b + 32 * ib + 8 * l + k] = db * ((sn & (1u << k)) ? -gv : gv);
                    }
                }
            }
        } else if (type == own::kTypeIQ4_XS) {
            const double d = half_d(p[0] | (p[1] << 8));
            const uint16_t scales_h = p[2] | (uint16_t(p[3]) << 8);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((p[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((scales_h >> (2 * ib)) & 3) << 4);
                const double dl = d * (ls - 32);
                const uint8_t* q = p + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    wq[256 * b + 32 * ib + j] = dl * kvalues_iq4nl[q[j] & 15];
                    wq[256 * b + 32 * ib + 16 + j] = dl * kvalues_iq4nl[q[j] >> 4];
                }
            }
        } else if (type == own::kTypeMXFP4) {
            const double d = std::ldexp(0.5, (int) p[0] - 127);
            for (int j = 0; j < 16; ++j) {
                wq[32 * b + j] = d * kvalues_fp4[p[1 + j] & 15];
                wq[32 * b + 16 + j] = d * kvalues_fp4[p[1 + j] >> 4];
            }
        } else if (type == own::kTypeNVFP4) {
            for (int s16 = 0; s16 < 4; ++s16) {
                const double d = ue4m3_half_d(p[s16]);
                const uint8_t* q = p + 4 + 8 * s16;
                for (int j = 0; j < 8; ++j) {
                    wq[64 * b + 16 * s16 + j] = d * kvalues_fp4[q[j] & 15];
                    wq[64 * b + 16 * s16 + 8 + j] = d * kvalues_fp4[q[j] >> 4];
                }
            }
        } else if (type == own::kTypeQ1_0) {
            const double d = half_d(p[0] | (p[1] << 8));
            for (int j = 0; j < 128; ++j)
                wq[128 * b + j] = ((p[2 + (j >> 3)] >> (j & 7)) & 1u) ? d : -d;
        } else {
            const uint8_t *ql = p, *qh = p + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
            const double d = half_d(p[208] | (p[209] << 8));
            for (int n = 0; n < 2; ++n)
                for (int pp = 0; pp < 4; ++pp)
                    for (int l = 0; l < 32; ++l) {
                        const int lo = (pp & 1) ? ql[64 * n + 32 + l] : ql[64 * n + l];
                        const int low4 = (pp >> 1) ? (lo >> 4) : (lo & 15);
                        const int high2 = (qh[32 * n + l] >> (2 * pp)) & 3;
                        const int q = low4 + 16 * high2 - 32;
                        wq[256 * b + 128 * n + 32 * pp + l] = d * sc[8 * n + 2 * pp + l / 16] * q;
                    }
        }
    }
}

struct Dot { double v, mag; };
/// rule E product of one weight row and one host-quantised activation row, in float64.
Dot dot_ref(int type, const uint8_t* row, const own::ActBlock* a, int K) {
    std::vector<double> wq, mn;
    parts_ref(type, row, K, wq, mn);
    Dot r{0, 0};
    for (int b = 0; b < K / 32; ++b) {
        for (int i = 0; i < 32; ++i) {
            const double t = wq[32 * b + i] * ((double) a[b].d * a[b].q[i]);
            r.v += t;
            r.mag += std::fabs(t);
        }
        if (type == own::kTypeQ2_K) {
            int q0 = 0, q1 = 0;
            for (int i = 0; i < 16; ++i) { q0 += a[b].q[i]; q1 += a[b].q[i + 16]; }
            const double t0 = mn[2 * b] * ((double) a[b].d * q0);
            const double t1 = mn[2 * b + 1] * ((double) a[b].d * q1);
            r.v -= (t0 + t1);
            r.mag += std::fabs(t0) + std::fabs(t1);
        } else {
            const double t = mn[2 * b] * (double) a[b].s;
            r.v -= t;
            r.mag += std::fabs(t);
        }
    }
    return r;
}

/// A random weight matrix [rows][K] of `type`; scale halves drawn from a sane range (finite, with some subnormals).
std::vector<uint8_t> make_weights(int type, int K, int rows, uint32_t seed, bool extreme = false) {
    std::mt19937 r(seed);
    const size_t rb = row_bytes(type, K);
    std::vector<uint8_t> w(rb * rows);
    for (auto& b : w) b = (uint8_t) r();
    const Fmt f = fmt_of(type);
    auto sane_half = [&]() -> uint16_t {
        const uint32_t k = r() % 10;
        if (extreme && k == 0) return 0x0001;              // smallest subnormal
        if (extreme && k == 1) return 0x7bff;              // largest normal
        if (k == 2) return (uint16_t) (1 + r() % 1023);    // subnormal
        return half_bits(std::ldexp(0.5f + (r() & 1023) / 2048.0f, -(int) (r() % 10) - 4) * ((r() & 1) ? 1.f : -1.f));
    };
    auto put16 = [](uint8_t* p, uint16_t v) { p[0] = v & 255; p[1] = v >> 8; };
    for (size_t blk = 0; blk < w.size() / f.bytes; ++blk) {
        uint8_t* p = w.data() + blk * f.bytes;
        if (type == own::kTypeQ4_K || type == own::kTypeQ5_K) {
            uint16_t d = sane_half(), m = sane_half();
            if (extreme && (blk % 7) == 0) d = 0x7bff;
            put16(p, d); put16(p + 2, m);
        } else if (type == own::kTypeQ2_K) {
            put16(p + 80, sane_half()); put16(p + 82, sane_half());
        } else if (type == own::kTypeQ3_K) {
            put16(p + 108, sane_half());
        } else if (type == own::kTypeQ6_K) {
            put16(p + 208, sane_half());
        } else if (type == own::kTypeMXFP4) {
            const uint8_t edges[5] = {0, 1, 2, 127, 155};
            p[0] = (extreme && (blk % 5) < 5 && blk < 10) ? edges[blk % 5] : (uint8_t) (110 + (r() % 24));
        } else if (type == own::kTypeNVFP4) {
            const uint8_t edges[7] = {0x00, 0x01, 0x07, 0x08, 0x7E, 0x7F, 0xFF};
            for (int j = 0; j < 4; ++j)
                p[j] = (extreme && blk < 4) ? edges[(blk * 4 + j) % 7] : (uint8_t) (r() % 120);
        } else {
            put16(p, sane_half());
        }
    }
    return w;
}

/// Activation floats: normal with per-block scale spread, rare outliers, rare all-zero blocks.
std::vector<float> make_acts(int K, int cols, uint32_t seed) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) K * cols);
    for (int c = 0; c < cols; ++c)
        for (int b = 0; b < K / 32; ++b) {
            const float sc = std::ldexp(1.0f, (int) (r() % 13) - 6);
            const bool zero = r() % 41 == 0, outl = r() % 13 == 0;
            for (int i = 0; i < 32; ++i) {
                float v = zero ? 0.f : nd(r) * sc;
                if (outl && i == 5) v *= 300.f;
                x[(size_t) c * K + 32 * b + i] = v;
            }
        }
    return x;
}

std::vector<own::ActBlock> host_quant(const std::vector<float>& x, int K, int cols) {
    std::vector<own::ActBlock> a((size_t) cols * (K / 32));
    for (size_t b = 0; b < a.size(); ++b) own::quantize_act_block(x.data() + 32 * b, &a[b]);
    return a;
}

/// The decode image on the device (own_decode.hpp layout: q[K], d[K/32], s[K/32] a column) unpacked to ActBlocks, which
/// also checks the layout the matvec kernels rely on (offsets, padding rounding, 16-byte alignment of the rows).
std::vector<own::ActBlock> read_image(const Dev& img, int K, int cols) {
    const size_t row = own::act_row_size(K);
    CHECK(row % 16 == 0 && row >= (size_t) K + 8 * (K / 32), "decode image row size %zu for K %d", row, K);
    const auto bytes = img.get<uint8_t>(own::act_size(K, cols));
    const int nb = K / 32;
    const size_t dsz = ((size_t) K / 8 + 15) / 16 * 16;
    std::vector<own::ActBlock> a((size_t) cols * nb);
    for (int c = 0; c < cols; ++c)
        for (int b = 0; b < nb; ++b) {
            own::ActBlock& A = a[(size_t) c * nb + b];
            const uint8_t* col = bytes.data() + (size_t) c * row;
            std::memcpy(&A.d, col + K + 4 * b, 4);
            std::memcpy(&A.s, col + K + dsz + 4 * b, 4);
            std::memcpy(A.q, col + 32 * b, 32);
        }
    return a;
}

/// device image of x (through the own GPU quantiser)
void quant_dev(const std::vector<float>& x, int K, int cols, Dev& img) {
    Dev dx(x.size() * 4);
    dx.put(x);
    own::quantize_act(dx.as<float>(), img.p, K, cols, g_stream);
    ck(cudaStreamSynchronize(g_stream), "quant");
}

bool bits_equal(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// --------------------------------------------------------------------------- tests

void test_quantiser() {
    // GPU == host reference, bit for bit, over random blocks and edge blocks
    const int K = 32 * 64;
    std::vector<float> x = make_acts(K, 3, 7);
    // edge blocks: all zero; +/- tie at amax; one huge value; tiny values; amax at the last element
    for (int i = 0; i < 32; ++i) x[i] = 0.f;
    for (int i = 0; i < 32; ++i) x[32 + i] = (i % 2 ? -1.f : 1.f) * 0.5f;     // every element a tie at amax
    for (int i = 0; i < 32; ++i) x[64 + i] = i == 31 ? -3.0f : 0.1f * i;
    for (int i = 0; i < 32; ++i) x[96 + i] = (i % 3 ? 1.f : -1.f) * std::ldexp(1.0f, -140);  // subnormal floats
    for (int i = 0; i < 32; ++i) x[128 + i] = i == 0 ? 1e30f : 1.0f;
    for (int i = 0; i < 32; ++i) x[160 + i] = 127.5f * (i % 2 ? 1.f : -1.f) / 127.f * (i + 1) / 32.f; // x*id near k+0.5
    // flush rule: amax < 1e-30 -> d = s = 0, all q = 0; at the threshold the block is live
    for (int i = 0; i < 32; ++i) x[192 + i] = (i % 2 ? -1.f : 1.f) * 1e-35f;
    for (int i = 0; i < 32; ++i) x[224 + i] = i == 0 ? 1e-30f : 0.5e-30f * (i % 2 ? -1.f : 1.f);
    for (int i = 0; i < 32; ++i) x[256 + i] = i == 3 ? std::nextafter(1e-30f, 0.f) : 0.25e-30f;
    const auto ref = host_quant(x, K, 3);
    CHECK(ref[6].d == 0.f && ref[6].s == 0.f && ref[6].q[0] == 0 && ref[6].q[1] == 0, "amax 1e-35 must flush");
    CHECK(ref[7].d > 0.f && ref[7].q[0] == 127, "amax at the threshold is live");
    CHECK(ref[8].d == 0.f && ref[8].s == 0.f, "amax just below the threshold must flush");
    Dev img(own::act_size(K, 3));
    quant_dev(x, K, 3, img);
    const auto got = read_image(img, K, 3);
    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) bad += std::memcmp(&ref[i], &got[i], sizeof(own::ActBlock)) != 0;
    CHECK(bad == 0, "quantiser differs from the host reference in %d of %zu blocks", bad, ref.size());
    // unaligned source pointer (scalar path)
    Dev dx(x.size() * 4 + 16);
    dx.put(x, 4);
    Dev img2(own::act_size(K, 3));
    own::quantize_act(reinterpret_cast<float*>(dx.as<char>() + 4), img2.p, K, 3, g_stream);
    ck(cudaStreamSynchronize(g_stream));
    const auto got2 = read_image(img2, K, 3);
    CHECK(std::memcmp(got2.data(), ref.data(), ref.size() * sizeof(own::ActBlock)) == 0, "unaligned quantiser path differs");
    // block 1 (a tie everywhere): q = +-127 exactly, d = 0.5/127, s = 0
    CHECK(ref[1].q[0] == 127 && ref[1].q[1] == -127 && ref[1].s == 0.0f, "tie block");
    CHECK(ref[0].d == 0.0f && ref[0].s == 0.0f, "zero block");
    std::printf("PASS quantiser bit-identical to rule E host reference (%zu blocks)\n", ref.size());
}

std::vector<double> read_expected(const std::string& path) {
    std::vector<double> v;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) if (!line.empty()) v.push_back(std::strtod(line.c_str(), nullptr));
    return v;
}
std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void test_golden(const std::string& dir) {
    struct G { const char* name; int type; int cols; };
    const G gs[] = {{"q4k_gate", own::kTypeQ4_K, 1536}, {"q4k_down", own::kTypeQ4_K, 1536}, {"q6k_down", own::kTypeQ6_K, 1536},
                    {"q8_0_ffn", own::kTypeQ8_0, 256}, {"q8_0_embd", own::kTypeQ8_0, 256}, {"bf16_out", own::kTypeBF16, 32}};
    for (const G& g : gs) {
        const auto bin = read_bin(dir + "/" + g.name + ".bin");
        const auto exp = read_expected(dir + "/" + g.name + ".expected.txt");
        if (bin.empty() || exp.empty()) { std::printf("SKIP golden %s (vectors not found in %s)\n", g.name, dir.c_str()); continue; }
        // the first `cols` values of the tensor are row 0; the vectors are 8 blocks: rows may wrap, so dequantise as one
        // flat row of exp.size() values
        const int n = (int) exp.size();
        Dev w(bin.size()), out(n * 4);
        w.put(bin);
        const bool ok = own::dequant_f32(g.type, w.p, 0, 1, n, out.as<float>(), g_stream);
        ck(cudaStreamSynchronize(g_stream));
        CHECK(ok, "%s: dequant_f32 refused", g.name);
        const auto y = out.get<float>(n);
        int bad = 0;
        for (int i = 0; i < n; ++i) bad += !(y[i] == (float) exp[i] && std::signbit(y[i]) == std::signbit((float) exp[i]));
        CHECK(bad == 0, "%s: %d of %d values differ from the golden float64 (as float32)", g.name, bad, n);
        // and the host oracle of this file against the golden (checks the test's own format code, not the kernel)
        if (g.type != own::kTypeBF16) {
            std::vector<double> wq, mn;
            parts_ref(g.type, bin.data(), n, wq, mn);
            double worst = 0;
            for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(wq[i] - mn[i / 16] - exp[i]));
            CHECK(worst == 0.0, "%s: the test's own float64 decoder differs from the golden by %g", g.name, worst);
        }
        std::printf("PASS golden %s: %d values bit-exact\n", g.name, n);
    }
}

void test_dequant_synthetic() {
    // sc/m 63, nibbles 0 / 15, Q6_K scales -128 / 127 with q extremes, subnormal and max half d, odd rows via row0,
    // plus all 11 PR #11407 quant types and IQ4_NL.
    const int types[] = {own::kTypeQ4_K, own::kTypeQ6_K, own::kTypeQ8_0,
                         own::kTypeQ2_K, own::kTypeQ3_K, own::kTypeQ5_K,
                         own::kTypeIQ2_XXS, own::kTypeIQ2_XS, own::kTypeIQ2_S,
                         own::kTypeIQ3_XXS, own::kTypeIQ3_S, own::kTypeIQ4_XS,
                         own::kTypeMXFP4, own::kTypeNVFP4, own::kTypeIQ4_NL, own::kTypeQ1_0};
    for (int type : types) {
        const int K = 512, rows = 5;
        auto w = make_weights(type, K, rows, 99 + type, true);
        const Fmt f = fmt_of(type);
        // hand-made blocks in row 0 and 1
        for (int r = 0; r < 2; ++r)
            for (int b = 0; b < K / f.elems; ++b) {
                uint8_t* p = w.data() + r * row_bytes(type, K) + (size_t) b * f.bytes;
                if (type == own::kTypeQ4_K) {
                    for (int i = 4; i < 16; ++i) p[i] = 0xff;                        // sc = m = 63
                    for (int i = 16; i < 144; ++i) p[i] = r ? 0xff : 0x00;           // nibbles 15 / 0
                    const uint16_t d = b ? 0x7bff : 0x0001, m = b ? 0x0001 : 0x7bff;
                    p[0] = d & 255; p[1] = d >> 8; p[2] = m & 255; p[3] = m >> 8;
                } else if (type == own::kTypeQ5_K) {
                    for (int i = 4; i < 16; ++i) p[i] = 0xff;
                    for (int i = 16; i < 176; ++i) p[i] = r ? 0xff : 0x00;
                    const uint16_t d = b ? 0x7bff : 0x0001, m = b ? 0x0001 : 0x7bff;
                    p[0] = d & 255; p[1] = d >> 8; p[2] = m & 255; p[3] = m >> 8;
                } else if (type == own::kTypeQ6_K) {
                    for (int i = 0; i < 192; ++i) p[i] = r ? 0xff : 0x00;           // q = 31 / -32
                    for (int i = 0; i < 16; ++i) p[192 + i] = (i % 2) ? 127 : 0x80;  // scales 127 / -128
                    const uint16_t d = b ? 0x7bff : 0x0001;
                    p[208] = d & 255; p[209] = d >> 8;
                } else if (type == own::kTypeQ8_0) {
                    for (int i = 0; i < 32; ++i) p[2 + i] = (i % 3 == 0) ? 0x80 : (r ? 0x7f : 0x81);
                    const uint16_t d = b ? 0x7bff : 0x0001;
                    p[0] = d & 255; p[1] = d >> 8;
                } else if (type == own::kTypeQ1_0) {
                    for (int i = 0; i < 16; ++i) p[2 + i] = r ? 0xff : (b & 1 ? 0xaa : 0x00);
                    const uint16_t d = b ? 0x7bff : 0x0001;
                    p[0] = d & 255; p[1] = d >> 8;
                }
            }
        Dev dw(w.size()), out((size_t) rows * K * 4);
        dw.put(w);
        for (int row0 : {0, 2}) {
            const int nrows = rows - row0;
            CHECK(own::dequant_f32(type, dw.p, row0, nrows, K, out.as<float>(), g_stream), "%s dequant refused", type_name(type));
            ck(cudaStreamSynchronize(g_stream));
            const auto y = out.get<float>((size_t) nrows * K);
            int bad = 0;
            for (int r = 0; r < nrows; ++r) {
                std::vector<double> wq, mn;
                parts_ref(type, w.data() + (size_t) (row0 + r) * row_bytes(type, K), K, wq, mn);
                for (int i = 0; i < K; ++i) {
                    const float e = (float) (wq[i] - mn[i / 16]);
                    bad += std::memcmp(&e, &y[(size_t) r * K + i], 4) != 0;
                }
            }
            CHECK(bad == 0, "%s synthetic dequant: %d values differ (row0 %d)", type_name(type), bad, row0);
        }
        if (!own::mmvq_supported(type)) continue;
        // matvec on the same extreme blocks against the oracle (activations incl. all-zero and tie blocks)
        std::vector<float> x = make_acts(K, 2, 5);
        for (int i = 0; i < 32; ++i) x[i] = 0.f;
        for (int i = 0; i < 32; ++i) x[K + 64 + i] = (i % 2 ? -1.f : 1.f) * 0.25f;
        const auto ah = host_quant(x, K, 2);
        Dev img(own::act_size(K, 2)), dy((size_t) 2 * rows * 4);
        quant_dev(x, K, 2, img);
        own::mmvq(type, dw.p, img.p, dy.as<float>(), K, rows, 2, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        const auto y = dy.get<float>(2 * rows);
        for (int c = 0; c < 2; ++c)
            for (int r = 0; r < rows; ++r) {
                const Dot d = dot_ref(type, w.data() + (size_t) r * row_bytes(type, K), ah.data() + (size_t) c * (K / 32), K);
                const double err = std::fabs(y[(size_t) c * rows + r] - d.v);
                CHECK(std::isfinite(y[(size_t) c * rows + r]) && err <= 1e-5 * (d.mag + 1e-30), "%s extreme blocks c%d r%d: %g vs %g (mag %g)",
                      type_name(type), c, r, y[(size_t) c * rows + r], d.v, d.mag);
            }
    }
    std::printf("PASS synthetic edge blocks and dequant_f32 bit-exact across all 16 quant formats\n");
}

// One matrix, n columns: oracle bound on sampled rows, and T-column == T single-column bitwise.
void test_mmvq_case(int type, int K, int n_out, int ncols, uint32_t seed) {
    const auto w = make_weights(type, K, n_out, seed);
    const auto x = make_acts(K, ncols, seed + 1);
    const auto ah = host_quant(x, K, ncols);
    Dev dw(w.size()), img(own::act_size(K, ncols)), dy((size_t) n_out * ncols * 4), ds((size_t) n_out * ncols * 4);
    dw.put(w);
    quant_dev(x, K, ncols, img);
    {
        const auto gi = read_image(img, K, ncols);
        size_t first = ah.size(), nbad = 0;
        for (size_t b = 0; b < ah.size(); ++b) if (std::memcmp(&gi[b], &ah[b], sizeof(own::ActBlock))) { if (first == ah.size()) first = b; ++nbad; }
        CHECK(nbad == 0, "%s K%d ncols%d: device image differs from the host quantiser in %zu of %zu blocks, first %zu", type_name(type), K, ncols, nbad, ah.size(), first);
        if (nbad != 0 && g_fail < 30) {
            const auto& d = gi[first];
            const auto& h = ah[first];
            std::fprintf(stderr, "  block %zu device d %g s %g q0..3 %d %d %d %d | host d %g s %g q0..3 %d %d %d %d | x0 %g %g\n", first, d.d, d.s, d.q[0], d.q[1], d.q[2], d.q[3], h.d, h.s,
                         h.q[0], h.q[1], h.q[2], h.q[3], x[first * 32], x[first * 32 + 1]);
        }
    }
    own::mmvq(type, dw.p, img.p, dy.as<float>(), K, n_out, ncols, g_stream);
    for (int c = 0; c < ncols; ++c)
        own::mmvq(type, dw.p, img.as<char>() + (size_t) c * own::act_size(K, 1), ds.as<float>() + (size_t) c * n_out, K, n_out, 1, g_stream);
    ck(cudaStreamSynchronize(g_stream));
    const auto y = dy.get<float>((size_t) n_out * ncols), ys = ds.get<float>((size_t) n_out * ncols);
    CHECK(bits_equal(y.data(), ys.data(), y.size()), "%s K%d n_out%d: %d-column call differs from single-column calls", type_name(type), K, n_out, ncols);
    for (int ov : {1, 2, 4}) {   // R rows a warp must not change a bit
        set_ov(ov);
        Dev dz((size_t) n_out * ncols * 4);
        own::mmvq(type, dw.p, img.p, dz.as<float>(), K, n_out, ncols, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        set_ov(0);
        const auto z = dz.get<float>((size_t) n_out * ncols);
        CHECK(bits_equal(y.data(), z.data(), y.size()), "%s K%d n_out%d ncols%d: R=%d rows a warp changes bits", type_name(type), K, n_out, ncols, ov);
    }
    std::vector<int> rows;
    for (int r = 0; r < std::min(n_out, 8); ++r) rows.push_back(r);
    for (int r = std::max(8, n_out - 8); r < n_out; ++r) rows.push_back(r);
    for (int i = 0; i < 24 && n_out > 16; ++i) rows.push_back(8 + (int) (rnd() % (n_out - 16)));
    double worst = 0;
    for (int c = 0; c < ncols; ++c)
        for (int r : rows) {
            const Dot d = dot_ref(type, w.data() + (size_t) r * row_bytes(type, K), ah.data() + (size_t) c * (K / 32), K);
            const double err = std::fabs(y[(size_t) c * n_out + r] - d.v) / (d.mag + 1e-30);
            worst = std::max(worst, err);
            CHECK(std::isfinite(y[(size_t) c * n_out + r]) && err <= 1e-5, "%s K%d n_out%d ncols%d c%d r%d: %g vs oracle %g (mag %g)", type_name(type), K, n_out, ncols, c, r,
                  y[(size_t) c * n_out + r], d.v, d.mag);
        }
}

void test_mmvq_all() {
    const int f0 = g_fail;
    int cases = 0;
    for (int type : {own::kTypeQ4_K, own::kTypeQ6_K, own::kTypeQ8_0}) {
        std::vector<int> ks = type == own::kTypeQ8_0 ? std::vector<int>{32, 192, 512, 1536, 3072, 8192, 13824, 16384}
                                                      : std::vector<int>{256, 768, 1536, 3072, 8192, 13824, 16384};
        for (int K : ks)
            for (int n_out : {1, 16, 259}) {
                for (int ncols : {1, 2, 3, 4, 5, 6, 7, 8}) { test_mmvq_case(type, K, n_out, ncols, 1000 + cases); ++cases; }
                test_mmvq_case(type, K, n_out, 11, 5000 + cases);
                test_mmvq_case(type, K, n_out, 16, 5500 + cases);
                test_mmvq_case(type, K, n_out, 13, 5700 + cases);
                test_mmvq_case(type, K, n_out, 17, 6000 + cases);
                cases += 2;
            }
        // narrow Q8_0 shapes: split over 2 warps a row (n_out <= 1024, K >= 2048) and the neighbours that are not
        if (type == own::kTypeQ8_0)
            for (const std::pair<int, int> sh : std::initializer_list<std::pair<int, int>>{{3072, 576}, {3072, 575}, {3072, 1024}, {3072, 1025}, {2048, 1024}, {2048, 33}, {1536, 576}, {3072, 128}, {8192, 16}, {4096, 1}})
                for (int ncols : {1, 2, 3, 4, 8, 16}) { test_mmvq_case(type, sh.first, sh.second, ncols, 7500 + sh.second + ncols); ++cases; }
        // wide matrices (the Hy4 widths): big n_out only with the cheaper K
        for (int ncols : {1, 4}) {
            test_mmvq_case(type, 1536, 16384, ncols, 7000 + ncols);
            test_mmvq_case(type, 3072, 8192, ncols, 7100 + ncols);
            cases += 2;
        }
    }
    std::printf("%s mmvq vs float64 oracle (1e-5 of the term magnitude) and T-column == T single-column: %d cases\n", g_fail == f0 ? "PASS" : "FAILED", cases);
}

void test_mmvq_new_types() {
    const int f0 = g_fail;
    int cases = 0;
    const int new_types[] = {own::kTypeQ2_K, own::kTypeQ3_K, own::kTypeQ5_K,
                             own::kTypeIQ2_XXS, own::kTypeIQ2_XS, own::kTypeIQ2_S,
                             own::kTypeIQ3_XXS, own::kTypeIQ3_S, own::kTypeIQ4_XS,
                             own::kTypeMXFP4, own::kTypeNVFP4, own::kTypeQ1_0};
    for (int type : new_types) {
        std::vector<int> ks = {256, 768, 1536};
        if (type == own::kTypeMXFP4) ks = {32, 64, 256, 768, 1536};
        else if (type == own::kTypeNVFP4) ks = {64, 128, 256, 768, 1536};
        else if (type == own::kTypeQ1_0) ks = {128, 256, 384, 768, 1536};
        for (int K : ks)
            for (int n_out : {1, 16, 67})
                for (int ncols : {1, 2, 4, 8, 11}) {
                    test_mmvq_case(type, K, n_out, ncols, 20000 + cases);
                    ++cases;
                }
    }
    std::printf("%s mmvq new 11 quant types (oracle + multi-col + R=1/2/4 parity): %d cases\n",
                g_fail == f0 ? "PASS" : "FAILED", cases);
}

/// Grouped family on a stack of `slots` matrices.
void test_grouped(int type, int K = 1536, int n_out = 48, int slots = 24) {
    const int f0 = g_fail;
    const int n_group_max = 64;
    const size_t wstride = row_bytes(type, K) * n_out, xrow = own::act_size(K, 1);
    const auto w = make_weights(type, K, n_out * slots, 777 + type);
    const auto w2 = make_weights(type, K, n_out * slots, 888 + type);
    Dev dw(w.size()), dw2(w2.size());
    dw.put(w);
    dw2.put(w2);
    const auto x = make_acts(K, n_group_max, 31 + type);
    Dev img(own::act_size(K, n_group_max));
    quant_dev(x, K, n_group_max, img);
    const auto ah = host_quant(x, K, n_group_max);

    auto reference = [&](const Dev& wmat, int g, const std::vector<int32_t>& ids, bool shared_x, std::vector<float>& out_row) {
        Dev y(n_out * 4);
        const int saved = g_ov;
        own::mmvq_set_rows_per_warp(1);   // the reference is the one-row-a-warp launch
        const int id = ids.empty() ? g : ids[g];
        own::mmvq(type, static_cast<const char*>(wmat.p) + (size_t) id * wstride,
                  img.as<char>() + (shared_x ? 0 : (size_t) g * xrow), y.as<float>(), K, n_out, 1, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        own::mmvq_set_rows_per_warp(saved);
        out_row = y.get<float>(n_out);
    };

    for (int n_group : {1, 5, 16, 17, 33, 64}) {
        for (int mode = 0; mode < 5; ++mode) {
            std::vector<int32_t> ids(n_group);
            for (int g = 0; g < n_group; ++g) {
                if (mode == 0) ids[g] = (int) (rnd() % slots);
                else if (mode == 1) ids[g] = (rnd() % 5 == 0) ? -1 : (int) (rnd() % slots);
                else if (mode == 2) ids[g] = g / 3 % slots;                        // sorted runs of 3
                else if (mode == 3) ids[g] = (g % 23 == 11) ? -1 : (g / 11) % slots; // sorted long runs, holes
                else ids[g] = (g * 7) % slots;
            }
            if (mode == 2 || mode == 3) { /* already sorted-ish */ }
            Dev di(n_group * 4);
            di.put(ids);
            for (int shared = 0; shared < 2; ++shared) {
                const size_t xs = shared ? 0 : xrow;
                Dev y1(n_group * n_out * 4), y2(n_group * n_out * 4), y3(n_group * n_out * 4), y4(n_group * n_out * 4);
                for (Dev* d : {&y1, &y2, &y3, &y4}) d->fill(0x42);
                own::mmvq_grouped_context(type, dw.p, wstride, img.p, xs, y1.as<float>(), K, n_out, n_group, g_stream, di.as<int32_t>(), 1);
                CHECK(own::mmvq_grouped_pair(type, dw.p, wstride, dw2.p, wstride, img.p, xs, y2.as<float>(), y3.as<float>(), K, n_out, n_group, g_stream, di.as<int32_t>(), 1),
                      "pair refused");
                ck(cudaStreamSynchronize(g_stream));
                const auto a = y1.get<float>(n_group * n_out), b = y2.get<float>(n_group * n_out), c = y3.get<float>(n_group * n_out);
                int bad = 0, badpair = 0, untouched = 0;
                for (int g = 0; g < n_group; ++g) {
                    if (ids[g] < 0) {
                        for (int o = 0; o < n_out; ++o) {
                            uint32_t u1, u2, u3;
                            std::memcpy(&u1, &a[(size_t) g * n_out + o], 4); std::memcpy(&u2, &b[(size_t) g * n_out + o], 4); std::memcpy(&u3, &c[(size_t) g * n_out + o], 4);
                            untouched += (u1 != 0x42424242u) + (u2 != 0x42424242u) + (u3 != 0x42424242u);
                        }
                        continue;
                    }
                    std::vector<float> r1, r2;
                    reference(dw, g, ids, shared, r1);
                    reference(dw2, g, ids, shared, r2);
                    bad += std::memcmp(r1.data(), &a[(size_t) g * n_out], n_out * 4) != 0;
                    badpair += std::memcmp(r1.data(), &b[(size_t) g * n_out], n_out * 4) != 0;
                    badpair += std::memcmp(r2.data(), &c[(size_t) g * n_out], n_out * 4) != 0;
                    // the oracle on two rows
                    for (int o : {0, n_out - 1}) {
                        const Dot d = dot_ref(type, w.data() + ((size_t) ids[g] * n_out + o) * row_bytes(type, K), ah.data() + (shared ? 0 : (size_t) g * (K / 32)), K);
                        CHECK(std::fabs(a[(size_t) g * n_out + o] - d.v) <= 1e-5 * (d.mag + 1e-30), "grouped oracle g%d o%d", g, o);
                    }
                }
                CHECK(bad == 0, "%s grouped_context(n_group %d mode %d shared %d): %d groups differ from the single call", type_name(type), n_group, mode, shared, bad);
                CHECK(badpair == 0, "%s grouped_pair: %d differ", type_name(type), badpair);
                CHECK(untouched == 0, "%s grouped: skipped groups were written (%d words)", type_name(type), untouched);

                // window family: the same bits (the window needs per-entry activations; shared x -> xs 0 is fine too)
                for (int variant = 0; variant < 6; ++variant) {
                    for (Dev* d : {&y1, &y2, &y3, &y4}) d->fill(0x42);
                    bool ok = true;
                    float* ya = y1.as<float>();
                    float* yb = y3.as<float>();
                    const int32_t* idp = di.as<int32_t>();
                    switch (variant) {
                        case 0: ok = own::mmvq_window(type, dw.p, wstride, img.p, xs, ya, K, n_out, n_group, g_stream, idp); break;
                        case 1: ok = own::mmvq_window(type, dw.p, wstride, img.p, xs, ya, K, n_out, n_group, g_stream, idp, dw2.p, wstride, yb); break;
                        case 2: ok = own::mmvq_window_pair(type, dw.p, wstride, dw2.p, wstride, img.p, xs, ya, yb, K, n_out, n_group, idp, 4, g_stream); break;
                        case 3: ok = own::mmvq_window_striped_pair(type, dw.p, wstride, dw2.p, wstride, img.p, xs, ya, yb, K, n_out, n_group, g_stream, idp, 1 + (int) (rnd() % 32)); break;
                        case 4: ok = own::mmvq_window_striped(type, dw.p, wstride, img.p, xs, ya, K, n_out, n_group, g_stream, idp, 1 + (int) (rnd() % 8)); break;
                        case 5: ok = own::mmvq_grouped_compact_pair(type, dw.p, wstride, dw2.p, wstride, img.p, xs, ya, yb, K, n_out, n_group, g_stream, idp, 1);
                                own::mmvq_grouped_compact_miss(type, dw.p, wstride, img.p, xs, y4.as<float>(), K, n_out, n_group, g_stream, idp, 1); break;
                    }
                    CHECK(ok, "window variant %d refused", variant);
                    ck(cudaStreamSynchronize(g_stream));
                    const auto ga = y1.get<float>(n_group * n_out), gb = y3.get<float>(n_group * n_out), gm = y4.get<float>(n_group * n_out);
                    int vbad = 0;
                    for (int g = 0; g < n_group; ++g) {
                        if (ids[g] < 0) continue;
                        vbad += std::memcmp(&ga[(size_t) g * n_out], &a[(size_t) g * n_out], n_out * 4) != 0;
                        if (variant == 1 || variant == 2 || variant == 3 || variant == 5) vbad += std::memcmp(&gb[(size_t) g * n_out], &c[(size_t) g * n_out], n_out * 4) != 0;
                        if (variant == 5) vbad += std::memcmp(&gm[(size_t) g * n_out], &a[(size_t) g * n_out], n_out * 4) != 0;
                    }
                    CHECK(vbad == 0, "%s variant %d n_group %d mode %d shared %d: %d rows differ from grouped_context", type_name(type), variant, n_group, mode, shared, vbad);
                    // skipped entries untouched
                    int tw = 0;
                    for (int g = 0; g < n_group; ++g)
                        if (ids[g] < 0) for (int o = 0; o < n_out; ++o) { uint32_t u; std::memcpy(&u, &ga[(size_t) g * n_out + o], 4); tw += u != 0x42424242u; }
                    CHECK(tw == 0, "%s variant %d wrote a skipped entry", type_name(type), variant);
                }
            }
        }
    }
    // null index: group g uses matrix g
    {
        const int n_group = std::min(20, slots);
        Dev y1(n_group * n_out * 4);
        own::mmvq_grouped(type, dw.p, wstride, img.p, xrow, y1.as<float>(), K, n_out, n_group, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        const auto a = y1.get<float>(n_group * n_out);
        std::vector<int32_t> none;
        int bad = 0;
        for (int g = 0; g < n_group; ++g) { std::vector<float> r; reference(dw, g, none, false, r); bad += std::memcmp(r.data(), &a[(size_t) g * n_out], n_out * 4) != 0; }
        CHECK(bad == 0, "%s grouped(null index) differs: %d", type_name(type), bad);
    }
    // grouped_multi: group g applies matrix g (or ids) to ncols columns
    for (int ncols : {1, 2, 3, 5, 8, 9, 16}) {
        const int n_group = std::min(6, 64 / ncols);
        std::vector<int32_t> ids = {3 % slots, 0, -1, 5 % slots, 5 % slots, slots - 1};
        Dev di(ids.size() * 4), y1((size_t) n_group * ncols * n_out * 4);
        di.put(ids);
        y1.fill(0x42);
        const bool ok = own::mmvq_grouped_multi(type, dw.p, wstride, img.p, xrow * ncols, y1.as<float>(), K, n_out, n_group, ncols, g_stream, di.as<int32_t>());
        CHECK(ok, "grouped_multi refused ncols %d", ncols);
        ck(cudaStreamSynchronize(g_stream));
        const auto a = y1.get<float>((size_t) n_group * ncols * n_out);
        int bad = 0;
        for (int g = 0; g < n_group; ++g)
            for (int c = 0; c < ncols; ++c) {
                if (ids[g] < 0) { uint32_t u; std::memcpy(&u, &a[((size_t) g * ncols + c) * n_out], 4); bad += u != 0x42424242u; continue; }
                Dev y(n_out * 4);
                own::mmvq_set_rows_per_warp(1);
                own::mmvq(type, static_cast<const char*>(dw.p) + (size_t) ids[g] * wstride, img.as<char>() + g * xrow * ncols + c * xrow, y.as<float>(), K, n_out, 1, g_stream);
                ck(cudaStreamSynchronize(g_stream));
                own::mmvq_set_rows_per_warp(g_ov);
                const auto r = y.get<float>(n_out);
                bad += std::memcmp(r.data(), &a[((size_t) g * ncols + c) * n_out], n_out * 4) != 0;
            }
        CHECK(bad == 0, "%s grouped_multi ncols %d: %d differ", type_name(type), ncols, bad);
    }
    CHECK(!own::mmvq_grouped_multi(type, dw.p, wstride, img.p, xrow, nullptr, K, n_out, 1, 17, g_stream, nullptr), "grouped_multi must decline ncols 17");
    // mmvq_pair == two mmvq
    for (int ncols : {1, 2, 4, 8, 9}) {
        const int Kp = K;
        Dev y1(n_out * ncols * 4), y2(n_out * ncols * 4), r1(n_out * ncols * 4), r2(n_out * ncols * 4);
        CHECK(own::mmvq_pair(type, dw.p, dw2.p, img.p, y1.as<float>(), y2.as<float>(), Kp, n_out, ncols, g_stream), "mmvq_pair refused");
        own::mmvq_set_rows_per_warp(1);
        own::mmvq(type, dw.p, img.p, r1.as<float>(), Kp, n_out, ncols, g_stream);
        own::mmvq(type, dw2.p, img.p, r2.as<float>(), Kp, n_out, ncols, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        own::mmvq_set_rows_per_warp(g_ov);
        CHECK(std::memcmp(y1.get<float>(n_out * ncols).data(), r1.get<float>(n_out * ncols).data(), n_out * ncols * 4) == 0 &&
              std::memcmp(y2.get<float>(n_out * ncols).data(), r2.get<float>(n_out * ncols).data(), n_out * ncols * 4) == 0, "%s pair ncols %d differs", type_name(type), ncols);
    }
    std::printf("%s %s grouped / pair / window / striped / compact / multi: bit-identical to the single-matrix call, skipped groups untouched\n", g_fail == f0 ? "PASS" : "FAILED", type_name(type));
}

// --------------------------------------------------------------------------- SwiGLU quantisers

/// THE ONE PLACE the test states what the stored `s` of a block must be, given the exact float64 values h[0..31]
/// (sum = their sum, mag = the sum of their magnitudes). Rule E: s = d * (float)(sum of the block's own quants), one
/// float32 multiply; and it must sit within the rounding error of the exact sum (|s - sum| <= d/2 * 32 + float slack).
bool s_field_ok(const own::ActBlock& A, const double (&h)[32], double sum, double mag) {
    (void) h;
    int sq = 0;
    for (int i = 0; i < 32; ++i) sq += A.q[i];
    const float expect = A.d * static_cast<float>(sq);
    return std::memcmp(&expect, &A.s, 4) == 0 && std::fabs(A.s - sum) <= 16.0 * A.d + 1e-5 * mag + 1e-30;
}

void test_swiglu() {
    const int K = 1536, cols = 7;
    std::vector<float> g((size_t) K * cols), u((size_t) K * cols);
    for (size_t i = 0; i < g.size(); ++i) { g[i] = nrand() * 8.f; u[i] = nrand() * 8.f; }
    g[3] = 50.f; g[4] = -50.f; u[3] = 40.f; u[4] = -40.f; g[100] = 10.f; u[100] = -10.f; g[101] = 10.000001f; u[101] = 10.000001f;
    for (int i = 0; i < 32; ++i) { g[32 * 5 + i] = 0.f; u[32 * 5 + i] = 3.f; }   // an all-zero result block
    Dev dg(g.size() * 4), du(u.size() * 4), img(own::act_size(K, cols)), img2(own::act_size(K, cols));
    dg.put(g);
    du.put(u);
    const float limit = 10.f;
    for (int mode = 0; mode < 3; ++mode) {
        std::vector<int32_t> mask = {0, -1, 2, 3, -1, 5, 6};
        Dev dm(mask.size() * 4);
        dm.put(mask);
        img.fill(0x55);
        if (mode == 0) own::swiglu_quantize_act(dg.as<float>(), du.as<float>(), img.p, K, cols, g_stream);
        else if (mode == 1) own::swiglu_clamp_quantize_act(dg.as<float>(), du.as<float>(), img.p, K, cols, limit, g_stream);
        else own::swiglu_clamp_quantize_act_masked(dg.as<float>(), du.as<float>(), img.p, K, cols, limit, dm.as<int32_t>(), g_stream);
        ck(cudaStreamSynchronize(g_stream));
        const auto got = read_image(img, K, cols);
        int bad = 0, untouched = 0;
        for (int c = 0; c < cols; ++c)
            for (int b = 0; b < K / 32; ++b) {
                const own::ActBlock& A = got[(size_t) c * (K / 32) + b];
                if (mode == 2 && mask[c] < 0) {
                    for (size_t k = 0; k < sizeof(A); ++k) untouched += reinterpret_cast<const uint8_t*>(&A)[k] != 0x55;
                    continue;
                }
                double h[32], amax = 0, sum = 0, mag = 0;
                for (int i = 0; i < 32; ++i) {
                    double gg = g[(size_t) c * K + 32 * b + i], uu = u[(size_t) c * K + 32 * b + i];
                    if (mode >= 1) { gg = std::min(gg, (double) limit); uu = std::min(std::max(uu, (double) -limit), (double) limit); }
                    h[i] = gg / (1.0 + std::exp(-gg)) * uu;
                    amax = std::max(amax, std::fabs(h[i]));
                    sum += h[i];
                    mag += std::fabs(h[i]);
                }
                // d = amax/127, s = sum of h (the original values), q = round(h / d) within one step, dequantised error small
                if (!(std::fabs(A.d - amax / 127.0) <= 1e-5 * amax / 127.0 + 1e-30)) ++bad;
                if (!s_field_ok(A, h, sum, mag)) ++bad;
                for (int i = 0; i < 32; ++i) {
                    const double expect = amax > 0 ? h[i] / (amax / 127.0) : 0.0;
                    if (std::fabs(A.q[i] - expect) > 1.0001) ++bad;
                }
            }
        CHECK(bad == 0, "swiglu mode %d: %d value checks failed", mode, bad);
        CHECK(untouched == 0, "swiglu masked: skipped columns written (%d bytes)", untouched);
    }
    std::printf("PASS swiglu quantisers vs the float64 formula (gate bounded above, up at both ends, clamp 10, masked columns untouched)\n");
    // the quantisation of the SwiGLU output is the same as rule E applied to the F32 SwiGLU values the kernel formed
    (void) img2;
}

// --------------------------------------------------------------------------- combine, bf16

void test_combine() {
    for (int k : {1, 2, 3, 10, 15, 16})
        for (int n_tok : {1, 3, 5}) {
            const int N = 1537;
            std::vector<float> parts((size_t) n_tok * k * N), wts((size_t) n_tok * k), shared((size_t) n_tok * N);
            for (auto& v : parts) v = nrand();
            for (auto& v : wts) v = urand() * 2.f;
            for (auto& v : shared) v = nrand();
            Dev dp(parts.size() * 4), dw(wts.size() * 4), ds(shared.size() * 4), dout((size_t) n_tok * N * 4), dout2((size_t) n_tok * N * 4);
            dp.put(parts); dw.put(wts); ds.put(shared);
            own::moe_combine_multi(dp.as<float>(), dw.as<float>(), nullptr, dout.as<float>(), N, k, n_tok, g_stream);
            own::moe_combine_multi(dp.as<float>(), dw.as<float>(), ds.as<float>(), dout2.as<float>(), N, k, n_tok, g_stream);
            ck(cudaStreamSynchronize(g_stream));
            const auto o = dout.get<float>((size_t) n_tok * N), o2 = dout2.get<float>((size_t) n_tok * N);
            int bad = 0;
            for (int t = 0; t < n_tok; ++t)
                for (int e = 0; e < N; ++e) {
                    double v = 0, mag = 0;
                    for (int j = 0; j < k; ++j) { const double p = (double) parts[((size_t) t * k + j) * N + e] * wts[(size_t) t * k + j]; v += p; mag += std::fabs(p); }
                    bad += !(std::fabs(o[(size_t) t * N + e] - v) <= 1e-5 * mag + 1e-30);
                    bad += !(std::fabs(o2[(size_t) t * N + e] - (v + shared[(size_t) t * N + e])) <= 1e-5 * (mag + std::fabs(shared[(size_t) t * N + e])) + 1e-30);
                }
            // a row alone gives the row's bits
            Dev dout3((size_t) N * 4);
            own::moe_combine_multi(dp.as<float>() + (size_t) (n_tok - 1) * k * N, dw.as<float>() + (size_t) (n_tok - 1) * k, nullptr, dout3.as<float>(), N, k, 1, g_stream);
            ck(cudaStreamSynchronize(g_stream));
            const auto o3 = dout3.get<float>(N);
            CHECK(std::memcmp(o3.data(), &o[(size_t) (n_tok - 1) * N], N * 4) == 0, "combine row alone differs (k %d)", k);
            CHECK(bad == 0, "combine k %d n_tok %d: %d values off", k, n_tok, bad);
        }
    std::printf("PASS moe_combine_multi vs float64 (k 1..16, with and without shared) and row independence\n");
}

void test_bf16() {
    for (int n_in : {2, 30, 192, 1536, 3072, 3070, 12288})
        for (int ncols : {1, 2, 3, 5, 8, 9}) {
            const int n_out = 37;
            for (int shift : {0, 2}) {   // 2 bytes: a pointer that is not 16-byte aligned (scalar path)
                std::vector<uint16_t> w((size_t) n_in * n_out + 8);
                for (auto& v : w) v = (uint16_t) (half_bits(nrand()) & 0xffff) | 0;   // random 16-bit patterns made finite below
                for (auto& v : w) { const float f = nrand() * std::ldexp(1.f, (int) (rnd() % 9) - 4); uint32_t b; std::memcpy(&b, &f, 4); v = (uint16_t) (b >> 16); }
                std::vector<float> x((size_t) n_in * ncols);
                for (auto& v : x) v = nrand();
                Dev dw(w.size() * 2 + 32), dx(x.size() * 4), dy((size_t) n_out * ncols * 4), ds((size_t) n_out * ncols * 4);
                dw.put(w, shift);
                dx.put(x);
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(dw.as<char>() + shift);
                if (shift == 2 && (n_in % 2)) continue;
                own::bf16_gemv_cols(dx.as<float>(), wp, dy.as<float>(), n_in, n_out, ncols, g_stream);
                for (int c = 0; c < ncols; ++c) own::bf16_gemv(dx.as<float>() + (size_t) c * n_in, wp, ds.as<float>() + (size_t) c * n_out, n_in, n_out, g_stream);
                ck(cudaStreamSynchronize(g_stream));
                const auto y = dy.get<float>((size_t) n_out * ncols), ys = ds.get<float>((size_t) n_out * ncols);
                CHECK(bits_equal(y.data(), ys.data(), y.size()), "bf16 n_in %d ncols %d shift %d: cols differ from singles", n_in, ncols, shift);
                int bad = 0;
                for (int c = 0; c < ncols; ++c)
                    for (int o = 0; o < n_out; ++o) {
                        double v = 0, mag = 0;
                        for (int i = 0; i < n_in; ++i) {
                            uint32_t b = (uint32_t) w[(size_t) o * n_in + i] << 16; float wf; std::memcpy(&wf, &b, 4);
                            const double t = (double) wf * x[(size_t) c * n_in + i]; v += t; mag += std::fabs(t);
                        }
                        bad += !(std::fabs(y[(size_t) c * n_out + o] - v) <= 1e-5 * mag + 1e-30);
                    }
                CHECK(bad == 0, "bf16 n_in %d ncols %d shift %d: %d values off", n_in, ncols, shift, bad);
            }
        }
    std::printf("PASS bf16 matvec vs float64 and columns == singles (incl. a misaligned weight pointer)\n");
}

void test_dequant_types() {
    // F32 / F16 / BF16 pass-through, bit-exact
    const int K = 96, rows = 3;
    std::vector<float> f((size_t) K * rows);
    for (auto& v : f) v = nrand();
    Dev d32(f.size() * 4), out(f.size() * 4);
    d32.put(f);
    CHECK(own::dequant_f32(own::kTypeF32, d32.p, 1, 2, K, out.as<float>(), g_stream), "f32");
    std::vector<uint16_t> h(f.size()), b(f.size());
    for (size_t i = 0; i < f.size(); ++i) { h[i] = half_bits(f[i]); uint32_t u; std::memcpy(&u, &f[i], 4); b[i] = (uint16_t) (u >> 16); }
    Dev dh(h.size() * 2), db(b.size() * 2), oh(f.size() * 4), ob(f.size() * 4);
    dh.put(h); db.put(b);
    CHECK(own::dequant_f32(own::kTypeF16, dh.p, 0, rows, K, oh.as<float>(), g_stream), "f16");
    CHECK(own::dequant_f32(own::kTypeBF16, db.p, 0, rows, K, ob.as<float>(), g_stream), "bf16");
    ck(cudaStreamSynchronize(g_stream));
    const auto a = out.get<float>(2 * K), ah = oh.get<float>(f.size()), ab = ob.get<float>(f.size());
    CHECK(std::memcmp(a.data(), &f[K], 2 * K * 4) == 0, "f32 copy");
    int bad = 0;
    for (size_t i = 0; i < f.size(); ++i) {
        const float eh = __half2float(__ushort_as_half(h[i]));
        uint32_t u = (uint32_t) b[i] << 16; float eb; std::memcpy(&eb, &u, 4);
        bad += std::memcmp(&eh, &ah[i], 4) != 0; bad += std::memcmp(&eb, &ab[i], 4) != 0;
    }
    CHECK(bad == 0, "f16/bf16 dequant: %d", bad);
    CHECK(!own::dequant_f32(2, d32.p, 0, 1, 32, out.as<float>(), g_stream), "an unsupported type must be declined");
    std::printf("PASS dequant_f32 F32/F16/BF16 and refusal of other types\n");
}

// --------------------------------------------------------------------------- graph capture

void test_graph() {
    const int K = 1536, n_out = 96, slots = 8, n_group = 16;
    const size_t wstride = row_bytes(own::kTypeQ4_K, K) * n_out;
    const auto wg = make_weights(own::kTypeQ4_K, K, n_out * slots, 3), wu = make_weights(own::kTypeQ4_K, K, n_out * slots, 4);
    const auto wd = make_weights(own::kTypeQ6_K, n_out * 0 + 1536, 1536, 5);
    Dev dwg(wg.size()), dwu(wu.size()), dwd(wd.size());
    dwg.put(wg); dwu.put(wu); dwd.put(wd);
    const auto x = make_acts(K, 1, 11);
    std::vector<int32_t> ids(n_group);
    for (int g = 0; g < n_group; ++g) ids[g] = g % 3 == 2 ? -1 : (g * 5) % slots;
    Dev dx(x.size() * 4), di(n_group * 4), img(own::act_size(K, 1)), gate(n_group * n_out * 4), up(n_group * n_out * 4), hq(own::act_size(n_out, n_group)), y(n_group * 1536 * 4);
    dx.put(x); di.put(ids);
    auto sequence = [&](cudaStream_t s) {
        own::quantize_act(dx.as<float>(), img.p, K, 1, s);
        own::mmvq_grouped_pair(own::kTypeQ4_K, dwg.p, wstride, dwu.p, wstride, img.p, 0, gate.as<float>(), up.as<float>(), K, n_out, n_group, s, di.as<int32_t>(), 1);
        own::swiglu_clamp_quantize_act_masked(gate.as<float>(), up.as<float>(), hq.p, n_out, n_group, 10.f, di.as<int32_t>(), s);
        own::mmvq_grouped_context(own::kTypeQ6_K, dwd.p, 0, hq.p, own::act_size(n_out, 1), y.as<float>(), n_out, 1536, n_group, s, nullptr, 1);
    };
    auto run_eager = [&]() { gate.fill(0); up.fill(0); hq.fill(0); y.fill(0); sequence(g_stream); ck(cudaStreamSynchronize(g_stream)); return y.get<float>(n_group * 1536); };
    // n_out = 96 is a multiple of 32; the down matrix is 1536 rows x 96 (K=96 is not a multiple of 256 for Q6_K) -> use Q8_0 instead
    (void) run_eager;
    // keep the sequence valid for Q6_K: K of the down product must be a multiple of 256, so build the chain with n_out 256
    const int n2 = 256;
    const size_t wstride2 = row_bytes(own::kTypeQ4_K, K) * n2;
    const auto wg2 = make_weights(own::kTypeQ4_K, K, n2 * slots, 13), wu2 = make_weights(own::kTypeQ4_K, K, n2 * slots, 14);
    const auto wd2 = make_weights(own::kTypeQ6_K, n2, 1536 * slots, 15);
    Dev g2(wg2.size()), u2(wu2.size()), d2(wd2.size()), gate2((size_t) n_group * n2 * 4), up2((size_t) n_group * n2 * 4), hq2(own::act_size(n2, n_group)), y2((size_t) n_group * 1536 * 4);
    g2.put(wg2); u2.put(wu2); d2.put(wd2);
    const size_t dstride = row_bytes(own::kTypeQ6_K, n2) * 1536;
    auto seq2 = [&](cudaStream_t s) {
        own::quantize_act(dx.as<float>(), img.p, K, 1, s);
        own::mmvq_grouped_pair(own::kTypeQ4_K, g2.p, wstride2, u2.p, wstride2, img.p, 0, gate2.as<float>(), up2.as<float>(), K, n2, n_group, s, di.as<int32_t>(), 1);
        own::swiglu_clamp_quantize_act_masked(gate2.as<float>(), up2.as<float>(), hq2.p, n2, n_group, 10.f, di.as<int32_t>(), s);
        own::mmvq_grouped_context(own::kTypeQ6_K, d2.p, dstride, hq2.p, own::act_size(n2, 1), y2.as<float>(), n2, 1536, n_group, s, di.as<int32_t>(), 1);
    };
    y2.fill(0);
    seq2(g_stream);
    ck(cudaStreamSynchronize(g_stream));
    const auto eager = y2.get<float>((size_t) n_group * 1536);
    y2.fill(0); gate2.fill(0); up2.fill(0); hq2.fill(0);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    seq2(g_stream);
    ck(cudaStreamEndCapture(g_stream, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int rep = 0; rep < 3; ++rep) {
        y2.fill(0);
        ck(cudaGraphLaunch(exec, g_stream));
        ck(cudaStreamSynchronize(g_stream));
        const auto cap = y2.get<float>((size_t) n_group * 1536);
        CHECK(std::memcmp(cap.data(), eager.data(), cap.size() * 4) == 0, "graph replay %d differs from eager", rep);
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::printf("PASS captured graph (quantise -> pair -> masked swiglu -> grouped down) replays eager bit for bit\n");
}

void test_fused_gu_swiglu() {
    const int f0 = g_fail;
    const int types[] = {own::kTypeQ4_K, own::kTypeQ6_K, own::kTypeQ8_0,
                         own::kTypeIQ2_S, own::kTypeIQ3_S, own::kTypeIQ4_XS, own::kTypeQ5_K, own::kTypeQ1_0};
    for (int type : types) {
        const int K = 512, n_out = 128, slots = 10, n_group = 18;
        const size_t wstride = row_bytes(type, K) * n_out;
        const size_t xrow = own::act_size(K, 1);
        const auto wg = make_weights(type, K, n_out * slots, 3100 + type);
        const auto wu = make_weights(type, K, n_out * slots, 3200 + type);
        const auto x = make_acts(K, n_group, 3300 + type);
        Dev dwg(wg.size()), dwu(wu.size()), img(own::act_size(K, n_group));
        dwg.put(wg); dwu.put(wu);
        quant_dev(x, K, n_group, img);

        // 1. Single/multi-column pair (unclamped and clamped)
        for (int ncols : {1, 2, 4, 8, 9}) {
            for (float clamp : {0.0f, 7.0f}) {
                Dev gbuf((size_t) ncols * n_out * 4), ubuf((size_t) ncols * n_out * 4);
                Dev ref_q8(own::act_size(n_out, ncols)), got_q8(own::act_size(n_out, ncols));
                ref_q8.fill(0x33); got_q8.fill(0x33);
                CHECK(own::mmvq_pair(type, dwg.p, dwu.p, img.p, gbuf.as<float>(), ubuf.as<float>(), K, n_out, ncols, g_stream),
                      "%s pair ref refused", type_name(type));
                if (clamp > 0.0f) own::swiglu_clamp_quantize_act(gbuf.as<float>(), ubuf.as<float>(), ref_q8.p, n_out, ncols, clamp, g_stream);
                else own::swiglu_quantize_act(gbuf.as<float>(), ubuf.as<float>(), ref_q8.p, n_out, ncols, g_stream);
                CHECK(own::mmvq_pair_swiglu_quant(type, dwg.p, dwu.p, img.p, got_q8.p, K, n_out, ncols, clamp, g_stream),
                      "%s fused pair refused", type_name(type));
                ck(cudaStreamSynchronize(g_stream));
                const auto a = read_image(ref_q8, n_out, ncols);
                const auto b = read_image(got_q8, n_out, ncols);
                CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(own::ActBlock)) == 0,
                      "%s fused pair_swiglu_quant ncols=%d clamp=%g differs from unfused", type_name(type), ncols, clamp);
            }
        }

        // 2. Grouped & Window with skipped (-1) entries and striped grid_cap
        std::vector<int32_t> ids = {0, 0, 0, -1, 2, 2, 2, 2, 2, 5, -1, 7, 7, 9, 9, 9, -1, 1};
        Dev di(ids.size() * 4);
        di.put(ids);
        for (int shared : {0, 1}) {
            const size_t xs = shared ? 0 : xrow;
            Dev gbuf((size_t) n_group * n_out * 4), ubuf((size_t) n_group * n_out * 4);
            Dev ref_q8(own::act_size(n_out, n_group)), got_g(own::act_size(n_out, n_group)), got_w(own::act_size(n_out, n_group));
            ref_q8.fill(0x5A); got_g.fill(0x5A); got_w.fill(0x5A);
            CHECK(own::mmvq_grouped_pair(type, dwg.p, wstride, dwu.p, wstride, img.p, xs, gbuf.as<float>(), ubuf.as<float>(), K, n_out, n_group, g_stream, di.as<int32_t>(), 1), "grouped_pair ref");
            own::swiglu_clamp_quantize_act_masked(gbuf.as<float>(), ubuf.as<float>(), ref_q8.p, n_out, n_group, 7.0f, di.as<int32_t>(), g_stream);
            CHECK(own::mmvq_grouped_pair_swiglu_quant(type, dwg.p, wstride, dwu.p, wstride, img.p, xs, got_g.p, K, n_out, n_group, 7.0f, di.as<int32_t>(), g_stream, 4),
                  "%s fused grouped_pair_swiglu_quant refused", type_name(type));
            CHECK(own::mmvq_window_pair_swiglu_quant(type, dwg.p, wstride, dwu.p, wstride, img.p, xs, got_w.p, K, n_out, n_group, 7.0f, di.as<int32_t>(), 4, g_stream),
                  "%s fused window_pair_swiglu_quant refused", type_name(type));
            ck(cudaStreamSynchronize(g_stream));
            const auto rb = ref_q8.get<uint8_t>(own::act_size(n_out, n_group));
            const auto gb = got_g.get<uint8_t>(own::act_size(n_out, n_group));
            const auto wb = got_w.get<uint8_t>(own::act_size(n_out, n_group));
            CHECK(std::memcmp(rb.data(), gb.data(), rb.size()) == 0, "%s fused grouped differs (shared=%d)", type_name(type), shared);
            CHECK(std::memcmp(rb.data(), wb.data(), rb.size()) == 0, "%s fused window differs (shared=%d)", type_name(type), shared);
        }
    }
    std::printf("%s fused gate+up+SwiGLU+Rule-E quant bit-identical to unfused (pair, grouped, striped, window, masked)\n",
                g_fail == f0 ? "PASS" : "FAILED");
}

void test_fused_norm_and_launch() {
    const int f0 = g_fail;
    const float eps = 1e-5f;
    // 1. rms_norm_quantize_act vs rms_norm_block + quantize_act (0-ULP bit-exact)
    for (int cols : {64, 256, 1536, 3072, 12288}) {
        const int rows = (cols >= 12288) ? 2 : 5;
        std::vector<float> x = make_acts(cols, rows, 4100 + cols);
        std::vector<float> w(cols);
        for (int i = 0; i < cols; ++i) w[i] = 0.5f + urand();
        Dev dx(x.size() * 4), dw(w.size() * 4);
        dx.put(x); dw.put(w);
        for (int weighted : {0, 1}) {
            const float* wp = weighted ? dw.as<float>() : nullptr;
            Dev ref_f(x.size() * 4), ref_q(own::act_size(cols, rows));
            own::rms_norm_block(dx.as<float>(), wp, ref_f.as<float>(), rows, cols, eps, g_stream);
            own::quantize_act(ref_f.as<float>(), ref_q.p, cols, rows, g_stream);

            // out-of-place
            Dev got_f(x.size() * 4), got_q(own::act_size(cols, rows));
            own::rms_norm_quantize_act(dx.as<float>(), wp, got_f.as<float>(), got_q.p, rows, cols, eps, g_stream);
            // in-place
            Dev ip_f(x.size() * 4), ip_q(own::act_size(cols, rows));
            ip_f.put(x);
            own::rms_norm_quantize_act(ip_f.as<float>(), wp, ip_f.as<float>(), ip_q.p, rows, cols, eps, g_stream);
            // null f32 output
            Dev nf_q(own::act_size(cols, rows));
            own::rms_norm_quantize_act(dx.as<float>(), wp, nullptr, nf_q.p, rows, cols, eps, g_stream);
            ck(cudaStreamSynchronize(g_stream));

            const auto rf = ref_f.get<float>(x.size()), gf = got_f.get<float>(x.size()), ipf = ip_f.get<float>(x.size());
            const auto rq = read_image(ref_q, cols, rows);
            const auto gq = read_image(got_q, cols, rows);
            const auto ipq = read_image(ip_q, cols, rows);
            const auto nfq = read_image(nf_q, cols, rows);
            CHECK(bits_equal(rf.data(), gf.data(), rf.size()), "rms_norm_quant f32 cols=%d w=%d", cols, weighted);
            CHECK(bits_equal(rf.data(), ipf.data(), rf.size()), "rms_norm_quant in-place f32 cols=%d w=%d", cols, weighted);
            CHECK(std::memcmp(rq.data(), gq.data(), rq.size() * sizeof(own::ActBlock)) == 0, "rms_norm_quant q8 cols=%d w=%d", cols, weighted);
            CHECK(std::memcmp(rq.data(), ipq.data(), rq.size() * sizeof(own::ActBlock)) == 0, "rms_norm_quant in-place q8 cols=%d w=%d", cols, weighted);
            CHECK(std::memcmp(rq.data(), nfq.data(), rq.size() * sizeof(own::ActBlock)) == 0, "rms_norm_quant null-f32 q8 cols=%d w=%d", cols, weighted);
        }
    }

    // 2. rms_norm_strided vs per-token rms_norm_block (Engram kv -> nk + nv pattern)
    {
        const int n_embd = 3072, hc = 4, n_tok = 17;
        const size_t kv_elems = (size_t) n_tok * (hc + 1) * n_embd;
        std::vector<float> kv(kv_elems);
        for (auto& v : kv) v = nrand();
        Dev dkv(kv_elems * 4);
        dkv.put(kv);
        Dev ref_nk((size_t) n_tok * hc * n_embd * 4), ref_nv((size_t) n_tok * n_embd * 4);
        Dev got_nk((size_t) n_tok * hc * n_embd * 4), got_nv((size_t) n_tok * n_embd * 4);
        for (int t = 0; t < n_tok; ++t) {
            own::rms_norm_block(dkv.as<float>() + (size_t) t * (hc + 1) * n_embd, nullptr,
                                ref_nk.as<float>() + (size_t) t * hc * n_embd, hc, n_embd, eps, g_stream);
            own::rms_norm_block(dkv.as<float>() + ((size_t) t * (hc + 1) + hc) * n_embd, nullptr,
                                ref_nv.as<float>() + (size_t) t * n_embd, 1, n_embd, eps, g_stream);
        }
        const std::int64_t kv_stride = (std::int64_t) (hc + 1) * n_embd;
        own::rms_norm_strided(dkv.as<float>(), nullptr, got_nk.as<float>(), (std::int64_t) hc * n_tok, n_embd,
                              hc, kv_stride, (std::int64_t) hc * n_embd, eps, g_stream);
        own::rms_norm_strided(dkv.as<float>() + (size_t) hc * n_embd, nullptr, got_nv.as<float>(), n_tok, n_embd,
                              1, kv_stride, n_embd, eps, g_stream);
        ck(cudaStreamSynchronize(g_stream));
        CHECK(bits_equal(ref_nk.get<float>((size_t) n_tok * hc * n_embd).data(),
                         got_nk.get<float>((size_t) n_tok * hc * n_embd).data(), (size_t) n_tok * hc * n_embd),
              "rms_norm_strided nk differs");
        CHECK(bits_equal(ref_nv.get<float>((size_t) n_tok * n_embd).data(),
                         got_nv.get<float>((size_t) n_tok * n_embd).data(), (size_t) n_tok * n_embd),
              "rms_norm_strided nv differs");
    }

    // 3. dequant_f32_gather_broadcast vs per-token dequant_f32 + host broadcast
    {
        const int K = 512, vocab = 29, hc = 4;
        const std::vector<int32_t> ids = {0, 28, 5, 5, 13, 1, 27, 19, 0, 11, 7, 22, 16, 3, 28, 9, 4, 15, 2};
        const int n_tok = (int) ids.size();
        Dev dids(ids.size() * 4);
        dids.put(ids);
        const int types[] = {own::kTypeQ8_0, own::kTypeQ4_K, own::kTypeQ6_K,
                             own::kTypeIQ2_S, own::kTypeIQ3_S, own::kTypeIQ4_XS,
                             own::kTypeQ5_K, own::kTypeMXFP4, own::kTypeNVFP4, own::kTypeQ1_0};
        for (int type : types) {
            const auto w = make_weights(type, K, vocab, 4500 + type);
            Dev dw(w.size());
            dw.put(w);
            Dev ref_rows((size_t) n_tok * K * 4), got_out((size_t) n_tok * hc * K * 4), got_one((size_t) hc * K * 4);
            for (int t = 0; t < n_tok; ++t)
                CHECK(own::dequant_f32(type, dw.p, ids[t], 1, K, ref_rows.as<float>() + (size_t) t * K, g_stream),
                      "dequant_f32 ref %s", type_name(type));
            CHECK(own::dequant_f32_gather_broadcast(type, dw.p, dids.as<int32_t>(), 0, n_tok, K, hc, got_out.as<float>(), g_stream),
                  "gather_broadcast %s", type_name(type));
            CHECK(own::dequant_f32_gather_broadcast(type, dw.p, nullptr, ids[4], 1, K, hc, got_one.as<float>(), g_stream),
                  "gather_broadcast single %s", type_name(type));
            ck(cudaStreamSynchronize(g_stream));
            const auto rr = ref_rows.get<float>((size_t) n_tok * K);
            const auto go = got_out.get<float>((size_t) n_tok * hc * K);
            const auto g1 = got_one.get<float>((size_t) hc * K);
            int bad = 0;
            for (int t = 0; t < n_tok; ++t)
                for (int h = 0; h < hc; ++h)
                    bad += std::memcmp(&rr[(size_t) t * K], &go[((size_t) t * hc + h) * K], K * 4) != 0;
            for (int h = 0; h < hc; ++h)
                bad += std::memcmp(&rr[(size_t) 4 * K], &g1[(size_t) h * K], K * 4) != 0;
            CHECK(bad == 0, "dequant_f32_gather_broadcast %s: %d stream mismatches", type_name(type), bad);
        }
    }
    std::printf("%s fused rms_norm+quant, strided rms_norm, and gather_broadcast bit-identical\n",
                g_fail == f0 ? "PASS" : "FAILED");
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    ck(cudaStreamCreate(&g_stream));  // a blocking stream: the synchronous cudaMemcpy uploads are ordered before its kernels
    const std::string vec = argc > 1 ? argv[1] : "format-vectors";
    test_quantiser();
    test_golden(vec);
    test_dequant_synthetic();
    test_dequant_types();
    test_mmvq_all();
    test_mmvq_new_types();
    for (int ov : {0, 1, 2, 4}) {
        set_ov(ov);
        std::printf("-- rows a warp forced to %d (0 = automatic)\n", ov);
        for (int type : {own::kTypeQ4_K, own::kTypeQ6_K, own::kTypeQ8_0}) test_grouped(type);
        test_grouped(own::kTypeQ8_0, 3072, 576, 8);   // a split shape through every grouped variant
    }
    set_ov(0);
    for (int type : {own::kTypeQ2_K, own::kTypeQ3_K, own::kTypeQ5_K,
                     own::kTypeIQ2_XXS, own::kTypeIQ2_XS, own::kTypeIQ2_S,
                     own::kTypeIQ3_XXS, own::kTypeIQ3_S, own::kTypeIQ4_XS,
                     own::kTypeMXFP4, own::kTypeNVFP4, own::kTypeQ1_0}) {
        test_grouped(type, 512, 37, 12);
    }
    for (int ov : {1, 2, 4}) {
        set_ov(ov);
        for (int type : {own::kTypeIQ2_S, own::kTypeIQ3_S, own::kTypeIQ4_XS, own::kTypeQ5_K, own::kTypeQ1_0})
            test_grouped(type, 512, 37, 12);
    }
    set_ov(0);
    test_swiglu();
    test_combine();
    test_bf16();
    test_graph();
    test_fused_gu_swiglu();
    test_fused_norm_and_launch();
    ck(cudaStreamDestroy(g_stream));
    std::printf("decode_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
