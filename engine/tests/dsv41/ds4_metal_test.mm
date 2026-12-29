// engine/tests/dsv41/ds4_metal_test.mm
// Cleanroom Apple Silicon Metal GPU unit test & M5 Max microbenchmark for DeepSeek-V4.1-Flash-1214:
//   1. Native Q1_0 (qt=41) dequant (F32 & F16), GEMV, fused SwiGLU gate_up + down (max_err < 1e-4 vs FP64)
//   2. IQ1_S (19), IQ1_M (29), IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ4_NL (20), Q4_K (12), Q6_K (14), Q8_0 (8), MXFP4 (39, DSpark-3)
//   3. All 4 Engram formats: MXFP8 (official 1214 safetensors), IQ4_NL (GGUF), Q8_0 (GGUF), BF16 (safetensors)
//   4. Cleanroom Vision (mmproj) RMSNorm + BF16 GEMM
//   5. Live bandwidth microbenchmark + optional direct inspection of ~/models/ds41-1214/ GGUFs
// Zero ggml / zero llama.cpp / zero MMQ.

#include "ds4_metal_backend.hpp"
#include "strata/dsv41/mv_arch.hpp"
#include "strata/dsv41/mv_gguf.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::ds4;
using namespace strata::ds4::mv;

int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                                        \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);      \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

uint16_t rd_u16_h(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t rd_u32_h(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
double rd_f16_h(const uint8_t* p) { return static_cast<double>(f16_bits_to_f32(rd_u16_h(p))); }

// Exact FP64 reference dot product against Q8_0 activations (int8 xq, float xd) for every tested GGUF quant type.
double ref_dot_q8(int qt, const uint8_t* row, const int8_t* xq, const float* xd, int K) {
    const QTypeInfo qi = qtype_info(qt);
    const int nblk = K / qi.block_elems;
    const int sb_per_blk = qi.block_elems / 32;
    double acc = 0.0;
    for (int b = 0; b < nblk; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * qi.block_bytes;
        const int8_t* xqb = xq + static_cast<size_t>(b) * qi.block_elems;
        const float* xdb = xd + static_cast<size_t>(b) * sb_per_blk;
        if (qt == kQtQ1_0) {
            const double d = rd_f16_h(blk);
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t m32 = rd_u32_h(blk + 2 + sb * 4);
                int64_t isum = 0;
                for (int j = 0; j < 32; ++j) isum += ((m32 >> j) & 1u) ? xqb[sb * 32 + j] : -xqb[sb * 32 + j];
                acc += d * static_cast<double>(xdb[sb]) * static_cast<double>(isum);
            }
        } else if (qt == kQtMXFP4) {
            const uint32_t e = blk[0];
            const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
            float df = 0.0f;
            std::memcpy(&df, &bits, 4);
            int64_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[1 + j];
                isum += static_cast<int64_t>(kvalues_fp4[q & 0xF]) * xqb[j] +
                        static_cast<int64_t>(kvalues_fp4[q >> 4]) * xqb[j + 16];
            }
            acc += static_cast<double>(df) * static_cast<double>(xdb[0]) * static_cast<double>(isum);
        } else if (qt == kQtQ8_0) {
            const double d = rd_f16_h(blk);
            int64_t isum = 0;
            for (int j = 0; j < 32; ++j) isum += static_cast<int64_t>(static_cast<int8_t>(blk[2 + j])) * xqb[j];
            acc += d * static_cast<double>(xdb[0]) * static_cast<double>(isum);
        } else if (qt == kQtIQ4_NL) {
            const double d = rd_f16_h(blk);
            int64_t isum = 0;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = blk[2 + j];
                isum += static_cast<int64_t>(kvalues_iq4nl[q & 0xF]) * xqb[j] +
                        static_cast<int64_t>(kvalues_iq4nl[q >> 4]) * xqb[j + 16];
            }
            acc += d * static_cast<double>(xdb[0]) * static_cast<double>(isum);
        } else if (qt == kQtIQ1_S) {
            const double d = rd_f16_h(blk);
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 34;
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t qhv = rd_u16_h(qh + ib * 2);
                const double dl = d * static_cast<double>(2 * ((qhv >> 12) & 7u) + 1);
                const int delta_i = (qhv & 0x8000u) ? -1 : 1;
                int64_t isum = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = qs[ib * 4 + l] | (((qhv >> (3 * l)) & 7u) << 8);
                    const uint64_t g = iq1s_grid[idx];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
                        isum += static_cast<int64_t>(8 * gv + delta_i) * xqb[ib * 32 + l * 8 + j];
                    }
                }
                acc += (dl * 0.125) * static_cast<double>(xdb[ib]) * static_cast<double>(isum);
            }
        } else if (qt == kQtIQ1_M) {
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint32_t sc[4] = {rd_u16_h(blk + 48), rd_u16_h(blk + 50), rd_u16_h(blk + 52), rd_u16_h(blk + 54)};
            const uint16_t d16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0u) |
                                                       ((sc[2] >> 4) & 0xF00u) | (sc[3] & 0xF000u));
            const double d = static_cast<double>(f16_bits_to_f32(d16));
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t scw = sc[ib >> 1];
                for (int h = 0; h < 2; ++h) {
                    const uint32_t sh = (scw >> (6 * (ib & 1) + 3 * h)) & 7u;
                    const double dl = d * static_cast<double>(2 * sh + 1);
                    const uint32_t qhb = qh[ib * 2 + h];
                    int64_t isum = 0;
                    for (int l = 0; l < 2; ++l) {
                        const int gidx = h * 2 + l;
                        const uint32_t idx = qs[ib * 4 + gidx] | (((qhb >> (4 * l)) & 7u) << 8);
                        const int delta_i = ((qhb >> (4 * l + 3)) & 1u) ? -1 : 1;
                        const uint64_t g = iq1s_grid[idx];
                        for (int j = 0; j < 8; ++j) {
                            const int gv = static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFu));
                            isum += static_cast<int64_t>(8 * gv + delta_i) * xqb[ib * 32 + gidx * 8 + j];
                        }
                    }
                    acc += (dl * 0.125) * static_cast<double>(xdb[ib]) * static_cast<double>(isum);
                }
            }
        } else if (qt == kQtIQ2_XXS) {
            const double d = rd_f16_h(blk);
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t a0 = rd_u32_h(blk + 2 + ib * 8);
                const uint32_t a1 = rd_u32_h(blk + 2 + ib * 8 + 4);
                const double db = d * (0.5 + static_cast<double>(a1 >> 28)) * 0.25;
                int64_t isum = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g = iq2xxs_grid[(a0 >> (8 * l)) & 0xFFu];
                    const uint8_t sg = ksigns_iq2xs[(a1 >> (7 * l)) & 0x7Fu];
                    for (int j = 0; j < 8; ++j) {
                        const int gv = static_cast<int>((g >> (8 * j)) & 0xFFu);
                        isum += static_cast<int64_t>(((sg >> j) & 1u) ? -gv : gv) * xqb[ib * 32 + l * 8 + j];
                    }
                }
                acc += db * static_cast<double>(xdb[ib]) * static_cast<double>(isum);
            }
        } else if (qt == kQtIQ2_XS) {
            const double d = rd_f16_h(blk);
            const uint8_t* sc = blk + 66;
            for (int ib = 0; ib < 8; ++ib) {
                const double db0 = d * (0.5 + static_cast<double>(sc[ib] & 0xF)) * 0.25;
                const double db1 = d * (0.5 + static_cast<double>(sc[ib] >> 4)) * 0.25;
                int64_t s0 = 0, s1 = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t qv = rd_u16_h(blk + 2 + (ib * 4 + l) * 2);
                    const uint64_t g = iq2xs_grid[qv & 0x1FFu];
                    const uint8_t sg = ksigns_iq2xs[qv >> 9];
                    int64_t part = 0;
                    for (int j = 0; j < 8; ++j) {
                        const int gv = static_cast<int>((g >> (8 * j)) & 0xFFu);
                        part += static_cast<int64_t>(((sg >> j) & 1u) ? -gv : gv) * xqb[ib * 32 + l * 8 + j];
                    }
                    if (l < 2) s0 += part; else s1 += part;
                }
                acc += db0 * static_cast<double>(xdb[ib]) * static_cast<double>(s0) +
                       db1 * static_cast<double>(xdb[ib]) * static_cast<double>(s1);
            }
        } else if (qt == kQtIQ2_S) {
            const double d = rd_f16_h(blk);
            const uint8_t* qs = blk + 2;
            const uint8_t* signs = blk + 34;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            for (int ib = 0; ib < 8; ++ib) {
                const double db0 = d * (0.5 + static_cast<double>(sc[ib] & 0xF)) * 0.25;
                const double db1 = d * (0.5 + static_cast<double>(sc[ib] >> 4)) * 0.25;
                int64_t s0 = 0, s1 = 0;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = qs[ib * 4 + l] | (((qh[ib] >> (2 * l)) & 3u) << 8);
                    const uint64_t g = iq2s_grid[idx];
                    const uint8_t sg = signs[ib * 4 + l];
                    int64_t part = 0;
                    for (int j = 0; j < 8; ++j) {
                        const int gv = static_cast<int>((g >> (8 * j)) & 0xFFu);
                        part += static_cast<int64_t>(((sg >> j) & 1u) ? -gv : gv) * xqb[ib * 32 + l * 8 + j];
                    }
                    if (l < 2) s0 += part; else s1 += part;
                }
                acc += db0 * static_cast<double>(xdb[ib]) * static_cast<double>(s0) +
                       db1 * static_cast<double>(xdb[ib]) * static_cast<double>(s1);
            }
        } else if (qt == kQtQ4_K) {
            const double d = rd_f16_h(blk), dmin = rd_f16_h(blk + 2);
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qs = blk + 16;
            auto dec_k4 = [&](int idx, int& sc, int& mn) {
                if (idx < 4) { sc = sc12[idx] & 63; mn = sc12[idx + 4] & 63; }
                else { sc = (sc12[idx + 4] & 15) | ((sc12[idx - 4] >> 6) << 4); mn = (sc12[idx + 4] >> 4) | ((sc12[idx] >> 6) << 4); }
            };
            for (int c = 0; c < 4; ++c) {
                int sc0, mn0, sc1, mn1;
                dec_k4(c * 2, sc0, mn0);
                dec_k4(c * 2 + 1, sc1, mn1);
                int64_t i0 = 0, q0 = 0, i1 = 0, q1 = 0;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t q = qs[c * 32 + j];
                    i0 += static_cast<int64_t>(q & 15) * xqb[c * 64 + j];
                    q0 += xqb[c * 64 + j];
                    i1 += static_cast<int64_t>(q >> 4) * xqb[c * 64 + 32 + j];
                    q1 += xqb[c * 64 + 32 + j];
                }
                acc += (d * sc0 * i0 - dmin * mn0 * q0) * xdb[c * 2] +
                       (d * sc1 * i1 - dmin * mn1 * q1) * xdb[c * 2 + 1];
            }
        } else if (qt == kQtQ6_K) {
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            const double d = rd_f16_h(blk + 208);
            for (int h = 0; h < 2; ++h) {
                const uint8_t* qlp = ql + h * 64;
                const uint8_t* qhp = qh + h * 32;
                const int8_t* scp = sc + h * 8;
                const int8_t* xp = xqb + h * 128;
                const float* xdp = xdb + h * 4;
                for (int sb = 0; sb < 4; ++sb) {
                    int64_t s_lo = 0, s_hi = 0;
                    const int qh_sh = sb * 2;
                    const bool use_hi = (sb >= 2);
                    const int ql_off = (sb & 1) ? 32 : 0;
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t b0 = qlp[ql_off + j];
                        const int w0 = static_cast<int>((use_hi ? (b0 >> 4) : (b0 & 15)) | (((qhp[j] >> qh_sh) & 3) << 4)) - 32;
                        s_lo += static_cast<int64_t>(w0) * xp[sb * 32 + j];
                        const uint8_t b1 = qlp[ql_off + j + 16];
                        const int w1 = static_cast<int>((use_hi ? (b1 >> 4) : (b1 & 15)) | (((qhp[j + 16] >> qh_sh) & 3) << 4)) - 32;
                        s_hi += static_cast<int64_t>(w1) * xp[sb * 32 + j + 16];
                    }
                    acc += d * static_cast<double>(xdp[sb]) * static_cast<double>(scp[sb * 2] * s_lo + scp[sb * 2 + 1] * s_hi);
                }
            }
        }
    }
    return acc;
}

void fill_random_quant(int qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const QTypeInfo qi = qtype_info(qt);
    const int nblk = K / qi.block_elems;
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.25f, 0.25f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblk; ++b) {
            uint8_t* p = dst + (static_cast<size_t>(r) * nblk + b) * qi.block_bytes;
            for (int i = 0; i < qi.block_bytes; ++i) p[i] = static_cast<uint8_t>(bdist(rng));
            if (qt == kQtMXFP4) {
                p[0] = static_cast<uint8_t>(120 + (bdist(rng) & 15));  // well-behaved E8M0 exponent
            } else if (qt == kQtIQ1_M) {
                // Ensure d16 reconstructed from top nibbles of scales[0..3] is normal finite fp16 (~0.05..0.25)
                const uint16_t d16 = f32_to_f16_bits(fdist(rng));
                for (int s = 0; s < 4; ++s) {
                    uint16_t sw = static_cast<uint16_t>((rd_u16_h(p + 48 + s * 2) & 0x0FFFu) | (((d16 >> (4 * s)) & 0xFu) << 12));
                    std::memcpy(p + 48 + s * 2, &sw, 2);
                }
            } else if (qt == kQtQ6_K) {
                const uint16_t dh = f32_to_f16_bits(fdist(rng) * 0.1f);
                std::memcpy(p + 208, &dh, 2);
            } else if (qt == kQtQ4_K) {
                const uint16_t dh = f32_to_f16_bits(fdist(rng) * 0.1f);
                const uint16_t dm = f32_to_f16_bits(fdist(rng) * 0.05f);
                std::memcpy(p, &dh, 2);
                std::memcpy(p + 2, &dm, 2);
            } else {
                const uint16_t dh = f32_to_f16_bits(fdist(rng));
                std::memcpy(p, &dh, 2);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string metallib = (argc > 1) ? argv[1] : "";
    metal::MetalBackend mb;
    std::string err;
    if (!mb.init(metallib, err)) {
        std::fprintf(stderr, "MetalBackend::init failed: %s\n", err.c_str());
        return 1;
    }
    const auto tuning = mb.tuning();
    std::printf("[Metal] Device='%s' arch=%s UMA=%.1f GiB sgs=%d/%d vision_gpu=%d\n",
                mb.device_name().c_str(), tuning.name,
                static_cast<double>(mb.unified_memory_bytes()) / (1024.0 * 1024.0 * 1024.0),
                tuning.gemv_sgs_per_tg, tuning.q10_sgs_per_tg, (int)mb.vision_use_gpu());
    CHECK(mb.vision_use_gpu(VisionMode::Auto) == true, "UMA Mac must default Vision to GPU");
    CHECK(mb.vision_use_gpu(VisionMode::Cpu) == false, "--vision-mode cpu override failed");

    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    constexpr uint32_t D = 512, FF = 256, T = 4;
    metal::MetalBuffer bx, bxq, bxd, by, bhid, bdeq, bf16;
    CHECK(mb.alloc_shared(T * D * sizeof(float), bx, err), "alloc bx");
    CHECK(mb.alloc_shared(T * D, bxq, err), "alloc bxq");
    CHECK(mb.alloc_shared(T * (D / 32) * sizeof(float), bxd, err), "alloc bxd");
    CHECK(mb.alloc_shared(T * FF * sizeof(float), by, err), "alloc by");
    CHECK(mb.alloc_shared(T * FF * sizeof(float), bhid, err), "alloc bhid");
    CHECK(mb.alloc_shared(FF * D * sizeof(float), bdeq, err), "alloc bdeq");
    CHECK(mb.alloc_shared(FF * D * sizeof(uint16_t), bf16, err), "alloc bf16");

    auto* hx = static_cast<float*>(bx.host_ptr);
    for (uint32_t i = 0; i < T * D; ++i) hx[i] = fdist(rng);
    CHECK(mb.quant_q8_0(bx, bxq, bxd, T, D), "quant_q8_0 failed");
    const auto* hxq = static_cast<const int8_t*>(bxq.host_ptr);
    const auto* hxd = static_cast<const float*>(bxd.host_ptr);

    // 1. Test Q1_0 dequant (F32 & F16), GEMV, and fused SwiGLU Gate+Up
    {
        const size_t rb = qtype_row_bytes(kQtQ1_0, D);
        metal::MetalBuffer bw1, bw3;
        CHECK(mb.alloc_shared(FF * rb, bw1, err), "alloc bw1");
        CHECK(mb.alloc_shared(FF * rb, bw3, err), "alloc bw3");
        fill_random_quant(kQtQ1_0, static_cast<uint8_t*>(bw1.host_ptr), FF, D, rng);
        fill_random_quant(kQtQ1_0, static_cast<uint8_t*>(bw3.host_ptr), FF, D, rng);

        CHECK(mb.q10_dequant(bw1, bdeq, FF, D, false), "q10_dequant f32");
        CHECK(mb.q10_dequant(bw1, bf16, FF, D, true), "q10_dequant f16");
        double deq_err = 0.0, f16_err = 0.0;
        const auto* w1p = static_cast<const uint8_t*>(bw1.host_ptr);
        const auto* df32 = static_cast<const float*>(bdeq.host_ptr);
        const auto* df16 = static_cast<const uint16_t*>(bf16.host_ptr);
        for (uint32_t r = 0; r < FF; ++r) {
            for (uint32_t c = 0; c < D; ++c) {
                const uint8_t* blk = w1p + r * rb + (c / 128) * 18;
                const double d = rd_f16_h(blk);
                const double ref = ((blk[2 + ((c & 127) >> 3)] >> (c & 7)) & 1) ? d : -d;
                deq_err = std::max(deq_err, std::abs(static_cast<double>(df32[r * D + c]) - ref));
                f16_err = std::max(f16_err, std::abs(static_cast<double>(f16_bits_to_f32(df16[r * D + c])) - ref));
            }
        }
        CHECK(deq_err == 0.0, "Metal Q1_0 dequant f32 err=%g", deq_err);
        CHECK(f16_err == 0.0, "Metal Q1_0 dequant f16 err=%g", f16_err);

        const float lim = 10.0f;
        CHECK(mb.gemv_q8(kQtQ1_0, bw1, bxq, bxd, by, FF, D, T), "gemv Q1_0");
        CHECK(mb.moe_gate_up_q8(kQtQ1_0, bw1, bw3, bxq, bxd, bhid, FF, D, T, lim), "gate_up Q1_0");
        const auto* hy = static_cast<const float*>(by.host_ptr);
        const auto* hh = static_cast<const float*>(bhid.host_ptr);
        const auto* w3p = static_cast<const uint8_t*>(bw3.host_ptr);
        double gemv_err = 0.0, gu_err = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < FF; ++r) {
                const double g = ref_dot_q8(kQtQ1_0, w1p + r * rb, hxq + t * D, hxd + t * (D / 32), D);
                const double u = ref_dot_q8(kQtQ1_0, w3p + r * rb, hxq + t * D, hxd + t * (D / 32), D);
                gemv_err = std::max(gemv_err, std::abs(static_cast<double>(hy[t * FF + r]) - g));
                const double gg = std::min(g, static_cast<double>(lim));
                const double uu = std::max(-static_cast<double>(lim), std::min(static_cast<double>(lim), u));
                const double ref_h = (gg / (1.0 + std::exp(-gg))) * uu;
                gu_err = std::max(gu_err, std::abs(static_cast<double>(hh[t * FF + r]) - ref_h));
            }
        }
        CHECK(gemv_err < 1e-4, "Metal Q1_0 GEMV err=%g", gemv_err);
        CHECK(gu_err < 1e-4, "Metal Q1_0 GateUp err=%g", gu_err);
        std::printf("  [Metal Q1_0] deq=%.1e f16=%.1e gemv=%.3e gate_up=%.3e PASS\n", deq_err, f16_err, gemv_err, gu_err);
        mb.free_buffer(bw1);
        mb.free_buffer(bw3);
    }

    // 2. Test IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ4_NL, Q4_K, Q6_K, Q8_0, MXFP4 (DSpark-3)
    const int qtypes[] = {kQtMXFP4, kQtIQ1_S, kQtIQ1_M, kQtIQ2_XXS, kQtIQ2_XS, kQtIQ2_S, kQtIQ4_NL, kQtQ4_K, kQtQ6_K, kQtQ8_0};
    for (int qt : qtypes) {
        const size_t rb = qtype_row_bytes(qt, D);
        metal::MetalBuffer bw;
        CHECK(mb.alloc_shared(FF * rb, bw, err), "alloc bw qt=%d", qt);
        fill_random_quant(qt, static_cast<uint8_t*>(bw.host_ptr), FF, D, rng);
        CHECK(mb.gemv_q8(qt, bw, bxq, bxd, by, FF, D, T), "gemv qt=%d", qt);
        const auto* wp = static_cast<const uint8_t*>(bw.host_ptr);
        const auto* hy = static_cast<const float*>(by.host_ptr);
        double max_err = 0.0, max_rel = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t r = 0; r < FF; ++r) {
                const double ref = ref_dot_q8(qt, wp + r * rb, hxq + t * D, hxd + t * (D / 32), D);
                const double ae = std::abs(static_cast<double>(hy[t * FF + r]) - ref);
                max_err = std::max(max_err, ae);
                max_rel = std::max(max_rel, ae / (std::abs(ref) + 1.0));
            }
        }
        CHECK(max_rel < 5e-5, "Metal %s GEMV max_err=%g max_rel=%g", qtype_info(qt).name, max_err, max_rel);
        std::printf("  [Metal %-7s] GEMV max_err=%.3e max_rel=%.3e PASS\n", qtype_info(qt).name, max_err, max_rel);
        mb.free_buffer(bw);
    }

    // 3. Test all 4 Engram formats (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5)
    {
        constexpr uint32_t NR = 16, HD = 256, STRIDE = 512;
        metal::MetalBuffer brows, bsc, bout;
        CHECK(mb.alloc_shared(NR * STRIDE, brows, err), "alloc brows");
        CHECK(mb.alloc_shared(NR * (HD / 32), bsc, err), "alloc bsc");
        CHECK(mb.alloc_shared(NR * HD * sizeof(float), bout, err), "alloc bout");
        std::uniform_int_distribution<int> bdist(0, 255);

        // MXFP8 (official 1214 safetensors)
        {
            auto* rp = static_cast<uint8_t*>(brows.host_ptr);
            auto* sp = static_cast<uint8_t*>(bsc.host_ptr);
            for (uint32_t r = 0; r < NR; ++r) {
                for (uint32_t e = 0; e < HD; ++e) {
                    uint8_t c = static_cast<uint8_t>(bdist(rng));
                    if ((c & 0x7Fu) == 0x7Fu) c = 0x38u;  // avoid NaN in random payload
                    rp[r * STRIDE + e] = c;
                }
                for (uint32_t b = 0; b < HD / 32; ++b) sp[r * (HD / 32) + b] = static_cast<uint8_t>(115 + (bdist(rng) & 31));
            }
            CHECK(mb.engram_dequant(EngramFormat::MXFP8, brows, bsc, bout, NR, HD, STRIDE), "engram MXFP8");
            const auto* op = static_cast<const float*>(bout.host_ptr);
            double max_err = 0.0;
            for (uint32_t r = 0; r < NR; ++r)
                for (uint32_t e = 0; e < HD; ++e) {
                    const double ref = static_cast<double>(fp8_e4m3fn_to_f32(rp[r * STRIDE + e])) *
                                       static_cast<double>(e8m0_scale_to_f32(sp[r * (HD / 32) + (e >> 5)]));
                    max_err = std::max(max_err, std::abs(static_cast<double>(op[r * HD + e]) - ref));
                }
            CHECK(max_err < 1e-6, "Metal Engram MXFP8 err=%g", max_err);
            std::printf("  [Metal Engram MXFP8 ] max_err=%.3e PASS\n", max_err);
        }

        // IQ4_NL (Engram-IQ4_NL.gguf)
        {
            auto* rp = static_cast<uint8_t*>(brows.host_ptr);
            for (uint32_t r = 0; r < NR; ++r) fill_random_quant(kQtIQ4_NL, rp + r * STRIDE, 1, HD, rng);
            CHECK(mb.engram_dequant(EngramFormat::IQ4_NL, brows, bsc, bout, NR, HD, STRIDE), "engram IQ4_NL");
            const auto* op = static_cast<const float*>(bout.host_ptr);
            double max_err = 0.0;
            for (uint32_t r = 0; r < NR; ++r)
                for (uint32_t e = 0; e < HD; ++e) {
                    const uint8_t* blk = rp + r * STRIDE + (e / 32) * 18;
                    const int j = e & 31;
                    const uint8_t q = blk[2 + (j & 15)];
                    const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
                    const double ref = rd_f16_h(blk) * static_cast<double>(kvalues_iq4nl[nib]);
                    max_err = std::max(max_err, std::abs(static_cast<double>(op[r * HD + e]) - ref));
                }
            CHECK(max_err < 1e-6, "Metal Engram IQ4_NL err=%g", max_err);
            std::printf("  [Metal Engram IQ4_NL] max_err=%.3e PASS\n", max_err);
        }

        // Q8_0 (Engram-Q8_0.gguf)
        {
            auto* rp = static_cast<uint8_t*>(brows.host_ptr);
            for (uint32_t r = 0; r < NR; ++r) fill_random_quant(kQtQ8_0, rp + r * STRIDE, 1, HD, rng);
            CHECK(mb.engram_dequant(EngramFormat::Q8_0, brows, bsc, bout, NR, HD, STRIDE), "engram Q8_0");
            const auto* op = static_cast<const float*>(bout.host_ptr);
            double max_err = 0.0;
            for (uint32_t r = 0; r < NR; ++r)
                for (uint32_t e = 0; e < HD; ++e) {
                    const uint8_t* blk = rp + r * STRIDE + (e / 32) * 34;
                    const double ref = rd_f16_h(blk) * static_cast<double>(static_cast<int8_t>(blk[2 + (e & 31)]));
                    max_err = std::max(max_err, std::abs(static_cast<double>(op[r * HD + e]) - ref));
                }
            CHECK(max_err < 1e-6, "Metal Engram Q8_0 err=%g", max_err);
            std::printf("  [Metal Engram Q8_0  ] max_err=%.3e PASS\n", max_err);
        }

        // BF16 (safetensors)
        {
            auto* rp = static_cast<uint8_t*>(brows.host_ptr);
            for (uint32_t r = 0; r < NR; ++r) {
                auto* bp = reinterpret_cast<uint16_t*>(rp + r * STRIDE);
                for (uint32_t e = 0; e < HD; ++e) bp[e] = f32_to_bf16_bits(fdist(rng));
            }
            CHECK(mb.engram_dequant(EngramFormat::BF16, brows, bsc, bout, NR, HD, STRIDE), "engram BF16");
            const auto* op = static_cast<const float*>(bout.host_ptr);
            double max_err = 0.0;
            for (uint32_t r = 0; r < NR; ++r) {
                const auto* bp = reinterpret_cast<const uint16_t*>(rp + r * STRIDE);
                for (uint32_t e = 0; e < HD; ++e)
                    max_err = std::max(max_err, std::abs(static_cast<double>(op[r * HD + e]) - bf16_bits_to_f32(bp[e])));
            }
            CHECK(max_err == 0.0, "Metal Engram BF16 err=%g", max_err);
            std::printf("  [Metal Engram BF16  ] max_err=%.1e PASS\n", max_err);
        }

        mb.free_buffer(brows);
        mb.free_buffer(bsc);
        mb.free_buffer(bout);
    }

    // 4. Cleanroom Vision RMSNorm + BF16 GEMM check
    {
        constexpr uint32_t M = 16, K = 128, N = 64;
        metal::MetalBuffer bvx, bvw, bvn, bvb, bvc;
        CHECK(mb.alloc_shared(M * K * 4, bvx, err), "alloc bvx");
        CHECK(mb.alloc_shared(K * 2, bvw, err), "alloc bvw");
        CHECK(mb.alloc_shared(M * K * 2, bvn, err), "alloc bvn");
        CHECK(mb.alloc_shared(N * K * 2, bvb, err), "alloc bvb");
        CHECK(mb.alloc_shared(M * N * 4, bvc, err), "alloc bvc");
        auto* vx = static_cast<float*>(bvx.host_ptr);
        auto* vw = static_cast<uint16_t*>(bvw.host_ptr);
        auto* vb = static_cast<uint16_t*>(bvb.host_ptr);
        for (uint32_t i = 0; i < M * K; ++i) vx[i] = fdist(rng);
        for (uint32_t i = 0; i < K; ++i) vw[i] = f32_to_bf16_bits(0.5f + 0.5f * fdist(rng));
        for (uint32_t i = 0; i < N * K; ++i) vb[i] = f32_to_bf16_bits(fdist(rng) * 0.25f);
        CHECK(mb.vision_rmsnorm(bvx, bvw, bvn, M, K, 1e-6f), "vision_rmsnorm");
        CHECK(mb.vision_bf16_gemm(bvn, bvb, bvc, M, N, K), "vision_bf16_gemm");
        const auto* vn = static_cast<const uint16_t*>(bvn.host_ptr);
        const auto* vc = static_cast<const float*>(bvc.host_ptr);
        double gemm_err = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (uint32_t k = 0; k < K; ++k)
                    ref += static_cast<double>(bf16_bits_to_f32(vn[m * K + k])) * static_cast<double>(bf16_bits_to_f32(vb[n * K + k]));
                gemm_err = std::max(gemm_err, std::abs(static_cast<double>(vc[m * N + n]) - ref));
            }
        }
        CHECK(gemm_err < 1e-4, "Metal Vision BF16 GEMM err=%g", gemm_err);
        std::printf("  [Metal Vision Cleanroom] RMSNorm + BF16 GEMM max_err=%.3e PASS\n", gemm_err);
        mb.free_buffer(bvx); mb.free_buffer(bvw); mb.free_buffer(bvn); mb.free_buffer(bvb); mb.free_buffer(bvc);
    }

    // 5. Real DeepSeek-V4.1-Flash MoE Dimension Bandwidth Microbenchmark (D=5120, FF=2048, Q1_0 & MXFP4)
    {
        constexpr uint32_t BD = 5120, BFF = 2048;
        metal::MetalBuffer bqx, bqxq, bqxd, bqout;
        mb.alloc_shared(BD * 4, bqx, err);
        mb.alloc_shared(BD, bqxq, err);
        mb.alloc_shared((BD / 32) * 4, bqxd, err);
        mb.alloc_shared(BFF * 4, bqout, err);
        auto* p = static_cast<float*>(bqx.host_ptr);
        for (uint32_t i = 0; i < BD; ++i) p[i] = fdist(rng);
        mb.quant_q8_0(bqx, bqxq, bqxd, 1, BD);

        for (int bqt : {kQtQ1_0, kQtMXFP4, kQtIQ1_S, kQtIQ2_XXS}) {
            const size_t rb = qtype_row_bytes(bqt, BD);
            const size_t mat_bytes = static_cast<size_t>(BFF) * rb;
            metal::MetalBuffer bw1, bw3;
            mb.alloc_shared(mat_bytes, bw1, err);
            mb.alloc_shared(mat_bytes, bw3, err);
            fill_random_quant(bqt, static_cast<uint8_t*>(bw1.host_ptr), BFF, BD, rng);
            fill_random_quant(bqt, static_cast<uint8_t*>(bw3.host_ptr), BFF, BD, rng);
            // Warmup + 10 timed runs
            double ms = 0.0, best_ms = 1e9;
            mb.moe_gate_up_q8(bqt, bw1, bw3, bqxq, bqxd, bqout, BFF, BD, 1, 10.0f, &ms);
            for (int it = 0; it < 10; ++it) {
                mb.moe_gate_up_q8(bqt, bw1, bw3, bqxq, bqxd, bqout, BFF, BD, 1, 10.0f, &ms);
                best_ms = std::min(best_ms, ms);
            }
            const double gb_s = (static_cast<double>(mat_bytes * 2) / 1e9) / (best_ms / 1e3);
            std::printf("  [Metal Bench %-7s Gate+Up 2x2048x5120] best=%.3f ms (%.1f GB/s)\n",
                        qtype_info(bqt).name, best_ms, gb_s);
            mb.free_buffer(bw1);
            mb.free_buffer(bw3);
        }
        mb.free_buffer(bqx); mb.free_buffer(bqxq); mb.free_buffer(bqxd); mb.free_buffer(bqout);
    }

    // 6. Optional live direct-GGUF inspection of ~/models/ds41-1214/ if present
    if (const char* home = std::getenv("HOME")) {
        const std::filesystem::path mdir = std::filesystem::path(home) / "models" / "ds41-1214";
        if (std::filesystem::exists(mdir)) {
            for (const auto& de : std::filesystem::directory_iterator(mdir)) {
                if (de.is_regular_file() && de.path().extension() == ".gguf") {
                    GgufSummary gs;
                    std::string gerr;
                    if (inspect_gguf_file(de.path().string(), gs, gerr)) {
                        std::printf("  [Metal Direct-GGUF] %s: arch=%s tensors=%zu\n",
                                    de.path().filename().string().c_str(), gs.architecture.c_str(), gs.tensors.size());
                    }
                }
            }
        }
    }

    mb.free_buffer(bx); mb.free_buffer(bxq); mb.free_buffer(bxd); mb.free_buffer(by);
    mb.free_buffer(bhid); mb.free_buffer(bdeq); mb.free_buffer(bf16);
    mb.shutdown();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ds4_metal_test CHECKS PASSED!\n");
    return 0;
}
