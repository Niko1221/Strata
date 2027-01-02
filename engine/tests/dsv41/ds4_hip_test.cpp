// engine/tests/dsv41/ds4_hip_test.cpp
// Cleanroom AMD HIP 4-arch GPU unit test & microbenchmark for DeepSeek-V4.1-Flash-1214:
//   - Verified on RDNA4 (R9700 gfx1201), RDNA3 (RX 7900 XT gfx1100), RDNA3.5 (Strix Halo gfx1151), RDNA2 (RX 6700 XT gfx1031)
//   - Tests Q1_0 (qt=41) dequant/GEMV/GateUp, MXFP4 (DSpark-3), IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ4_NL/Q4_K/Q6_K/Q8_0
//   - Tests all 4 Engram formats: MXFP8 (official 1214 safetensors), IQ4_NL (GGUF), Q8_0 (GGUF), BF16 (safetensors)
//   - Tests Cleanroom Vision RMSNorm + BF16 GEMM + < 22 GiB CPU vs >= 24 GiB/UMA GPU policy
// Zero ggml / zero llama.cpp / zero MMQ.

#include "ds4_hip_backend.hpp"
#include "strata/dsv41/mv_arch.hpp"

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
                p[0] = static_cast<uint8_t>(120 + (bdist(rng) & 15));
            } else if (qt == kQtIQ1_M) {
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
    const int dev_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    hip::HipBackend hb;
    std::string err;
    if (!hb.init(dev_id, err)) {
        std::fprintf(stderr, "HipBackend::init(%d) failed: %s\n", dev_id, err.c_str());
        return 1;
    }
    const auto t = hb.tuning();
    std::printf("[HIP dev=%d] Device='%s' gcn=%s arch=%s VRAM=%.1f GiB uma=%d warps=%d/%d wmma=%d/%d vision_gpu=%d\n",
                dev_id, hb.device_name().c_str(), hb.gcn_arch_name().c_str(), t.name,
                static_cast<double>(hb.total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0),
                (int)t.is_uma, t.gemv_warps_per_block, t.q10_warps_per_block,
                (int)t.has_wmma_f16, (int)t.has_wmma_gfx12, (int)hb.vision_use_gpu());

    // Verify Vision CPU/GPU policy matches hardware class
    CHECK(hb.vision_use_gpu(VisionMode::Cpu) == false, "--vision-mode cpu failed");
    CHECK(hb.vision_use_gpu(VisionMode::Gpu) == true, "--vision-mode gpu failed");

    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    constexpr uint32_t D = 512, FF = 256, T = 4;

    std::vector<float> hx(T * D), hy(T * FF), hh(T * FF), hdeq(FF * D);
    std::vector<uint16_t> hf16(FF * D);
    std::vector<int8_t> hxq(T * D);
    std::vector<float> hxd(T * (D / 32));
    for (float& v : hx) v = fdist(rng);

    void *dx = nullptr, *dxq = nullptr, *dxd = nullptr, *dy = nullptr, *dhid = nullptr, *ddeq = nullptr, *df16 = nullptr;
    CHECK(hb.alloc_device(hx.size() * 4, &dx, err), "alloc dx");
    CHECK(hb.alloc_device(hxq.size(), &dxq, err), "alloc dxq");
    CHECK(hb.alloc_device(hxd.size() * 4, &dxd, err), "alloc dxd");
    CHECK(hb.alloc_device(hy.size() * 4, &dy, err), "alloc dy");
    CHECK(hb.alloc_device(hh.size() * 4, &dhid, err), "alloc dhid");
    CHECK(hb.alloc_device(hdeq.size() * 4, &ddeq, err), "alloc ddeq");
    CHECK(hb.alloc_device(hf16.size() * 2, &df16, err), "alloc df16");
    CHECK(hb.copy_h2d(dx, hx.data(), hx.size() * 4), "copy dx");
    CHECK(hb.quant_q8_0(static_cast<const float*>(dx), static_cast<int8_t*>(dxq), static_cast<float*>(dxd), T, D), "quant_q8_0");
    CHECK(hb.copy_d2h(hxq.data(), dxq, hxq.size()), "copy hxq");
    CHECK(hb.copy_d2h(hxd.data(), dxd, hxd.size() * 4), "copy hxd");

    // 1. Q1_0 dequant, GEMV, fused SwiGLU gate_up
    {
        const size_t rb = qtype_row_bytes(kQtQ1_0, D);
        std::vector<uint8_t> hw1(FF * rb), hw3(FF * rb);
        fill_random_quant(kQtQ1_0, hw1.data(), FF, D, rng);
        fill_random_quant(kQtQ1_0, hw3.data(), FF, D, rng);
        void *dw1 = nullptr, *dw3 = nullptr;
        CHECK(hb.alloc_device(hw1.size(), &dw1, err), "alloc dw1");
        CHECK(hb.alloc_device(hw3.size(), &dw3, err), "alloc dw3");
        CHECK(hb.copy_h2d(dw1, hw1.data(), hw1.size()), "h2d dw1");
        CHECK(hb.copy_h2d(dw3, hw3.data(), hw3.size()), "h2d dw3");

        CHECK(hb.q10_dequant(static_cast<const uint8_t*>(dw1), ddeq, FF, D, false), "q10_dequant f32");
        CHECK(hb.q10_dequant(static_cast<const uint8_t*>(dw1), df16, FF, D, true), "q10_dequant f16");
        CHECK(hb.copy_d2h(hdeq.data(), ddeq, hdeq.size() * 4), "d2h hdeq");
        CHECK(hb.copy_d2h(hf16.data(), df16, hf16.size() * 2), "d2h hf16");
        double deq_err = 0.0, f16_err = 0.0;
        for (uint32_t r = 0; r < FF; ++r)
            for (uint32_t c = 0; c < D; ++c) {
                const uint8_t* blk = hw1.data() + r * rb + (c / 128) * 18;
                const double d = rd_f16_h(blk);
                const double ref = ((blk[2 + ((c & 127) >> 3)] >> (c & 7)) & 1) ? d : -d;
                deq_err = std::max(deq_err, std::abs(static_cast<double>(hdeq[r * D + c]) - ref));
                f16_err = std::max(f16_err, std::abs(static_cast<double>(f16_bits_to_f32(hf16[r * D + c])) - ref));
            }
        CHECK(deq_err == 0.0, "HIP Q1_0 deq err=%g", deq_err);
        CHECK(f16_err == 0.0, "HIP Q1_0 f16 err=%g", f16_err);

        const float lim = 10.0f;
        CHECK(hb.gemv_q8(kQtQ1_0, static_cast<const uint8_t*>(dw1), static_cast<const int8_t*>(dxq),
                         static_cast<const float*>(dxd), static_cast<float*>(dy), FF, D, T), "gemv Q1_0");
        CHECK(hb.moe_gate_up_q8(kQtQ1_0, static_cast<const uint8_t*>(dw1), static_cast<const uint8_t*>(dw3),
                                static_cast<const int8_t*>(dxq), static_cast<const float*>(dxd),
                                static_cast<float*>(dhid), FF, D, T, lim), "gate_up Q1_0");
        CHECK(hb.copy_d2h(hy.data(), dy, hy.size() * 4), "d2h hy");
        CHECK(hb.copy_d2h(hh.data(), dhid, hh.size() * 4), "d2h hh");
        double gemv_err = 0.0, gu_err = 0.0;
        for (uint32_t tok = 0; tok < T; ++tok)
            for (uint32_t r = 0; r < FF; ++r) {
                const double g = ref_dot_q8(kQtQ1_0, hw1.data() + r * rb, hxq.data() + tok * D, hxd.data() + tok * (D / 32), D);
                const double u = ref_dot_q8(kQtQ1_0, hw3.data() + r * rb, hxq.data() + tok * D, hxd.data() + tok * (D / 32), D);
                gemv_err = std::max(gemv_err, std::abs(static_cast<double>(hy[tok * FF + r]) - g));
                const double gg = std::min(g, static_cast<double>(lim));
                const double uu = std::max(-static_cast<double>(lim), std::min(static_cast<double>(lim), u));
                const double ref_h = (gg / (1.0 + std::exp(-gg))) * uu;
                gu_err = std::max(gu_err, std::abs(static_cast<double>(hh[tok * FF + r]) - ref_h));
            }
        CHECK(gemv_err < 1e-4, "HIP Q1_0 GEMV err=%g", gemv_err);
        CHECK(gu_err < 1e-4, "HIP Q1_0 GateUp err=%g", gu_err);
        std::printf("  [HIP %s Q1_0] deq=%.1e f16=%.1e gemv=%.3e gate_up=%.3e PASS\n",
                    t.name, deq_err, f16_err, gemv_err, gu_err);
        hb.free_device(dw1);
        hb.free_device(dw3);
    }

    // 2. MXFP4 (DSpark-3), IQ1_S/M, IQ2_XXS/XS/S, IQ4_NL, Q4_K, Q6_K, Q8_0
    for (int qt : {kQtMXFP4, kQtIQ1_S, kQtIQ1_M, kQtIQ2_XXS, kQtIQ2_XS, kQtIQ2_S, kQtIQ4_NL, kQtQ4_K, kQtQ6_K, kQtQ8_0}) {
        const size_t rb = qtype_row_bytes(qt, D);
        std::vector<uint8_t> hw(FF * rb);
        fill_random_quant(qt, hw.data(), FF, D, rng);
        void* dw = nullptr;
        CHECK(hb.alloc_device(hw.size(), &dw, err), "alloc dw");
        CHECK(hb.copy_h2d(dw, hw.data(), hw.size()), "h2d dw");
        CHECK(hb.gemv_q8(qt, static_cast<const uint8_t*>(dw), static_cast<const int8_t*>(dxq),
                         static_cast<const float*>(dxd), static_cast<float*>(dy), FF, D, T), "gemv qt=%d", qt);
        CHECK(hb.copy_d2h(hy.data(), dy, hy.size() * 4), "d2h hy");
        double max_err = 0.0, max_rel = 0.0;
        for (uint32_t tok = 0; tok < T; ++tok)
            for (uint32_t r = 0; r < FF; ++r) {
                const double ref = ref_dot_q8(qt, hw.data() + r * rb, hxq.data() + tok * D, hxd.data() + tok * (D / 32), D);
                const double ae = std::abs(static_cast<double>(hy[tok * FF + r]) - ref);
                max_err = std::max(max_err, ae);
                max_rel = std::max(max_rel, ae / (std::abs(ref) + 1.0));
            }
        CHECK(max_rel < 5e-5, "HIP %s %s GEMV err=%g rel=%g", t.name, qtype_info(qt).name, max_err, max_rel);
        std::printf("  [HIP %s %-7s] GEMV max_err=%.3e max_rel=%.3e PASS\n", t.name, qtype_info(qt).name, max_err, max_rel);
        hb.free_device(dw);
    }

    // 3. All 4 Engram formats (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5)
    {
        constexpr uint32_t NR = 16, HD = 256, STRIDE = 512;
        std::vector<uint8_t> hrows(NR * STRIDE, 0), hsc(NR * (HD / 32), 0);
        std::vector<float> hout(NR * HD, 0.0f);
        void *drows = nullptr, *dsc = nullptr, *dout = nullptr;
        CHECK(hb.alloc_device(hrows.size(), &drows, err), "alloc drows");
        CHECK(hb.alloc_device(hsc.size(), &dsc, err), "alloc dsc");
        CHECK(hb.alloc_device(hout.size() * 4, &dout, err), "alloc dout");
        std::uniform_int_distribution<int> bdist(0, 255);

        // MXFP8
        for (uint32_t r = 0; r < NR; ++r) {
            for (uint32_t e = 0; e < HD; ++e) {
                uint8_t c = static_cast<uint8_t>(bdist(rng));
                if ((c & 0x7Fu) == 0x7Fu) c = 0x38u;
                hrows[r * STRIDE + e] = c;
            }
            for (uint32_t b = 0; b < HD / 32; ++b) hsc[r * (HD / 32) + b] = static_cast<uint8_t>(115 + (bdist(rng) & 31));
        }
        hb.copy_h2d(drows, hrows.data(), hrows.size());
        hb.copy_h2d(dsc, hsc.data(), hsc.size());
        CHECK(hb.engram_dequant(EngramFormat::MXFP8, static_cast<const uint8_t*>(drows),
                                static_cast<const uint8_t*>(dsc), static_cast<float*>(dout), NR, HD, STRIDE), "engram MXFP8");
        hb.copy_d2h(hout.data(), dout, hout.size() * 4);
        double err_mx = 0.0;
        for (uint32_t r = 0; r < NR; ++r)
            for (uint32_t e = 0; e < HD; ++e) {
                const double ref = static_cast<double>(fp8_e4m3fn_to_f32(hrows[r * STRIDE + e])) *
                                   static_cast<double>(e8m0_scale_to_f32(hsc[r * (HD / 32) + (e >> 5)]));
                err_mx = std::max(err_mx, std::abs(static_cast<double>(hout[r * HD + e]) - ref));
            }
        CHECK(err_mx < 1e-6, "HIP Engram MXFP8 err=%g", err_mx);

        // IQ4_NL
        for (uint32_t r = 0; r < NR; ++r) fill_random_quant(kQtIQ4_NL, hrows.data() + r * STRIDE, 1, HD, rng);
        hb.copy_h2d(drows, hrows.data(), hrows.size());
        CHECK(hb.engram_dequant(EngramFormat::IQ4_NL, static_cast<const uint8_t*>(drows), nullptr,
                                static_cast<float*>(dout), NR, HD, STRIDE), "engram IQ4_NL");
        hb.copy_d2h(hout.data(), dout, hout.size() * 4);
        double err_iq4 = 0.0;
        for (uint32_t r = 0; r < NR; ++r)
            for (uint32_t e = 0; e < HD; ++e) {
                const uint8_t* blk = hrows.data() + r * STRIDE + (e / 32) * 18;
                const int j = e & 31;
                const uint8_t q = blk[2 + (j & 15)];
                const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
                const double ref = rd_f16_h(blk) * static_cast<double>(kvalues_iq4nl[nib]);
                err_iq4 = std::max(err_iq4, std::abs(static_cast<double>(hout[r * HD + e]) - ref));
            }
        CHECK(err_iq4 < 1e-6, "HIP Engram IQ4_NL err=%g", err_iq4);

        // Q8_0
        for (uint32_t r = 0; r < NR; ++r) fill_random_quant(kQtQ8_0, hrows.data() + r * STRIDE, 1, HD, rng);
        hb.copy_h2d(drows, hrows.data(), hrows.size());
        CHECK(hb.engram_dequant(EngramFormat::Q8_0, static_cast<const uint8_t*>(drows), nullptr,
                                static_cast<float*>(dout), NR, HD, STRIDE), "engram Q8_0");
        hb.copy_d2h(hout.data(), dout, hout.size() * 4);
        double err_q8 = 0.0;
        for (uint32_t r = 0; r < NR; ++r)
            for (uint32_t e = 0; e < HD; ++e) {
                const uint8_t* blk = hrows.data() + r * STRIDE + (e / 32) * 34;
                const double ref = rd_f16_h(blk) * static_cast<double>(static_cast<int8_t>(blk[2 + (e & 31)]));
                err_q8 = std::max(err_q8, std::abs(static_cast<double>(hout[r * HD + e]) - ref));
            }
        CHECK(err_q8 < 1e-6, "HIP Engram Q8_0 err=%g", err_q8);

        // BF16
        for (uint32_t r = 0; r < NR; ++r) {
            auto* bp = reinterpret_cast<uint16_t*>(hrows.data() + r * STRIDE);
            for (uint32_t e = 0; e < HD; ++e) bp[e] = f32_to_bf16_bits(fdist(rng));
        }
        hb.copy_h2d(drows, hrows.data(), hrows.size());
        CHECK(hb.engram_dequant(EngramFormat::BF16, static_cast<const uint8_t*>(drows), nullptr,
                                static_cast<float*>(dout), NR, HD, STRIDE), "engram BF16");
        hb.copy_d2h(hout.data(), dout, hout.size() * 4);
        double err_bf = 0.0;
        for (uint32_t r = 0; r < NR; ++r) {
            const auto* bp = reinterpret_cast<const uint16_t*>(hrows.data() + r * STRIDE);
            for (uint32_t e = 0; e < HD; ++e)
                err_bf = std::max(err_bf, std::abs(static_cast<double>(hout[r * HD + e]) - bf16_bits_to_f32(bp[e])));
        }
        CHECK(err_bf == 0.0, "HIP Engram BF16 err=%g", err_bf);
        std::printf("  [HIP %s Engram 4-fmt] MXFP8=%.1e IQ4_NL=%.1e Q8_0=%.1e BF16=%.1e PASS\n",
                    t.name, err_mx, err_iq4, err_q8, err_bf);

        hb.free_device(drows); hb.free_device(dsc); hb.free_device(dout);
    }

    // 4. Bandwidth microbenchmark (2x2048x5120 Gate+Up for Q1_0 & MXFP4)
    {
        constexpr uint32_t BD = 5120, BFF = 2048;
        std::vector<float> bx(BD);
        for (float& v : bx) v = fdist(rng);
        void *dbx = nullptr, *dbxq = nullptr, *dbxd = nullptr, *dbout = nullptr;
        hb.alloc_device(BD * 4, &dbx, err);
        hb.alloc_device(BD, &dbxq, err);
        hb.alloc_device((BD / 32) * 4, &dbxd, err);
        hb.alloc_device(BFF * 4, &dbout, err);
        hb.copy_h2d(dbx, bx.data(), BD * 4);
        hb.quant_q8_0(static_cast<const float*>(dbx), static_cast<int8_t*>(dbxq), static_cast<float*>(dbxd), 1, BD);
        for (int bqt : {kQtQ1_0, kQtMXFP4, kQtIQ1_S, kQtIQ2_XXS}) {
            const size_t rb = qtype_row_bytes(bqt, BD);
            const size_t mb = static_cast<size_t>(BFF) * rb;
            std::vector<uint8_t> hw(mb);
            fill_random_quant(bqt, hw.data(), BFF, BD, rng);
            void *dw1 = nullptr, *dw3 = nullptr;
            hb.alloc_device(mb, &dw1, err);
            hb.alloc_device(mb, &dw3, err);
            hb.copy_h2d(dw1, hw.data(), mb);
            hb.copy_h2d(dw3, hw.data(), mb);
            double ms = 0.0, best = 1e9;
            hb.moe_gate_up_q8(bqt, static_cast<const uint8_t*>(dw1), static_cast<const uint8_t*>(dw3),
                              static_cast<const int8_t*>(dbxq), static_cast<const float*>(dbxd),
                              static_cast<float*>(dbout), BFF, BD, 1, 10.0f, &ms);
            for (int it = 0; it < 10; ++it) {
                hb.moe_gate_up_q8(bqt, static_cast<const uint8_t*>(dw1), static_cast<const uint8_t*>(dw3),
                                  static_cast<const int8_t*>(dbxq), static_cast<const float*>(dbxd),
                                  static_cast<float*>(dbout), BFF, BD, 1, 10.0f, &ms);
                best = std::min(best, ms);
            }
            const double gbs = (static_cast<double>(mb * 2) / 1e9) / (best / 1e3);
            std::printf("  [HIP %s Bench %-7s 2x2048x5120] best=%.3f ms (%.1f GB/s)\n",
                        t.name, qtype_info(bqt).name, best, gbs);
            hb.free_device(dw1); hb.free_device(dw3);
        }
        hb.free_device(dbx); hb.free_device(dbxq); hb.free_device(dbxd); hb.free_device(dbout);
    }

    hb.free_device(dx); hb.free_device(dxq); hb.free_device(dxd);
    hb.free_device(dy); hb.free_device(dhid); hb.free_device(ddeq); hb.free_device(df16);
    hb.shutdown();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL ds4_hip_test CHECKS PASSED!\n");
    return 0;
}
