// engine/src/glimmer/metal/tests/glimmer_metal_tests.mm
// Cleanroom Apple Silicon Metal GPU unit test suite for strata-glimmer:
// 1. Verifies ALL 25 GGUF quant decoders (decode_8_qt) bit-for-bit vs glimmer_host_dequant.hpp
// 2. Verifies k_gemv_quant (T=1, T=4), k_mm_quant_64x16 (T=8, T=16), k_mm_quant_64x32 (T=32) vs FP64 reference
// 3. Verifies mixed-type fused k_gemv_swiglu_pair (GSQ-RCO mixed pairs)
//    and the T=1 field-denormal kernels (k_gemv_fd, k_gemv_swiglu_fd) vs FP64 reference, including lossless repacking
// 4. Verifies k_dflash_selector_chain15 vs cpu_dflash_selector_chain15 bit-for-bit
// 5. Verifies the CPU sampler's vocabulary scans against their plain definitions

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "glimmer_cpu_selector.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_metal_ctx.h"
#include "glimmer_metal_sampling.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace strata::glimmer;
using namespace strata::glimmer::metal;

namespace {

struct MatArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
    float scale;
    uint32_t pad;
};

struct SwigluMatArgs {
    uint32_t n_in, n_out, n_tok, rb_gate, rb_up, x_stride, y_stride;
    float scale_gate, scale_up;
    uint32_t pad;
};

struct SelectorArgs {
    uint32_t rank, vocab, n_steps;
    int32_t anchor_id;
};

struct F32ToF16Args {
    uint32_t n_in, n_tok, n_tok_pad, x_stride;
};

struct DeqF16Args {
    uint32_t n_in, n_rows, row_offset, row_bytes;
    float scale;
    uint32_t pad;
};

struct TileRepackArgs {
    uint32_t n_in, n_out, src_row_bytes;
    float scale;
};

struct SplitKReduceArgs {
    uint32_t total, n_splits, n_out, y_stride;
};

inline uint32_t repack_rp_row_bytes(int dst_qt, int n_in) noexcept {
    if (n_in <= 0 || (n_in & 255) != 0) return 0u;
    const uint32_t nsb = static_cast<uint32_t>(n_in >> 8);
    switch (dst_qt) {
    case 50: return nsb * 80u;
    case 51: return nsb * 108u;
    case 52: return nsb * 136u;
    case 53: return nsb * 136u;
    default: return 0u;
    }
}

inline const char* repack_qt_name(int qt) noexcept {
    switch (qt) {
    case 50: return "RP_Q2";
    case 51: return "RP_Q3";
    case 52: return "RP_Q4_3S";
    case 53: return "RP_Q4_3X";
    case 54: return "TILE_Q8_16";
    default: return qtype_name(qt);
    }
}

struct AttnArgs {
    int32_t pos0;
    uint32_t T, n_head, n_kv, head_dim;
    int32_t sw_win, kv_cap;
    uint32_t causal;
    float scale;
    uint32_t kv_is_q8, n_splits, pad;
};

inline size_t tg_iq_bytes(int qt) noexcept {
    switch (qt) {
    case 16: return 2176u;
    case 17: return 4224u;
    case 18: return 1152u;
    case 21: return 2048u;
    default: return 16u;
    }
}

// Generate valid non-NaN packed quant bytes for any of the 25 supported GGUF qtypes.
void fill_valid_quant_bytes(int qt, uint8_t* dst, size_t n_rows, int n_in, std::mt19937& rng) {
    const size_t rb = qtype_row_bytes(qt, n_in);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    // Helper: write a clean finite FP16 scale at ptr
    auto put_fp16 = [&](uint8_t* p, float val) {
        __fp16 h = static_cast<__fp16>(val);
        std::memcpy(p, &h, 2);
    };

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        if (qt == 0) {
            float* fp = reinterpret_cast<float*>(row);
            for (int i = 0; i < n_in; ++i) fp[i] = fdist(rng);
        } else if (qt == 1) {
            for (int i = 0; i < n_in; ++i) put_fp16(row + i * 2, fdist(rng));
        } else if (qt == 30) {
            uint16_t* bp = reinterpret_cast<uint16_t*>(row);
            for (int i = 0; i < n_in; ++i) bp[i] = f32_to_bf16_rne(fdist(rng));
        } else {
            for (size_t i = 0; i < rb; ++i) row[i] = static_cast<uint8_t>(byte_dist(rng));
            // Sanitize fp16 / e8m0 / ue4m3 scale fields so no NaN/Inf scales are injected
            int blck = 0, bpb = 0;
            qtype_block_geometry(qt, blck, bpb);
            const int nb = n_in / blck;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = row + static_cast<size_t>(b) * bpb;
                const float sc = 0.05f + 0.01f * static_cast<float>((b + static_cast<int>(r)) % 7);
                const float mn = 0.02f;
                switch (qt) {
                case 2: case 6: case 8: case 16: case 17: case 18: case 19:
                case 20: case 21: case 22: case 23: case 42:
                    put_fp16(blk, sc); break;
                case 3: case 7: case 12: case 13:
                    put_fp16(blk, sc); put_fp16(blk + 2, mn); break;
                case 10:
                    put_fp16(blk + 80, sc); put_fp16(blk + 82, mn); break;
                case 11:
                    put_fp16(blk + 108, sc); break;
                case 14:
                    put_fp16(blk + 208, sc); break;
                case 29: {
                    // IQ1_M packs fp16 d into top 4 bits of s0, s1, s2, s3 at blk+48..55
                    uint16_t db = 0;
                    __fp16 h = static_cast<__fp16>(sc);
                    std::memcpy(&db, &h, 2);
                    uint16_t s[4];
                    std::memcpy(s, blk + 48, 8);
                    s[0] = (s[0] & 0x0FFFu) | ((db & 0x000Fu) << 12);
                    s[1] = (s[1] & 0x0FFFu) | ((db & 0x00F0u) << 8);
                    s[2] = (s[2] & 0x0FFFu) | ((db & 0x0F00u) << 4);
                    s[3] = (s[3] & 0x0FFFu) | (db & 0xF000u);
                    std::memcpy(blk + 48, s, 8);
                    break;
                }
                case 39:
                    blk[0] = 126; break;
                case 40:
                    for (int k = 0; k < 4; ++k) blk[k] = static_cast<uint8_t>(0x30 + (k * 3));
                    break;
                default: break;
                }
            }
        }
    }
}

bool test_all_25_quants(MetalCtx& ctx) {
    static const int kAllQtypes[] = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14,
        16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42
    };
    constexpr int kNIn = 512;
    constexpr int kNOut = 72; // non-multiple of 64 to exercise boundary clipping!
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    std::vector<float> h_x(32 * kNIn);
    for (float& v : h_x) v = xdist(rng);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_x16 = ctx.alloc_shared(64 * kNIn * sizeof(uint16_t), true);
    MetalBuf d_w16 = ctx.alloc_shared(kNOut * kNIn * sizeof(uint16_t), true);
    MetalBuf d_y = ctx.alloc_shared(32 * kNOut * sizeof(float), true);
    MetalBuf d_deq = ctx.alloc_shared(kNIn * sizeof(float), true);

    bool all_ok = true;
    for (int qt : kAllQtypes) {
        const size_t rb = qtype_row_bytes(qt, kNIn);
        std::vector<uint8_t> h_w(kNOut * rb);
        fill_valid_quant_bytes(qt, h_w.data(), kNOut, kNIn, rng);
        MetalBuf d_w = ctx.upload_shared(h_w.data(), h_w.size());

        // 1. Dequant row 0 bit-exact check
        std::vector<float> ref_w0(kNIn);
        dequant_row(qt, h_w.data(), ref_w0.data(), kNIn);

        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_test_dequant_row", qt));
            uint32_t ne = kNIn;
            float sc = 1.0f;
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_deq) offset:0 atIndex:1];
            [enc setBytes:&ne length:sizeof(ne) atIndex:2];
            [enc setBytes:&sc length:sizeof(sc) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kNIn / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        ctx.commit_and_wait();

        const float* gpu_w0 = static_cast<const float*>(d_deq.cpu_ptr);
        float max_deq_err = 0.0f;
        for (int i = 0; i < kNIn; ++i) {
            max_deq_err = std::max(max_deq_err, std::fabs(gpu_w0[i] - ref_w0[i]));
        }

        // Compute FP64 reference matmul + Cauchy-Schwarz L2 norms for exact FP32/FP16 tolerance
        std::vector<float> full_w(kNOut * kNIn);
        std::vector<double> w_norm(kNOut, 0.0);
        for (int r = 0; r < kNOut; ++r) {
            dequant_row(qt, h_w.data() + r * rb, full_w.data() + r * kNIn, kNIn);
            double s = 0.0;
            for (int k = 0; k < kNIn; ++k) s += static_cast<double>(full_w[r * kNIn + k]) * full_w[r * kNIn + k];
            w_norm[r] = std::sqrt(s);
        }
        std::vector<double> x_norm(32, 0.0);
        for (int t = 0; t < 32; ++t) {
            double s = 0.0;
            for (int k = 0; k < kNIn; ++k) s += static_cast<double>(h_x[t * kNIn + k]) * h_x[t * kNIn + k];
            x_norm[t] = std::sqrt(s);
        }
        auto ref_mm = [&](int T) {
            std::vector<float> out(T * kNOut, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < kNOut; ++r) {
                    double acc = 0.0;
                    for (int k = 0; k < kNIn; ++k) {
                        acc += static_cast<double>(full_w[r * kNIn + k]) * static_cast<double>(h_x[t * kNIn + k]);
                    }
                    out[t * kNOut + r] = static_cast<float>(acc);
                }
            }
            return out;
        };

        auto eval_err = [&](int T) -> float {
            auto ref = ref_mm(T);
            const float* gy = static_cast<const float*>(d_y.cpu_ptr);
            float max_rel = 0.0f;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < kNOut; ++r) {
                    const int i = t * kNOut + r;
                    if (!std::isfinite(gy[i])) return 1e9f;
                    const float diff = std::fabs(gy[i] - ref[i]);
                    const float denom = std::max(1.0f, static_cast<float>(w_norm[r] * x_norm[t]));
                    max_rel = std::max(max_rel, diff / denom);
                }
            }
            return max_rel;
        };

        auto check_gemv = [&](bool nr1, int T) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(
                ctx.get_pso_fc3(nr1 ? "k_gemv_quant_nr1" : "k_gemv_quant", qt, 0, T));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(qt) atIndex:0];
            if (nr1) {
                [enc dispatchThreadgroups:MTLSizeMake((kNOut + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_mmsg = [&](int T, int bn, bool narrow) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            const int bm = narrow ? 8 : 32;
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2(narrow ? "k_mm_8xN_bs" : "k_mm_32xN_bs", qt, bn))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bm + bn) * 72u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + bm - 1) / bm, (T + bn - 1) / bn, 1)
                threadsPerThreadgroup:MTLSizeMake(narrow ? 32 : 128, 1, 1)];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_mps = [&](int T) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            DeqF16Args da{kNIn, kNOut, 0u, static_cast<uint32_t>(rb), 1.0f, 0u};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_to_f16", qt))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:0 atIndex:1];
            [enc setBytes:&da length:sizeof(da) atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(qt) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            ctx.end_encoder();
            MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:kNIn rowBytes:kNIn * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:kNOut columns:kNIn rowBytes:kNIn * 2 dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:kNOut rowBytes:kNOut * 4 dataType:MPSDataTypeFloat32];
            MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_x16) offset:0 descriptor:dX];
            MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_w16) offset:0 descriptor:dW];
            MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_y) offset:0 descriptor:dY];
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device()
                transposeLeft:NO transposeRight:YES resultRows:T resultColumns:kNOut interiorColumns:kNIn alpha:1.0 beta:0.0];
            [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        auto check_sb256 = [&](int T, int bn) -> float {
            std::memset(d_y.cpu_ptr, 0, T * kNOut * sizeof(float));
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), static_cast<uint32_t>(rb), kNIn, kNOut, 1.0f, 0};
            const int T_pad = (T + 31) & ~31;
            F32ToF16Args fa{kNIn, static_cast<uint32_t>(T), static_cast<uint32_t>(T_pad), kNIn};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(T_pad) * (kNIn >> 2), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            constexpr int bm = 16;
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", qt, bn))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bm + bn) * 40u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + bm - 1) / bm, (T + bn - 1) / bn, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ctx.commit_and_wait();
            return eval_err(T);
        };

        const float e_t1   = check_gemv(false, 1);
        const float e_nr1  = check_gemv(true, 1);
        const float e_t8   = check_mmsg(8, 8, false);
        const float e_t16  = check_mmsg(16, 16, false);
        const float e_t32  = check_mmsg(32, 32, false);
        const float e_s8   = check_sb256(8, 8);
        const float e_s16  = check_sb256(16, 16);
        const float e_s32  = check_sb256(32, 32);
        const float e_n16  = check_mmsg(16, 16, true);
        const float e_mps  = check_mps(32);
        const bool ok = (max_deq_err <= 1e-6f && e_t1 < 1e-5f && e_nr1 < 1e-5f &&
                         e_t8 < 1e-3f && e_t16 < 1e-3f && e_t32 < 1e-3f &&
                         e_s8 < 1e-3f && e_s16 < 1e-3f && e_s32 < 1e-3f &&
                         e_n16 < 1e-3f && e_mps < 1e-3f);
        std::printf("[quant] qt=%2d %-8s deq=%.2e g1=%.2e m16=%.2e sb8=%.2e sb16=%.2e sb32=%.2e n16=%.2e mps=%.2e -> %s\n",
                    qt, qtype_name(qt), max_deq_err, e_t1, e_t16, e_s8, e_s16, e_s32, e_n16, e_mps, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_w);
    }

    ctx.free_buf(d_x);
    ctx.free_buf(d_x16);
    ctx.free_buf(d_w16);
    ctx.free_buf(d_y);
    ctx.free_buf(d_deq);
    return all_ok;
}

bool test_mixed_swiglu(MetalCtx& ctx) {
    constexpr int kNIn = 512, kNOut = 64, kT = 1;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<float> h_x(kT * kNIn);
    for (float& v : h_x) v = xdist(rng);

    const std::pair<int, int> pairs[] = {{10, 29}, {17, 18}, {12, 12}, {42, 11}, {22, 21}};
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_y = ctx.alloc_shared(kT * kNOut * sizeof(float), true);
    bool all_ok = true;

    for (auto [q1, q2] : pairs) {
        const size_t rb1 = qtype_row_bytes(q1, kNIn);
        const size_t rb2 = qtype_row_bytes(q2, kNIn);
        std::vector<uint8_t> wg(kNOut * rb1), wu(kNOut * rb2);
        fill_valid_quant_bytes(q1, wg.data(), kNOut, kNIn, rng);
        fill_valid_quant_bytes(q2, wu.data(), kNOut, kNIn, rng);
        MetalBuf d_wg = ctx.upload_shared(wg.data(), wg.size());
        MetalBuf d_wu = ctx.upload_shared(wu.data(), wu.size());

        SwigluMatArgs a{kNIn, kNOut, kT, static_cast<uint32_t>(rb1), static_cast<uint32_t>(rb2), kNIn, kNOut, 1.0f, 1.0f, 0};
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_pair", q1, q2, kT));
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(d_wg) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_wu) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:tg_iq_bytes(q1) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((kNOut + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ctx.commit_and_wait();

        float max_err = 0.0f;
        const float* gy = static_cast<const float*>(d_y.cpu_ptr);
        std::vector<float> fg(kNIn), fu(kNIn);
        for (int r = 0; r < kNOut; ++r) {
            dequant_row(q1, wg.data() + r * rb1, fg.data(), kNIn);
            dequant_row(q2, wu.data() + r * rb2, fu.data(), kNIn);
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < kNIn; ++k) { ag += fg[k] * h_x[k]; au += fu[k] * h_x[k]; }
            const float ref = static_cast<float>((ag / (1.0 + std::exp(-ag))) * au);
            max_err = std::max(max_err, std::fabs(gy[r] - ref) / std::max(1.0f, std::fabs(ref)));
        }
        const bool ok = (max_err < 1e-4f);
        std::printf("[swiglu] %s + %s err=%.2e -> %s\n", qtype_name(q1), qtype_name(q2), max_err, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_wg);
        ctx.free_buf(d_wu);
    }
    ctx.free_buf(d_x);
    ctx.free_buf(d_y);
    return all_ok;
}

// Weight types of the T=1 field-denormal kernels: native ones (src == dst) and each source of a repacked one.
struct FdType { int src, dst; uint32_t sb_bytes; };
constexpr FdType kFdTypes[] = {{8, 8, 272}, {10, 10, 84}, {12, 12, 144}, {13, 13, 176}, {14, 14, 210},
                               {23, 23, 136}, {40, 40, 144}, {16, 51, 108}, {17, 51, 108},
                               {22, 51, 108}, {21, 52, 136}, {18, 53, 136}, {11, 55, 112}};

struct FdMat {
    MetalBuf buf;
    uint32_t row_bytes = 0;
    float scale = 1.0f;
    std::vector<float> w; // host decode of the native rows
};

// Random native rows, repacked on the GPU when src != dst. bad = weights the GPU decodes differently afterwards.
FdMat make_fd_mat(MetalCtx& ctx, const FdType& t, int n_in, int n_out, std::mt19937& rng, int& bad) {
    const size_t rb = qtype_row_bytes(t.src, n_in), ne = static_cast<size_t>(n_in) * n_out;
    std::vector<uint8_t> raw(rb * n_out);
    fill_valid_quant_bytes(t.src, raw.data(), n_out, n_in, rng);
    // The scale of a superblock can be negative: flip its sign in every second one (skip unsigned UE4M3 NVFP4).
    if (t.src != 40) {
        const size_t sb = rb / static_cast<size_t>(n_in / 256);
        const size_t sign = (t.src == 10) ? 81 : (t.src == 11 ? 109 : (t.src == 14 ? 209 : 1));
        for (size_t o = sign; o < raw.size(); o += 2 * sb) raw[o] ^= 0x80;
    }
    FdMat m;
    m.scale = (t.src == 40) ? 0.73f : 1.0f;
    m.w.resize(ne);
    for (int r = 0; r < n_out; ++r) dequant_row(t.src, raw.data() + r * rb, m.w.data() + static_cast<size_t>(r) * n_in, n_in);
    if (m.scale != 1.0f) for (float& v : m.w) v *= m.scale;
    const uint32_t nsb = static_cast<uint32_t>(ne / 256), n_elems = static_cast<uint32_t>(ne);
    const float scale = m.scale;
    MetalBuf native = ctx.upload_shared(raw.data(), raw.size()), deq = ctx.alloc_shared(ne * sizeof(float), true);
    m.buf = t.src == t.dst ? native : ctx.alloc_shared(static_cast<size_t>(nsb) * t.sb_bytes, true);
    m.row_bytes = static_cast<uint32_t>(n_in / 256) * t.sb_bytes;
    ctx.begin_cmd();
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    if (t.src != t.dst) {
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_iq_to_rp", t.src))];
        [enc setBuffer:MetalCtx::as_buf(native) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:1];
        [enc setBytes:&nsb length:sizeof(nsb) atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_test_dequant_row", t.dst))];
    [enc setBuffer:MetalCtx::as_buf(m.buf) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(deq) offset:0 atIndex:1];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
    [enc setBytes:&scale length:sizeof(scale) atIndex:3];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
    [enc dispatchThreads:MTLSizeMake(ne / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx.commit_and_wait();
    for (size_t i = 0; i < ne; ++i) bad += std::fabs(static_cast<const float*>(deq.cpu_ptr)[i] - m.w[i]) > 1e-6f;
    if (t.src != t.dst) ctx.free_buf(native);
    ctx.free_buf(deq);
    return m;
}

// Runs one T=1 field-denormal kernel as the engine does, two simdgroups per threadgroup. The output buffer has room for
// 16 rows after the last one; false if the kernel wrote there.
template <class Args>
bool run_fd(MetalCtx& ctx, const char* kernel, int qt, int qt2, int rows, std::initializer_list<const MetalBuf*> in, const MetalBuf& out, const Args& a) {
    const int n_out = static_cast<int>(a.n_out);
    float* y = static_cast<float*>(out.cpu_ptr);
    std::fill_n(y, n_out + 16, 1e9f);
    ctx.begin_cmd();
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3(kernel, qt, qt2, rows))];
    NSUInteger at = 0;
    for (const MetalBuf* b : in) [enc setBuffer:MetalCtx::as_buf(*b) offset:0 atIndex:at++];
    [enc setBuffer:MetalCtx::as_buf(out) offset:0 atIndex:at++];
    [enc setBytes:&a length:sizeof(a) atIndex:at];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 2 * rows - 1) / (2 * rows), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    ctx.commit_and_wait();
    return std::all_of(y + n_out, y + n_out + 16, [](float v) { return v == 1e9f; });
}

bool test_fd_kernels(MetalCtx& ctx) {
    // 27 superblocks per row; with 72 rows (70 for the pairs) the last threadgroup is only half full.
    constexpr int kNIn = 6912, kNOut = 72, kPairRows = 2, kPairOut = kNOut - kPairRows;
    std::mt19937 rng(5150);
    std::normal_distribution<float> xdist(0.0f, 0.02f); // keeps the gates of the pairs out of saturation
    std::vector<float> h_x(kNIn);
    for (float& v : h_x) v = xdist(rng);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_y = ctx.alloc_shared((kNOut + 16) * sizeof(float), true);
    const float* y = static_cast<const float*>(d_y.cpu_ptr);
    std::vector<FdMat> mats;
    std::vector<std::vector<double>> ref; // FP64 W x
    bool all_ok = true;
    for (const FdType& t : kFdTypes) {
        int bad = 0;
        mats.push_back(make_fd_mat(ctx, t, kNIn, kNOut, rng, bad));
        const FdMat& m = mats.back();
        ref.emplace_back(kNOut, 0.0);
        std::vector<double> norm(kNOut, 0.0); // |W_row| |x|
        double xx = 0.0;
        for (float v : h_x) xx += static_cast<double>(v) * v;
        for (int r = 0; r < kNOut; ++r) {
            for (int k = 0; k < kNIn; ++k) {
                const double w = m.w[static_cast<size_t>(r) * kNIn + k];
                ref.back()[r] += w * h_x[k];
                norm[r] += w * w;
            }
            norm[r] = std::sqrt(norm[r] * xx);
        }
        double worst = 0.0;
        for (int rows : {2, 4, 8}) {
            const MatArgs a{kNIn, kNOut, 1, m.row_bytes, kNIn, kNOut, m.scale, 0};
            if (!run_fd(ctx, "k_gemv_fd", t.dst, 0, rows, {&m.buf, &d_x}, d_y, a)) worst = 1e9;
            for (int r = 0; r < kNOut; ++r) worst = std::max(worst, std::isfinite(y[r]) ? std::fabs(y[r] - ref.back()[r]) / norm[r] : 1e9);
        }
        const bool ok = bad == 0 && worst < 1e-7;
        std::printf("[fd] gemv %-8s as qt=%d: decode mismatches=%d err=%.2e -> %s\n", qtype_name(t.src), t.dst, bad, worst, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }
    double worst = 0.0;
    for (size_t g = 0; g < mats.size(); ++g) {
        for (size_t u = 0; u < mats.size(); ++u) {
            const SwigluMatArgs a{kNIn, kPairOut, 1, mats[g].row_bytes, mats[u].row_bytes, kNIn, kPairOut, mats[g].scale, mats[u].scale, 0};
            if (!run_fd(ctx, "k_gemv_swiglu_fd", kFdTypes[g].dst, kFdTypes[u].dst, kPairRows, {&mats[g].buf, &mats[u].buf, &d_x}, d_y, a)) worst = 1e9;
            double err = 0.0, mag = 0.0;
            for (int r = 0; r < kPairOut; ++r) {
                const double want = ref[g][r] / (1.0 + std::exp(-ref[g][r])) * ref[u][r];
                err = std::max(err, std::isfinite(y[r]) ? std::fabs(y[r] - want) : 1e9);
                mag = std::max(mag, std::fabs(want));
            }
            worst = std::max(worst, err / mag);
        }
    }
    const bool ok = worst < 1e-5;
    std::printf("[fd] swiglu, all %zu type pairs: err=%.2e -> %s\n", mats.size() * mats.size(), worst, ok ? "PASS" : "FAIL");
    for (FdMat& m : mats) ctx.free_buf(m.buf);
    ctx.free_buf(d_x); ctx.free_buf(d_y);
    return all_ok && ok;
}

bool test_dflash_selector(MetalCtx& ctx) {
    constexpr int kVocab = 1024, kRank = 256, kSteps = 15;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> vdist(0, kVocab - 1);

    std::vector<uint16_t> pred(kVocab * kRank), succ(kVocab * kRank);
    for (auto& x : pred) x = f32_to_bf16_rne(fdist(rng));
    for (auto& x : succ) x = f32_to_bf16_rne(fdist(rng));

    std::vector<CpuDraftCand> cands(kSteps * 16);
    std::vector<uint8_t> cnt(kSteps, 16);
    std::vector<float> gate(kSteps * kRank);
    for (auto& c : cands) { c.score = fdist(rng) * 3.0f; c.id = vdist(rng); }
    for (auto& g : gate) g = fdist(rng);

    int32_t cpu_ids[16] = {};
    cpu_dflash_selector_chain15(pred.data(), succ.data(), cands.data(), gate.data(), cpu_ids, nullptr, 42, kRank, kVocab, cnt.data());

    MetalBuf d_pred = ctx.upload_shared(pred.data(), pred.size() * sizeof(uint16_t));
    MetalBuf d_succ = ctx.upload_shared(succ.data(), succ.size() * sizeof(uint16_t));
    MetalBuf d_cands = ctx.upload_shared(cands.data(), cands.size() * sizeof(CpuDraftCand));
    MetalBuf d_gate = ctx.upload_shared(gate.data(), gate.size() * sizeof(float));
    MetalBuf d_cnt = ctx.upload_shared(cnt.data(), cnt.size());
    MetalBuf d_out = ctx.alloc_shared(16 * sizeof(int32_t), true);

    SelectorArgs sa{kRank, kVocab, kSteps, 42};
    ctx.begin_cmd();
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_selector_chain15"));
    [enc setComputePipelineState:pso];
    [enc setBuffer:MetalCtx::as_buf(d_pred) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_succ) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(d_cands) offset:0 atIndex:2];
    [enc setBuffer:MetalCtx::as_buf(d_gate) offset:0 atIndex:3];
    [enc setBuffer:MetalCtx::as_buf(d_cnt) offset:0 atIndex:4];
    [enc setBuffer:MetalCtx::as_buf(d_out) offset:0 atIndex:5];
    [enc setBytes:&sa length:sizeof(sa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    ctx.commit_and_wait();

    const int32_t* gpu_ids = static_cast<const int32_t*>(d_out.cpu_ptr);
    bool match = true;
    for (int i = 0; i < 16; ++i) {
        if (cpu_ids[i] != gpu_ids[i]) match = false;
    }
    std::printf("[selector] GPU vs CPU chain15 bit-exact -> %s\n", match ? "PASS" : "FAIL");
    ctx.free_buf(d_pred); ctx.free_buf(d_succ); ctx.free_buf(d_cands);
    ctx.free_buf(d_gate); ctx.free_buf(d_cnt); ctx.free_buf(d_out);
    return match;
}

bool test_flash_attn_prefill_noncausal(MetalCtx& ctx) {
    constexpr int kT = 16, kH = 32, kKV = 8, kD = 128;
    constexpr int kSw = 2048, kCap = 2064, kPos0 = 5000;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_q(kT * kH * kD);
    for (float& v : h_q) v = dist(rng);

    const size_t kv_elems = static_cast<size_t>(kCap) * kKV * kD;
    std::vector<__fp16> h_k(kv_elems), h_v(kv_elems);
    for (size_t i = 0; i < kv_elems; ++i) {
        h_k[i] = static_cast<__fp16>(dist(rng));
        h_v[i] = static_cast<__fp16>(dist(rng));
    }

    MetalBuf d_q = ctx.upload_shared(h_q.data(), h_q.size() * sizeof(float));
    MetalBuf d_k = ctx.upload_shared(h_k.data(), h_k.size() * sizeof(__fp16));
    MetalBuf d_v = ctx.upload_shared(h_v.data(), h_v.size() * sizeof(__fp16));
    MetalBuf d_o = ctx.alloc_shared(h_q.size() * sizeof(float), true);

    AttnArgs a{kPos0, kT, kH, kKV, kD, kSw, kCap, 0u, scale, 0u, 1u, 0u};
    ctx.begin_cmd();
    {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_flash_attn_prefill"));
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(d_q) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_k) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(d_v) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(d_o) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kH / 4, (kT + 3) / 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    ctx.commit_and_wait();

    const float* go = static_cast<const float*>(d_o.cpu_ptr);
    const int k_beg = kPos0 - kSw;
    const int k_end = kPos0;
    float max_err = 0.0f;
    for (int row : {0, 4, 8, 12, 15}) {
        for (int h : {0, 15, 31}) {
            const int kvh = h / (kH / kKV);
            const float* qr = h_q.data() + (row * kH + h) * kD;
            double m = -1e300;
            std::vector<double> sc(kSw);
            for (int t = k_beg; t < k_end; ++t) {
                const int phys = t % kCap;
                const __fp16* kr = h_k.data() + (static_cast<size_t>(phys) * kKV + kvh) * kD;
                double dot = 0.0;
                for (int d = 0; d < kD; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                dot *= scale;
                sc[t - k_beg] = dot;
                if (dot > m) m = dot;
            }
            double l = 0.0;
            std::vector<double> o(kD, 0.0);
            for (int t = k_beg; t < k_end; ++t) {
                const double w = std::exp(sc[t - k_beg] - m);
                l += w;
                const int phys = t % kCap;
                const __fp16* vr = h_v.data() + (static_cast<size_t>(phys) * kKV + kvh) * kD;
                for (int d = 0; d < kD; ++d) o[d] += w * static_cast<double>(vr[d]);
            }
            const float* out_r = go + (row * kH + h) * kD;
            for (int d = 0; d < kD; ++d) {
                max_err = std::max(max_err, std::fabs(out_r[d] - static_cast<float>(o[d] / l)));
            }
        }
    }
    const bool ok = (max_err < 1e-4f);
    std::printf("[attn] k_flash_attn_prefill non-causal pos0=%d max_err=%.2e -> %s\n", kPos0, max_err, ok ? "PASS" : "FAIL");
    ctx.free_buf(d_q); ctx.free_buf(d_k); ctx.free_buf(d_v); ctx.free_buf(d_o);
    return ok;
}

float eval_mm_rel_err(const float* full_w, const double* w_norm, const float* h_x, const double* x_norm,
                      const float* gy, int T, int n_in, int n_out) {
    float max_rel = 0.0f;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < n_out; ++r) {
            double acc = 0.0;
            for (int k = 0; k < n_in; ++k) acc += static_cast<double>(full_w[r * n_in + k]) * h_x[t * n_in + k];
            const int i = t * n_out + r;
            if (!std::isfinite(gy[i])) return 1e9f;
            const float denom = std::max(1.0f, static_cast<float>(w_norm[r] * x_norm[t]));
            max_rel = std::max(max_rel, std::fabs(gy[i] - static_cast<float>(acc)) / denom);
        }
    }
    return max_rel;
}

void enc_repack_rp(MetalCtx& ctx, int src_qt, const MetalBuf& d_src, const MetalBuf& d_rp, int n_in, int n_out) {
    const uint32_t nsb = static_cast<uint32_t>(n_out * (n_in >> 8));
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_iq_to_rp", src_qt))];
    [enc setBuffer:MetalCtx::as_buf(d_src) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_rp) offset:0 atIndex:1];
    [enc setBytes:&nsb length:sizeof(nsb) atIndex:2];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void enc_repack_tile(MetalCtx& ctx, int src_qt, uint32_t src_rb, const MetalBuf& d_src, const MetalBuf& d_tile,
                     int n_in, int n_out, float scale = 1.0f) {
    TileRepackArgs ta{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), src_rb, scale};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_to_tile_q816", src_qt))];
    [enc setBuffer:MetalCtx::as_buf(d_src) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:1];
    [enc setBytes:&ta length:sizeof(ta) atIndex:2];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_out >> 4, n_in >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void enc_rp_gemv(MetalCtx& ctx, int qt, uint32_t rb, bool nr1, const MetalBuf& d_w, const MetalBuf& d_x,
                 const MetalBuf& d_y, int n_in, int n_out, int T) {
    MatArgs a{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), static_cast<uint32_t>(T),
              rb, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), 1.0f, 0u};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3(nr1 ? "k_gemv_quant_nr1" : "k_gemv_quant", qt, 0, T))];
    [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:tg_iq_bytes(qt) atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nr1 ? (n_out + 1) / 2 : (n_out + 7) / 8, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(nr1 ? 64 : 128, 1, 1)];
}

void enc_tile_gemv(MetalCtx& ctx, uint32_t tile_rb, const MetalBuf& d_tile, const MetalBuf& d_x,
                   const MetalBuf& d_y, int n_in, int n_out, int T) {
    MatArgs a{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), static_cast<uint32_t>(T),
              tile_rb, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), 1.0f, 0u};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_tile_q816", 54, 0, T))];
    [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_out >> 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void enc_x_f16(MetalCtx& ctx, const MetalBuf& d_x, const MetalBuf& d_x16, int n_in, int T) {
    const int t_pad = (T + 31) & ~31;
    F32ToF16Args fa{static_cast<uint32_t>(n_in), static_cast<uint32_t>(T),
                    static_cast<uint32_t>(t_pad), static_cast<uint32_t>(n_in)};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"))];
    [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
    [enc setBytes:&fa length:sizeof(fa) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(t_pad) * (n_in >> 2), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void enc_rp_mm16(MetalCtx& ctx, int qt, uint32_t rb, const MetalBuf& d_w, const MetalBuf& d_x,
                 const MetalBuf& d_x16, const MetalBuf& d_y, int n_in, int n_out, int T, int bn) {
    enc_x_f16(ctx, d_x, d_x16, n_in, T);
    MatArgs a{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), static_cast<uint32_t>(T),
              rb, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), 1.0f, 0u};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", qt, bn))];
    [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + bn) * 40u * 2u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 15) / 16, (T + bn - 1) / bn, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void enc_tile_mm16(MetalCtx& ctx, uint32_t tile_rb, const MetalBuf& d_tile, const MetalBuf& d_x,
                   const MetalBuf& d_x16, const MetalBuf& d_splitk, const MetalBuf& d_y,
                   int n_in, int n_out, int T, int bn, uint32_t n_splits) {
    enc_x_f16(ctx, d_x, d_x16, n_in, T);
    MatArgs a{static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), static_cast<uint32_t>(T),
              tile_rb, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out), 1.0f, n_splits};
    id<MTLComputeCommandEncoder> enc = ctx.encoder();
    [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_tile_q816", 54, bn))];
    [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
    [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
    [enc setBuffer:MetalCtx::as_buf(n_splits > 1u ? d_splitk : d_y) offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + bn) * 72u * 2u atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(n_out >> 4, (T + bn - 1) / bn, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (n_splits > 1u) {
        const uint32_t total_out = static_cast<uint32_t>(T * n_out);
        SplitKReduceArgs ra{total_out, n_splits, static_cast<uint32_t>(n_out), static_cast<uint32_t>(n_out)};
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
        [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
        [enc setBytes:&ra length:sizeof(ra) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total_out + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

void enc_mps_from_f16(MetalCtx& ctx, const MetalBuf& d_x16, const MetalBuf& d_w16, const MetalBuf& d_y, int T, int n_in, int n_out) {
    ctx.end_encoder();
    MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:n_in rowBytes:n_in * 2 dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:n_out columns:n_in rowBytes:n_in * 2 dataType:MPSDataTypeFloat16];
    MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:T columns:n_out rowBytes:n_out * 4 dataType:MPSDataTypeFloat32];
    MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_x16) offset:0 descriptor:dX];
    MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_w16) offset:0 descriptor:dW];
    MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(d_y) offset:0 descriptor:dY];
    MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:ctx.device()
        transposeLeft:NO transposeRight:YES resultRows:T resultColumns:n_out interiorColumns:n_in alpha:1.0 beta:0.0];
    [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
}

void dequant_and_norms(int src_qt, const uint8_t* h_w, size_t src_rb, int n_in, int n_out, std::vector<float>& full_w, std::vector<double>& w_norm) {
    full_w.resize(static_cast<size_t>(n_out) * n_in);
    w_norm.assign(static_cast<size_t>(n_out), 0.0);
    for (int r = 0; r < n_out; ++r) {
        dequant_row(src_qt, h_w + r * src_rb, full_w.data() + r * n_in, n_in);
        double s = 0.0;
        for (int k = 0; k < n_in; ++k) s += static_cast<double>(full_w[r * n_in + k]) * full_w[r * n_in + k];
        w_norm[r] = std::sqrt(s);
    }
}

void init_rand_x(std::mt19937& rng, int rows, int n_in, std::vector<float>& h_x, std::vector<double>& x_norm) {
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    h_x.resize(static_cast<size_t>(rows) * n_in);
    for (float& v : h_x) v = xdist(rng);
    x_norm.assign(static_cast<size_t>(rows), 0.0);
    for (int t = 0; t < rows; ++t) {
        double s = 0.0;
        for (int k = 0; k < n_in; ++k) s += static_cast<double>(h_x[t * n_in + k]) * h_x[t * n_in + k];
        x_norm[t] = std::sqrt(s);
    }
}

// Inject negative/zero/positive scales and 0x00/0xFF payload extremes while keeping row norms > 0.
void inject_boundary_scales(int qt, uint8_t* dst, size_t n_rows, int n_in) {
    int blck = 0, bpb = 0;
    qtype_block_geometry(qt, blck, bpb);
    if (blck <= 0 || bpb <= 0) return;
    const int nb = n_in / blck;
    if (nb < 2) return;
    auto put_fp16 = [](uint8_t* p, float val) {
        __fp16 h = static_cast<__fp16>(val);
        std::memcpy(p, &h, 2);
    };
    const bool is_signed_d = (qt == 2 || qt == 3 || qt == 6 || qt == 7 || qt == 8 || qt == 10 || qt == 11 ||
                              qt == 12 || qt == 13 || qt == 14 || qt == 16 || qt == 17 || qt == 18 ||
                              qt == 19 || qt == 20 || qt == 21 || qt == 22 || qt == 23 || qt == 29 || qt == 42);
    if (!is_signed_d) return;
    const size_t rb = qtype_row_bytes(qt, n_in);
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * bpb;
            if (r == 0 && b == 0) {
                std::memset(blk, 0x00, static_cast<size_t>(bpb));
            } else if (r == 1 && b == 0) {
                std::memset(blk, 0xFF, static_cast<size_t>(bpb));
            }
            const float sc = (r == 0 && b == 0) ? 0.0f
                           : (r == 1 && b == 0) ? 0.06f
                           : ((b + static_cast<int>(r)) % 3 == 0) ? -0.07f
                           : (0.05f + 0.01f * static_cast<float>((b + static_cast<int>(r)) % 7));
            const float mn = (r == 0 && b == 0) ? 0.0f : ((b % 2 == 0) ? -0.02f : 0.02f);
            switch (qt) {
            case 2: case 6: case 8: case 16: case 17: case 18: case 19:
            case 20: case 21: case 22: case 23: case 42:
                put_fp16(blk, sc); break;
            case 3: case 7: case 12: case 13:
                put_fp16(blk, sc); put_fp16(blk + 2, mn); break;
            case 10:
                put_fp16(blk + 80, sc); put_fp16(blk + 82, mn); break;
            case 11:
                put_fp16(blk + 108, sc); break;
            case 14:
                put_fp16(blk + 208, sc); break;
            case 29: {
                uint16_t db = 0;
                __fp16 h = static_cast<__fp16>(sc);
                std::memcpy(&db, &h, 2);
                uint16_t s[4];
                std::memcpy(s, blk + 48, 8);
                s[0] = (s[0] & 0x0FFFu) | ((db & 0x000Fu) << 12);
                s[1] = (s[1] & 0x0FFFu) | ((db & 0x00F0u) << 8);
                s[2] = (s[2] & 0x0FFFu) | ((db & 0x0F00u) << 4);
                s[3] = (s[3] & 0x0FFFu) | (db & 0xF000u);
                std::memcpy(blk + 48, s, 8);
                break;
            }
            default: break;
            }
        }
    }
}

bool test_repacked_quants(MetalCtx& ctx) {
    constexpr int kNIn = 512, kNOutRp = 71, kNOutTile = 80;
    constexpr uint32_t kTileRb = (kNIn >> 6) * 80u;
    std::mt19937 rng(5054);
    std::vector<float> h_x; std::vector<double> x_norm;
    init_rand_x(rng, 32, kNIn, h_x, x_norm);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_x16 = ctx.alloc_shared(64 * kNIn * sizeof(uint16_t), true);
    MetalBuf d_w16 = ctx.alloc_shared(kNOutTile * kNIn * sizeof(uint16_t), true);
    MetalBuf d_y = ctx.alloc_shared(32 * kNOutTile * sizeof(float), true);
    MetalBuf d_deq = ctx.alloc_shared(kNIn * sizeof(float), true);
    MetalBuf d_splitk = ctx.alloc_shared(4 * 32 * kNOutTile * sizeof(float), true);
    bool all_ok = true;

    struct RpCase { int src_qt; int dst_qt; };
    for (const auto& c : (const RpCase[]){{19, 50}, {29, 50}, {16, 51}, {17, 51}, {22, 51}, {21, 52}, {18, 53}}) {
        const size_t src_rb = qtype_row_bytes(c.src_qt, kNIn);
        const uint32_t rp_rb = repack_rp_row_bytes(c.dst_qt, kNIn);
        std::vector<uint8_t> h_w(kNOutRp * src_rb);
        fill_valid_quant_bytes(c.src_qt, h_w.data(), kNOutRp, kNIn, rng);
        inject_boundary_scales(c.src_qt, h_w.data(), kNOutRp, kNIn);
        std::vector<uint8_t> h_wu(kNOutRp * src_rb);
        fill_valid_quant_bytes(c.src_qt, h_wu.data(), kNOutRp, kNIn, rng);
        inject_boundary_scales(c.src_qt, h_wu.data(), kNOutRp, kNIn);
        MetalBuf d_src = ctx.upload_shared(h_w.data(), h_w.size());
        MetalBuf d_rp = ctx.alloc_shared(static_cast<size_t>(kNOutRp) * rp_rb, true);
        MetalBuf d_src_u = ctx.upload_shared(h_wu.data(), h_wu.size());
        MetalBuf d_rp_u = ctx.alloc_shared(static_cast<size_t>(kNOutRp) * rp_rb, true);
        ctx.begin_cmd();
        enc_repack_rp(ctx, c.src_qt, d_src, d_rp, kNIn, kNOutRp);
        enc_repack_rp(ctx, c.src_qt, d_src_u, d_rp_u, kNIn, kNOutRp);
        ctx.commit_and_wait();

        std::vector<float> full_w; std::vector<double> w_norm;
        dequant_and_norms(c.src_qt, h_w.data(), src_rb, kNIn, kNOutRp, full_w, w_norm);
        std::vector<float> full_wu; std::vector<double> wu_norm;
        dequant_and_norms(c.src_qt, h_wu.data(), src_rb, kNIn, kNOutRp, full_wu, wu_norm);
        float max_deq_err = 0.0f;
        for (int check_r = 0; check_r < kNOutRp && std::isfinite(max_deq_err); ++check_r) {
            uint32_t ne = kNIn; float sc = 1.0f;
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_test_dequant_row", c.dst_qt))];
            [enc setBuffer:MetalCtx::as_buf(d_rp) offset:static_cast<size_t>(check_r) * rp_rb atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_deq) offset:0 atIndex:1];
            [enc setBytes:&ne length:sizeof(ne) atIndex:2];
            [enc setBytes:&sc length:sizeof(sc) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(kNIn / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            ctx.commit_and_wait();
            const float* gpu_r = static_cast<const float*>(d_deq.cpu_ptr);
            for (int i = 0; i < kNIn; ++i) {
                const float v = gpu_r[i];
                if (!std::isfinite(v)) { max_deq_err = std::numeric_limits<float>::infinity(); break; }
                max_deq_err = std::max(max_deq_err, std::fabs(v - full_w[check_r * kNIn + i]));
            }
        }

        auto eval = [&](int T) { return eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(), static_cast<const float*>(d_y.cpu_ptr), T, kNIn, kNOutRp); };
        auto check_gemv = [&](bool nr1, int T) { std::memset(d_y.cpu_ptr, 0, T * kNOutRp * 4); ctx.begin_cmd(); enc_rp_gemv(ctx, c.dst_qt, rp_rb, nr1, d_rp, d_x, d_y, kNIn, kNOutRp, T); ctx.commit_and_wait(); return eval(T); };
        auto check_sb = [&](int T, int bn) { std::memset(d_y.cpu_ptr, 0, T * kNOutRp * 4); ctx.begin_cmd(); enc_rp_mm16(ctx, c.dst_qt, rp_rb, d_rp, d_x, d_x16, d_y, kNIn, kNOutRp, T, bn); ctx.commit_and_wait(); return eval(T); };

        std::memset(d_y.cpu_ptr, 0, 32 * kNOutRp * 4);
        DeqF16Args da{kNIn, kNOutRp, 0u, rp_rb, 1.0f, 0u};
        ctx.begin_cmd(); enc_x_f16(ctx, d_x, d_x16, kNIn, 32);
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_to_f16", c.dst_qt))];
            [enc setBuffer:MetalCtx::as_buf(d_rp) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:0 atIndex:1];
            [enc setBytes:&da length:sizeof(da) atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(c.dst_qt) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOutRp + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_mps_from_f16(ctx, d_x16, d_w16, d_y, 32, kNIn, kNOutRp); ctx.commit_and_wait();
        const float e_mps = eval(32);

        SwigluMatArgs sa{kNIn, kNOutRp, 1u, rp_rb, rp_rb, kNIn, kNOutRp, 1.0f, 1.0f, 0};
        std::memset(d_y.cpu_ptr, 0, kNOutRp * 4);
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_pair", c.dst_qt, c.dst_qt, 1))];
            [enc setBuffer:MetalCtx::as_buf(d_rp) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_rp_u) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
            [enc setBytes:&sa length:sizeof(sa) atIndex:4];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:5];
            [enc setThreadgroupMemoryLength:tg_iq_bytes(c.dst_qt) atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOutRp + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        ctx.commit_and_wait();
        float e_sw = 0.0f;
        const float* gy = static_cast<const float*>(d_y.cpu_ptr);
        for (int r = 0; r < kNOutRp; ++r) {
            double dot_g = 0.0, dot_u = 0.0;
            for (int k = 0; k < kNIn; ++k) {
                dot_g += static_cast<double>(full_w[r * kNIn + k]) * h_x[k];
                dot_u += static_cast<double>(full_wu[r * kNIn + k]) * h_x[k];
            }
            const float ref = static_cast<float>((dot_g / (1.0 + std::exp(-dot_g))) * dot_u);
            const float v = gy[r];
            if (!std::isfinite(v)) { e_sw = std::numeric_limits<float>::infinity(); break; }
            e_sw = std::max(e_sw, std::fabs(v - ref) / std::max(1.0f, std::fabs(ref)));
        }

        const float e_g1 = check_gemv(false, 1), e_g4 = check_gemv(false, 4), e_nr1 = check_gemv(true, 1), e_nr1_4 = check_gemv(true, 4);
        const float e_s1 = check_sb(1, 8), e_s8 = check_sb(8, 8), e_s16 = check_sb(16, 16), e_s32 = check_sb(32, 32);
        const bool ok = (max_deq_err <= 1e-6f && e_g1 < 1e-5f && e_g4 < 1e-5f && e_nr1 < 1e-5f && e_nr1_4 < 1e-5f &&
                         e_sw < 1e-4f && e_s1 < 1e-3f && e_s8 < 1e-3f && e_s16 < 1e-3f && e_s32 < 1e-3f && e_mps < 1e-3f);
        std::printf("[repack-rp] %2d %-7s -> %2d %-8s deq=%.2e g1=%.2e g4=%.2e nr1=%.2e nr4=%.2e sw=%.2e sb1=%.2e sb8=%.2e sb16=%.2e sb32=%.2e mps=%.2e -> %s\n",
                    c.src_qt, qtype_name(c.src_qt), c.dst_qt, repack_qt_name(c.dst_qt), max_deq_err, e_g1, e_g4, e_nr1, e_nr1_4, e_sw, e_s1, e_s8, e_s16, e_s32, e_mps, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_src); ctx.free_buf(d_rp); ctx.free_buf(d_src_u); ctx.free_buf(d_rp_u);
    }

    for (int src_qt : {2, 8, 11, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 42}) {
        const size_t src_rb = qtype_row_bytes(src_qt, kNIn);
        std::vector<uint8_t> h_w(kNOutTile * src_rb);
        fill_valid_quant_bytes(src_qt, h_w.data(), kNOutTile, kNIn, rng);
        inject_boundary_scales(src_qt, h_w.data(), kNOutTile, kNIn);
        MetalBuf d_src = ctx.upload_shared(h_w.data(), h_w.size());
        MetalBuf d_tile = ctx.alloc_shared(static_cast<size_t>(kNOutTile) * kTileRb, true);
        ctx.begin_cmd(); enc_repack_tile(ctx, src_qt, static_cast<uint32_t>(src_rb), d_src, d_tile, kNIn, kNOutTile); ctx.commit_and_wait();

        std::vector<float> full_w; std::vector<double> w_norm;
        dequant_and_norms(src_qt, h_w.data(), src_rb, kNIn, kNOutTile, full_w, w_norm);
        std::memset(d_w16.cpu_ptr, 0, kNOutTile * kNIn * 2);
        DeqF16Args da0{kNIn, 16u, 0u, kTileRb, 1.0f, 0u}, da1{kNIn, kNOutTile - 16u, 16u, kTileRb, 1.0f, 0u};
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_dequant_tile_q816_to_f16"))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:0 atIndex:1];
            [enc setBytes:&da0 length:sizeof(da0) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, kNIn >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:16u * kNIn * 2 atIndex:1];
            [enc setBytes:&da1 length:sizeof(da1) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((kNOutTile - 16u) >> 4, kNIn >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        enc_x_f16(ctx, d_x, d_x16, kNIn, 32); enc_mps_from_f16(ctx, d_x16, d_w16, d_y, 32, kNIn, kNOutTile); ctx.commit_and_wait();

        float max_deq16_err = 0.0f;
        const __fp16* gw16 = static_cast<const __fp16*>(d_w16.cpu_ptr);
        for (int i = 0; i < kNOutTile * kNIn; ++i) {
            const float v = static_cast<float>(gw16[i]);
            if (!std::isfinite(v)) { max_deq16_err = std::numeric_limits<float>::infinity(); break; }
            max_deq16_err = std::max(max_deq16_err, std::fabs(v - static_cast<float>(static_cast<__fp16>(full_w[i]))));
        }
        auto eval = [&](int T) { return eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(), static_cast<const float*>(d_y.cpu_ptr), T, kNIn, kNOutTile); };
        const float e_mps = eval(32);
        auto check_gemv = [&](int T) { std::memset(d_y.cpu_ptr, 0, T * kNOutTile * 4); ctx.begin_cmd(); enc_tile_gemv(ctx, kTileRb, d_tile, d_x, d_y, kNIn, kNOutTile, T); ctx.commit_and_wait(); return eval(T); };
        auto check_mm = [&](int T, int bn, uint32_t sp) { std::memset(d_y.cpu_ptr, 0, T * kNOutTile * 4); ctx.begin_cmd(); enc_tile_mm16(ctx, kTileRb, d_tile, d_x, d_x16, d_splitk, d_y, kNIn, kNOutTile, T, bn, sp); ctx.commit_and_wait(); return eval(T); };

        const float e_g1 = check_gemv(1), e_g4 = check_gemv(4), e_m1 = check_mm(1, 8, 1u);
        const float e_m8 = check_mm(8, 8, 1u), e_m8sk = check_mm(8, 8, 2u), e_m16 = check_mm(16, 16, 1u), e_m16sk = check_mm(16, 16, 2u);
        // Split-K n_splits=4 with strided y_stride > n_out and sentinel padding guard
        constexpr uint32_t kStride = kNOutTile + 16u;
        constexpr int kTs = 16;
        constexpr float kSent = -12345.0f;
        std::vector<float> y_str_init(kTs * kStride, kSent);
        MetalBuf d_ystr = ctx.upload_shared(y_str_init.data(), y_str_init.size() * sizeof(float));
        ctx.begin_cmd();
        enc_x_f16(ctx, d_x, d_x16, kNIn, kTs);
        {
            MatArgs a{static_cast<uint32_t>(kNIn), static_cast<uint32_t>(kNOutTile), static_cast<uint32_t>(kTs),
                      kTileRb, static_cast<uint32_t>(kNIn), static_cast<uint32_t>(kNOutTile), 1.0f, 4u};
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_tile_q816", 54, 16))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + 16) * 72u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(kNOutTile >> 4, (kTs + 15) / 16, 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const uint32_t total_out = static_cast<uint32_t>(kTs * kNOutTile);
            SplitKReduceArgs ra{total_out, 4u, static_cast<uint32_t>(kNOutTile), kStride};
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_ystr) offset:0 atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((total_out + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ctx.commit_and_wait();
        const float* ysp = static_cast<const float*>(d_ystr.cpu_ptr);
        std::vector<float> y_compact(kTs * kNOutTile);
        bool sent_ok = true;
        for (int t = 0; t < kTs; ++t) {
            for (int c_i = 0; c_i < kNOutTile; ++c_i) y_compact[t * kNOutTile + c_i] = ysp[t * kStride + c_i];
            for (uint32_t c_i = kNOutTile; c_i < kStride; ++c_i)
                if (ysp[t * kStride + c_i] != kSent) sent_ok = false;
        }
        const float e_sk4s = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(), y_compact.data(), kTs, kNIn, kNOutTile);
        ctx.free_buf(d_ystr);
        const bool ok = (max_deq16_err <= 1e-6f && e_g1 < 1e-5f && e_g4 < 1e-5f && e_m1 < 1e-3f &&
                         e_m8 < 1e-3f && e_m8sk < 1e-3f && e_m16 < 1e-3f && e_m16sk < 1e-3f && e_sk4s < 1e-3f && sent_ok && e_mps < 1e-3f);
        std::printf("[repack-tile] %2d %-7s -> 54 TILE_Q8_16 deq16=%.2e g1=%.2e g4=%.2e m1=%.2e m8=%.2e m8sk=%.2e m16=%.2e m16sk=%.2e sk4s=%.2e sent=%d mps=%.2e -> %s\n",
                    src_qt, qtype_name(src_qt), max_deq16_err, e_g1, e_g4, e_m1, e_m8, e_m8sk, e_m16, e_m16sk, e_sk4s, sent_ok ? 1 : 0, e_mps, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        ctx.free_buf(d_src); ctx.free_buf(d_tile);
    }
    ctx.free_buf(d_x); ctx.free_buf(d_x16); ctx.free_buf(d_w16); ctx.free_buf(d_y); ctx.free_buf(d_deq); ctx.free_buf(d_splitk);
    return all_ok;
}

// logit_row_max, logit_row_top_k and exp_race_draw_row against a full sort and a plain scored loop.
bool test_sampler_scans() {
    constexpr float kInf = std::numeric_limits<float>::infinity();
    constexpr float kTemps[] = {1e-5f, 0.1f, 0.7f, 1.0f, 3.0f, 100.0f};
    constexpr float kMinP[] = {0.0f, 0.05f, 1e-7f, 0.99999994f};
    std::mt19937_64 rng(31337);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::normal_distribution<float> normal(0.0f, 4.0f);
    int rows = 0, bad = 0, from_tail = 0;
    for (int c = 0; c < 6000; ++c) {
        const bool heavy_tail = c % 30 == 29; // one high entry, the rest 12..14 scaled logits below: ~15 % of the mass
        const float inv_t = 1.0f / kTemps[rng() % 6];
        std::vector<float> lg(heavy_tail ? 60000 : 1 + rng() % 700);
        for (float& x : lg) x = heavy_tail ? 20.0f - static_cast<float>(12.0 + 2.0 * uni(rng)) / inv_t : normal(rng);
        if (heavy_tail) lg[rng() % lg.size()] = 20.0f;
        if (c % 3 == 0) for (float& x : lg) x = std::round(x); // many ties
        if (c % 7 == 0) std::sort(lg.begin(), lg.end()); // the limit of the top-k scan keeps rising
        if (c % 5 == 0) for (float& x : lg) if (uni(rng) < 0.2) x = (rng() & 1u) ? std::nanf("") : -kInf;
        const int n = static_cast<int>(lg.size());

        float max_v = -kInf;
        for (float x : lg) if (x > max_v) max_v = x;
        bad += logit_row_max(lg.data(), n) != max_v;
        if (max_v == -kInf) continue;
        ++rows;

        const float min_p = kMinP[rng() % 4], min_thresh = min_p > 0.0f ? max_v + std::log(min_p) / inv_t : -kInf;
        const uint64_t seed = rng(), pos = rng() % 32768u;
        std::vector<std::pair<float, int32_t>> want, got;
        int32_t want_id = 0;
        double sum = 0.0, best = -1e300;
        for (int v = 0; v < n; ++v) {
            if (!(lg[v] >= min_thresh)) continue;
            want.emplace_back(lg[v], v);
            sum += static_cast<double>(std::exp((lg[v] - max_v) * inv_t));
        }
        for (const auto& [x, v] : want) {
            const double p = static_cast<double>(std::exp((x - max_v) * inv_t)) / sum;
            const double score = p > 0.0 ? std::log(exp_race_u(seed, pos, static_cast<uint32_t>(v))) / p : -kInf;
            if (score > best) { best = score; want_id = v; }
        }
        const int32_t id = exp_race_draw_row(lg.data(), n, max_v, inv_t, min_thresh, seed, pos);
        bad += id != want_id;
        from_tail += lg[id] < max_v - 12.0f / inv_t;

        const int k = 1 + static_cast<int>(rng() % 200);
        std::sort(want.begin(), want.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        if (want.size() > static_cast<size_t>(k)) want.resize(static_cast<size_t>(k));
        logit_row_top_k(lg.data(), n, k, min_thresh, got);
        bad += got != want;
    }
    // Photo finish: entry j lies far below the maximum, has a hash close to 1 and wins by a hair. It must not be skipped.
    for (uint64_t seed = 0; seed < 200; ++seed) {
        std::vector<float> lg(4096, -kInf);
        lg[0] = 0.0f;
        uint32_t j = 32;
        for (uint32_t v = 33; v < lg.size(); ++v) if (exp_race_u(seed, 0, v) > exp_race_u(seed, 0, j)) j = v;
        lg[j] = 1e-5f + static_cast<float>(std::log(std::log(exp_race_u(seed, 0, j)) / std::log(exp_race_u(seed, 0, 0))));
        bad += exp_race_draw_row(lg.data(), 4096, 0.0f, 1.0f, -kInf, seed, 0) != static_cast<int32_t>(j);
    }
    // The same with the largest hash below 1, where 1.0 - reach rounds to 1.
    std::vector<float> last(64, -kInf);
    last[0] = 0.0f;
    last[40] = -36.45f;
    bad += exp_race_draw_row(last.data(), 64, 0.0f, 1.0f, -kInf, 13785574834257357762ull, 0) != 40;

    const bool ok = bad == 0 && from_tail >= 10; // the draw also has to reach entries far below the maximum
    std::printf("[sampler] %d rows, %d drawn from the tail, mismatches=%d -> %s\n", rows, from_tail, bad, ok ? "PASS" : "FAIL");
    return ok;
}

// Verifies v0.2.49 Metal additions:
//  1) TILE_Q4K_16 (56) & TILE_Q5K_16 (57): repack, dequant_to_f16+MPS, GEMV T=1/4, Split-K MM T=8/16, fused SwiGLU T=1/4
//  2) NVFP4 (40) -> TILE_Q8_16 (54) with non-unit alpha=0.73f + fused k_gemv_swiglu_tile_q816
//  3) Raw Split-K k_mm_16xN_sb256 & k_mm_8xN_bs (n_splits=4) on Q4_K, Q6_K, NVFP4
bool test_v0249_metal_kernels(MetalCtx& ctx) {
    constexpr int kNIn = 512, kNOut = 80;
    std::mt19937 rng(70249);
    std::vector<float> h_x; std::vector<double> x_norm;
    init_rand_x(rng, 32, kNIn, h_x, x_norm);
    MetalBuf d_x = ctx.upload_shared(h_x.data(), h_x.size() * sizeof(float));
    MetalBuf d_x16 = ctx.alloc_shared(64 * kNIn * sizeof(uint16_t), true);
    MetalBuf d_w16 = ctx.alloc_shared(kNOut * kNIn * sizeof(uint16_t), true);
    MetalBuf d_y = ctx.alloc_shared(32 * kNOut * sizeof(float), true);
    MetalBuf d_splitk = ctx.alloc_shared(4 * 32 * kNOut * sizeof(float), true);
    bool all_ok = true;

    // 1. TILE_Q4K_16 (56) & TILE_Q5K_16 (57)
    for (int src_qt : {12, 13}) {
        const int dst_qt = (src_qt == 13) ? 57 : 56;
        const uint32_t tile_rb = static_cast<uint32_t>(kNIn >> 6) * (dst_qt == 57 ? 48u : 40u);
        const size_t src_rb = qtype_row_bytes(src_qt, kNIn);
        std::vector<uint8_t> h_w(kNOut * src_rb), h_wu(kNOut * src_rb);
        fill_valid_quant_bytes(src_qt, h_w.data(), kNOut, kNIn, rng);
        inject_boundary_scales(src_qt, h_w.data(), kNOut, kNIn);
        fill_valid_quant_bytes(src_qt, h_wu.data(), kNOut, kNIn, rng);
        inject_boundary_scales(src_qt, h_wu.data(), kNOut, kNIn);
        MetalBuf d_src = ctx.upload_shared(h_w.data(), h_w.size());
        MetalBuf d_src_u = ctx.upload_shared(h_wu.data(), h_wu.size());
        MetalBuf d_tile = ctx.alloc_shared(static_cast<size_t>(kNOut) * tile_rb, true);
        MetalBuf d_tile_u = ctx.alloc_shared(static_cast<size_t>(kNOut) * tile_rb, true);
        TileRepackArgs ta{kNIn, kNOut, static_cast<uint32_t>(src_rb), 1.0f};
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_to_tile_q4k16", src_qt))];
            [enc setBuffer:MetalCtx::as_buf(d_src) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:1];
            [enc setBytes:&ta length:sizeof(ta) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, kNIn >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setBuffer:MetalCtx::as_buf(d_src_u) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_tile_u) offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, kNIn >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ctx.commit_and_wait();

        std::vector<float> full_w, full_wu; std::vector<double> w_norm, wu_norm;
        dequant_and_norms(src_qt, h_w.data(), src_rb, kNIn, kNOut, full_w, w_norm);
        dequant_and_norms(src_qt, h_wu.data(), src_rb, kNIn, kNOut, full_wu, wu_norm);

        // dequant_to_f16 + MPS
        DeqF16Args da{kNIn, kNOut, 0u, tile_rb, 1.0f, 0u};
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_tile_q4k16_to_f16", dst_qt))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_w16) offset:0 atIndex:1];
            [enc setBytes:&da length:sizeof(da) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, kNIn >> 6, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        enc_x_f16(ctx, d_x, d_x16, kNIn, 32); enc_mps_from_f16(ctx, d_x16, d_w16, d_y, 32, kNIn, kNOut);
        ctx.commit_and_wait();
        const float e_mps = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                            static_cast<const float*>(d_y.cpu_ptr), 32, kNIn, kNOut);

        auto run_g = [&](int T) {
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), tile_rb, kNIn, kNOut, 1.0f, 0u};
            ctx.begin_cmd();
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_tile_q4k16", dst_qt, 0, T))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ctx.commit_and_wait();
            return eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                   static_cast<const float*>(d_y.cpu_ptr), T, kNIn, kNOut);
        };
        auto run_mm = [&](int T, int bn, uint32_t sp) {
            MatArgs a{kNIn, kNOut, static_cast<uint32_t>(T), tile_rb, kNIn, kNOut, 1.0f, sp};
            ctx.begin_cmd();
            enc_x_f16(ctx, d_x, d_x16, kNIn, T);
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_tile_q4k16", dst_qt, bn))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(sp > 1u ? d_splitk : d_y) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + bn) * 72u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, (T + bn - 1) / bn, sp) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (sp > 1u) {
                const uint32_t tot = static_cast<uint32_t>(T * kNOut);
                SplitKReduceArgs ra{tot, sp, kNOut, kNOut};
                [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
                [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
                [enc setBytes:&ra length:sizeof(ra) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            ctx.commit_and_wait();
            return eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                   static_cast<const float*>(d_y.cpu_ptr), T, kNIn, kNOut);
        };
        // Fused SwiGLU T=4
        SwigluMatArgs sa{kNIn, kNOut, 4u, tile_rb, tile_rb, kNIn, kNOut, 1.0f, 1.0f, 0u};
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_tile_q4k16", dst_qt, dst_qt, 4))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_tile_u) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
            [enc setBytes:&sa length:sizeof(sa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ctx.commit_and_wait();
        float e_sw = 0.0f, mag_sw = 1.0f;
        const float* gy = static_cast<const float*>(d_y.cpu_ptr);
        for (int t = 0; t < 4; ++t) {
            for (int r = 0; r < kNOut; ++r) {
                double dg = 0.0, du = 0.0;
                for (int k = 0; k < kNIn; ++k) {
                    dg += static_cast<double>(full_w[r * kNIn + k]) * h_x[t * kNIn + k];
                    du += static_cast<double>(full_wu[r * kNIn + k]) * h_x[t * kNIn + k];
                }
                const float ref = static_cast<float>((dg / (1.0 + std::exp(-dg))) * du);
                e_sw = std::max(e_sw, std::isfinite(gy[t * kNOut + r]) ? std::fabs(gy[t * kNOut + r] - ref) : 1e9f);
                mag_sw = std::max(mag_sw, std::fabs(ref));
            }
        }
        e_sw /= mag_sw;
        const float e_g1 = run_g(1), e_g4 = run_g(4), e_m8 = run_mm(8, 8, 1u), e_m16sk = run_mm(16, 16, 4u);
        const bool ok = (e_g1 < 1e-5f && e_g4 < 1e-5f && e_m8 < 1e-3f && e_m16sk < 1e-3f && e_mps < 1e-3f && e_sw < 1e-4f);
        std::printf("[v0249-tile-q45k] %2d %-4s -> %2d g1=%.2e g4=%.2e m8=%.2e m16sk=%.2e mps=%.2e sw4=%.2e -> %s\n",
                    src_qt, qtype_name(src_qt), dst_qt, e_g1, e_g4, e_m8, e_m16sk, e_mps, e_sw, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        ctx.free_buf(d_src); ctx.free_buf(d_src_u); ctx.free_buf(d_tile); ctx.free_buf(d_tile_u);
    }

    // 2. NVFP4 (40) with alpha=0.73f -> TILE_Q8_16 (54) + k_gemv_swiglu_tile_q816
    {
        constexpr float kAlpha = 0.73f;
        const size_t src_rb = qtype_row_bytes(40, kNIn);
        const uint32_t tile_rb = static_cast<uint32_t>(kNIn >> 6) * 80u;
        std::vector<uint8_t> h_w(kNOut * src_rb), h_wu(kNOut * src_rb);
        fill_valid_quant_bytes(40, h_w.data(), kNOut, kNIn, rng);
        fill_valid_quant_bytes(40, h_wu.data(), kNOut, kNIn, rng);
        MetalBuf d_src = ctx.upload_shared(h_w.data(), h_w.size());
        MetalBuf d_src_u = ctx.upload_shared(h_wu.data(), h_wu.size());
        MetalBuf d_tile = ctx.alloc_shared(static_cast<size_t>(kNOut) * tile_rb, true);
        MetalBuf d_tile_u = ctx.alloc_shared(static_cast<size_t>(kNOut) * tile_rb, true);
        ctx.begin_cmd();
        enc_repack_tile(ctx, 40, static_cast<uint32_t>(src_rb), d_src, d_tile, kNIn, kNOut, kAlpha);
        enc_repack_tile(ctx, 40, static_cast<uint32_t>(src_rb), d_src_u, d_tile_u, kNIn, kNOut, kAlpha);
        ctx.commit_and_wait();

        std::vector<float> full_w, full_wu; std::vector<double> w_norm, wu_norm;
        dequant_and_norms(40, h_w.data(), src_rb, kNIn, kNOut, full_w, w_norm);
        dequant_and_norms(40, h_wu.data(), src_rb, kNIn, kNOut, full_wu, wu_norm);
        for (float& v : full_w) v *= kAlpha;
        for (float& v : full_wu) v *= kAlpha;
        for (double& v : w_norm) v *= kAlpha;

        ctx.begin_cmd();
        enc_tile_mm16(ctx, tile_rb, d_tile, d_x, d_x16, d_splitk, d_y, kNIn, kNOut, 16, 16, 4u);
        ctx.commit_and_wait();
        const float e_nv_mm = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                              static_cast<const float*>(d_y.cpu_ptr), 16, kNIn, kNOut);
        SwigluMatArgs sa{kNIn, kNOut, 4u, tile_rb, tile_rb, kNIn, kNOut, 1.0f, 1.0f, 0u};
        ctx.begin_cmd();
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_swiglu_tile_q816", 54, 54, 4))];
            [enc setBuffer:MetalCtx::as_buf(d_tile) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_tile_u) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_x) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:3];
            [enc setBytes:&sa length:sizeof(sa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kNOut >> 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        ctx.commit_and_wait();
        float e_nv_sw = 0.0f;
        const float* gy = static_cast<const float*>(d_y.cpu_ptr);
        for (int t = 0; t < 4; ++t) {
            for (int r = 0; r < kNOut; ++r) {
                double dg = 0.0, du = 0.0;
                for (int k = 0; k < kNIn; ++k) {
                    dg += static_cast<double>(full_w[r * kNIn + k]) * h_x[t * kNIn + k];
                    du += static_cast<double>(full_wu[r * kNIn + k]) * h_x[t * kNIn + k];
                }
                const float ref = static_cast<float>((dg / (1.0 + std::exp(-dg))) * du);
                e_nv_sw = std::max(e_nv_sw, std::fabs(gy[t * kNOut + r] - ref) / std::max(1.0f, std::fabs(ref)));
            }
        }
        // Raw Split-K on k_mm_16xN_sb256 & k_mm_8xN_bs for NVFP4 (alpha=0.73f)
        ctx.begin_cmd();
        enc_x_f16(ctx, d_x, d_x16, kNIn, 16);
        {
            MatArgs a{kNIn, kNOut, 16u, static_cast<uint32_t>(src_rb), kNIn, kNOut, kAlpha, 4u};
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", 40, 16))];
            [enc setBuffer:MetalCtx::as_buf(d_src) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + 16) * 40u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 15) / 16, 1, 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const uint32_t tot = 16u * kNOut;
            SplitKReduceArgs ra{tot, 4u, kNOut, kNOut};
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ctx.commit_and_wait();
        const float e_raw16 = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                              static_cast<const float*>(d_y.cpu_ptr), 16, kNIn, kNOut);
        ctx.begin_cmd();
        {
            MatArgs a{kNIn, kNOut, 16u, static_cast<uint32_t>(src_rb), kNIn, kNOut, kAlpha, 4u};
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_8xN_bs", 40, 16))];
            [enc setBuffer:MetalCtx::as_buf(d_src) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(8 + 16) * 72u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 7) / 8, 1, 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const uint32_t tot = 16u * kNOut;
            SplitKReduceArgs ra{tot, 4u, kNOut, kNOut};
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ctx.commit_and_wait();
        const float e_raw8 = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                             static_cast<const float*>(d_y.cpu_ptr), 16, kNIn, kNOut);
        const bool ok = (e_nv_mm < 1e-3f && e_nv_sw < 1e-4f && e_raw16 < 1e-3f && e_raw8 < 1e-3f);
        std::printf("[v0249-nvfp4-sk] alpha=0.73 tile_mm=%.2e tile_sw4=%.2e raw16_sk4=%.2e raw8_sk4=%.2e -> %s\n",
                    e_nv_mm, e_nv_sw, e_raw16, e_raw8, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        ctx.free_buf(d_src); ctx.free_buf(d_src_u); ctx.free_buf(d_tile); ctx.free_buf(d_tile_u);
    }

    // 3. Fast FP16-magic Split-K k_mm_16xN_sb256 for Q6_K (14) and RP_Q3K (55)
    for (int src_qt : {14, 11}) {
        const bool is_rp = (src_qt == 11);
        const int eval_qt = is_rp ? 55 : 14;
        const size_t src_rb = qtype_row_bytes(src_qt, kNIn);
        const uint32_t eval_rb = is_rp ? static_cast<uint32_t>((kNIn >> 8) * 112u) : static_cast<uint32_t>(src_rb);
        std::vector<uint8_t> h_w(kNOut * src_rb);
        fill_valid_quant_bytes(src_qt, h_w.data(), kNOut, kNIn, rng);
        inject_boundary_scales(src_qt, h_w.data(), kNOut, kNIn);
        MetalBuf d_src = ctx.upload_shared(h_w.data(), h_w.size());
        MetalBuf d_w = is_rp ? ctx.alloc_shared(static_cast<size_t>(kNOut) * eval_rb, true) : d_src;
        if (is_rp) {
            ctx.begin_cmd();
            enc_repack_rp(ctx, 11, d_src, d_w, kNIn, kNOut);
            ctx.commit_and_wait();
        }
        std::vector<float> full_w; std::vector<double> w_norm;
        dequant_and_norms(src_qt, h_w.data(), src_rb, kNIn, kNOut, full_w, w_norm);
        ctx.begin_cmd();
        enc_x_f16(ctx, d_x, d_x16, kNIn, 16);
        {
            MatArgs a{kNIn, kNOut, 16u, eval_rb, kNIn, kNOut, 1.0f, 4u};
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", eval_qt, 16))];
            [enc setBuffer:MetalCtx::as_buf(d_w) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_x16) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(16 + 16) * 40u * 2u atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((kNOut + 15) / 16, 1, 4u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            const uint32_t tot = 16u * kNOut;
            SplitKReduceArgs ra{tot, 4u, kNOut, kNOut};
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"))];
            [enc setBuffer:MetalCtx::as_buf(d_splitk) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(d_y) offset:0 atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        ctx.commit_and_wait();
        const float e_sk = eval_mm_rel_err(full_w.data(), w_norm.data(), h_x.data(), x_norm.data(),
                                           static_cast<const float*>(d_y.cpu_ptr), 16, kNIn, kNOut);
        const bool ok = (e_sk < 1e-3f);
        std::printf("[v0249-magic-sk] src=%2d -> eval=%2d raw16_sk4=%.2e -> %s\n", src_qt, eval_qt, e_sk, ok ? "PASS" : "FAIL");
        all_ok &= ok;
        if (is_rp) ctx.free_buf(d_w);
        ctx.free_buf(d_src);
    }

    ctx.free_buf(d_x); ctx.free_buf(d_x16); ctx.free_buf(d_w16); ctx.free_buf(d_y); ctx.free_buf(d_splitk);
    return all_ok;
}

} // namespace

int main() {
    MetalCtx ctx;
    bool ok = true;
    ok &= test_all_25_quants(ctx);
    ok &= test_repacked_quants(ctx);
    ok &= test_v0249_metal_kernels(ctx);
    ok &= test_mixed_swiglu(ctx);
    ok &= test_fd_kernels(ctx);
    ok &= test_dflash_selector(ctx);
    ok &= test_flash_attn_prefill_noncausal(ctx);
    ok &= test_sampler_scans();
    std::printf("=== GLIMMER_METAL_TESTS: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
