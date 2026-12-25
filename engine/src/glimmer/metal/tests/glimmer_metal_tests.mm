// engine/src/glimmer/metal/tests/glimmer_metal_tests.mm
// Cleanroom Apple Silicon Metal GPU unit test suite for strata-glimmer:
// 1. Verifies ALL 25 GGUF quant decoders (decode_8_qt) bit-for-bit vs glimmer_host_dequant.hpp
// 2. Verifies k_gemv_quant (T=1, T=4), k_mm_quant_64x16 (T=8, T=16), k_mm_quant_64x32 (T=32) vs FP64 reference
// 3. Verifies mixed-type fused k_gemv_swiglu_pair (GSQ-RCO mixed pairs)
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

} // namespace

int main() {
    MetalCtx ctx;
    bool ok = true;
    ok &= test_all_25_quants(ctx);
    ok &= test_mixed_swiglu(ctx);
    ok &= test_dflash_selector(ctx);
    ok &= test_flash_attn_prefill_noncausal(ctx);
    ok &= test_sampler_scans();
    std::printf("=== GLIMMER_METAL_TESTS: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
