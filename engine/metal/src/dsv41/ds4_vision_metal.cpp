// engine/metal/src/dsv41/ds4_vision_metal.cpp
// 100% Cleanroom Apple Silicon Metal Vision Tower host dispatcher for strata_ds4.
// Uses raw GPU addresses (resident in strata::gpu's MTLResidencySet) over mtl::Context.
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include "ds4_msl.h"
#include "ds4_vision_metal.h"
#include "mtl_rt.h"

#include <strata/gpu/runtime.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace strata::dsv41::metal_host {
mtl::Context& finish_cx();
}

namespace strata::ds4::vismetal {
namespace {

int g_vis_lib = -2;

bool ensure_vis(mtl::Context& cx, std::string& err) {
    if (g_vis_lib >= 0) return true;
    if (g_vis_lib == -1) {
        err = "vision metal: shader library failed to compile";
        return false;
    }
    std::string why;
    g_vis_lib = cx.compile_try({strata::dsv41::metal_host::engine_msl("ds4_vision.metal")}, "#define NO_QUANT_COMMON 1\n", false, &why);
    if (g_vis_lib < 0) {
        err = "vision metal: compiling ds4_vision.metal failed: " + why;
        return false;
    }
    return true;
}

template <class T>
bool run_1d(mtl::Context& cx, const char* fn, const T& args, uint32_t gx, uint32_t gy, uint32_t tgx, uint32_t tgy,
            std::string& err) {
    mtl::Pipeline pl;
    try {
        pl = cx.pipeline(g_vis_lib, fn);
    } catch (...) {
        err = std::string("vision metal: pipeline ") + fn + " failed";
        return false;
    }
    mtl::Dispatch d;
    d.p = &pl;
    d.args = {mtl::Arg::V(args)};
    d.grid[0] = gx;
    d.grid[1] = gy;
    d.grid[2] = 1;
    d.tg[0] = tgx;
    d.tg[1] = tgy;
    d.tg[2] = 1;
    cx.run({d});
    return true;
}

struct DvPatchifyArgsH {
    uint64_t rgb;
    uint64_t out;
    int width, gw, patch;
};

struct DvAddArgsH {
    uint64_t x, y, bias;
    int ldy, dim, overwrite;
};

struct DvNormArgsH {
    uint64_t x, w, out;
    int dim;
    float eps;
};

struct DvQkvRopeArgsH {
    uint64_t y, bias, inv_freq, qkv;
    int r0, gw, heads, hd;
};

struct DvAttnArgsH {
    uint64_t qkv, out;
    int N, heads, hd;
    float scale;
};

struct DvSiluArgsH {
    uint64_t y, mid;
    int inter;
};

struct DvUnfoldArgsH {
    uint64_t xn, un;
    int gh, gw, m, dim, lw;
};

struct DvBiasActArgsH {
    uint64_t y, bias, out;
    int n, gelu;
};

struct DvGemmArgsH {
    uint64_t A, B, C;
    int M, N, K, ldc;
};

bool launch_gemm(mtl::Context& cx, uint64_t A, uint64_t B, uint64_t C, int M, int N, int K, int ldc,
                 std::string& err) {
    if (M <= 0 || N <= 0 || K <= 0) return true;
    DvGemmArgsH ga{A, B, C, M, N, K, ldc};
    const uint32_t gx = (uint32_t) ((N + 31) / 32);
    const uint32_t gy = (uint32_t) ((M + 31) / 32);
    return run_1d(cx, "dv_bf16_gemm", ga, gx, gy, 16, 16, err);
}

}  // namespace

const char* marker() { return "metal-cleanroom-vision"; }

bool encode(const Args& a, std::string& err) {
    mtl::Context& cx = strata::dsv41::metal_host::finish_cx();
    if (!ensure_vis(cx, err)) return false;

    // Ensure RGB upload on strata::gpu stream is visible before Metal dispatches begin.
    strata::gpu::stream_synchronize(nullptr);

    const int N = a.n;
    const int D = a.dim;
    const int I = a.inter;
    const int P = a.patch;
    const int M = a.merge;
    const int rb = std::max(1, a.rb);
    const int patch_dim = 3 * P * P;

    // 1. Patchify RGB -> BF16 [N, 3*P*P]
    if (!run_1d(cx, "dv_patchify", DvPatchifyArgsH{a.rgb, a.patches, a.width, a.gw, P}, (uint32_t) N, 1, 256, 1, err))
        return false;

    // 2. Patch embedding: x[N, D] = patches[N, 3*P*P] @ pe_w[D, 3*P*P]^T + pe_b[D]
    for (int r0 = 0; r0 < N; r0 += rb) {
        const int rn = std::min(rb, N - r0);
        if (!launch_gemm(cx, a.patches + (uint64_t) r0 * (uint64_t) patch_dim * 2u, a.pe_w, a.y, rn, D, patch_dim, D,
                         err))
            return false;
        if (!run_1d(cx, "dv_add_rows",
                    DvAddArgsH{a.x + (uint64_t) r0 * (uint64_t) D * 4u, a.y, a.pe_b, D, D, 1}, (uint32_t) rn, 1, 256, 1,
                    err))
            return false;
    }

    // 3. Transformer blocks
    for (int l = 0; l < a.layers; ++l) {
        const uint64_t blk_base = a.weights + (uint64_t) l * (uint64_t) a.block_n * 2u;
        const uint64_t wqkv = blk_base;
        const uint64_t wo = wqkv + (uint64_t) 3 * (uint64_t) D * (uint64_t) D * 2u;
        const uint64_t w1 = wo + (uint64_t) D * (uint64_t) D * 2u;
        const uint64_t w2 = w1 + (uint64_t) 2 * (uint64_t) I * (uint64_t) D * 2u;

        // Norm 1
        if (!run_1d(cx, "dv_rmsnorm", DvNormArgsH{a.x, a.n1[(size_t) l], a.xn, D, a.eps}, (uint32_t) N, 1, 256, 1, err))
            return false;

        // QKV projection + bias + 2D RoPE in row chunks of rb
        for (int r0 = 0; r0 < N; r0 += rb) {
            const int rn = std::min(rb, N - r0);
            if (!launch_gemm(cx, a.xn + (uint64_t) r0 * (uint64_t) D * 2u, wqkv, a.y, rn, 3 * D, D, 3 * D, err))
                return false;
            if (!run_1d(cx, "dv_qkv_rope",
                        DvQkvRopeArgsH{a.y, a.bqkv[(size_t) l], a.inv_freq, a.qkv, r0, a.gw, a.heads, a.hd},
                        (uint32_t) rn, 1, 256, 1, err))
                return false;
        }

        // Full bidirectional attention: QKV [N, 3*D] -> o [N, D]
        if (!run_1d(cx, "dv_attn", DvAttnArgsH{a.qkv, a.o, N, a.heads, a.hd, a.scale}, (uint32_t) N,
                    (uint32_t) a.heads, (uint32_t) a.hd, 1, err))
            return false;

        // Output projection: x += o @ wo^T + bo
        for (int r0 = 0; r0 < N; r0 += rb) {
            const int rn = std::min(rb, N - r0);
            if (!launch_gemm(cx, a.o + (uint64_t) r0 * (uint64_t) D * 2u, wo, a.y, rn, D, D, D, err)) return false;
            if (!run_1d(cx, "dv_add_rows",
                        DvAddArgsH{a.x + (uint64_t) r0 * (uint64_t) D * 4u, a.y, a.bo[(size_t) l], D, D, 0},
                        (uint32_t) rn, 1, 256, 1, err))
                return false;
        }

        // Norm 2
        if (!run_1d(cx, "dv_rmsnorm", DvNormArgsH{a.x, a.n2[(size_t) l], a.xn, D, a.eps}, (uint32_t) N, 1, 256, 1, err))
            return false;

        // SwiGLU MLP: x += w2(silu(gate) * up)
        for (int r0 = 0; r0 < N; r0 += rb) {
            const int rn = std::min(rb, N - r0);
            if (!launch_gemm(cx, a.xn + (uint64_t) r0 * (uint64_t) D * 2u, w1, a.y, rn, 2 * I, D, 2 * I, err))
                return false;
            if (!run_1d(cx, "dv_silu_mul", DvSiluArgsH{a.y, a.mid, I}, (uint32_t) ((I + 255) / 256), (uint32_t) rn, 256,
                        1, err))
                return false;
            if (!launch_gemm(cx, a.mid, w2, a.y, rn, D, I, D, err)) return false;
            if (!run_1d(cx, "dv_add_rows",
                        DvAddArgsH{a.x + (uint64_t) r0 * (uint64_t) D * 4u, a.y, 0, D, D, 0}, (uint32_t) rn, 1, 256, 1,
                        err))
                return false;
        }
    }

    // 4. Final RMSNorm + 3x3 unfold + 2-layer GELU aligner
    if (!run_1d(cx, "dv_rmsnorm", DvNormArgsH{a.x, a.norm, a.xn, D, a.eps}, (uint32_t) N, 1, 256, 1, err)) return false;
    if (!run_1d(cx, "dv_unfold", DvUnfoldArgsH{a.xn, a.un, a.gh, a.gw, M, D, a.nw}, (uint32_t) a.l, 1, 256, 1, err))
        return false;

    const int al_in = D * M * M;
    const uint64_t al1_w = a.weights + (uint64_t) a.al1_off * 2u;
    const uint64_t al2_w = a.weights + (uint64_t) a.al2_off * 2u;
    const int alb = std::max(1, std::min(a.l, (rb * 3 * D) / std::max(1, a.out)));

    for (int r0 = 0; r0 < a.l; r0 += alb) {
        const int rn = std::min(alb, a.l - r0);
        if (!launch_gemm(cx, a.un + (uint64_t) r0 * (uint64_t) al_in * 2u, al1_w, a.y, rn, a.out, al_in, a.out, err))
            return false;
        if (!run_1d(cx, "dv_bias_act",
                    DvBiasActArgsH{a.y, a.al1_b, a.a16 + (uint64_t) r0 * (uint64_t) a.out * 2u, a.out, 1},
                    (uint32_t) ((a.out + 255) / 256), (uint32_t) rn, 256, 1, err))
            return false;
    }
    for (int r0 = 0; r0 < a.l; r0 += alb) {
        const int rn = std::min(alb, a.l - r0);
        if (!launch_gemm(cx, a.a16 + (uint64_t) r0 * (uint64_t) a.out * 2u, al2_w, a.y, rn, a.out, a.out, a.out, err))
            return false;
        if (!run_1d(cx, "dv_bias_act",
                    DvBiasActArgsH{a.y, a.al2_b, a.outb + (uint64_t) r0 * (uint64_t) a.out * 2u, a.out, 0},
                    (uint32_t) ((a.out + 255) / 256), (uint32_t) rn, 256, 1, err))
            return false;
    }

    cx.flush_runs();
    return true;
}

}  // namespace strata::ds4::vismetal
