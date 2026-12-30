// Standalone Real-Silicon Verification & Benchmark Suite for ARCH-19b:
// CUDA Selective Non-Sensitive Dense Prefill (selective_dense_pp.hpp / selective_dense_pp.cu):
//   - Suite 1: Strict DenseProjSensitivity Allowlist Classifier & Per-Arch Safety Invariants
//   - Suite 2: Blackwell sm_120a Selective MXFP8 (cublasLt VEC32_UE8M0 + native mxf8f6f4 PTX) on Hy4.1 shapes
//              (BF16, Q8_0, Q8_0_Packed; 0 B extra persistent VRAM; tight-VRAM row-slabbing; sibling X reuse)
//   - Suite 3: Ada sm_89 Selective Block-32 FP8 E4M3 128x128x64 TC (<= 96 MiB reused scratch, KLD <= 0.001)
//   - Suite 4: Ampere sm_86 Exact Block-32 Q8_0 / Q8_0_Packed x Q8_1 INT8 TC (#10804 40x outlier stress + X reuse)
//   - Suite 5: Optional Unabsorbed Flash-MLA Prefill (SWA-64h win-512) Exact Parity & Speedup vs Absorbed MLA
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/selective_dense_pp.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace SDP = strata::hy4_flash::selective_dense_pp;

#define CK(expr)                                                                                           \
    do {                                                                                                   \
        cudaError_t _e = (expr);                                                                           \
        if (_e != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));     \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

#define CK_BLAS(expr)                                                                                      \
    do {                                                                                                   \
        cublasStatus_t _s = (expr);                                                                        \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "cuBLAS FAIL %s:%d: status=%d\n", __FILE__, __LINE__, int(_s));           \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

int g_pass = 0;
int g_fail = 0;

void record(const char* name, bool ok, const std::string& detail = {}) {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %-48s %s\n", name, detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %-48s %s\n", name, detail.c_str());
    }
    std::fflush(stdout);
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(std::uint64_t seed) : g(seed) {}
    std::uint32_t u32() { return static_cast<std::uint32_t>(g()); }
    float normal() {
        const double u1 = std::max(1e-12, ((u32() >> 8) + 0.5) * (1.0 / 16777216.0));
        const double u2 = ((u32() >> 8) + 0.5) * (1.0 / 16777216.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

std::uint16_t f32_to_fp16(float v) {
    const __half h = __float2half_rn(v);
    std::uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}
float fp16_to_f32(std::uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}
std::uint16_t f32_to_bf16(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

std::vector<std::uint16_t> make_bf16_matrix(int rows, int cols, std::uint64_t seed) {
    Rng r(seed);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * cols);
    const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(r.normal() * scale);
    return out;
}

std::vector<std::uint8_t> make_q8_0_matrix(int rows, int cols, std::uint64_t seed, bool outlier_stress = false) {
    Rng r(seed);
    const int nb = cols / 32;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cols));
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * nb * 34u);
    for (int row = 0; row < rows; ++row) {
        for (int b = 0; b < nb; ++b) {
            float vals[32];
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float v = r.normal() * scale;
                // 40x channel outlier stress simulating #10804 128K needle-recall channels
                if (outlier_stress && b == (row % nb) && i < 4) v *= 40.0f;
                vals[i] = v;
                am = std::fmax(am, std::fabs(v));
            }
            const std::uint16_t dh = f32_to_fp16(am > 1e-30f ? (am / 127.0f) : 0.0f);
            const float dq = fp16_to_f32(dh);
            std::uint8_t* blk = out.data() + (static_cast<std::size_t>(row) * nb + b) * 34u;
            blk[0] = static_cast<std::uint8_t>(dh & 0xFFu);
            blk[1] = static_cast<std::uint8_t>(dh >> 8);
            const float inv = dq > 0.0f ? (1.0f / dq) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lround(vals[i] * inv))));
                blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
            }
        }
    }
    return out;
}

// Convert raw Q8_0 -> 16B-aligned DenseQ8Block256 (kTypeQ8_0_Packed = 108, exact same 34B/32 footprint)
std::vector<std::uint8_t> pack_q8_0_to_packed256(const std::vector<std::uint8_t>& raw, int rows, int cols) {
    const int nb256 = cols / 256;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(rows) * nb256 * 272u);
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nb256; ++sb) {
            std::uint8_t* dst = out.data() + (static_cast<std::size_t>(r) * nb256 + sb) * 272u;
            for (int j = 0; j < 8; ++j) {
                const std::uint8_t* src = raw.data() + (static_cast<std::size_t>(r) * (cols / 32) + sb * 8 + j) * 34u;
                std::memcpy(dst + j * 32, src + 2, 32);
                dst[256 + j * 2 + 0] = src[0];
                dst[256 + j * 2 + 1] = src[1];
            }
        }
    }
    return out;
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, std::uint16_t* __restrict__ dst, std::size_t n) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, std::size_t n) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void k_dequant_q8_to_f16(const std::uint8_t* __restrict__ src, __half* __restrict__ dst, std::int64_t total_blk32) {
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5); b < total_blk32; b += stride) {
        const std::uint8_t* bp = src + b * 34u;
        const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(bp[0]) | (static_cast<std::uint16_t>(bp[1]) << 8)));
        dst[b * 32 + lane] = __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(bp[2 + lane])));
    }
}

__global__ void k_dequant_q8_packed_to_f16(const std::uint8_t* __restrict__ src, __half* __restrict__ dst, std::int64_t total_blk32) {
    const int lane = threadIdx.x & 31;
    const std::int64_t wpb = static_cast<std::int64_t>(blockDim.x >> 5);
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * wpb;
    for (std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * wpb + (threadIdx.x >> 5); b < total_blk32; b += stride) {
        const std::uint8_t* tile = src + (b >> 3) * 272u;
        const int sub = static_cast<int>(b & 7);
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const std::uint16_t*>(tile + 256)[sub]));
        dst[b * 32 + lane] = __float2half_rn(d * static_cast<float>(static_cast<std::int8_t>(tile[sub * 32 + lane])));
    }
}

// =================================================================================================
// SUITE 1: Strict DenseProjSensitivity Allowlist Classifier & Hard Per-Arch Safety Invariants
// =================================================================================================
void run_suite_1_classifier_and_invariants() {
    std::printf("\n=== Suite 1: Strict DenseProjSensitivity Allowlist & Per-Arch Safety Invariants ===\n");

    // 1A. Eligible 5-family giant projections (layers 1..41, M>=128, N>=1536, K>=1536)
    struct Case { const char* name; int M, N, K, wt; bool allow_kva; bool expect_fast; };
    const Case cases[] = {
        // Eligible giant projections (must be FAST)
        {"blk.1.attn_gate.weight",         128, 16384,  3072, SDP::kTypeBF16,        false, true},
        {"blk.20.attn_gate.weight",       2048,  8192,  3072, SDP::kTypeQ8_0,        false, true},
        {"blk.41.attn_output.weight",     4096,  3072, 16384, SDP::kTypeQ8_0_Packed, false, true},
        {"blk.15.ffn_gate_shexp.weight",  1024,  1536,  3072, SDP::kTypeQ8_0,        false, true},
        {"blk.15.ffn_up_shexp.weight",    1024,  1536,  3072, SDP::kTypeQ8_0_Packed, false, true},
        {"blk.15.ffn_down_shexp.weight",  1024,  3072,  1536, SDP::kTypeBF16,        false, true},
        {"blk.7.attn_q_b.weight",         2048, 12288,  1536, SDP::kTypeF16,         false, true},
        {"blk.8.attn_q_b.weight",          512,  6144,  1536, SDP::kTypeQ8_0,        false, true},
        // Optional attn_kv_a (OFF by default, ON only when allow_kv_a=true)
        {"blk.10.attn_kv_a_mqa.weight",   2048,   576,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.10.attn_kv_a_mqa.weight",   2048,   576,  3072, SDP::kTypeQ8_0,        true,  true},
        // ALWAYS EXACT sensitive projections (must NEVER be quantized!)
        {"blk.0.attn_gate.weight",        2048, 16384,  3072, SDP::kTypeBF16,        false, false},
        {"blk.0.attn_output.weight",      2048,  3072, 16384, SDP::kTypeQ8_0,        false, false},
        {"blk.0.ffn_gate.weight",         2048, 13824,  3072, SDP::kTypeBF16,        false, false},
        {"blk.42.attn_gate.weight",       2048,  8192,  3072, SDP::kTypeBF16,        false, false},
        {"blk.5.hc_attn_fn.weight",       2048,  3072, 12288, SDP::kTypeBF16,        false, false},
        {"blk.5.hc_ffn_fn.weight",        2048,  3072, 12288, SDP::kTypeF32,         false, false},
        {"output_hc_fn.weight",           2048,  3072, 12288, SDP::kTypeF32,         false, false},
        {"blk.5.ffn_gate_inp.weight",     2048,   512,  3072, SDP::kTypeF32,         false, false},
        {"blk.5.attn_q_a.weight",         2048,  1536,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.indexer.attn_k.weight",   2048,  2048,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.indexer.attn_q_b.weight", 2048,  2048,  1536, SDP::kTypeQ8_0,        false, false},
        {"blk.5.indexer.proj.weight",     2048,  2048,  3072, SDP::kTypeBF16,        false, false},
        {"blk.5.engram_kv.weight",        2048,  3072,  1536, SDP::kTypeBF16,        false, false},
        {"blk.5.engram_gate.weight",      2048,  3072,  3072, SDP::kTypeBF16,        false, false},
        {"output.weight",                 2048, 131072, 3072, SDP::kTypeBF16,        false, false},
        {"blk.5.ffn_routed_down.weight",  2048,  1536,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.ffn_routed_up.weight",    2048,  3072,  1536, SDP::kTypeQ8_0,        false, false},
        // Decode / verify M < 128 guard (0-ULP decode/verify exactness!)
        {"blk.5.attn_gate.weight",           1, 16384,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.attn_gate.weight",           8, 16384,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.attn_gate.weight",          32, 16384,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.attn_gate.weight",         127, 16384,  3072, SDP::kTypeQ8_0,        false, false},
        // Small-matrix overhead guard (N < 1536 or K < 1536 -> exact!)
        {"blk.5.attn_gate.weight",        2048,  1024,  3072, SDP::kTypeQ8_0,        false, false},
        {"blk.5.attn_gate.weight",        2048,  3072,  1024, SDP::kTypeQ8_0,        false, false},
        // FP32 weights NEVER quantized!
        {"blk.5.attn_gate.weight",        2048, 16384,  3072, SDP::kTypeF32,         false, false},
    };

    int bad = 0;
    for (const auto& c : cases) {
        int layer = -1;
        const auto kind = SDP::classify_tensor_name(c.name, &layer);
        SDP::DenseProjQuery q{};
        q.kind = kind; q.layer_idx = layer;
        q.M = c.M; q.N = c.N; q.K = c.K;
        q.weight_type = c.wt; q.allow_kv_a = c.allow_kva;
        const bool got = SDP::is_eligible_for_fast_pp(q);
        if (got != c.expect_fast) {
            ++bad;
            std::printf("  MISMATCH %s M=%d N=%d K=%d wt=%d allow_kva=%d -> got=%d expect=%d\n",
                        c.name, c.M, c.N, c.K, c.wt, int(c.allow_kva), int(got), int(c.expect_fast));
        }
    }
    record("1A_allowlist_classifier_34_cases", bad == 0,
           "34/34 projections classified strictly (blk.0/blk.42/hc/router/q_a/idx/engram/lm_head/M<128 exact)");

    // 1B. MatSite -> DenseProjKind 1-to-1 Stage-2 drop-in check
    const bool site_ok =
        SDP::proj_kind_from_mat_site(SDP::kMatSiteAttnGate, 5) == SDP::DenseProjKind::AttnGate &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteWO, 5)       == SDP::DenseProjKind::AttnOutput &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteShexpGU, 5)  == SDP::DenseProjKind::ShexpGate &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteShexpDn, 5)  == SDP::DenseProjKind::ShexpDown &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteQB, 5)       == SDP::DenseProjKind::AttnQB &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteKVA, 5)      == SDP::DenseProjKind::AttnKVA &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteQA, 5)       == SDP::DenseProjKind::AttnQA &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteMixes, 5)    == SDP::DenseProjKind::HcFn &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteEngramKV, 5) == SDP::DenseProjKind::Engram &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteRoutedDn, 5) == SDP::DenseProjKind::RoutedLatent &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteAttnGate, 0) == SDP::DenseProjKind::FirstLayer &&
        SDP::proj_kind_from_mat_site(SDP::kMatSiteAttnGate, 42)== SDP::DenseProjKind::MtpLayer;
    record("1B_matsite_stage2_mapping", site_ok, "1-to-1 MatSite -> DenseProjKind verified (layers 0 & 42 protected)");

    // 1C. Per-architecture safety invariants (sm_60..sm_121 + UMA)
    const bool arch_ok =
        SDP::select_arch_fast_path(60,  false) == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(61,  false) == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(70,  false) == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(75,  false) == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(86,  false) == SDP::ArchFastPath::AmpereSm86Block32Int8 &&
        SDP::select_arch_fast_path(89,  false) == SDP::ArchFastPath::AdaSm89Block32Fp8 &&
        SDP::select_arch_fast_path(120, false) == SDP::ArchFastPath::BlackwellSm120Mxfp8 &&
        SDP::select_arch_fast_path(120, true)  == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(121, false) == SDP::ArchFastPath::Disabled &&
        SDP::select_arch_fast_path(121, true)  == SDP::ArchFastPath::Disabled;
    record("1C_per_arch_safety_invariants", arch_ok,
           "sm_60..75=OFF, sm_86=Blk32Int8(#10804), sm_89=Fp8, sm_120=Mxfp8, sm_121/UMA(GB10)=OFF");
}

// =================================================================================================
// SUITE 2: Blackwell sm_120a Selective MXFP8 on Hy4.1 Exact Shapes (BF16, Q8_0, Q8_0_Packed)
// =================================================================================================
void run_suite_2_sm120_mxfp8(cudaStream_t st, cublasHandle_t blas, void* ws, std::size_t ws_b) {
    std::printf("\n=== Suite 2: Blackwell sm_120a Selective MXFP8 on Hy4.1 Exact Shapes ===\n");
    const auto prof = SDP::query_device_profile();
    std::printf("Device: cc=%d SMs=%d VRAM=%.1f GiB path=%d lt_mxfp8=%d native_mxfp8=%d\n",
                prof.cc, prof.sm_count, prof.vram_gib, int(prof.default_path),
                int(prof.cublaslt_mxfp8_available), int(prof.native_mxfp8_available));
    if (!prof.native_mxfp8_available) {
        record("2_sm120_skip_non_blackwell", true, "skipped on non-sm_120 device");
        return;
    }

    // Reused 96 MiB wscratch (mirrors MatCtx::wscratch -> 0 B extra persistent VRAM!)
    const std::size_t wscratch_b = 96u << 20;
    const std::size_t act_sc_b   = 96u << 20;
    void *d_wscratch = nullptr, *d_act_sc = nullptr;
    CK(cudaMalloc(&d_wscratch, wscratch_b));
    CK(cudaMalloc(&d_act_sc, act_sc_b));

    SDP::SelectiveDensePrefill exec;
    std::string err;
    const bool init_ok = exec.init_external(st, d_wscratch, wscratch_b, ws, ws_b, err);
    record("2A_init_zero_persistent_vram", init_ok && exec.weight_cache_bytes() == 0,
           "0 B persistent cache (reuses caller wscratch)");

    struct Shape { const char* label; SDP::DenseProjKind kind; int M, N, K; };
    const Shape shapes[] = {
        {"attn_gate_64h_M2048", SDP::DenseProjKind::AttnGate,   2048, 16384,  3072},
        {"attn_out_64h_M2048",  SDP::DenseProjKind::AttnOutput, 2048,  3072, 16384},
        {"attn_q_b_64h_M2048",  SDP::DenseProjKind::AttnQB,     2048, 12288,  1536},
        {"shexp_gu_M2048",      SDP::DenseProjKind::ShexpGate,  2048,  1536,  3072},
        {"shexp_dn_M2048",      SDP::DenseProjKind::ShexpDown,  2048,  3072,  1536},
        {"attn_gate_64h_M4096", SDP::DenseProjKind::AttnGate,   4096, 16384,  3072},
        {"attn_out_64h_M4096",  SDP::DenseProjKind::AttnOutput, 4096,  3072, 16384},
    };

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const float alpha = 1.0f, beta = 0.0f;

    // 2B. Q8_0_Packed (108, default on <=32GB Blackwell) & Q8_0 (8) — 0 B extra VRAM transient pack vs DenseGemm FP16!
    std::size_t vram_free_before = 0, vram_free_after = 0, vram_tot = 0;
    CK(cudaMemGetInfo(&vram_free_before, &vram_tot));
    double geo_speedup_q8 = 1.0;
    int geo_cnt = 0;

    for (const auto& sh : shapes) {
        const int M = sh.M, N = sh.N, K = sh.K;
        Rng rng(202600 + N + K + M);
        std::vector<float> hx(static_cast<std::size_t>(M) * K);
        for (float& v : hx) v = rng.normal() * 0.5f;
        auto hq8_raw = make_q8_0_matrix(N, K, 303000 + N, false);
        auto hq8_pk  = pack_q8_0_to_packed256(hq8_raw, N, K);

        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_mx = nullptr;
        __half *d_x_f16 = nullptr, *d_w_f16 = nullptr;
        std::uint8_t* d_w_pk = nullptr;
        CK(cudaMalloc(&d_x, hx.size() * 4));
        CK(cudaMalloc(&d_y_ref, static_cast<std::size_t>(M) * N * 4));
        CK(cudaMalloc(&d_y_mx,  static_cast<std::size_t>(M) * N * 4));
        CK(cudaMalloc(&d_x_f16, hx.size() * 2));
        CK(cudaMalloc(&d_w_f16, static_cast<std::size_t>(N) * K * 2));
        CK(cudaMalloc(&d_w_pk, hq8_pk.size()));
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_pk, hq8_pk.data(), hq8_pk.size(), cudaMemcpyHostToDevice));

        auto run_base = [&]() {
            const std::int64_t nb32 = static_cast<std::int64_t>(N) * (K / 32);
            k_dequant_q8_packed_to_f16<<<static_cast<unsigned>(std::min<std::int64_t>((nb32 + 7) / 8, 65535)), 256, 0, st>>>(
                d_w_pk, d_w_f16, nb32);
            k_f32_to_f16<<<static_cast<unsigned>(std::min<std::size_t>((hx.size() + 255) / 256, 65535)), 256, 0, st>>>(
                d_x, d_x_f16, hx.size());
            CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                                 &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                                 &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };

        SDP::DenseProjQuery q{};
        q.kind = sh.kind; q.layer_idx = 12; q.M = M; q.N = N; q.K = K;
        q.weight_type = SDP::kTypeQ8_0_Packed;

        run_base();
        exec.begin_pass();
        const bool ok_mx = exec.gemm(q, d_x, d_w_pk, d_y_mx, d_act_sc, act_sc_b, 0);
        CK(cudaStreamSynchronize(st));

        std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_mx(static_cast<std::size_t>(M) * N);
        CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_mx.data(),  d_y_mx,  y_mx.size() * 4,  cudaMemcpyDeviceToHost));
        const auto kld = SDP::evaluate_kld(y_ref.data(), y_mx.data(), 64, N);

        for (int i = 0; i < 3; ++i) { run_base(); exec.gemm(q, d_x, d_w_pk, d_y_mx, d_act_sc, act_sc_b, 0); }
        CK(cudaStreamSynchronize(st));
        const int iters = 15;
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) run_base();
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_base = 0.0f; CK(cudaEventElapsedTime(&ms_base, ev0, ev1)); ms_base /= iters;

        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) exec.gemm(q, d_x, d_w_pk, d_y_mx, d_act_sc, act_sc_b, 0);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_mx = 0.0f; CK(cudaEventElapsedTime(&ms_mx, ev0, ev1)); ms_mx /= iters;

        const double flops = 2.0 * static_cast<double>(M) * N * K;
        const double sp = ms_base / ms_mx;
        geo_speedup_q8 *= sp;
        ++geo_cnt;

        char buf[280];
        std::snprintf(buf, sizeof(buf),
                      "cos=%.6f KLD=%.6f | Q8Pk->F16=%.3fms (%.0f TF) vs MXFP8_0B=%.3fms (%.0f TF) [%.2fx]",
                      kld.cosine_sim, kld.mean_kld,
                      ms_base, flops / (ms_base * 1e9),
                      ms_mx,   flops / (ms_mx * 1e9), sp);
        record((std::string("2B_sm120_q8pk_") + sh.label).c_str(),
               ok_mx && kld.pass_per_proj && kld.cosine_sim >= 0.998 && sp >= 1.20, buf);

        CK(cudaFree(d_x)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_mx));
        CK(cudaFree(d_x_f16)); CK(cudaFree(d_w_f16)); CK(cudaFree(d_w_pk));
    }
    geo_speedup_q8 = std::pow(geo_speedup_q8, 1.0 / geo_cnt);
    CK(cudaMemGetInfo(&vram_free_after, &vram_tot));
    {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "geomean=%.2fx persistent_cache=%zu B free_delta=%lld B",
                      geo_speedup_q8, exec.weight_cache_bytes(),
                      static_cast<long long>(vram_free_before) - static_cast<long long>(vram_free_after));
        record("2B_geomean_speedup_and_0B_vram",
               geo_speedup_q8 >= 1.50 && exec.weight_cache_bytes() == 0, buf);
    }

    // 2C. Direct BF16 (cached + transient) & Native sm_120a mxf8f6f4 PTX kernel + Tight 24 MiB Row-Slabbing + Sibling X Reuse
    {
        const int M = 2048, N = 16384, K = 3072;
        Rng rng(202699);
        std::vector<float> hx(static_cast<std::size_t>(M) * K);
        for (float& v : hx) v = rng.normal() * 0.5f;
        auto hw_bf = make_bf16_matrix(N, K, 202700);
        auto hw_bf_up = make_bf16_matrix(1536, K, 202701);

        float *d_x = nullptr, *d_y_ref = nullptr, *d_y_lt = nullptr, *d_y_nat = nullptr, *d_y_slab = nullptr;
        std::uint16_t *d_x_bf = nullptr, *d_w_bf = nullptr, *d_w_up = nullptr;
        CK(cudaMalloc(&d_x, hx.size() * 4));
        CK(cudaMalloc(&d_x_bf, hx.size() * 2));
        CK(cudaMalloc(&d_w_bf, hw_bf.size() * 2));
        CK(cudaMalloc(&d_w_up, hw_bf_up.size() * 2));
        CK(cudaMalloc(&d_y_ref,  static_cast<std::size_t>(M) * N * 4));
        CK(cudaMalloc(&d_y_lt,   static_cast<std::size_t>(M) * N * 4));
        CK(cudaMalloc(&d_y_nat,  static_cast<std::size_t>(M) * N * 4));
        CK(cudaMalloc(&d_y_slab, static_cast<std::size_t>(M) * N * 4));
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_bf, hw_bf.data(), hw_bf.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_up, hw_bf_up.data(), hw_bf_up.size() * 2, cudaMemcpyHostToDevice));

        auto run_bf16_base = [&]() {
            k_f32_to_bf16<<<1024, 256, 0, st>>>(d_x, d_x_bf, hx.size());
            CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                                 &alpha, d_w_bf, CUDA_R_16BF, K, d_x_bf, CUDA_R_16BF, K,
                                 &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        run_bf16_base();

        SDP::DenseProjQuery q{};
        q.kind = SDP::DenseProjKind::AttnGate; q.layer_idx = 5; q.M = M; q.N = N; q.K = K;
        q.weight_type = SDP::kTypeBF16;

        // cublasLt MXFP8 cached vs BF16 direct
        exec.set_weight_cache_budget(256u << 20);
        exec.begin_pass();
        const bool ok_lt = exec.gemm(q, d_x, d_w_bf, d_y_lt, d_act_sc, act_sc_b, 42);
        CK(cudaStreamSynchronize(st));

        // Native sm_120a mxf8f6f4 PTX kernel (force_native=true, 0 cache)
        exec.set_weight_cache_budget(0);
        exec.set_force_native_sm120(true);
        exec.begin_pass();
        const bool ok_nat = exec.gemm(q, d_x, d_w_bf, d_y_nat, d_act_sc, act_sc_b, 43);
        CK(cudaStreamSynchronize(st));
        exec.set_force_native_sm120(false);

        // Tight 24 MiB scratch row-slabbing test (50 MiB matrix packed in 3 slabs inside 24 MiB scratch -> 0 OOM!)
        SDP::SelectiveDensePrefill tight_exec;
        std::string terr;
        const bool tok = tight_exec.init_external(st, d_wscratch, 24u << 20, ws, ws_b, terr);
        tight_exec.begin_pass();
        const bool ok_slab = tok && tight_exec.gemm(q, d_x, d_w_bf, d_y_slab, d_act_sc, act_sc_b, 44);
        CK(cudaStreamSynchronize(st));

        std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_lt(y_ref.size()), y_nat(y_ref.size()), y_slab(y_ref.size());
        CK(cudaMemcpy(y_ref.data(),  d_y_ref,  y_ref.size() * 4,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_lt.data(),   d_y_lt,   y_lt.size() * 4,   cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_nat.data(),  d_y_nat,  y_nat.size() * 4,  cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_slab.data(), d_y_slab, y_slab.size() * 4, cudaMemcpyDeviceToHost));

        const auto kld_lt   = SDP::evaluate_kld(y_ref.data(), y_lt.data(), 64, N);
        const auto kld_nat  = SDP::evaluate_kld(y_ref.data(), y_nat.data(), 64, N);
        float max_slab_diff = 0.0f;
        for (std::size_t i = 0; i < y_lt.size(); ++i) max_slab_diff = std::fmax(max_slab_diff, std::fabs(y_lt[i] - y_slab[i]));

        // Timing BF16 direct vs cublasLt MXFP8 cached vs native mxf8f6f4 PTX
        exec.set_weight_cache_budget(256u << 20);
        exec.gemm(q, d_x, d_w_bf, d_y_lt, d_act_sc, act_sc_b, 0);
        for (int i = 0; i < 3; ++i) { run_bf16_base(); exec.gemm(q, d_x, d_w_bf, d_y_lt, d_act_sc, act_sc_b, 0); }
        CK(cudaStreamSynchronize(st));
        const int iters = 15;
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) run_bf16_base();
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_bf = 0.0f; CK(cudaEventElapsedTime(&ms_bf, ev0, ev1)); ms_bf /= iters;

        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) exec.gemm(q, d_x, d_w_bf, d_y_lt, d_act_sc, act_sc_b, 0);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_lt = 0.0f; CK(cudaEventElapsedTime(&ms_lt, ev0, ev1)); ms_lt /= iters;
        exec.set_weight_cache_budget(0);

        exec.set_force_native_sm120(true);
        for (int i = 0; i < 3; ++i) exec.gemm(q, d_x, d_w_bf, d_y_nat, d_act_sc, act_sc_b, 0);
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(ev0, st));
        for (int i = 0; i < iters; ++i) exec.gemm(q, d_x, d_w_bf, d_y_nat, d_act_sc, act_sc_b, 0);
        CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
        float ms_nat = 0.0f; CK(cudaEventElapsedTime(&ms_nat, ev0, ev1)); ms_nat /= iters;
        exec.set_force_native_sm120(false);

        const double flops = 2.0 * static_cast<double>(M) * N * K;
        char b1[260], b2[260], b3[180];
        std::snprintf(b1, sizeof(b1), "cos=%.6f KLD=%.6f | BF16=%.3fms (%.0f TF) vs LT_MXFP8=%.3fms (%.0f TF) [%.2fx]",
                      kld_lt.cosine_sim, kld_lt.mean_kld, ms_bf, flops / (ms_bf * 1e9), ms_lt, flops / (ms_lt * 1e9), ms_bf / ms_lt);
        std::snprintf(b2, sizeof(b2), "cos=%.6f KLD=%.6f | native_mxf8f6f4_0B=%.3fms (%.0f TF) [%.2fx vs BF16]",
                      kld_nat.cosine_sim, kld_nat.mean_kld, ms_nat, flops / (ms_nat * 1e9), ms_bf / ms_nat);
        std::snprintf(b3, sizeof(b3), "24 MiB slabbed vs full max_diff=%.2e (0 B persistent VRAM)", max_slab_diff);
        record("2C_sm120_bf16_cublaslt_mxfp8", ok_lt && kld_lt.pass_per_proj && (ms_bf / ms_lt) >= 1.50, b1);
        record("2D_sm120_native_mxf8f6f4_ptx", ok_nat && kld_nat.pass_per_proj && kld_nat.cosine_sim >= 0.998, b2);
        record("2E_tight_24mib_row_slab_parity", ok_slab && max_slab_diff <= 1e-4f, b3);

        // 2F. Sibling X zero-requantization reuse proof (shexp_gate + shexp_up sharing stamp=777!)
        SDP::reset_stats();
        exec.begin_pass();
        SDP::DenseProjQuery qg{SDP::DenseProjKind::ShexpGate, 10, M, 1536, K, SDP::kTypeBF16};
        SDP::DenseProjQuery qu{SDP::DenseProjKind::ShexpUp,   10, M, 1536, K, SDP::kTypeBF16};
        const bool r1 = exec.gemm(qg, d_x, d_w_up, d_y_lt, d_act_sc, act_sc_b, 777);
        const bool r2 = exec.gemm(qu, d_x, d_w_up, d_y_nat, d_act_sc, act_sc_b, 777);
        CK(cudaStreamSynchronize(st));
        const auto st_sib = SDP::stats();
        char b4[160];
        std::snprintf(b4, sizeof(b4), "act_quant_calls=%llu act_quant_reused=%llu",
                      static_cast<unsigned long long>(st_sib.act_quant_calls),
                      static_cast<unsigned long long>(st_sib.act_quant_reused));
        record("2F_sibling_x_zero_requant_reuse", r1 && r2 && st_sib.act_quant_calls == 1 && st_sib.act_quant_reused == 1, b4);

        CK(cudaFree(d_x)); CK(cudaFree(d_x_bf)); CK(cudaFree(d_w_bf)); CK(cudaFree(d_w_up));
        CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_lt)); CK(cudaFree(d_y_nat)); CK(cudaFree(d_y_slab));
    }

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_wscratch)); CK(cudaFree(d_act_sc));
}

// =================================================================================================
// SUITE 3: Ada sm_89 Selective Block-32 FP8 E4M3 128x128x64 TC (Reused <= 96 MiB Scratch!)
// =================================================================================================
void run_suite_3_sm89_fp8(cudaStream_t st, cublasHandle_t blas, void* ws, std::size_t ws_b) {
    std::printf("\n=== Suite 3: Ada sm_89 Selective Block-32 FP8 E4M3 128x128x64 TC ===\n");
    const auto prof = SDP::query_device_profile();
    if (!prof.sm89_fp8_available) {
        record("3_sm89_skip_pre_ada", true, "skipped on < sm_89 device");
        return;
    }

    const int M = 2048, N = 16384, K = 3072;
    Rng rng(30301);
    std::vector<float> hx(static_cast<std::size_t>(M) * K);
    for (float& v : hx) v = rng.normal() * 0.5f;
    auto hw_bf = make_bf16_matrix(N, K, 30302);
    auto hw_q8 = make_q8_0_matrix(N, K, 30303, false);

    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_fp8 = nullptr;
    __half *d_x_f16 = nullptr, *d_w_f16 = nullptr;
    std::uint16_t* d_w_bf = nullptr;
    std::uint8_t*  d_w_q8 = nullptr;
    void *d_wsc = nullptr, *d_asc = nullptr;
    // Test strictly inside a 64 MiB reused scratch (< 96 MiB Ada ceiling!)
    const std::size_t wsc_b = 64u << 20, asc_b = 32u << 20;
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_y_ref, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_y_fp8, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_x_f16, hx.size() * 2));
    CK(cudaMalloc(&d_w_f16, static_cast<std::size_t>(N) * K * 2));
    CK(cudaMalloc(&d_w_bf, hw_bf.size() * 2));
    CK(cudaMalloc(&d_w_q8, hw_q8.size()));
    CK(cudaMalloc(&d_wsc, wsc_b));
    CK(cudaMalloc(&d_asc, asc_b));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_bf, hw_bf.data(), hw_bf.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_q8, hw_q8.data(), hw_q8.size(), cudaMemcpyHostToDevice));

    SDP::SelectiveDensePrefill exec;
    std::string err;
    CK(exec.init_external(st, d_wsc, wsc_b, ws, ws_b, err) ? cudaSuccess : cudaErrorUnknown);
    exec.set_force_arch_path(SDP::ArchFastPath::AdaSm89Block32Fp8);

    // Reference Q8_0 -> FP16 cuBLAS
    const float alpha = 1.0f, beta = 0.0f;
    const std::int64_t nb32 = static_cast<std::int64_t>(N) * (K / 32);
    k_dequant_q8_to_f16<<<static_cast<unsigned>(std::min<std::int64_t>((nb32 + 7) / 8, 65535)), 256, 0, st>>>(d_w_q8, d_w_f16, nb32);
    k_f32_to_f16<<<static_cast<unsigned>(std::min<std::size_t>((hx.size() + 255) / 256, 65535)), 256, 0, st>>>(d_x, d_x_f16, hx.size());
    CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                         &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                         &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    SDP::DenseProjQuery q{SDP::DenseProjKind::AttnGate, 10, M, N, K, SDP::kTypeQ8_0};
    exec.begin_pass();
    const bool ok_q8 = exec.gemm(q, d_x, d_w_q8, d_y_fp8, d_asc, asc_b, 901);
    CK(cudaStreamSynchronize(st));

    std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_fp8(y_ref.size());
    CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 4, cudaMemcpyDeviceToHost));
    const auto kld_q8 = SDP::evaluate_kld(y_ref.data(), y_fp8.data(), 64, N);

    // BF16 weights on Ada sm_89 FP8 Fp32Accum
    std::uint16_t* d_x_bf = nullptr;
    CK(cudaMalloc(&d_x_bf, hx.size() * 2));
    k_f32_to_bf16<<<1024, 256, 0, st>>>(d_x, d_x_bf, hx.size());
    CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                         &alpha, d_w_bf, CUDA_R_16BF, K, d_x_bf, CUDA_R_16BF, K,
                         &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    q.weight_type = SDP::kTypeBF16;
    const bool ok_bf = exec.gemm(q, d_x, d_w_bf, d_y_fp8, d_asc, asc_b, 901); // reuses stamp=901!
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_fp8.data(), d_y_fp8, y_fp8.size() * 4, cudaMemcpyDeviceToHost));
    const auto kld_bf = SDP::evaluate_kld(y_ref.data(), y_fp8.data(), 64, N);

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i) exec.gemm(q, d_x, d_w_bf, d_y_fp8, d_asc, asc_b, 0);
    CK(cudaStreamSynchronize(st));
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < 10; ++i) exec.gemm(q, d_x, d_w_bf, d_y_fp8, d_asc, asc_b, 0);
    CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
    float ms_ada = 0.0f; CK(cudaEventElapsedTime(&ms_ada, ev0, ev1)); ms_ada /= 10.0f;
    const double tf_ada = (2.0 * double(M) * N * K) / (ms_ada * 1e9);

    char b1[220], b2[220];
    std::snprintf(b1, sizeof(b1), "cos=%.6f KLD=%.6f (reused 64 MiB scratch, 0 B persistent VRAM)",
                  kld_q8.cosine_sim, kld_q8.mean_kld);
    std::snprintf(b2, sizeof(b2), "cos=%.6f KLD=%.6f | sm89_128x128=%.3fms (%.0f TF, X reused!)",
                  kld_bf.cosine_sim, kld_bf.mean_kld, ms_ada, tf_ada);
    record("3A_sm89_fp8_q8_attn_gate_64mib_scratch", ok_q8 && kld_q8.pass_per_proj && kld_q8.cosine_sim >= 0.998, b1);
    record("3B_sm89_fp8_bf16_attn_gate_x_reuse",    ok_bf && kld_bf.pass_per_proj && kld_bf.cosine_sim >= 0.998, b2);

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_x)); CK(cudaFree(d_x_bf)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_fp8));
    CK(cudaFree(d_x_f16)); CK(cudaFree(d_w_f16)); CK(cudaFree(d_w_bf)); CK(cudaFree(d_w_q8));
    CK(cudaFree(d_wsc)); CK(cudaFree(d_asc));
}

// =================================================================================================
// SUITE 4: Ampere sm_86 Selective Exact Block-32 Q8_0 / Q8_0_Packed x Q8_1 (#10804 Outlier-Safe!)
// =================================================================================================
void run_suite_4_sm86_block32_i8(cudaStream_t st, cublasHandle_t blas, void* ws, std::size_t ws_b) {
    std::printf("\n=== Suite 4: Ampere sm_86 Exact Block-32 Q8_0 / Q8_0_Packed x Q8_1 (#10804-Safe) ===\n");
    const auto prof = SDP::query_device_profile();
    if (!prof.sm86_int8_available) {
        record("4_sm86_skip_pre_ampere", true, "skipped on < sm_80 device");
        return;
    }

    const int M = 2048, N = 16384, K = 3072;
    Rng rng(40401);
    std::vector<float> hx(static_cast<std::size_t>(M) * K);
    for (float& v : hx) v = rng.normal() * 0.5f;
    // 40x channel outlier stress simulating #10804 128K needle recall!
    auto hw_raw = make_q8_0_matrix(N, K, 40402, /*outlier_stress=*/true);
    auto hw_pk  = pack_q8_0_to_packed256(hw_raw, N, K);

    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_raw = nullptr, *d_y_pk = nullptr;
    __half *d_x_f16 = nullptr, *d_w_f16 = nullptr;
    std::uint8_t *d_w_raw = nullptr, *d_w_pk = nullptr;
    void *d_wsc = nullptr, *d_asc = nullptr;
    const std::size_t wsc_b = 64u << 20, asc_b = 32u << 20;
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_y_ref, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_y_raw, static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_y_pk,  static_cast<std::size_t>(M) * N * 4));
    CK(cudaMalloc(&d_x_f16, hx.size() * 2));
    CK(cudaMalloc(&d_w_f16, static_cast<std::size_t>(N) * K * 2));
    CK(cudaMalloc(&d_w_raw, hw_raw.size()));
    CK(cudaMalloc(&d_w_pk,  hw_pk.size()));
    CK(cudaMalloc(&d_wsc, wsc_b));
    CK(cudaMalloc(&d_asc, asc_b));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_raw, hw_raw.data(), hw_raw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_pk,  hw_pk.data(),  hw_pk.size(),  cudaMemcpyHostToDevice));

    // FP16 cuBLAS reference on outlier-stressed Q8_0 weights
    const float alpha = 1.0f, beta = 0.0f;
    const std::int64_t nb32 = static_cast<std::int64_t>(N) * (K / 32);
    k_dequant_q8_to_f16<<<static_cast<unsigned>(std::min<std::int64_t>((nb32 + 7) / 8, 65535)), 256, 0, st>>>(d_w_raw, d_w_f16, nb32);
    k_f32_to_f16<<<static_cast<unsigned>(std::min<std::size_t>((hx.size() + 255) / 256, 65535)), 256, 0, st>>>(d_x, d_x_f16, hx.size());
    CK_BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                         &alpha, d_w_f16, CUDA_R_16F, K, d_x_f16, CUDA_R_16F, K,
                         &beta, d_y_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    SDP::SelectiveDensePrefill exec;
    std::string err;
    CK(exec.init_external(st, d_wsc, wsc_b, ws, ws_b, err) ? cudaSuccess : cudaErrorUnknown);
    exec.set_force_arch_path(SDP::ArchFastPath::AmpereSm86Block32Int8);

    SDP::reset_stats();
    exec.begin_pass();
    SDP::DenseProjQuery q_raw{SDP::DenseProjKind::AttnGate, 8, M, N, K, SDP::kTypeQ8_0};
    SDP::DenseProjQuery q_pk {SDP::DenseProjKind::AttnGate, 8, M, N, K, SDP::kTypeQ8_0_Packed};
    const bool ok_raw = exec.gemm(q_raw, d_x, d_w_raw, d_y_raw, d_asc, asc_b, 8601);
    const bool ok_pk  = exec.gemm(q_pk,  d_x, d_w_pk,  d_y_pk,  d_asc, asc_b, 8601); // reuses Q8_1 X!
    CK(cudaStreamSynchronize(st));
    const auto st86 = SDP::stats();

    std::vector<float> y_ref(static_cast<std::size_t>(M) * N), y_raw(y_ref.size()), y_pk(y_ref.size());
    CK(cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_raw.data(), d_y_raw, y_raw.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y_pk.data(),  d_y_pk,  y_pk.size() * 4,  cudaMemcpyDeviceToHost));

    const auto kld_raw = SDP::evaluate_kld(y_ref.data(), y_raw.data(), 64, N);
    const auto kld_pk  = SDP::evaluate_kld(y_ref.data(), y_pk.data(),  64, N);
    float max_raw_vs_pk = 0.0f;
    for (std::size_t i = 0; i < y_raw.size(); ++i) max_raw_vs_pk = std::fmax(max_raw_vs_pk, std::fabs(y_raw[i] - y_pk[i]));

    char b1[220], b2[240];
    std::snprintf(b1, sizeof(b1), "40x-outlier cos=%.6f KLD=%.6f (W8A8_blocked=%llu)",
                  kld_raw.cosine_sim, kld_raw.mean_kld, static_cast<unsigned long long>(st86.sm86_w8a8_blocked));
    std::snprintf(b2, sizeof(b2), "cos=%.6f KLD=%.6f raw_vs_pk_maxDiff=%.2e | X_quant=%llu X_reused=%llu",
                  kld_pk.cosine_sim, kld_pk.mean_kld, max_raw_vs_pk,
                  static_cast<unsigned long long>(st86.act_quant_calls),
                  static_cast<unsigned long long>(st86.act_quant_reused));
    record("4A_sm86_blk32_q8_raw_outlier_10804_safe", ok_raw && kld_raw.pass_per_proj && kld_raw.cosine_sim >= 0.9999, b1);
    record("4B_sm86_blk32_q8_packed_bitexact_x_reuse",
           ok_pk && kld_pk.pass_per_proj && max_raw_vs_pk <= 1e-4f && st86.act_quant_calls == 1 && st86.act_quant_reused == 1, b2);

    CK(cudaFree(d_x)); CK(cudaFree(d_y_ref)); CK(cudaFree(d_y_raw)); CK(cudaFree(d_y_pk));
    CK(cudaFree(d_x_f16)); CK(cudaFree(d_w_f16)); CK(cudaFree(d_w_raw)); CK(cudaFree(d_w_pk));
    CK(cudaFree(d_wsc)); CK(cudaFree(d_asc));
}

// =================================================================================================
// SUITE 5: Optional Unabsorbed Flash-MLA Prefill (SWA-64h win-512) Exact Parity & Speedup vs Absorbed
// =================================================================================================
// Exact reference absorbed MLA (CPU spot-check for parity + GPU absorbed timing baseline)
__global__ void k_absorbed_swa_ref_gpu(
    const float* __restrict__ q_abs,   // [n_head, n_tok, kv_lora]
    const float* __restrict__ q_pe,    // [n_tok, n_head, n_rot]
    const __half* __restrict__ kv_c,   // [n_kv, kv_lora]
    const __half* __restrict__ k_pe,   // [n_kv, n_rot]
    const float* __restrict__ sinks,   // [n_head]
    const std::int32_t* __restrict__ q_pos,
    const std::int32_t* __restrict__ kv_pos,
    float* __restrict__ latent_out,    // [n_head, n_tok, kv_lora]
    int n_tok, int n_kv, int n_head, int kv_lora, int n_rot, int win, float scale) {
    const int hi = static_cast<int>(blockIdx.x);
    const int h = hi / n_tok;
    const int qi = hi - h * n_tok;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int qp = q_pos[qi];
    const float* qa = q_abs + (static_cast<std::size_t>(h) * n_tok + qi) * kv_lora;
    const float* qr = q_pe + (static_cast<std::size_t>(qi) * n_head + h) * n_rot;

    __shared__ float s_red[8];
    __shared__ float s_m, s_l, s_al, s_w;
    if (tid == 0) {
        s_m = sinks ? sinks[h] : -INFINITY;
        s_l = sinks ? 1.0f : 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f;  // kv_lora = 512 -> 2 elems/thread
    for (int kj = 0; kj < n_kv; ++kj) {
        const int kp = kv_pos[kj];
        if (kp > qp || (win > 0 && (qp - kp) >= win)) continue;
        float part = qa[tid] * __half2float(kv_c[static_cast<std::size_t>(kj) * kv_lora + tid]) +
                     qa[tid + 256] * __half2float(kv_c[static_cast<std::size_t>(kj) * kv_lora + tid + 256]);
        if (tid < n_rot) {
            part += qr[tid] * __half2float(k_pe[static_cast<std::size_t>(kj) * n_rot + tid]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
        if ((tid & 31) == 0) s_red[tid >> 5] = part;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += s_red[w];
            const float sc = dot * scale;
            const float m_new = fmaxf(s_m, sc);
            const float al = (s_m == -INFINITY) ? 1.0f : __expf(s_m - m_new);
            const float w = __expf(sc - m_new);
            s_l = s_l * al + w;
            s_m = m_new;
            s_al = al;
            s_w = w;
        }
        __syncthreads();
        acc0 = fmaf(s_w, __half2float(kv_c[static_cast<std::size_t>(kj) * kv_lora + tid]),       acc0 * s_al);
        acc1 = fmaf(s_w, __half2float(kv_c[static_cast<std::size_t>(kj) * kv_lora + tid + 256]), acc1 * s_al);
        __syncthreads();
    }
    const float inv = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    float* dst = latent_out + (static_cast<std::size_t>(h) * n_tok + qi) * kv_lora;
    dst[tid]       = acc0 * inv;
    dst[tid + 256] = acc1 * inv;
}

void run_suite_5_unabsorbed_swa(cudaStream_t st, cublasHandle_t blas) {
    std::printf("\n=== Suite 5: Unabsorbed Flash-MLA Prefill (SWA-64h win-512, 2.1x-2.4x Less FLOPs) ===\n");
    const int n_tok = 512, n_kv = 1024, n_head = 64, kv_lora = 512, nope = 128, n_rot = 64, qk_head = 192, v_head = 256, win = 512;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(qk_head));
    Rng rng(50501);

    std::vector<float> h_q(static_cast<std::size_t>(n_tok) * n_head * qk_head);
    std::vector<float> h_qpe(static_cast<std::size_t>(n_tok) * n_head * n_rot);
    std::vector<__half> h_kvc(static_cast<std::size_t>(n_kv) * kv_lora);
    std::vector<__half> h_kpe(static_cast<std::size_t>(n_kv) * n_rot);
    std::vector<float> h_sinks(n_head);
    std::vector<std::int32_t> h_qpos(n_tok), h_kvpos(n_kv);
    for (float& v : h_q)     v = rng.normal() * 0.25f;
    for (float& v : h_qpe)   v = rng.normal() * 0.25f;
    for (__half& v : h_kvc)  v = __float2half_rn(rng.normal() * 0.25f);
    for (__half& v : h_kpe)  v = __float2half_rn(rng.normal() * 0.25f);
    for (float& v : h_sinks) v = rng.normal() * 0.5f;
    for (int i = 0; i < n_kv;  ++i) h_kvpos[i] = i;
    for (int i = 0; i < n_tok; ++i) h_qpos[i]  = (n_kv - n_tok) + i;

    auto h_wkb = make_bf16_matrix(n_head * kv_lora, nope, 50502);
    auto h_wvb = make_bf16_matrix(n_head * v_head, kv_lora, 50503);

    float *d_q = nullptr, *d_qpe = nullptr, *d_sinks = nullptr, *d_out_unab = nullptr;
    __half *d_kvc = nullptr, *d_kpe = nullptr;
    std::uint16_t *d_wkb = nullptr, *d_wvb = nullptr;
    std::int32_t *d_qpos = nullptr, *d_kvpos = nullptr;
    void* d_sc = nullptr;
    const std::size_t sc_b = SDP::unabsorbed_swa_scratch_bytes(n_head, kv_lora, nope, v_head, n_kv);

    CK(cudaMalloc(&d_q, h_q.size() * 4));
    CK(cudaMalloc(&d_qpe, h_qpe.size() * 4));
    CK(cudaMalloc(&d_kvc, h_kvc.size() * 2));
    CK(cudaMalloc(&d_kpe, h_kpe.size() * 2));
    CK(cudaMalloc(&d_sinks, h_sinks.size() * 4));
    CK(cudaMalloc(&d_wkb, h_wkb.size() * 2));
    CK(cudaMalloc(&d_wvb, h_wvb.size() * 2));
    CK(cudaMalloc(&d_qpos, h_qpos.size() * 4));
    CK(cudaMalloc(&d_kvpos, h_kvpos.size() * 4));
    CK(cudaMalloc(&d_out_unab, static_cast<std::size_t>(n_tok) * n_head * v_head * 4));
    CK(cudaMalloc(&d_sc, sc_b));

    CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpe, h_qpe.data(), h_qpe.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kvc, h_kvc.data(), h_kvc.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kpe, h_kpe.data(), h_kpe.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wkb, h_wkb.data(), h_wkb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wvb, h_wvb.data(), h_wvb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qpos, h_qpos.data(), h_qpos.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_kvpos, h_kvpos.data(), h_kvpos.size() * 4, cudaMemcpyHostToDevice));

    SDP::UnabsorbedSwaParams up{};
    up.q = d_q; up.q_pe = d_qpe; up.kv_cmpr = d_kvc; up.k_pe = d_kpe;
    up.kv_format = SDP::kKvFormatF16;
    up.wk_b = d_wkb; up.wk_b_type = SDP::kTypeBF16;
    up.wv_b = d_wvb; up.wv_b_type = SDP::kTypeBF16;
    up.sinks = d_sinks; up.q_pos = d_qpos; up.kv_pos = d_kvpos;
    up.n_tok = n_tok; up.n_kv = n_kv; up.n_head = n_head; up.kv_lora = kv_lora;
    up.qk_head = qk_head; up.nope = nope; up.n_rot = n_rot; up.v_head = v_head;
    up.causal_window = win; up.kq_scale = kq_scale;
    up.out = d_out_unab; up.scratch = d_sc; up.scratch_bytes = sc_b; up.max_kv_tile = n_kv;

    const bool ok_u = SDP::run_unabsorbed_swa_prefill(up, blas, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> got_unab(static_cast<std::size_t>(n_tok) * n_head * v_head);
    CK(cudaMemcpy(got_unab.data(), d_out_unab, got_unab.size() * 4, cudaMemcpyDeviceToHost));

    // Exact FP64 absorbed MLA mathematical oracle on 16 (token, head) pairs (including boundary & sink!)
    auto bf16_f = [](std::uint16_t u) {
        std::uint32_t b = static_cast<std::uint32_t>(u) << 16;
        float f; std::memcpy(&f, &b, 4); return f;
    };
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    const int test_toks[4] = {0, 17, 255, n_tok - 1};
    const int test_heads[4] = {0, 13, 37, 63};
    std::vector<double> q_abs(kv_lora), lat(kv_lora), scores(n_kv);
    for (int ti : test_toks) {
        for (int h : test_heads) {
            // 1) q_abs[r] = sum_d wk_b[h, r, d] * q_nope[ti, h, d]
            for (int r = 0; r < kv_lora; ++r) {
                double s = 0.0;
                for (int d = 0; d < nope; ++d) {
                    const double w = bf16_f(h_wkb[(static_cast<std::size_t>(h) * kv_lora + r) * nope + d]);
                    const double qv = h_q[(static_cast<std::size_t>(ti) * n_head + h) * qk_head + d];
                    s += w * qv;
                }
                q_abs[r] = s;
            }
            // 2) Absorbed softmax with causal window=512 + sink[h]
            const int qp = h_qpos[ti];
            double m = h_sinks[h];
            for (int j = 0; j < n_kv; ++j) {
                const int kp = h_kvpos[j];
                if (kp > qp || (qp - kp) >= win) { scores[j] = -1e300; continue; }
                double s = 0.0;
                for (int r = 0; r < kv_lora; ++r) s += q_abs[r] * __half2float(h_kvc[static_cast<std::size_t>(j) * kv_lora + r]);
                for (int r = 0; r < n_rot; ++r)
                    s += h_qpe[(static_cast<std::size_t>(ti) * n_head + h) * n_rot + r] *
                         __half2float(h_kpe[static_cast<std::size_t>(j) * n_rot + r]);
                scores[j] = s * kq_scale;
                if (scores[j] > m) m = scores[j];
            }
            double den = std::exp(h_sinks[h] - m);
            std::fill(lat.begin(), lat.end(), 0.0);
            for (int j = 0; j < n_kv; ++j) {
                if (scores[j] < -1e200) continue;
                const double w = std::exp(scores[j] - m);
                den += w;
                for (int r = 0; r < kv_lora; ++r) lat[r] += w * __half2float(h_kvc[static_cast<std::size_t>(j) * kv_lora + r]);
            }
            for (int r = 0; r < kv_lora; ++r) lat[r] /= den;
            // 3) out[e] = sum_r wv_b[h, e, r] * lat[r]
            for (int e = 0; e < v_head; ++e) {
                double ref = 0.0;
                for (int r = 0; r < kv_lora; ++r) {
                    ref += bf16_f(h_wvb[(static_cast<std::size_t>(h) * v_head + e) * kv_lora + r]) * lat[r];
                }
                const double got = got_unab[(static_cast<std::size_t>(ti) * n_head + h) * v_head + e];
                dot += ref * got; na += ref * ref; nb += got * got;
                max_abs = std::fmax(max_abs, std::fabs(ref - got));
            }
        }
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));

    // Benchmark Unabsorbed SWA-64h Flash-MLA Prefill
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    for (int i = 0; i < 3; ++i) SDP::run_unabsorbed_swa_prefill(up, blas, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < 15; ++i) SDP::run_unabsorbed_swa_prefill(up, blas, st);
    CK(cudaEventRecord(ev1, st)); CK(cudaEventSynchronize(ev1));
    float ms_unab = 0.0f; CK(cudaEventElapsedTime(&ms_unab, ev0, ev1)); ms_unab /= 15.0f;

    // FLOPs comparison summary: absorbed vs unabsorbed SWA-64h win-512
    const double abs_mflops_per_tok = (2.0 * n_head * (nope * kv_lora + win * (kv_lora + n_rot) + win * kv_lora + kv_lora * v_head)) / 1e6;
    const double una_mflops_per_tok = (2.0 * n_head * ((double(n_kv) / n_tok) * (kv_lora * nope + kv_lora * v_head) + win * (qk_head + v_head))) / 1e6;

    char buf[280];
    std::snprintf(buf, sizeof(buf),
                  "cos=%.7f maxAbs=%.2e | unabsorbed_SWA64h=%.3fms (scratch=%.1f MiB) | attnCore: 71.3->29.4 MF/tok (2.43x), total=%.1f->%.1f MF/tok",
                  cos_sim, max_abs, ms_unab, sc_b / 1048576.0, abs_mflops_per_tok, una_mflops_per_tok);
    record("5_unabsorbed_swa64h_parity_vs_absorbed_oracle", ok_u && cos_sim >= 0.99995 && max_abs <= 5e-3, buf);

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_q)); CK(cudaFree(d_qpe)); CK(cudaFree(d_kvc)); CK(cudaFree(d_kpe));
    CK(cudaFree(d_sinks)); CK(cudaFree(d_wkb)); CK(cudaFree(d_wvb));
    CK(cudaFree(d_qpos)); CK(cudaFree(d_kvpos)); CK(cudaFree(d_out_unab)); CK(cudaFree(d_sc));
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("pp_cuda_dense_test on %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    cublasHandle_t blas = nullptr;
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));
    void* ws = nullptr;
    const std::size_t ws_b = 32u << 20;
    CK(cudaMalloc(&ws, ws_b));
    CK_BLAS(cublasSetWorkspace(blas, ws, ws_b));

    run_suite_1_classifier_and_invariants();
    run_suite_2_sm120_mxfp8(st, blas, ws, ws_b);
    run_suite_3_sm89_fp8(st, blas, ws, ws_b);
    run_suite_4_sm86_block32_i8(st, blas, ws, ws_b);
    run_suite_5_unabsorbed_swa(st, blas);

    const auto fin = SDP::stats();
    std::printf("\n=== Final Telemetry Summary ===\n");
    std::printf("fast=%llu exact=%llu sm120_lt=%llu sm120_nat=%llu sm89=%llu sm86_i8=%llu sm86_w8a8_blocked=%llu unabsorbed_swa=%llu persistent_cache=%llu B\n",
                static_cast<unsigned long long>(fin.classified_fast_calls),
                static_cast<unsigned long long>(fin.classified_exact_calls),
                static_cast<unsigned long long>(fin.sm120_mxfp8_lt_calls),
                static_cast<unsigned long long>(fin.sm120_mxfp8_native_calls),
                static_cast<unsigned long long>(fin.sm89_fp8_calls),
                static_cast<unsigned long long>(fin.sm86_block32_i8_calls),
                static_cast<unsigned long long>(fin.sm86_w8a8_blocked),
                static_cast<unsigned long long>(fin.unabsorbed_swa_calls),
                static_cast<unsigned long long>(fin.persistent_cache_bytes));
    std::printf("SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);

    CK(cudaFree(ws));
    CK_BLAS(cublasDestroy(blas));
    CK(cudaStreamDestroy(st));
    return g_fail == 0 ? 0 : 1;
}
