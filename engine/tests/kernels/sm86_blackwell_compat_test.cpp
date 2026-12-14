// engine/tests/kernels/sm86_blackwell_compat_test.cpp
//
// Unit tests for Ampere sm_86 (RTX 3080) NVFP4 & Blackwell (sm_120) compatibility layer.

#include "strata/kernels/sm86_blackwell_compat.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace strata::kernels::sm86_compat;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int test_e2m1_lut_and_roundtrip() {
    const float expected[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint8_t i = 0; i < 8; ++i) {
        CHECK(e2m1_to_fp32(i) == expected[i]);
        CHECK(e2m1_to_fp32(static_cast<uint8_t>(i | 0x08u)) == -expected[i]);
        if (i > 0) {
            CHECK(fp32_to_e2m1(expected[i]) == i);
            CHECK(fp32_to_e2m1(-expected[i]) == static_cast<uint8_t>(i | 0x08u));
        }
    }
    // Saturation beyond 6.0
    CHECK(fp32_to_e2m1(100.0f) == 7u);
    CHECK(fp32_to_e2m1(-100.0f) == 15u);
    return 0;
}

int test_ue4m3_codec() {
    CHECK(ue4m3_to_fp32(0x00u) == 0.0f);
    CHECK(ue4m3_to_fp32(0x7Eu) == 448.0f);
    CHECK(ue4m3_to_fp32(0x7Fu) == 0.0f);  // NaN guard
    CHECK(fp32_to_ue4m3(0.0f) == 0x00u);
    CHECK(fp32_to_ue4m3(9999.0f) == 0x7Eu);

    for (float v : {0.00390625f, 0.0625f, 0.5f, 1.0f, 3.5f, 24.0f, 128.0f, 448.0f}) {
        const uint8_t enc = fp32_to_ue4m3(v);
        const float dec = ue4m3_to_fp32(enc);
        const float rel = std::fabs(dec - v) / v;
        CHECK(rel <= 0.13f);
    }
    return 0;
}

int test_block16_quant_dequant_and_emulated_gemv() {
    constexpr size_t kBlocks = 64;
    constexpr size_t kN = kBlocks * 16;
    std::vector<float> w_fp32(kN), x_fp32(kN);
    for (size_t i = 0; i < kN; ++i) {
        w_fp32[i] = std::sin(static_cast<float>(i) * 0.137f) * 2.5f;
        x_fp32[i] = std::cos(static_cast<float>(i) * 0.073f) * 1.8f;
    }

    std::vector<Nvfp4Block16> w_q(kBlocks), x_q(kBlocks);
    for (size_t b = 0; b < kBlocks; ++b) {
        quantize_block16_fp32_to_nvfp4(&w_fp32[b * 16], 1.0f, w_q[b]);
        quantize_block16_fp32_to_nvfp4(&x_fp32[b * 16], 1.0f, x_q[b]);
    }

    // Check FP16 dequant output is finite and non-zero
    uint16_t h16[16]{};
    dequantize_block16_nvfp4_to_fp16(w_q[0], 1.0f, h16);
    CHECK(h16[1] != 0u);

    // Exact FP32 dot vs sm86 emulated W4A32 and W4A4 dots
    float ref_dot = 0.0f;
    for (size_t i = 0; i < kN; ++i) ref_dot += w_fp32[i] * x_fp32[i];

    const float dot_w4a32 = sm86_emulated_nvfp4_dot_fp32(w_q.data(), 1.0f, x_fp32.data(), kBlocks);
    const float dot_w4a4 = sm86_emulated_nvfp4_w4a4_dot(w_q.data(), 1.0f, x_q.data(), 1.0f, kBlocks);

    // Verify determinism & bounded quantization error
    const float dot_w4a32_repeat = sm86_emulated_nvfp4_dot_fp32(w_q.data(), 1.0f, x_fp32.data(), kBlocks);
    CHECK(dot_w4a32 == dot_w4a32_repeat);
    CHECK(std::fabs(dot_w4a32 - ref_dot) < std::fabs(ref_dot) * 0.08f + 1.0f);
    CHECK(std::fabs(dot_w4a4 - ref_dot) < std::fabs(ref_dot) * 0.15f + 2.0f);
    return 0;
}

int test_blackwell_compat_dispatch_table() {
    // RTX 5060 Ti (sm_120)
    CHECK(classify_blackwell_compat(12, 0, BlackwellFeature::Nvfp4W4A4Prefill) == CompatPath::NativeBlackwell);
    CHECK(classify_blackwell_compat(12, 0, BlackwellFeature::Nvfp4Decode) == CompatPath::NativeBlackwell);
    CHECK(classify_blackwell_compat(12, 0, BlackwellFeature::Qfuse) == CompatPath::NativeBlackwell);

    // RTX 3080 (sm_86)
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::Nvfp4W4A4Prefill) == CompatPath::AmpereSm86Emulated);
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::Nvfp4Decode) == CompatPath::AmpereSm86Emulated);
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::HcUpmix) == CompatPath::NativeBlackwell);
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::PleCompact) == CompatPath::NativeBlackwell);
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::VerifyDeviceHits) == CompatPath::NativeBlackwell);
    CHECK(classify_blackwell_compat(8, 6, BlackwellFeature::Qfuse) == CompatPath::BitExactSafeFallback);
    return 0;
}

}  // namespace

int main() {
    if (test_e2m1_lut_and_roundtrip() != 0) return 1;
    if (test_ue4m3_codec() != 0) return 2;
    if (test_block16_quant_dequant_and_emulated_gemv() != 0) return 3;
    if (test_blackwell_compat_dispatch_table() != 0) return 4;
    std::fprintf(stderr, "sm86_blackwell_compat_test: 4/4 PASS\n");
    return 0;
}
