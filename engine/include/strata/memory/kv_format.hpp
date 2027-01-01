#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace strata::memory {
// Numerical storage identity across Strata engines. Byte movement can share a
// layout across the two 16-bit formats, while cache compatibility and numerical
// contracts distinguish every concrete KV representation explicitly.
enum class KvFormat : std::uint8_t {
    Int8 = 0,
    Fp16 = 1,
    Bf16 = 2,
    Fp32 = 3,
    Fp8 = 4,
    K8V8 = 5,
    K8V4 = 6,
    Q5_0 = 7,
    Q4_0 = 8,
    Q4_1 = 9,
    NvFp4 = 10,
    CompressedLatentFp4 = 11,
    MlaLatent = 12,
    Q8_0 = 13,
    F16X2 = 14,
};

constexpr std::optional<KvFormat> kv_format(std::string_view s) noexcept {
    if (s == "int8") return KvFormat::Int8;
    if (s == "fp16") return KvFormat::Fp16;
    if (s == "bf16") return KvFormat::Bf16;
    if (s == "fp32") return KvFormat::Fp32;
    if (s == "fp8") return KvFormat::Fp8;
    if (s == "k8v8") return KvFormat::K8V8;
    if (s == "k8v4") return KvFormat::K8V4;
    if (s == "q5_0") return KvFormat::Q5_0;
    if (s == "q4_0") return KvFormat::Q4_0;
    if (s == "q4_1") return KvFormat::Q4_1;
    if (s == "nvfp4") return KvFormat::NvFp4;
    if (s == "compressed_latent_fp4") return KvFormat::CompressedLatentFp4;
    if (s == "mla_latent") return KvFormat::MlaLatent;
    if (s == "q8_0") return KvFormat::Q8_0;
    if (s == "f16x2") return KvFormat::F16X2;
    return {};
}

// Normalizes common CLI shorthand aliases onto canonical concrete KvFormat values
// so model engines do not duplicate string-to-format switch ladders.
constexpr std::optional<KvFormat> kv_format_from_alias(std::string_view s) noexcept {
    if (const auto exact = kv_format(s)) return exact;
    if (s == "f32") return KvFormat::Fp32;
    if (s == "f16" || s == "half") return KvFormat::Fp16;
    if (s == "q8") return KvFormat::Q8_0;
    if (s == "q5") return KvFormat::Q5_0;
    if (s == "q4") return KvFormat::Q4_0;
    if (s == "fp4") return KvFormat::NvFp4;
    return {};
}

constexpr std::string_view kv_format_name(KvFormat f) noexcept {
    switch (f) {
    case KvFormat::Int8: return "int8";
    case KvFormat::Fp16: return "fp16";
    case KvFormat::Bf16: return "bf16";
    case KvFormat::Fp32: return "fp32";
    case KvFormat::Fp8: return "fp8";
    case KvFormat::K8V8: return "k8v8";
    case KvFormat::K8V4: return "k8v4";
    case KvFormat::Q5_0: return "q5_0";
    case KvFormat::Q4_0: return "q4_0";
    case KvFormat::Q4_1: return "q4_1";
    case KvFormat::NvFp4: return "nvfp4";
    case KvFormat::CompressedLatentFp4: return "compressed_latent_fp4";
    case KvFormat::MlaLatent: return "mla_latent";
    case KvFormat::Q8_0: return "q8_0";
    case KvFormat::F16X2: return "f16x2";
    }
    return "unknown";
}

constexpr bool valid_format(KvFormat f) noexcept {
    return static_cast<std::uint8_t>(f) <= static_cast<std::uint8_t>(KvFormat::F16X2);
}

constexpr int snapshot_tag(KvFormat f) noexcept {
    return f == KvFormat::Bf16 ? 64 : 0; // existing rotation and FP8 bits are 16 and 32
}
} // namespace strata::memory
