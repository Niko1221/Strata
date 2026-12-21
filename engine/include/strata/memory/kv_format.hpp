#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace strata::memory {
// Numerical storage identity. Byte movement can share a layout across the two 16-bit formats.
enum class KvFormat : std::uint8_t { Int8, Fp16, Bf16 };
constexpr std::optional<KvFormat> kv_format(std::string_view s) noexcept {
    if (s=="int8") return KvFormat::Int8;
    if (s=="fp16") return KvFormat::Fp16;
    if (s=="bf16") return KvFormat::Bf16;
    return {};
}
constexpr bool valid_format(KvFormat f) noexcept {
    return f==KvFormat::Int8 || f==KvFormat::Fp16 || f==KvFormat::Bf16;
}
constexpr int snapshot_tag(KvFormat f) noexcept {
    return f==KvFormat::Bf16 ? 64 : 0; // existing rotation and FP8 bits are 16 and 32
}
}
