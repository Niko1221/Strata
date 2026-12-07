#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::core::session_openzl {
enum class Field { raw, kv, scale, recurrent, state, ids };
struct Range {
    Field field;
    size_t bytes, field_offset;
};
// A packed block consists of (logical length, stored length, bytes) records.
// Equal lengths denote raw bytes. The outer directory may also store the whole block raw.
size_t encode(std::span<const uint8_t> plain, const std::vector<Range>& ranges, std::span<uint8_t> out);
bool decode(std::span<const uint8_t> packed, std::span<uint8_t> plain);
}
