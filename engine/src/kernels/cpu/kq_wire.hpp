#pragma once
// GGUF Tensor Encoding Schemes (llama.cpp wiki), little-endian x86.
// Rows may start at any byte; never materialize a typed object over model storage.
#include <bit>
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace strata::kernels::cpu::wire {
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
inline constexpr int super = 256, small = 32;

template<class Format> struct Row {
    const uint8_t* p;
    explicit Row(const void* bytes) : p(static_cast<const uint8_t*>(bytes)) {}
    Format operator[](std::size_t i) const { return Format{p + i * Format::stride}; }
};

struct Q4K {
    static constexpr std::size_t stride = 144;
    const uint8_t* p;
    const uint8_t* scales() const { return p + 4; }
    const uint8_t* qs() const { return p + 16; }
};

struct Q5K {
    static constexpr std::size_t stride = 176;
    const uint8_t* p;
    const uint8_t* scales() const { return p + 4; }
    const uint8_t* qh() const { return p + 16; }
    const uint8_t* qs() const { return p + 48; }
};

struct Q6K {
    static constexpr std::size_t stride = 210;
    const uint8_t* p;
    const uint8_t* ql() const { return p + 0; }
    const uint8_t* qh() const { return p + 128; }
    const int8_t* scales() const { return reinterpret_cast<const int8_t*>(p + 192); }
    uint16_t d() const { uint16_t value; std::memcpy(&value, p + 208, sizeof(value)); return value; }
};

struct Q50 {
    static constexpr std::size_t stride = 22;
    const uint8_t* p;
    uint16_t d() const { uint16_t value; std::memcpy(&value, p + 0, sizeof(value)); return value; }
    const uint8_t* qh() const { return p + 2; }
    const uint8_t* qs() const { return p + 6; }
};

struct Q51 {
    static constexpr std::size_t stride = 24;
    const uint8_t* p;
    const uint8_t* qh() const { return p + 4; }
    const uint8_t* qs() const { return p + 8; }
};

struct Q80 {
    static constexpr std::size_t stride = 34;
    const uint8_t* p;
    uint16_t d() const { uint16_t value; std::memcpy(&value, p + 0, sizeof(value)); return value; }
    const uint8_t* qs() const { return p + 2; }
};

struct Q81 {
    static constexpr std::size_t stride = 36;
    const uint8_t* p;
    const uint8_t* qs() const { return p + 4; }
};

struct Q8K {
    static constexpr std::size_t stride = 292;
    const uint8_t* p;
    float d() const { float value; std::memcpy(&value, p + 0, sizeof(value)); return value; }
    const int8_t* qs() const { return reinterpret_cast<const int8_t*>(p + 4); }
    const uint8_t* bsums() const { return p + 260; }
};

}  // namespace strata::kernels::cpu::wire
