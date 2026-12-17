#pragma once
#include "kv.hpp"
#include <optional>
#include <string_view>
namespace strata::adapters {
// Only post-RoPE F16 keys with pinned Turbo V dialects.
std::optional<qwen38::KvMode> native_turbo_mode(std::string_view name);
}
