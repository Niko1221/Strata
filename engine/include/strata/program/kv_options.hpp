#pragma once

#include <string_view>

namespace strata::program {

// Dedicated engines parse their own arguments before the common cache validator.
// Match a whole option including --name=value and omit operands from diagnostics.
inline const char* extended_kv_option(std::string_view flag) {
    const auto option = flag.substr(0, flag.find('='));
    constexpr const char* names[] = {
        "--k", "--v", "--kv-tail", "--kv-tail-tokens", "--kv-kvarn-iters", "--dump-follow-logits",
    };
    for (const char* name : names) if (option == name) return name;
    return nullptr;
}

}  // namespace strata::program
