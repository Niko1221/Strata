// Native engine entry point for the hy_v4_flash GGUF architecture.
#pragma once

#include "strata/program/kv_options.hpp"

#include <algorithm>
#include <iterator>
#include <span>
#include <string_view>

namespace strata::hy4_flash {

// CUDA and Metal use named lookups rather than consuming argv. Skip recognized
// operands here so file names and other values may still be spelled --k or --v.
inline const char* unsupported_kv_option(int argc, char** argv,
                                         std::span<const std::string_view> value_options) {
    constexpr std::string_view shared_values[] = {
        "--native", "--model", "--pack", "--gpu", "--context", "--draft-tokens", "--vision-shard",
        "--temp", "--top-k", "--top-p", "--repeat-penalty", "--repeat-last", "--seed",
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (const auto* name = strata::program::extended_kv_option(flag)) return name;
        if (flag == "--kv" || flag.starts_with("--kv=")) {
            if (flag == "--kv" && ++i == argc) return "--kv";
            const std::string_view value = flag == "--kv" ? std::string_view(argv[i]) : flag.substr(5);
            if (value.starts_with("kvarn") || value.starts_with("--") || value.empty()) return "--kv";
            continue;
        }
        if (std::ranges::find(shared_values, flag) != std::end(shared_values) ||
            std::ranges::find(value_options, flag) != value_options.end()) ++i;
    }
    return nullptr;
}

/// The engine's command line (strata's own flag names where they mean the same thing). Returns the process exit
/// code. Build-guarded: `strata` only calls this when STRATA_HAVE_HY4_FLASH is defined.
int run(int argc, char** argv);

}  // namespace strata::hy4_flash
