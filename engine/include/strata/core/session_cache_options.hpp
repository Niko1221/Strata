#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::core {

struct SessionCacheOptions {
    int conversation_cache_mib = 0;         // Host RAM for conversations that had to leave the card (0 = off)
    std::string conversation_cache_dir;
    int conversation_cache_disk_mib = 0;
    int conversation_cache_min_free_mib = 2560; // RAM that parking one leaves free

    static constexpr const char* cache_usage =
        "[--conversation-cache-dir DIR --conversation-cache-disk-mib N] "
        "[--conversation-cache-mib N] [--conversation-cache-min-free-mib N]";

    bool parse_cache_option(const std::string& name, const char* value) {
        if (name == "--conversation-cache-dir") conversation_cache_dir = value;
        else if (name == "--conversation-cache-disk-mib") conversation_cache_disk_mib = std::max(0, std::stoi(value));
        else if (name == "--conversation-cache-mib") conversation_cache_mib = std::max(0, std::stoi(value));
        else if (name == "--conversation-cache-min-free-mib") conversation_cache_min_free_mib = std::max(0, std::stoi(value));
        else return false;
        return true;
    }

    void validate_cache_options() const {
        if ((!conversation_cache_dir.empty()) != (conversation_cache_disk_mib > 0) ||
            (conversation_cache_disk_mib > 0 && !conversation_cache_mib)) {
            throw std::runtime_error("Conversation SSD caching requires --conversation-cache-dir, "
                                     "--conversation-cache-disk-mib and --conversation-cache-mib with positive budgets");
        }
    }
};
} // namespace strata::core
