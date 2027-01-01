#pragma once

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace strata::core {

struct SessionCacheOptions {
    int conversation_cache_mib = 0;
    std::string conversation_cache_dir;
    int conversation_cache_disk_mib = 0;
    int conversation_cache_min_free_mib = 2560;
    bool conversation_spill_persist = false;
    int conversation_spill_idle_s = 20;
    int session_min_free_mib = 4096;
    int conversation_cache_slots = 4;
    int conversation_cache_min_tokens = 0;
    int64_t conversation_spill_mib = -1;
    bool spill_options = false;

    static constexpr const char* cache_usage =
        "[--conversation-spill-dir DIR] [--conversation-spill-mib N] [--conversation-spill-persist] "
        "[--conversation-spill-idle-s N] [--session-min-free-mib N] "
        "[--conversation-cache-mib N] [--conversation-cache-min-free-mib N]";

    static int64_t number(const std::string& name, const std::string& value, int64_t limit = INT32_MAX) {
        int64_t n = 0;
        auto end = value.data() + value.size();
        auto r = std::from_chars(value.data(), end, n);
        if (r.ec != std::errc{} || r.ptr != end || n < 0 || n > limit)
            throw std::invalid_argument(name + " needs a nonnegative integer within range");
        return n;
    }

    bool parse_cache_option(const std::string& name, const char* value) {
        if (name == "--conversation-spill-dir") { conversation_cache_dir = value; spill_options = true; }
        else if (name == "--conversation-spill-mib") {
            conversation_spill_mib = number(name, value, INT64_MAX >> 20);
            spill_options = true;
        } else if (name == "--conversation-spill-idle-s") conversation_spill_idle_s = number(name, value);
        else if (name == "--session-min-free-mib") session_min_free_mib = number(name, value);
        else if (name == "--conversation-cache-dir") conversation_cache_dir = value;
        else if (name == "--conversation-cache-disk-mib") conversation_cache_disk_mib = number(name, value);
        else if (name == "--conversation-cache-mib") conversation_cache_mib = number(name, value);
        else if (name == "--conversation-cache-slots") conversation_cache_slots = number(name, value);
        else if (name == "--conversation-cache-min-tokens") conversation_cache_min_tokens = number(name, value);
        else if (name == "--conversation-cache-min-free-mib") conversation_cache_min_free_mib = number(name, value);
        else return false;
        return true;
    }

    void resolve_spill_dir(const std::string& model) {
        if (!conversation_cache_dir.empty() || conversation_cache_disk_mib || !conversation_spill_mib) return;
        auto p = std::filesystem::path(model).lexically_normal();
        if (p.filename().empty()) p = p.parent_path();
        if (p.parent_path().filename() == "packs") {
            conversation_cache_dir = (p.parent_path().parent_path() / "conversation-spill").string();
            spill_options = true;
        }
    }
    bool use_spill() const { return conversation_spill_persist || spill_options; }
    void validate_cache_options() const {
        if (use_spill()) return;
        if ((!conversation_cache_dir.empty()) != (conversation_cache_disk_mib > 0) ||
            (conversation_cache_disk_mib > 0 && !conversation_cache_mib))
            throw std::runtime_error("Conversation SSD caching requires --conversation-cache-dir, "
                                     "--conversation-cache-disk-mib and --conversation-cache-mib with positive budgets");
    }
};
} // namespace strata::core
