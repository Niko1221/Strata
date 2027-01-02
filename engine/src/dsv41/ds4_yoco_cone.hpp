#pragma once
// Opt-in 0-ULP triangular SWA causal cone for YOCO decoder layers (L21..L39) and
// ExpertStore::preload copied-expert deduplication + lent-tail priority.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::ds4::cone {

struct YocoCone {
    int yoco = -1;
    int nl = 0;
    int win = 128;
    int total_n = 0;
    int base_skip = 0;         // skip at yoco layer (0 -> inactive unless short_prompt=true)
    bool short_prompt = false; // enable cone on medium/short prompts (256..2668 tok where a == 0)

    bool active() const noexcept {
        return yoco >= 0 && (base_skip > 0 || short_prompt) && nl > yoco && win > 1;
    }

    // Trailing rows layer `il` must evaluate for 0-ULP parity on the final `win` SWA ring rows + DSpark taps.
    int keep_rows(int il) const noexcept {
        if (!active() || il < yoco) return total_n;
        const int layers_left = std::max(1, nl - il);
        return layers_left * (win - 1) + win;
    }

    int cut_pos(int il) const noexcept {
        if (!active() || il < yoco) return 0;
        const int k = keep_rows(il);
        const int c = std::max(0, total_n - k);
        return std::max(base_skip, c);
    }

    bool chunk_runs(int chunk_off, int chunk_T, int il) const noexcept {
        if (!active() || il <= yoco) return true;
        return (chunk_off + chunk_T) > cut_pos(il);
    }

    int chunk_r0(int chunk_off, int chunk_T, int il) const noexcept {
        if (!active() || il < yoco) return 0;
        const int cp = cut_pos(il);
        if (cp <= chunk_off) return 0;
        return std::min(chunk_T, cp - chunk_off);
    }
};

inline bool yoco_cone_from_env(const char* env) noexcept {
    return env != nullptr && *env != '\0' && std::atoi(env) != 0;
}

inline bool yoco_cone_short_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool store_skip_copied_from_env(const char* env) noexcept {
    return env == nullptr || *env == '\0' || std::atoi(env) != 0;
}

inline bool should_skip_preload_expert(bool copy_mode, int ram_slot, bool skip_copied_on) noexcept {
    return skip_copied_on && copy_mode && ram_slot >= 0;
}

// Preload tier: 0=seen CPU, 1=lent-tail VRAM (slot>=n_main), 2=unseen CPU, 3=permanent VRAM
inline int preload_tier(int slot, int n_main, uint32_t prof_count) noexcept {
    if (slot < 0) return prof_count > 0 ? 0 : 2;
    if (n_main >= 0 && slot >= n_main) return 1;
    return 3;
}

}  // namespace strata::ds4::cone
