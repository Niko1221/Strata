// Thinking-budget hold and speculative tail-brake helper for strata-dsv41.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>

namespace strata::ds4 {

inline bool parse_hold_spec(const std::string& v, long long& hold_n, int& hold_end) {
    const size_t colon = v.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= v.size()) return false;
    char* e1 = nullptr;
    char* e2 = nullptr;
    const long long n = std::strtoll(v.c_str(), &e1, 10);
    const long long id = std::strtoll(v.c_str() + colon + 1, &e2, 10);
    if (e1 != v.c_str() + colon || e2 != v.c_str() + v.size()) return false;
    if (n <= 0 || id < 0 || id > 0x7fffffffLL) return false;
    hold_n = n;
    hold_end = static_cast<int>(id);
    return true;
}

struct HoldState {
    long long rem = 0;       // remaining reasoning tokens before clean finish="hold"
    int end_id = -1;         // closing </think> token id; seeing it clears hold & brake immediately
    long long brake = 0;     // produced count where speculative drafting drops to exact 1-token steps
    bool active = false;

    void init(long long hold_n, int hold_end, long long hold_brake) {
        if (hold_n > 0 && hold_end >= 0) {
            rem = hold_n;
            end_id = hold_end;
            brake = hold_brake > 0 ? hold_brake : 0;
            active = true;
        } else {
            rem = 0;
            end_id = -1;
            brake = 0;
            active = false;
        }
    }

    // Call immediately after emitting `tok` and incrementing `produced`.
    // Returns true iff the request must stop now with finish="hold".
    bool on_emit(int tok) {
        if (!active) return false;
        if (tok == end_id) {
            active = false;
            rem = 0;
            brake = 0;
            return false;
        }
        if (rem > 0) --rem;
        if (rem <= 0) {
            active = false;
            return true;
        }
        return false;
    }

    // Clamp decode room before proposing/verifying speculative drafts so:
    //   1. Drafts never overshoot `hold_n` (finish="hold" lands cleanly without uncommitted extra KV).
    //   2. Once `produced >= brake`, room drops to 1 (single-token steps during soft-landing
    //      sentence-end search), and before `brake` drafts clamp to `brake - produced` so a burst
    //      never overshoots into the sentence-search window.
    int clamp_room(int base_room, long long produced) const {
        if (base_room <= 1 || !active) return base_room;
        long long cap = std::min<long long>(base_room, rem);
        if (brake > 0) {
            if (produced >= brake) {
                cap = 1;
            } else {
                cap = std::min<long long>(cap, brake - produced);
            }
        }
        return static_cast<int>(std::max<long long>(1, cap));
    }
};

}   // namespace strata::ds4
