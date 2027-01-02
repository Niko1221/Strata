#pragma once
#include <algorithm>
#include <cstdint>
namespace strata::prefill {
// A consumer bound applies only to this synchronous single-request call.
struct TerminalRead {
    inline static thread_local const TerminalRead* current=nullptr;
    const TerminalRead* prior;
    const void* owner;
    int64_t first;
    bool prune;
    TerminalRead(const void* p, int64_t row, bool enable)
        : prior(current),owner(p),first(row),prune(enable) { current=this; }
    ~TerminalRead(){ current=prior; }
    TerminalRead(const TerminalRead&)=delete;
    TerminalRead& operator=(const TerminalRead&)=delete;

    static const TerminalRead* for_owner(const void* p) {
        return (current != nullptr && current->owner == p) ? current : nullptr;
    }
    int64_t ignored_rows(int64_t p0, int64_t T) const {
        return std::clamp<int64_t>(first - p0, 0, T);
    }
};
}
