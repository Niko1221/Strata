#pragma once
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
};
}
