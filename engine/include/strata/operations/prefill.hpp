#pragma once
#include <cstdint>
namespace strata::operations {
struct PrefillOp {
    bool routed=false;
    int depth=16;
    bool legacy_selector=false;
    constexpr int64_t additional(int64_t requested, int64_t used, int64_t length, int64_t start) const {
        if (used<0 || requested<=used || start<0 || length<=start || length-start<=1) return 0;
        return requested-used < length-start-1 ? requested-used : length-start-1;
    }
};
}
