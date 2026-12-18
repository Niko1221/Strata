#pragma once
#include <cstdint>
namespace strata::operations {
struct SelectorOp {
    bool rows=false;
    bool pack_prompt_keys=true;
    constexpr bool pack_keys(int64_t queries, int64_t reach, uint64_t scratch) const noexcept {
        return pack_prompt_keys && queries>=512 && reach>=4096 && reach<=int64_t(scratch/256)-31;
    }
    bool cluster=true;
    bool old=false, capacity_guard=false, any_card=false, sm70_perf=true;
    int min_blocks=-1, thread=-1, halve=-1;
    bool multi=true, stream=true;
    bool log_thread=false;
    bool early_exit=true, lsa=false;
    int split=-1, sample=-1;
    int wide_threshold=0, block512=-1;
    bool sm75_perf=true, e12=false;
    constexpr bool score_defaults(int cc) const noexcept {
        return (cc==75 && sm75_perf) || (cc==70 && sm70_perf);
    }
    constexpr bool active_bound(int raw_cc, int effective_cc) const noexcept {
        return raw_cc==75 || (effective_cc==70 && sm70_perf);
    }
    constexpr bool reg7(bool old, int64_t active, int queries, int block, int expected,
                        int64_t capacity, int64_t required, int64_t blocks, int threads) const {
        return cluster && !old && active<=0 && queries>0 && queries<=4 &&
               block==expected && capacity>=required && required>0 &&
               threads>0 && blocks>0 && blocks<=7LL*threads;
    }
};
}
