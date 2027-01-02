#pragma once
#include "strata/operations/prefill_schedule.hpp"

namespace strata::cuda_provider {
// The contiguous Q6_K block reader is compiled only for __CUDA_ARCH__ == 1200.
// A recent driver can also load an older PTX image on the same device.
constexpr bool supports_whole_q6(int binary_version, int ptx_version) noexcept {
    return binary_version == 120 && ptx_version == 120;
}

// Host launch context only. No process-global state, device reads or env lookups.
inline thread_local operations::PrefillSchedule active_schedule{};
struct ScheduleScope {
    operations::PrefillSchedule saved;
    explicit ScheduleScope(operations::PrefillSchedule s):saved(active_schedule){ active_schedule=s; }
    ~ScheduleScope(){ active_schedule=saved; }
    ScheduleScope(const ScheduleScope&)=delete;
    ScheduleScope& operator=(const ScheduleScope&)=delete;
};
}
