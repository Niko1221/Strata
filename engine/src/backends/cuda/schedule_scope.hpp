#pragma once
#include "strata/operations/prefill_schedule.hpp"

namespace strata::cuda_provider {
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
