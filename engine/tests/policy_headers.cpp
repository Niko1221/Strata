#include "strata/execution/runtime_policy.hpp"
#include "strata/memory/placement.hpp"
#include "strata/operations/prefill.hpp"
#include "strata/operations/selector.hpp"
#include "strata/scheduler/admission.hpp"
static_assert(strata::scheduler::WindowBudget{32,16}.limit()==16);
static_assert(strata::operations::PrefillOp{}.additional(16,4,12,6)==5);
static_assert(strata::operations::SelectorOp{}.reg7(false,0,4,4,4,256,256,64,256));
static_assert(!strata::memory::PlacementPolicy{}.queued_upload(true,true,false,false,10240,10240));
bool allowed(const strata::execution::RuntimePolicy& config,const strata::memory::Placement& place) {
    return config.valid(strata::execution::Quality::bitwise,32,place);
}
#ifdef __HIP__
__attribute__((device)) int hip_device_headers(){return sizeof(strata::execution::RuntimePolicy);}
#endif
#ifdef __CUDACC__
__device__ int cuda_device_headers(){return sizeof(strata::execution::RuntimePolicy);}
#endif
