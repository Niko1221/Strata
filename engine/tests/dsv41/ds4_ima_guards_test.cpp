// Focused host unit regression tests for Strata dsv41 CUDA IMA prevention guards.
// Covers: fatal sticky CUDA error classification and DS4_BORROW Pass-3 tail_step_clean commit.
// Uses explicit checks (not assert) so Release builds cannot silently skip the proof.

#include "ds4_ima_guards.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace strata::ds4::ima_guards;

int g_groups = 0, g_checks = 0;

void require(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}

void test_fatal_sticky_cuda_error_classification() {
    // Must flag sticky unrecoverable GPU faults
    require(is_fatal_sticky_cuda_error(201), "cudaErrorDeviceUninitialized must be sticky");
    require(is_fatal_sticky_cuda_error(214), "cudaErrorECCUncorrectable must be sticky");
    require(is_fatal_sticky_cuda_error(700), "cudaErrorIllegalAddress must be sticky");
    require(is_fatal_sticky_cuda_error(710), "cudaErrorAssert must be sticky");
    require(is_fatal_sticky_cuda_error(714), "cudaErrorHardwareStackError must be sticky");
    require(is_fatal_sticky_cuda_error(715), "cudaErrorIllegalInstruction must be sticky");
    require(is_fatal_sticky_cuda_error(716), "cudaErrorMisalignedAddress must be sticky");
    require(is_fatal_sticky_cuda_error(717), "cudaErrorInvalidAddressSpace must be sticky");
    require(is_fatal_sticky_cuda_error(718), "cudaErrorInvalidPc must be sticky");
    require(is_fatal_sticky_cuda_error(719), "cudaErrorLaunchFailure must be sticky");
    require(is_fatal_sticky_cuda_error(999), "cudaErrorUnknown must be sticky");

    // Negative controls: non-sticky / recoverable errors MUST return false
    require(!is_fatal_sticky_cuda_error(0), "cudaSuccess must not be sticky");
    require(!is_fatal_sticky_cuda_error(2), "cudaErrorMemoryAllocation must not be sticky");
    require(!is_fatal_sticky_cuda_error(600), "cudaErrorNotReady must not be sticky");
    require(!is_fatal_sticky_cuda_error(708), "cudaErrorSetOnActiveProcess must not be sticky");
    ++g_groups;
}

void test_tail_step_clean_commit_requires_sync() {
    std::vector<uint8_t> clean = {1, 1, 0, 0, 0, 0};
    std::vector<TailBackupRange> ranges = {{2, 5}};

    // Pass 3 sync failure must wipe ALL clean bits (never trust unverified backup)
    commit_tail_step_clean(clean, ranges, false);
    for (size_t i = 0; i < clean.size(); ++i)
        require(clean[i] == 0, "sync failure must wipe every clean bit");

    // Pass 3 sync success marks only backed-up ranges clean (with safe bounds clamping)
    clean = {1, 0, 0, 0, 0, 0};
    ranges = {{2, 5}, {-1, 1}, {5, 99}};
    commit_tail_step_clean(clean, ranges, true);
    const int want[6] = {1, 0, 1, 1, 1, 1};
    for (size_t i = 0; i < clean.size(); ++i)
        require(clean[i] == (uint8_t) want[i], "sync success must mark only backed-up ranges clean");
    ++g_groups;
}

}  // namespace

int main() {
    test_fatal_sticky_cuda_error_classification();
    test_tail_step_clean_commit_requires_sync();
    std::printf("ds4_ima_guards_test: %d/2 test groups, %d/%d checks PASSED\n",
                g_groups, g_checks, g_checks);
    return 0;
}
