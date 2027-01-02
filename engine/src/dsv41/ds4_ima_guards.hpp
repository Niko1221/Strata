#pragma once
// Cleanroom IMA-prevention guards for dsv41 CUDA DS4_BORROW tail-backup lifecycle and
// sticky CUDA fault propagation.

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
#include <cuda_runtime_api.h>
#endif

namespace strata::ds4::ima_guards {

// Returns true iff a CUDA error code indicates a sticky/unrecoverable GPU context fault
// (IMA, illegal instruction, misaligned address, launch failure, hardware stack, assert, ECC).
// Callers must propagate these faults immediately instead of swallowing via cudaGetLastError()
// and falling back into eager replay or doomed borrow_end expert reloads.
inline bool is_fatal_sticky_cuda_error(int err_code) noexcept {
    switch (err_code) {
        case 201:  // cudaErrorDeviceUninitialized
        case 214:  // cudaErrorECCUncorrectable
        case 700:  // cudaErrorIllegalAddress
        case 710:  // cudaErrorAssert
        case 714:  // cudaErrorHardwareStackError
        case 715:  // cudaErrorIllegalInstruction
        case 716:  // cudaErrorMisalignedAddress
        case 717:  // cudaErrorInvalidAddressSpace
        case 718:  // cudaErrorInvalidPc
        case 719:  // cudaErrorLaunchFailure
        case 999:  // cudaErrorUnknown
            return true;
        default:
            return false;
    }
}

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL)
static_assert((int) cudaErrorDeviceUninitialized == 201, "cudaErrorDeviceUninitialized mismatch");
static_assert((int) cudaErrorECCUncorrectable == 214, "cudaErrorECCUncorrectable mismatch");
static_assert((int) cudaErrorIllegalAddress == 700, "cudaErrorIllegalAddress mismatch");
static_assert((int) cudaErrorAssert == 710, "cudaErrorAssert mismatch");
static_assert((int) cudaErrorHardwareStackError == 714, "cudaErrorHardwareStackError mismatch");
static_assert((int) cudaErrorIllegalInstruction == 715, "cudaErrorIllegalInstruction mismatch");
static_assert((int) cudaErrorMisalignedAddress == 716, "cudaErrorMisalignedAddress mismatch");
static_assert((int) cudaErrorInvalidAddressSpace == 717, "cudaErrorInvalidAddressSpace mismatch");
static_assert((int) cudaErrorInvalidPc == 718, "cudaErrorInvalidPc mismatch");
static_assert((int) cudaErrorLaunchFailure == 719, "cudaErrorLaunchFailure mismatch");
static_assert((int) cudaErrorUnknown == 999, "cudaErrorUnknown mismatch");
#endif

// Track tail-step ranges backed up in borrow_begin() Pass 2 so d.tail_step_clean is ONLY
// marked clean after Pass 3 cudaStreamSynchronize(d.st) succeeds (never before D2H finishes).
struct TailBackupRange {
    int st0 = 0;
    int st1 = 0;
};

inline void commit_tail_step_clean(std::vector<uint8_t>& clean,
                                   const std::vector<TailBackupRange>& ranges,
                                   bool sync_ok) noexcept {
    if (!sync_ok) {
        for (uint8_t& c : clean) c = 0;
        return;
    }
    for (const TailBackupRange& r : ranges) {
        const int lo = r.st0 < 0 ? 0 : r.st0;
        const int hi = r.st1 > (int) clean.size() ? (int) clean.size() : r.st1;
        for (int s = lo; s < hi; ++s) clean[(size_t) s] = 1;
    }
}

}  // namespace strata::ds4::ima_guards
