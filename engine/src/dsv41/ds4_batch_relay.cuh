#pragma once

// Helper for disjoint, stream-ordered D2H or H2D regions in the serial
// layer handoff. The two directions always remain separate and the
// cross-device event between them stays on the owning streams.
//
// Policy (Hakua / Windows CUDA 13+): STRATA_HAKUA_EVOLVE, STRATA_PSEUDO_P2P,
// STRATA_PSEUDO_SI, and STRATA_DSV41_BATCH_RELAY are on when unset. Set any to 0 to opt out.
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(STRATA_METAL) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 13000
#define STRATA_DSV41_BATCH_RELAY 1
#include <cstdlib>
#include <cstring>

namespace strata::ds4 {

inline bool batch_relay_enabled(int sm) {
    auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return !value || std::strcmp(value, "0") != 0;
    };
    return (sm == 86 || sm == 120) && enabled("STRATA_HAKUA_EVOLVE") &&
           enabled("STRATA_PSEUDO_P2P") && enabled("STRATA_DSV41_BATCH_RELAY");
}

inline cudaError_t relay_four(void* const* dst, const void* const* src, const size_t* bytes,
                              cudaMemcpyKind kind, cudaStream_t stream, bool batch) {
    if (batch && bytes[0] && bytes[1] && bytes[2] && bytes[3]) {
        // CPU pointer arrays may go out of scope after submission. The
        // pinned data itself belongs to the model and lives across calls.
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t first = 0;
        const auto e = cudaMemcpyBatchAsync(dst, src, bytes, 4, &attr, &first, 1, stream);
        if (e != cudaErrorNotSupported && e != cudaErrorCallRequiresNewerDriver) return e;
        (void) cudaGetLastError();
    }
    for (int j = 0; j < 4; ++j) {
        if (!bytes[j]) continue;
        const auto e = cudaMemcpyAsync(dst[j], src[j], bytes[j], kind, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

} // namespace strata::ds4
#endif