// CUDA Python harness for the production proposal kernel.
// All buffers belong to the caller and stay at fixed addresses for graph replay.
#include "muse_draft.cuh"

#if defined(_WIN32)
#define MUSE_EXPORT extern "C" __declspec(dllexport)
#else
#define MUSE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace d = strata::muse_glimmer::draft;
static_assert(sizeof(d::Network) == 134272 && sizeof(d::Prediction) == 40);

MUSE_EXPORT int muse_proposals(const d::Network* net, const int32_t* tokens,
                               const int* lengths, d::Prediction* output,
                               unsigned count, cudaStream_t stream) {
    if (!net || !tokens || !lengths || !output || !stream || !count || count > 4096)
        return int(cudaErrorInvalidValue);
    d::predict<<<count, d::slots * 32, 0, stream>>>(
        net, tokens, d::window, lengths, 0, d::vocab, output, 0.0f);
    return int(cudaGetLastError());
}
