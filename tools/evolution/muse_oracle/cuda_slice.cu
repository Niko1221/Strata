// Diagnostic build only. Link this instead of the Muse CUDA library.
#include "../../../engine/src/muse_glimmer/muse_glimmer_gpu.cu"

namespace strata::muse_glimmer {
Runner* probe_slice(const Config& cfg, const WeightSource& w, int dev, int first, int last) {
    return new CudaModel(cfg, w, dev, nullptr, first, last);
}
}
