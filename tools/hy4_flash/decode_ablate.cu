// Ablation timing of the Q8_0 decode matvec (a profiling substitute where the GPU counters are not available to the user):
// the kernel TU is compiled into this program with -DDEC_ABLATE=n (0 normal, 1 activation loads replaced by arithmetic,
// 2 weight loads replaced by arithmetic). The numbers it computes are meaningless for n > 0; only the time is read.
// usage: decode_ablate [iters]
#include "../../engine/src/hy4flash_gguf/own/decode_mv.cu"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace own = strata::hy4_flash::own;

static void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); } }

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    struct C { int type, K, n_out; };
    for (const C c : {C{own::kTypeQ8_0, 3072, 8192}, C{own::kTypeQ8_0, 8192, 3072}, C{own::kTypeQ4_K, 1536, 24576}}) {
        const size_t wb = own::mmvq_weight_bytes(c.type, c.K, c.n_out);
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(8, (192u << 20) / wb));
        std::vector<void*> w(copies);
        for (auto& p : w) { ck(cudaMalloc(&p, wb)); ck(cudaMemset(p, 0x11, wb)); }
        void *x, *y;
        ck(cudaMalloc(&x, own::act_size(c.K, 16)));
        ck(cudaMemset(x, 0x22, own::act_size(c.K, 16)));
        ck(cudaMalloc(&y, (size_t) c.n_out * 16 * 4));
        for (int ncols : {1, 2, 4, 8, 16}) {
            auto run = [&](int i) { own::mmvq(c.type, w[i % copies], x, (float*) y, c.K, c.n_out, ncols, s); };
            for (int i = 0; i < 20; ++i) run(i);
            ck(cudaStreamSynchronize(s));
            cudaEvent_t a, b;
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a, s);
            for (int i = 0; i < iters; ++i) run(i);
            cudaEventRecord(b, s);
            ck(cudaEventSynchronize(b));
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            ms /= iters;
            std::printf("ABLATE %d type %d K %d n_out %d ncols %2d: %.4f ms  %.1f GB/s\n", DEC_ABLATE, c.type, c.K, c.n_out, ncols, ms, wb / ms / 1e6);
        }
        for (auto p : w) cudaFree(p);
        cudaFree(x);
        cudaFree(y);
    }
    return 0;
}
