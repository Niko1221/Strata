// rope_old_new_dev: ramp() and scaled_angle() of the OLD rope_scaling.hpp (-DUSE_OLD) or the NEW rope_yarn_math.hpp on the GPU for the same inputs;
// the output bits go to a file, and the two files are compared with cmp (the old header is only called, never read).
//   old: nvcc -O2 -std=c++17 -DUSE_OLD -Iengine/include rope_old_new_dev.cu -o rope_old     new: nvcc -O2 -std=c++17 -Iengine/include rope_old_new_dev.cu -o rope_new
//   usage: rope_old <out.bin> [n]
#ifdef USE_OLD
#include "strata/kernels/rope_scaling.hpp"
#else
#include "strata/kernels/rope_yarn_math.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "rope_inputs.hpp"

using namespace strata::kernels;

__global__ void kernel(const RopeItem* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const RopeItem& it = in[i];
    float c, s;
#ifdef USE_OLD
    out[3 * i] = rope_yarn_ramp(it.lo, it.hi, it.pair);
    rope_scaled_angle(it.theta, it.fs, it.lo, it.hi, it.ext, it.attn, it.pair, c, s);
#else
    out[3 * i] = yarn::ramp(it.lo, it.hi, it.pair);
    yarn::scaled_angle(it.theta, it.fs, it.lo, it.hi, it.ext, it.attn, it.pair, c, s);
#endif
    out[3 * i + 1] = c;
    out[3 * i + 2] = s;
}

int main(int argc, char** argv) {
    const int n = argc > 2 ? std::atoi(argv[2]) : 1 << 20;
    std::vector<RopeItem> items = make_rope_inputs(n);
    RopeItem* d_in;
    float* d_out;
    cudaMalloc((void**)&d_in, n * sizeof(RopeItem));
    cudaMalloc((void**)&d_out, 3 * (size_t)n * sizeof(float));
    cudaMemcpy(d_in, items.data(), n * sizeof(RopeItem), cudaMemcpyHostToDevice);
    kernel<<<(n + 255) / 256, 256>>>(d_in, d_out, n);
    cudaDeviceSynchronize();
    std::vector<float> out(3 * (size_t)n);
    cudaMemcpy(out.data(), d_out, 3 * (size_t)n * sizeof(float), cudaMemcpyDeviceToHost);
    FILE* f = std::fopen(argv[1], "wb");
    std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    std::printf("wrote %d items (%s)\n", n,
#ifdef USE_OLD
                "old"
#else
                "new"
#endif
    );
    return 0;
}
