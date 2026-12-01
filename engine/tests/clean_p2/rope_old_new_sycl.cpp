// rope_old_new_sycl: ramp() and scaled_angle() of the OLD SYCL rope_scaling.hpp (-DUSE_OLD) or the NEW rope_yarn_math.hpp inside a SYCL kernel for the same
// inputs; the output bits go to a file and the two files are compared with cmp.
//   old: icpx -fsycl -O2 -DUSE_OLD -Iengine/sycl/include -Iengine/include rope_old_new_sycl.cpp     new: icpx -fsycl -O2 -Iengine/include rope_old_new_sycl.cpp
#include <sycl/sycl.hpp>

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

int main(int argc, char** argv) {
    const int n = argc > 2 ? std::atoi(argv[2]) : 1 << 20;
    std::vector<RopeItem> items = make_rope_inputs(n);
    sycl::queue q{sycl::gpu_selector_v};
    RopeItem* d_in = sycl::malloc_device<RopeItem>(n, q);
    float* d_out = sycl::malloc_device<float>(3 * (size_t)n, q);
    q.memcpy(d_in, items.data(), n * sizeof(RopeItem)).wait();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int i = (int)id[0];
        const RopeItem it = d_in[i];
        float c, s;
#ifdef USE_OLD
        d_out[3 * i] = rope_yarn_ramp(it.lo, it.hi, it.pair);
        rope_scaled_angle(it.theta, it.fs, it.lo, it.hi, it.ext, it.attn, it.pair, c, s);
#else
        d_out[3 * i] = yarn::ramp(it.lo, it.hi, it.pair);
        yarn::scaled_angle(it.theta, it.fs, it.lo, it.hi, it.ext, it.attn, it.pair, c, s);
#endif
        d_out[3 * i + 1] = c;
        d_out[3 * i + 2] = s;
    }).wait();
    std::vector<float> out(3 * (size_t)n);
    q.memcpy(out.data(), d_out, out.size() * sizeof(float)).wait();
    FILE* f = std::fopen(argv[1], "wb");
    std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    std::printf("device %s: wrote %d items\n", q.get_device().get_info<sycl::info::device::name>().c_str(), n);
    return 0;
}
