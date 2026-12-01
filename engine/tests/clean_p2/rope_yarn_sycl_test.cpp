// rope_yarn_sycl_test: kernels/rope_yarn_math.hpp ramp() / scaled_angle() inside a SYCL kernel against the host evaluation of the same header
// (ramp bit-exact, cos / sin within 1e-6 absolute).  build: icpx -fsycl -O2 -Iengine/include rope_yarn_sycl_test.cpp
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "strata/kernels/rope_yarn_math.hpp"

using namespace strata::kernels;

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const int n = 1 << 16;
    std::vector<float> theta(n), fs(n), lo(n), hi(n), ext(n), attn(n);
    std::vector<int> pair(n);
    for (int i = 0; i < n; ++i) {
        pair[i] = i % 32;
        theta[i] = (float)(1.0 + (i % 977) * 31.37) * std::pow(1e7f, -2.0f * pair[i] / 64.0f);
        fs[i] = 0.25f + (i % 7) * 0.1f;
        lo[i] = (float)(i % 5);
        hi[i] = lo[i] + (float)(i % 9);
        ext[i] = (i % 3 == 0) ? 0.0f : 1.0f;
        attn[i] = 1.0f + (i % 4) * 0.05f;
    }
    std::vector<float> out(3 * n, 0.f);
    {
        sycl::buffer<float> bt(theta.data(), n), bf(fs.data(), n), bl(lo.data(), n), bh(hi.data(), n), be(ext.data(), n), ba(attn.data(), n), bo(out.data(), 3 * n);
        sycl::buffer<int> bp(pair.data(), n);
        q.submit([&](sycl::handler& h) {
            sycl::accessor at(bt, h, sycl::read_only), af(bf, h, sycl::read_only), al(bl, h, sycl::read_only), ah(bh, h, sycl::read_only),
                ae(be, h, sycl::read_only), aa(ba, h, sycl::read_only), ap(bp, h, sycl::read_only), ao(bo, h, sycl::write_only);
            h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
                const int i = (int)id[0];
                ao[3 * i] = yarn::ramp(al[i], ah[i], ap[i]);
                float c, s;
                yarn::scaled_angle(at[i], af[i], al[i], ah[i], ae[i], aa[i], ap[i], c, s);
                ao[3 * i + 1] = c;
                ao[3 * i + 2] = s;
            });
        });
    }
    int bad = 0;
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const float r = yarn::ramp(lo[i], hi[i], pair[i]);
        float c, s;
        yarn::scaled_angle(theta[i], fs[i], lo[i], hi[i], ext[i], attn[i], pair[i], c, s);
        if (std::memcmp(&r, &out[3 * i], 4)) ++bad;
        const double e = std::fmax(std::fabs((double)c - out[3 * i + 1]), std::fabs((double)s - out[3 * i + 2]));
        worst = std::fmax(worst, e);
        if (e > 1e-6) ++bad;
    }
    std::printf("%d angles in a SYCL kernel: ramp bit-exact, cos / sin worst absolute error %.3g, %d failures\n%s\n", n, worst, bad, bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
