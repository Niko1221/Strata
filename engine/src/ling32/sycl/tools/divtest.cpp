// divtest.cpp - is the float divide of a SYCL kernel correctly rounded?  Counts results that differ from the host's IEEE division for a / 127.0f, a / 255.0f and 1.0f / a.
//   icpx -fsycl <flags> divtest.cpp -o divtest && ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./divtest
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const int n = 1 << 20;
    std::vector<float> a(n);
    std::mt19937 g(5);
    std::uniform_real_distribution<float> d(0.001f, 400.0f);
    for (auto& x : a) x = d(g);
    float* da = sycl::malloc_device<float>(n, q);
    float* o1 = sycl::malloc_device<float>(n, q);
    float* o2 = sycl::malloc_device<float>(n, q);
    float* o3 = sycl::malloc_device<float>(n, q);
    q.memcpy(da, a.data(), n * 4).wait();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { const float x = da[i]; o1[i] = x / 127.0f; o2[i] = x / 255.0f; o3[i] = 1.0f / x; }).wait();
    std::vector<float> r1(n), r2(n), r3(n);
    q.memcpy(r1.data(), o1, n * 4).wait();
    q.memcpy(r2.data(), o2, n * 4).wait();
    q.memcpy(r3.data(), o3, n * 4).wait();
    int b1 = 0, b2 = 0, b3 = 0;
    volatile float k127 = 127.0f, k255 = 255.0f, one = 1.0f;
    for (int i = 0; i < n; ++i) {
        const float h1 = a[i] / k127, h2 = a[i] / k255, h3 = one / a[i];
        b1 += std::memcmp(&r1[i], &h1, 4) != 0;
        b2 += std::memcmp(&r2[i], &h2, 4) != 0;
        b3 += std::memcmp(&r3[i], &h3, 4) != 0;
    }
    std::printf("mismatches of %d: x/127 %d, x/255 %d, 1/x %d\n", n, b1, b2, b3);
    return 0;
}
