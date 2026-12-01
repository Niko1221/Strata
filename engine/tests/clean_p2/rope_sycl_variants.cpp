// rope_sycl_variants: which spelling of cos / sin / log (and which contraction) the OLD SYCL rope kernel uses, found from its outputs: the scaled_angle formula of
// P2-INTERFACES 2.3 is evaluated in a SYCL kernel with several choices and each variant's output is written to variant<k>.bin for cmp_f32.py against the old output.
// build: icpx -fsycl -O2 -Iengine/include rope_sycl_variants.cpp   usage: ./a.out [n]
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "rope_inputs.hpp"

enum { TRIG_C, TRIG_SYCL, TRIG_NATIVE, TRIG_N };
enum { LOG_C, LOG_SYCL, LOG_NATIVE, LOG_N };

template <int T, int L, bool FMA>
inline void angle(const RopeItem& it, float& c, float& s) {
    const float theta_interp = it.fs * it.theta;
    float theta = theta_interp, mag = it.attn;
    if (it.ext != 0.0f) {
        const float span = it.hi - it.lo;
        const float y = ((float)it.pair - it.lo) / (span > 0.001f ? span : 0.001f);
        const float r = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
        const float mix = r * it.ext;
        theta = FMA ? sycl::fma(it.theta, mix, theta_interp * (1.0f - mix)) : theta_interp * (1.0f - mix) + it.theta * mix;
        float lg;
        if (L == LOG_C) lg = logf(1.0f / it.fs);
        else if (L == LOG_SYCL) lg = sycl::log(1.0f / it.fs);
        else lg = sycl::native::log(1.0f / it.fs);
        mag = mag * (1.0f + 0.1f * lg);
    }
    float cc, ss;
    if (T == TRIG_C) { cc = cosf(theta); ss = sinf(theta); }
    else if (T == TRIG_SYCL) { cc = sycl::cos(theta); ss = sycl::sin(theta); }
    else { cc = sycl::native::cos(theta); ss = sycl::native::sin(theta); }
    c = cc * mag;
    s = ss * mag;
}

template <int T, int L, bool FMA>
void run(sycl::queue& q, const RopeItem* d_in, float* d_out, int n, const std::string& name, std::vector<float>& host) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int i = (int)id[0];
        float c, s;
        angle<T, L, FMA>(d_in[i], c, s);
        d_out[3 * i] = 0.0f;
        d_out[3 * i + 1] = c;
        d_out[3 * i + 2] = s;
    }).wait();
    q.memcpy(host.data(), d_out, host.size() * sizeof(float)).wait();
    FILE* f = std::fopen(name.c_str(), "wb");
    std::fwrite(host.data(), sizeof(float), host.size(), f);
    std::fclose(f);
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 1 << 20;
    std::vector<RopeItem> items = make_rope_inputs(n);
    sycl::queue q{sycl::gpu_selector_v};
    RopeItem* d_in = sycl::malloc_device<RopeItem>(n, q);
    float* d_out = sycl::malloc_device<float>(3 * (size_t)n, q);
    q.memcpy(d_in, items.data(), n * sizeof(RopeItem)).wait();
    std::vector<float> host(3 * (size_t)n);
    run<TRIG_C, LOG_C, false>(q, d_in, d_out, n, "variant_c_c_plain.bin", host);
    run<TRIG_SYCL, LOG_C, false>(q, d_in, d_out, n, "variant_sycl_c_plain.bin", host);
    run<TRIG_NATIVE, LOG_C, false>(q, d_in, d_out, n, "variant_native_c_plain.bin", host);
    run<TRIG_C, LOG_SYCL, false>(q, d_in, d_out, n, "variant_c_sycl_plain.bin", host);
    run<TRIG_C, LOG_NATIVE, false>(q, d_in, d_out, n, "variant_c_native_plain.bin", host);
    run<TRIG_NATIVE, LOG_NATIVE, false>(q, d_in, d_out, n, "variant_native_native_plain.bin", host);
    run<TRIG_SYCL, LOG_SYCL, false>(q, d_in, d_out, n, "variant_sycl_sycl_plain.bin", host);
    run<TRIG_C, LOG_C, true>(q, d_in, d_out, n, "variant_c_c_fma.bin", host);
    run<TRIG_SYCL, LOG_SYCL, true>(q, d_in, d_out, n, "variant_sycl_sycl_fma.bin", host);
    run<TRIG_NATIVE, LOG_NATIVE, true>(q, d_in, d_out, n, "variant_native_native_fma.bin", host);
    std::printf("wrote 10 variants\n");
    return 0;
}
