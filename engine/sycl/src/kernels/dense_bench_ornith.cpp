// sycl/src/kernels/dense_bench_ornith.cpp - the Ornith-1.5-122B decode shapes and formats on the dense native_mmvq
// kernels: NMAT different matrices per shape captured in one graph, so the weights stream from DRAM as in the engine
// (a decode token reads every layer's matrix once); us per call, GB/s of weights read, FNV hash of the outputs.
//
//     dense_bench_ornith [type ...]   (default: 12 8 23 16 18 22 19)
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
const char* name_of(int t) {
    switch (t) {
    case 14: return "Q6_K";
    case 13: return "Q5_K";
    case 12: return "Q4_K";
    case 23: return "IQ4_XS";
    case 8: return "Q8_0";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 22: return "IQ2_S";
    default: return "?";
    }
}
// the block sizes of the formats above (bytes per 256 weights, or 34 per 32 for Q8_0)
size_t block_bytes(int t) {
    switch (t) {
    case 8: return 34;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 22: return 82;
    case 23: return 136;
    default: return 0;
    }
}
// random blocks with a finite, small fp16 scale (at the format's offset) so the outputs are finite
void fill(int t, std::vector<uint8_t>& w, std::mt19937& rng) {
    std::uniform_int_distribution<int> b(0, 255);
    for (auto& v : w) v = (uint8_t) b(rng);
    const size_t bs = block_bytes(t);
    const size_t off = t == 14 ? 208 : 0;
    for (size_t o = 0; o + bs <= w.size(); o += bs) {
        const uint16_t h = (uint16_t) (0x1400 | (b(rng) & 0x3ff));   // ~2^-10
        std::memcpy(&w[o + off], &h, 2);
        if (t == 12 || t == 13) std::memcpy(&w[o + 2], &h, 2);       // dmin
    }
}
uint64_t fnv(const float* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint32_t* u = (const uint32_t*) p;
    for (size_t i = 0; i < n; ++i) {
        h ^= u[i];
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> types;
    for (int i = 1; i < argc; ++i) types.push_back(std::atoi(argv[i]));
    if (types.empty()) types = {12, 8, 23, 16, 18, 22, 19};
    dpct::queue_ptr s = dpct::get_current_device().create_queue(true);
    std::mt19937 rng(7);
    // Ornith-1.5-122B: hidden 3072, QSA q 32 x 256 = 8192 out, GDN qkv 12288, gate 8192, out proj 3072 from 8192,
    // one expert's gate/up (3072 -> 1024) and down (1024 -> 3072)
    const struct { int n_in, n_out; const char* what; } shapes[] = {
        {3072, 12288, "GDN qkv"}, {3072, 8192, "GDN gate"}, {8192, 3072, "GDN out"},
        {3072, 8192, "QSA q"},    {8192, 3072, "QSA o"},    {3072, 1024, "expert gu"},
        {1024, 3072, "expert dn"},
    };
    constexpr int NMAT = 24;
    std::printf("dense_bench_ornith: %d matrices per shape in one graph; us per call (median of 30), GB/s of weights, hash\n",
                NMAT);
    for (const int t : types) {
        for (const auto& sh : shapes) {
            const size_t wb = k::native_mmvq_weight_bytes(t, sh.n_in, sh.n_out), slot = (wb + 255) & ~(size_t) 255;
            uint8_t* w = (uint8_t*) sycl::malloc_device(slot * NMAT, *s);
            std::vector<uint8_t> hw(wb);
            for (int m = 0; m < NMAT; ++m) {
                fill(t, hw, rng);
                s->memcpy(w + slot * m, hw.data(), wb).wait();
            }
            std::vector<float> hx((size_t) 4 * sh.n_in);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (auto& v : hx) v = nd(rng);
            float* x = sycl::malloc_device<float>(hx.size(), *s);
            s->memcpy(x, hx.data(), hx.size() * 4).wait();
            void* xq = sycl::malloc_device(k::native_q8_1_bytes(sh.n_in, 4) + 256, *s);
            float* y = sycl::malloc_device<float>((size_t) 4 * sh.n_out * NMAT, *s);
            for (int nc = 1; nc <= 4; ++nc) {
                k::native_quantize_q8_1(x, xq, sh.n_in, nc, s);
                s->wait();
                dpct::experimental::command_graph_ptr g;
                dpct::experimental::begin_recording(s);
                for (int m = 0; m < NMAT; ++m)
                    k::native_mmvq(t, w + slot * m, xq, y + (size_t) 4 * sh.n_out * m, sh.n_in, sh.n_out, nc, s);
                dpct::experimental::end_recording(s, &g);
                auto* ge = new sycl::ext::oneapi::experimental::command_graph<
                    sycl::ext::oneapi::experimental::graph_state::executable>(g->finalize());
                delete g;
                std::vector<double> us;
                for (int i = 0; i < 40; ++i) {
                    sycl::event e0 = s->ext_oneapi_submit_barrier();
                    s->ext_oneapi_graph(*ge);
                    sycl::event e1 = s->ext_oneapi_submit_barrier();
                    e1.wait();
                    const double ns = (double) (e1.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                e0.get_profiling_info<sycl::info::event_profiling::command_start>());
                    if (i >= 10) us.push_back(ns / 1e3 / NMAT);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2];
                std::vector<float> hy((size_t) nc * sh.n_out);
                s->memcpy(hy.data(), y + (size_t) 4 * sh.n_out * (NMAT - 1), hy.size() * 4).wait();
                std::printf("%-9s %-11s %5d x %-5d cols %d: %8.1f us  %7.1f GB/s  %016llx\n", name_of(t), sh.what,
                            sh.n_in, sh.n_out, nc, med, wb / med / 1e3, (unsigned long long) fnv(hy.data(), hy.size()));
                delete ge;
            }
            sycl::free(w, *s);
            sycl::free(x, *s);
            sycl::free(xq, *s);
            sycl::free(y, *s);
        }
    }
    return 0;
}
