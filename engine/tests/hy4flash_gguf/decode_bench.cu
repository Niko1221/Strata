// Per-call microbenchmark of the own decode matvecs (and, as a black box, main's shared native_mmvq for comparison):
// ms per call and GB/s of weight traffic for the Hy4 shapes. Not a ctest. usage: decode_bench [iters]
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace own = strata::hy4_flash::own;

namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); } }
struct Dev {
    void* p = nullptr;
    size_t n;
    explicit Dev(size_t b) : n(b) { ck(cudaMalloc(&p, b)); }
    ~Dev() { cudaFree(p); }
};
cudaStream_t S;
int g_iters = 300;

double time_ms(const std::function<void(int)>& fn) {
    for (int i = 0; i < 20; ++i) fn(i);
    ck(cudaStreamSynchronize(S));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a, S);
    for (int i = 0; i < g_iters; ++i) fn(i);
    cudaEventRecord(b, S);
    ck(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / g_iters;
}

size_t rb(int type, int K) { return own::mmvq_weight_bytes(type, K, 1); }

void fill_weights(Dev& d, int type, uint32_t seed) {
    std::mt19937 r(seed);
    std::vector<uint8_t> h(std::min<size_t>(d.n, 1 << 24));
    for (auto& b : h) b = (uint8_t) r();
    const int blk = type == own::kTypeQ8_0 ? 34 : type == own::kTypeQ4_K ? 144 : 210;
    // plausible scales so nothing is inf / nan
    for (size_t i = 0; i + blk <= h.size(); i += blk) {
        const uint16_t d16 = 0x1800;
        if (type == own::kTypeQ6_K) { std::memcpy(&h[i + 208], &d16, 2); }
        else { std::memcpy(&h[i], &d16, 2); if (type == own::kTypeQ4_K) std::memcpy(&h[i + 2], &d16, 2); }
    }
    for (size_t off = 0; off < d.n; off += h.size()) {
        const size_t c = std::min(h.size(), d.n - off);
        // keep block alignment of the pattern: copy whole-block multiples only
        const size_t cc = c;
        ck(cudaMemcpy(static_cast<char*>(d.p) + off, h.data(), cc, cudaMemcpyHostToDevice));
    }
}

void report(const char* name, double ms_new, double ms_old, double bytes, double peak) {
    const double gbn = bytes / ms_new / 1e6;
    if (ms_old > 0)
        std::printf("%-58s new %8.4f ms %7.1f GB/s (%5.1f%% of peak)   old %8.4f ms %7.1f GB/s   new/old %.2fx\n", name, ms_new, gbn, 100 * gbn / peak,
                    ms_old, bytes / ms_old / 1e6, ms_old / ms_new);
    else
        std::printf("%-58s new %8.4f ms %7.1f GB/s (%5.1f%% of peak)\n", name, ms_new, gbn, 100 * gbn / peak);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_iters = std::atoi(argv[1]);
    ck(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const double peak = 2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9;   // GB/s
    std::printf("device %s, theoretical peak %.0f GB/s\n", prop.name, peak);
    {   // achievable read bandwidth: a plain streaming read
        const size_t n = 512u << 20;
        Dev buf(n), sink(4096);
        ck(cudaMemset(buf.p, 1, n));
        const double ms = time_ms([&](int) { ck(cudaMemcpyAsync(sink.p, buf.p, 1, cudaMemcpyDeviceToDevice, S)); });
        (void) ms;
        // device-to-device copy moves 2x bytes; use it as the reference
        Dev dst(n);
        const double ms2 = time_ms([&](int) { ck(cudaMemcpyAsync(dst.p, buf.p, n, cudaMemcpyDeviceToDevice, S)); });
        std::printf("reference: d2d copy of 512 MiB %.3f ms = %.1f GB/s read+write (so %.1f GB/s each way)\n", ms2, 2.0 * n / ms2 / 1e6, 1.0 * n / ms2 / 1e6);
    }
    struct C { const char* name; int type; int K, n_out; };
    // ------------- single matrix, ncols 1 and 4: new vs old
    const C singles[] = {
        {"Q4_K 1536 -> 24576 rows (16 experts' worth, one matrix)", own::kTypeQ4_K, 1536, 24576},
        {"Q6_K 1536 -> 24576 rows (16 experts' worth, one matrix)", own::kTypeQ6_K, 1536, 24576},
        {"Q8_0 3072 -> 8192", own::kTypeQ8_0, 3072, 8192},
        {"Q8_0 8192 -> 3072", own::kTypeQ8_0, 8192, 3072},
        {"Q8_0 3072 -> 13824 (dense FFN)", own::kTypeQ8_0, 3072, 13824},
        {"Q8_0 1024 -> 16384 (attn q_b, 64 heads)", own::kTypeQ8_0, 1024, 16384},
        {"Q8_0 3072 -> 576 (kv_a)", own::kTypeQ8_0, 3072, 576},
        {"Q8_0 192 -> 512 x 64 heads as one matrix (k_b)", own::kTypeQ8_0, 192, 512 * 64},
    };
    for (const C& c : singles)
        for (int ncols : {1, 4}) {
            const size_t wb = rb(c.type, c.K) * c.n_out;
            const int copies = (int) std::max<size_t>(1, std::min<size_t>(8, (192u << 20) / wb));
            std::vector<Dev*> w;
            for (int i = 0; i < copies; ++i) { w.push_back(new Dev(wb)); fill_weights(*w.back(), c.type, 7 + i); }
            Dev x((size_t) c.K * ncols * 4), xi(own::act_size(c.K, ncols)), xo(strata::kernels::native_q8_1_bytes(c.K, ncols)), y((size_t) c.n_out * ncols * 4);
            std::vector<float> hx((size_t) c.K * ncols);
            std::mt19937 r(3);
            std::normal_distribution<float> nd;
            for (auto& v : hx) v = nd(r);
            ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            own::quantize_act((float*) x.p, xi.p, c.K, ncols, S);
            strata::kernels::native_quantize_q8_1((float*) x.p, xo.p, c.K, ncols, S);
            const double mn = time_ms([&](int i) { own::mmvq(c.type, w[i % copies]->p, xi.p, (float*) y.p, c.K, c.n_out, ncols, S); });
            const double mo = time_ms([&](int i) { strata::kernels::native_mmvq(c.type, w[i % copies]->p, xo.p, (float*) y.p, c.K, c.n_out, ncols, S); });
            char nm[160];
            std::snprintf(nm, sizeof nm, "%s ncols %d", c.name, ncols);
            report(nm, mn, mo, (double) wb, peak);
            for (auto* d : w) delete d;
        }
    // ------------- the expert shapes through the grouped / window entry points (new only)
    for (int type : {own::kTypeQ4_K, own::kTypeQ6_K}) {
        const int K = 1536, n_out = 1536, slots = 64;
        const size_t stride = rb(type, K) * n_out;
        Dev g(stride * slots), u(stride * slots);
        fill_weights(g, type, 1);
        fill_weights(u, type, 2);
        std::mt19937 r(9);
        for (int ncols : {1, 2, 4, 8}) {
            const int entries = 16 * ncols;
            std::vector<int32_t> ids(entries);
            // the same 16 experts for every token, sorted: runs of `ncols` share a weight load
            std::vector<int> pick(slots);
            for (int i = 0; i < slots; ++i) pick[i] = i;
            std::shuffle(pick.begin(), pick.end(), r);
            std::vector<int> e16(pick.begin(), pick.begin() + 16);
            std::sort(e16.begin(), e16.end());
            for (int e = 0; e < 16; ++e)
                for (int t = 0; t < ncols; ++t) ids[e * ncols + t] = e16[e];
            Dev di(entries * 4), xi(own::act_size(K, entries)), x(K * 4 * (size_t) entries), yg((size_t) entries * n_out * 4), yu((size_t) entries * n_out * 4);
            ck(cudaMemcpy(di.p, ids.data(), entries * 4, cudaMemcpyHostToDevice));
            std::vector<float> hx((size_t) K * entries);
            std::normal_distribution<float> nd;
            for (auto& v : hx) v = nd(r);
            ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            own::quantize_act((float*) x.p, xi.p, K, entries, S);
            const double bytes = 16.0 * stride;
            char nm[160];
            if (type == own::kTypeQ4_K) {
                const double m = time_ms([&](int) { own::mmvq_window_pair(type, g.p, stride, u.p, stride, xi.p, own::act_size(K, 1), (float*) yg.p, (float*) yu.p, K, n_out, entries, (int32_t*) di.p, ncols, S); });
                std::snprintf(nm, sizeof nm, "%s gate+up pair, 16 experts, window of %d tokens (%d entries)", "Q4_K 1536x1536", ncols, entries);
                report(nm, m, 0, 2 * bytes, peak);
                if (ncols == 1) {
                    const double m2 = time_ms([&](int) { own::mmvq_grouped_pair(type, g.p, stride, u.p, stride, xi.p, own::act_size(K, 1), (float*) yg.p, (float*) yu.p, K, n_out, 16, S, (int32_t*) di.p, 1); });
                    report("Q4_K 1536x1536 gate+up pair, 16 experts, grouped_pair", m2, 0, 2 * bytes, peak);
                    const double m3 = time_ms([&](int) { own::mmvq_grouped_context(type, g.p, stride, xi.p, 0, (float*) yg.p, K, n_out, 16, S, (int32_t*) di.p, 1); });
                    report("Q4_K 1536x1536 gate only, 16 experts, grouped_context", m3, 0, bytes, peak);
                }
            } else {
                const double m = time_ms([&](int) { own::mmvq_window(type, g.p, stride, xi.p, own::act_size(K, 1), (float*) yg.p, K, n_out, entries, S, (int32_t*) di.p); });
                std::snprintf(nm, sizeof nm, "%s down, 16 experts, window of %d tokens (%d entries)", "Q6_K 1536x1536", ncols, entries);
                report(nm, m, 0, bytes, peak);
            }
        }
    }
    // ------------- LM head (BF16) new vs old
    {
        const int K = 3072, n_out = 120832;
        Dev w((size_t) K * n_out * 2), x(K * 4 * 4), y((size_t) n_out * 4 * 4);
        ck(cudaMemset(w.p, 0x3c, w.n));
        ck(cudaMemset(x.p, 0, x.n));
        for (int ncols : {1, 4}) {
            const double mn = time_ms([&](int) { own::bf16_gemv_cols((float*) x.p, (const uint16_t*) w.p, (float*) y.p, K, n_out, ncols, S); });
            const double mo = time_ms([&](int) { strata::kernels::bf16_gemv_fp32_mmvf_cols((float*) x.p, (const uint16_t*) w.p, (float*) y.p, K, n_out, ncols, S); });
            char nm[96];
            std::snprintf(nm, sizeof nm, "BF16 LM head 3072 x 120832 ncols %d", ncols);
            report(nm, mn, mo, (double) w.n, peak);
        }
    }
    ck(cudaStreamDestroy(S));
    return 0;
}
