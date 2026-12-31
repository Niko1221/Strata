// Per-call microbenchmark of the own decode matvecs against main's shared native_mmvq run as a black box: ms per call,
// GB/s of weight traffic and the old/new ratio for the Hy4 shapes. Not a ctest. usage: decode_bench [iters] [section]
// sections: single (dense matrices, ncols 1..16), heads (per-head k_b / v_b), windows (expert windows of 2..16 tokens),
//           variants (striped / compact / grouped), bf16, all (default)
// "old" for a variant main has no counterpart of is main's plain native_mmvq over a matrix of the same weight bytes and
// the same number of columns (more than 8 columns: two calls, the old kernel's limit is 8).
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
#include <string>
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
double g_peak = 448;

/// ms per call: the median of five timed batches of g_iters calls (the box is shared, one batch is noisy by 10 %)
double time_ms(const std::function<void(int)>& fn) {
    for (int i = 0; i < 20; ++i) fn(i);
    ck(cudaStreamSynchronize(S));
    std::vector<double> batch;
    for (int rep = 0; rep < 5; ++rep) {
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, S);
        for (int i = 0; i < g_iters; ++i) fn(i + rep * g_iters);
        cudaEventRecord(b, S);
        ck(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        batch.push_back(ms / g_iters);
    }
    std::sort(batch.begin(), batch.end());
    return batch[2];
}

size_t rb(int type, int K) { return own::mmvq_weight_bytes(type, K, 1); }

void fill_weights(Dev& d, int type, uint32_t seed) {
    std::mt19937 r(seed);
    std::vector<uint8_t> h(std::min<size_t>(d.n, 1 << 24));
    for (auto& b : h) b = (uint8_t) r();
    const int blk = type == own::kTypeQ8_0 ? 34 : type == own::kTypeQ4_K ? 144 : 210;
    for (size_t i = 0; i + blk <= h.size(); i += blk) {
        const uint16_t d16 = 0x1800;   // plausible scales so nothing is inf / nan
        if (type == own::kTypeQ6_K) std::memcpy(&h[i + 208], &d16, 2);
        else { std::memcpy(&h[i], &d16, 2); if (type == own::kTypeQ4_K) std::memcpy(&h[i + 2], &d16, 2); }
    }
    for (size_t off = 0; off < d.n; off += h.size())
        ck(cudaMemcpy(static_cast<char*>(d.p) + off, h.data(), std::min(h.size(), d.n - off), cudaMemcpyHostToDevice));
}

/// Both images of `cols` columns of N(0,1): the own decode image and main's Q8_1 image.
struct Imgs {
    Dev x, nu, old;
    int K, cols;
    Imgs(int K_, int cols_)
        : x((size_t) K_ * cols_ * 4), nu(own::act_size(K_, cols_)), old(strata::kernels::native_q8_1_bytes(K_, 1) * (size_t) cols_), K(K_), cols(cols_) {
        std::mt19937 r(3);
        std::normal_distribution<float> nd;
        std::vector<float> hx((size_t) K * cols);
        for (auto& v : hx) v = nd(r);
        ck(cudaMemcpy(x.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        own::quantize_act((float*) x.p, nu.p, K, cols, S);
        for (int c = 0; c < cols; ++c)
            strata::kernels::native_quantize_q8_1((float*) x.p + (size_t) c * K, static_cast<char*>(old.p) + c * strata::kernels::native_q8_1_bytes(K, 1), K, 1, S);
        ck(cudaStreamSynchronize(S));
    }
};

/// main's native_mmvq for any column count (its limit is 8 columns a call)
void old_mmvq(int type, const void* w, const Imgs& im, float* y, int K, int n_out, int ncols) {
    const size_t col = strata::kernels::native_q8_1_bytes(K, 1);
    for (int c = 0; c < ncols; c += 8) {
        const int n = std::min(8, ncols - c);
        strata::kernels::native_mmvq(type, w, static_cast<const char*>(im.old.p) + c * col, y + (size_t) c * n_out, K, n_out, n, S);
    }
}

void report(const std::string& name, double ms_new, double ms_old, double bytes) {
    const double gbn = bytes / ms_new / 1e6;
    if (ms_old > 0)
        std::printf("%-66s new %8.4f ms %6.1f GB/s (%5.1f%%)  old %8.4f ms %6.1f GB/s  old/new %.2fx %s\n", name.c_str(), ms_new, gbn, 100 * gbn / g_peak, ms_old,
                    bytes / ms_old / 1e6, ms_old / ms_new, ms_old / ms_new >= 0.95 ? "" : "  <-- below 0.95x");
    else
        std::printf("%-66s new %8.4f ms %6.1f GB/s (%5.1f%%)\n", name.c_str(), ms_new, gbn, 100 * gbn / g_peak);
    std::fflush(stdout);
}

struct Stack {   // weight copies rotated so the L2 does not serve the repeat
    std::vector<Dev*> w;
    Stack(size_t bytes, int type, uint32_t seed) {
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(8, (192u << 20) / bytes));
        for (int i = 0; i < copies; ++i) { w.push_back(new Dev(bytes)); fill_weights(*w.back(), type, seed + i); }
    }
    ~Stack() { for (auto* d : w) delete d; }
    const void* at(int i) const { return w[i % w.size()]->p; }
};

void section_single() {
    struct C { const char* name; int type; int K, n_out; };
    const C cs[] = {
        {"Q8_0 3072 -> 8192", own::kTypeQ8_0, 3072, 8192},
        {"Q8_0 8192 -> 3072", own::kTypeQ8_0, 8192, 3072},
        {"Q8_0 3072 -> 13824 (dense FFN)", own::kTypeQ8_0, 3072, 13824},
        {"Q8_0 1024 -> 16384 (q_b, 64 heads)", own::kTypeQ8_0, 1024, 16384},
        {"Q8_0 3072 -> 576 (kv_a)", own::kTypeQ8_0, 3072, 576},
        {"Q4_K 1536 -> 24576 (16 experts' worth)", own::kTypeQ4_K, 1536, 24576},
        {"Q6_K 1536 -> 24576 (16 experts' worth)", own::kTypeQ6_K, 1536, 24576},
    };
    for (const C& c : cs) {
        const size_t wb = rb(c.type, c.K) * c.n_out;
        Stack st(wb, c.type, 7);
        Imgs im(c.K, 16);
        Dev y((size_t) c.n_out * 16 * 4);
        for (int ncols : {1, 2, 3, 4, 6, 8, 12, 16}) {
            const double mn = time_ms([&](int i) { own::mmvq(c.type, st.at(i), im.nu.p, (float*) y.p, c.K, c.n_out, ncols, S); });
            const double mo = time_ms([&](int i) { old_mmvq(c.type, st.at(i), im, (float*) y.p, c.K, c.n_out, ncols); });
            report(std::string(c.name) + " ncols " + std::to_string(ncols), mn, mo, (double) wb);
        }
    }
}

void section_heads() {
    // k_b: [192 -> 512] and v_b: [512 -> 256] per head, 64 heads, Q8_0; T columns a head (the verify window)
    struct C { const char* name; int K, n_out; };
    const C cs[] = {{"k_b 192 -> 512 x 64 heads", 192, 512}, {"v_b 512 -> 256 x 64 heads", 512, 256}};
    for (const C& c : cs) {
        const size_t stride = own::mmvq_weight_bytes(own::kTypeQ8_0, c.K, c.n_out);
        Stack st(stride * 64, own::kTypeQ8_0, 11);
        for (int T : {1, 2, 4, 8, 16}) {
            Imgs im(c.K, 64 * T);   // head h's T columns at h * T
            Dev y((size_t) c.n_out * 64 * T * 4);
            const double mn = time_ms([&](int i) { own::mmvq_grouped_multi(own::kTypeQ8_0, st.at(i), stride, im.nu.p, own::act_size(c.K, T), (float*) y.p, c.K, c.n_out, 64, T, S, nullptr); });
            // old: what the engine does without a grouped kernel: one native_mmvq (T columns, 8 a call) a head
            const size_t colo = strata::kernels::native_q8_1_bytes(c.K, 1);
            const double mo = time_ms([&](int i) {
                for (int h = 0; h < 64; ++h)
                    for (int c0 = 0; c0 < T; c0 += 8)
                        strata::kernels::native_mmvq(own::kTypeQ8_0, static_cast<const char*>(st.at(i)) + h * stride, static_cast<const char*>(im.old.p) + ((size_t) h * T + c0) * colo,
                                                     (float*) y.p + ((size_t) h * T + c0) * c.n_out, c.K, c.n_out, std::min(8, T - c0), S);
            });
            report(std::string(c.name) + " grouped_multi T " + std::to_string(T) + "  (old: 64 per-head calls)", mn, mo, (double) stride * 64);
        }
    }
}

void section_windows() {
    const int K = 1536, n_out = 1536, slots = 64;
    std::mt19937 r(9);
    for (int type : {own::kTypeQ4_K, own::kTypeQ6_K}) {
        const size_t stride = rb(type, K) * n_out;
        Dev g(stride * slots), u(stride * slots);
        fill_weights(g, type, 1);
        fill_weights(u, type, 2);
        for (int T : {1, 2, 4, 8, 16}) {
            const int entries = 16 * T;
            std::vector<int> pick(slots);
            for (int i = 0; i < slots; ++i) pick[i] = i;
            std::shuffle(pick.begin(), pick.end(), r);
            std::vector<int> e16(pick.begin(), pick.begin() + 16);
            std::sort(e16.begin(), e16.end());
            std::vector<int32_t> ids(entries);
            for (int e = 0; e < 16; ++e) for (int t = 0; t < T; ++t) ids[e * T + t] = e16[e];   // the 16 experts, T tokens each
            Dev di(entries * 4), yg((size_t) entries * n_out * 4), yu((size_t) entries * n_out * 4);
            ck(cudaMemcpy(di.p, ids.data(), entries * 4, cudaMemcpyHostToDevice));
            Imgs im(K, entries);
            const double bytes = 16.0 * stride * (type == own::kTypeQ4_K ? 2 : 1);
            // old: plain native_mmvq, T columns, over 16 experts' worth of rows (once or twice for gate and up)
            Stack big(rb(type, K) * 24576, type, 3);
            Dev yo((size_t) 24576 * 16 * 4);
            Imgs imo(K, 16);
            const double mo = time_ms([&](int i) {
                old_mmvq(type, big.at(i), imo, (float*) yo.p, K, 24576, std::min(T, 16));
                if (type == own::kTypeQ4_K) old_mmvq(type, big.at(i + 1), imo, (float*) yo.p, K, 24576, std::min(T, 16));
            });
            char nm[160];
            if (type == own::kTypeQ4_K) {
                const double m = time_ms([&](int) { own::mmvq_window_pair(type, g.p, stride, u.p, stride, im.nu.p, own::act_size(K, 1), (float*) yg.p, (float*) yu.p, K, n_out, entries, (int32_t*) di.p, T, S); });
                std::snprintf(nm, sizeof nm, "Q4_K gate+up window_pair, %d tokens (%d entries)", T, entries);
                report(nm, m, mo, bytes);
            } else {
                const double m = time_ms([&](int) { own::mmvq_window(type, g.p, stride, im.nu.p, own::act_size(K, 1), (float*) yg.p, K, n_out, entries, S, (int32_t*) di.p); });
                std::snprintf(nm, sizeof nm, "Q6_K down window, %d tokens (%d entries)", T, entries);
                report(nm, m, mo, bytes);
            }
        }
    }
}

void section_variants() {
    // striped / compact / grouped at one token per entry: 16 experts, entries = 16 * T (each entry its own activation and
    // expert id, runs share nothing in these forms); old = plain native_mmvq ncols 1 over the same weight bytes
    const int K = 1536, n_out = 1536, slots = 64;
    std::mt19937 r(9);
    for (int type : {own::kTypeQ4_K, own::kTypeQ6_K}) {
        const size_t stride = rb(type, K) * n_out;
        Dev g(stride * slots), u(stride * slots);
        fill_weights(g, type, 1);
        fill_weights(u, type, 2);
        for (int T : {1, 2, 4}) {
            const int entries = 16 * T;
            std::vector<int32_t> ids(entries);
            for (int e = 0; e < entries; ++e) ids[e] = (e * 5 + 3) % slots;
            Dev di(entries * 4), yg((size_t) entries * n_out * 4), yu((size_t) entries * n_out * 4);
            ck(cudaMemcpy(di.p, ids.data(), entries * 4, cudaMemcpyHostToDevice));
            Imgs im(K, entries);
            Stack big(rb(type, K) * n_out * entries, type, 3);
            Dev yo((size_t) n_out * entries * 4);
            Imgs imo(K, 1);
            const double bytes = (double) stride * entries;
            const double mo1 = time_ms([&](int i) { old_mmvq(type, big.at(i), imo, (float*) yo.p, K, n_out * entries, 1); });
            const size_t col = own::act_size(K, 1);
            char nm[160];
            const double a = time_ms([&](int) { own::mmvq_grouped_context(type, g.p, stride, im.nu.p, col, (float*) yg.p, K, n_out, entries, S, (int32_t*) di.p, 1); });
            std::snprintf(nm, sizeof nm, "%s grouped_context, %d entries (old: ncols-1 over equal bytes)", type == own::kTypeQ4_K ? "Q4_K" : "Q6_K", entries);
            report(nm, a, mo1, bytes);
            const double b = time_ms([&](int) { own::mmvq_grouped_compact_miss(type, g.p, stride, im.nu.p, col, (float*) yg.p, K, n_out, entries, S, (int32_t*) di.p, 1); });
            std::snprintf(nm, sizeof nm, "%s compact_miss, %d entries", type == own::kTypeQ4_K ? "Q4_K" : "Q6_K", entries);
            report(nm, b, mo1, bytes);
            const double c = time_ms([&](int) { own::mmvq_window_striped(type, g.p, stride, im.nu.p, col, (float*) yg.p, K, n_out, entries, S, (int32_t*) di.p, 8); });
            std::snprintf(nm, sizeof nm, "%s window_striped (8 stripes), %d entries", type == own::kTypeQ4_K ? "Q4_K" : "Q6_K", entries);
            report(nm, c, mo1, bytes);
            if (type == own::kTypeQ4_K) {
                Stack big2(rb(type, K) * n_out * entries * 2, type, 4);
                Dev yo2((size_t) n_out * entries * 4);
                const double mo2 = time_ms([&](int i) { old_mmvq(type, big2.at(i), imo, (float*) yo2.p, K, n_out * entries * 2, 1); });
                const double d = time_ms([&](int) { own::mmvq_grouped_compact_pair(type, g.p, stride, u.p, stride, im.nu.p, col, (float*) yg.p, (float*) yu.p, K, n_out, entries, S, (int32_t*) di.p, 1); });
                std::snprintf(nm, sizeof nm, "Q4_K compact_pair gate+up, %d entries", entries);
                report(nm, d, mo2, 2 * bytes);
                const double e = time_ms([&](int) { own::mmvq_window_striped_pair(type, g.p, stride, u.p, stride, im.nu.p, col, (float*) yg.p, (float*) yu.p, K, n_out, entries, S, (int32_t*) di.p, 8); });
                std::snprintf(nm, sizeof nm, "Q4_K window_striped_pair (8 stripes), %d entries", entries);
                report(nm, e, mo2, 2 * bytes);
            }
        }
    }
}

/// Narrow Q8_0 shapes (few rows, long K), old vs new at 1..16 columns
void section_narrow() {
    struct C { const char* name; int K, n_out; };
    const C cs[] = {{"Q8_0 3072 -> 576 (kv_a)", 3072, 576}, {"Q8_0 3072 -> 128", 3072, 128}, {"Q8_0 3072 -> 1024", 3072, 1024},
                    {"Q8_0 2048 -> 1024", 2048, 1024}, {"Q8_0 8192 -> 256", 8192, 256}};
    for (const C& c : cs) {
        const size_t wb = rb(own::kTypeQ8_0, c.K) * c.n_out;
        Stack st(wb, own::kTypeQ8_0, 5);
        Imgs im(c.K, 16);
        Dev y((size_t) c.n_out * 16 * 4);
            for (int ncols : {1, 2, 4, 8, 16}) {
                const double mn = time_ms([&](int i) { own::mmvq(own::kTypeQ8_0, st.at(i), im.nu.p, (float*) y.p, c.K, c.n_out, ncols, S); });
                const double mo = time_ms([&](int i) { old_mmvq(own::kTypeQ8_0, st.at(i), im, (float*) y.p, c.K, c.n_out, ncols); });
                report(std::string(c.name) + " ncols " + std::to_string(ncols), mn, mo, (double) wb);
            }
    }
}

void section_bf16() {
    const int K = 3072, n_out = 120832;
    Dev w((size_t) K * n_out * 2), x((size_t) K * 16 * 4), y((size_t) n_out * 16 * 4);
    ck(cudaMemset(w.p, 0x3c, w.n));
    ck(cudaMemset(x.p, 0, x.n));
    for (int ncols : {1, 2, 4, 8, 16}) {
        const double mn = time_ms([&](int) { own::bf16_gemv_cols((float*) x.p, (const uint16_t*) w.p, (float*) y.p, K, n_out, ncols, S); });
        const double mo = time_ms([&](int) { strata::kernels::bf16_gemv_fp32_mmvf_cols((float*) x.p, (const uint16_t*) w.p, (float*) y.p, K, n_out, ncols, S); });
        report("BF16 LM head 3072 x 120832 ncols " + std::to_string(ncols), mn, mo, (double) w.n);
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_iters = std::atoi(argv[1]);
    const std::string sec = argc > 2 ? argv[2] : "all";
    ck(cudaStreamCreate(&S));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int mem_clock_khz = 0;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    ck(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
#else
    mem_clock_khz = prop.memoryClockRate;
#endif
    g_peak = 2.0 * mem_clock_khz * 1e3 * (prop.memoryBusWidth / 8) / 1e9;
    std::printf("device %s, theoretical peak %.0f GB/s\n", prop.name, g_peak);
    if (sec == "all" || sec == "single") section_single();
    if (sec == "all" || sec == "heads") section_heads();
    if (sec == "all" || sec == "windows") section_windows();
    if (sec == "all" || sec == "variants") section_variants();
    if (sec == "all" || sec == "narrow") section_narrow();
    if (sec == "all" || sec == "bf16") section_bf16();
    ck(cudaStreamDestroy(S));
    return 0;
}
