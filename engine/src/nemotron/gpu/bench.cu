// gpu: diagnostic micro-benchmark (--bench-gpu)

#include "internal.hpp"

namespace strata::nemotron {


// ---------------------------------------------------------------- diagnostic micro-benchmark (--bench-gpu)
void gpu_microbench(const Geometry& g, const Weights& w, int iters) {
    const GgufFile& f = *w.file;
    const LayerWeights* ml = nullptr;
    for (const auto& lw : w.layers) if (lw.is_moe) { ml = &lw; break; }
    if (!ml) return;
    const int64_t e = (int64_t)g.n_embd, ff = (int64_t)g.expert_ff;
    const int up_type = (int)ml->ffn_up_exps->type;
    const size_t up_rb = strata::quant::row_bytes(up_type, e);
    const size_t up_bytes = (size_t)ff * up_rb;
    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st), "bench stream");
    void* d_up = nullptr;
    cu(cudaMalloc(&d_up, up_bytes), "d_up");
    cu(cudaMemcpy(d_up, f.tensor_data(*ml->ffn_up_exps), up_bytes, cudaMemcpyHostToDevice), "up copy");
    float* d_x = nullptr;
    cu(cudaMalloc(&d_x, (size_t)e * sizeof(float)), "d_x");
    {
        float* h_x = nullptr;
        cu(cudaHostAlloc((void**)&h_x, (size_t)e * sizeof(float), cudaHostAllocDefault), "h_x");
        for (int64_t i = 0; i < e; ++i) h_x[i] = (float)((i % 17) - 8) * 0.01f;
        cu(cudaMemcpy(d_x, h_x, (size_t)e * sizeof(float), cudaMemcpyHostToDevice), "x copy");
        cu(cudaFreeHost(h_x), "h_x");
    }
    void* d_xq = nullptr;
    cu(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes((int)e, 1)), "d_xq1");
    void* d_xq8 = nullptr;
    cu(cudaMalloc(&d_xq8, strata::kernels::native_q8_1_bytes((int)e, 8)), "d_xq8");
    float* d_x8 = nullptr;
    cu(cudaMalloc(&d_x8, (size_t)8 * (size_t)e * sizeof(float)), "d_x8");
    for (int k = 0; k < 8; ++k)
        cu(cudaMemcpy(d_x8 + (size_t)k * (size_t)e, d_x, (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice), "x8 col");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, (int)e, 1, st);
    strata::kernels::native_quantize_q8_1(d_x8, d_xq8, (int)e, 8, st);
    float* d_y = nullptr;
    cu(cudaMalloc(&d_y, (size_t)8 * (size_t)e * sizeof(float)), "d_y");
    cu(cudaStreamSynchronize(st), "bench sync");
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a), "ev a");
    cu(cudaEventCreate(&b), "ev b");
    auto report = [&](const char* what, double bytes_per_call) {
        float ms = 0;
        cu(cudaEventElapsedTime(&ms, a, b), "elapsed");
        const double us = ms * 1000.0 / iters;
        std::printf("bench %-10s: %8.1f us/call  %7.2f GB/s  (%.2f MB/call)\n", what, us, bytes_per_call / (us * 1e3), bytes_per_call / 1048576.0);
        std::fflush(stdout);
    };
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq(up_type, d_up, d_xq, d_y, (int)e, (int)ff, 1, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("mmvq1", (double)up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq(up_type, d_up, d_xq8, d_y, (int)e, (int)ff, 8, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("mmvq8", 8.0 * (double)up_bytes);
    {
        // STRATA_NEMOTRON_BENCH_BITCMP=1: is native_mmvq with ncols columns bitwise the same as ncols single-column
        // runs?  The verify window of a drafter is only parity-safe when the answer is yes.
        if (std::getenv("STRATA_NEMOTRON_BENCH_BITCMP") != nullptr) {
            std::vector<float> one((size_t)ff), many((size_t)8 * (size_t)ff);
            strata::kernels::native_mmvq(up_type, d_up, d_xq, d_y, (int)e, (int)ff, 1, st);
            cu(cudaStreamSynchronize(st), "bc sync");
            cu(cudaMemcpy(one.data(), d_y, (size_t)ff * sizeof(float), cudaMemcpyDeviceToHost), "bc one");
            for (const int m : {2, 4, 8}) {
                strata::kernels::native_mmvq(up_type, d_up, d_xq8, d_y, (int)e, (int)ff, m, st);
                cu(cudaStreamSynchronize(st), "bc sync m");
                cu(cudaMemcpy(many.data(), d_y, (size_t)m * (size_t)ff * sizeof(float), cudaMemcpyDeviceToHost), "bc many");
                int bad = 0, first = -1;
                double maxabs = 0.0;
                for (int c = 0; c < m; ++c)
                    for (int i = 0; i < (int)ff; ++i) {
                        const float a = one[(size_t)i], b = many[(size_t)c * (size_t)ff + (size_t)i];
                        if (std::memcmp(&a, &b, sizeof(float)) != 0) {
                            if (first < 0) first = i;
                            ++bad;
                            const double d = std::fabs((double)a - (double)b);
                            if (d > maxabs) maxabs = d;
                        }
                    }
                std::printf("bitcmp ncols=%d: differ %d of %d, first col %d row %d, maxabs %.3g\n", m, bad,
                            (int)ff * m, first >= 0 ? 0 : -1, first, maxabs);
                std::fflush(stdout);
            }
        }
    }
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_quantize_q8_1(d_x, d_xq, (int)e, 1, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("quant1", (double)e * 4.0);
    void* h_pin = nullptr;
    cu(cudaHostAlloc(&h_pin, up_bytes, cudaHostAllocDefault), "h_pin");
    std::memset(h_pin, 0, up_bytes);
    void* h_page = std::malloc(up_bytes);
    std::memset(h_page, 0, up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) cudaMemcpyAsync(d_up, h_page, up_bytes, cudaMemcpyHostToDevice, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("h2d_page", (double)up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) cudaMemcpyAsync(d_up, h_pin, up_bytes, cudaMemcpyHostToDevice, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("h2d_pin", (double)up_bytes);
    std::free(h_page);
    cu(cudaFreeHost(h_pin), "h_pin");
    {
        // TC prefill GEMM: the up shape (N=ff, K=e) against the down shape (N=e, K=ff)
        const int dn_type = (int)ml->ffn_down_exps->type;
        const size_t dn_rb = strata::quant::row_bytes(dn_type, ff);
        const size_t dn_bytes = (size_t)e * dn_rb;
        void* d_dn = nullptr;
        cu(cudaMalloc(&d_dn, dn_bytes), "d_dn");
        cu(cudaMemcpy(d_dn, f.tensor_data(*ml->ffn_down_exps), dn_bytes, cudaMemcpyHostToDevice), "dn copy");
        static const int kBenchTs[] = {64, 128, 256, 384, 512};
        int tList[5], nT = 0;
        if (const char* bs = std::getenv("STRATA_NEMOTRON_BENCH_T")) {
            const int v = std::atoi(bs);
            if (v > 0) tList[nT++] = v;
        }
        if (!nT) { nT = (int)(sizeof kBenchTs / sizeof *kBenchTs); for (int i = 0; i < nT; ++i) tList[i] = kBenchTs[i]; }
        const int T = tList[nT - 1];
        const size_t xqe = (size_t)T * (e / 32) * 36, xqf = (size_t)T * (ff / 32) * 36;
        void *d_xqe = nullptr, *d_xqf = nullptr;
        float *d_yf = nullptr, *d_ye = nullptr;
        cu(cudaMalloc(&d_xqe, xqe), "xqe"); cu(cudaMalloc(&d_xqf, xqf), "xqf");
        cu(cudaMalloc(&d_yf, (size_t)T * ff * sizeof(float)), "yf"); cu(cudaMalloc(&d_ye, (size_t)T * e * sizeof(float)), "ye");
        cu(cudaMemset(d_xqe, 0, xqe), "m1"); cu(cudaMemset(d_xqf, 0, xqf), "m2");
        // STRATA_NEMOTRON_BENCH_POOL=n replays the n expert weight blocks of a layer instead of one: the engine
        // hands every group a different block, and if the in-situ rate drop is L2 or DRAM behaviour, the curve
        // follows the pool size while a single reused block stays at the peak the plan quotes.
        int pool = 1;
        if (const char* ps = std::getenv("STRATA_NEMOTRON_BENCH_POOL")) pool = std::max(1, std::atoi(ps));
        std::vector<void*> up_pool, dn_pool;
        for (int i = 0; i < pool; ++i) {
            void* u = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&u, up_bytes) != cudaSuccess || cudaMalloc(&d, dn_bytes) != cudaSuccess) break;
            cu(cudaMemcpy(u, f.tensor_data(*ml->ffn_up_exps), up_bytes, cudaMemcpyHostToDevice), "up pool copy");
            cu(cudaMemcpy(d, f.tensor_data(*ml->ffn_down_exps), dn_bytes, cudaMemcpyHostToDevice), "dn pool copy");
            up_pool.push_back(u);
            dn_pool.push_back(d);
        }
        auto prefill = [&](void* xq, int ty, void* w, float* y, int64_t N, int64_t K, const char* tag, int rows,
                           const std::vector<void*>& wp) {
            cu(cudaEventRecord(a, st), "ev");
            for (int i = 0; i < iters; ++i)
                strata::kernels::dense_i8_tc_prefill_from_q8(xq, ty, wp.empty() ? w : wp[(size_t)i % wp.size()],
                                                             y, rows, N, K, N, 0.0f, st);
            cu(cudaEventRecord(b, st), "ev");
            cu(cudaStreamSynchronize(st), "sync");
            float ms = 0; cu(cudaEventElapsedTime(&ms, a, b), "el");
            const double us = ms * 1000.0 / iters;
            const double tflops = 2.0 * rows * (double)N * (double)K / (us * 1e-6) / 1e12;
            std::printf("bench %-10s: %8.1f us/call (T=%d N=%lld K=%lld pool=%d) %6.2f TFLOP/s  %6.2f GB/s\n",
                        tag, us, rows, (long long)N, (long long)K, (int)wp.size() ? (int)wp.size() : 1, tflops,
                        (double)(rows * (size_t)(N / 32) * 36 + (size_t)N * strata::quant::row_bytes(ty, K)
                                 + (size_t)rows * N * sizeof(float)) / (us * 1e3));
            std::fflush(stdout);
        };
        for (int ti = 0; ti < nT; ++ti) {
            const int rows = tList[ti];
            prefill(d_xqe, up_type, d_up, d_yf, ff, e, "tc_up", rows, up_pool);
            prefill(d_xqf, dn_type, d_dn, d_ye, e, ff, "tc_down", rows, dn_pool);
        }
        for (void* p : up_pool) cudaFree(p);
        for (void* p : dn_pool) cudaFree(p);
        cudaFree(d_dn); cudaFree(d_xqe); cudaFree(d_xqf); cudaFree(d_yf); cudaFree(d_ye);
    }
    cu(cudaEventDestroy(a), "ev");
    cu(cudaEventDestroy(b), "ev");
}
}  // namespace strata::nemotron
