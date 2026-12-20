// ncx_pptest.inc - `ncx pptest`: unit test + microbench of the INT8 trunk prefill GEMM (NCX_PP_DP4A=1 selects DP4A), no model.
// Random S8_K-like weights (int8 q[N][K], float scale per 64 columns) and random bf16 activations; compares, for the shapes of the trunk matrices,
//   old = k_dequant_q8 -> nc_bf16_linear   and   new = INT8 GEMM (x16 and x8 planes)
// against a double-precision host reference on a few rows, and times old and new.
// Included by ncx_main.cu before main().
#if !defined(STRATA_USE_HIP)
static void pp_fwht128_host(double* v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; ++i)
            if (!(i & len)) { const double a = v[i], b = v[i + len]; v[i] = a + b; v[i + len] = a - b; }
    for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845;
}
static int cmd_pptest() {
    const bool dp4a = pp_dp4a_requested();
    cublasHandle_t cb;
    cublasCreate(&cb);
    cudaStream_t st = nullptr;
    cublasSetStream(cb, st);
    struct Shape { int M, N, K; bool act; const char* name; };
    const Shape shapes[] = {
        {96, 3072, 3072, false, "wo-ish M96"}, {512, 18528, 3072, false, "gdp w_in M512"}, {512, 4096, 3072, false, "shared w1 M512"},
        {512, 3072, 4096, true, "shared w2 act M512"}, {300, 3072, 1536, false, "gdp wo M300"}, {512, 12288, 3072, false, "dense w1 M512"},
        {512, 3072, 12288, true, "dense w2 act M512"}, {2048, 18528, 3072, false, "gdp w_in M2048"}, {2048, 3072, 4096, true, "shared w2 act M2048"},
        {2048, 12288, 3072, false, "dense w1 M2048"},
    };
    const int MAXM = 2048, MAXK = 12288;
    if (!dp4a && !ncx::pp_trunk_init(MAXM, MAXK, 1)) { std::printf("pp_trunk_init failed (needs sm_80+)\n"); return 2; }
    uint32_t rng = 12345;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 65536.f; };
    int bad = 0;
    for (const Shape& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        std::vector<int8_t> hq((size_t)N * K);
        std::vector<float> hsc((size_t)N * (K / 64));
        std::vector<uint16_t> hx((size_t)M * K);
        for (auto& v : hq) v = (int8_t)((int)(rnd() * 255.f) - 127);
        for (auto& v : hsc) v = (0.002f + 0.004f * rnd()) * (rnd() < 0.5f ? 1.f : -1.f);
        for (size_t i = 0; i < hx.size(); ++i) {  // mixed scale, a few outliers
            float v = (rnd() - 0.5f) * 6.f;
            if ((i % 977) == 0) v *= 12.f;
            hx[i] = f2bf(v);
        }
        int8_t* dq; float* dsc; bf16 *dx, *dy_old, *dy_new, *dscr;
        CK(cudaMalloc(&dq, hq.size()));
        CK(cudaMalloc(&dsc, hsc.size() * 4));
        CK(cudaMalloc(&dx, hx.size() * 2));
        CK(cudaMalloc(&dy_old, (size_t)M * N * 2));
        CK(cudaMalloc(&dy_new, (size_t)M * N * 2));
        CK(cudaMalloc(&dscr, std::max((size_t)N * K * 2, dp4a ? ncx::pp_dp4a_bytes(M, K, true) : 0)));
        CK(cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        const float CL = 16.f;
        auto run_old = [&]() {
            if (s.act) nc_clamped_relu2_inplace(dx, (int64_t)M * K, CL, st);
            ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st);
            nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st);
        };
        // host reference for rows 0, M/3, M-1 (double), from the original activations (the act is applied in double)
        std::vector<uint16_t> hx_orig = hx;
        run_old();
        CK(cudaDeviceSynchronize());
        if (s.act) CK(cudaMemcpy(dx, hx_orig.data(), hx_orig.size() * 2, cudaMemcpyHostToDevice));  // the in-place relu2 destroyed x
        std::vector<uint16_t> hold((size_t)M * N), hnew((size_t)M * N);
        CK(cudaMemcpy(hold.data(), dy_old, hold.size() * 2, cudaMemcpyDeviceToHost));
        const int rows[3] = {0, M / 3, M - 1};
        std::vector<std::vector<double>> ref(3, std::vector<double>(N));
        for (int ri = 0; ri < 3; ++ri) {
            std::vector<double> xr(K);
            for (int k = 0; k < K; ++k) {
                double f = bf2f_host(hx_orig[(size_t)rows[ri] * K + k]);
                if (s.act) { const double c = CL * std::tanh(f / CL); f = c > 0 ? c * c : 0.0; }
                xr[k] = f;
            }
            for (int cbk = 0; cbk < K; cbk += 128) pp_fwht128_host(&xr[cbk]);
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int k = 0; k < K; ++k) a += (double)hq[(size_t)n * K + k] * hsc[(size_t)n * (K / 64) + (k >> 6)] * xr[k];
                ref[ri][n] = a;
            }
        }
        auto err = [&](const std::vector<uint16_t>& h, double& rms_rel, bool vs_old = false) {
            double se = 0, sr = 0;
            for (int ri = 0; ri < 3; ++ri)
                for (int n = 0; n < N; ++n) {
                    const size_t idx = (size_t)rows[ri] * N + n;
                    const double target = vs_old ? bf2f_host(hold[idx]) : ref[ri][n];
                    const double d = bf2f_host(h[idx]) - target;
                    se += d * d;
                    sr += target * target;
                }
            rms_rel = std::sqrt(se / (sr + 1e-30));
        };
        double e_old = 0;
        err(hold, e_old);
        std::printf("%-22s M=%d N=%d K=%d  old(%s) rel-rms vs double ref %.3e\n", s.name, M, N, K,
                    dp4a ? "dequant_q8+nc_bf16_linear" : "bf16 dequant+cublas", e_old);
        for (int x16 = 1; x16 >= 0; --x16) {
            if (!dp4a) ncx::pp_trunk_init(MAXM, MAXK, x16);
            auto run_new = [&]() {
                if (dp4a) ncx::launch_pp_dp4a_gemm_bf16(dq, dsc, dx, M, N, K, true, s.act, CL, dy_new, x16, dscr, st);
                else ncx::launch_pp_gemm_bf16(dq, dsc, dx, M, N, K, true, s.act, CL, dy_new, st);
            };
            run_new();
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hnew.data(), dy_new, hnew.size() * 2, cudaMemcpyDeviceToHost));
            double e_new = 0;
            err(hnew, e_new);
            // timing: 20 reps each, old without the in-place relu (it would change x every rep)
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int w = 0; w < 3; ++w) run_new();
            cudaEventRecord(e0, st);
            for (int r = 0; r < 20; ++r) run_new();
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            float ms_new = 0;
            cudaEventElapsedTime(&ms_new, e0, e1);
            ms_new /= 20;
            for (int w = 0; w < 3; ++w) { ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st); nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st); }
            cudaEventRecord(e0, st);
            for (int r = 0; r < 20; ++r) { ncx::launch_dequant_q8(dq, dsc, N, K, true, dscr, st); nc_bf16_linear(cb, dx, dscr, dy_old, M, N, K, st); }
            cudaEventRecord(e1, st);
            CK(cudaEventSynchronize(e1));
            float ms_old = 0;
            cudaEventElapsedTime(&ms_old, e0, e1);
            ms_old /= 20;
            const double tf = 2.0 * M * N * K / 1e12;
            bool high = e_new > 3 * e_old + 2e-3;
            if (dp4a) {
                double vs_old = 0;
                err(hnew, vs_old, true);
                const double limit = x16 ? 3 * e_old + 2e-3 : 0.03;
                high = !(e_new <= limit && vs_old <= limit && e_old < 0.01);
                std::printf("    DP4A rel-rms vs old %.3e", vs_old);
            }
            std::printf("    %s planes: rel-rms vs double ref %.3e   new %.3f ms (%.1f TOPS)   old %.3f ms   speedup %.2fx %s\n", x16 ? "x16" : "x8 ", e_new, ms_new,
                        tf / (ms_new * 1e-3), ms_old, ms_old / ms_new, high ? "  <-- ERROR HIGH" : "");
            if (high && (dp4a || x16)) ++bad;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(dq); cudaFree(dsc); cudaFree(dx); cudaFree(dy_old); cudaFree(dy_new); cudaFree(dscr);
    }

    // ---- Native S4_K / S3_K / MXFP4 QLin parity + microbench ----
    std::printf("\n--- Native sub-byte QLin (S4_K / S3_K / MXFP4) parity & microbench ---\n");
    ncx::dm_init_slots(nullptr);
    ncx::pp_trunk_init(MAXM, MAXK, 1);
    auto f16_to_f32_host = [](uint16_t h) -> float {
        const uint32_t s = (uint32_t)(h >> 15) << 31;
        const uint32_t e = (h >> 10) & 31u;
        const uint32_t m = h & 1023u;
        uint32_t u = 0;
        if (e == 0) {
            if (m == 0) u = s;
            else {
                int sh = 0;
                uint32_t mm = m;
                while (!(mm & 1024u)) { mm <<= 1; ++sh; }
                u = s | ((uint32_t)(127 - 14 - sh) << 23) | ((mm & 1023u) << 13);
            }
        } else if (e == 31) {
            u = s | 0x7f800000u | (m << 13);
        } else {
            u = s | ((e + 112u) << 23) | (m << 13);
        }
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    static const double kE2M1H[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                                      -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
    struct QSubCase { int code; const char* cname; int M, N, K; bool fwht, act, f32out; };
    const QSubCase qcases[] = {
        {ncx::C_S4_K,  "S4_K ",  1,  3072,  1536, true,  false, false},
        {ncx::C_S4_K,  "S4_K ",  4,  4096,  3072, true,  false, false},
        {ncx::C_S4_K,  "S4_K ",  1,  3072,  4096, true,  true,  false},
        {ncx::C_S4_K,  "S4_K ",  1,  3072, 12288, true,  true,  false},
        {ncx::C_S4_K,  "S4_K ",  4,  4096,  3072, true,  false, true },
        {ncx::C_S4_K,  "S4_K ", 16,  3072,  1536, true,  false, false},
        {ncx::C_S4_K,  "S4_K ", 96,  4096,  3072, true,  false, true },
        {ncx::C_S4_K,  "S4_K ", 512, 3072,  4096, true,  true,  false},
        {ncx::C_S3_K,  "S3_K ",  1,  3072,  1536, true,  false, false},
        {ncx::C_S3_K,  "S3_K ",  4,  4096,  3072, true,  false, false},
        {ncx::C_S3_K,  "S3_K ",  1,  3072, 12288, true,  true,  false},
        {ncx::C_S3_K,  "S3_K ", 16,  3072,  4096, true,  true,  false},
        {ncx::C_S3_K,  "S3_K ", 96,  4096,  3072, true,  false, true },
        {ncx::C_S3_K,  "S3_K ", 512, 3072,  4096, true,  true,  false},
        {ncx::C_MXFP4, "MXFP4",  1,  3072,  1536, false, false, false},
        {ncx::C_MXFP4, "MXFP4",  4,  4096,  3072, false, false, false},
        {ncx::C_MXFP4, "MXFP4", 16,  3072,  4096, false, true,  false},
        {ncx::C_MXFP4, "MXFP4", 96,  4096,  3072, false, false, true },
    };
    const float CLQ = 16.f;
    for (const QSubCase& c : qcases) {
        const int M = c.M, N = c.N, K = c.K;
        const size_t nsb = (size_t)N * K / 256;
        // Generate wire-format quantized weights on host
        std::vector<uint8_t> hwire;
        std::vector<double> w_dec_row0(K), w_dec_rowN(K);
        auto wire_elem = [&](const uint8_t* wire, int row, int col) -> double {
            if (c.code == ncx::C_MXFP4) {
                const uint8_t b = wire[(size_t)row * (K / 2) + (col >> 1)];
                const int nib = (col & 1) ? (b >> 4) : (b & 15);
                const int e = wire[(size_t)N * (K / 2) + (size_t)row * (K / 32) + (col >> 5)];
                return kE2M1H[nib] * (e == 255 ? 0.0 : std::ldexp(1.0, e - 127));
            }
            const size_t el = (size_t)row * K + col;
            const int sbb = (c.code == ncx::C_S4_K) ? 134 : 102;
            const uint8_t* sb = wire + (el >> 8) * sbb;
            const int t = (int)(el & 255);
            const uint16_t db = (uint16_t)sb[0] | ((uint16_t)sb[1] << 8);
            const double eff = (double)f16_to_f32_host(db) * ((double)sb[2 + (t >> 6)] / 255.0);
            if (c.code == ncx::C_S4_K) {
                const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
                return eff * ((double)q - 7.5);
            } else {
                const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
                return eff * ((double)q - 3.5);
            }
        };
        if (c.code == ncx::C_S4_K || c.code == ncx::C_S3_K) {
            const int sbb = (c.code == ncx::C_S4_K) ? 134 : 102;
            hwire.resize(nsb * sbb);
            for (size_t s = 0; s < nsb; ++s) {
                uint8_t* sb = hwire.data() + s * sbb;
                // FP16 D in ~[0.01, 0.06] (exp 9..11 -> 0x2400..0x2e00)
                const uint16_t db = (uint16_t)(0x2400u + ((uint32_t)(rnd() * 2048.f) & 0x7ffu));
                sb[0] = (uint8_t)(db & 0xFF);
                sb[1] = (uint8_t)(db >> 8);
                for (int g = 0; g < 4; ++g) sb[2 + g] = (uint8_t)(40 + (int)(rnd() * 215.f));
                for (int i = 6; i < sbb; ++i) sb[i] = (uint8_t)(rnd() * 256.f);
            }
        } else {
            const size_t wb = (size_t)N * (K / 2), sb = (size_t)N * (K / 32);
            hwire.resize(wb + sb);
            for (size_t i = 0; i < wb; ++i) hwire[i] = (uint8_t)(rnd() * 256.f);
            for (size_t i = 0; i < sb; ++i) hwire[wb + i] = (uint8_t)(120 + (int)(rnd() * 6.f));
        }
        std::vector<uint16_t> hx((size_t)M * K);
        for (size_t i = 0; i < hx.size(); ++i) {
            float v = (rnd() - 0.5f) * 6.f;
            if ((i % 977) == 0) v *= 10.f;
            hx[i] = f2bf(v);
        }
        uint8_t *dwire = nullptr, *draw = nullptr, *dhi = nullptr;
        uint16_t* dsd = nullptr;
        uint32_t* dsu = nullptr;
        bf16 *dx = nullptr, *dy_bf = nullptr, *dref_w = nullptr;
        float* dy_f32 = nullptr;
        CK(cudaMalloc(&dwire, hwire.size()));
        CK(cudaMemcpy(dwire, hwire.data(), hwire.size(), cudaMemcpyHostToDevice));
        if (c.code == ncx::C_S4_K) {
            CK(cudaMalloc(&draw, (size_t)N * K / 2));
            CK(cudaMalloc(&dsd, nsb * 2));
            CK(cudaMalloc(&dsu, nsb * 4));
            ncx::launch_relayout_s4(dwire, nsb, draw, dsd, dsu, st);
        } else if (c.code == ncx::C_S3_K) {
            CK(cudaMalloc(&draw, (size_t)N * K / 4));
            CK(cudaMalloc(&dhi, (size_t)N * K / 8));
            CK(cudaMalloc(&dsd, nsb * 2));
            CK(cudaMalloc(&dsu, nsb * 4));
            ncx::launch_relayout_s3(dwire, nsb, draw, dhi, dsd, dsu, st);
        } else {
            CK(cudaMalloc(&draw, (size_t)N * K / 2));
            CK(cudaMalloc(&dhi, (size_t)N * K / 32));
            CK(cudaMemcpy(draw, hwire.data(), (size_t)N * K / 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dhi, hwire.data() + (size_t)N * K / 2, (size_t)N * K / 32, cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc(&dx, hx.size() * 2));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        if (c.f32out) CK(cudaMalloc(&dy_f32, (size_t)M * N * 4));
        else CK(cudaMalloc(&dy_bf, (size_t)M * N * 2));

        // Run native QLin path
        if (M <= 8) {
            if (c.f32out) ncx::launch_gemv_qsub_f32(c.code, draw, dhi, dsd, dsu, dx, M, N, K, c.fwht, dy_f32, st);
            else ncx::launch_gemv_qsub_bf16(c.code, draw, dhi, dsd, dsu, dx, M, N, K, c.fwht, c.act, CLQ, dy_bf, st);
        } else {
            if (c.f32out) ncx::launch_pp_gemm_qsub_f32(c.code, draw, dhi, dsd, dsu, dx, M, N, K, c.fwht, dy_f32, st);
            else ncx::launch_pp_gemm_qsub_bf16(c.code, draw, dhi, dsd, dsu, dx, M, N, K, c.fwht, c.act, CLQ, dy_bf, st);
        }
        // Also compare dequant_qsub vs BF16 cuBLAS on first call per codec
        CK(cudaMalloc(&dref_w, (size_t)N * K * 2));
        ncx::launch_dequant_qsub(c.code, draw, dhi, dsd, dsu, N, K, c.fwht, dref_w, st);
        CK(cudaDeviceSynchronize());

        // Host double-precision reference on sample rows {0, M/2, M-1}
        const int rlist[3] = {0, M / 2, M - 1};
        const int nr = (M == 1) ? 1 : 3;
        std::vector<uint16_t> h_bf;
        std::vector<float> h_f32;
        if (c.f32out) { h_f32.resize((size_t)M * N); CK(cudaMemcpy(h_f32.data(), dy_f32, h_f32.size() * 4, cudaMemcpyDeviceToHost)); }
        else { h_bf.resize((size_t)M * N); CK(cudaMemcpy(h_bf.data(), dy_bf, h_bf.size() * 2, cudaMemcpyDeviceToHost)); }

        double se = 0.0, sr = 0.0;
        for (int ri = 0; ri < nr; ++ri) {
            const int mr = rlist[ri];
            std::vector<double> xr(K);
            for (int k = 0; k < K; ++k) {
                double f = bf2f_host(hx[(size_t)mr * K + k]);
                if (c.act) { const double t = CLQ * std::tanh(f / CLQ); f = t > 0 ? t * t : 0.0; }
                xr[k] = f;
            }
            if (c.fwht) for (int cbk = 0; cbk < K; cbk += 128) pp_fwht128_host(&xr[cbk]);
            // Check every 8th column (covers all lanes & warp tiles while staying fast on CPU)
            for (int n = 0; n < N; n += 7) {
                double a = 0.0;
                for (int k = 0; k < K; ++k) a += wire_elem(hwire.data(), n, k) * xr[k];
                const double got = c.f32out ? (double)h_f32[(size_t)mr * N + n] : (double)bf2f_host(h_bf[(size_t)mr * N + n]);
                const double d = got - a;
                se += d * d;
                sr += a * a;
            }
        }
        const double rel_rms = std::sqrt(se / (sr + 1e-30));
        const double thresh = c.f32out ? 5e-4 : 4e-3;
        // Check M=1 vs M=4 row-0 bit-identity on M==4 cases
        bool row_id_ok = true;
        if (M == 4) {
            if (c.f32out) {
                float* dy1 = nullptr; CK(cudaMalloc(&dy1, (size_t)N * 4));
                ncx::launch_gemv_qsub_f32(c.code, draw, dhi, dsd, dsu, dx, 1, N, K, c.fwht, dy1, st);
                CK(cudaDeviceSynchronize());
                std::vector<float> h1(N); CK(cudaMemcpy(h1.data(), dy1, (size_t)N * 4, cudaMemcpyDeviceToHost));
                row_id_ok = (std::memcmp(h1.data(), h_f32.data(), (size_t)N * 4) == 0);
                cudaFree(dy1);
            } else {
                bf16* dy1 = nullptr; CK(cudaMalloc(&dy1, (size_t)N * 2));
                ncx::launch_gemv_qsub_bf16(c.code, draw, dhi, dsd, dsu, dx, 1, N, K, c.fwht, c.act, CLQ, dy1, st);
                CK(cudaDeviceSynchronize());
                std::vector<uint16_t> h1(N); CK(cudaMemcpy(h1.data(), dy1, (size_t)N * 2, cudaMemcpyDeviceToHost));
                row_id_ok = (std::memcmp(h1.data(), h_bf.data(), (size_t)N * 2) == 0);
                cudaFree(dy1);
            }
        }
        // Check dequant_qsub vs BF16 cuBLAS parity on row 0
        double deq_rel = 0.0;
        {
            bf16* dy_ref = nullptr; CK(cudaMalloc(&dy_ref, (size_t)N * 2));
            bf16* dx0 = dx;
            bf16* dx_act = nullptr;
            if (c.act) {
                CK(cudaMalloc(&dx_act, (size_t)K * 2));
                CK(cudaMemcpy(dx_act, dx, (size_t)K * 2, cudaMemcpyDeviceToDevice));
                nc_clamped_relu2_inplace(dx_act, K, CLQ, st);
                dx0 = dx_act;
            }
            nc_bf16_linear(cb, dx0, dref_w, dy_ref, 1, N, K, st);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> href(N); CK(cudaMemcpy(href.data(), dy_ref, (size_t)N * 2, cudaMemcpyDeviceToHost));
            double dse = 0, dsr = 0;
            for (int n = 0; n < N; ++n) {
                const double g = c.f32out ? (double)h_f32[n] : (double)bf2f_host(h_bf[n]);
                const double r = (double)bf2f_host(href[n]);
                dse += (g - r) * (g - r);
                dsr += r * r;
            }
            deq_rel = std::sqrt(dse / (dsr + 1e-30));
            if (dx_act) cudaFree(dx_act);
            cudaFree(dy_ref);
        }
        const bool ok = (rel_rms <= thresh) && row_id_ok && (deq_rel <= 5e-3);
        std::printf("  %-5s M=%-3d N=%-5d K=%-5d act=%d %s : rel-rms=%.3e  vs-bf16=%.3e  rowId=%s  %s\n",
                    c.cname, M, N, K, (int)c.act, c.f32out ? "f32 " : "bf16", rel_rms, deq_rel,
                    row_id_ok ? "OK" : "FAIL", ok ? "PASS" : "FAIL");
        if (!ok) ++bad;
        cudaFree(dwire); cudaFree(draw); if (dhi) cudaFree(dhi); if (dsd) cudaFree(dsd); if (dsu) cudaFree(dsu);
        cudaFree(dx); if (dy_bf) cudaFree(dy_bf); if (dy_f32) cudaFree(dy_f32); cudaFree(dref_w);
    }

    // ---- Kernel Speed Comparison: S8_K vs S4_K vs S3_K vs MXFP4 (decode M=1 & prefill M=512, 2048) ----
    std::printf("\n--- QLin Kernel Speedup: S8_K vs S4_K vs S3_K vs MXFP4 ---\n");
    {
        struct BShape { int M, N, K; bool act, f32; const char* tag; };
        const BShape bshapes[] = {
            {1,    18528,  3072, false, false, "decode M=1 gdp w_in 18528x3072"},
            {1,     3072,  4096, true,  false, "decode M=1 shared w2 3072x4096"},
            {1,     3072, 12288, true,  false, "decode M=1 dense w2 3072x12288"},
            {1,   262144,  3072, false, true,  "decode M=1 lm_head 262144x3072"},
            {512,  18528,  3072, false, false, "prefill M=512 gdp w_in 18528x3072"},
            {2048, 18528,  3072, false, false, "prefill M=2048 gdp w_in 18528x3072"},
            {2048,  3072,  4096, true,  false, "prefill M=2048 shared w2 3072x4096"},
        };
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        ncx::g_trunk_dp = 1;
        for (const BShape& bs : bshapes) {
            const int M = bs.M, N = bs.N, K = bs.K;
            // Rotate across enough copies (>= 384 MB) so L2 doesn't cache M=1 weights
            const size_t s8_b = (size_t)N * K;
            const int nb = (M == 1) ? (int)std::max<size_t>(1, (384ull << 20) / s8_b) : 1;
            const int reps = (M == 1) ? 40 : 20;
            std::vector<int8_t*> q8(nb); std::vector<float*> sc8(nb);
            std::vector<uint8_t*> q4(nb), q3l(nb), q3h(nb), mxw(nb), mxs(nb);
            std::vector<uint16_t*> sd(nb); std::vector<uint32_t*> su(nb);
            const size_t nsb = (size_t)N * K / 256;
            for (int i = 0; i < nb; ++i) {
                CK(cudaMalloc(&q8[i], s8_b)); CK(cudaMemset(q8[i], 0x11, s8_b));
                CK(cudaMalloc(&sc8[i], (size_t)N * (K / 64) * 4)); CK(cudaMemset(sc8[i], 0, (size_t)N * (K / 64) * 4));
                CK(cudaMalloc(&q4[i], s8_b / 2)); CK(cudaMemset(q4[i], 0x37, s8_b / 2));
                CK(cudaMalloc(&q3l[i], s8_b / 4)); CK(cudaMemset(q3l[i], 0x55, s8_b / 4));
                CK(cudaMalloc(&q3h[i], s8_b / 8)); CK(cudaMemset(q3h[i], 0xAA, s8_b / 8));
                CK(cudaMalloc(&mxw[i], s8_b / 2)); CK(cudaMemset(mxw[i], 0x24, s8_b / 2));
                CK(cudaMalloc(&mxs[i], s8_b / 32)); CK(cudaMemset(mxs[i], 125, s8_b / 32));
                CK(cudaMalloc(&sd[i], nsb * 2)); CK(cudaMemset(sd[i], 0x28, nsb * 2));
                CK(cudaMalloc(&su[i], nsb * 4)); CK(cudaMemset(su[i], 0x80, nsb * 4));
            }
            bf16 *dx = nullptr, *dy_bf = nullptr; float* dy_f32 = nullptr; float* dxh = nullptr;
            CK(cudaMalloc(&dx, (size_t)M * K * 2)); CK(cudaMemset(dx, 0x3c, (size_t)M * K * 2));
            if (bs.f32) CK(cudaMalloc(&dy_f32, (size_t)M * N * 4)); else CK(cudaMalloc(&dy_bf, (size_t)M * N * 2));
            CK(cudaMalloc(&dxh, (size_t)std::max(M, 8) * K * 4));
            auto time_fn = [&](auto&& fn) -> float {
                for (int w = 0; w < 4; ++w) fn(w % nb);
                cudaEventRecord(e0, st);
                for (int r = 0; r < reps; ++r) fn(r % nb);
                cudaEventRecord(e1, st);
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0, e1);
                return ms / reps;
            };
            float ms_s8 = 0, ms_s4 = 0, ms_s3 = 0, ms_mx = 0;
            if (M == 1) {
                ms_s8 = time_fn([&](int i) {
                    if (K == 12288) { ncx::launch_xprep_act(dx, 1, K, true, CLQ, dxh, st); ncx::launch_gemv_q8_bf16(q8[i], sc8[i], dxh, 1, N, K, dy_bf, st); }
                    else if (bs.f32) ncx::launch_gemv_dm_f32(q8[i], sc8[i], dx, 1, N, K, true, dy_f32, st);
                    else ncx::launch_gemv_dm_bf16(q8[i], sc8[i], dx, 1, N, K, true, bs.act, CLQ, dy_bf, st);
                });
                ms_s4 = time_fn([&](int i) {
                    if (bs.f32) ncx::launch_gemv_qsub_f32(ncx::C_S4_K, q4[i], nullptr, sd[i], su[i], dx, 1, N, K, true, dy_f32, st);
                    else ncx::launch_gemv_qsub_bf16(ncx::C_S4_K, q4[i], nullptr, sd[i], su[i], dx, 1, N, K, true, bs.act, CLQ, dy_bf, st);
                });
                ms_s3 = time_fn([&](int i) {
                    if (bs.f32) ncx::launch_gemv_qsub_f32(ncx::C_S3_K, q3l[i], q3h[i], sd[i], su[i], dx, 1, N, K, true, dy_f32, st);
                    else ncx::launch_gemv_qsub_bf16(ncx::C_S3_K, q3l[i], q3h[i], sd[i], su[i], dx, 1, N, K, true, bs.act, CLQ, dy_bf, st);
                });
                ms_mx = time_fn([&](int i) {
                    if (bs.f32) ncx::launch_gemv_qsub_f32(ncx::C_MXFP4, mxw[i], mxs[i], nullptr, nullptr, dx, 1, N, K, false, dy_f32, st);
                    else ncx::launch_gemv_qsub_bf16(ncx::C_MXFP4, mxw[i], mxs[i], nullptr, nullptr, dx, 1, N, K, false, bs.act, CLQ, dy_bf, st);
                });
            } else {
                ms_s8 = time_fn([&](int i) { ncx::launch_pp_gemm_bf16(q8[i], sc8[i], dx, M, N, K, true, bs.act, CLQ, dy_bf, st); });
                ms_s4 = time_fn([&](int i) { ncx::launch_pp_gemm_qsub_bf16(ncx::C_S4_K, q4[i], nullptr, sd[i], su[i], dx, M, N, K, true, bs.act, CLQ, dy_bf, st); });
                ms_s3 = time_fn([&](int i) { ncx::launch_pp_gemm_qsub_bf16(ncx::C_S3_K, q3l[i], q3h[i], sd[i], su[i], dx, M, N, K, true, bs.act, CLQ, dy_bf, st); });
                ms_mx = time_fn([&](int i) { ncx::launch_pp_gemm_qsub_bf16(ncx::C_MXFP4, mxw[i], mxs[i], nullptr, nullptr, dx, M, N, K, false, bs.act, CLQ, dy_bf, st); });
            }
            std::printf("  %-36s  S8=%.3fms  S4=%.3fms (%.2fx)  S3=%.3fms (%.2fx)  MX=%.3fms (%.2fx)\n",
                        bs.tag, ms_s8, ms_s4, ms_s8 / ms_s4, ms_s3, ms_s8 / ms_s3, ms_mx, ms_s8 / ms_mx);
            for (int i = 0; i < nb; ++i) {
                cudaFree(q8[i]); cudaFree(sc8[i]); cudaFree(q4[i]); cudaFree(q3l[i]); cudaFree(q3h[i]);
                cudaFree(mxw[i]); cudaFree(mxs[i]); cudaFree(sd[i]); cudaFree(su[i]);
            }
            cudaFree(dx); if (dy_bf) cudaFree(dy_bf); if (dy_f32) cudaFree(dy_f32); cudaFree(dxh);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    std::printf("pptest %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
#else
static int cmd_pptest() { std::printf("pptest: CUDA only\n"); return 2; }
#endif
