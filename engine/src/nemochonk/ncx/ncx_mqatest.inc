// ncx_mqatest.inc - `ncx mqatest [--ctx N] [--rows T] [--dense] [--reps R]`: the prompt attention over a Q8_0 K/V cache, no model (HIP).
// Random q / K / V in the DSA shape (16 query heads, one K/V head of 256 dims, top-2048 keys of N or a prefix), appended by the engine's own
// nc_kv_cache_append. Runs and times
//   A = k_mqa_attn_mqa16<Q8_0> (nc_mqa_attention, what --kv q8 runs today),  B = the BF16 whole-row kernel on a BF16 cache,
//   C = the RDNA2 one-wave kernel (ncx_hip_mqa_r2.cuh)
// and reports C against A (same cache: rounding only), A against B (what Q8_0 itself costs) and both against a double-precision host reference
// computed from the Q8_0 cache for a few queries. Included by ncx_main.cu before main().
static float mqat_half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}
static uint16_t mqat_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float mqat_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static int ncx_mqatest(int argc, char** argv) {
    int N = 16384, T = 1024, reps = 5;
    bool dense = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--dense") dense = true;
    }
    const int HDm = 256, NH = 16, TOPK = 2048;
    if (dense) N = std::min(N, TOPK);          // a prefix: query t sees keys [0, pos_start + t]
    const int pos_start = dense ? std::max(0, N - T) : N - T;
    if (T < 9 || N < T || (!dense && N < TOPK)) { std::printf("mqatest: need --rows >= 9, --ctx >= rows (and >= 2048 unless --dense)\n"); return 2; }
    cudaStream_t st = nullptr;
    uint32_t rng = 20261226u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 65536.f; };
    auto gauss = [&]() { return (rnd() + rnd() + rnd() + rnd() - 2.f) * 1.7320508f; };
    // K / V: unit-ish values, a few dims six times larger (what a per-32 scale has to live with); q so that the scores spread over a few units
    std::vector<uint16_t> hk((size_t)N * HDm), hv((size_t)N * HDm), hq((size_t)T * NH * HDm);
    std::vector<float> dimw(HDm);
    for (int d = 0; d < HDm; ++d) dimw[d] = (d % 37 == 5) ? 6.f : 1.f;
    for (size_t i = 0; i < hk.size(); ++i) { hk[i] = mqat_bf16(gauss() * dimw[i % HDm]); hv[i] = mqat_bf16(gauss() * dimw[(i + 11) % HDm]); }
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = mqat_bf16(gauss() * 1.5f);
    std::vector<int32_t> hidx;
    if (!dense) {
        hidx.resize((size_t)T * TOPK);
        for (int t = 0; t < T; ++t) {   // 2048 distinct ascending positions among the keys before the query
            const int avail = pos_start + t + 1;
            double at = 0.0;
            const double step = (double)avail / TOPK;
            for (int j = 0; j < TOPK; ++j) { hidx[(size_t)t * TOPK + j] = std::min(avail - 1, (int)(at + rnd() * step * 0.999)); at += step; }
            if (t < 4) for (int j = TOPK - 100 - 7 * t; j < TOPK; ++j) hidx[(size_t)t * TOPK + j] = -1;   // absent keys at the end of a row
        }
    }
    const size_t rb8 = nc_kv_row_bytes(HDm, NcKvType::Q8_0), rbb = nc_kv_row_bytes(HDm, NcKvType::BF16);
    void *dk8 = nullptr, *dv8 = nullptr, *dkb = nullptr, *dvb = nullptr, *dq = nullptr, *dks = nullptr, *dvs = nullptr, *didx = nullptr;
    void *oa = nullptr, *ob = nullptr, *oc = nullptr, *so = nullptr, *sml = nullptr;
    CK(cudaMalloc(&dk8, (size_t)N * rb8)); CK(cudaMalloc(&dv8, (size_t)N * rb8)); CK(cudaMalloc(&dkb, (size_t)N * rbb)); CK(cudaMalloc(&dvb, (size_t)N * rbb));
    CK(cudaMalloc(&dq, hq.size() * 2)); CK(cudaMalloc(&dks, (size_t)4096 * HDm * 2)); CK(cudaMalloc(&dvs, (size_t)4096 * HDm * 2));
    const size_t ob_bytes = (size_t)T * NH * HDm * 2;
    CK(cudaMalloc(&oa, ob_bytes)); CK(cudaMalloc(&ob, ob_bytes)); CK(cudaMalloc(&oc, ob_bytes));
    CK(cudaMalloc(&so, (size_t)T * NH * HDm * 4)); CK(cudaMalloc(&sml, (size_t)T * NH * 2 * 4));
    if (!dense) { CK(cudaMalloc(&didx, hidx.size() * 4)); CK(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice)); }
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    for (int p = 0; p < N; p += 4096) {   // through the engine's append, 4096 rows a call
        const int n = std::min(4096, N - p);
        CK(cudaMemcpy(dks, hk.data() + (size_t)p * HDm, (size_t)n * HDm * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dvs, hv.data() + (size_t)p * HDm, (size_t)n * HDm * 2, cudaMemcpyHostToDevice));
        nc_kv_cache_append((const bf16*)dks, (const bf16*)dvs, dk8, dv8, p, n, HDm, st, NcKvType::Q8_0);
        nc_kv_cache_append((const bf16*)dks, (const bf16*)dvs, dkb, dvb, p, n, HDm, st, NcKvType::BF16);
    }
    CK(cudaStreamSynchronize(st));
    const int32_t* sp = dense ? nullptr : (const int32_t*)didx;
    auto run = [&](int which) -> bool {
        if (which == 0) { nc_mqa_attention((const bf16*)dq, dk8, dv8, sp, TOPK, (bf16*)oa, (float*)so, (float*)sml, pos_start, T, NH, HDm, st, nullptr, NcKvType::Q8_0, false); return true; }
        if (which == 1) return ncx::launch_mqa_prefill_whole_row((const bf16*)dq, (const bf16*)dkb, (const bf16*)dvb, sp, TOPK, (bf16*)ob, pos_start, T, NH, nc_device_sm_version(0), st);
        return ncx::launch_mqa_prefill_r2_q8((const bf16*)dq, dk8, dv8, sp, TOPK, (bf16*)oc, pos_start, T, NH, st);
    };
    const char* names[3] = {"A q8 generic (k_mqa_attn_mqa16<Q8_0>)", "B bf16 whole-row portable", "C q8 RDNA2 one-wave"};
    double ms[3] = {0, 0, 0};
    bool ran[3] = {false, false, false};
    for (int w = 0; w < 3; ++w) {
        ran[w] = run(w);
        CK(cudaStreamSynchronize(st));
        if (!ran[w]) { std::printf("%s: does not apply on this device\n", names[w]); continue; }
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_s();
            run(w);
            CK(cudaStreamSynchronize(st));
            ts.push_back((now_s() - t0) * 1e3);
        }
        std::sort(ts.begin(), ts.end());
        ms[w] = ts[ts.size() / 2];
    }
    std::vector<uint16_t> ha(ob_bytes / 2), hb(ob_bytes / 2), hc(ob_bytes / 2);
    CK(cudaMemcpy(ha.data(), oa, ob_bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb.data(), ob, ob_bytes, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hc.data(), oc, ob_bytes, cudaMemcpyDeviceToHost));
    // host reference from the Q8_0 cache, double precision, for 6 queries (the first four have absent keys)
    std::vector<uint8_t> k8((size_t)N * rb8), v8((size_t)N * rb8);
    CK(cudaMemcpy(k8.data(), dk8, k8.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v8.data(), dv8, v8.size(), cudaMemcpyDeviceToHost));
    auto deq = [&](const std::vector<uint8_t>& c, int row, double* o) {
        for (int b = 0; b < 8; ++b) {
            const uint8_t* bp = c.data() + (size_t)row * rb8 + b * 34;
            uint16_t sh; std::memcpy(&sh, bp, 2);
            const double d = mqat_half(sh);
            for (int i = 0; i < 32; ++i) o[b * 32 + i] = d * (double)(int8_t)bp[2 + i];
        }
    };
    const int qsel[6] = {0, 1, 3, T / 2, T - 2, T - 1};
    double ref_ss = 0, ea = 0, ec = 0, eb = 0;
    std::vector<double> kd((size_t)TOPK * HDm), vd((size_t)TOPK * HDm), sco(TOPK), o(HDm);
    for (int qi = 0; qi < 6; ++qi) {
        const int t = qsel[qi];
        const int kv_len = dense ? pos_start + t + 1 : TOPK;
        std::vector<int> rows;
        for (int j = 0; j < kv_len; ++j) { const int r = dense ? j : hidx[(size_t)t * TOPK + j]; if (r >= 0) rows.push_back(r); }
        for (size_t j = 0; j < rows.size(); ++j) { deq(k8, rows[j], kd.data() + j * HDm); deq(v8, rows[j], vd.data() + j * HDm); }
        for (int h = 0; h < NH; ++h) {
            const uint16_t* qp = hq.data() + ((size_t)t * NH + h) * HDm;
            double mx = -1e300;
            for (size_t j = 0; j < rows.size(); ++j) {
                double s = 0;
                for (int d = 0; d < HDm; ++d) s += (double)mqat_f32(qp[d]) * kd[j * HDm + d];
                sco[j] = s / 16.0; mx = std::max(mx, sco[j]);
            }
            double l = 0;
            std::fill(o.begin(), o.end(), 0.0);
            for (size_t j = 0; j < rows.size(); ++j) {
                const double p = std::exp(sco[j] - mx);
                l += p;
                for (int d = 0; d < HDm; ++d) o[d] += p * vd[j * HDm + d];
            }
            const size_t base = ((size_t)t * NH + h) * HDm;
            for (int d = 0; d < HDm; ++d) {
                const double r = o[d] / l;
                ref_ss += r * r;
                ea += (mqat_f32(ha[base + d]) - r) * (mqat_f32(ha[base + d]) - r);
                ec += (mqat_f32(hc[base + d]) - r) * (mqat_f32(hc[base + d]) - r);
                eb += (mqat_f32(hb[base + d]) - r) * (mqat_f32(hb[base + d]) - r);
            }
        }
    }
    auto rel = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, double& mxd) {
        double ss = 0, dd = 0; mxd = 0; int bad = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double a = mqat_f32(x[i]), b = mqat_f32(y[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { ++bad; continue; }
            ss += b * b; dd += (a - b) * (a - b); mxd = std::max(mxd, std::fabs(a - b));
        }
        if (bad) std::printf("  !! %d non-finite outputs\n", bad);
        return std::sqrt(dd / std::max(ss, 1e-300));
    };
    const double flop = (double)T * NH * (dense ? (pos_start + (T + 1) / 2.0) : TOPK) * HDm * 4.0;
    std::printf("mqatest: rows %d, keys %s (ctx %d, pos_start %d), reps %d\n", T, dense ? "prefix" : "top-2048", N, pos_start, reps);
    for (int w = 0; w < 3; ++w) if (ran[w]) std::printf("  %-44s %9.2f ms  %6.2f TFLOPS\n", names[w], ms[w], flop / ms[w] / 1e9);
    double mx = 0;
    if (ran[2]) { const double r = rel(hc, ha, mx); std::printf("  C vs A (same Q8_0 cache): rel rms %.3e, max abs %.3e\n", r, mx); }
    if (ran[1]) { const double r = rel(ha, hb, mx); std::printf("  A vs B (Q8_0 cache vs BF16 cache): rel rms %.3e, max abs %.3e\n", r, mx); }
    std::printf("  against the host reference (FP64 from the Q8_0 cache, 6 queries): A %.3e", std::sqrt(ea / ref_ss));
    if (ran[2]) std::printf(", C %.3e", std::sqrt(ec / ref_ss));
    if (ran[1]) std::printf(", B (BF16 cache) %.3e", std::sqrt(eb / ref_ss));
    std::printf("\n");
    if (ran[2] && ms[2] > 0) std::printf("  speed: C is %.2fx A%s\n", ms[0] / ms[2], ran[1] ? (", " + std::to_string(ms[1] / ms[2]) + "x B").c_str() : "");
    return 0;
}
