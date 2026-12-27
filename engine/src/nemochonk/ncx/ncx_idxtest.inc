// ncx_idxtest.inc - included by ncx_main.cu before main().
// `ncx idxtest [--ctx N] [--rows T] [--reps R]`: the DSA indexer's scores for T queries at the end of a context of N keys, no model.
//   A = k_dsa_indexer_scores_vec (what gfx103x runs today), C = the RDNA2 one-wave kernel; both followed by the deterministic top-2048.
static uint16_t idxt_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static int ncx_idxtest(int argc, char** argv) {
    int N = 131072, T = 64, reps = 5;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ctx" && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) T = std::atoi(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    const int IHm = 4, IDm = 128, TOPK = 2048;
    if (T < 9 || N < T + TOPK) { std::printf("idxtest: need --rows >= 9 and --ctx >= rows + 2048\n"); return 2; }
    const int pos_start = N - T;
    cudaStream_t st = nullptr;
    uint32_t rng = 20261227u;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (float)((rng >> 8) & 0xffff) / 65536.f; };
    auto gauss = [&]() { return (rnd() + rnd() + rnd() + rnd() - 2.f) * 1.7320508f; };
    std::vector<uint16_t> hk((size_t)N * IDm), hq((size_t)T * IHm * IDm), hw((size_t)T * IHm);
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = idxt_bf16(gauss() * ((i / IDm) % 53 == 7 ? 1e-3f : 1.f));   // layer-normed keys, a few tiny ones
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = idxt_bf16(gauss() * 0.7f);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = idxt_bf16(gauss() * 0.5f + 0.4f);   // head weights of both signs
    void *dk = nullptr, *dq = nullptr, *dw = nullptr, *sa = nullptr, *sc = nullptr, *ta = nullptr, *tc_ = nullptr;
    CK(cudaMalloc(&dk, hk.size() * 2)); CK(cudaMalloc(&dq, hq.size() * 2)); CK(cudaMalloc(&dw, hw.size() * 2));
    CK(cudaMalloc(&sa, (size_t)T * N * 4)); CK(cudaMalloc(&sc, (size_t)T * N * 4));
    CK(cudaMalloc(&ta, (size_t)T * TOPK * 4)); CK(cudaMalloc(&tc_, (size_t)T * TOPK * 4));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(sa, 0, (size_t)T * N * 4)); CK(cudaMemset(sc, 0, (size_t)T * N * 4));
    auto run = [&](int which) -> bool {
        if (which == 0) { nc_dsa_indexer_topk((const bf16*)dq, (const bf16*)dw, (const bf16*)dk, (float*)sa, (int32_t*)ta, pos_start, T, IHm, IDm, TOPK, st, nullptr, false, true); return true; }
        if (which == 1) return ncx::launch_dsa_indexer_scores_r2((const bf16*)dq, (const bf16*)dw, (const bf16*)dk, (float*)sc, pos_start, T, IHm, IDm, st);
        if (which == 2) { ncx::launch_topk_det_fast((const float*)sa, N, (int32_t*)ta, pos_start, T, TOPK, st); return true; }
        ncx::launch_topk_det_fast((const float*)sc, N, (int32_t*)tc_, pos_start, T, TOPK, st);
        return true;
    };
    const char* names[4] = {"A scores, portable (k_dsa_indexer_scores_vec)", "C scores, RDNA2 one-wave", "top-2048 of A's scores", "top-2048 of C's scores"};
    double ms[4] = {0, 0, 0, 0};
    bool ran[4];
    for (int w = 0; w < 4; ++w) {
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
    const double flop = (double)T * N * IHm * IDm * 2.0;
    std::printf("idxtest: %d queries at the end of %d keys, reps %d\n", T, N, reps);
    for (int w = 0; w < 4; ++w) if (ran[w]) std::printf("  %-48s %9.3f ms%s\n", names[w], ms[w], w < 2 ? (" " + std::to_string(flop / ms[w] / 1e9) + " TFLOPS").c_str() : "");
    if (ran[1]) {
        std::vector<float> ha((size_t)T * N), hc((size_t)T * N);
        std::vector<int32_t> ia((size_t)T * TOPK), ic((size_t)T * TOPK);
        CK(cudaMemcpy(ha.data(), sa, ha.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hc.data(), sc, hc.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ia.data(), ta, ia.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ic.data(), tc_, ic.size() * 4, cudaMemcpyDeviceToHost));
        double ss = 0, dd = 0, mxd = 0;
        long bad = 0, stray = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < N; ++j) {
                const double a = ha[(size_t)t * N + j], c = hc[(size_t)t * N + j];
                if (j > pos_start + t) { if (c != 0.0) ++stray; continue; }   // after the query: neither kernel may write there
                if (!std::isfinite(c)) { ++bad; continue; }
                ss += a * a; dd += (a - c) * (a - c); mxd = std::max(mxd, std::fabs(a - c));
            }
        long same = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> x(ia.begin() + (size_t)t * TOPK, ia.begin() + (size_t)(t + 1) * TOPK), y(ic.begin() + (size_t)t * TOPK, ic.begin() + (size_t)(t + 1) * TOPK), z;
            std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end());
            std::set_intersection(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(z));
            same += (long)z.size();
        }
        std::printf("  C vs A scores: rel rms %.3e, max abs %.3e, non-finite %ld, written after the query %ld\n", std::sqrt(dd / std::max(ss, 1e-300)), mxd, bad, stray);
        std::printf("  top-2048 picks in common: %.4f%% (%ld of %ld)\n", 100.0 * same / ((double)T * TOPK), same, (long)T * TOPK);
        std::printf("  speed: C scores are %.2fx A; per 2048-token chunk and layer: A %.0f ms, C %.0f ms, top-k %.0f ms\n", ms[0] / ms[1], ms[0] * 2048 / T, ms[1] * 2048 / T, ms[3] * 2048 / T);
    }
    return 0;
}
