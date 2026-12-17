    // ======== references on a few experts (naive FP32 on the path A dequantized weights) ========
    NativeGeom geo;
    geo.gu_row = GU_ROW; geo.d_row = D_ROW; geo.up_off = GATE_BYTES; geo.down_off = 2 * GATE_BYTES;
    Batch bt;
    bt.e0 = 0; bt.e1 = E;
    for (int e = 0; e < E; ++e) bt.blob[e] = d_blob + (size_t) e * BLOB;
    LaunchArgs la{&bt, &geo, &tb};
    std::vector<int> pick;
    {
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
        if (nverify > 0) pick.push_back(order[0]);
        for (int i = 1; i < nverify - 1; ++i) pick.push_back(order[(size_t) i * (E - 1) / (nverify - 1) / 2]);
        for (int i = E - 1; i >= 0 && nverify > 1; --i) if (cnt[order[i]] > 0) { pick.push_back(order[i]); break; }
    }
    __half* d_hr = nullptr;   // the reference H (FP16) on the picked experts' rows, zero elsewhere
    CK(hipMalloc(&d_hr, (size_t) NR * kMoeFF * 2));
    CK(hipMemset(d_hr, 0, (size_t) NR * kMoeFF * 2));
    std::vector<std::vector<float>> href_h(pick.size()), dref_h(pick.size());
    {
        float *d_f1, *d_f2;
        CK(hipMalloc(&d_f1, (size_t) 2048 * kMoeFF * 4));
        CK(hipMalloc(&d_f2, (size_t) 2048 * kMoeEmbd * 4));
        for (size_t pi = 0; pi < pick.size(); ++pi) {
            const int e = pick[pi], nr = std::min(cnt[e], 2048);
            ref_gu_kernel<<<dim3((kMoeFF + 127) / 128, nr), 128>>>(d_xs + (size_t) off[e] * kMoeEmbd, d_dqgu + (size_t) e * 2 * kMoeFF * kMoeEmbd, d_f1, nr);
            CK(hipDeviceSynchronize());
            href_h[pi].resize((size_t) nr * kMoeFF);
            CK(hipMemcpy(href_h[pi].data(), d_f1, href_h[pi].size() * 4, hipMemcpyDeviceToHost));
            std::vector<uint16_t> h16(href_h[pi].size());
            for (size_t i = 0; i < h16.size(); ++i) { __half h = __float2half(href_h[pi][i]); std::memcpy(&h16[i], &h, 2); }
            CK(hipMemcpy((uint16_t*) d_hr + (size_t) off[e] * kMoeFF, h16.data(), h16.size() * 2, hipMemcpyHostToDevice));
            ref_d_kernel<<<dim3((kMoeEmbd + 127) / 128, nr), 128>>>(d_hr + (size_t) off[e] * kMoeFF, d_dqd + (size_t) e * kMoeEmbd * kMoeFF, d_f2, nr);
            CK(hipDeviceSynchronize());
            dref_h[pi].resize((size_t) nr * kMoeEmbd);
            CK(hipMemcpy(dref_h[pi].data(), d_f2, dref_h[pi].size() * 4, hipMemcpyDeviceToHost));
        }
        // path A's own result against the same references
        if (only & 1) {
            Err eH, eD;
            for (size_t pi = 0; pi < pick.size(); ++pi) {
                const int e = pick[pi], nr = (int) (href_h[pi].size() / kMoeFF);
                std::vector<uint16_t> h((size_t) nr * kMoeFF);
                CK(hipMemcpy(h.data(), d_h_a + (size_t) off[e] * kMoeFF, h.size() * 2, hipMemcpyDeviceToHost));
                std::vector<float> f(h.size());
                for (size_t i = 0; i < h.size(); ++i) f[i] = h2f(h[i]);
                acc_err(eH, f.data(), href_h[pi].data(), f.size());
                // A's down on A's own H, against the naive down of that H
                ref_d_kernel<<<dim3((kMoeEmbd + 127) / 128, nr), 128>>>(d_h_a + (size_t) off[e] * kMoeFF, d_dqd + (size_t) e * kMoeEmbd * kMoeFF, d_f2, nr);
                CK(hipDeviceSynchronize());
                std::vector<float> dr((size_t) nr * kMoeEmbd), dg((size_t) nr * kMoeEmbd);
                CK(hipMemcpy(dr.data(), d_f2, dr.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(dg.data(), d_dm_a + (size_t) off[e] * kMoeEmbd, dg.size() * 4, hipMemcpyDeviceToHost));
                acc_err(eD, dg.data(), dr.data(), dg.size());
            }
            std::printf("path A errors vs naive FP32 (%zu experts):\n", pick.size());
            print_err("H  (pf_gemm + swiglu)", eH);
            print_err("Dm (pf_gemm, from its own H)", eD);
        }
        hipFree(d_f1); hipFree(d_f2);
    }

    // ======== path B variants ========
    if (only & 2) {
        const int64_t tiles_n = (NR + kTileRows - 1) / kTileRows + E;
        const std::vector<int> gpws = {1, 2, 3};
        std::printf("path B variants (ms per layer; eff = effective TFLOPS of the layer's useful FLOPs; dm16 %d):\n", dm16);
        for (const Variant& var : all_variants()) {
            for (int gpw : gpws) {
                auto grid_for = [&](int nfb) { return (unsigned) std::min<int64_t>((tiles_n / var.tpi + E) * nfb, (int64_t) prop.multiProcessorCount * gpw); };
                const unsigned gg = grid_for(2 * kMoeFF / var.bm), gd = grid_for(kMoeEmbd / var.bm);
                CK(hipMemset(d_h_b, 0, (size_t) NR * kMoeFF * 2));
                var.gu(gg, la, (const _Float16*) d_x, d_src, (_Float16*) d_h_b);
                var.d(gd, la, dm16 != 0, (const _Float16*) d_h_b, d_dm_b);
                hipError_t err = hipDeviceSynchronize();
                if (err != hipSuccess) { std::printf("  %-52s gpw %d: launch/run error %s\n", var.name.c_str(), gpw, hipGetErrorString(err)); (void) hipGetLastError(); continue; }
                float tg = 0, td = 0;
                for (int i = 0; i < iters; ++i) {
                    Ev ev;
                    ev.start();
                    var.gu(gg, la, (const _Float16*) d_x, d_src, (_Float16*) d_h_b);
                    tg += ev.stop();
                    ev.start();
                    var.d(gd, la, dm16 != 0, (const _Float16*) d_h_b, d_dm_b);
                    td += ev.stop();
                }
                tg /= iters; td /= iters;
                std::printf("  %-52s gpw %d: gate/up %.2f  down %.2f  total %.2f ms  eff %.2f TFLOPS", var.name.c_str(), gpw, tg, td, tg + td, flop / ((tg + td) * 1e9));
                if (only & 1) std::printf("  x%.2f vs A", tA[6] / (tg + td));
                if (gpw == 2 && var.check && !pick.empty()) {
                    // correctness: H of the last gate/up run, then the down kernel on the reference H
                    Err eH, eD;
                    for (size_t pi = 0; pi < pick.size(); ++pi) {
                        const int e = pick[pi], nr = (int) (href_h[pi].size() / kMoeFF);
                        std::vector<uint16_t> h((size_t) nr * kMoeFF);
                        CK(hipMemcpy(h.data(), (const uint16_t*) d_h_b + (size_t) off[e] * kMoeFF, h.size() * 2, hipMemcpyDeviceToHost));
                        std::vector<float> f(h.size());
                        for (size_t i = 0; i < h.size(); ++i) f[i] = h2f(h[i]);
                        acc_err(eH, f.data(), href_h[pi].data(), f.size());
                    }
                    CK(hipMemset(d_dm_b, 0, (size_t) NR * kMoeEmbd * 4));
                    var.d(gd, la, dm16 != 0, (const _Float16*) d_hr, d_dm_b);
                    CK(hipDeviceSynchronize());
                    for (size_t pi = 0; pi < pick.size(); ++pi) {
                        const int e = pick[pi], nr = (int) (href_h[pi].size() / kMoeFF);
                        std::vector<float> dg((size_t) nr * kMoeEmbd);
                        if (dm16) {
                            std::vector<uint16_t> g16(dg.size());
                            CK(hipMemcpy(g16.data(), (const uint16_t*) d_dm_b + (size_t) off[e] * kMoeEmbd, g16.size() * 2, hipMemcpyDeviceToHost));
                            for (size_t i = 0; i < g16.size(); ++i) dg[i] = h2f(g16[i]);
                        } else {
                            CK(hipMemcpy(dg.data(), d_dm_b + (size_t) off[e] * kMoeEmbd, dg.size() * 4, hipMemcpyDeviceToHost));
                        }
                        acc_err(eD, dg.data(), dref_h[pi].data(), dg.size());
                    }
                    std::printf("\n      H: max_abs %.3g rel_rms %.2e | Dm: max_abs %.3g rel_rms %.2e", eH.max_abs, std::sqrt(eH.rms_err / std::max(1e-300, eH.rms_ref)), eD.max_abs, std::sqrt(eD.rms_err / std::max(1e-300, eD.rms_ref)));
                }
                std::printf("\n");
            }
        }
    }
#include "bench_engine.inc"
    return 0;
}
