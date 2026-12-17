    // ======== the engine's own experts_native on the same routing (arm chosen by the environment of this process) ========
    // STRATA_PF_FUSED=1                      -> native_w11_kernel (int8 WMMA, the Control's fresh-install env)
    // STRATA_PF_FUSED=1 STRATA_PF_F16=2      -> native_h11p_kernel (FP16 WMMA)
    // STRATA_PP890_MOE=1                     -> the PP890 kernels (gfx1150 builds)
    // (the choice is read once per process: run one arm a process)
#ifdef PP890_WITH_ENGINE
    if (only & 4) {
        namespace fu = strata::prefill::fused;
        const int64_t n = (int64_t) T * K;
        int32_t *d_ids, *d_slot, *d_src2;
        CK(hipMalloc(&d_ids, n * 4)); CK(hipMalloc(&d_slot, n * 4)); CK(hipMalloc(&d_src2, n * 4));
        CK(hipMemcpy(d_ids, hids.data(), n * 4, hipMemcpyHostToDevice));
        void* scratch = nullptr;
        CK(hipMalloc(&scratch, fu::group_bytes(n, E)));
        float* d_x32 = nullptr;
        CK(hipMalloc(&d_x32, (size_t) T * kMoeEmbd * 4));
        {
            std::vector<float> x32(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) x32[i] = h2f(hx[i]);
            CK(hipMemcpy(d_x32, x32.data(), x32.size() * 4, hipMemcpyHostToDevice));
        }
        void* d_xa = nullptr;
        CK(hipMalloc(&d_xa, fu::act_bytes(T, kMoeEmbd)));
        const size_t ha_bytes = std::max<size_t>(fu::act_bytes(n, kMoeFF), (size_t) n * kMoeFF * 2);
        void* d_ha = nullptr;
        CK(hipMalloc(&d_ha, ha_bytes));
        float* d_dme = nullptr;
        CK(hipMalloc(&d_dme, (size_t) n * kMoeEmbd * 4));
        fu::Batch eb;
        eb.e0 = 0; eb.e1 = E;
        for (int e = 0; e < E; ++e) eb.blob[e] = d_blob + (size_t) e * BLOB;
        const fu::NativeGeom ng{21, 21, GU_ROW, D_ROW, GATE_BYTES, 2 * GATE_BYTES};
        auto run_e = [&](float* tm) {
            Ev ev;
            ev.start();
            fu::group(d_ids, n, K, E, scratch, d_slot, d_src2, nullptr);
            tm[0] += ev.stop();
            ev.start();
            fu::quantize_act_native(d_x32, T, kMoeEmbd, d_xa, nullptr);
            tm[1] += ev.stop();
            fu::p1a_input(d_x, ha_bytes);
            fu::want_dm_f16(dm16 != 0);
            ev.start();
            fu::experts_native(eb, ng, E, n, scratch, d_xa, d_src2, d_ha, d_dme, nullptr);
            tm[2] += ev.stop();
            fu::p1a_input(nullptr, 0);
        };
        // with STRATA_PP890_MOE=1 a second pass puts the IQ3_S pair on the engine's own native_h11p_kernel (STRATA_PP890_OWN=0, read per call) for the A/B
        const bool pp890_env = std::getenv("STRATA_PP890_MOE") != nullptr;
        for (int pass = 0; pass < (pp890_env ? 2 : 1); ++pass) {
        if (pass == 1) {
#ifdef _WIN32
            _putenv_s("STRATA_PP890_OWN", "0");
#else
            setenv("STRATA_PP890_OWN", "0", 1);
#endif
        }
        float tw[3] = {0, 0, 0};
        run_e(tw);
        CK(hipDeviceSynchronize());
        const bool used16 = fu::dm_f16_used();
        float te[3] = {0, 0, 0};
        for (int i = 0; i < iters; ++i) run_e(te);
        for (float& v : te) v /= iters;
        std::printf("engine experts_native (env: PF_FUSED=%s PF_F16=%s PP890_MOE=%s PP890_OWN=%s), ms per layer: group %.2f  quantize act %.2f  experts %.2f | total %.2f  eff(experts) %.2f TFLOPS  (down rows %s)\n",
                    std::getenv("STRATA_PF_FUSED") ? std::getenv("STRATA_PF_FUSED") : "-", std::getenv("STRATA_PF_F16") ? std::getenv("STRATA_PF_F16") : "-",
                    std::getenv("STRATA_PP890_MOE") ? std::getenv("STRATA_PP890_MOE") : "-", pass == 1 ? "0" : "1", te[0], te[1], te[2], te[0] + te[1] + te[2], flop / (te[2] * 1e9), used16 ? "FP16" : "FP32");
        // end-to-end Dm of the picked experts' pairs against the naive FP32 chain (reference H rounded to FP16 -> naive down)
        {
            std::vector<int32_t> hslot(n);
            CK(hipMemcpy(hslot.data(), d_slot, n * 4, hipMemcpyDeviceToHost));
            Err eD;
            for (size_t pi = 0; pi < pick.size(); ++pi) {
                const int e = pick[pi];
                const size_t nr = dref_h[pi].size() / kMoeEmbd;
                std::vector<float> got(nr * kMoeEmbd);
                for (size_t j = 0; j < nr; ++j) {
                    const int t = rows_of[e][j];
                    int64_t pair = -1;
                    for (int k = 0; k < K; ++k) if (hids[(size_t) t * K + k] == e) pair = (int64_t) t * K + k;
                    const int32_t row = hslot[pair];
                    if (used16) {
                        std::vector<uint16_t> g16(kMoeEmbd);
                        CK(hipMemcpy(g16.data(), (const uint16_t*) d_dme + (size_t) row * kMoeEmbd, kMoeEmbd * 2, hipMemcpyDeviceToHost));
                        for (int c = 0; c < kMoeEmbd; ++c) got[j * kMoeEmbd + c] = h2f(g16[c]);
                    } else {
                        CK(hipMemcpy(&got[j * kMoeEmbd], d_dme + (size_t) row * kMoeEmbd, kMoeEmbd * 4, hipMemcpyDeviceToHost));
                    }
                }
                acc_err(eD, got.data(), dref_h[pi].data(), got.size());
            }
            print_err("engine Dm vs naive FP32 chain", eD);
        }
        }   // pass
    }
#endif
