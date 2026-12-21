// One stable graph per resident Q4_K FFN. Only s.h changes (in place).
// No ring offsets, copies, host callbacks or copy-stream events in capture.
#pragma once
#ifdef __HIPCC__
struct MuseGraphs {
    hipStream_t capture = nullptr;
    std::vector<hipGraphExec_t> exec;
    bool warm = false, failed = false;
    explicit MuseGraphs(size_t n) : exec(n, nullptr) {}
    ~MuseGraphs() {
        for (auto g : exec) if (g) (void)hipGraphExecDestroy(g);
        if (capture) (void)hipStreamDestroy(capture);
    }

    bool fallback() {
        (void)hipGetLastError();
        failed = true;
        std::fprintf(stderr, "strata-muse: FFN capture unavailable, using direct launches\n");
        return false;
    }

    template<class Workspace>
    bool run(const Model& m, const Workspace& s, int l) {
        if (failed || m.tier.cold(l)) return false;
        if (!warm) return false;
        auto& graph = exec[l];
        if (!graph) {
            const Tensor& gate = m.W(L(l, "ffn_gate.weight"));
            const Tensor& up = m.W(L(l, "ffn_up.weight"));
            const Tensor& down = m.W(L(l, "ffn_down.weight"));
            if (!muse_q4_hip_enabled(gate) || !muse_q4_hip_enabled(up) ||
                !muse_q4_hip_enabled(down)) return false;
            if (!capture && hipStreamCreateWithFlags(&capture, hipStreamNonBlocking) != hipSuccess)
                return fallback();
            hipGraph_t raw = nullptr;
            if (hipStreamBeginCapture(capture, hipStreamCaptureModeThreadLocal) != hipSuccess)
                return fallback();
            auto dot = [&](const Tensor& w, float* out) {
                const int ni = (int)w.shape[0], no = (int)w.shape[1];
                k_muse_q4_wave<1><<<(no + 3) / 4, 128, 0, capture>>>(
                    w.d, w.row_bytes, ni, g_xq, g_dxq, out, no, 1);
            };
            const int n = (int)m.n_embd, ff = (int)m.n_ff;
            k_quant_x<<<n / 32, 32, 0, capture>>>(s.h, g_xq, g_dxq, n);
            dot(gate, s.fg);
            dot(up, s.fu);
            k_swiglu<<<(ff + 255) / 256, 256, 0, capture>>>(s.fg, s.fu, s.fh, ff);
            k_quant_x<<<ff / 32, 32, 0, capture>>>(s.fh, g_xq, g_dxq, ff);
            dot(down, s.y);
            bool ok = hipGetLastError() == hipSuccess;
            ok = hipStreamEndCapture(capture, &raw) == hipSuccess && raw && ok;
            if (ok) ok = hipGraphInstantiate(&graph, raw, nullptr, nullptr, 0) == hipSuccess;
            if (raw) (void)hipGraphDestroy(raw);
            if (!ok) return fallback();
            if (l == 0) std::fprintf(stderr, "strata-muse: resident Q4 FFN graph captured\n");
        }
        // Replay on the same stream as attention and post-norm. Do not
        // silently repeat a potentially partially executed launch.
        CK(hipGraphLaunch(graph, nullptr));
        return true;
    }
};
#endif
