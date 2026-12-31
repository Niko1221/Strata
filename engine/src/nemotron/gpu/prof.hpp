// gpu: sync-free phase profiler and CUDA error helper (EvProf, SpanTimer, cu)
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <stdexcept>
#include <string>

namespace strata::nemotron {
namespace {

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemotron gpu: ") + what + ": " + cudaGetErrorString(e));
}

// ---------------------------------------------------------------- sync-free phase profiler
// Phase boundaries are CUDA events on the compute stream; a sample is read only after its last event has
// completed, so profiling never forces a cudaStreamSynchronize and the measured run keeps the same host/GPU
// overlap as the plain run.  Durations come back in record order (g[i] = stream time, h[i] = host wall time
// between the same two boundaries).  Used by STRATA_NEMOTRON_PROF_MOE / PROF_MAMBA.
struct EvProf {
    static const int kMaxPh = 56;   // boundaries per sample: MoE needs 1 + 3 * 16 + 2
    static const int kSlots = 4;    // samples in flight before the profiler starts skipping

    cudaEvent_t ev[kSlots][kMaxPh];
    double hms[kSlots][kMaxPh];
    int nph[kSlots] = {0, 0, 0, 0};
    bool armed[kSlots] = {false, false, false, false};
    int next = 0, live = 0, made = 0;

    EvProf() { for (int s = 0; s < kSlots; ++s) for (int i = 0; i < kMaxPh; ++i) ev[s][i] = nullptr; }
    ~EvProf() {
        if (!made) return;
        for (int s = 0; s < kSlots; ++s)
            for (int i = 0; i < kMaxPh; ++i)
                if (ev[s][i]) cudaEventDestroy(ev[s][i]);
    }
    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    /// Starts a sample and records the first boundary; -1 when all slots are still in flight.
    int begin(cudaStream_t st) {
        if (!made) {
            for (int s = 0; s < kSlots; ++s)
                for (int i = 0; i < kMaxPh; ++i)
                    if (cudaEventCreateWithFlags(&ev[s][i], cudaEventDefault) != cudaSuccess) { cudaGetLastError(); return -1; }
            made = 1;
        }
        if (live >= kSlots || armed[next]) return -1;
        const int s = next;
        next = (next + 1) % kSlots;
        if (cudaEventRecord(ev[s][0], st) != cudaSuccess) { cudaGetLastError(); return -1; }
        hms[s][0] = now_ms();
        nph[s] = 1; armed[s] = true; ++live;
        return s;
    }
    void mark(int s, cudaStream_t st) {
        if (s < 0 || !armed[s] || nph[s] >= kMaxPh) return;
        const int i = nph[s];
        if (cudaEventRecord(ev[s][i], st) != cudaSuccess) { cudaGetLastError(); return; }
        hms[s][i] = now_ms();
        ++nph[s];
    }
    /// Hands every finished sample to f(gpu_ms, host_ms, n_durations) and releases its slot.
    template <class F>
    void drain(F f) {
        for (int s = 0; s < kSlots; ++s) {
            if (!armed[s] || nph[s] < 2) continue;
            if (cudaEventQuery(ev[s][nph[s] - 1]) != cudaSuccess) { cudaGetLastError(); continue; }
            double g[kMaxPh - 1], h[kMaxPh - 1];
            int n = nph[s] - 1;
            bool ok = true;
            for (int i = 0; i < n; ++i) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, ev[s][i], ev[s][i + 1]) != cudaSuccess) { cudaGetLastError(); ok = false; break; }
                g[i] = ms;
                h[i] = hms[s][i + 1] - hms[s][i];
            }
            armed[s] = false; --live;
            if (ok) f(g, h, n);
        }
    }
};

/// Host span accumulator for the staging profile: every call is free while the profile is off.
struct SpanTimer {
    const bool on;
    double t0, start;
    explicit SpanTimer(bool p) : on(p), t0(p ? EvProf::now_ms() : 0.0), start(t0) {}
    double stop() {
        if (!on) return 0.0;
        const double n = EvProf::now_ms();
        const double d = n - t0;
        t0 = n;
        return d;
    }
    double total() const { return on ? EvProf::now_ms() - start : 0.0; }
};

}  // namespace
}  // namespace strata::nemotron
