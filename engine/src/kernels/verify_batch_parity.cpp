// src/kernels/verify_batch_parity.cpp - the verify window's one-launch forms (the hyper-connection write, the PLE post-ops) against the per-token launches they
// replace, bitwise.
//
//     build/verify_batch_parity
//
// 1. native_gr_post_multi against n native_gr_post calls (the hyper-connection write before the PLE block).
// 2. native_ple_postops_batch_snap (STRATA_DF_PLE) against the per-token loop of the verify window: per token
//    native_ple_postops, ple_history_advance and a copy of the history (the commit's snapshot); the results, the final
//    history and every snapshot, including windows spanning the nine history rows.
//    Also check the prompt path at 2048 columns, where dividing by N is exact for these inputs.
//    Skipped where the engine switches the batched PLE post-ops off itself (an engine built with CUDA 12.8 on a compute
//    capability 12.0 card: sm120_series.hpp ple_batch_resolve, the rule the prompt path uses; STRATA_PLE_BATCH=1 runs it anyway).
// GPU, synthetic, no model.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/sm120_series.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// The set-up copies and fills run on the legacy default stream, which does NOT order work on the non-blocking stream
// the kernels run on (and cudaMemset / a pageable cudaMemcpy may return before the device has finished them): each
// one is completed here, or a kernel could read its inputs - or have its outputs overwritten - while they land.
template <typename T>
T* dalloc(size_t n, int fill = 0) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, fill, n * sizeof(T) + 64), "memset");
    ck(cudaDeviceSynchronize(), "memset sync");
    return p;
}

template <typename T>
std::vector<T> read(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "read");
    return h;
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    ck(cudaDeviceSynchronize(), "upload sync");
    return d;
}

void report(const char* what, bool ok) {
    std::printf("%-64s %s\n", what, ok ? "bitwise equal" : "DIFFERENT");
    if (!ok) ++g_fail;
}

// ---- 1. the hyper-connection write
void gr_post(cudaStream_t s) {
    const int N = 2560, HC = 4;
    std::mt19937 rng(12);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int n : {2, 4, 8}) {
        std::vector<float> r((size_t) n * HC * N), bo((size_t) n * N), inj((size_t) n * HC);
        for (auto& x : r) x = nd(rng);
        for (auto& x : bo) x = nd(rng);
        for (auto& x : inj) x = 3.f * nd(rng);
        float* r0 = upload(r);
        float* r1 = upload(r);
        float* d_bo = upload(bo);
        float* d_inj = upload(inj);
        for (int t = 0; t < n; ++t)
            k::native_gr_post(r0 + (size_t) t * HC * N, d_bo + (size_t) t * N, d_inj + (size_t) t * HC,
                              r0 + (size_t) t * HC * N, N, HC, s);
        k::native_gr_post_multi(r1, d_bo, d_inj, r1, N, HC, n, (long long) HC * N, N, HC, s);
        ck(cudaStreamSynchronize(s), "gr post");
        char what[128];
        std::snprintf(what, sizeof what, "native_gr_post_multi, %d tokens (in place)", n);
        report(what, read(r0, r.size()) == read(r1, r.size()));
        cudaFree(r0); cudaFree(r1); cudaFree(d_bo); cudaFree(d_inj);
    }
}

// ---- 2. the PLE post-ops of a window, with the commit's history snapshots
void ple(cudaStream_t s) {
    constexpr int N = k::NG_N_EMBD, D = k::NG_HC_DIM, HS = k::NG_HIST * k::NG_HC_DIM;
    std::mt19937 rng(13);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> nk(D), nq(D), nc(D);
    for (auto* v : {&nk, &nq, &nc})
        for (auto& x : *v) x = 1.f + 0.1f * nd(rng);
    std::vector<uint16_t> conv((size_t) 4 * D);
    for (auto& x : conv) x = k::f16_from_f32(0.3f * nd(rng));
    k::PleWeights w;
    w.norm_key = upload(nk);
    w.norm_query = upload(nq);
    w.norm_conv = upload(nc);
    w.conv1d_f16 = upload(conv);
    std::vector<float> hist0((size_t) HS);
    for (auto& x : hist0) x = nd(rng);
    for (int n : {1, 2, 3, 4, 8, 9, 17}) {
        std::vector<float> key((size_t) n * D), hid((size_t) n * D), val((size_t) n * N);
        for (auto& x : key) x = 4.f * nd(rng);
        for (auto& x : hid) x = nd(rng);
        for (auto& x : val) x = nd(rng);
        // per token, as the verify window's loop: native_ple_postops (ple_block_projected's buffers), the history
        // advance and the snapshot copy
        float* key0 = upload(key);
        float* hid0 = upload(hid);
        float* val0 = upload(val);
        float* hist_a = upload(hist0);
        float* snap_a = dalloc<float>((size_t) n * HS);
        float *q = dalloc<float>(D), *nrm = dalloc<float>(D), *g = dalloc<float>(4), *gd = dalloc<float>(D);
        float* cv = dalloc<float>(D);
        for (int t = 0; t < n; ++t) {
            k::NativePlePostopsBuffers b{q, nrm, g, gd, nrm, cv, hid0 + (size_t) t * D};
            k::native_ple_postops(key0 + (size_t) t * D, hid0 + (size_t) t * D, val0 + (size_t) t * N, hist_a, w, b, s);
            k::ple_history_advance(hist_a, nrm, s);
            ck(cudaMemcpyAsync(snap_a + (size_t) t * HS, hist_a, (size_t) HS * 4, cudaMemcpyDeviceToDevice, s), "snap");
        }
        // the window's one pass
        float* key1 = upload(key);
        float* hid1 = upload(hid);
        float* val1 = upload(val);
        float* hist_b = upload(hist0);
        float* snap_b = dalloc<float>((size_t) n * HS);
        float *qn = dalloc<float>((size_t) n * D), *gated = dalloc<float>((size_t) n * D), *gate = dalloc<float>((size_t) n * 4);
        k::native_ple_postops_batch_snap(key1, hid1, val1, hist_b, w, qn, gated, gate, n, snap_b, s);
        ck(cudaStreamSynchronize(s), "ple");
        char what[128];
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: results", n);
        report(what, read(hid0, hid.size()) == read(hid1, hid.size()));
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: history", n);
        report(what, read(hist_a, (size_t) HS) == read(hist_b, (size_t) HS));
        std::snprintf(what, sizeof what, "native_ple_postops_batch_snap, %d tokens: snapshots", n);
        report(what, read(snap_a, (size_t) n * HS) == read(snap_b, (size_t) n * HS));
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if constexpr (N == 2048) {
            ck(cudaMemcpyAsync(key1, key.data(), key.size() * sizeof(float), cudaMemcpyHostToDevice, s), "reset key");
            ck(cudaMemcpyAsync(hid1, hid.data(), hid.size() * sizeof(float), cudaMemcpyHostToDevice, s), "reset hidden");
            ck(cudaMemcpyAsync(hist_b, hist0.data(), HS * sizeof(float), cudaMemcpyHostToDevice, s), "reset history");
            k::native_ple_postops_batch(key1, hid1, val1, hist_b, w, qn, gated, gate, n, s);
            ck(cudaStreamSynchronize(s), "prompt PLE");
            const auto ref = read(hid0, hid.size()), got = read(hid1, hid.size());
            const auto ha = read(hist_a, HS), hb = read(hist_b, HS);
            std::snprintf(what, sizeof what, "native_ple_postops_batch, %d tokens: results and history", n);
            report(what, std::memcmp(ref.data(), got.data(), hid.size() * sizeof(float)) == 0 &&
                         std::memcmp(ha.data(), hb.data(), HS * sizeof(float)) == 0);
        }
#endif
        for (float* p : {key0, hid0, val0, hist_a, snap_a, q, nrm, g, gd, cv, key1, hid1, val1, hist_b, snap_b, qn, gated,
                         gate})
            cudaFree(p);
    }
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// Independent slots and interleaved proposals of the same slot, including the self-commit/no-snapshot case.
void ple_slots(cudaStream_t s) {
    constexpr int N = k::NG_N_EMBD, D = k::NG_HC_DIM, HS = k::NG_HIST * D;
    std::mt19937 rng(213);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> nk(D), nq(D), nc(D);
    for (auto* v : {&nk, &nq, &nc}) for (auto& x : *v) x = 1.f + 0.1f * nd(rng);
    std::vector<uint16_t> conv((size_t) 4 * D);
    for (auto& x : conv) x = k::f16_from_f32(0.3f * nd(rng));
    k::PleWeights w{};
    w.norm_key = upload(nk); w.norm_query = upload(nq); w.norm_conv = upload(nc); w.conv1d_f16 = upload(conv);
    for (int n : {1, 8, 12, 16}) if (n <= k::kWindowMaxT) for (int mode : {0, 1, 2}) {
        // mode 0: each row its own slot; mode 1: interleaved repeats; mode 2: repeats without snapshots.
        const int slots = mode == 0 ? n : 3;
        std::vector<float> key((size_t) n * D), hid((size_t) n * D), val((size_t) n * N), hist((size_t) slots * HS);
        for (auto* v : {&key, &hid, &val, &hist}) for (auto& x : *v) x = nd(rng);
        float *key0 = upload(key), *hid0 = upload(hid), *val0 = upload(val), *ha = upload(hist);
        float *key1 = upload(key), *hid1 = upload(hid), *val1 = upload(val), *hb = upload(hist);
        float *sa = dalloc<float>((size_t) n * HS), *sb = dalloc<float>((size_t) n * HS);
        float *q = dalloc<float>(D), *norm = dalloc<float>(D), *gate0 = dalloc<float>(4);
        float *gd = dalloc<float>(D), *cv = dalloc<float>(D);
        float *qn = dalloc<float>((size_t) n * D), *gated = dalloc<float>((size_t) n * D);
        float *gate = dalloc<float>((size_t) n * 4);
        std::vector<float*> histories(n);
        for (int t = 0; t < n; ++t) {
            const int slot = mode == 0 ? t : t % slots;
            histories[t] = hb + (size_t) slot * HS;
            k::NativePlePostopsBuffers b{q, norm, gate0, gd, norm, cv, hid0 + (size_t) t * D};
            float* h = ha + (size_t) slot * HS;
            k::native_ple_postops(key0 + (size_t) t * D, hid0 + (size_t) t * D, val0 + (size_t) t * N, h, w, b, s);
            k::ple_history_advance(h, norm, s);
            if (mode != 2) ck(cudaMemcpyAsync(sa + (size_t) t * HS, h, (size_t) HS * 4, cudaMemcpyDeviceToDevice, s), "slot snap");
        }
        k::native_ple_postops_slot_batch(key1, hid1, val1, histories.data(), w, qn, gated, gate, n, mode == 2 ? nullptr : sb, s);
        ck(cudaStreamSynchronize(s), "slot ple");
        auto bits_equal = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        char what[128];
        std::snprintf(what, sizeof what, "slot PLE T=%d mode=%d results", n, mode);
        report(what, bits_equal(read(hid0, hid.size()), read(hid1, hid.size())));
        std::snprintf(what, sizeof what, "slot PLE T=%d mode=%d histories", n, mode);
        report(what, bits_equal(read(ha, hist.size()), read(hb, hist.size())));
        if (mode != 2) {
            std::snprintf(what, sizeof what, "slot PLE T=%d mode=%d snapshots", n, mode);
            report(what, bits_equal(read(sa, (size_t) n * HS), read(sb, (size_t) n * HS)));
        }
        for (float* p : {key0,hid0,val0,ha,key1,hid1,val1,hb,sa,sb,q,norm,gate0,gd,cv,qn,gated,gate}) cudaFree(p);
    }
    for (const void* p : {static_cast<const void*>(w.norm_key), static_cast<const void*>(w.norm_query),
                          static_cast<const void*>(w.norm_conv), static_cast<const void*>(w.conv1d_f16)}) cudaFree(const_cast<void*>(p));
}
#endif

}  // namespace

int main() {
    cudaDeviceProp prop{};
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("verify_batch_parity: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
    gr_post(s);
    // the engine's own rule for the batched PLE post-ops (prefill.cpp ple_batch_enabled, same toolkit arguments): off for a CUDA 12.8 build on a 12.0 card unless STRATA_PLE_BATCH says otherwise
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    constexpr int kRt = CUDART_VERSION;
    constexpr bool kHip = false;
#else
    constexpr int kRt = 0;      // a HIP build has no CUDA toolkit version: the engine passes 0 and hip = true
    constexpr bool kHip = true;
#endif
    if (strata::ple_batch_resolve(std::getenv("STRATA_PLE_BATCH"), kRt, kHip, prop.major, prop.minor)) {
        ple(s);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ple_slots(s);
#endif
    }
    else
        std::printf("SKIP native_ple_postops_batch_snap: built with CUDA 12.8 for RTX 50: the batched PLE post-ops are switched off in this build "
                    "(STRATA_PLE_BATCH=1 runs the step anyway)\n");
    std::printf("verify_batch_parity: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
