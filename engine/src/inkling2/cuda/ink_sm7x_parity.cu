// engine/src/inkling2/cuda/ink_sm7x_parity.cu - the sm_70 / sm_75 Inkling kernels against the kernels they replace, bit for bit, on
// synthetic inputs (no model, no download). Exit 0 = every output word equal, 1 = a word differs, 77 = no card of compute capability 7.0+.
//
//   cmake -S engine -B build -DSTRATA_ENABLE_CUDA=ON -DSTRATA_INK_PARITY_SM7X=ON -DCMAKE_CUDA_ARCHITECTURES=70 ...
//   cmake --build build --target ink_sm7x_parity
//   CUDA_VISIBLE_DEVICES=0 ./build/src/inkling2/cuda/ink_sm7x_parity
//
// Prefill MoE: k_ink_moe_wmma_f16_bn128 (gate/up, then down) against k_ink_moe_wmma_f16_bk64<GU, false>, on 128 expert slots that share 8
// SF4 / MX8 bodies of the real Inkling-2-Mini shape. Random weight bytes (E4M3 NaN bytes included), scales in the usual range and fully
// random scale bytes, activations with a few values beyond the FP16 range (the clamp). Compared: the gate/up output in FP32 and the down
// output of every (token, slot) pair.
// Decode MoE: k_ink_moe_{gu,dn}_dec_h<1|4> against k_ink_moe_{gu,dn}_sf4_mx8<1|4> on the same experts, 1 to 23 tokens.
// LM-head screen: k_ink_screen_pass1_multiM_h<1|4> against k_ink_screen_pass1_multiM<1|4> (dot_hat and the lower-bound maxima), 1 to 4 rows.
// Verify GEMV (FP16 weights, 2 to 4 tokens): k_ink_gemv_multi_bf16_mlp<4, true> and the persistent k_ink_gemv_multi_bf16_ps<4, true>
// against k_ink_gemv_multi_bf16<4, true>, fused projections with row counts that are not multiples of 8.
// The kernel times are printed for information only.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "ink_cuda.cuh"
#include "ink_kernels.cuh"
#include "ink_moe_cuda.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

using namespace strata::ink;

namespace {

#define PCK(x)                                                                                                      \
    do {                                                                                                            \
        const cudaError_t e_ = (x);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);           \
            std::exit(2);                                                                                           \
        }                                                                                                           \
    } while (0)

struct Rng {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uni() { return (float)((next() >> 40) * (1.0 / 16777216.0)); }   // [0, 1)
    void bytes(uint8_t* p, size_t n) {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) { const uint64_t v = next(); std::memcpy(p + i, &v, 8); }
        for (; i < n; ++i) p[i] = (uint8_t)next();
    }
};

template <class T> T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    PCK(cudaMalloc(&d, h.size() * sizeof(T)));
    PCK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    PCK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

int g_failed = 0;
int g_cases = 0;

// Compares two buffers as 32-bit words and prints one line per check.
void check(const char* what, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    size_t diff = 0, first = a.size(), nonfinite = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) { if (diff == 0) first = i; ++diff; }
        if ((a[i] & 0x7F800000u) == 0x7F800000u) ++nonfinite;
    }
    ++g_cases;
    if (diff) {
        ++g_failed;
        uint32_t x = a[first], y = b[first];
        float fx, fy;
        std::memcpy(&fx, &x, 4); std::memcpy(&fy, &y, 4);
        std::printf("  FAIL %-34s %zu of %zu words differ (first at %zu: %08x %g vs %08x %g)\n", what, diff, a.size(), first,
                    x, fx, y, fy);
    } else {
        std::printf("  ok   %-34s %zu words equal (%zu not finite in both)\n", what, a.size(), nonfinite);
    }
}

// Mean time of `fn` (one or more kernel launches) over `reps` runs after one warm-up run, in microseconds.
float time_us(const std::function<void()>& fn, int reps = 5) {
    cudaEvent_t t0, t1;
    PCK(cudaEventCreate(&t0)); PCK(cudaEventCreate(&t1));
    fn();
    PCK(cudaEventRecord(t0));
    for (int i = 0; i < reps; ++i) fn();
    PCK(cudaEventRecord(t1));
    PCK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    PCK(cudaEventElapsedTime(&ms, t0, t1));
    PCK(cudaEventDestroy(t0)); PCK(cudaEventDestroy(t1));
    PCK(cudaGetLastError());
    return 1000.0f * ms / reps;
}

// ---------------------------------------------------------------------------------------------------------------- the experts
// 8 bodies in the Inkling-2-Mini layout, expert slot e uses body e % 8: SF4 and MX8 with scales in the usual range (bodies 0, 1, 4..7),
// and one SF4 and one MX8 body (2, 3) whose scales reach the old decode's other branches (large SF4 scales, MX8 exponents outside the
// FP16 range, NaN scale bytes).
struct Experts {
    uint8_t* sec4 = nullptr;
    InkExpertDev* dev = nullptr;
};

Experts make_experts(Rng& r) {
    constexpr size_t R_GU = 2 * kInkInter, K_GU = kInkHidden;   // gate/up rows (gate and up interleaved), K
    constexpr size_t R_DN = kInkHidden, K_DN = kInkInter;
    auto a4k = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
    std::vector<uint8_t> blob;
    InkExpertDev body[8];
    for (int b = 0; b < 8; ++b) {
        const bool mx8 = (b & 1) != 0;
        const bool edge = (b & 6) == 2;
        const size_t gu_bytes = mx8 ? R_GU * K_GU + R_GU * (K_GU / 32) : 16 + R_GU * (K_GU / 2) + R_GU * (K_GU / 16);
        const size_t dn_bytes = mx8 ? R_DN * K_DN + R_DN * (K_DN / 32) : R_DN * (K_DN / 2) + R_DN * (K_DN / 16);
        const size_t off = blob.size();
        const size_t dn_off = a4k(gu_bytes);
        blob.resize(off + a4k(dn_off + dn_bytes));
        uint8_t* p = blob.data() + off;
        r.bytes(p, dn_off + dn_bytes);   // weights: every byte value, E4M3 NaN bytes (0x7F / 0xFF) included
        if (!mx8) {
            const float hdr[4] = {0.25f + r.uni(), 0.25f + r.uni(), 0.25f + r.uni(), 0.25f + r.uni()};   // w_outer = h0 / h1, h2 / h3
            std::memcpy(p, hdr, 16);
            uint8_t* s_gu = p + 16 + R_GU * (K_GU / 2);
            uint8_t* s_dn = p + dn_off + R_DN * (K_DN / 2);
            // E4M3 scales 2^-3 .. 2^1; the edge body up to 2^5 (scale x w_outer >= 4 takes bn128's table branch), signs and NaN bytes
            auto e4 = [&](bool wide) {
                if (!wide) return (uint8_t)(((4 + r.next() % 5) << 3) | (r.next() & 7));
                const uint64_t v = r.next();
                if (v % 64 == 0) return (uint8_t)((v >> 8) & 1 ? 0x7F : 0xFF);
                return (uint8_t)((((v >> 8) & 1) << 7) | ((2 + (v >> 16) % 11) << 3) | ((v >> 24) & 7));
            };
            for (size_t i = 0; i < R_GU * (K_GU / 16); ++i) s_gu[i] = e4(edge);
            for (size_t i = 0; i < R_DN * (K_DN / 16); ++i) s_dn[i] = e4(edge);
        } else {
            uint8_t* s_gu = p + R_GU * K_GU;
            uint8_t* s_dn = p + dn_off + R_DN * K_DN;
            // UE8M0 scales 2^-7 .. 2^3; the edge body also 2^-57 .. 2^-33 and 2^8 .. 2^11 (outside the one-multiply range) and 0 / 255
            auto ue = [&](bool wide) {
                if (!wide) return (uint8_t)(120 + r.next() % 11);
                const uint64_t v = r.next();
                switch (v % 8) {
                    case 0: return (uint8_t)(70 + (v >> 8) % 25);
                    case 1: return (uint8_t)(135 + (v >> 8) % 4);
                    case 2: return (uint8_t)((v >> 8) % 64 == 0 ? ((v >> 16) & 1 ? 0 : 255) : 120);
                    default: return (uint8_t)(95 + (v >> 8) % 40);
                }
            };
            for (size_t i = 0; i < R_GU * (K_GU / 32); ++i) s_gu[i] = ue(edge);
            for (size_t i = 0; i < R_DN * (K_DN / 32); ++i) s_dn[i] = ue(edge);
        }
        body[b].body_off = off;
        body[b].dn_off = (uint32_t)dn_off;
        body[b].gu_code = (uint8_t)(mx8 ? FMT_MX8 : FMT_SF4);
        body[b].dn_code = body[b].gu_code;
        body[b].tier = 0;
    }
    std::vector<InkExpertDev> ex(kInkExperts);
    for (int e = 0; e < kInkExperts; ++e) ex[e] = body[e % 8];
    Experts E;
    E.sec4 = to_dev(blob);
    E.dev = to_dev(ex);
    return E;
}

// ---------------------------------------------------------------------------------------------------------------- the routing
// M tokens: activations (in 1 token of 64, a few values beyond the FP16 range: the clamp), 8 different experts per token, routing
// weights; the tables binned once.
struct Batch {
    int M = 0;
    float* x = nullptr;   // [M, 2304]
    InkMoeWorkspace ws;
};

void make_batch(Batch& B, const Experts& E, Rng& r, int M, int tile_rows) {
    B.M = M;
    std::vector<float> x((size_t)M * kInkHidden);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 4.0f * r.uni() - 2.0f;
        if ((i / kInkHidden) % 64 == 5 && r.next() % 256 == 0) x[i] = (r.next() & 1 ? 1.0f : -1.0f) * (70000.0f + 100000.0f * r.uni());
    }
    std::vector<int32_t> topk((size_t)M * kInkTopK);
    std::vector<float> w((size_t)M * kInkTopK);
    for (int t = 0; t < M; ++t) {
        int pick[kInkExperts];
        for (int e = 0; e < kInkExperts; ++e) pick[e] = e;
        for (int k = 0; k < kInkTopK; ++k) {
            const int j = k + (int)(r.next() % (uint64_t)(kInkExperts - k));
            std::swap(pick[k], pick[j]);
            topk[(size_t)t * kInkTopK + k] = pick[k];
            w[(size_t)t * kInkTopK + k] = 0.05f + r.uni();
        }
    }
    B.x = to_dev(x);
    B.ws.alloc(M);
    PCK(cudaMemcpy(B.ws.topk_idx, topk.data(), topk.size() * 4, cudaMemcpyHostToDevice));
    PCK(cudaMemcpy(B.ws.topk_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    // binned once: the pair order inside an expert comes from atomics, so both kernels must read the same tables
    k_ink_moe_bin<<<1, 128>>>(E.dev, B.ws.topk_idx, M, tile_rows, B.ws.tb);
    PCK(cudaDeviceSynchronize());
}

void free_batch(Batch& B) {
    PCK(cudaFree(B.x));
    B.ws.free_all();
}

// Runs `fn` on cleared outputs and returns the gate/up output (FP32) and the down output.
void run_moe(Batch& B, const std::function<void()>& fn, std::vector<uint32_t>& h, std::vector<uint32_t>& y) {
    const size_t P = (size_t)B.M * kInkTopK;
    PCK(cudaMemset(B.ws.h_f32, 0xFF, P * kInkInter * 4));
    PCK(cudaMemset(B.ws.y_pair, 0xFF, P * kInkHidden * 4));
    fn();
    PCK(cudaDeviceSynchronize());
    h = to_host(reinterpret_cast<const uint32_t*>(B.ws.h_f32), P * kInkInter);
    y = to_host(reinterpret_cast<const uint32_t*>(B.ws.y_pair), P * kInkHidden);
}

// ---------------------------------------------------------------------------------------------------------------- prefill MoE
void prefill_moe(const Experts& E, Rng& r, int M) {
    Batch B;
    make_batch(B, E, r, M, 64);
    const int mt = ink_moe_max_tiles(M, 64);
    const unsigned grid_old = (unsigned)std::min(std::max(1, mt * 36), 4096);
    const unsigned grid_new = (unsigned)std::min(std::max(1, mt * 18), 4096);
    const size_t n4 = (size_t)M * kInkHidden / 4;
    const unsigned grid_cvt = (unsigned)std::min<size_t>((n4 + 255) / 256, 2048);
    auto old_k = [&] {
        k_ink_moe_wmma_f16_bk64<true, false><<<grid_old, 256>>>(E.sec4, E.dev, B.ws.tb, B.x, nullptr, B.ws.h_f32);
        k_ink_moe_wmma_f16_bk64<false, false><<<grid_old, 256>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f32, B.ws.topk_w, B.ws.y_pair);
    };
    auto new_k = [&] {   // the engine passes no FP32 gate/up output; here it is written too, to compare it
        k_ink_f32_to_f16_clamp<<<grid_cvt, 256>>>(B.x, B.ws.x_f16, n4);
        k_ink_moe_wmma_f16_bn128<true><<<grid_new, 256>>>(E.sec4, E.dev, B.ws.tb, B.ws.x_f16, nullptr, B.ws.h_f32, B.ws.h_f16);
        k_ink_moe_wmma_f16_bn128<false><<<grid_new, 256>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f16, B.ws.topk_w, B.ws.y_pair, nullptr);
    };
    std::vector<uint32_t> h0, y0, h1, y1;
    run_moe(B, old_k, h0, y0);
    run_moe(B, new_k, h1, y1);
    std::printf("prefill MoE, %d tokens: bn128 against bk64 (%.0f us -> %.0f us per gate/up + down)\n", M, time_us(old_k),
                time_us(new_k));
    check("gate/up output (FP32)", h0, h1);
    check("down output per pair", y0, y1);
    free_batch(B);
}

// ---------------------------------------------------------------------------------------------------------------- decode MoE
void decode_moe(const Experts& E, Rng& r, int M) {
    Batch B;
    make_batch(B, E, r, M, 16);
    const int max_act = std::min(M * kInkTopK, kInkExperts);
    const dim3 g16(kInkInter / 16, max_act), gd(kInkHidden / 2 / 16, max_act);
    const size_t n4 = (size_t)M * kInkHidden / 4;
    const unsigned grid_cvt = (unsigned)std::min<size_t>((n4 + 255) / 256, 2048);
    auto old_k = [&] {
        if (M == 1) {
            k_ink_moe_gu_sf4_mx8<1><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.x, B.ws.h_f32);
            k_ink_moe_dn_sf4_mx8<1><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f32, B.ws.topk_w, B.ws.y_pair);
        } else {
            k_ink_moe_gu_sf4_mx8<4><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.x, B.ws.h_f32);
            k_ink_moe_dn_sf4_mx8<4><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f32, B.ws.topk_w, B.ws.y_pair);
        }
    };
    auto new_k = [&] {
        k_ink_f32_to_f16_clamp<<<grid_cvt, 256>>>(B.x, B.ws.x_f16, n4);
        if (M == 1) {
            k_ink_moe_gu_dec_h<1, 1, 1><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.x_f16, B.ws.h_f32, B.ws.h_f16);
            k_ink_moe_dn_dec_h<1, 1, 1><<<gd, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f16, B.ws.topk_w, B.ws.y_pair);
        } else {
            k_ink_moe_gu_dec_h<4, 1, 1><<<g16, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.x_f16, B.ws.h_f32, B.ws.h_f16);
            k_ink_moe_dn_dec_h<4, 1, 1><<<gd, 128>>>(E.sec4, E.dev, B.ws.tb, B.ws.h_f16, B.ws.topk_w, B.ws.y_pair);
        }
    };
    std::vector<uint32_t> h0, y0, h1, y1;
    run_moe(B, old_k, h0, y0);
    run_moe(B, new_k, h1, y1);
    std::printf("decode MoE, %d tokens: dec_h against sf4_mx8 (%.0f us -> %.0f us per gate/up + down)\n", M, time_us(old_k),
                time_us(new_k));
    check("gate/up output (FP32)", h0, h1);
    check("down output per pair", y0, y1);
    free_batch(B);
}

// ---------------------------------------------------------------------------------------------------------------- LM-head screen
void head_screen(Rng& r, int V) {
    std::vector<int8_t> q8((size_t)V * kInkHidden);
    r.bytes(reinterpret_cast<uint8_t*>(q8.data()), q8.size());
    std::vector<float> sc(V), eps(V), h((size_t)4 * kInkHidden), hn(4);
    for (auto& v : sc) v = 1e-3f + 1e-2f * r.uni();
    for (auto& v : eps) v = 1e-3f * r.uni();
    for (auto& v : h) v = 2.0f * r.uni() - 1.0f;
    for (auto& v : hn) v = 10.0f + 20.0f * r.uni();
    int8_t* d_q8 = to_dev(q8);
    float *d_sc = to_dev(sc), *d_eps = to_dev(eps), *d_h = to_dev(h), *d_hn = to_dev(hn), *d_dot = nullptr;
    int* d_lb = nullptr;
    PCK(cudaMalloc(&d_dot, (size_t)4 * V * 4));
    PCK(cudaMalloc(&d_lb, 4 * 4));
    int dev = 0, n_sm = 0;
    PCK(cudaGetDevice(&dev));
    PCK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev));
    const int g1 = (V + 7) / 8;
    const unsigned gs = (unsigned)std::min(g1, n_sm * 4);   // the engine's grid for the new kernel
    for (int M : {1, 2, 3, 4}) {
        auto run = [&](bool is_new, std::vector<uint32_t>& dot, std::vector<uint32_t>& lb) {
            PCK(cudaMemset(d_dot, 0xFF, (size_t)4 * V * 4));
            PCK(cudaMemset(d_lb, 0x80, 4 * 4));   // INT_MIN-like start for atomicMax
            if (!is_new && M == 1) k_ink_screen_pass1_multiM<1><<<g1, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_lb, M, V);
            if (!is_new && M > 1)  k_ink_screen_pass1_multiM<4><<<g1, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_lb, M, V);
            if (is_new && M == 1)  k_ink_screen_pass1_multiM_h<1><<<gs, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_lb, M, V);
            if (is_new && M > 1)   k_ink_screen_pass1_multiM_h<4><<<gs, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, d_lb, M, V);
            PCK(cudaDeviceSynchronize());
            dot = to_host(reinterpret_cast<const uint32_t*>(d_dot), (size_t)M * V);
            lb = to_host(reinterpret_cast<const uint32_t*>(d_lb), (size_t)M);
        };
        std::vector<uint32_t> d0, l0, d1, l1;
        run(false, d0, l0);
        run(true, d1, l1);
        const float t0 = time_us([&] {
            if (M == 1) k_ink_screen_pass1_multiM<1><<<g1, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, nullptr, M, V);
            else        k_ink_screen_pass1_multiM<4><<<g1, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, nullptr, M, V);
        });
        const float t1 = time_us([&] {
            if (M == 1) k_ink_screen_pass1_multiM_h<1><<<gs, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, nullptr, M, V);
            else        k_ink_screen_pass1_multiM_h<4><<<gs, 256>>>(d_q8, d_sc, d_eps, d_h, d_hn, d_dot, nullptr, M, V);
        });
        std::printf("LM-head screen, %d rows of %d: multiM_h against multiM (%.0f us -> %.0f us)\n", M, V, t0, t1);
        check("dot_hat", d0, d1);
        check("lower-bound maxima", l0, l1);
    }
    for (void* q : {(void*)d_q8, (void*)d_sc, (void*)d_eps, (void*)d_h, (void*)d_hn, (void*)d_dot, (void*)d_lb}) PCK(cudaFree(q));
}

// ---------------------------------------------------------------------------------------------------------------- verify GEMV
// Projections of one fused launch (rows each) over K columns, FP16 weights; Y of projection p is [M, N_p].
void verify_gemv(Rng& r, int K, std::vector<int> rows) {
    const int count = (int)rows.size();
    int N = 0;
    for (int n : rows) N += n;
    std::vector<__half> w((size_t)N * K);
    for (auto& v : w) v = __float2half_rn(r.uni() - 0.5f);
    std::vector<float> x((size_t)4 * K);
    for (auto& v : x) v = 16.0f * r.uni() - 8.0f;
    __half* d_w = to_dev(w);
    float* d_x = to_dev(x);
    float* d_y = nullptr;
    PCK(cudaMalloc(&d_y, (size_t)4 * N * 4));
    InkMultiProj mp{};
    mp.count = count;
    mp.cumN[0] = 0;
    size_t wo = 0, yo = 0;
    for (int p = 0; p < count; ++p) {
        mp.W[p] = reinterpret_cast<const uint8_t*>(d_w + wo);
        mp.Y[p] = d_y + yo;
        mp.N[p] = rows[p];
        mp.cumN[p + 1] = mp.cumN[p] + rows[p];
        wo += (size_t)rows[p] * K;
        yo += (size_t)4 * rows[p];
    }
    const unsigned grid = (unsigned)((N + 7) / 8);
    for (int M : {2, 3, 4}) {
        auto run = [&](int which, std::vector<uint32_t>& y) {   // 0 = the default kernel, 1 = mlp, 2 = persistent
            PCK(cudaMemset(d_y, 0xFF, (size_t)4 * N * 4));
            bool launched = true;
            if (which == 0) k_ink_gemv_multi_bf16<4, true><<<grid, 128>>>(mp, d_x, M, K);
            if (which == 1) k_ink_gemv_multi_bf16_mlp<4, true><<<grid, 128>>>(mp, d_x, M, K);
            if (which == 2) launched = ink_gemv_ps_launch(0, mp, N, d_x, M, K);
            PCK(cudaDeviceSynchronize());
            const std::vector<uint32_t> all = to_host(reinterpret_cast<const uint32_t*>(d_y), (size_t)4 * N);
            y.clear();   // the written rows: projection p, token m < M at Y[p] + m * N[p]
            size_t base = 0;
            for (int p = 0; p < count; ++p) {
                y.insert(y.end(), all.begin() + base, all.begin() + base + (size_t)M * rows[p]);
                base += (size_t)4 * rows[p];
            }
            return launched;
        };
        std::vector<uint32_t> y0, y1, y2;
        run(0, y0);
        run(1, y1);
        const bool ps = run(2, y2);
        const float t0 = time_us([&] { k_ink_gemv_multi_bf16<4, true><<<grid, 128>>>(mp, d_x, M, K); });
        const float t1 = time_us([&] { k_ink_gemv_multi_bf16_mlp<4, true><<<grid, 128>>>(mp, d_x, M, K); });
        const float t2 = ps ? time_us([&] { ink_gemv_ps_launch(0, mp, N, d_x, M, K); }) : 0.0f;
        std::printf("verify GEMV, M %d, K %d, %d rows in %d projections: default %.1f us, mlp %.1f us, persistent %.1f us\n", M, K, N,
                    count, t0, t1, t2);
        check("mlp against default", y0, y1);
        if (ps) check("persistent against default", y0, y2);
        else    std::printf("  --   persistent kernel not taken for this shape (X does not fit 48 KB)\n");
    }
    for (void* q : {(void*)d_w, (void*)d_x, (void*)d_y}) PCK(cudaFree(q));
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc; (void)argv;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("SKIP: no CUDA device\n"); return 77; }
    cudaDeviceProp p{};
    PCK(cudaGetDeviceProperties(&p, 0));
    std::printf("ink_sm7x_parity on %s (sm_%d%d)\n", p.name, p.major, p.minor);
    if (p.major < 7) { std::printf("SKIP: the kernels need compute capability 7.0 or newer\n"); return 77; }

    Rng r{0x5EED0705ull};
    const Experts E = make_experts(r);
    for (int M : {2048, 333}) prefill_moe(E, r, M);
    for (int M : {1, 2, 4, 7, 16, 23}) decode_moe(E, r, M);
    head_screen(r, 50021);
    verify_gemv(r, 2304, {4104, 2304, 1001});
    verify_gemv(r, 1152, {2304});
    verify_gemv(r, 4608, {1028});

    PCK(cudaFree(E.sec4));
    PCK(cudaFree(E.dev));
    std::printf("%s: %d of %d checks equal\n", g_failed ? "FAIL" : "PASS", g_cases - g_failed, g_cases);
    return g_failed ? 1 : 0;
}
