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
// output of every (token, slot) pair. The kernel times are printed for information only.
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

    PCK(cudaFree(E.sec4));
    PCK(cudaFree(E.dev));
    std::printf("%s: %d of %d checks equal\n", g_failed ? "FAIL" : "PASS", g_cases - g_failed, g_cases);
    return g_failed ? 1 : 0;
}
