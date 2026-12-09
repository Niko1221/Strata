// engine/src/inkling2/cuda/ink_attn_tc_kv_test.cu - CTest of the tensor-core split-K attention (ink_attn_tc.cuh) on the INT8 / INT4 caches (K8V8 = kv_fmt 2, K8V4 = kv_fmt 3),
// against the old scalar kernel (k_ink_flash_gqa_splitk + merge) on the same bytes. FP8 and FP16 are in it as the untouched-path guard.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// The KV is written by the engine's own writer (k_ink_kv_write), so the scales and the 4-bit packing are the real ones. Cases:
//   - 32K / 128K / 262K keys, M = 1 (plain step) and M = 12 (verify tree), K8V8 and K8V4, normal data;
//   - the saturation case: V with |V| amax = 21 / 100 / 800 (> 14 is where a K8V4 V scale of amax / 7 times 2^15 would pass 65504 in the FP16 PV operand) and one key that takes all
//     the probability (p = 1), so the PV operand is p * v_sc * 2^15 at its largest; the result must stay finite and equal the old kernel's.
// Gates (ctest entries, one process each because the switches are read once):
//   default     STRATA_INK_TC_ATTN_KV8 unset: launch() refuses K8V8 / K8V4 (the old kernel keeps them), takes FP16 / FP8
//   kv8         STRATA_INK_TC_ATTN_KV8=1: launch() takes K8V8 / K8V4 too
//   minctx      STRATA_INK_TC_ATTN_MIN_CTX=100000 (above the test's capacity): launch() refuses every format
//   rule        the 0.2.26 default rule (by_rule = true, capacity 65536): takes FP8 only, one-token step only, nothing below 65536 positions
// Usage: ink_attn_tc_kv_test [--ctx 32768,131072,262144] [--reps N] [--quick] [--short] [--gate default|kv8|minctx|rule]
// Exit code 0 = pass, 77 = no usable GPU (sm_80+ needed), anything else = failure.
#include "ink_attn.cuh"
#include "ink_attn_tc.cuh"
#include "ink_cuda.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::ink;

static __device__ __forceinline__ uint32_t mix32(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((x ^ (x >> 31)) >> 16);
}
static __device__ __forceinline__ float rnd(uint64_t i, uint64_t seed) { return ((mix32(i * 2654435761ull + seed) & 0xFFFFFF) * (1.0f / 16777216.0f)) - 0.5f; }
// about N(0, 1): four uniforms
static __device__ __forceinline__ float gauss(uint64_t i, uint64_t seed) {
    return (rnd(i * 4 + 0, seed) + rnd(i * 4 + 1, seed) + rnd(i * 4 + 2, seed) + rnd(i * 4 + 3, seed)) * 1.7320508f;
}
static __device__ __forceinline__ float needle_dir(int d) { return ((mix32((uint64_t)d * 77 + 5) & 1) ? 1.0f : -1.0f); }   // +-1 per dim: |u|^2 = 128

__global__ void k_fill_f32(float* p, size_t n, uint64_t seed, float amp, float off) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = rnd(i, seed) * amp + off;
}
// q rows all equal to the needle direction u (the saturation case)
__global__ void k_fill_q_needle(float* q, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) q[i] = needle_dir((int)(i % kInkHeadDim));
}

// K / V of `count` tokens from position `base`: normal data (K sigma ksig, V sigma vsig), or the saturation data (vspike > 0): V = N(0,1) with element 0 = +-vspike
// (so the cell amax is exactly vspike), and the token `needle` has K = 6 u (every q row is u: its score beats the others by far, p = 1)
__global__ void k_gen_kv(float* k, float* v, int* pos, int base, int count, uint64_t seed, float ksig, float vsig, float vspike, int needle) {
    const size_t n = (size_t)count * kInkKVDim;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const int t = (int)(i / kInkKVDim), d = (int)(i % kInkHeadDim);
        const uint64_t g = (uint64_t)base * kInkKVDim + i;
        float kk = gauss(g, seed) * ksig, vv = gauss(g, seed + 1) * vsig;
        if (vspike > 0.0f) {
            vv = gauss(g, seed + 1);
            if (d == 0) vv = (mix32(g + 3) & 1) ? vspike : -vspike;
            if (base + t == needle) kk = 6.0f * needle_dir(d);
        }
        k[i] = kk;
        v[i] = vv;
        if (i % kInkKVDim == 0) pos[t] = base + t;
    }
}

struct Tree { int M; int tp0; uint8_t anc[32 * 8]; uint8_t dep[32]; int32_t pos[32]; };
static Tree make_tree(int M, int tp0, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 12345u;
    auto next = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    Tree t{};
    t.M = M; t.tp0 = tp0;
    int parent[32] = {};
    t.dep[0] = 0;
    for (int i = 1; i < M; ++i) {
        int p;
        do { p = (int)(next() % (uint32_t)i); } while (t.dep[p] >= 7);
        parent[i] = p;
        t.dep[i] = (uint8_t)(t.dep[p] + 1);
    }
    for (int i = 0; i < M; ++i) {
        int chain[8], n = 0;
        for (int c = i;; c = parent[c]) { chain[n++] = c; if (c == 0) break; }
        for (int d = 0; d < n; ++d) t.anc[i * 8 + d] = (uint8_t)chain[n - 1 - d];
        t.pos[i] = tp0 + t.dep[i];
    }
    return t;
}

struct Bufs {
    InkKvVisitDesc kv{};
    float *q = nullptr, *rel = nullptr, *sinks = nullptr, *tk = nullptr, *tv = nullptr;
    int32_t* pos = nullptr;
    uint8_t* anc = nullptr; uint8_t* dep = nullptr;
    float *pm = nullptr, *pl = nullptr, *po = nullptr, *out[2] = {};
    float *gk = nullptr, *gv = nullptr;   // generator chunks
    int32_t* gpos = nullptr;
    int cap = 0;
};
static const int MMAX = 32;
static const int kChunk = 2048;
static int g_reps = 3;

static bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e)); return false; }
    return true;
}
static float ms_between(cudaEvent_t a, cudaEvent_t b) { float ms = 0; cudaEventElapsedTime(&ms, a, b); return ms; }

static bool alloc_kv(Bufs& b, int fmt, int cap) {
    InkKvVisitDesc& kv = b.kv;
    kv = InkKvVisitDesc{};
    const size_t cells = (size_t)cap * kInkKVHeads, n8 = cells * kInkHeadDim;
    bool ok = true;
    if (fmt == 0) {
        ok &= ck(cudaMalloc(&kv.k_f16, n8 * 2), "k_f16"); ok &= ck(cudaMalloc(&kv.v_f16, n8 * 2), "v_f16");
    } else {
        ok &= ck(cudaMalloc(&kv.k_f8, n8), "k_f8");
        ok &= ck(cudaMalloc(&kv.v_f8, fmt == 3 ? n8 / 2 : n8), "v_f8");
        ok &= ck(cudaMalloc(&kv.k_sc, cells * 4), "k_sc"); ok &= ck(cudaMalloc(&kv.v_sc, cells * 4), "v_sc");
    }
    kv.cap_pos = cap; kv.dev_cap = cap; kv.host_cap = 0; kv.is_swa = false; kv.kv_fmt = (uint8_t)fmt;
    b.cap = cap;
    return ok;
}
static void free_kv(Bufs& b) {
    InkKvVisitDesc& kv = b.kv;
    cudaFree(kv.k_f16); cudaFree(kv.v_f16); cudaFree(kv.k_f8); cudaFree(kv.v_f8); cudaFree(kv.k_sc); cudaFree(kv.v_sc);
    kv = InkKvVisitDesc{};
}
// the whole cache of `n` tokens through the engine's writer
static bool fill_kv(Bufs& b, int n, uint64_t seed, float ksig, float vsig, float vspike, int needle) {
    for (int base = 0; base < n; base += kChunk) {
        const int cnt = std::min(kChunk, n - base);
        k_gen_kv<<<1024, 256>>>(b.gk, b.gv, b.gpos, base, cnt, seed, ksig, vsig, vspike, needle);
        k_ink_kv_write<<<dim3(kInkKVHeads, cnt), 128>>>(b.gk, b.gv, nullptr, 0, b.gpos, b.kv, cnt);
    }
    return ck(cudaDeviceSynchronize(), "fill_kv");
}

struct Result { bool pass; double rel_l2, max_abs, peak, max_rel, t_old, t_new; };

// one case: M rows at n keys. tree = verify tree (the rows' own ancestors are the tail), else M plain rows at the same position. needle = saturation data (q = u on every head)
static Result run_case(Bufs& b, int M, int n, bool tree, bool needle, bool timing, uint32_t seed) {
    Result r{false, 0, 0, 0, 0, 0, 0};
    Tree t = make_tree(M, n, seed);
    if (!tree) { for (int i = 0; i < M; ++i) t.pos[i] = n - 1; }
    cudaMemcpy(b.pos, t.pos, M * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b.anc, t.anc, 32 * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(b.dep, t.dep, 32, cudaMemcpyHostToDevice);
    const size_t nrel = (size_t)M * kInkHeads * (kInkRelExtent + 1);
    if (needle) {
        k_fill_q_needle<<<64, 256>>>(b.q, (size_t)M * kInkHeads * kInkHeadDim);
        cudaMemset(b.rel, 0, nrel * 4);
        cudaMemset(b.sinks, 0, (size_t)M * kInkHeads * 4);
        k_fill_f32<<<64, 256>>>(b.tk, (size_t)M * kInkKVHeads * kInkHeadDim, seed * 3 + 4, 1.0f, 0.0f);
        k_fill_f32<<<64, 256>>>(b.tv, (size_t)M * kInkKVHeads * kInkHeadDim, seed * 3 + 5, 1.0f, 0.0f);
    } else {
        k_fill_f32<<<256, 256>>>(b.q, (size_t)M * kInkHeads * kInkHeadDim, seed * 3 + 1, 3.0f, 0.0f);
        k_fill_f32<<<256, 256>>>(b.rel, nrel, seed * 3 + 2, 2.0f, 0.0f);
        k_fill_f32<<<4, 256>>>(b.sinks, (size_t)M * kInkHeads, seed * 3 + 3, 4.0f, 0.0f);
        k_fill_f32<<<64, 256>>>(b.tk, (size_t)M * kInkKVHeads * kInkHeadDim, seed * 3 + 4, 4.0f, 0.0f);
        k_fill_f32<<<64, 256>>>(b.tv, (size_t)M * kInkKVHeads * kInkHeadDim, seed * 3 + 5, 4.0f, 0.0f);
    }
    if (!ck(cudaDeviceSynchronize(), "inputs")) return r;

    const int n_old = kInkAttnMaxSplits, n_new = strata::ink::tcattn::kSlots;
    auto old_path = [&]() {
        k_ink_flash_gqa_splitk<<<dim3(kInkKVHeads, n_old, M), 128>>>(b.q, b.rel, b.sinks, b.kv, nullptr, 0, b.pos, tree ? b.tk : nullptr, tree ? b.tv : nullptr,
                                                                      tree ? b.anc : nullptr, tree ? b.dep : nullptr, n, b.pm, b.pl, b.po, M, n_old);
        k_ink_flash_gqa_merge<<<dim3(kInkHeads, M), 128>>>(b.pm, b.pl, b.po, nullptr, b.out[0], M, n_old);
    };
    auto new_path = [&]() -> bool {
        const bool ok = strata::ink::tcattn::launch(0, b.q, b.rel, b.sinks, b.kv, nullptr, 0, b.pos, tree ? b.tk : nullptr, tree ? b.tv : nullptr, tree ? b.anc : nullptr,
                                                    tree ? b.dep : nullptr, kInkMaxTreeDepth, b.pm, b.pl, b.po, M);
        if (ok) strata::ink::tcattn::merge(0, b.pm, b.pl, b.po, nullptr, b.out[1], nullptr, b.pos, tree, b.kv.cap_pos, M);
        return ok;
    };
    old_path();
    if (!ck(cudaDeviceSynchronize(), "old path")) return r;
    cudaMemset(b.pm, 0xFF, (size_t)M * kInkHeads * n_new * 4);   // garbage: every slot must be written by the kernel
    cudaMemset(b.pl, 0xFF, (size_t)M * kInkHeads * n_new * 4);
    cudaMemset(b.out[1], 0xFF, (size_t)M * kInkHeads * kInkHeadDim * 4);
    if (!new_path()) { std::printf("  launch() refused\n"); return r; }
    if (!ck(cudaDeviceSynchronize(), "new path")) return r;

    const size_t cnt = (size_t)M * kInkHeads * kInkHeadDim;
    std::vector<float> ref(cnt), got(cnt);
    cudaMemcpy(ref.data(), b.out[0], cnt * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), b.out[1], cnt * 4, cudaMemcpyDeviceToHost);
    double d2 = 0, r2 = 0, mx = 0, peak = 0;
    bool finite = true;
    for (size_t i = 0; i < cnt; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) finite = false;
        const double d = (double)got[i] - (double)ref[i];
        d2 += d * d; r2 += (double)ref[i] * ref[i];
        mx = std::max(mx, std::fabs(d));
        peak = std::max(peak, (double)std::fabs(ref[i]));
    }
    double max_rel = 0;
    for (size_t i = 0; i < cnt; ++i) {
        if (std::fabs(ref[i]) > 0.1 * peak) max_rel = std::max(max_rel, std::fabs((double)got[i] - ref[i]) / std::fabs((double)ref[i]));
    }
    r.rel_l2 = std::sqrt(d2 / std::max(r2, 1e-30)); r.max_abs = mx; r.peak = peak; r.max_rel = max_rel;
    r.pass = finite && r.rel_l2 < 2e-3 && mx < 1e-2 * std::max(peak, 1e-6);
    if (timing) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < 2; ++i) { old_path(); new_path(); }
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int i = 0; i < g_reps; ++i) old_path();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        r.t_old = ms_between(e0, e1) / g_reps;
        cudaEventRecord(e0);
        for (int i = 0; i < g_reps; ++i) new_path();
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        r.t_new = ms_between(e0, e1) / g_reps;
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    return r;
}

static const char* fmt_name(int f) { return f == 0 ? "fp16" : f == 1 ? "fp8 " : f == 2 ? "k8v8" : "k8v4"; }

// the gates: what launch() takes with the environment of this process (force_ref stays -1 = the part switch decides)
static int run_gate(const std::string& mode) {
    Bufs b;
    const int cap = (mode == "rule") ? 65536 : 4096;   // the default rule needs a K/V capacity of tcattn::kRuleMinCtx positions
    int fails = 0;
    float *q, *rel, *sk, *pm, *pl, *po;
    int32_t* pos;
    const size_t np = (size_t)kInkHeads * strata::ink::tcattn::kSlots;
    cudaMalloc(&q, kInkQDim * 4); cudaMalloc(&rel, (size_t)kInkHeads * (kInkRelExtent + 1) * 4); cudaMalloc(&sk, kInkHeads * 4);
    cudaMalloc(&pm, np * 4); cudaMalloc(&pl, np * 4); cudaMalloc(&po, np * kInkHeadDim * 4); cudaMalloc(&pos, 4);
    cudaMemset(q, 0, kInkQDim * 4); cudaMemset(rel, 0, (size_t)kInkHeads * (kInkRelExtent + 1) * 4); cudaMemset(sk, 0, kInkHeads * 4);
    const int32_t p0 = cap - 1;
    cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice);
    for (int fmt = 0; fmt < 4; ++fmt) {
        if (!alloc_kv(b, fmt, cap)) return 2;
        if (b.kv.k_f8) { cudaMemset(b.kv.k_f8, 0, (size_t)cap * kInkKVHeads * kInkHeadDim); cudaMemset(b.kv.v_f8, 0, (size_t)cap * kInkKVHeads * kInkHeadDim / (fmt == 3 ? 2 : 1));
                         cudaMemset(b.kv.k_sc, 0, (size_t)cap * kInkKVHeads * 4); cudaMemset(b.kv.v_sc, 0, (size_t)cap * kInkKVHeads * 4); }
        const bool by_rule = (mode == "rule");
        const bool took = strata::ink::tcattn::launch(0, q, rel, sk, b.kv, nullptr, 0, pos, nullptr, nullptr, nullptr, nullptr, 0, pm, pl, po, 1, 0, 0,
                                                      strata::ink::tcattn::nbuf_cfg(), strata::ink::tcattn::depth_cfg(), by_rule);
        cudaDeviceSynchronize();
        bool want;
        if (mode == "minctx") want = false;
        else if (mode == "rule") want = (fmt == 1);   // the default rule: FP8 only (FP16 is the card set's business, K8V8 / K8V4 stay opt-in)
        else if (mode == "kv8") want = true;
        else want = (fmt <= 1);
        std::printf("gate %-7s %s: launch() %s (expected %s) %s\n", mode.c_str(), fmt_name(fmt), took ? "takes" : "refuses", want ? "takes" : "refuses", took == want ? "ok" : "FAIL");
        fails += (took != want);
        if (by_rule && fmt == 1) {   // the rule is the one-token step only, and needs the capacity
            const bool took2 = strata::ink::tcattn::launch(0, q, rel, sk, b.kv, nullptr, 0, pos, nullptr, nullptr, nullptr, nullptr, 0, pm, pl, po, 2, 0, 0,
                                                           strata::ink::tcattn::nbuf_cfg(), strata::ink::tcattn::depth_cfg(), true);
            cudaDeviceSynchronize();
            std::printf("gate rule   fp8  M=2: launch() %s (expected refuses) %s\n", took2 ? "takes" : "refuses", took2 ? "FAIL" : "ok");
            fails += took2 ? 1 : 0;
            InkKvVisitDesc low = b.kv; low.cap_pos = strata::ink::tcattn::kRuleMinCtx - 1;
            const bool took3 = strata::ink::tcattn::launch(0, q, rel, sk, low, nullptr, 0, pos, nullptr, nullptr, nullptr, nullptr, 0, pm, pl, po, 1, 0, 0,
                                                           strata::ink::tcattn::nbuf_cfg(), strata::ink::tcattn::depth_cfg(), true);
            cudaDeviceSynchronize();
            std::printf("gate rule   fp8  cap %d: launch() %s (expected refuses) %s\n", low.cap_pos, took3 ? "takes" : "refuses", took3 ? "FAIL" : "ok");
            fails += took3 ? 1 : 0;
        }
        free_kv(b);
    }
    cudaFree(q); cudaFree(rel); cudaFree(sk); cudaFree(pm); cudaFree(pl); cudaFree(po); cudaFree(pos);
    std::printf("KV-TEST-GATE-RC=%d\n", fails ? 1 : 0);
    return fails ? 1 : 0;
}

int main(int argc, char** argv) {
    std::vector<int> ctxs = {32768, 131072, 262144};
    bool quick = false, shortctx = false;
    std::string gate;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) {
            ctxs.clear();
            for (char* s = std::strtok(argv[++i], ","); s; s = std::strtok(nullptr, ",")) ctxs.push_back(std::atoi(s));
        } else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--short")) shortctx = true;
        else if (!std::strcmp(argv[i], "--gate") && i + 1 < argc) gate = argv[++i];
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) { std::printf("SKIP: no CUDA device\n"); return 77; }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device %s sm_%d%d, %d SMs, reps %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, g_reps);
    if (!strata::ink::tcattn::tc_attn_dev_ok()) { std::printf("SKIP: below sm_80 (mma.m16n8k16 needs Ampere or newer)\n"); return 77; }
    if (!gate.empty()) return run_gate(gate);

    strata::ink::tcattn::force_ref() = 1;   // this kernel, whatever the part switch / MIN_CTX / KV8 gates say: the gates have their own entries
    int maxctx = 0, minctx = 1 << 30;
    for (int c : ctxs) { maxctx = std::max(maxctx, c); minctx = std::min(minctx, c); }
    if (quick) ctxs = {minctx};
    Bufs b;
    b.cap = maxctx + 64;
    bool ok = true;
    ok &= ck(cudaMalloc(&b.gk, (size_t)kChunk * kInkKVDim * 4), "gk"); ok &= ck(cudaMalloc(&b.gv, (size_t)kChunk * kInkKVDim * 4), "gv"); ok &= ck(cudaMalloc(&b.gpos, kChunk * 4), "gpos");
    ok &= ck(cudaMalloc(&b.q, (size_t)MMAX * kInkHeads * kInkHeadDim * 4), "q");
    ok &= ck(cudaMalloc(&b.rel, (size_t)MMAX * kInkHeads * (kInkRelExtent + 1) * 4), "rel");
    ok &= ck(cudaMalloc(&b.sinks, (size_t)MMAX * kInkHeads * 4), "sinks");
    ok &= ck(cudaMalloc(&b.tk, (size_t)MMAX * kInkKVHeads * kInkHeadDim * 4), "tk"); ok &= ck(cudaMalloc(&b.tv, (size_t)MMAX * kInkKVHeads * kInkHeadDim * 4), "tv");
    ok &= ck(cudaMalloc(&b.pos, MMAX * 4), "pos"); ok &= ck(cudaMalloc(&b.anc, 32 * 8), "anc"); ok &= ck(cudaMalloc(&b.dep, 32), "dep");
    const size_t np = (size_t)MMAX * kInkHeads * strata::ink::tcattn::kSlots;
    ok &= ck(cudaMalloc(&b.pm, np * 4), "pm"); ok &= ck(cudaMalloc(&b.pl, np * 4), "pl"); ok &= ck(cudaMalloc(&b.po, np * kInkHeadDim * 4), "po");
    ok &= ck(cudaMalloc(&b.out[0], (size_t)MMAX * kInkHeads * kInkHeadDim * 4), "o0"); ok &= ck(cudaMalloc(&b.out[1], (size_t)MMAX * kInkHeads * kInkHeadDim * 4), "o1");
    if (!ok) return 2;

    int fails = 0;
    std::printf("%-26s %-9s %-9s %-9s %-9s %-9s %-8s %-8s %s\n", "case", "relL2", "max_abs", "peak", "max_rel", "old ms", "new ms", "speedup", "");
    auto report = [&](const char* tag, const Result& r, bool timing) {
        char tm[64] = "";
        if (timing) std::snprintf(tm, sizeof tm, "%-9.3f %-8.3f x%-6.2f", r.t_old, r.t_new, r.t_old / std::max(r.t_new, 1e-9));
        std::printf("%-26s %-9.2e %-9.2e %-9.3e %-9.2e %s %s\n", tag, r.rel_l2, r.max_abs, r.peak, r.max_rel, tm, r.pass ? "ok" : "FAIL");
        fails += r.pass ? 0 : 1;
    };

    // untouched-path guard: FP16 (32K) and FP8 (smallest ctx), M = 12 tree and M = 1
    for (int fmt : {0, 1}) {
        const int n = fmt == 0 ? std::min(minctx, 32768) : minctx;
        if (!alloc_kv(b, fmt, n + 64) || !fill_kv(b, n, 7 + fmt, 1.6f, 3.0f, 0.0f, -1)) return 2;
        for (int M : {1, 12}) {
            char tag[64];
            std::snprintf(tag, sizeof tag, "%s %s n=%d M=%d", fmt_name(fmt), M > 1 ? "tree " : "plain", n, M);
            report(tag, run_case(b, M, n, M > 1, false, false, 100 + M), false);
        }
        free_kv(b);
    }
    // K8V8 / K8V4: accuracy and kernel time at 32K / 128K / 262K (and, with --short, the short contexts the MIN_CTX switch is about)
    std::vector<int> all = ctxs;
    if (shortctx) { all.insert(all.begin(), {1024, 4099}); }
    for (int fmt : {2, 3}) {
        if (!alloc_kv(b, fmt, maxctx + 64)) return 2;
        if (!fill_kv(b, maxctx, 21 + fmt, 1.6f, 3.0f, 0.0f, -1)) return 2;
        for (int n : all) {
            for (int M : {1, 12}) {
                char tag[64];
                std::snprintf(tag, sizeof tag, "%s %s n=%d M=%d", fmt_name(fmt), M > 1 ? "tree " : "plain", n, M);
                report(tag, run_case(b, M, n, M > 1, false, true, 100 + M), true);
            }
        }
        // saturation: V amax 21 / 100 / 800 and one key that takes all the probability (data rewritten; the first 32768 keys are enough)
        const int ns = std::min(minctx, 32768);
        for (float amax : {21.0f, 100.0f, 800.0f}) {
            if (!fill_kv(b, ns, 31 + fmt, 1.0f, 1.0f, amax, ns / 3)) return 2;
            for (int M : {1, 12}) {
                char tag[64];
                std::snprintf(tag, sizeof tag, "%s sat amax=%-4g n=%d M=%d", fmt_name(fmt), (double)amax, ns, M);
                report(tag, run_case(b, M, ns, M > 1, true, false, 200 + M), false);
            }
        }
        free_kv(b);
    }
    std::printf("KV-TEST-RC=%d\n", fails ? 1 : 0);
    return fails ? 1 : 0;
}
