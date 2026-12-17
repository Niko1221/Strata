// Microbenchmark of the prompt path's routed-expert calls (gate/up + SwiGLU + down) on real expert tensors from a GGUF, gfx1030 only.
//
//     hip_expert_i8_bench <model.gguf> [T] [layer ...]       (default T 8192; default layers: the first layer of every distinct gate/up / down type pair)
//
// Per layer: the layer's experts are packed as engine blobs (gate rows, up rows, down rows; native_expert_layout), every token routes to K distinct experts (K the
// GGUF's expert_used_count: Qwen4 8 of 256, Flash-Next 10 of 512; uniform, and a skewed draw: Zipf s = 1 over a random expert order), the groups are the experts
// with entries, cut into calls of G experts as prefill.cpp does (each call's starts relative to its first entry, its destinations the identity, cap_groups = the
// call's experts, cap_entries = its entries).  STRATA_BENCH_CFGS = comma-separated kernel@G (default "auto@16,i8l@16"):
//   auto   native_expert_i8, the current kernels with the engine's tile pick (STRATA_EXPERT_I8L / _I8E off)
//   tmN    native_expert_i8, STRATA_I8_TM=N
//   i8e    native_expert_i8 with STRATA_EXPERT_I8E=1          i8l   native_expert_i8 with STRATA_EXPERT_I8L=1 (its own floor applies)
//   grp    native_expert_grouped (the few-rows route the engine takes under i8_fewrows_takes; its q8_1 rows here are the int8 image's bytes: timing only)
//   G      experts per call (0 = all experts with an entry in one call)
// The configurations are timed interleaved after a 0.3 s warm-up (minimum and median of STRATA_BENCH_REPS, default 9, each after a warm call of the same
// configuration): timed one after another, the first one after the idle routing setup ran up to 20% faster than the same configuration a second later.
#include <hip/hip_runtime.h>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/dense_i8.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

#define HCHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

template <typename T>
T* dalloc(size_t n) {
    void* p = nullptr;
    HCHECK(hipMalloc(&p, n * sizeof(T) + 256));
    HCHECK(hipMemset(p, 0, n * sizeof(T) + 256));
    return (T*) p;
}

struct Routing {
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, tok;
};

// tokens x K distinct experts; w = the experts' draw weights; groups = the experts with entries, entries grouped by expert
Routing route(int64_t T, int K, int n_exp, const std::vector<double>& w, const uint8_t* blobs, size_t slot, std::mt19937& rng) {
    std::vector<std::vector<int32_t>> per(n_exp);
    std::discrete_distribution<int> pick(w.begin(), w.end());
    std::vector<int> chosen((size_t) K);
    for (int64_t t = 0; t < T; ++t) {
        int n = 0;
        while (n < K) {
            const int e = pick(rng);
            if (std::find(chosen.begin(), chosen.begin() + n, e) == chosen.begin() + n) chosen[(size_t) n++] = e;
        }
        for (int j = 0; j < K; ++j) per[(size_t) chosen[(size_t) j]].push_back((int32_t) t);
    }
    Routing r;
    r.start.push_back(0);
    for (int e = 0; e < n_exp; ++e) {
        if (per[(size_t) e].empty()) continue;
        r.ptr.push_back((unsigned long long) (blobs + slot * (size_t) e));
        for (const int32_t t : per[(size_t) e]) r.tok.push_back(t);
        r.start.push_back((int32_t) r.tok.size());
    }
    return r;
}

struct Cfg { std::string kern; int gsz; };
struct Call { int g0, ng; int32_t e0, ne; };
struct CallSet {   // the calls of one group size, their device tables
    std::vector<Call> calls;
    std::vector<size_t> so;   // offset of each call's starts
    int32_t* start = nullptr;
    int32_t* ng = nullptr;
    int max_ne = 0;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) { std::printf("usage: hip_expert_i8_bench <model.gguf> [T] [layer ...]\n"); return 77; }
    const int64_t T = argc > 2 ? std::atoll(argv[2]) : 8192;
    std::vector<int> layers;
    for (int i = 3; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
    const int reps = std::getenv("STRATA_BENCH_REPS") ? std::atoi(std::getenv("STRATA_BENCH_REPS")) : 9;
    std::vector<Cfg> cfgs;
    {
        const char* v = std::getenv("STRATA_BENCH_CFGS");
        std::string str = v && v[0] ? v : "auto@16,i8l@16";
        size_t p = 0;
        while (p < str.size()) {
            size_t q = str.find(',', p);
            if (q == std::string::npos) q = str.size();
            const std::string it = str.substr(p, q - p);
            const size_t at = it.find('@');
            if (!it.empty()) cfgs.push_back({it.substr(0, at), at == std::string::npos ? 16 : std::atoi(it.c_str() + at + 1)});
            p = q + 1;
        }
    }
    if (!k::native_dense_i8_device_ok()) { std::printf("not a gfx1030: skipped\n"); return 77; }
    hipDeviceProp_t prop{};
    HCHECK(hipGetDeviceProperties(&prop, 0));
    strata::GgufFile g(argv[1]);
    int K = 8;
    for (const auto& kv : g.metadata())
        if (kv.first.size() > 17 && kv.first.compare(kv.first.size() - 17, 17, "expert_used_count") == 0 && kv.second.is_num()) K = (int) kv.second.num();
    auto tens = [&](int l, const char* what) { return g.find("blk." + std::to_string(l) + "." + what); };
    if (layers.empty()) {
        std::set<std::pair<int, int>> seen;
        for (int l = 0; l < 200; ++l) {
            const auto* gt = tens(l, "ffn_gate_exps.weight");
            const auto* dt = tens(l, "ffn_down_exps.weight");
            if (!gt || !dt) continue;
            if (seen.insert({(int) gt->type, (int) dt->type}).second) layers.push_back(l);
        }
    }
    hipStream_t s;
    HCHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0, e1;
    HCHECK(hipEventCreate(&e0));
    HCHECK(hipEventCreate(&e1));
    std::mt19937 rng(20261209);
    std::printf("device %s, T %lld tokens x %d experts, min / median of %d, configurations timed interleaved\n", prop.gcnArchName, (long long) T, K, reps);
    std::printf("%-5s %-7s %-7s %5s %4s %-10s %4s |", "layer", "gu", "down", "H", "FF", "route", "grps");
    for (const Cfg& c : cfgs) std::printf(" %9s", (c.kern + "@" + std::to_string(c.gsz)).c_str());
    std::printf(" | medians (same order) | each / first (min)\n");
    for (const int l : layers) {
        const auto* gt = tens(l, "ffn_gate_exps.weight");
        const auto* ut = tens(l, "ffn_up_exps.weight");
        const auto* dt = tens(l, "ffn_down_exps.weight");
        if (!gt || !ut || !dt || gt->type != ut->type || gt->shape.size() != 3) { std::printf("layer %d: no packed gate/up/down experts\n", l); continue; }
        const int64_t H = (int64_t) gt->shape[0], FF = (int64_t) gt->shape[1];
        const int n_exp = (int) gt->shape[2];
        const k::NativeExpertLayout L = k::native_expert_layout((int) gt->type, (int) dt->type, H, FF);
        if (!k::native_expert_i8_supported(L)) { std::printf("layer %d %s/%s: not covered by the int8 kernels in this build\n", l, gt->type_name(), dt->type_name()); continue; }
        const size_t gu_e = (size_t) FF * L.gu_row, d_e = (size_t) H * L.d_row;
        if (2 * gu_e + d_e != L.bytes || L.up_off != gu_e || L.down_off != 2 * gu_e) { std::printf("layer %d: blob layout mismatch\n", l); continue; }
        const size_t slot = (L.bytes + 255) & ~(size_t) 255;
        uint8_t* blobs = dalloc<uint8_t>(slot * (size_t) n_exp);
        {
            std::vector<uint8_t> blob(L.bytes);
            for (int e = 0; e < n_exp; ++e) {
                std::memcpy(blob.data(), g.tensor_data(*gt) + gu_e * (size_t) e, gu_e);
                std::memcpy(blob.data() + gu_e, g.tensor_data(*ut) + gu_e * (size_t) e, gu_e);
                std::memcpy(blob.data() + 2 * gu_e, g.tensor_data(*dt) + d_e * (size_t) e, d_e);
                HCHECK(hipMemcpy(blobs + slot * (size_t) e, blob.data(), L.bytes, hipMemcpyHostToDevice));
            }
        }
        const int64_t ne = T * K;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * (size_t) H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        HCHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        uint8_t* xq = dalloc<uint8_t>((size_t) T * (size_t) (H / 32) * 36);
        k::native_expert_i8_quantize(dx, T, H, xq, s);
        const size_t scr_bytes = std::max(k::native_expert_i8_scratch_bytes(ne, n_exp, FF), k::native_expert_scratch_bytes(ne, FF));
        uint8_t* scr = dalloc<uint8_t>(scr_bytes);
        float* out = dalloc<float>((size_t) ne * (size_t) H);
        unsigned long long* ptr = dalloc<unsigned long long>((size_t) n_exp);
        int32_t* dst = dalloc<int32_t>((size_t) ne);
        int32_t* tok = dalloc<int32_t>((size_t) ne);
        {
            std::vector<int32_t> id((size_t) ne);
            std::iota(id.begin(), id.end(), 0);
            HCHECK(hipMemcpy(dst, id.data(), id.size() * 4, hipMemcpyHostToDevice));
        }
        for (const bool skew : {false, true}) {
            std::vector<double> w((size_t) n_exp, 1.0);
            if (skew) {
                std::vector<int> order((size_t) n_exp);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);
                for (int i = 0; i < n_exp; ++i) w[(size_t) order[(size_t) i]] = 1.0 / (i + 1);
            }
            const Routing r = route(T, K, n_exp, w, blobs, slot, rng);
            const int ng = (int) r.ptr.size();
            int mx = 0;
            for (int i = 0; i < ng; ++i) mx = std::max(mx, r.start[(size_t) i + 1] - r.start[(size_t) i]);
            HCHECK(hipMemcpy(ptr, r.ptr.data(), r.ptr.size() * 8, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(tok, r.tok.data(), r.tok.size() * 4, hipMemcpyHostToDevice));
            std::map<int, CallSet> sets;
            for (const Cfg& c : cfgs) {
                if (sets.count(c.gsz)) continue;
                CallSet cs;
                const int step = c.gsz > 0 ? c.gsz : ng;
                for (int g0 = 0; g0 < ng; g0 += step) {
                    const int n = std::min(step, ng - g0);
                    const int32_t a = r.start[(size_t) g0], b = r.start[(size_t) (g0 + n)];
                    cs.calls.push_back({g0, n, a, b - a});
                    cs.max_ne = std::max(cs.max_ne, (int) (b - a));
                }
                std::vector<int32_t> st, ngs;
                for (const Call& cl : cs.calls) {
                    cs.so.push_back(st.size());
                    for (int i = 0; i <= cl.ng; ++i) st.push_back(r.start[(size_t) (cl.g0 + i)] - cl.e0);
                    ngs.push_back(cl.ng);
                }
                cs.start = dalloc<int32_t>(st.size());
                cs.ng = dalloc<int32_t>(ngs.size());
                HCHECK(hipMemcpy(cs.start, st.data(), st.size() * 4, hipMemcpyHostToDevice));
                HCHECK(hipMemcpy(cs.ng, ngs.data(), ngs.size() * 4, hipMemcpyHostToDevice));
                sets[c.gsz] = cs;
            }
            auto setup = [&](const Cfg& c) {
                if (c.kern.size() > 2 && c.kern.compare(0, 2, "tm") == 0) setenv("STRATA_I8_TM", c.kern.c_str() + 2, 1); else unsetenv("STRATA_I8_TM");
                k::native_expert_i8e_set_mode(c.kern == "i8e" ? 1 : 0);
                k::native_expert_i8l_set_mode(c.kern == "i8l" ? 1 : 0);
            };
            auto run = [&](const Cfg& c) {
                const CallSet& cs = sets[c.gsz];
                for (size_t ci = 0; ci < cs.calls.size(); ++ci) {
                    const Call& cl = cs.calls[ci];
                    if (c.kern == "grp")
                        k::native_expert_grouped(L, ptr + cl.g0, cs.start + cs.so[ci], cs.ng + ci, dst, tok + cl.e0, cl.ng, cl.ne, xq, scr, out, s);
                    else
                        k::native_expert_i8(L, ptr + cl.g0, cs.start + cs.so[ci], cs.ng + ci, dst, tok + cl.e0, cl.ng, cl.ne, xq, scr, out, s);
                }
            };
            std::vector<std::vector<double>> tt(cfgs.size());
            {   // warm the card for ~0.3 s
                setup(cfgs[0]);
                HCHECK(hipEventRecord(e0, s));
                for (int i = 0; i < 100000; ++i) {
                    run(cfgs[0]);
                    HCHECK(hipEventRecord(e1, s));
                    HCHECK(hipEventSynchronize(e1));
                    float ms = 0;
                    HCHECK(hipEventElapsedTime(&ms, e0, e1));
                    if (ms > 300) break;
                }
            }
            for (int rep = 0; rep < reps; ++rep)
                for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                    setup(cfgs[ci]);
                    run(cfgs[ci]);
                    HCHECK(hipEventRecord(e0, s));
                    run(cfgs[ci]);
                    HCHECK(hipEventRecord(e1, s));
                    HCHECK(hipEventSynchronize(e1));
                    float ms = 0;
                    HCHECK(hipEventElapsedTime(&ms, e0, e1));
                    tt[ci].push_back(ms * 1e3);
                }
            k::native_expert_i8e_set_mode(-1);
            k::native_expert_i8l_set_mode(-1);
            unsetenv("STRATA_I8_TM");
            for (auto& kv : sets) { hipFree(kv.second.start); hipFree(kv.second.ng); }
            auto mn = [](std::vector<double> v) { return *std::min_element(v.begin(), v.end()); };
            auto md = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            char rt[24];
            std::snprintf(rt, sizeof rt, "%s%d", skew ? "zipf" : "uni", mx);
            std::printf("%-5d %-7s %-7s %5lld %4lld %-10s %4d |", l, gt->type_name(), dt->type_name(), (long long) H, (long long) FF, rt, ng);
            for (const auto& v : tt) std::printf(" %9.1f", mn(v));
            std::printf(" | med");
            for (const auto& v : tt) std::printf(" %9.1f", md(v));
            std::printf(" |");
            for (const auto& v : tt) std::printf(" %.3f", mn(v) / mn(tt[0]));
            std::printf("\n");
        }
        hipFree(blobs); hipFree(dx); hipFree(xq); hipFree(scr); hipFree(out); hipFree(ptr); hipFree(dst); hipFree(tok);
    }
    HCHECK(hipStreamDestroy(s));
    return 0;
}
