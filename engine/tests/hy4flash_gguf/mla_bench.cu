// mla_bench.cu - black-box timing and accuracy of the public mla_attention(...) interface (attention.hpp), built against whichever tree provides it.
//   hy4_flash_mla_bench [time|acc|all]
// time: ms per call (CUDA graph of several calls, like the engine), Hy4 shapes: kv_lora 512, n_rot 64, v_head 128, n_head 64 / 128, KV F16 / Q8_0, dense / sparse;
//       decode at ctx 4K..128K, verify N = 4 / 8 / 16, prefill chunks N = 256 / 1024 at ctx 4K / 32K, per-query windows.
// acc : relative L2 / max abs error of the attention output against a float64 reference (includes the 8-bit activation rounding of the grouped wv_b
//       product, which both trees share: that is the accuracy floor of this interface).
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::hy4_flash;

namespace {
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }

struct Dev {
    void* p = nullptr;
    std::size_t n = 0;
    explicit Dev(std::size_t bytes) : n(bytes) { ck(cudaMalloc(&p, bytes ? bytes : 1)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    template <class T> T* as() { return static_cast<T*>(p); }
    void put(const void* src, std::size_t bytes) { ck(cudaMemcpy(p, src, bytes, cudaMemcpyHostToDevice)); }
};

constexpr int kR = 512, kRot = 64, kV = 128;

struct Weights {
    std::vector<uint8_t> w;  // Q8_0 wv_b, [heads][kV rows][kR]
    int heads;
};

Weights make_wv(int heads, unsigned seed) {
    Weights W;
    W.heads = heads;
    W.w.resize(strata::kernels::native_mmvq_weight_bytes(8, kR, kV) * heads);
    std::mt19937 rng(seed);
    for (auto& b : W.w) b = uint8_t(rng());
    for (std::size_t p = 0; p < W.w.size(); p += 34) {
        const uint16_t d = uint16_t(0x1800 | (rng() & 1023));
        std::memcpy(W.w.data() + p, &d, 2);
    }
    return W;
}

struct Cache {
    int stride = 0, format = kKvF16;
    std::vector<uint8_t> lat;       // rows in `format`
    std::vector<__half> pe;         // [stride][kRot]
    std::vector<float> lat_f;       // decoded latent [stride][kR] (for the reference)
    std::vector<float> pe_f;
};

Cache make_cache(int stride, int format, unsigned seed, float sd) {
    Cache c;
    c.stride = stride;
    c.format = format;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const std::size_t rb = kv_cache_lat_row_bytes(kR, format);
    c.lat.assign(std::size_t(stride) * rb, 0);
    c.pe.resize(std::size_t(stride) * kRot);
    c.lat_f.resize(std::size_t(stride) * kR);
    c.pe_f.resize(std::size_t(stride) * kRot);
    for (int j = 0; j < stride; ++j) {
        uint8_t* row = c.lat.data() + std::size_t(j) * rb;
        if (format == kKvQ8) {
            for (int g = 0; g < kR / 32; ++g) {
                float v[32], am = 0;
                for (int i = 0; i < 32; ++i) { v[i] = nd(rng) * sd; am = std::max(am, std::fabs(v[i])); }
                const __half sh = __float2half(am / 127.f);
                const float s = __half2float(sh);
                std::memcpy(row + kR + g * 2, &sh, 2);
                for (int i = 0; i < 32; ++i) {
                    const int q = s > 0 ? int(std::lrintf(v[i] / s)) : 0;
                    reinterpret_cast<int8_t*>(row)[g * 32 + i] = int8_t(q);
                    c.lat_f[std::size_t(j) * kR + g * 32 + i] = float(q) * s;
                }
            }
        } else {
            for (int k = 0; k < kR; ++k) {
                const __half h = __float2half(nd(rng) * sd);
                std::memcpy(row + k * 2, &h, 2);
                c.lat_f[std::size_t(j) * kR + k] = __half2float(h);
            }
        }
        for (int k = 0; k < kRot; ++k) {
            const __half h = __float2half(nd(rng) * sd);
            c.pe[std::size_t(j) * kRot + k] = h;
            c.pe_f[std::size_t(j) * kRot + k] = __half2float(h);
        }
    }
    return c;
}

struct Case {
    std::string name;
    int heads = 64, format = kKvF16, n_tok = 1, ctx = 4096, window = 0, n_sel = 0;
    bool per_query = false;
    int inner = 8, reps = 6;
};

struct Run {
    Case c;
    Cache* cache = nullptr;
    Weights* wv = nullptr;
    std::vector<float> q, qpe, sinks;
    std::vector<int32_t> qpos, kvpos, counts, head_of, sel;
};

// one configured call (device buffers owned here)
struct Setup {
    Run r;
    Dev keys, pe, wv, qa, qp, sk, qpos, kvpos, counts, head_of, sel, out, scratch;
    MlaPerQuery pq;
    float scale = 0;
    Setup(Run&& run)
        : r(std::move(run)),
          keys(r.cache->lat.size()), pe(r.cache->pe.size() * 2), wv(r.wv->w.size()), qa(r.q.size() * 4), qp(r.qpe.size() * 4), sk(r.sinks.size() * 4),
          qpos(r.qpos.size() * 4), kvpos(r.kvpos.size() * 4), counts(r.counts.size() * 4), head_of(r.head_of.size() * 4), sel(std::max<std::size_t>(r.sel.size() * 4, 4)),
          out(std::size_t(kV) * r.c.heads * r.c.n_tok * 4),
          scratch(mla_attention_scratch_bytes(kR, kV, r.c.heads, r.c.n_tok, r.cache->stride, r.c.n_sel, r.c.per_query)) {
        keys.put(r.cache->lat.data(), r.cache->lat.size());
        pe.put(r.cache->pe.data(), r.cache->pe.size() * 2);
        wv.put(r.wv->w.data(), r.wv->w.size());
        qa.put(r.q.data(), r.q.size() * 4);
        qp.put(r.qpe.data(), r.qpe.size() * 4);
        sk.put(r.sinks.data(), r.sinks.size() * 4);
        qpos.put(r.qpos.data(), r.qpos.size() * 4);
        kvpos.put(r.kvpos.data(), r.kvpos.size() * 4);
        counts.put(r.counts.data(), r.counts.size() * 4);
        head_of.put(r.head_of.data(), r.head_of.size() * 4);
        if (!r.sel.empty()) sel.put(r.sel.data(), r.sel.size() * 4);
        pq = MlaPerQuery{counts.as<int32_t>(), head_of.as<int32_t>()};
        scale = 1.f / std::sqrt(float(kR + kRot));
    }
    void call(cudaStream_t s) {
        const Case& c = r.c;
        mla_attention(qa.as<float>(), qp.as<float>(), keys.p, pe.p, c.format, sk.as<float>(), wv.p, 8, kR, kRot, kV, c.heads, c.n_tok,
                      c.per_query ? *std::max_element(r.counts.begin(), r.counts.end()) : r.counts.back(), qpos.as<int32_t>(), kvpos.as<int32_t>(), c.window, scale,
                      out.as<float>(), scratch.p, s, r.cache->stride, nullptr, c.n_sel ? sel.as<int32_t>() : nullptr, c.n_sel, c.n_sel, c.per_query ? &pq : nullptr);
    }
};

Run make_run(const Case& c, Cache* cache, Weights* wv, float qsd) {
    Run r;
    r.c = c;
    r.cache = cache;
    r.wv = wv;
    std::mt19937 rng(777u + c.n_tok + c.ctx);
    std::normal_distribution<float> nd(0.f, 1.f);
    r.q.resize(std::size_t(kR) * c.heads * c.n_tok);
    r.qpe.resize(std::size_t(kRot) * c.heads * c.n_tok);
    for (auto& v : r.q) v = nd(rng) * qsd;
    for (auto& v : r.qpe) v = nd(rng) * qsd;
    r.sinks.resize(c.heads);
    for (auto& v : r.sinks) v = nd(rng);
    r.qpos.resize(c.n_tok);
    r.counts.resize(c.n_tok);
    for (int t = 0; t < c.n_tok; ++t) { r.qpos[t] = c.ctx - c.n_tok + t; r.counts[t] = r.qpos[t] + 1; }
    r.kvpos.resize(cache->stride);
    for (int j = 0; j < cache->stride; ++j) r.kvpos[j] = j;
    r.head_of.resize(std::size_t(c.heads) * c.n_tok);
    for (std::size_t g = 0; g < r.head_of.size(); ++g) r.head_of[g] = int(g / c.n_tok);
    if (c.n_sel) {
        r.sel.resize(std::size_t(c.n_sel) * c.n_tok);
        for (int t = 0; t < c.n_tok; ++t)
            for (int j = 0; j < c.n_sel; ++j) r.sel[std::size_t(t) * c.n_sel + j] = j % 9 == 0 ? -1 : int(std::int64_t(j) * r.counts[t] / c.n_sel);
    }
    return r;
}

double time_call(Setup& s, cudaStream_t st) {
    const Case& c = s.r.c;
    s.call(st);
    ck(cudaStreamSynchronize(st));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < c.inner; ++i) s.call(st);
    ck(cudaStreamEndCapture(st, &g));
    ck(cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    ck(cudaGraphDestroy(g));
    ck(cudaGraphLaunch(ex, st));
    ck(cudaStreamSynchronize(st));
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, st);
    for (int i = 0; i < c.reps; ++i) ck(cudaGraphLaunch(ex, st));
    cudaEventRecord(b, st);
    ck(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ex);
    return double(ms) / (double(c.reps) * c.inner);
}

// float64 reference of the whole call: scores, softmax with the sink, latent, wv_b product (plain math, no activation rounding)
void reference(const Run& r, std::vector<double>& out) {
    const Case& c = r.c;
    const Cache& K = *r.cache;
    out.assign(std::size_t(kV) * c.heads * c.n_tok, 0.0);
    const double scale = 1.0 / std::sqrt(double(kR + kRot));
    const std::size_t wrow = std::size_t(kR / 32) * 34, whead = wrow * kV;
    std::vector<double> sc, lat(kR);
    for (int t = 0; t < c.n_tok; ++t) {
        std::vector<int> slots;
        const int cnt = c.n_sel ? c.n_sel : r.counts[t];
        for (int i = 0; i < cnt; ++i) {
            const int slot = c.n_sel ? r.sel[std::size_t(t) * c.n_sel + i] : i;
            if (slot < 0 || slot >= r.counts[t]) continue;
            if (r.kvpos[slot] > r.qpos[t]) continue;
            if (c.window > 0 && r.qpos[t] - r.kvpos[slot] >= c.window) continue;
            slots.push_back(slot);
        }
        for (int h = 0; h < c.heads; ++h) {
            const float* qa = &r.q[(std::size_t(h) * c.n_tok + t) * kR];
            const float* qp = &r.qpe[(std::size_t(t) * c.heads + h) * kRot];
            sc.assign(slots.size(), 0.0);
            double mx = r.sinks[h];
            for (std::size_t i = 0; i < slots.size(); ++i) {
                double a = 0;
                for (int k = 0; k < kR; ++k) a += double(qa[k]) * K.lat_f[std::size_t(slots[i]) * kR + k];
                for (int k = 0; k < kRot; ++k) a += double(qp[k]) * K.pe_f[std::size_t(slots[i]) * kRot + k];
                sc[i] = a * scale;
                mx = std::max(mx, sc[i]);
            }
            double den = std::exp(double(r.sinks[h]) - mx);
            for (auto& s : sc) { s = std::exp(s - mx); den += s; }
            std::fill(lat.begin(), lat.end(), 0.0);
            for (std::size_t i = 0; i < slots.size(); ++i)
                for (int k = 0; k < kR; ++k) lat[k] += sc[i] / den * K.lat_f[std::size_t(slots[i]) * kR + k];
            for (int v = 0; v < kV; ++v) {
                double a = 0;
                const uint8_t* row = r.wv->w.data() + h * whead + v * wrow;
                for (int g = 0; g < kR / 32; ++g) {
                    uint16_t d16;
                    std::memcpy(&d16, row + g * 34, 2);
                    __half dh;
                    std::memcpy(&dh, &d16, 2);
                    const double d = __half2float(dh);
                    for (int i = 0; i < 32; ++i) a += d * double(reinterpret_cast<const int8_t*>(row + g * 34 + 2)[i]) * lat[g * 32 + i];
                }
                out[(std::size_t(t) * c.heads + h) * kV + v] = a;
            }
        }
    }
}

const char* fmt_name(int f) { return f == kKvQ8 ? "Q8_0" : "F16"; }

void accuracy(cudaStream_t st) {
    std::puts("# accuracy vs float64 reference (rel L2 of the output / max abs; the 8-bit activation rounding of the wv_b product is the floor)");
    for (int fmt : {kKvF16, kKvQ8}) {
        Cache cache = make_cache(4400, fmt, 5, 1.0f);
        Weights wv = make_wv(64, 12);
        struct A { const char* name; int n_tok, ctx, window, n_sel; bool pq; };
        for (A a : {A{"decode ctx 4096", 1, 4096, 0, 0, false}, A{"decode ctx 4096 window 512", 1, 4096, 512, 0, false}, A{"decode sparse 1024", 1, 4096, 0, 1024, false},
                    A{"verify N=8 ctx 4096", 8, 4096, 0, 0, false}, A{"per-query N=6 ctx 4096", 6, 4096, 0, 0, true}}) {
            Case c;
            c.heads = 64; c.format = fmt; c.n_tok = a.n_tok; c.ctx = a.ctx; c.window = a.window; c.n_sel = a.n_sel; c.per_query = a.pq;
            Run r = make_run(c, &cache, &wv, 2.4f);
            std::vector<double> ref;
            reference(r, ref);
            Setup s(std::move(r));
            s.call(st);
            ck(cudaStreamSynchronize(st));
            std::vector<float> o(ref.size());
            ck(cudaMemcpy(o.data(), s.out.p, o.size() * 4, cudaMemcpyDeviceToHost));
            double e2 = 0, n2 = 0, mxd = 0;
            for (std::size_t i = 0; i < o.size(); ++i) {
                const double d = double(o[i]) - ref[i];
                e2 += d * d; n2 += ref[i] * ref[i]; mxd = std::max(mxd, std::fabs(d));
            }
            std::printf("ACC %-5s %-30s rel %.3e  maxabs %.3e\n", fmt_name(fmt), a.name, std::sqrt(e2 / n2), mxd);
            // dump a checksum of the raw output so two trees can be compared bit for bit / by difference
            std::FILE* f = std::fopen((std::string("mla_bench_out_") + fmt_name(fmt) + "_" + std::to_string(a.n_tok) + "_" + std::to_string(a.n_sel) + "_" + std::to_string(a.window) + ".bin").c_str(), "wb");
            if (f) { std::fwrite(o.data(), 4, o.size(), f); std::fclose(f); }
        }
    }
}

void timing(cudaStream_t st) {
    std::puts("# ms per mla_attention call (graph of several calls). columns: heads format select shape");
    for (int heads : {64, 128}) {
        for (int fmt : {kKvF16, kKvQ8}) {
            Weights wv = make_wv(heads, 12);
            const int max_ctx = 131072 + 64;
            Cache cache = make_cache(max_ctx, fmt, 5, 1.0f);
            std::vector<Case> cases;
            auto add = [&](const char* name, int n_tok, int ctx, int n_sel, bool pq, int window, int inner, int reps) {
                Case c;
                c.name = name; c.heads = heads; c.format = fmt; c.n_tok = n_tok; c.ctx = ctx; c.n_sel = n_sel; c.per_query = pq; c.window = window; c.inner = inner; c.reps = reps;
                cases.push_back(c);
            };
            for (int sel : {0, 1024}) {
                for (int ctx : {4096, 16384, 65536, 131072}) {
                    if (sel && ctx < 16384) continue;
                    add("decode", 1, ctx, sel, false, 0, ctx >= 65536 ? 4 : 10, ctx >= 65536 ? 3 : 6);
                }
                for (int n : {4, 8, 16}) add("verify", n, 16384, sel, false, 0, 4, 4);
                for (int ctx : {4096, 32768}) for (int n : {256, 1024}) add("prefill", n, ctx, sel, false, 0, 1, ctx >= 32768 && n >= 1024 ? 1 : 2);
            }
            add("perquery", 8, 16384, 0, true, 0, 4, 4);
            add("perquery", 8, 16384, 1024, true, 0, 4, 4);
            add("decode+window512", 1, 16384, 0, false, 512, 10, 6);
            for (const Case& c : cases) {
                const std::size_t sb = mla_attention_scratch_bytes(kR, kV, c.heads, c.n_tok, cache.stride, c.n_sel, c.per_query);
                if (sb > (std::size_t(5) << 30)) { std::printf("TIME %3d %-5s %-6s %-18s N=%-4d ctx=%-6d  skipped (scratch %.1f GB)\n", c.heads, fmt_name(c.format), c.n_sel ? "sparse" : "dense", c.name.c_str(), c.n_tok, c.ctx, sb / 1e9); continue; }
                try {
                    Run r = make_run(c, &cache, &wv, 1.0f);
                    Setup s(std::move(r));
                    const double ms = time_call(s, st);
                    std::printf("TIME %3d %-5s %-6s %-18s N=%-4d ctx=%-6d  %10.4f ms\n", c.heads, fmt_name(c.format), c.n_sel ? "sparse" : "dense", c.name.c_str(), c.n_tok, c.ctx, ms);
                } catch (const std::exception& e) {
                    std::printf("TIME %3d %-5s %-6s %-18s N=%-4d ctx=%-6d  FAILED %s\n", c.heads, fmt_name(c.format), c.n_sel ? "sparse" : "dense", c.name.c_str(), c.n_tok, c.ctx, e.what());
                    cudaGetLastError();
                }
                std::fflush(stdout);
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        cudaDeviceProp prop;
        ck(cudaGetDeviceProperties(&prop, 0));
        std::printf("# device %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
        strata::kernels::pdl_scope() = strata::kernels::pdl_supported();
        cudaStream_t st;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (mode == "acc" || mode == "all") accuracy(st);
        if (mode == "time" || mode == "all") timing(st);
        ck(cudaStreamDestroy(st));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}
