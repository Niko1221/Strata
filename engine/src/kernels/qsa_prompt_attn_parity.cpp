// src/kernels/qsa_prompt_attn_parity.cpp - perf-review D-1: the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model).
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//   2. the new and old outputs agree to a relative 1e-4 of the output scale;
// then times both over a prompt chunk (the old one in batches of 32, as prefill.cpp calls it).
// HIP builds (S6): the same checks for the RDNA4 matrix-core kernel (STRATA_HIP_WMMA), skipped (77) off gfx12.
// The window (B3): winmode 1..3 attach the exact fp16 side pool (`--kv q4u32` + STRATA_KV_WINDOW) with sink rows and a
// recent ring, tags naming the ring's cells (qsa_win_slot). The reference kernel is the decode kernel, which reads the
// window already; the FP64 reference applies the same rule. A refusal of the prompt path is a FAIL, never a PASS.
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { __half h; *reinterpret_cast<uint16_t*>(&h) = b; return __half2float(h); }
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
const char* fmt_name(int fmt) { return fmt == 3 ? "q4u32" : fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16"; }

int run(int fmt, int64_t ctx, int64_t nq, int reps, int winmode = 0) {   // fmt 1 int8, 0 fp16, 2 q4_0, 3 q4u32
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (fmt == 2 || fmt == 3) {   // mode 4 (Q4_0 KV) runs on sm_80 and newer only: below that the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        const int eff_major = strata::cc_major_of(major);
        if (eff_major < 8) {
            std::printf("SKIP q4_0 ctx %lld: the tensor-core kernel takes Q4_0 KV on sm_80+ only (this device: sm_%d)\n",
                        (long long) ctx, eff_major);
            return 0;
        }
    }
#endif
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0: 8 blocks of {fp16 d, 16 code bytes} per row (kv_q4.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2 || fmt == 3) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // The window (B3): the exact fp16 side pool, rows [R sinks][S + B recent ring], [(row, kv_head, head_dim)] per
    // tensor, plus the ring's cell tags (`qsa_win_slot`).  winmode 1 gives the ring room for the whole batch, so every
    // query's recent window is in it and every recent cell is a tag hit; winmode 2 keeps just the recent window, so
    // the tags of earlier queries' recent cells name later cells and those read quantized (both sources in one call,
    // as the engine sees mid-chunk); winmode 3 is win_all=1 (the tag alone decides; the horizon is skipped).
    const int64_t wR = winmode ? 8 : 0, wS = winmode ? std::min<int64_t>(128, ctx) : 0;
    const int64_t wB = winmode == 1 ? std::min<int64_t>(nq, ctx - wS) : 0;
    const int64_t wring = wS + wB, wrows = wR + wring;   // win_s + win_b == wring, as qsa_win_slot assumes
    std::vector<uint16_t> kwin((size_t) (wrows * NKV * HD)), vwin((size_t) (wrows * NKV * HD));
    std::vector<int32_t> wtag((size_t) wring, -1);
    if (winmode) {
        // values deliberately unrelated to the quantized pools' codes (a kernel that ignores the window cannot pass)
        for (auto& x : kwin) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vwin) x = f2h(nd(rng));
        // the ring holds the last `wring` cells: distinct modulo the ring, so each tag names its own cell
        for (int64_t c = ctx - wring; c < ctx; ++c) wtag[(size_t) (c % wring)] = (int32_t) c;
    }
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (winmode) steps[i * k::kStepCount + k::kStepNKv] = (int32_t) nkv;   // the window's horizon
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
        if (winmode && wR > 0) {   // the exact sinks in every selection: drop middle cells, keep the recent tail
            for (int64_t j = 0; j < wR; ++j) v.push_back((int32_t) j);
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            if ((int64_t) v.size() > w) v.erase(v.begin() + w / 2, v.begin() + w / 2 + ((int64_t) v.size() - w));
            std::copy(v.begin(), v.end(), sel);
        }
    }
    // QA_SAME=1 (S23 probe): every query reads the same first-w cells - the best case of any K/V sharing between queries
    // (all loads hit the caches); QA_SAME=2: query i reads a window of w cells at i / 4 * 64 (neighbours share ~90%)
    if (const char* sm = std::getenv("QA_SAME")) {
        const int mode = std::atoi(sm);
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth], nkv = ctx - nq + i + 1;
            if (w == nkv) continue;
            if (mode == 3 || mode == 4) {   // 3: w random cells per query (no overlap beyond chance); 4: a 4-query group shares
                // one random set of w - 512 cells (the union of 4 queries = 1x), the last 512 cells recent
                std::mt19937 r3((unsigned) (mode == 3 ? i : i / 4) * 2654435761u + 7);
                std::vector<int32_t> all((size_t) (nkv - 512));
                for (int64_t c = 0; c < nkv - 512; ++c) all[c] = (int32_t) c;
                std::shuffle(all.begin(), all.end(), r3);
                std::vector<int32_t> v(all.begin(), all.begin() + (w - 512));
                for (int64_t c = nkv - 512; c < nkv; ++c) v.push_back((int32_t) c);
                std::sort(v.begin(), v.end());
                std::copy(v.begin(), v.end(), ids.data() + i * cap);
                continue;
            }
            const int64_t base = mode == 1 ? 0 : std::min<int64_t>(i / 4 * 64, nkv - w);
            for (int64_t c = 0; c < w; ++c) ids[i * cap + c] = (int32_t) (base + c);
        }
    }
    // QA_DUMP=<file> QA_LAYER=n (S23 probe): the engine's own selections (STRATA_QSA_DUMP records {layer, pos0, T, cap} +
    // T*cap cells): the last record of that layer, whose T must be nq and pos0 + T ctx
    if (const char* df = std::getenv("QA_DUMP")) {
        const int want = std::getenv("QA_LAYER") ? std::atoi(std::getenv("QA_LAYER")) : 3;
        std::FILE* f = std::fopen(df, "rb");
        if (!f) { std::fprintf(stderr, "QA_DUMP: cannot open\n"); std::exit(2); }
        int32_t h[4];
        long at = -1;
        while (std::fread(h, 4, 4, f) == 4) {
            const long data = std::ftell(f);
            if (h[0] == want && h[2] == nq && h[1] + h[2] == ctx && h[3] == cap) at = data;
            std::fseek(f, (long) h[2] * h[3] * 4, SEEK_CUR);
        }
        if (at < 0) { std::fprintf(stderr, "QA_DUMP: no record for layer %d, T %lld, ctx %lld\n", want, (long long) nq, (long long) ctx); std::exit(2); }
        std::fseek(f, at, SEEK_SET);
        if (std::fread(ids.data(), 4, ids.size(), f) != ids.size()) std::exit(2);
        std::fclose(f);
        for (int grp : {2, 4, 8, 16}) {   // the union of `grp` neighbouring queries' cells against grp x the width
            double su = 0, sw = 0;
            for (int64_t i0 = 0; i0 + grp <= nq; i0 += grp * 16) {
                std::vector<int32_t> u;
                for (int g2 = 0; g2 < grp; ++g2) {
                    const int64_t w = steps[(i0 + g2) * k::kStepCount + k::kStepWidth];
                    u.insert(u.end(), ids.begin() + (i0 + g2) * cap, ids.begin() + (i0 + g2) * cap + w);
                    sw += (double) w;
                }
                std::sort(u.begin(), u.end());
                su += (double) (std::unique(u.begin(), u.end()) - u.begin());
            }
            std::printf("QA_DUMP overlap: %d-query groups read %.2fx the cells of one query (%.1f%% of %d x)\n", grp,
                        su * grp / sw, 100.0 * su / sw, grp);
        }
    }
    k::QsaAttnPools pl;
    if (fmt == 2 || fmt == 3) {
        pl.k_q4 = up(k4); pl.v_q4 = up(v4);
        // fmt 3: the same blocks, but the mode says "uniform grid with a fitted step" (--kv q4u32).  The
        // bytes are the same block_q4_0 the q4_0 arm writes, and the reader is (code - 8) * step in both
        // cases - so this case measures the path, not the data.
        if (fmt == 3) pl.q4_mode = k::Q4Mode::kUniformLs;
    }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    pl.page_table = up(table);
    k::QsaAttnPools ph = pl;   // the host view: the FP64 reference calls qsa_win_slot, which reads the tags on the host
    if (winmode) {   // the exact side pool: a source the prompt path has to read (the decode kernel already does)
        pl.k_win = up(kwin);
        pl.v_win = up(vwin);
        pl.win_tag = up(wtag);
        pl.win_s = (int) wS;
        pl.win_r = (int) wR;
        pl.win_b = (int) wB;
        pl.win_all = winmode == 3 ? 1 : 0;
        ph = pl;
        ph.win_tag = wtag.data();
    }
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    // int8 KV: v2 here, and the opt-in INT8-MMA kernel (STRATA_PROMPT_ATTN_IMMA) checked and timed below beside it
    if (fmt == 1) k::qsa_prompt_attn_set_imma(0);
    bool refused = false;
    auto new_run = [&](const k::QsaAttnPools* pp = nullptr) {   // pp: the same call with other pools (B3 timing A/B)
        const k::QsaAttnPools& use = pp != nullptr ? *pp : pl;
        if (!k::qsa_prompt_attn_batch(d_q, use, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            refused = true;
            return;
        }
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch launch: %s\n", cudaGetErrorString(le));
            std::exit(2);
        }
    };
    float* d_im = nullptr;
    ck(cudaMalloc(&d_im, nq * NH * HD * 4), "malloc");
    auto imma_run = [&]() {
        k::qsa_prompt_attn_set_imma(1);
        const bool ok = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_im, nq, nullptr);
        k::qsa_prompt_attn_set_imma(0);
        if (!ok) { std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools (imma)\n"); std::exit(2); }
    };
    old_run();
    {
        const cudaError_t oe = cudaGetLastError();
        if (oe != cudaSuccess) {
            std::fprintf(stderr, "the old kernel's launch: %s\n", cudaGetErrorString(oe));
            std::exit(2);
        }
    }
    new_run();
    if (!refused && fmt == 1) imma_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size()), im(fmt == 1 ? o.size() : 0);
    if (fmt == 1 && !refused) ck(cudaMemcpy(im.data(), d_im, im.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // A refused case still reports what the *reference* says about this input: with a fresh window setup (tags, rows,
    // strides) an agreement between the decode kernel and FP64 is the check that the harness's window is faithful.
    if (refused) nw = o;
    if (!refused) {   // a hash of the new kernel's output bits (bitwise A/B of two builds / switches)
        uint64_t hh = 1469598103934665603ull;
        for (float x : nw) { uint32_t u; std::memcpy(&u, &x, 4); hh = (hh ^ u) * 1099511628211ull; }
        std::printf("NEWHASH %016llx\n", (unsigned long long) hh);
    }
    if (winmode) {   // how much of the case is actually exact (a window case that reads no exact cell proves nothing)
        long long ex = 0, sink = 0, all = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
            for (int64_t c = 0; c < w; ++c) {
                const long long ws = k::qsa_win_slot(ph, ids[(size_t) (i * cap + c)], steps[i * k::kStepCount + k::kStepNKv]);
                ++all;
                if (ws >= 0) { ++ex; if (ws < wR) ++sink; }
            }
        }
        std::printf("window%d: %lld of %lld cells exact (%.1f %%; %lld sinks, %.1f %% recent), %lld read quantized\n",
                    winmode, ex, all, all ? 100.0 * (double) ex / (double) all : 0.0, sink,
                    all ? 100.0 * (double) (ex - sink) / (double) all : 0.0, all - ex);
    }
    {   // a non-finite output fails every comparison below silently (NaN > x is false): count them first
        long long bad = 0;
        for (float x : nw) bad += !std::isfinite(x);
        for (float x : im) bad += !std::isfinite(x);
        if (bad) { std::printf("FAIL ctx %lld, %lld queries: %lld non-finite outputs\n", (long long) ctx, (long long) nq, bad); return 1; }
    }
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, err_im = 0, ref_scale = 0;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                // the window: an exact fp16 cell, read instead of the quantized one (qsa_win_slot's rule)
                const long long ws = winmode ? k::qsa_win_slot(ph, cell, steps[i * k::kStepCount + k::kStepNKv]) : -1LL;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = ws >= 0 ? h2f(kwin[(size_t) ((ws * NKV + kvh) * HD + d)])
                                      : (fmt == 2 || fmt == 3) ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const long long ws = winmode ? k::qsa_win_slot(ph, cell, steps[i * k::kStepCount + k::kStepNKv]) : -1LL;
                    const double vv = ws >= 0 ? h2f(vwin[(size_t) ((ws * NKV + kvh) * HD + d)])
                                      : (fmt == 2 || fmt == 3) ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
                if (fmt == 1) err_im = std::max(err_im, std::fabs(im[at] - r));
            }
        }
    }
    if (refused) {   // RED, never a silent PASS through the decode kernel (the B6 trap)
        std::printf("FAIL %s%s ctx %lld, %lld queries: the prompt path refused the pools (no matrix-core route); "
                    "the decode kernel, the reference, reads this window at %.3g vs FP64 (output scale %.3g)\n",
                    fmt_name(fmt), winmode ? "+win" : "", (long long) ctx, (long long) nq, err_old, ref_scale);
        return 1;
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    // B3 timing A/B: the same ids, steps and quantized pools, with the window detached (`qsa_win_on` false).  The
    // window's work - the exact K operands, the second p.v pass and their predicates - is the only difference; the
    // detached output is not checked (it reads no exact cell), only its time.  Two rounds, the second counts.
    float ms_won = 0, ms_woff = 0;
    if (winmode && !refused) {
        k::QsaAttnPools pw = pl;
        pw.k_win = nullptr; pw.v_win = nullptr; pw.win_tag = nullptr;
        pw.win_s = pw.win_r = pw.win_b = pw.win_all = 0;
        for (int round = 0; round < 2; ++round) {
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_won, e0, e1);
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run(&pw);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_woff, e0, e1);
        }
    }
    bool ok_im = true;
    if (fmt == 1) {   // the INT8-MMA kernel: the same bounds as v2's, against FP64 and against v2
        double d_iv = 0;
        for (size_t i = 0; i < o.size(); ++i) d_iv = std::max(d_iv, (double) std::fabs(im[i] - nw[i]));
        float ms_im = 0, ms_v2 = 0;
        for (int round = 0; round < 2; ++round) {   // alternating, v2 then imma, twice; the second round counts
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) new_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_v2, e0, e1);
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) imma_run();
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time");
            cudaEventElapsedTime(&ms_im, e0, e1);
        }
        ok_im = err_im <= std::max(4.0 * err_old, 1e-6 * ref_scale) && d_iv <= 1e-4 * scale;
        std::printf("%s int8 IMMA ctx %lld, %lld queries: vs FP64 %.3g (v2 %.3g, FP32 %.3g); IMMA vs v2 %.3g (%.2g of scale); "
                    "v2 %.3f -> IMMA %.3f ms per chunk (%.2fx)\n", ok_im ? "PASS" : "FAIL", (long long) ctx, (long long) nq,
                    err_im, err_new, err_old, d_iv, d_iv / scale, ms_v2 / reps, ms_im / reps, ms_v2 / ms_im);
    }
    k::qsa_prompt_attn_set_imma(-1);
    cudaFree(d_im);
    bool ok_gate = true;
    if (fmt == 0) {
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        std::normal_distribution<float> gd(0.f, 2.f);
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
                float g = gd(rng);
                if (i == 0 && d == 0) g = -100.0f;
                else if (i == 0 && d == 1) g = 100.0f;
                else if (i == 0 && d == 2) g = 0.0f;
                qf[(size_t) (i * 2 * HD + HD + d)] = g;
            }
        }
        const float* d_qf = up(qf);
        const int64_t ld_pad = NH * HD + 64;
        uint16_t* d_o16 = nullptr;
        ck(cudaMalloc(&d_o16, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "malloc o16");
        ck(cudaMemset(d_o16, 0x5a, (size_t) (nq * ld_pad) * sizeof(uint16_t)), "memset o16");
        const bool took = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, ld_pad, nq, nullptr);
        if (took) {
            ck(cudaDeviceSynchronize(), "gated sync");
            std::vector<uint16_t> o16((size_t) (nq * ld_pad));
            ck(cudaMemcpy(o16.data(), d_o16, o16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "down o16");
            int max_ulp = 0;
            int64_t diff_bits = 0;
            double max_abs = 0.0;
            for (int64_t t = 0; t < nq; ++t) {
                for (int64_t h = 0; h < NH; ++h) {
                    for (int64_t d = 0; d < HD; ++d) {
                        const float a = nw[(size_t) ((t * NH + h) * HD + d)];
                        const float g = qf[(size_t) ((t * NH + h) * 2 * HD + HD + d)];
                        const float ref_f = a * (1.0f / (1.0f + std::exp(-g)));
                        const uint16_t ref_u = f2h(ref_f);
                        const uint16_t got_u = o16[(size_t) (t * ld_pad + h * HD + d)];
                        if (got_u != ref_u) {
                            ++diff_bits;
                            const float gf = h2f(got_u);
                            max_abs = std::max(max_abs, (double) std::fabs(gf - h2f(ref_u)));
                            const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                            const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                            max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
                        }
                    }
                }
            }
            float ms_gated = 0.0f;
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r)
                k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, NH * HD, nq, nullptr);
            cudaEventRecord(e1);
            ck(cudaEventSynchronize(e1), "time gated");
            cudaEventElapsedTime(&ms_gated, e0, e1);
            ok_gate = max_ulp <= 1;
            std::printf("%s fp16 gated ctx %lld, %lld queries (ld=%lld): max_h16_ulp=%d diff_bits=%lld/%lld max_abs=%.3g; "
                        "gated %.3f ms (ungated %.3f ms, old %.3f ms, %.2fx vs old)\n",
                        ok_gate ? "PASS" : "FAIL", (long long) ctx, (long long) nq, (long long) ld_pad, max_ulp,
                        (long long) diff_bits, (long long) (nq * NH * HD), max_abs, ms_gated / reps, ms_new / reps,
                        ms_old / reps, ms_old / ms_gated);
        }
        cudaFree(d_o16);
        cudaFree((void*) d_qf);
    }
    const bool ok1 = err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale) && ok_im && ok_gate;
    const bool ok2 = diff <= 1e-4 * scale;
    uint64_t sum = 1469598103934665603ull;   // the new kernel's output bits: two builds of it compare by this
    for (float f : nw) {
        uint32_t b;
        std::memcpy(&b, &f, 4);
        sum = (sum ^ b) * 1099511628211ull;
    }
    std::printf("%s %s%s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); %.3f -> %.3f ms per chunk (%.2fx); new output checksum %016llx\n",
                ok1 && ok2 ? "PASS" : "FAIL", fmt_name(fmt), winmode ? "+win" : "", (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, ms_old / reps, ms_new / reps, ms_old / ms_new, (unsigned long long) sum);
    if (winmode && !refused)   // B3: what the window itself costs, on this call's own selections
        std::printf("window%d timing: %.3f ms per chunk with the window, %.3f without (%.3fx, +%.1f %%)\n", winmode,
                    ms_won / reps, ms_woff / reps, ms_won / ms_woff, 100.0 * (ms_won / ms_woff - 1.0));
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return ok1 && ok2 ? 0 : 1;
}

#if !defined(__HIP_PLATFORM_AMD__)
int run_fp16_edges() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx = 128, nq = 257, cap = 64;   // >= V3_MIN_Q (256) and non-multiple of V3_WARPS (4)
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> kh((size_t) (rows * HD)), vh((size_t) (rows * HD));
    for (auto& x : kh) x = f2h(nd(rng) * 0.25f);
    for (auto& x : vh) x = f2h(nd(rng) * 0.25f);
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) (pages - 1 - i);
    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (size_t i = 0; i < q.size(); ++i) q[i] = nd(rng);
    // Query 2: all-zero q
    for (int64_t i = 0; i < NH * HD; ++i) q[(size_t) (2 * NH * HD + i)] = 0.0f;
    for (int64_t i = 0; i < nq * NH; ++i) {
        for (int64_t d = 0; d < HD; ++d) {
            qf[(size_t) (i * 2 * HD + d)] = q[(size_t) (i * HD + d)];
            qf[(size_t) (i * 2 * HD + HD + d)] = nd(rng) * 3.0f;
        }
    }
    const int widths[7] = {0, 1, 15, 16, 17, 31, 33};
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < nq; ++i) {
        const int w = widths[i % 7];
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = w;
        for (int c = 0; c < w; ++c) ids[(size_t) (i * cap + c)] = (c * 3) % (int) ctx;
    }
    k::QsaAttnPools pl;
    pl.k_pool = up(kh); pl.v_pool = up(vh); pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const float* d_qf = up(qf);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    uint16_t* d_o16 = nullptr;
    ck(cudaMalloc(&d_old, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_new, q.size() * 4), "malloc");
    ck(cudaMalloc(&d_o16, q.size() * 2), "malloc");
    ck(cudaMalloc(&scratch, nq * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    k::qsa_decode_attn_batch(d_q, pl, d_ids, d_steps, cap, s, scratch, d_old, nq, nullptr);
    const bool ok_u = k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr);
    const bool ok_g = k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_o16, NH * HD, nq, nullptr);
    ck(cudaDeviceSynchronize(), "edges sync");
    std::vector<float> o(q.size()), nw(q.size());
    std::vector<uint16_t> o16(q.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(o16.data(), d_o16, o16.size() * 2, cudaMemcpyDeviceToHost), "down");
    double diff = 0.0, scale = 0.0;
    int max_ulp = 0;
    bool finite_ok = true;
    for (size_t i = 0; i < o.size(); ++i) {
        if (!std::isfinite(nw[i])) finite_ok = false;
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    if (ok_g) {
        for (int64_t i = 0; i < nq * NH; ++i) {
            for (int64_t d = 0; d < HD; ++d) {
                const size_t idx = (size_t) (i * HD + d);
                const float g = qf[(size_t) (i * 2 * HD + HD + d)];
                const uint16_t ref_u = f2h(nw[idx] * (1.0f / (1.0f + std::exp(-g))));
                const uint16_t got_u = o16[idx];
                const int si_ref = (ref_u & 0x8000u) ? -(int) (ref_u & 0x7fffu) : (int) (ref_u & 0x7fffu);
                const int si_got = (got_u & 0x8000u) ? -(int) (got_u & 0x7fffu) : (int) (got_u & 0x7fffu);
                max_ulp = std::max(max_ulp, std::abs(si_ref - si_got));
            }
        }
    }
    const bool pass = ok_u && finite_ok && diff <= std::max(1e-4 * scale, 1e-6) && (!ok_g || max_ulp <= 1);
    std::printf("%s fp16 edges (w=0,1,15,16,17,31,33; q=0; nq=257): diff=%.3g scale=%.3g gated=%d max_ulp=%d\n",
                pass ? "PASS" : "FAIL", diff, scale, (int) ok_g, max_ulp);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree((void*) d_qf);
    cudaFree(d_old); cudaFree(d_new); cudaFree(d_o16); cudaFree(scratch);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    return pass ? 0 : 1;
}
#endif

}  // namespace

int main(int argc, char** argv) {
#if defined(__HIP_PLATFORM_AMD__)
    // S6: on AMD the kernel under test is the RDNA4 matrix-core one (opt-in in the engine); other cards skip
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return 2;
        if (std::strncmp(prop.gcnArchName, "gfx12", 5) != 0 && std::strncmp(prop.gcnArchName, "gfx11", 5) != 0) {
            std::printf("SKIP: %s is not gfx11 / gfx12 (the matrix-core prompt attention)\n", prop.gcnArchName);
            return 77;
        }
#if defined(_WIN32)
        _putenv_s("STRATA_HIP_WMMA", "1");
        // the same for the 4-bit grid: without it the q4 arm (fmt 3) runs the prefill in the DECODE kernel
        // and still prints PASS - a green line that proves nothing about the matrix-core kernel.
        _putenv_s("STRATA_KV_Q4_PROMPT", "1");
#else
        setenv("STRATA_HIP_WMMA", "1", 1);
        setenv("STRATA_KV_Q4_PROMPT", "1", 1);
#endif
    }
#else
    {
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        const int eff_major = strata::cc_major_of(major);
        if (eff_major < 7) {
            std::printf("SKIP: qsa_prompt_attn requires sm_70+ Tensor Cores (this device: sm_%d)\n", eff_major);
            return 77;
        }
    }
#endif
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    int fails = 0;
    const bool only3 = std::getenv("QA_ONLY3") != nullptr;
    if (!only3) fails += run(1, ctx, nq, reps);
    fails += run(3, ctx, nq, reps);   // the 4-bit uniform grid (q4u32): the same blocks, the uniform step
    if (!only3) {
#if !defined(__HIP_PLATFORM_AMD__)
    fails += run(0, ctx, nq, reps);   // FP16 KV: the RDNA4 kernel takes int8 KV only
    fails += run(0, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run_fp16_edges();
    fails += run(2, ctx, nq, reps);   // Q4_0 KV (mode 4)
    fails += run(2, 1500, std::min<int64_t>(nq, 1500), reps);
#endif
        fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
        fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    }
    // the first query of a prompt attends to one cell: the tail of a chunk with a single live cell
    fails += run(3, 64, 64, reps);
    fails += run(3, 512, 512, reps);
    // B3, the window (the exact fp16 side pool) on the 4-bit grid: sinks + a recent ring, against the decode
    // kernel (which reads the window already) and FP64.  winmode 1: the whole batch's window fits in the ring
    // (every recent cell is a tag hit).  winmode 2: ring = the recent window alone, so earlier queries' recent
    // cells fail the tag and read quantized (both sources in one call).  winmode 3: win_all=1 (tag only).
    fails += run(3, ctx, nq, reps, 1);
    fails += run(3, 2100, std::min<int64_t>(nq, 256), reps, 2);
    fails += run(3, 1500, std::min<int64_t>(nq, 256), reps, 3);
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
