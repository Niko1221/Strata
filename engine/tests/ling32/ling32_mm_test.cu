// tests/ling32/ling32_mm_test.cu - picture input of the Ling engine: M-RoPE in the MLA layers and the embedding override.
//
//   ling32_mm_test GOLDEN_DIR/mrope_kernel [FIXTURE.strata REFDIR IDS]
//
// 1. mla_prep with (T, H, W) positions against the float64 golden built from the UPSTREAM rotary code (mrope_kernel_golden.py): the rotated q rope part and the cached k rope part.
//    With d_mpos = null the kernel must equal the old text path (positions = cache row) bit for bit, and a rope delta must equal the same shift of the text positions.
// 2. (fixture given) the whole engine on the 6-layer fixture:
//    a. forward_mm with identity positions and no pictures == forward(), bit-identical logits
//    b. picture rows: placeholders (a different id) overridden with the embedding rows of the original tokens give the original logits
//    c. a rope delta set before the prompt (all positions shifted by a constant) leaves the logits unchanged up to rounding (RoPE is relative)
//    d. non-trivial positions change the logits (the path is live), and decode after set_rope_delta runs
#include "ling32_engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::ling32;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
template <class T>
static std::vector<T> load(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<T> v;
    if (!f) return v;
    f.seekg(0, std::ios::end);
    v.resize(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: ling32_mm_test GOLDEN_KERNEL_DIR [FIXTURE REFDIR IDS]\n"); return 2; }
    const std::string gd = argv[1];
    // ------------------------------------------------------------------ 1. the kernel
    {
        const int N = 40, H = 4, R = 64, NOPE = 128, KV = 512, W = KV + R;
        const double theta = 6.0e6;
        std::vector<int> pos = load<int>(gd + "/pos.i32");
        std::vector<float> qin = load<float>(gd + "/q_in.f32"), kin = load<float>(gd + "/k_in.f32");
        std::vector<double> qo = load<double>(gd + "/q_out.f64"), ko = load<double>(gd + "/k_out.f64");
        if (pos.size() != size_t(N) * 3 || qin.size() != size_t(N) * H * R || kin.size() != size_t(N) * R || qo.size() != qin.size() || ko.size() != kin.size()) { std::printf("golden files missing or wrong size\n"); return 2; }
        std::vector<float> hq(size_t(N) * H * (NOPE + R), 0.5f), hckv(size_t(N) * W, 0.25f), ln(KV, 1.0f);
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < H; ++h)
                for (int r = 0; r < R; ++r) hq[(size_t(t) * H + h) * (NOPE + R) + NOPE + r] = qin[(size_t(t) * H + h) * R + r];
            for (int r = 0; r < R; ++r) hckv[size_t(t) * W + KV + r] = kin[size_t(t) * R + r];
            for (int i = 0; i < KV; ++i) hckv[size_t(t) * W + i] = 0.01f * ((t * 7 + i) % 13 - 6);
        }
        float *dq = nullptr, *dckv = nullptr, *dln = nullptr, *dcache = nullptr;
        int *dpos0 = nullptr, *dmpos = nullptr, *drd = nullptr;
        cudaMalloc(&dq, hq.size() * 4);
        cudaMalloc(&dckv, hckv.size() * 4);
        cudaMalloc(&dln, KV * 4);
        cudaMalloc(&dcache, size_t(N) * W * 4);
        cudaMalloc(&dpos0, 4);
        cudaMalloc(&dmpos, size_t(N) * 3 * 4);
        cudaMalloc(&drd, 4);
        cudaMemcpy(dckv, hckv.data(), hckv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dln, ln.data(), KV * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dmpos, pos.data(), size_t(N) * 12, cudaMemcpyHostToDevice);
        const int zero = 0;
        cudaMemcpy(dpos0, &zero, 4, cudaMemcpyHostToDevice);
        auto run = [&](const int* mp, const int* rd, std::vector<float>& q_out, std::vector<float>& cache_out) {
            cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
            gpu::mla_prep(dq, dckv, W, dln, dcache, dpos0, N, H, NOPE, R, KV, theta, 1e-6f, LatentFmt::F32, N, 0, 0, false, 0, mp, rd);
            cudaDeviceSynchronize();
            q_out.resize(hq.size());
            cache_out.resize(size_t(N) * W);
            cudaMemcpy(q_out.data(), dq, hq.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(cache_out.data(), dcache, cache_out.size() * 4, cudaMemcpyDeviceToHost);
        };
        std::vector<float> q1, c1;
        run(dmpos, nullptr, q1, c1);
        double eq = 0, ek = 0;
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < H; ++h)
                for (int r = 0; r < R; ++r) eq = std::max(eq, std::fabs(double(q1[(size_t(t) * H + h) * (NOPE + R) + NOPE + r]) - qo[(size_t(t) * H + h) * R + r]));
            for (int r = 0; r < R; ++r) ek = std::max(ek, std::fabs(double(c1[size_t(t) * W + KV + r]) - ko[size_t(t) * R + r]));
        }
        std::printf("M-RoPE kernel vs the upstream-based float64 golden: max abs error q %.2e, k %.2e\n", eq, ek);
        check(eq < 2e-6 && ek < 2e-6, "q / k rotation equals upstream apply_video_rope + apply_rotary_pos_emb_interleave (positions incl. negative and > 300)");
        // text path: mpos == null equals mpos = (i, i, i)
        std::vector<int> tp(size_t(N) * 3);
        for (int t = 0; t < N; ++t) tp[size_t(t) * 3] = tp[size_t(t) * 3 + 1] = tp[size_t(t) * 3 + 2] = t;
        cudaMemcpy(dmpos, tp.data(), tp.size() * 4, cudaMemcpyHostToDevice);
        std::vector<float> qa, ca, qb, cb;
        run(dmpos, nullptr, qa, ca);
        run(nullptr, nullptr, qb, cb);
        check(qa == qb && ca == cb, "mpos = (i, i, i) is bit-identical to the plain text path (no mpos, no delta)");
        // delta: text positions + delta == positions (i + delta) on all axes
        const int delta = -17;
        cudaMemcpy(drd, &delta, 4, cudaMemcpyHostToDevice);
        for (int t = 0; t < N; ++t) tp[size_t(t) * 3] = tp[size_t(t) * 3 + 1] = tp[size_t(t) * 3 + 2] = t + delta;
        cudaMemcpy(dmpos, tp.data(), tp.size() * 4, cudaMemcpyHostToDevice);
        run(dmpos, nullptr, qa, ca);
        run(nullptr, drd, qb, cb);
        check(qa == qb && ca == cb, "rope delta -17 equals explicit positions i - 17");
        cudaFree(dq); cudaFree(dckv); cudaFree(dln); cudaFree(dcache); cudaFree(dpos0); cudaFree(dmpos); cudaFree(drd);
    }
    // ------------------------------------------------------------------ 2. the engine on the fixture
    if (argc >= 5) {
        std::vector<int> ids;
        {
            std::stringstream ss(argv[4]);
            std::string t;
            while (std::getline(ss, t, ',')) ids.push_back(std::atoi(t.c_str()));
        }
        const int T = static_cast<int>(ids.size());
        Ling32File f;
        std::string err;
        if (!f.open(argv[2], err)) { std::printf("open: %s\n", err.c_str()); return 2; }
        GpuModel m;
        LoadOptions lo;
        lo.load_lookahead = false;
        lo.verify_upload = false;
        if (!m.load(f, lo, err)) { std::printf("load: %s\n", err.c_str()); return 2; }
        const int D = f.cfg().D, V = f.cfg().V;
        EngineOptions eo;
        eo.act_q8 = false;
        eo.max_ctx = 64;
        eo.max_tokens = 32;
        eo.mla_kernel = 1;
        Ling32Engine E;
        if (!E.init(m, eo, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
        std::vector<float> base, a, b, c, d;
        E.reset();
        if (!E.forward(ids.data(), T, T, &base, err)) { std::printf("forward: %s\n", err.c_str()); return 2; }
        // a
        std::vector<int> mp(size_t(T) * 3);
        for (int t = 0; t < T; ++t) mp[size_t(t) * 3] = mp[size_t(t) * 3 + 1] = mp[size_t(t) * 3 + 2] = t;
        Ling32Engine::MmChunk mm;
        mm.mpos = mp.data();
        E.reset();
        if (!E.forward_mm(ids.data(), T, T, &a, mm, err)) { std::printf("forward_mm: %s\n", err.c_str()); return 2; }
        check(a == base, "a. forward_mm with identity positions and no pictures: logits bit-identical to forward()");
        // b: overridden rows
        const std::vector<float> emb = load<float>(std::string(argv[3]) + "/embed.f32");
        std::vector<int> ids2 = ids;
        std::vector<float> rows(size_t(T) * D, 0.0f);
        std::vector<uint8_t> flag(T, 0);
        for (int t : {2, 5, 9})
            if (t < T) {
                ids2[t] = 1;
                flag[t] = 1;
                std::copy(emb.begin() + size_t(t) * D, emb.begin() + size_t(t + 1) * D, rows.begin() + size_t(t) * D);
            }
        Ling32Engine::MmChunk mb;
        mb.embeds = rows.data();
        mb.is_embed = flag.data();
        E.reset();
        if (!E.forward_mm(ids2.data(), T, T, &b, mb, err)) { std::printf("forward_mm: %s\n", err.c_str()); return 2; }
        double mx = 0, ss = 0;
        for (size_t i = 0; i < base.size(); ++i) { mx = std::max(mx, std::fabs(double(b[i]) - base[i])); ss += double(base[i]) * base[i]; }
        std::printf("   override rows: max |dlogit| %.3e (logit rms %.3f)\n", mx, std::sqrt(ss / base.size()));
        check(mx < 1e-4 * std::sqrt(ss / base.size()) + 1e-5, "b. placeholder ids replaced by the reference embedding rows: same logits as the original ids");
        // c: shift invariance
        E.reset();
        E.set_rope_delta(1000);
        if (!E.forward(ids.data(), T, T, &c, err)) { std::printf("forward: %s\n", err.c_str()); return 2; }
        mx = 0;
        for (size_t i = 0; i < base.size(); ++i) mx = std::max(mx, std::fabs(double(c[i]) - base[i]));
        std::printf("   rope delta +1000: max |dlogit| %.3e\n", mx);
        check(mx < 1e-3 * std::sqrt(ss / base.size()) + 1e-5, "c. all positions shifted by a constant (rope delta 1000): logits unchanged up to rounding (RoPE is relative)");
        // d: non-trivial positions change the result; decode with a delta works and differs from delta 0
        std::vector<int> mp2 = mp;
        for (int t = 4; t < T; ++t) { mp2[size_t(t) * 3 + 1] += 3 * (t % 4); mp2[size_t(t) * 3 + 2] -= 2 * (t % 3); }
        Ling32Engine::MmChunk md;
        md.mpos = mp2.data();
        E.reset();
        if (!E.forward_mm(ids.data(), T, T, &d, md, err)) { std::printf("forward_mm: %s\n", err.c_str()); return 2; }
        mx = 0;
        for (size_t i = 0; i < base.size(); ++i) mx = std::max(mx, std::fabs(double(d[i]) - base[i]));
        std::printf("   changed H/W positions: max |dlogit| %.3e\n", mx);
        check(mx > 1e-3 * std::sqrt(ss / base.size()), "d. different (T, H, W) positions change the logits (the M-RoPE path is live)");
        std::vector<float> l0, l1;
        E.reset();
        E.forward(ids.data(), T, 0, nullptr, err);
        const int nxt = 7;
        E.forward(&nxt, 1, 1, &l0, err);
        E.reset();
        E.forward(ids.data(), T, 0, nullptr, err);
        E.set_rope_delta(-5);
        E.forward(&nxt, 1, 1, &l1, err);
        mx = 0;
        for (size_t i = 0; i < l0.size(); ++i) mx = std::max(mx, std::fabs(double(l0[i]) - l1[i]));
        check(mx > 0 && E.rope_delta() == -5, "d. a decode step after set_rope_delta(-5) uses the shifted angle (differs from delta 0)");
        E.reset();
        check(E.rope_delta() == 0, "reset() clears the rope delta");
        (void)V;
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
