// tests/q4lite/q4_moe_test.cpp - the Qwen4 routed-expert CUDA kernels against their CPU reference, bit for bit.
//   q4_moe_test <golden_codec.bin> [Qwen4-35B-A3B-Compact.strata]
// (a) every code 1..8: decode of the GPU == python golden; GPU row dot (float and Q8_1) == CPU lane-order dot;  FWHT-128 and Q8_1 quantiser GPU == CPU
// (b) with the file: Section 5 vectors on the GPU;  layers 0..39, up to 8 real experts of every layer (all four Compact code pairs), N = 1, 4, 8, 16 (+ 40) tokens with top-8:
//     moe_gu / moe_act / moe_dn (float and Q8_1), the fused single-token kernel, the grouped kernels, the slab_ptrs table path: all == CPU expert, 0 mismatching bits
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>

#include "q4_moe.hpp"
#include "q4_moe_cpu.hpp"
#include "q4_test_util.hpp"

using namespace strata::q4lite;
namespace cpu = strata::q4lite::cpu;
namespace gpu = strata::q4lite::gpu;

static int g_fail = 0;

#define CK(x)                                                                                   \
    do {                                                                                        \
        const cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                                \
            std::printf("FAIL %s:%d CUDA error %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

template <class T>
static T* dalloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T>
static T* dup(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T>
static std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
static size_t count_diff(const void* a, const void* b, size_t n_elems, size_t esize) {
    size_t bad = 0;
    for (size_t i = 0; i < n_elems; ++i)
        if (std::memcmp(static_cast<const char*>(a) + i * esize, static_cast<const char*>(b) + i * esize, esize) != 0) ++bad;
    return bad;
}

// ------------------------------------------------------------------------------------------------------------------------------------------ (a) codecs on the GPU
static void test_codecs(const q4t::Golden& g) {
    q4t::Rng rng(99);
    const int K = 2048;
    std::vector<float> x(K);
    for (auto& v : x) v = rng.gauss();
    std::vector<cpu::Q8Block> xq(K / 64);
    cpu::quant_q8(x.data(), xq.data(), K);
    float* dx = dup(x);
    auto* dxq = dup(std::vector<gpu::Q8Blk>(reinterpret_cast<gpu::Q8Blk*>(xq.data()), reinterpret_cast<gpu::Q8Blk*>(xq.data()) + xq.size()));
    for (const auto& c : g.codes) {
        const size_t n = c.dec.size();
        uint8_t* draw = dup(c.raw);
        float* dout = dalloc<float>(n);
        gpu::debug::decode_sb(c.code, draw, c.n_sb, dout, 0);
        CK(cudaDeviceSynchronize());
        const auto out = fetch(dout, n);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i)
            if (!q4t::same_f32(out[i], c.dec[i])) ++bad;
        Q4T_CHECK(bad == 0, "GPU decode of code %d differs from the python golden in %zu weights", c.code, bad);
        // row dots: rows of 8 superblocks (K = 2048)
        const int rows = c.n_sb / 8;
        float* ddot = dalloc<float>(rows);
        gpu::debug::dot_rows(c.code, draw, rows, K, dx, nullptr, ddot, 0);
        CK(cudaDeviceSynchronize());
        auto gd = fetch(ddot, rows);
        size_t bad_f = 0;
        for (int r = 0; r < rows; ++r) {
            const float ref = cpu::dot_row(c.code, c.raw.data() + static_cast<size_t>(r) * 8 * sb_bytes(c.code), K, x.data(), g.e8p);
            if (std::memcmp(&ref, &gd[r], 4) != 0) ++bad_f;
        }
        gpu::debug::dot_rows(c.code, draw, rows, K, nullptr, dxq, ddot, 0);
        CK(cudaDeviceSynchronize());
        gd = fetch(ddot, rows);
        size_t bad_q = 0;
        for (int r = 0; r < rows; ++r) {
            const float ref = cpu::dot_row_q8(c.code, c.raw.data() + static_cast<size_t>(r) * 8 * sb_bytes(c.code), K, xq.data(), g.e8p);
            if (std::memcmp(&ref, &gd[r], 4) != 0) ++bad_q;
        }
        Q4T_CHECK(bad_f == 0 && bad_q == 0, "code %d: GPU row dot != CPU (float %zu, q8 %zu of %d rows)", c.code, bad_f, bad_q, rows);
        std::printf("GPU code %d: decode vs golden %zu / %zu bad, row dots vs CPU float %zu / q8 %zu of %d bad\n", c.code, bad, n, bad_f, bad_q, rows);
        cudaFree(draw); cudaFree(dout); cudaFree(ddot);
    }
    {   // the kernels' replacement of the division u / 255.0f
        float* d = dalloc<float>(256);
        gpu::debug::div255_all(d, 0);
        CK(cudaDeviceSynchronize());
        const auto h = fetch(d, 256);
        size_t bad = 0;
        for (int u = 0; u < 256; ++u) {
            const float ref = static_cast<float>(u) / 255.0f;
            if (std::memcmp(&ref, &h[u], 4) != 0) ++bad;
        }
        Q4T_CHECK(bad == 0, "div255: %zu of 256 values differ from u / 255.0f", bad);
        std::printf("div255 replacement: %zu of 256 values differ from the true division\n", bad);
        cudaFree(d);
    }
    // FWHT-128 and Q8_1 quantiser
    const int M = 5;
    std::vector<float> xs(M * K);
    for (auto& v : xs) v = rng.gauss() * 3.0f;
    float* dxs = dup(xs);
    float* dy = dalloc<float>(M * K);
    gpu::fwht128(dxs, dy, M, K, 0);
    CK(cudaDeviceSynchronize());
    auto yg = fetch(dy, M * K);
    std::vector<float> yc(M * K);
    for (int t = 0; t < M; ++t) cpu::fwht128(xs.data() + t * K, yc.data() + t * K, K);
    const size_t bad_h = count_diff(yg.data(), yc.data(), M * K, 4);
    Q4T_CHECK(bad_h == 0, "GPU fwht128 != CPU in %zu values", bad_h);
    auto* dq = dalloc<gpu::Q8Blk>(M * K / 64);
    gpu::quant_q8(dxs, dq, M, K, true, 0);
    CK(cudaDeviceSynchronize());
    auto qg = fetch(dq, M * K / 64);
    std::vector<cpu::Q8Block> qc(M * K / 64);
    for (int t = 0; t < M; ++t) cpu::quant_q8(yc.data() + t * K, qc.data() + t * K / 64, K);
    const size_t bad_q = count_diff(qg.data(), qc.data(), qc.size(), 72);
    Q4T_CHECK(bad_q == 0, "GPU quant_q8(fwht) != CPU in %zu blocks", bad_q);
    std::printf("GPU fwht128: %zu bad of %d, quant_q8(+fwht): %zu bad of %zu blocks\n", bad_h, M * K, bad_q, qc.size());
    cudaFree(dx); cudaFree(dxq); cudaFree(dxs); cudaFree(dy); cudaFree(dq);
}

// ------------------------------------------------------------------------------------------------------------------------------------------ (b) the real file
struct PairStat { size_t cmp = 0, bad = 0; };

static const int kD = 2048, kI = 512, kTop = 8;

static void test_layer(const strata::artifact::StrataFileReader& rd, int layer, const uint8_t* e8p_file, std::map<int, PairStat>& stats, std::set<int>& n_done) {
    const auto& dir = rd.expert_directory();
    const uint64_t sec4 = rd.header().sections[4].file_offset;
    std::map<int, std::vector<int>> by_type;   // gu_code * 16 + dn_code -> expert ids
    for (int e = 0; e < 256; ++e) {
        const auto& en = dir[static_cast<size_t>(layer) * 256 + e];
        by_type[en.gu_code_id * 16 + en.dn_code_id].push_back(e);
    }
    std::vector<int> pick;
    for (int round = 0; pick.size() < 8; ++round) {
        bool any = false;
        for (auto& kv : by_type) {
            if (pick.size() >= 8) break;
            if (static_cast<size_t>(round) < kv.second.size()) {
                pick.push_back(kv.second[(static_cast<size_t>(round) * 37) % kv.second.size()]);
                any = true;
            }
        }
        if (!any) break;
    }
    if (pick.size() < 8) { std::printf("FAIL layer %d: fewer than 8 experts\n", layer); ++g_fail; return; }
    // slabs -> one device buffer
    std::vector<uint8_t> host;
    std::vector<ExpertDesc> desc(8);
    std::vector<cpu::ExpertSlab> cs(8);
    std::string err;
    std::vector<size_t> offs(8);
    for (int i = 0; i < 8; ++i) {
        const auto& en = dir[static_cast<size_t>(layer) * 256 + pick[i]];
        offs[i] = host.size();
        host.resize(host.size() + en.body_bytes);
        Q4T_CHECK(rd.read_at(sec4 + en.body_offset, host.data() + offs[i], en.body_bytes, err), "read expert %d of layer %d: %s", pick[i], layer, err.c_str());
        desc[i] = ExpertDesc{offs[i], en.gu_code_id, en.dn_code_id, static_cast<int>(en.dn_offset), static_cast<int>(en.body_bytes)};
    }
    for (int i = 0; i < 8; ++i) cs[i] = cpu::ExpertSlab{host.data() + offs[i], desc[i].gu_code, desc[i].dn_code, static_cast<uint32_t>(desc[i].dn_off)};
    uint8_t* dsec4 = dup(host);
    ExpertDesc* ddesc = dup(desc);
    std::vector<const uint8_t*> ptrs(8);
    for (int i = 0; i < 8; ++i) ptrs[i] = dsec4 + offs[i];
    const uint8_t** dptrs = dup(ptrs);

    for (int N : {1, 4, 8, 16, 40}) {
        const int P = N * kTop;
        q4t::Rng rng(1000 + layer * 7 + N);
        std::vector<float> x(static_cast<size_t>(N) * kD), xr(static_cast<size_t>(N) * kD);
        for (auto& v : x) v = rng.gauss();
        for (int t = 0; t < N; ++t) cpu::fwht128(x.data() + static_cast<size_t>(t) * kD, xr.data() + static_cast<size_t>(t) * kD, kD);
        std::vector<int> idx(P);
        for (int t = 0; t < N; ++t)
            for (int k = 0; k < kTop; ++k) idx[t * kTop + k] = (k + t) % 8;
        float* dx = dup(x);
        float* dxr = dalloc<float>(static_cast<size_t>(N) * kD);
        int* didx = dup(idx);
        gpu::fwht128(dx, dxr, N, kD, 0);
        CK(cudaDeviceSynchronize());
        {
            const auto h = fetch(dxr, static_cast<size_t>(N) * kD);
            Q4T_CHECK(count_diff(h.data(), xr.data(), h.size(), 4) == 0, "layer %d N %d: GPU fwht128 != CPU", layer, N);
        }
        float* dgu = dalloc<float>(static_cast<size_t>(P) * 2 * kI);
        float* dact = dalloc<float>(static_cast<size_t>(P) * kI);
        float* dye = dalloc<float>(static_cast<size_t>(P) * kD);
        // CPU truth (float and Q8) per pair
        std::vector<float> gu_c(static_cast<size_t>(P) * 2 * kI), act_c(static_cast<size_t>(P) * kI), ye_c(static_cast<size_t>(P) * kD);
        std::vector<float> gu_q(gu_c.size()), ye_q(ye_c.size());
        std::vector<cpu::Q8Block> act_qc(static_cast<size_t>(P) * kI / 64);
        for (int p = 0; p < P; ++p) {
            const auto& e = cs[idx[p]];
            const float* xrt = xr.data() + static_cast<size_t>(p / kTop) * kD;
            cpu::expert_gu(e, kD, kI, xrt, false, gu_c.data() + static_cast<size_t>(p) * 2 * kI, e8p_file);
            cpu::expert_act(e, kI, gu_c.data() + static_cast<size_t>(p) * 2 * kI, 0.0f, false, act_c.data() + static_cast<size_t>(p) * kI);
            cpu::expert_dn(e, kD, kI, act_c.data() + static_cast<size_t>(p) * kI, false, ye_c.data() + static_cast<size_t>(p) * kD, e8p_file);
            cpu::expert_gu(e, kD, kI, xrt, true, gu_q.data() + static_cast<size_t>(p) * 2 * kI, e8p_file);
        }
        auto pair_type = [&](int p) { return desc[idx[p]].gu_code * 16 + desc[idx[p]].dn_code; };
        auto account = [&](const char* what, const std::vector<float>& got, const std::vector<float>& ref, size_t per_pair) {
            for (int p = 0; p < P; ++p) {
                const size_t bad = count_diff(got.data() + p * per_pair, ref.data() + p * per_pair, per_pair, 4);
                auto& s = stats[pair_type(p)];
                s.cmp += 1;
                s.bad += bad ? 1 : 0;
                if (bad) {
                    static int shown = 0;
                    if (shown++ < 12) std::printf("  MISMATCH layer %d N %d pair %d (expert %d, codes %d/%d) %s: %zu of %zu values\n", layer, N, p, pick[idx[p]], desc[idx[p]].gu_code, desc[idx[p]].dn_code, what, bad, per_pair);
                    ++g_fail;
                }
            }
        };
        // per-pair float path
        gpu::moe_gu(dsec4, ddesc, 0, didx, N, kTop, 8, kD, kI, dxr, false, dgu, 0);
        gpu::moe_act(dsec4, ddesc, 0, didx, dgu, N, kTop, kI, 0.0f, false, dact, false, 0);
        gpu::moe_dn(dsec4, ddesc, 0, didx, N, kTop, 8, kD, kI, dact, false, dye, 0);
        CK(cudaDeviceSynchronize());
        const auto gu_g = fetch(dgu, gu_c.size()), act_g = fetch(dact, act_c.size()), ye_g = fetch(dye, ye_c.size());
        account("gu", gu_g, gu_c, 2 * kI);
        account("act", act_g, act_c, kI);
        account("dn", ye_g, ye_c, kD);
        // Q8_1 path
        {
            auto* dq = dalloc<gpu::Q8Blk>(static_cast<size_t>(N) * kD / 64);
            gpu::quant_q8(dx, dq, N, kD, true, 0);
            auto* dqa = dalloc<gpu::Q8Blk>(static_cast<size_t>(P) * kI / 64);
            float* dguq = dalloc<float>(gu_c.size());
            float* dyeq = dalloc<float>(ye_c.size());
            gpu::moe_gu(dsec4, ddesc, 0, didx, N, kTop, 8, kD, kI, dq, true, dguq, 0);
            gpu::moe_act(dsec4, ddesc, 0, didx, dguq, N, kTop, kI, 0.0f, false, dqa, true, 0);
            gpu::moe_dn(dsec4, ddesc, 0, didx, N, kTop, 8, kD, kI, dqa, true, dyeq, 0);
            CK(cudaDeviceSynchronize());
            const auto guq_g = fetch(dguq, gu_c.size());
            account("gu(q8)", guq_g, gu_q, 2 * kI);
            // CPU chain from the GPU's gu (Q8) to isolate the stages
            std::vector<cpu::Q8Block> aq(static_cast<size_t>(P) * kI / 64);
            std::vector<float> a(kI);
            for (int p = 0; p < P; ++p) {
                cpu::expert_act(cs[idx[p]], kI, guq_g.data() + static_cast<size_t>(p) * 2 * kI, 0.0f, false, a.data());
                cpu::quant_q8(a.data(), aq.data() + static_cast<size_t>(p) * kI / 64, kI);
                cpu::expert_dn(cs[idx[p]], kD, kI, a.data(), true, ye_q.data() + static_cast<size_t>(p) * kD, e8p_file);
            }
            const auto qa_g = fetch(dqa, aq.size());
            const size_t bad_a = count_diff(qa_g.data(), aq.data(), aq.size(), 72);
            Q4T_CHECK(bad_a == 0, "layer %d N %d: act(q8) differs from CPU in %zu blocks", layer, N, bad_a);
            account("dn(q8)", fetch(dyeq, ye_c.size()), ye_q, kD);
            cudaFree(dq); cudaFree(dqa); cudaFree(dguq); cudaFree(dyeq);
        }
        // grouped (tiles of 16 pairs of an expert) == per-pair
        {
            gpu::GroupWork w;
            Q4T_CHECK(gpu::grouped_alloc(w, P, 8), "grouped_alloc");
            gpu::grouped_route(w, didx, P, 0);
            float* dg2 = dalloc<float>(gu_c.size());
            float* dact2 = dalloc<float>(act_c.size());
            float* dye2 = dalloc<float>(ye_c.size());
            gpu::grouped_gu(w, dsec4, ddesc, 0, nullptr, P, kTop, kD, kI, dxr, dg2, 0);
            gpu::moe_act(dsec4, ddesc, 0, didx, dg2, N, kTop, kI, 0.0f, false, dact2, false, 0);
            gpu::grouped_dn(w, dsec4, ddesc, 0, nullptr, P, kTop, kD, kI, dact2, dye2, 0);
            CK(cudaDeviceSynchronize());
            account("grouped gu", fetch(dg2, gu_c.size()), gu_c, 2 * kI);
            account("grouped dn", fetch(dye2, ye_c.size()), ye_c, kD);
            cudaFree(dg2); cudaFree(dact2); cudaFree(dye2);
            gpu::grouped_free(w);
        }
        // fused single-token kernel, twice (counter reset)
        if (N == 1) {
            float* dgf = dalloc<float>(static_cast<size_t>(kTop) * 2 * kI);
            float* dyf = dalloc<float>(static_cast<size_t>(kTop) * kD);
            int* dctr = dalloc<int>(32);
            CK(cudaMemset(dctr, 0, 32 * sizeof(int)));
            Q4T_CHECK(gpu::moe_experts_fused_ok(kTop, kD, kI), "fused not ok");
            for (int rep = 0; rep < 2; ++rep) {
                CK(cudaMemset(dgf, 0, static_cast<size_t>(kTop) * 2 * kI * 4));
                CK(cudaMemset(dyf, 0, static_cast<size_t>(kTop) * kD * 4));
                gpu::moe_experts_fused(dsec4, ddesc, 0, didx, kTop, kD, kI, dxr, 0.0f, false, dgf, dyf, dctr, nullptr, 0);
                CK(cudaDeviceSynchronize());
                account("fused ye", fetch(dyf, ye_c.size()), ye_c, kD);
                account("fused gu", fetch(dgf, gu_c.size()), gu_c, 2 * kI);
            }
            cudaFree(dgf); cudaFree(dyf); cudaFree(dctr);
        }
        // slab_ptrs table: same results; a null entry leaves its pairs untouched
        if (N == 8) {
            float* dg3 = dalloc<float>(gu_c.size());
            CK(cudaMemset(dg3, 0, gu_c.size() * 4));
            gpu::moe_gu(nullptr, ddesc, 0, didx, N, kTop, 8, kD, kI, dxr, false, dg3, 0, dptrs);
            CK(cudaDeviceSynchronize());
            account("slab_ptrs gu", fetch(dg3, gu_c.size()), gu_c, 2 * kI);
            std::vector<const uint8_t*> p2 = ptrs;
            p2[3] = nullptr;
            const uint8_t** dp2 = dup(p2);
            CK(cudaMemset(dg3, 0, gu_c.size() * 4));
            gpu::moe_gu(nullptr, ddesc, 0, didx, N, kTop, 8, kD, kI, dxr, false, dg3, 0, dp2);
            CK(cudaDeviceSynchronize());
            const auto h = fetch(dg3, gu_c.size());
            size_t skipped_bad = 0, kept_bad = 0;
            for (int p = 0; p < P; ++p) {
                const size_t bad = count_diff(h.data() + static_cast<size_t>(p) * 2 * kI, gu_c.data() + static_cast<size_t>(p) * 2 * kI, 2 * kI, 4);
                if (idx[p] == 3) { for (int i = 0; i < 2 * kI; ++i) if (h[static_cast<size_t>(p) * 2 * kI + i] != 0.0f) ++skipped_bad; }
                else kept_bad += bad ? 1 : 0;
            }
            Q4T_CHECK(skipped_bad == 0 && kept_bad == 0, "layer %d: null slab entry: %zu written values, %zu wrong other pairs", layer, skipped_bad, kept_bad);
            cudaFree(dp2); cudaFree(dg3);
        }
        n_done.insert(N);
        cudaFree(dx); cudaFree(dxr); cudaFree(didx); cudaFree(dgu); cudaFree(dact); cudaFree(dye);
    }
    cudaFree(dsec4); cudaFree(ddesc); cudaFree(dptrs);
    std::printf("layer %2d: experts", layer);
    for (int i = 0; i < 8; ++i) std::printf(" %d(%d/%d)", pick[i], desc[i].gu_code, desc[i].dn_code);
    std::printf("\n");
}

static void test_file(const std::string& path) {
    strata::artifact::StrataFileReader rd;
    std::string err;
    if (!rd.open(path, err)) { std::printf("FAIL cannot open %s: %s\n", path.c_str(), err.c_str()); ++g_fail; return; }
    const auto& dir = rd.expert_directory();
    Q4T_CHECK(dir.size() >= 10240, "directory has %zu entries", dir.size());
    for (size_t i = 0; i < 10240 && i < dir.size(); ++i)
        if (dir[i].expert_id != i % 256) { std::printf("FAIL directory entry %zu has expert id %u\n", i, dir[i].expert_id); ++g_fail; return; }
    uint8_t tab[2048];
    Q4T_CHECK(rd.read_at(rd.header().sections[1].file_offset, tab, 2048, err), "e8p table: %s", err.c_str());
    Q4T_CHECK(gpu::moe_set_e8p_table(tab), "upload the file's sq.e8p_tables");   // the kernels use the FILE's table from here on
    // Section 5 on the GPU
    q4t::Sec5 s5;
    if (q4t::load_sec5(rd, s5, err)) {
        const int K = static_cast<int>(s5.x.size());
        std::vector<float> xh(K);
        cpu::fwht128(s5.x.data(), xh.data(), K);
        float* dx = dup(s5.x);
        float* dxh = dup(xh);
        for (const auto& r : s5.recs) {
            if (!code_supported(r.code)) continue;
            uint8_t* de = dup(r.enc);
            float* dout = dalloc<float>(2);
            float a[2];
            gpu::debug::dot_rows(r.code, de, 1, K, dx, nullptr, dout, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&a[0], dout, 4, cudaMemcpyDeviceToHost));
            gpu::debug::dot_rows(r.code, de, 1, K, dxh, nullptr, dout, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&a[1], dout, 4, cudaMemcpyDeviceToHost));
            std::vector<float> w(K);
            cpu::decode_row(r.code, r.enc.data(), K, w.data(), tab);
            double mag = 0, magh = 0;
            for (int i = 0; i < K; ++i) { mag += std::fabs(static_cast<double>(w[i]) * s5.x[i]); magh += std::fabs(static_cast<double>(w[i]) * xh[i]); }
            const float c0 = cpu::dot_row(r.code, r.enc.data(), K, s5.x.data(), tab), c1 = cpu::dot_row(r.code, r.enc.data(), K, xh.data(), tab);
            const double e0 = std::fabs(a[0] - r.dot_f32) / mag, e1 = std::fabs(a[1] - r.dot_fwht) / magh;
            Q4T_CHECK(std::memcmp(&a[0], &c0, 4) == 0 && std::memcmp(&a[1], &c1, 4) == 0, "Section 5 code %d: GPU dot != CPU dot", r.code);
            Q4T_CHECK(e0 < 1e-5 && e1 < 1e-5, "Section 5 code %d: GPU dot vs the file's dot: %g %g", r.code, e0, e1);
            std::printf("Section 5 code %d on the GPU: == CPU lane-order dot; rel err vs the file's dots %.2e / %.2e\n", r.code, e0, e1);
            cudaFree(de); cudaFree(dout);
        }
        cudaFree(dx); cudaFree(dxh);
    }
    std::map<int, PairStat> stats;
    std::set<int> ns;
    for (int layer = 0; layer < 40; ++layer) test_layer(rd, layer, tab, stats, ns);
    for (auto& kv : stats) {
        std::printf("code pair (%d,%d): %zu pair results compared, %zu mismatching\n", kv.first / 16, kv.first % 16, kv.second.cmp, kv.second.bad);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: q4_moe_test <golden_codec.bin> [file.strata]\n"); return 2; }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device\n"); return 2; }
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    std::printf("device 0: %s sm_%d%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    q4t::Golden g;
    if (!q4t::load_golden(argv[1], g)) { std::printf("FAIL cannot read %s\n", argv[1]); return 1; }
    gpu::moe_init();
    test_codecs(g);
    if (argc > 2) test_file(argv[2]);
    std::printf("q4_moe_test: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
