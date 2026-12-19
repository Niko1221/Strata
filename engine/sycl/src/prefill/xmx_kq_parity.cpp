// xmx_kq_parity: the kquants' grouped expert products (kq_group.hpp: xmx::grouped_f16, the path of STRATA_PF_XMX=1) against the
// current path (Gemm::f16, one expert at a time), on the real expert matrices of a GGUF and the same FP16 inputs.
//   xmx_kq_parity <model.gguf> [mean_rows=40,160,300] [n_group=16] [first_expert=0]
// For each distinct (gate/up, down) type pair of the file (its first layer with that pair), a group of n_group experts with
// gamma-distributed rows: both arms get the same dequantized FP16 weights (iq_dequant_expert_f16, the kernel both paths use) and
// the same FP16 activations (gate/up: Gaussian rows with a few large channels; down: SwiGLU of the current path's gate/up).
// Per expert and product it prints max |new - cur|, max |cur|, the share of outputs that differ in any bit, and, on the first 4 rows,
// the max error of each arm against an FP64 host product of the same FP16 values.  Gate/up runs grouped only while the group's mean
// rows stay below xmx::gu_max_mean() (as in the prompt path); above it both arms are Gemm::f16 (shown as "same path").
#include "strata/kernels/iq_dequant_expert.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/xmx_moe.hpp"
#include "strata/sycl_queue.hpp"
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {
struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type = 0; uint64_t off = 0, bytes = 0; };

struct Gguf {
    std::ifstream f;
    std::vector<Tensor> t;
    uint64_t data = 0;
    template <class T> T rd() { T v{}; f.read(reinterpret_cast<char*>(&v), sizeof v); return v; }
    std::string str() { const uint64_t n = rd<uint64_t>(); std::string s(n, '\0'); f.read(&s[0], (std::streamsize) n); return s; }
    void skip(uint32_t ty) {
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (ty == 8) { str(); return; }
        if (ty == 9) { const uint32_t et = rd<uint32_t>(); const uint64_t n = rd<uint64_t>(); for (uint64_t i = 0; i < n; ++i) skip(et); return; }
        f.seekg(sz[ty], std::ios::cur);
    }
    bool open(const char* path) {
        f.open(path, std::ios::binary);
        if (!f || rd<uint32_t>() != 0x46554747u) return false;
        rd<uint32_t>();
        const uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>();
        uint64_t align = 32;
        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string k = str();
            const uint32_t ty = rd<uint32_t>();
            if (k == "general.alignment" && ty == 4) align = rd<uint32_t>(); else skip(ty);
        }
        t.resize(nt);
        for (auto& x : t) {
            x.name = str();
            x.dims.resize(rd<uint32_t>());
            for (auto& d : x.dims) d = rd<uint64_t>();
            x.type = rd<uint32_t>();
            x.off = rd<uint64_t>();
        }
        const uint64_t pos = (uint64_t) f.tellg();
        data = (pos + align - 1) / align * align;
        f.seekg(0, std::ios::end);
        const uint64_t end = (uint64_t) f.tellg() - data;
        std::vector<const Tensor*> by(t.size());
        for (size_t i = 0; i < t.size(); ++i) by[i] = &t[i];
        std::sort(by.begin(), by.end(), [](const Tensor* a, const Tensor* b) { return a->off < b->off; });
        for (size_t i = 0; i < by.size(); ++i)
            const_cast<Tensor*>(by[i])->bytes = (i + 1 < by.size() ? by[i + 1]->off : end) - by[i]->off;
        return true;
    }
    const Tensor* find(const std::string& n) const { for (auto& x : t) if (x.name == n) return &x; return nullptr; }
    // one expert's slice (the experts are the slowest dimension; the tensor's padding to the alignment is < n_expert bytes)
    std::vector<uint8_t> slice(const Tensor& x, int e) {
        const uint64_t ne = x.dims.back(), sb = x.bytes / ne;
        std::vector<uint8_t> v(sb);
        f.seekg((std::streamoff) (data + x.off + (uint64_t) e * sb));
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) sb);
        return v;
    }
};

float h2f(uint16_t h) { return (float) sycl::bit_cast<sycl::half>(h); }
uint16_t f2h(float f) { return sycl::bit_cast<uint16_t>(sycl::half(f)); }
const char* tname(uint32_t t) {
    switch (t) { case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K";
                 case 23: return "IQ4_XS"; case 42: return "Q2_0"; case 8: return "Q8_0"; default: return "?"; }
}

struct Stat { double maxdiff = 0, maxref = 0, e64_cur = 0, e64_new = 0; size_t differ = 0, n = 0; };

// Y [rows][Nout] of each arm, X [rows][K] FP16, W [Nout][K] FP16 (host copies); FP64 on the first 4 rows
Stat compare(const std::vector<float>& cur, const std::vector<float>& nw, const std::vector<uint16_t>& X, const std::vector<uint16_t>& W,
             int rows, int Nout, int K) {
    Stat s;
    s.n = (size_t) rows * Nout;
    for (size_t i = 0; i < s.n; ++i) {
        s.maxdiff = std::max(s.maxdiff, (double) std::fabs(cur[i] - nw[i]));
        s.maxref = std::max(s.maxref, (double) std::fabs(cur[i]));
        if (std::memcmp(&cur[i], &nw[i], 4) != 0) ++s.differ;
    }
    for (int r = 0; r < std::min(rows, 4); ++r)
        for (int n = 0; n < Nout; ++n) {
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += (double) h2f(X[(size_t) r * K + k]) * (double) h2f(W[(size_t) n * K + k]);
            s.e64_cur = std::max(s.e64_cur, std::fabs(acc - cur[(size_t) r * Nout + n]));
            s.e64_new = std::max(s.e64_new, std::fabs(acc - nw[(size_t) r * Nout + n]));
        }
    return s;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: xmx_kq_parity <model.gguf> [mean_rows=40,160,300] [n_group=16] [first_expert=0]\n"); return 2; }
    std::vector<int> means;
    { std::string m = argc > 2 ? argv[2] : "40,160,300"; size_t p = 0; while (p < m.size()) { means.push_back(std::atoi(m.c_str() + p)); p = m.find(',', p); if (p == std::string::npos) break; ++p; } }
    const int G = std::min(argc > 3 ? std::atoi(argv[3]) : 16, strata::prefill::xmx::kMaxGroup);
    const int e0 = argc > 4 ? std::atoi(argv[4]) : 0;
    sycl::queue* q = &dpct::get_in_order_queue();
    std::printf("xmx_kq_parity: device %s, sg16 kernels %d, gu_max_mean %d\n", q->get_device().get_info<sycl::info::device::name>().c_str(),
                (int) strata::prefill::xmx::sg16_built(), strata::prefill::xmx::gu_max_mean());
    Gguf g;
    if (!g.open(argv[1])) { std::fprintf(stderr, "cannot read %s\n", argv[1]); return 2; }
    std::map<std::pair<uint32_t, uint32_t>, int> first;
    for (int l = 0; l < 256; ++l) {
        const Tensor* gt = g.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight");
        const Tensor* dt = g.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (gt && dt && !first.count({gt->type, dt->type})) first[{gt->type, dt->type}] = l;
    }
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(q, 1 << 22, err)) { std::fprintf(stderr, "gemm init: %s\n", err.c_str()); return 2; }
    double worst_rel = 0;
    size_t tiles = 0, tiles_bitwise = 0;
    for (const auto& kv : first) {
        const int l = kv.second;
        const std::string b = "blk." + std::to_string(l) + ".";
        const Tensor &tg = *g.find(b + "ffn_gate_exps.weight"), &tu = *g.find(b + "ffn_up_exps.weight"), &td = *g.find(b + "ffn_down_exps.weight");
        const int K = (int) tg.dims[0], NF = (int) tg.dims[1], NE = (int) tg.dims[2], NF2 = 2 * NF;
        std::vector<uint16_t*> dgu(G), dd(G);
        std::vector<std::vector<uint16_t>> hgu(G), hd(G);
        for (int i = 0; i < G; ++i) {
            const int e = (e0 + i * std::max(1, NE / G)) % NE;
            auto sg = g.slice(tg, e), su = g.slice(tu, e), sd = g.slice(td, e);
            uint8_t* bg = sycl::malloc_device<uint8_t>(sg.size() + su.size() + sd.size() + 256, *q);
            q->memcpy(bg, sg.data(), sg.size());
            q->memcpy(bg + sg.size(), su.data(), su.size());
            q->memcpy(bg + sg.size() + su.size(), sd.data(), sd.size()).wait();
            dgu[i] = sycl::malloc_device<uint16_t>((size_t) NF2 * K, *q);
            dd[i] = sycl::malloc_device<uint16_t>((size_t) K * NF, *q);
            strata::kernels::iq_dequant_expert_f16((int) tg.type, (int) td.type, bg, bg + sg.size(), bg + sg.size() + su.size(), NF, K, dgu[i],
                                                   dd[i], q);
            q->wait();
            hgu[i].resize((size_t) NF2 * K);
            hd[i].resize((size_t) K * NF);
            q->memcpy(hgu[i].data(), dgu[i], hgu[i].size() * 2);
            q->memcpy(hd[i].data(), dd[i], hd[i].size() * 2).wait();
            sycl::free(bg, *q);
        }
        for (const int mean : means) {
            std::mt19937 rng(1000 + l * 7 + mean);
            std::gamma_distribution<double> gd(1.5, mean / 1.5);
            std::vector<int32_t> cnt(G);
            int64_t tot = 0;
            for (auto& c : cnt) { c = std::max(1, (int) gd(rng)); tot += c; }
            // activations: N(0,1) with 8 channels x20 (the large channels of a real hidden state), FP16
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<uint16_t> hx((size_t) tot * K);
            for (int64_t r = 0; r < tot; ++r)
                for (int k = 0; k < K; ++k) hx[(size_t) r * K + k] = f2h(nd(rng) * ((k % 257) == 3 ? 20.f : 1.f));
            uint16_t* X = sycl::malloc_device<uint16_t>(hx.size(), *q);
            float* GUc = sycl::malloc_device<float>((size_t) tot * NF2, *q);
            float* GUn = sycl::malloc_device<float>((size_t) tot * NF2, *q);
            uint16_t* H = sycl::malloc_device<uint16_t>((size_t) tot * NF, *q);
            float* Dc = sycl::malloc_device<float>((size_t) tot * K, *q);
            float* Dn = sycl::malloc_device<float>((size_t) tot * K, *q);
            q->memcpy(X, hx.data(), hx.size() * 2).wait();
            const bool gu_grouped = tot / G < strata::prefill::xmx::gu_max_mean();
            // current path: one expert at a time
            int64_t o = 0;
            for (int i = 0; i < G; ++i) { gemm.f16(X + o * K, dgu[i], GUc + o * NF2, cnt[i], NF2, K); o += cnt[i]; }
            strata::prefill::swiglu_interleaved(GUc, H, tot, q);
            o = 0;
            for (int i = 0; i < G; ++i) { gemm.f16(H + o * NF, dd[i], Dc + o * K, cnt[i], K, NF); o += cnt[i]; }
            // new path: grouped (gate/up below gu_max_mean as in the prompt path), the same H for down
            std::vector<const uint16_t*> wg(dgu.begin(), dgu.end()), wd(dd.begin(), dd.end());
            if (gu_grouped) strata::prefill::xmx::grouped_f16(X, wg.data(), cnt.data(), G, GUn, NF2, K, q);
            else { o = 0; for (int i = 0; i < G; ++i) { gemm.f16(X + o * K, dgu[i], GUn + o * NF2, cnt[i], NF2, K); o += cnt[i]; } }
            strata::prefill::xmx::grouped_f16(H, wd.data(), cnt.data(), G, Dn, K, NF, q);
            q->wait();
            std::vector<float> gc((size_t) tot * NF2), gn(gc.size()), dc((size_t) tot * K), dn(dc.size());
            std::vector<uint16_t> hh((size_t) tot * NF);
            q->memcpy(gc.data(), GUc, gc.size() * 4); q->memcpy(gn.data(), GUn, gn.size() * 4);
            q->memcpy(dc.data(), Dc, dc.size() * 4); q->memcpy(dn.data(), Dn, dn.size() * 4);
            q->memcpy(hh.data(), H, hh.size() * 2).wait();
            o = 0;
            Stat sg_all, sd_all;
            for (int i = 0; i < G; ++i) {
                std::vector<float> a(gc.begin() + o * NF2, gc.begin() + (o + cnt[i]) * NF2), bn(gn.begin() + o * NF2, gn.begin() + (o + cnt[i]) * NF2);
                std::vector<uint16_t> xa(hx.begin() + o * K, hx.begin() + (o + cnt[i]) * K);
                const Stat su = compare(a, bn, xa, hgu[i], cnt[i], NF2, K);
                std::vector<float> c(dc.begin() + o * K, dc.begin() + (o + cnt[i]) * K), dn2(dn.begin() + o * K, dn.begin() + (o + cnt[i]) * K);
                std::vector<uint16_t> ha(hh.begin() + o * NF, hh.begin() + (o + cnt[i]) * NF);
                const Stat sd = compare(c, dn2, ha, hd[i], cnt[i], K, NF);
                for (const Stat* s : {&su, &sd}) {
                    ++tiles;
                    if (s->differ == 0) ++tiles_bitwise;
                    if (s->maxref > 0) worst_rel = std::max(worst_rel, s->maxdiff / s->maxref);
                }
                std::printf("L%-2d %-4s/%-4s mean %3d e%-2d rows %4d | gate/up %s max|d| %.3e max|ref| %.3e differ %5.1f%% fp64 cur %.3e new %.3e"
                            " | down max|d| %.3e max|ref| %.3e differ %5.1f%% fp64 cur %.3e new %.3e\n",
                            l, tname(tg.type), tname(td.type), mean, i, cnt[i], gu_grouped ? "grp" : "same path", su.maxdiff, su.maxref,
                            100.0 * su.differ / std::max<size_t>(1, su.n), su.e64_cur, su.e64_new, sd.maxdiff, sd.maxref,
                            100.0 * sd.differ / std::max<size_t>(1, sd.n), sd.e64_cur, sd.e64_new);
                for (auto pr : {std::make_pair(&sg_all, &su), std::make_pair(&sd_all, &sd)}) {
                    pr.first->maxdiff = std::max(pr.first->maxdiff, pr.second->maxdiff);
                    pr.first->maxref = std::max(pr.first->maxref, pr.second->maxref);
                    pr.first->e64_cur = std::max(pr.first->e64_cur, pr.second->e64_cur);
                    pr.first->e64_new = std::max(pr.first->e64_new, pr.second->e64_new);
                    pr.first->differ += pr.second->differ; pr.first->n += pr.second->n;
                }
                o += cnt[i];
            }
            std::printf("SUMMARY L%-2d %-4s/%-4s mean %3d rows %5lld | gate/up %s max|d| %.3e (rel %.2e) differ %5.1f%% fp64 cur %.3e new %.3e"
                        " | down max|d| %.3e (rel %.2e) differ %5.1f%% fp64 cur %.3e new %.3e\n",
                        l, tname(tg.type), tname(td.type), mean, (long long) tot, gu_grouped ? "grp" : "same path", sg_all.maxdiff,
                        sg_all.maxref > 0 ? sg_all.maxdiff / sg_all.maxref : 0.0, 100.0 * sg_all.differ / std::max<size_t>(1, sg_all.n),
                        sg_all.e64_cur, sg_all.e64_new, sd_all.maxdiff, sd_all.maxref > 0 ? sd_all.maxdiff / sd_all.maxref : 0.0,
                        100.0 * sd_all.differ / std::max<size_t>(1, sd_all.n), sd_all.e64_cur, sd_all.e64_new);
            for (void* p : {(void*) X, (void*) GUc, (void*) GUn, (void*) H, (void*) Dc, (void*) Dn}) sycl::free(p, *q);
        }
        for (int i = 0; i < G; ++i) { sycl::free(dgu[i], *q); sycl::free(dd[i], *q); }
    }
    std::printf("xmx_kq_parity: %zu expert products, %zu bitwise equal, worst max|d|/max|ref| %.3e\n", tiles, tiles_bitwise, worst_rel);
    return 0;
}
