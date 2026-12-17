// tests/ling32/ling32_model_test.cu - the trunk loader (Mode A): every tensor the layer table names is uploaded, byte-checked against the file,
// the MLA kv_b_proj split into wk_b / wv_b, the stacked KDA projections, the routed-expert block and the Section 3 descriptors.
// Usage: ling32_model_test FILE.strata      (the fixture, or the real file: then only the counts are asserted that the real file defines)
#include "ling32_model.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::ling32;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-112s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
std::vector<uint8_t> dev_bytes(const void* p, size_t n) {
    std::vector<uint8_t> h(n);
    cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost);
    return h;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: ling32_model_test FILE.strata\n"); return 2; }
    Ling32File f;
    std::string err;
    if (!f.open(argv[1], err)) { std::printf("open: %s\n", err.c_str()); return 2; }
    GpuModel m;
    LoadOptions opt;
    opt.load_lookahead = true;
    const bool trunk_only = argc > 2 && std::string(argv[2]) == "--trunk-only";   // a card too small for Mode A (or a file without Section 4)
    opt.load_experts = !trunk_only;
    opt.verify_upload = trunk_only || f.section_bytes(4) < (8ull << 30);  // the byte-for-byte read-back: the trunk, or a small file
    
    const bool ok = m.load(f, opt, err);
    check(ok, "GpuModel::load: " + err);
    if (!ok) return 1;
    std::printf("  %s\n", m.report().c_str());
    const Cfg& c = f.cfg();
    check(m.layers.size() == size_t(c.n_layers), "one Layer per layer");

    int kda = 0, mla = 0, dense = 0, moe = 0;
    bool ptrs = true;
    for (int il = 0; il < c.n_layers; ++il) {
        const Layer& L = m.layers[il];
        ptrs = ptrs && L.in_ln && L.post_ln && L.is_mla == c.is_mla(il) && L.is_moe == c.is_moe(il);
        if (L.is_mla) { ++mla; ptrs = ptrs && L.mla.q && L.mla.kva && L.mla.dense && L.mla.kva_ln && L.mla.g_proj && L.mla.wk_b && L.mla.wv_b; }
        else { ++kda; ptrs = ptrs && L.kda.qkvfg && L.kda.o && L.kda.qconv && L.kda.kconv && L.kda.vconv && L.kda.b_proj && L.kda.A_log && L.kda.dt_bias && L.kda.o_norm; }
        if (L.is_moe) { ++moe; ptrs = ptrs && L.moe.gate_w && L.moe.gate_bias && L.moe.sh_gate && L.moe.sh_up && L.moe.sh_down && L.moe.look[0] && L.moe.look[1] && L.moe.look_bias[0] && L.moe.look_bias[1]; }
        else { ++dense; ptrs = ptrs && L.dense.gate && L.dense.up && L.dense.down; }
    }
    check(ptrs, "every pointer the layer kind needs is set (incl. the Section 2 lookahead routers)");
    check(kda + mla == c.n_layers && dense == c.first_k_dense && moe == c.n_moe(), "layer kinds: " + std::to_string(kda) + " KDA + " + std::to_string(mla) + " MLA, " + std::to_string(dense) + " dense + " + std::to_string(moe) + " MoE");
    if (c.n_layers == 42) check(kda == 35 && mla == 7 && dense == 2 && moe == 40, "Ling-3.2-Air: 35 KDA + 7 MLA, 2 dense + 40 MoE");

    // the MLA split, element by element against the file's BF16 kv_b_proj
    {
        int il = -1;
        for (int i = 0; i < c.n_layers; ++i) if (c.is_mla(i)) { il = i; break; }
        const TensorInfo* t = f.man().find("model.layers." + std::to_string(il) + ".attention.kv_b_proj.weight");
        std::vector<float> w;
        f.read_float(*t, 1, w, err);
        const MlaLayer& a = m.layers[il].mla;
        auto wk = dev_bytes(a.wk_b, size_t(c.H) * c.nope * c.kv_lora * 2), wv = dev_bytes(a.wv_b, size_t(c.H) * c.vhead * c.kv_lora * 2);
        auto bf = [](const std::vector<uint8_t>& b, size_t i) { uint32_t u = uint32_t(b[2 * i]) | (uint32_t(b[2 * i + 1]) << 8); u <<= 16; float x; std::memcpy(&x, &u, 4); return x; };
        size_t bad = 0;
        for (int h = 0; h < c.H; ++h)
            for (int r = 0; r < c.nope; ++r)
                for (int k = 0; k < c.kv_lora; ++k)
                    bad += bf(wk, (size_t(h) * c.nope + r) * c.kv_lora + k) != w[(size_t(h) * (c.nope + c.vhead) + r) * c.kv_lora + k];
        for (int h = 0; h < c.H; ++h)
            for (int r = 0; r < c.vhead; ++r)
                for (int k = 0; k < c.kv_lora; ++k)
                    bad += bf(wv, (size_t(h) * c.vhead + r) * c.kv_lora + k) != w[(size_t(h) * (c.nope + c.vhead) + c.nope + r) * c.kv_lora + k];
        check(bad == 0, "MLA layer " + std::to_string(il) + ": wk_b[h] = rows h*(nope+v) .. +nope-1, wv_b[h] = the next v rows of kv_b_proj (" + std::to_string(bad) + " differ)");
        check(m.mla_split_bytes == size_t(c.H) * (c.nope + c.vhead) * c.kv_lora * 2 * (m.layers.size() ? mla : 0), "split bytes = BF16 size of kv_b_proj x MLA layers (no copy of the original kept)");
    }
    // stacked KDA projections: qkvfg = q|k|v|f|g bytes back to back
    {
        int il = -1;
        for (int i = 0; i < c.n_layers; ++i) if (!c.is_mla(i)) { il = i; break; }
        const std::string pa = "model.layers." + std::to_string(il) + ".attention.";
        std::vector<uint8_t> want, raw;
        for (const char* n : {"q_proj", "k_proj", "v_proj", "f_proj", "g_proj"}) {
            f.read_tensor(*f.man().find(pa + n + ".weight"), 1, raw, err);
            want.insert(want.end(), raw.begin(), raw.end());
        }
        const KdaLayer& a = m.layers[il].kda;
        const auto got = dev_bytes(a.qkvfg.p, want.size());
        check(got == want && a.qkvfg.rows == 5 * c.kda_channels() && a.qkvfg.cols == c.D, "KDA layer " + std::to_string(il) + ": q|k|v|f|g stacked into one [5C, D] matrix, bytes identical to the file's");
    }
    // embedding / head / a float tensor
    {
        std::vector<uint8_t> raw;
        f.read_tensor(*f.man().find("lm_head.weight"), 1, raw, err);
        const size_t n = std::min<size_t>(raw.size(), 1u << 20);
        check(m.head.code == 8 && m.head.rows == c.V && m.head.cols == c.D && dev_bytes(m.head.p, n) == std::vector<uint8_t>(raw.begin(), raw.begin() + n), "lm_head: S8_K [V, D], first MiB identical");
        std::vector<float> g;
        f.read_float(*f.man().find("model.norm.weight"), 1, g, err);
        auto d = dev_bytes(m.final_norm, g.size() * 4);
        check(std::memcmp(d.data(), g.data(), d.size()) == 0, "model.norm.weight identical");
    }
    // the routed experts and their descriptors
    if (!trunk_only) {
        bool descs = m.experts.size() == size_t(c.n_moe()) * c.n_exp;
        std::vector<ExpertDesc> back(m.experts.size());
        cudaMemcpy(back.data(), m.d_experts, back.size() * sizeof(ExpertDesc), cudaMemcpyDeviceToHost);
        bool slabs = true;
        for (size_t k = 0; k < m.experts.size(); k += std::max<size_t>(1, m.experts.size() / 16)) {
            const int il = c.first_k_dense + int(k / c.n_exp), eid = int(k % c.n_exp);
            const auto& e = f.expert(il, eid);
            descs = descs && back[k].off == e.body_offset && back[k].gu_code == e.gu_code_id && back[k].dn_code == e.dn_code_id && back[k].dn_off == int(e.dn_offset);
            std::vector<uint8_t> body;
            f.reader().read_expert_body(k, body, err);
            slabs = slabs && dev_bytes(m.d_sec4 + e.body_offset, body.size()) == body;
        }
        check(descs, "device expert descriptors = the Section 3 entries (offset, codecs, dn_offset)");
        check(slabs && m.expert_bytes == f.section_bytes(4), "Section 4 resident as one block; sampled slabs identical to the file's");
        const bool ranks = m.rank_to_eid.size() == size_t(c.n_moe()) * c.n_exp;
        check(ranks, "Section 2 rank map loaded");
        {   // routed experts of a batch, grouped by expert on tensor cores, against the per-pair float kernels
            const int N = 40, P = N * c.top_k, Dm = c.D, I = c.I_moe;
            std::mt19937 rng(5);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<int> idx(P), perm(c.n_exp);
            for (int t = 0; t < N; ++t) {
                for (int e = 0; e < c.n_exp; ++e) perm[e] = e;
                std::shuffle(perm.begin(), perm.end(), rng);
                for (int k = 0; k < c.top_k; ++k) idx[t * c.top_k + k] = perm[k];
            }
            std::vector<float> x(size_t(N) * Dm), act(size_t(P) * I);
            for (auto& v : x) v = nd(rng);
            for (auto& v : act) v = nd(rng) * 0.5f;
            float *dx, *dact, *gu1, *gu2, *ye1, *ye2;
            int* didx;
            cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dact, act.size() * 4); cudaMalloc(&didx, idx.size() * 4);
            cudaMalloc(&gu1, size_t(P) * 2 * I * 4); cudaMalloc(&gu2, size_t(P) * 2 * I * 4); cudaMalloc(&ye1, size_t(P) * Dm * 4); cudaMalloc(&ye2, size_t(P) * Dm * 4);
            cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dact, act.data(), act.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice);
            gpu::MoeTcWork w;
            const bool wok = gpu::moe_tc_alloc(w, P, c.n_exp);
            check(wok, "grouped MoE work buffers");
            gpu::moe_gu(m.d_sec4, m.d_experts, 0, didx, N, c.top_k, c.n_exp, Dm, I, dx, false, gu1, 0, m.d_slab_ptrs);
            gpu::moe_dn(m.d_sec4, m.d_experts, 0, didx, N, c.top_k, c.n_exp, Dm, I, dact, false, ye1, 0, m.d_slab_ptrs);
            gpu::moe_tc_route(w, didx, P, 0);
            gpu::moe_tc_gu(w, m.d_sec4, m.d_experts, 0, m.d_slab_ptrs, P, c.top_k, Dm, I, dx, gu2, 0);
            gpu::moe_tc_dn(w, m.d_sec4, m.d_experts, 0, m.d_slab_ptrs, P, c.top_k, Dm, I, dact, ye2, 0);
            cudaDeviceSynchronize();
            auto rel = [&](const float* a, const float* b, size_t n) {
                std::vector<float> ha(n), hb(n);
                cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost);
                double e = 0, r = 0;
                for (size_t i = 0; i < n; ++i) { e = std::fmax(e, std::fabs(ha[i] - hb[i])); r += double(ha[i]) * ha[i]; }
                return e / std::sqrt(r / n + 1e-30);
            };
            const double e_gu = rel(gu1, gu2, size_t(P) * 2 * I), e_dn = rel(ye1, ye2, size_t(P) * Dm);
            check(e_gu < 5e-5 && e_dn < 5e-5, "grouped tensor-core experts vs per-pair kernels: gate/up max error " + std::to_string(e_gu) + ", down " + std::to_string(e_dn) + " (of the rms)");
            gpu::moe_tc_free(w);
            cudaFree(dx); cudaFree(dact); cudaFree(didx); cudaFree(gu1); cudaFree(gu2); cudaFree(ye1); cudaFree(ye2);
        }
    }
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::printf("  GPU memory: %.2f GiB used of %.2f GiB\n", (tot - fr) / 1073741824.0, tot / 1073741824.0);
    std::printf("%s (%d failed)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
