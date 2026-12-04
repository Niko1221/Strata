// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"

#include "q4_attn.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    __shared__ float sh[32];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float inv = rsqrtf(tot / static_cast<float>(dim) + eps);
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}

}  // namespace

struct Q4Mtp::Impl {
    struct Hc { const float *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr; };
    Q4Cfg c;
    int device = 0;
    // weights (fp32)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr, *fc_emb = nullptr, *fc_hid = nullptr;
    Hc ahc, mhc, fhc;
    const float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const float *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        L::gemv_f32(w.down, c.hc_rank, c.hcD(), hn, n, t, s);
        gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
        L::gemv_f32(w.up, c.hcD(), c.hc_rank, t, n, u, s);
        gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        if (inject) L::gemv_f32(w.inject, c.hc, c.hcD(), hn, n, raw, s);
    }
    void moe_routed(int n) {
        const int P = n * c.top_k;
        if (n >= 16 && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: one fp32 arena
    struct Item { std::string name; int64_t numel; float add; const float** dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<Item> items = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1}, {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {"mtp.fc_embedding.weight", D * D, 0, &I.fc_emb}, {"mtp.fc_hidden.weight", D * D, 0, &I.fc_hid},
        {a + "hc_norm.weight", HD, 0, &I.ahc.norm}, {a + "input_mix_weight_down.weight", R * HD, 0, &I.ahc.down}, {a + "input_mix_weight_up.weight", R * HD, 0, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc * HD, 0, &I.ahc.inject},
        {m + "hc_norm.weight", HD, 0, &I.mhc.norm}, {m + "input_mix_weight_down.weight", R * HD, 0, &I.mhc.down}, {m + "input_mix_weight_up.weight", R * HD, 0, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc * HD, 0, &I.mhc.inject},
        {fh + "hc_norm.weight", HD, 0, &I.fhc.norm}, {fh + "input_mix_weight_down.weight", R * HD, 0, &I.fhc.down}, {fh + "input_mix_weight_up.weight", R * HD, 0, &I.fhc.up},
        {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, 0, &I.wq}, {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wk}, {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wv},
        {sa + "o_proj.weight", D * c.q_dim(), 0, &I.wo}, {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, 0, &I.w_ix},
        {ml + "gate.weight", int64_t(c.n_exp) * D, 0, &I.router}, {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_u}, {ml + "shared_expert.down_proj.weight", D * c.I_shared, 0, &I.sh_d},
        {ml + "shared_expert_gate.weight", D, 0, &I.sh_gate},
    };
    size_t total = 0;
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    for (const Item& it : items) total += al(static_cast<size_t>(it.numel) * 4);
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.warena), total), "cudaMalloc (MTP weights)", err)) return false;
    I.warena_bytes = total;
    size_t at = 0;
    std::vector<float> v;
    for (const Item& it : items) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return false;
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return false;
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(tot));
        constexpr size_t kStage = 64ull << 20;
        for (uint64_t done = 0; done < tot; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
            if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
        }
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = static_cast<size_t>(2) * c.I_moe * c.D / 256 * sk_bytes(en.gu_code_id), dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b || en.dn_offset + dn_b > en.body_bytes ||
                en.body_offset + en.body_bytes > tot) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return false;
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
            d.off = cur;
            at[e] = cur;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        std::vector<uint8_t> packed(cur, 0);
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + at[e]);
            for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
            const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * sk_bytes(en.dn_code_id);
            std::memcpy(packed.data() + at[e] + sx, raw.data() + en.body_offset, static_cast<size_t>(en.dn_offset) + dn_b);
        }
        raw.clear();
        raw.shrink_to_fit();
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.sec4), cur), "cudaMalloc (MTP experts)", err) ||
            !cu_ok(cudaMemcpy(I.sec4, packed.data(), cur, cudaMemcpyHostToDevice), "MTP experts H2D", err))
            return false;
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc)), "MTP expert table", err) ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*)), "MTP slab table", err) ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return false;
    }
    cudaDeviceSynchronize();
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p) { err = "MTP: the target's embed_tokens is not on the device"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    I.tgt = &target;
    I.s = stream;
    I.M = std::max(eo.max_tokens, 16);
    I.max_ctx = (eo.max_ctx + 3) / 4 * 4;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD();
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t fl[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                         M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                         M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D, static_cast<size_t>(c.V), D};
    float** fp[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                    &I.shy, &I.sg, &I.gu, &I.act, &I.ye, &I.lg, &I.xlast};
    static_assert(sizeof(fl) / sizeof(fl[0]) == sizeof(fp) / sizeof(fp[0]), "scratch table");
    size_t total = al(M * 4) * 2 + al(M * c.top_k * 4);   // d_ids, d_arg, ridx
    for (size_t n : fl) total += al(n * 4);
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx)), ast_b = al(attn_state_bytes(I.as, I.max_ctx));
    total += asc_b + ast_b;
    if (!cu_ok(cudaMalloc(&I.arena, total), "cudaMalloc (MTP scratch + KV)", err)) return false;
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take(asc_b), I.asc)) { err = "MTP attn scratch"; return false; }
    if (!attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast)) { err = "MTP attn state"; return false; }
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return false; }
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return false; }
    I.have_gw = true;
    reset();
    return cu_ok(cudaDeviceSynchronize(), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.warena) { cudaFree(I.warena); I.warena = nullptr; }
    if (I.sec4) { cudaFree(I.sec4); I.sec4 = nullptr; }
    if (I.d_experts) { cudaFree(I.d_experts); I.d_experts = nullptr; }
    if (I.slab_tab) { cudaFree(I.slab_tab); I.slab_tab = nullptr; }
    I.last_n = 0;
}

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    attn_state_reset(I.as, I.ast, I.s);
    cudaStreamSynchronize(I.s);
    I.last_n = 0;
}

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->expert_bytes + p_->arena_bytes; }
std::string Q4Mtp::report() const {
    char b[200];
    std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (fp32), experts %.0f MiB, scratch + KV %.0f MiB, load %.1f s", p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0,
                  p_->load_seconds);
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rm + static_cast<size_t>(p_->last_n - 1) * p_->c.hcD() : nullptr; }

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
    const int D = c.D, HD = c.hcD();
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++I.prof_calls;
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, toks, n * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    L::embed_s8k(I.tgt->embed.p, D, I.d_ids, n, I.E, s);
    L::fwht128(I.E, I.Ex, n, D, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(I.Ex, I.emb_n1, D, c.eps, I.en);
    L::gemv_f32(I.fc_emb, D, D, I.en, n, I.e2, s);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2   (d_R may alias Rm's last row: it is consumed into HN first)
    sec("embed_fc_emb");
    rms_rows_kernel<<<n, 256, 0, s>>>(d_R, I.hid_n1, HD, c.eps, I.HN);
    L::gemv_f32(I.fc_hid, D, D, I.HN, n * c.hc, I.H2, s);
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(I.H2, I.e2, c.hc, D, I.Rm);
    // attention half
    sec("fc_hid");
    I.hc_read(I.ahc, I.Rm, n, true, I.x);
    sec("hc_attn");
    L::gemv_f32(I.wq, 2 * c.q_dim(), D, I.x, n, I.pq, s);
    L::gemv_f32(I.wk, c.kv_dim(), D, I.x, n, I.pk, s);
    L::gemv_f32(I.wv, c.kv_dim(), D, I.x, n, I.pv, s);
    L::gemv_f32(I.w_ix, I.as.ix_width(), D, I.x, n, I.pix, s);
    sec("qkv_gemv");
    if (!attn_run(I.as, I.aw, I.ast, I.asc, I.pq, I.pk, I.pv, I.pix, n, pos0, I.po, s, err, I.aopt, nullptr)) return false;
    sec("attn_run");
    L::gemv_f32(I.wo, D, c.q_dim(), I.po, n, I.y, s);
    gpu::hc_inject(I.Rm, I.y, I.raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    I.hc_read(I.mhc, I.Rm, n, true, I.x);
    sec("hc_mlp");
    L::gemv_f32(I.router, c.n_exp, D, I.x, n, I.rlog, s);
    gpu::route_topk(I.rlog, n, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, s);
    L::gemv_f32(I.sh_g, c.I_shared, D, I.x, n, I.shg, s);
    L::gemv_f32(I.sh_u, c.I_shared, D, I.x, n, I.shu, s);
    swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(I.shg, I.shu, n * c.I_shared, I.sha);
    L::gemv_f32(I.sh_d, D, c.I_shared, I.sha, n, I.shy, s);
    L::gemv_f32(I.sh_gate, 1, D, I.x, n, I.sg, s);
    sec("router_shared");
    L::fwht128(I.x, I.xr, n, D, s);
    I.moe_routed(n);
    sec("moe_routed");
    gpu::moe_merge(I.ye, I.rw, I.shy, I.sg, n, c.top_k, D, I.y, s);
    gpu::hc_inject(I.Rm, I.y, I.raw, n, c.hc, D, s);
    sec("merge_inject");
    I.last_n = n;
    if (next_tok) {
        // final hyper-connection mixer + the target's lm_head on the last row
        const float* Rl = I.Rm + static_cast<size_t>(n - 1) * HD;
        I.hc_read(I.fhc, Rl, 1, false, I.x);
        L::fwht128(I.x, I.xlast, 1, D, s);
        gemv_dense(I.tgt->head, I.xlast, 1, I.lg, c.V, s);
        L::argmax_rows(I.lg, 1, c.V, I.d_arg, s);
        if (!cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    }
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

// ------------------------------------------------------------------------------------------------ greedy speculative loop
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (P < 1 || K < 1 || K > 3) { err = "spec: P >= 1 and 1 <= K <= 3"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[4] = {0, 0, 0, 0}, am[16];
    // prefill, chunk by chunk; the MTP KV of a chunk's rows needs the NEXT token of each row (the next chunk's first / the first generated one)
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!last) eng.hint_next(prompt + done + n, std::min(maxt, P - done - n));
        if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
        std::vector<int> nt(n);
        for (int i = 0; i + 1 < n; ++i) nt[i] = prompt[done + i + 1];
        nt[n - 1] = last ? am[0] : prompt[done + n];
        if (last) cur = am[0];
        if (!mtp.step(eng.streams_dev(), nt.data(), n, done, last ? &d[0] : nullptr, err)) return false;
        done += n;
    }
    const auto t_start = clk::now();
    int win[16];
    while (static_cast<int>(out.size()) < gen) {
        out.push_back(cur);
        if (static_cast<int>(out.size()) >= gen) break;
        const int q = eng.pos() - 1;   // the last fed position; d[0] was drafted from (R_q, cur)
        if (eng.pos() + K + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        const auto t0 = clk::now();
        for (int j = 1; j < K; ++j)
            if (!mtp.step(mtp.last_stream(), &d[j - 1], 1, q + j, &d[j], err)) return false;
        const auto t1 = clk::now();
        win[0] = cur;
        for (int j = 0; j < K; ++j) win[1 + j] = d[j];
        if (!eng.forward_spec(win, K + 1, am, err)) return false;
        const auto t2 = clk::now();
        int a = 0;
        while (a < K && am[a] == d[a]) ++a;
        for (int j = 0; j <= std::min(a, K - 1); ++j) st.tried[j]++;
        for (int j = 0; j < a; ++j) st.accepted[j]++;
        const int n_keep = a + 1;
        if (!eng.spec_commit(n_keep, err)) return false;
        for (int j = 0; j < a && static_cast<int>(out.size()) < gen; ++j) out.push_back(d[j]);
        cur = am[a];
        ++st.rounds;
        if (static_cast<int>(out.size()) >= gen) { st.verify_ms += ms(t1, t2); st.mtp_ms += ms(t0, t1); break; }
        // refresh the drafter's KV with the TRUE residuals of the kept rows and draft step 1 of the next round from the last of them
        int nt[16];
        for (int i = 0; i + 1 < n_keep; ++i) nt[i] = win[i + 1];
        nt[n_keep - 1] = cur;
        if (!mtp.step(eng.streams_dev(), nt, n_keep, q + 1, &d[0], err)) return false;
        const auto t3 = clk::now();
        st.mtp_ms += ms(t0, t1) + ms(t2, t3);
        st.verify_ms += ms(t1, t2);
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
