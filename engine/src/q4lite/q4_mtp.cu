// src/q4lite/q4_mtp.cu - see q4_mtp.hpp.  The MTP layer on plain fp32 weights (BF16 on file, widened at load), the routed experts through KEXP's kernels (the sidecar's own
// Section 3 / 4, layer_base 0), the attention through q4_attn (own KV cache and indexer state), and the greedy speculative loop.
#include "q4_mtp.hpp"

#include "q4_attn.hpp"
#include "q4_bw.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_mtp_bw.hpp"
#include "q4_spec.hpp"
#include "q4_tree_bw.hpp"
#include "q4_vhead_bw.hpp"
#include "q4_rdna23.hpp"
#include "ling32_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>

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
__global__ void clamp_ids_kernel(const int* __restrict__ ids, int limit, int n, int* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = ids[i] < limit ? ids[i] : 0;
}
__global__ void gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int* __restrict__ out) {
    if (threadIdx.x == 0) *out = ids[*idx];
}
__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; out[i] = a / (1.0f + expf(-a)) * u[i]; }
}

}  // namespace

struct Q4Mtp::Impl {
    struct Hc {
        const float *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr;
        gpu::BwMtpQ8Mat q_down, q_up;
    };
    Q4Cfg c;
    int device = 0;
    bool use_q8_trunk = false;
    // weights (fp32 or Blackwell Q8_G64 trunk)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr, *fc_emb = nullptr, *fc_hid = nullptr;
    gpu::BwMtpQ8Mat q_fc_emb, q_fc_hid;
    Hc ahc, mhc, fhc;
    const float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    gpu::BwMtpQ8Mat q_wq, q_wk, q_wv, q_wo, q_w_ix;
    const float *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;
    gpu::BwMtpQ8Mat q_router, q_sh_g, q_sh_u, q_sh_d;
    gpu::BwMtpShortlistQ4 shortlist_q4;
    int shortlist_q4_rows = 0;
    gpu::BwVheadScratch vhead_sc;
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
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    int K = 2;
    bool use_graphs = true;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host (12 GB cards): the drafter keeps its own device copy of the first emb_rows rows (S8_K); other ids embed as id 0 (only the draft quality suffers)
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_dr = nullptr, *d_pn = nullptr, *d_pos = nullptr, *d_report = nullptr;
    float* d_conf = nullptr;        // [8] the draft head's top-1 probability of each draft of the round (--mtp-conf)
    float* conf_dst = nullptr;       // where the next head pass writes its confidence (nullptr: not computed)
    bool need_conf = false;          // true only when --mtp-conf > 0; false allows lossless bit-plane draft head!
    int* h_report = nullptr;        // pinned
    cudaGraphExec_t gstep[9] = {nullptr}, gref[17] = {nullptr}, gref_t[17] = {nullptr};
    cudaGraphExec_t ground[17] = {nullptr}, ground_t[17] = {nullptr};   // Blackwell 1-graph Zero-Doorbell MTP round (refresh + draft_steps 1..K-1 + pack_report)
    int gstate_ref_t[17] = {0}, gstate_round[17] = {0}, gstate_round_t[17] = {0};
    int tail = 0;                   // --mtp-tail T: refresh only the last T kept rows of a window (0 = all rows, as before)
    float* d_Rtail = nullptr;       // [T][hc*D] the tail rows
    int* d_aux = nullptr;           // [2]: position of the first tail row, rows kept among the T
    int gstate_step[9] = {0}, gstate_ref[17] = {0};

    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err);
    bool draft_step(int j, std::string& err);
    bool run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err);

    void gemv_m(const float* fw, const gpu::BwMtpQ8Mat& qw, int rows, int cols, const float* in, int n, float* out) {
        if (qw.valid()) gpu::bw_mtp_gemv_q8(qw, in, n, out, s);
        else L::gemv_f32(fw, rows, cols, in, n, out, s);
    }
    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        gemv_m(w.down, w.q_down, c.hc_rank, c.hcD(), hn, n, t);
        gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
        gemv_m(w.up, w.q_up, c.hcD(), c.hc_rank, t, n, u);
        gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        if (inject) L::gemv_f32(w.inject, c.hc, c.hcD(), hn, n, raw, s);
    }
    void moe_routed(int n) {
        const int P = n * c.top_k;
        const int grp_min = gpu::rdna23_mtp_on(device) ? 2 : 16;
        if ((n >= grp_min || (n >= 2 && bw::win_group_on(device))) && have_gw) {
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
    // ---- trunk: one fp32 or Blackwell Q8_G64 arena (54 MiB vs 203 MiB, 3.8x smaller & faster!)
    I.use_q8_trunk = bw::mtp_q8_on(device);
    struct Item { std::string name; int64_t numel; float add; const float** dst; int q_rows; int q_cols; gpu::BwMtpQ8Mat* q_dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<Item> items = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1, 0, 0, nullptr}, {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1, 0, 0, nullptr},
        {"mtp.fc_embedding.weight", D * D, 0, &I.fc_emb, (int)D, (int)D, &I.q_fc_emb}, {"mtp.fc_hidden.weight", D * D, 0, &I.fc_hid, (int)D, (int)D, &I.q_fc_hid},
        {a + "hc_norm.weight", HD, 0, &I.ahc.norm, 0, 0, nullptr}, {a + "input_mix_weight_down.weight", R * HD, 0, &I.ahc.down, (int)R, (int)HD, &I.ahc.q_down}, {a + "input_mix_weight_up.weight", R * HD, 0, &I.ahc.up, (int)HD, (int)R, &I.ahc.q_up},
        {a + "block_inject_weight.weight", c.hc * HD, 0, &I.ahc.inject, 0, 0, nullptr},
        {m + "hc_norm.weight", HD, 0, &I.mhc.norm, 0, 0, nullptr}, {m + "input_mix_weight_down.weight", R * HD, 0, &I.mhc.down, (int)R, (int)HD, &I.mhc.q_down}, {m + "input_mix_weight_up.weight", R * HD, 0, &I.mhc.up, (int)HD, (int)R, &I.mhc.q_up},
        {m + "block_inject_weight.weight", c.hc * HD, 0, &I.mhc.inject, 0, 0, nullptr},
        {fh + "hc_norm.weight", HD, 0, &I.fhc.norm, 0, 0, nullptr}, {fh + "input_mix_weight_down.weight", R * HD, 0, &I.fhc.down, (int)R, (int)HD, &I.fhc.q_down}, {fh + "input_mix_weight_up.weight", R * HD, 0, &I.fhc.up, (int)HD, (int)R, &I.fhc.q_up},
        {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, 0, &I.wq, 2 * c.q_dim(), (int)D, &I.q_wq}, {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wk, c.kv_dim(), (int)D, &I.q_wk}, {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wv, c.kv_dim(), (int)D, &I.q_wv},
        {sa + "o_proj.weight", D * c.q_dim(), 0, &I.wo, (int)D, c.q_dim(), &I.q_wo}, {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, 0, &I.w_ix, (c.ix_heads + c.ix_kv_heads) * c.ix_dim, (int)D, &I.q_w_ix},
        {ml + "gate.weight", int64_t(c.n_exp) * D, 0, &I.router, c.n_exp, (int)D, &I.q_router}, {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_g, c.I_shared, (int)D, &I.q_sh_g},
        {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_u, c.I_shared, (int)D, &I.q_sh_u}, {ml + "shared_expert.down_proj.weight", D * c.I_shared, 0, &I.sh_d, (int)D, c.I_shared, &I.q_sh_d},
        {ml + "shared_expert_gate.weight", D, 0, &I.sh_gate, 0, 0, nullptr},
    };
    size_t total = 0;
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    for (const Item& it : items) {
        const bool quant = I.use_q8_trunk && it.q_dst && (it.q_cols % 64 == 0) && it.q_rows > 0;
        total += quant ? gpu::bw_mtp_q8_bytes(it.q_rows, it.q_cols) : al(static_cast<size_t>(it.numel) * 4);
    }
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.warena), total), "cudaMalloc (MTP weights)", err)) return false;
    I.warena_bytes = total;
    size_t at = 0;
    std::vector<float> v;
    for (const Item& it : items) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return false;
        const bool quant = I.use_q8_trunk && it.q_dst && (it.q_cols % 64 == 0) && it.q_rows > 0;
        if (quant) {
            const size_t used = gpu::bw_mtp_quantize_q8_h2d(v.data(), it.q_rows, it.q_cols, reinterpret_cast<uint8_t*>(I.warena) + at, *it.q_dst, err);
            if (!used) return false;
            *it.dst = nullptr;
            at += used;
        } else {
            if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return false;
            *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
            at += al(v.size() * 4);
        }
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
    if (!target.embed.p && !target.h_embed) { err = "MTP: the target has no embed_tokens"; return false; }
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
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    total += asc_b + ast_b + win_b + vb_b + al(HD * 4) + al(96 * 4);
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
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return false; }
    I.Rsel = static_cast<float*>(take(HD * 4));
    {
        int* ip = static_cast<int*>(take(96 * 4));
        I.d_dr = ip; I.d_pn = ip + 8; I.d_pos = ip + 16; I.d_report = ip + 24; I.d_aux = ip + 64; I.d_conf = reinterpret_cast<float*>(ip + 72);
    }
    if (!I.h_report && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 40 * sizeof(int)), "MTP pinned report", err)) return false;
    if (!target.embed.p) {
        const int rows = std::min(c.V, 65536);
        const size_t rb = static_cast<size_t>(c.D / 256) * 262;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows) * rb), "MTP embedding rows", err) ||
            !cu_ok(cudaMemcpy(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice), "MTP embedding rows H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int)), "MTP ids", err))
            return false;
        I.emb_rows = rows;
    }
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
    for (cudaGraphExec_t& g : I.gstep) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.ground) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.ground_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int& v : I.gstate_ref_t) v = 0;
    for (int& v : I.gstate_round) v = 0;
    for (int& v : I.gstate_round_t) v = 0;
    gpu::bw_mtp_free_shortlist_q4(I.shortlist_q4);
    I.shortlist_q4_rows = 0;
    gpu::bw_vhead_scratch_free(I.vhead_sc);
    if (I.d_Rtail) { cudaFree(I.d_Rtail); I.d_Rtail = nullptr; }
    I.tail = 0;
    for (int& v : I.gstate_step) v = 0;
    for (int& v : I.gstate_ref) v = 0;
    if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
    if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
    if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
    if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
    I.emb_rows = 0;
    if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
    I.use_screen = false;
    I.screen_rows = 0;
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

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->expert_bytes + p_->arena_bytes + p_->shortlist_q4.bytes; }
std::string Q4Mtp::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (%s), experts %.0f MiB, scratch + KV %.0f MiB, load %.1f s",
                  p_->warena_bytes / 1048576.0, p_->use_q8_trunk ? "q8_g64" : "fp32",
                  p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0, p_->load_seconds);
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
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller (draft steps: the indexer tail is not advanced)
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, const std::function<void(const char*)>& sec, std::string& err) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(ids_dev, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    L::fwht128(E, Ex, n, D, s);
    rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    gemv_m(fc_emb, q_fc_emb, D, D, en, n, e2);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2
    sec("embed_fc_emb");
    rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    gemv_m(fc_hid, q_fc_hid, D, D, HN, n * c.hc, H2);
    add_bcast_kernel<<<dim3((HD + 255) / 256, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x);
    sec("hc_attn");
    gemv_m(wq, q_wq, 2 * c.q_dim(), D, x, n, pq);
    gemv_m(wk, q_wk, c.kv_dim(), D, x, n, pk);
    gemv_m(wv, q_wv, c.kv_dim(), D, x, n, pv);
    gemv_m(w_ix, q_w_ix, as.ix_width(), D, x, n, pix);
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else {
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err)) return false;
        if (mode == 2 && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err)) return false;
    }
    sec("attn_run");
    gemv_m(wo, q_wo, D, c.q_dim(), po, n, y);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x);
    sec("hc_mlp");
    gemv_m(router, q_router, c.n_exp, D, x, n, rlog);
    gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
    gemv_m(sh_g, q_sh_g, c.I_shared, D, x, n, shg);
    gemv_m(sh_u, q_sh_u, c.I_shared, D, x, n, shu);
    swiglu_kernel<<<(n * c.I_shared + 255) / 256, 256, 0, s>>>(shg, shu, n * c.I_shared, sha);
    gemv_m(sh_d, q_sh_d, D, c.I_shared, sha, n, shy);
    L::gemv_f32(sh_gate, 1, D, x, n, sg, s);
    sec("router_shared");
    L::fwht128(x, xr, n, D, s);
    moe_routed(n);
    sec("moe_routed");
    gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x);
        L::fwht128(x, xlast, 1, D, s);
        if (use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            if (conf_dst) gpu::top1_prob(lg, screen_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, d_tok_out);
        } else if (shortlist_q4.valid() && ((head_rows > 0 && head_rows == shortlist_q4_rows) || (head_rows == 0 && (shortlist_q4_rows == c.V || shortlist_q4.id_map != nullptr)))) {
            // Blackwell GPU-quantized Q4_G64 draft head:
            //   - BPE-frequency + special-token shortlist (49,472 rows = ~51 MiB, ~16x less BW than S8_K, fits 16 GB GPUs, 100% lossless greedy verify)
            //   - Or full 248,320 vocab (258 MiB) / explicit --mtp-vocab prefix shortlist.
            gpu::bw_mtp_shortlist_gemv_q4(shortlist_q4, xlast, lg, s);
            if (conf_dst) gpu::top1_prob(lg, shortlist_q4.rows, conf_dst, s);
            if (shortlist_q4.id_map && shortlist_q4.d_idx) {
                gpu::argmax_rows_q4(lg, 1, shortlist_q4.rows, shortlist_q4.d_idx, 2048, s);
                gather_token_kernel<<<1, 32, 0, s>>>(shortlist_q4.id_map, shortlist_q4.d_idx, d_tok_out);
            } else {
                gpu::argmax_rows_q4(lg, 1, shortlist_q4.rows, d_tok_out, 2048, s);
            }
        } else if (head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            // draft head over the first head_rows token ids only (the packed S8_K rows are contiguous): the lm_head read is the biggest part of a drafter pass
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else if (!conf_dst && tgt->vhead_bp.valid() && vhead_sc.arena != nullptr) {
            // Blackwell lossless Bit-Plane S8_K full-vocab draft head (99.8% pruning)
            gpu::bw_vhead_argmax(tgt->vhead_bp, vhead_sc, xlast, 1, d_tok_out, s);
        } else if (gpu::rdna23_mtp_on(device) && head_rows > 0 && head_rows < c.V && tgt->head.p && tgt->head.code == 8 && (tgt->head.cols & 255) == 0) {
            // STRATA_RDNA23: wire-format S8_K draft head over first head_rows token ids (zero packed VRAM copy)
            gpu::gemv_s8f(tgt->head.p, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            if (conf_dst) gpu::top1_prob(lg, c.V, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
        }
    }
    return true;
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    I.conf_dst = nullptr;
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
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
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok && !cu_ok(cudaMemcpyAsync(next_tok, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
    const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
    sec("head_sync");
    return okf;
}

// ------------------------------------------------------------------------------------------------ graph-based speculative cycle
void Q4Mtp::set_graphs(bool on) { p_->use_graphs = on; }
void Q4Mtp::set_head_rows(int n) { p_->head_rows = n; }
void Q4Mtp::set_need_conf(bool on) { p_->need_conf = on; }

bool Q4Mtp::load_screen(const Q4File& f, std::string& err) {
    Impl& I = *p_;
    const TensorInfo* ti = f.man().find2("top64k_screen_ids_i32");
    const TensorInfo* th = f.man().find2("dfly_screen_head_s4k");
    if (!ti || !th) { err = "the target file has no Section 2 screen head (top64k_screen_ids_i32 / dfly_screen_head_s4k)"; return false; }
    const int rows = static_cast<int>(ti->bytes / 4);
    if (static_cast<uint64_t>(rows) * (I.c.D / 256) * sk_bytes(4) != th->bytes) { err = "screen head: byte count does not match [rows, D] S4_K"; return false; }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_ids), raw.size()), "screen ids", err) || !cu_ok(cudaMemcpy(I.d_screen_ids, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen ids H2D", err) ||
        !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_screen_idx), 8), "screen idx", err))
        return false;
    if (!f.read_tensor(*th, 2, raw, err)) return false;
    if (!cu_ok(cudaMalloc(&I.screen_buf, raw.size()), "screen head", err) || !cu_ok(cudaMemcpy(I.screen_buf, raw.data(), raw.size(), cudaMemcpyHostToDevice), "screen head H2D", err)) return false;
    I.screen.p = static_cast<const uint8_t*>(I.screen_buf);
    I.screen.code = 4;
    I.screen.rows = rows;
    I.screen.cols = I.c.D;
    I.screen_rows = rows;
    I.use_screen = true;
    return true;
}

bool Q4Mtp::spec_init(int K, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::spec_init before init"; return false; }
    if (K < 1 || K > 8) { err = "spec_init: 1 <= K <= 8"; return false; }
    I.K = K;
    // Build Strata-native Blackwell Q4_G64 draft head:
    //   - Default when head_rows == 0 & V == 248,320: BPE merge-order base (0..49151) + Qwen special tokens (151640..151679, 248040..248319)
    //     = 49,472 rows (~51.4 MiB, ~16x less BW than S8_K, fits 16 GB GPUs, 100% lossless greedy verification against full 248K target!).
    //   - Override STRATA_BW_Q4_MTP_BPE=0: full 248,320 vocab (~258 MiB, 3.6x faster than S8_K).
    //   - Explicit --mtp-vocab N: prefix N rows.
    if (bw::mtp_q8_on(I.device) && !I.use_screen && I.tgt && I.tgt->head.p && I.tgt->head.code == 8) {
        const bool use_bpe = (I.head_rows == 0) && bw::mtp_bpe_on(I.device) && (I.c.V == 248320);
        const int want_rows = use_bpe ? (49152 + 40 + 280) : ((I.head_rows > 0 && I.head_rows < I.c.V) ? I.head_rows : I.c.V);
        if (I.shortlist_q4_rows != want_rows || ((I.shortlist_q4.id_map != nullptr) != use_bpe)) {
            size_t freeb = 0, totalb = 0;
            const uint64_t need = static_cast<uint64_t>(want_rows) * static_cast<uint64_t>(I.tgt->head.cols) * 17ull / 32ull +
                                  (use_bpe ? static_cast<uint64_t>(want_rows) * 4ull : 0ull);
            const uint64_t headroom = use_bpe ? (128ull << 20) : (384ull << 20);
            if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess && freeb > need + headroom) {
                std::string serr;
                std::vector<int32_t> id_vec;
                if (use_bpe) {
                    id_vec.reserve(want_rows);
                    for (int id = 0; id < 49152; ++id) id_vec.push_back(id);
                    for (int id = 151640; id < 151680; ++id) id_vec.push_back(id);
                    for (int id = 248040; id < 248320; ++id) id_vec.push_back(id);
                }
                const int32_t* id_ptr = use_bpe ? id_vec.data() : nullptr;
                if (gpu::bw_mtp_build_shortlist_q4(I.tgt->head.p, want_rows, I.tgt->head.cols, I.shortlist_q4, I.s, serr, id_ptr)) {
                    I.shortlist_q4_rows = want_rows;
                    cudaStreamSynchronize(I.s);
                }
            }
        }
    }
    if (bw::vhead_on(I.device) && I.tgt && I.tgt->vhead_bp.valid() && !I.vhead_sc.arena) {
        std::string verr;
        gpu::bw_vhead_scratch_alloc(I.vhead_sc, 1, I.tgt->vhead_bp.V, verr);
    }
    return true;
}

// d1 (host) is the first draft of the next window whose first position is pn; chains the draft steps 2..K from the drafter's Rsel.  drafts[0..K-1] out.
bool Q4Mtp::spec_prime(int pn, int d1, int* drafts, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    const int hp[2] = {pn, d1};
    const float one = 1.0f;   // the first draft's confidence is not computed by the eager step that made it
    if (!cu_ok(cudaMemcpyAsync(I.d_conf, &one, sizeof(float), cudaMemcpyHostToDevice, s), "conf H2D", err)) return false;
    if (!cu_ok(cudaMemcpyAsync(I.d_pn, &hp[0], sizeof(int), cudaMemcpyHostToDevice, s), "pn H2D", err) || !cu_ok(cudaMemcpyAsync(I.d_dr, &hp[1], sizeof(int), cudaMemcpyHostToDevice, s), "d1 H2D", err))
        return false;
    for (int j = 1; j < I.K; ++j)
        if (!I.draft_step(j, err)) return false;
    gpu::pack_report(I.d_pn, I.d_pn, I.d_dr, I.d_conf, I.d_report, s);   // (keep / am slots unused here)
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec_prime", err)) return false;
    for (int j = 0; j < I.K; ++j) drafts[j] = I.h_report[17 + j];
    return true;
}

// draft step j (1-based, j >= 1): Rsel + the token d_dr[j - 1] at position (next window start) - 1 + j -> d_dr[j]; graph-captured after one eager call
bool Q4Mtp::Impl::draft_step(int j, std::string& err) {
    auto launch = [&](cudaStream_t st) -> bool {
        gpu::scalar_sum(d_pos, d_pn, nullptr, j - 1, st);
        attn_win_set_pos_dev(as, win, d_pos, 0, 1, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        conf_dst = need_conf ? (d_conf + j) : nullptr;
        return body(1, Rsel, d_dr + (j - 1), 1, 0, nullptr, d_dr + j, nosec, err);
    };
    return run_graph(gstep[j], gstate_step[j], launch, err);
}

bool Q4Mtp::Impl::run_graph(cudaGraphExec_t& ge, int& state, const std::function<bool(cudaStream_t)>& body_fn, std::string& err) {
    if (state == 0 || !use_graphs) {   // first call: eagerly (kernel warm-up)
        const bool ok = body_fn(s);
        if (ok && use_graphs) state = 1;
        return ok;
    }
    if (state == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "MTP graph begin", err)) return false;
        const bool bok = body_fn(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("MTP graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&ge, g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("MTP graph instantiate: ") + cudaGetErrorString(e); return false; }
        state = 2;
    }
    return cu_ok(cudaGraphLaunch(ge, s), "MTP graph launch", err);
}

bool Q4Mtp::set_tail(int T, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::set_tail before init"; return false; }
    if (T < 0 || T > 8) { err = "--mtp-tail: 0..8"; return false; }
    if (T > 0 && I.d_Rtail == nullptr && !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_Rtail), static_cast<size_t>(8) * I.c.hcD() * sizeof(float)), "MTP tail rows", err)) return false;
    I.tail = T;
    return true;
}

// after eng.spec_launch(window of N = K + 1 tokens): the refresh window with the TRUE residuals of the kept rows (the drafter's KV; draft 1 of the next round from its last
// row), the draft steps 2..K, and the report [keep, argmax rows, drafts] -> rep[16] (host, one sync)
bool Q4Mtp::spec_enqueue_wait(const Q4Engine::SpecDev& sd, int N, int* rep, std::string& err) {
    Impl& I = *p_;
    cudaStream_t s = I.s;
    if (N < 2 || N > 16) { err = "spec: window size out of range (2..16)"; return false; }   // N = K + 1 for MTP windows; host-drafted windows (--lookup) are 2..16 wide
    auto refresh = [&](cudaStream_t st) -> bool {
        gpu::build_refresh_ids(sd.ids, sd.am, sd.keep, N, I.d_ids, st);
        attn_win_set_pos_dev(I.as, I.win, sd.p0, 0, N, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = I.need_conf ? I.d_conf : nullptr;
        if (!I.body(N, sd.R, I.d_ids, 2, 0, sd.keep, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // --mtp-tail T: the last T kept rows only (one drafter pass of T rows however wide the window is; the drafter's KV has gaps where earlier kept rows were not fed)
    auto refresh_tail = [&](cudaStream_t st) -> bool {
        const int HD = I.c.hcD();
        gpu::tail_prep(sd.ids, sd.am, sd.keep, sd.R, N, I.tail, HD, sd.p0, I.d_ids, I.d_Rtail, I.d_aux, st);
        attn_win_set_pos_dev(I.as, I.win, I.d_aux, 0, I.tail, st);
        const std::function<void(const char*)> nosec = [](const char*) {};
        I.conf_dst = I.need_conf ? I.d_conf : nullptr;
        if (!I.body(I.tail, I.d_Rtail, I.d_ids, 2, 0, I.d_aux + 1, I.d_dr, nosec, err)) return false;
        gpu::scalar_sum(I.d_pn, sd.p0, sd.keep, 0, st);   // the next window starts here
        return true;
    };
    // Blackwell Zero-Doorbell 1-Graph MTP Round: fuse refresh + all draft steps 1..K-1 + pack_report into ONE CUDA Graph!
    if (bw::mtp_tree_on(I.device) && I.use_graphs) {
        const bool use_tail = (I.tail > 0 && N > I.tail);
        auto full_round = [&](cudaStream_t st) -> bool {
            if (!(use_tail ? refresh_tail(st) : refresh(st))) return false;
            const std::function<void(const char*)> nosec = [](const char*) {};
            for (int j = 1; j < I.K; ++j) {
                gpu::scalar_sum(I.d_pos, I.d_pn, nullptr, j - 1, st);
                attn_win_set_pos_dev(I.as, I.win, I.d_pos, 0, 1, st);
                I.conf_dst = I.need_conf ? (I.d_conf + j) : nullptr;
                if (!I.body(1, I.Rsel, I.d_dr + (j - 1), 1, 0, nullptr, I.d_dr + j, nosec, err)) return false;
            }
            gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, st);
            return true;
        };
        cudaGraphExec_t& gr = use_tail ? I.ground_t[N] : I.ground[N];
        int& gst = use_tail ? I.gstate_round_t[N] : I.gstate_round[N];
        if (!I.run_graph(gr, gst, full_round, err)) return false;
    } else {
        if (I.tail > 0 && N > I.tail) {
            if (!I.run_graph(I.gref_t[N], I.gstate_ref_t[N], refresh_tail, err)) return false;
        } else if (!I.run_graph(I.gref[N], I.gstate_ref[N], refresh, err)) return false;
        for (int j = 1; j < I.K; ++j)
            if (!I.draft_step(j, err)) return false;
        gpu::pack_report(sd.keep, sd.am, I.d_dr, I.d_conf, I.d_report, s);
    }
    if (!cu_ok(cudaMemcpyAsync(I.h_report, I.d_report, 40 * sizeof(int), cudaMemcpyDeviceToHost, s), "report D2H", err) || !cu_ok(cudaStreamSynchronize(s), "spec round", err)) return false;
    std::memcpy(rep, I.h_report, 40 * sizeof(int));
    return true;
}

// ------------------------------------------------------------------------------------------------ speculative SAMPLING helpers
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d) {
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature); z += d.pr[i]; }
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}
}  // namespace


// ------------------------------------------------------------------------------------------------ the decoder (CLI and serve)
SpecDecoder::SpecDecoder(Q4Engine& e, Q4Mtp& m, int K) : eng_(e), mtp_(m), K_(K) {}

void SpecDecoder::reset() {
    mtp_.reset();
    mtp_pos_ = 0;
}

void SpecDecoder::resume_at(int start) {
    // the drafter's KV pool keeps the old rows of positions < start (dense attention reads them); a gap (a few plain-decoded tokens) only costs draft quality, so nothing is cleared
    if (start == 0) reset();
    else mtp_pos_ = start;
}

bool SpecDecoder::chunk(const int* ids, int n, int done, int next_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = next_tok;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, nullptr, err)) return false;
    mtp_pos_ = done + n;
    return true;
}

bool SpecDecoder::start(const int* ids, int n, int done, int first_tok, std::string& err) {
    std::vector<int> nt(n);
    for (int i = 0; i + 1 < n; ++i) nt[i] = ids[i + 1];
    nt[n - 1] = first_tok;
    int d1 = 0;
    if (!mtp_.step(eng_.streams_dev(), nt.data(), n, done, &d1, err)) return false;
    mtp_pos_ = done + n;
    if (!mtp_.spec_init(K_, err)) return false;
    return mtp_.spec_prime(eng_.pos(), d1, dr_, err);
}

void SpecDecoder::set_lookup(const LookupCfg& cfg, size_t capacity) {
    lk_ = cfg;
    lk_.max_t = std::min(16, std::max(2, lk_.max_t));
    hd_.reset(lk_.enabled() ? new HostDrafter(lk_, capacity) : nullptr);
}

// every window size once: the first window of a size runs eagerly (kernel warm-up), the second captures the graphs, the third launches them
bool SpecDecoder::warm(std::string& err) {
    if (!hd_) return true;
    if (!mtp_.spec_init(K_, err)) return false;
    for (int pass = 0; pass < 3; ++pass) {
        eng_.reset();
        mtp_.reset();
        int rep[40];
        std::vector<int> tmp(16);
        for (int i = 0; i < 16; ++i) tmp[i] = 1000 + 37 * i;
        // a 2-token prefill gives the windows a context; the drafter has no rows (only its warm-up matters)
        int am0 = -1;
        if (!eng_.forward(tmp.data(), 2, 1, nullptr, err, &am0)) return false;
        for (int n = 2; n <= lk_.max_t; ++n) {
            if (!eng_.window_ok(n)) continue;
            if (!eng_.spec_launch(tmp.data(), n, err)) return false;
            if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), n, rep, err)) return false;
            eng_.spec_finish(std::max(1, std::min(rep[0], n)));
        }
    }
    eng_.reset();
    mtp_.reset();
    mtp_pos_ = 0;
    return true;
}

bool SpecDecoder::decode(std::vector<int>& seq, int& made, int limit, const SpecSampling& sp, std::mt19937_64& rng, const std::function<bool(int)>& emit,
                         const std::function<bool()>& cancelled, SpecStats* st, DecodeEnd& end, std::string& err) {
    using clk = std::chrono::steady_clock;
    const int K = K_, V = eng_.vocab();
    const bool sampled = force_host || sp.temperature > 0.0f || sp.has_penalty();
    end = DecodeEnd::Done;
    const bool use_graph = eng_.window_ok(K + 1);
    const bool use_eager = !use_graph && gpu::rdna23_mtp_on(eng_.opt.device) && eng_.eager_spec_ok(K + 1);
    if (!use_graph && !use_eager) { end = DecodeEnd::NeedPlain; return true; }
    const bool host_src = hd_ != nullptr;
    mtp_.set_need_conf(lk_.mtp_tau > 0.0f);
    // Blackwell Stage 9: enable BwGpuSuffixIndex for MTP + Suffix hybrid m=12..16 windows when m16n8k32 verify TC is active!
    const bool gpu_suf_on = !host_src && !sampled && bw::tree16_on(eng_.opt.device) && bw::win_tc_on(eng_.opt.device) && eng_.window_ok(12);
    gpu::BwGpuSuffixIndex gpu_suf;
    if (gpu_suf_on && gpu_suf.init(eng_.opt.max_ctx, eng_.stream())) {
        gpu_suf.ingest_host(seq.data(), static_cast<int>(seq.size()), eng_.stream());
    }
    const int maxN = host_src ? std::max(K + 1, lk_.max_t) : (gpu_suf.d_ring ? std::max(K + 1, 16) : K + 1);
    int win[16], rep[40];
    std::vector<float> win_lg, copy;
    std::vector<int> scratch, hist;
    if (sampled) win_lg.resize(static_cast<size_t>(maxN) * V);
    Dist dist;
    if (host_src) hd_->rebuild(seq);
    auto win_cap_ok = [&](int wn) { return use_graph ? eng_.window_ok(wn) : eng_.eager_spec_ok(wn); };
    while (made < limit) {
        if (cancelled && cancelled()) { gpu_suf.destroy(); end = DecodeEnd::Cancel; return true; }
        if (eng_.pos() + K + 1 > eng_.opt.max_ctx || limit - made < K + 1) { gpu_suf.destroy(); end = DecodeEnd::NeedPlain; return true; }   // no room, or a window could produce tokens beyond the limit (they would be fed for nothing)
        const auto t0 = clk::now();
        win[0] = seq.back();   // the pending token: emitted and counted, not yet fed
        int N = K + 1, src = kSrcMtp;
        if (host_src) {
            hd_->sync(seq);
            const int room = std::min(std::min(maxN, limit - made), eng_.opt.max_ctx - eng_.pos());   // the widest window that cannot overrun the token limit or the context
            int tmp[16], match = 0, s2 = kSrcMtp;
            const int nd = room >= 2 ? hd_->propose(room - 1, tmp, &s2, &match) : 0;
            if (nd >= 1 && (nd >= 2 || !lk_.prefer_mtp_first) && win_cap_ok(nd + 1)) {
                N = nd + 1;
                src = s2;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        } else if (gpu_suf.d_ring) {
            const int room = std::min(std::min(maxN, limit - made), eng_.opt.max_ctx - eng_.pos());
            int32_t tmp[16];
            const int nd = room >= 3 ? gpu_suf.propose_host(std::min(room - 1, 15), tmp, eng_.stream()) : 0;
            if (nd >= std::max(2, K) && eng_.window_ok(nd + 1)) {
                N = nd + 1;
                src = kSrcLookup;
                for (int j = 0; j < nd; ++j) win[1 + j] = tmp[j];
            }
        }
        if (src == kSrcMtp) {
            int use = K;
            if (lk_.mtp_tau > 0.0f) {   // --mtp-conf: only the drafts the draft head is sure enough about (the product of its top-1 probabilities)
                float cum = 1.0f;
                use = 0;
                while (use < K && cum * dconf_[use] >= lk_.mtp_tau) cum *= dconf_[use++];
                use = std::max(1, use);
                N = use + 1;
            }
            for (int j = 0; j < use; ++j) win[1 + j] = dr_[j];
        }
        const int nd = N - 1;
        int keep = 1, next_tok = -1;
        if (use_graph) {
            if (!sampled) {
                if (!eng_.spec_launch(win, N, err)) return false;
                if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
                keep = rep[0];
                if (keep < 1 || keep > N) { err = "spec: bad accepted count " + std::to_string(keep); return false; }
                next_tok = rep[keep];   // the target's token of window row keep - 1
                if (st && src == kSrcMtp) {
                    for (int j = 0; j <= std::min(keep - 1, nd - 1); ++j) st->tried[j]++;
                    for (int j = 0; j < keep - 1; ++j) st->accepted[j]++;
                }
            } else {
                if (!eng_.spec_launch(win, N, err, true)) return false;
                if (!eng_.spec_logits(win_lg.data(), N, err)) return false;
                // lossless acceptance of the greedy drafts (point-mass proposals): draft d at row j is kept with probability p_j(d); a rejection draws from p_j without d; all kept: a bonus from the last row
                hist = seq;   // penalties see the tokens up to the row's input
                for (int j = 0; j < nd; ++j) {
                    make_dist(win_lg.data() + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
                    const int d = win[1 + j];
                    if (st && src == kSrcMtp) st->tried[j]++;
                    const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    if (u < dist.prob_of(d)) {
                        if (st && src == kSrcMtp) st->accepted[j]++;
                        ++keep;
                        hist.push_back(d);
                        continue;
                    }
                    next_tok = dist.draw(rng, d);
                    break;
                }
                if (next_tok < 0) {
                    make_dist(win_lg.data() + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                }
                if (!eng_.spec_commit_keep(keep, next_tok, err)) return false;
                if (!mtp_.spec_enqueue_wait(eng_.spec_dev(), N, rep, err)) return false;
            }
            eng_.spec_finish(keep);
            mtp_pos_ = eng_.pos();
            for (int j = 0; j < K; ++j) { dr_[j] = rep[17 + j]; std::memcpy(&dconf_[j], &rep[25 + j], sizeof(float)); }
        } else {
            const int pos0 = eng_.pos();
            int am[16];
            if (!sampled) {
                if (!eng_.forward_spec(win, N, am, err)) return false;
                int a = 0;
                while (a < nd && am[a] == win[1 + a]) ++a;
                keep = a + 1;
                next_tok = am[a];
                if (st && src == kSrcMtp) {
                    for (int j = 0; j <= std::min(keep - 1, nd - 1); ++j) st->tried[j]++;
                    for (int j = 0; j < keep - 1; ++j) st->accepted[j]++;
                }
            } else {
                if (!eng_.forward_spec_logits(win, N, &win_lg, am, err)) return false;
                hist = seq;
                for (int j = 0; j < nd; ++j) {
                    make_dist(win_lg.data() + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
                    const int d = win[1 + j];
                    if (st && src == kSrcMtp) st->tried[j]++;
                    const double u = std::uniform_real_distribution<double>(0, 1)(rng);
                    if (u < dist.prob_of(d)) {
                        if (st && src == kSrcMtp) st->accepted[j]++;
                        ++keep;
                        hist.push_back(d);
                        continue;
                    }
                    next_tok = dist.draw(rng, d);
                    break;
                }
                if (next_tok < 0) {
                    make_dist(win_lg.data() + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
                    next_tok = dist.draw(rng);
                }
            }
            if (!eng_.spec_commit(keep, err)) return false;
            if (made + keep < limit) {
                int nt[16], d1 = 0;
                for (int i = 0; i + 1 < keep; ++i) nt[i] = win[1 + i];
                nt[keep - 1] = next_tok;
                if (!mtp_.step(eng_.streams_dev(), nt, keep, pos0, &d1, err)) return false;
                mtp_pos_ = eng_.pos();
                dr_[0] = d1;
                if (K > 1 && !mtp_.spec_prime(eng_.pos(), d1, dr_, err)) return false;
                for (int j = 0; j < K; ++j) dconf_[j] = 1.0f;
            } else {
                mtp_pos_ = eng_.pos();
            }
        }
        if (st) {
            ++st->rounds;
            st->verify_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            st->tokens += keep;
            st->width_sum += N;
            st->src_rounds[src]++;
            st->src_drafted[src] += nd;
            st->src_accepted[src] += keep - 1;
            if (src != kSrcMtp) { st->ext_rounds++; st->ext_drafted += nd; st->ext_accepted += keep - 1; }
        }
        // the tokens of this round: the kept drafts, then the new pending one.  All of them are fed / pending in the engine (so they go to seq), emission stops at the limit or when emit says so.
        int produced[17], np = 0;
        for (int j = 0; j < keep - 1; ++j) produced[np++] = win[1 + j];
        produced[np++] = next_tok;
        for (int i = 0; i < np; ++i) seq.push_back(produced[i]);
        if (gpu_suf.d_ring && np > 0) gpu_suf.ingest_host(produced, np, eng_.stream());
        bool stop = false;
        for (int i = 0; i < np; ++i)
            if (!stop && made < limit) {
                ++made;
                if (!emit(produced[i])) stop = true;
            }
        if (stop) { gpu_suf.destroy(); end = DecodeEnd::Stopped; return true; }
    }
    gpu_suf.destroy();
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI loops
bool spec_generate_greedy(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, std::vector<int>& out, SpecStats& st, std::string& err, bool graphs) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    // K up to 8 with the NVIDIA MTP tree (owner/gpu-rtxpro6000) or STRATA_RDNA23 MTP (owner/gpu-rdna23); 3 otherwise, as before
    const int max_k = (bw::mtp_tree_on(eng.opt.device) || gpu::rdna23_mtp_on(eng.opt.device)) ? 8 : 3;
    if (P < 1 || K < 1 || K > max_k) { err = "spec: P >= 1 and 1 <= K <= " + std::to_string(max_k); return false; }
    // Blackwell adaptive confidence-gated MTP boost: when user didn't force --spec 1, expand K -> 4
    // with cumulative confidence threshold tau=0.25 (stops early on hard tokens, hits 4-5 tok/rd on confident spans;
    // 100% greedy bit-identical in EXACT=1 & FAST; kill switch STRATA_BW_Q4_FIXED_SPEC=1).
    bool adaptive_boost = false;
    int eff_K = K;
    if (bw::spec_boost_on(eng.opt.device) && graphs && K >= 2 && K < 4 && eng.window_ok(5)) {
        eff_K = 4;
        adaptive_boost = true;
    }
    st = SpecStats();
    st.K = eff_K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int maxt = eng.opt.max_tokens;
    int cur = -1, d[8] = {0, 0, 0, 0, 0, 0, 0, 0}, am[16];
    // eff_K: the NVIDIA boost above (bw::spec_boost_on); K_eff: that, or the STRATA_RDNA23 depth (never both: CUDA vs HIP cards)
    const bool rdna23_mtp = gpu::rdna23_mtp_on(eng.opt.device);
    int K_eff = eff_K;
    if (rdna23_mtp) {
        if (const char* sk = std::getenv("STRATA_RDNA23_SPEC_K"); sk && sk[0]) K_eff = std::min(8, std::max(1, std::atoi(sk)));
        else if (K_eff == 2 && eng.host_experts() > 0) K_eff = 3;
    }
    if ((graphs && eng.window_ok(K_eff + 1)) || (rdna23_mtp && eng.eager_spec_ok(K_eff + 1))) {
        SpecDecoder dec(eng, mtp, K_eff);
        if (adaptive_boost) {
            LookupCfg lc;
            lc.mtp_tau = 0.25f;
            lc.max_t = eff_K + 1;
            dec.set_lookup(lc, 16);
        }
        if (rdna23_mtp) {
            const char* lk = std::getenv("STRATA_RDNA23_LOOKUP");
            if (!(lk && lk[0] == '0')) {
                LookupCfg lcfg;
                lcfg.min_match = (lk && lk[0]) ? std::max(1, std::atoi(lk)) : 3;
                lcfg.max_t = 9;
                lcfg.warm = false;
                dec.set_lookup(lcfg, static_cast<size_t>(eng.opt.max_ctx) + 4096);
            }
        }
        for (int done = 0; done < P;) {
            const int n = std::min(maxt, P - done);
            const bool last = done + n == P;
            if (!eng.forward(prompt + done, n, last ? 1 : 0, nullptr, err, last ? am : nullptr)) return false;
            if (last) {
                cur = am[0];
                if (!dec.start(prompt + done, n, done, cur, err)) return false;
            } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
                return false;
            }
            done += n;
        }
        const auto t_start = clk::now();
        std::vector<int> seq(prompt, prompt + P);
        seq.push_back(cur);
        out.push_back(cur);
        int made = 1;
        std::mt19937_64 rng(1);
        SpecDecoder::DecodeEnd end;
        if (!dec.decode(seq, made, gen, SpecSampling(), rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
        while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
            int nxt = -1;
            if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
            if (!eng.forward(&seq.back(), 1, 1, nullptr, err, &nxt)) return false;
            seq.push_back(nxt);
            out.push_back(nxt);
            ++made;
        }
        st.emitted = static_cast<long>(out.size());
        st.total_ms = ms(t_start, clk::now());
        return true;
    }
    // eager cycle (forward_spec / spec_commit, the drafter steps on the host): the reference for the graph one
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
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

bool spec_generate_sampled(Q4Engine& eng, Q4Mtp& mtp, const int* prompt, int P, int gen, int K, const SpecSampling& sp, std::vector<int>& out, SpecStats& st, std::string& err) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const int max_k = (bw::mtp_tree_on(eng.opt.device) || gpu::rdna23_mtp_on(eng.opt.device)) ? 8 : 3;
    if (P < 1 || K < 1 || K > max_k) { err = "spec: P >= 1 and 1 <= K <= " + std::to_string(max_k); return false; }
    if (!eng.window_ok(K + 1) && !(gpu::rdna23_mtp_on(eng.opt.device) && eng.eager_spec_ok(K + 1))) { err = "spec sampling needs the window graphs"; return false; }
    st = SpecStats();
    st.K = K;
    out.clear();
    eng.reset();
    mtp.reset();
    const int V = eng.vocab();
    std::mt19937_64 rng(sp.seed ? sp.seed : std::random_device{}());
    std::vector<int> seq(prompt, prompt + P), scratch;
    std::vector<float> lg, copy;
    const int maxt = eng.opt.max_tokens;
    SpecDecoder dec(eng, mtp, K);
    dec.force_host = true;
    int cur = -1;
    Dist dist;
    for (int done = 0; done < P;) {
        const int n = std::min(maxt, P - done);
        const bool last = done + n == P;
        if (!eng.forward(prompt + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) return false;
        if (last) {
            make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
            cur = dist.draw(rng);
            if (!dec.start(prompt + done, n, done, cur, err)) return false;
        } else if (!dec.chunk(prompt + done, n, done, prompt[done + n], err)) {
            return false;
        }
        done += n;
    }
    const auto t_start = clk::now();
    seq.push_back(cur);
    out.push_back(cur);
    int made = 1;
    SpecDecoder::DecodeEnd end;
    if (!dec.decode(seq, made, gen, sp, rng, [&](int t) { out.push_back(t); return true; }, nullptr, &st, end, err)) return false;
    while (end == SpecDecoder::DecodeEnd::NeedPlain && made < gen) {   // the last tokens one at a time
        if (eng.pos() + 1 > eng.opt.max_ctx) { err = "spec: context full"; return false; }
        if (!eng.forward(&seq.back(), 1, 1, &lg, err)) return false;
        make_dist(lg.data(), V, sp, seq, copy, scratch, dist);
        const int nxt = dist.draw(rng);
        seq.push_back(nxt);
        out.push_back(nxt);
        ++made;
    }
    st.emitted = static_cast<long>(out.size());
    st.total_ms = ms(t_start, clk::now());
    return true;
}

}  // namespace strata::q4lite
