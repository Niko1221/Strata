// ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs on NVIDIA GPUs (nc-cuda lane).
//
// What it is: a thin engine over the kernel library of PR #10138 (nc_kernels.cu: GDP, sparse-MQA/DSA, wide residual,
// router, bf16 GEMM) with its own .strata loader (ncx_pack.*) and codec-aware routed experts (ncx_kernels.cu).
// The trunk is decoded once to BF16 on the GPU (S8_K / S6_K + inverse FWHT128); routed experts stay packed in VRAM and
// are decoded on the fly (S2_E8P / S3_K / MXFP4).
//
// Modes:
//   ncx s5check --model PACK                          decode the Section 5 golden vectors on the GPU and compare
//   ncx run     --model PACK --ids 1,2,3 [--gen N]    greedy decode from token ids
//   ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N]   teacher-forced top-64 + lse per position
//   ncx dumptaps --model PACK --ids ... --taps DIR    streams after every block (first 24 tokens), float32
#include "nc_kernels.cuh"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint16_t f2bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)(b >> 16);
    b += 0x7FFFu + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}

namespace {

constexpr int H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
constexpr int GDP_FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048, IDX_TILE = 32;
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f, ROUTED_SCALE = 3.16f;

struct Gdp {
    bf16 *w_in = nullptr, *wo = nullptr, *conv_w = nullptr, *o_norm = nullptr;
    float *A_log = nullptr, *dt_bias = nullptr;
    bf16 *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    float* ssm = nullptr;
};
struct Dsa {
    bf16 *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    bf16 *kc = nullptr, *vc = nullptr, *ikc = nullptr;
};
struct Layer {
    int lid = 0, mixer = 0 /*0 none,1 gdp,2 dsa*/, ffn = 0 /*0 none,1 dense,2 moe*/, moe_slot = -1;
    bf16* attn_norm = nullptr;
    float *a_read = nullptr, *a_write = nullptr, *a_ret = nullptr;
    Gdp gdp;
    Dsa dsa;
    bf16* ffn_norm = nullptr;
    float *f_read = nullptr, *f_write = nullptr, *f_ret = nullptr;
    bf16 *d_w1 = nullptr, *d_w2 = nullptr;
    float* sc_read = nullptr;
    bf16* sc_norm = nullptr;
    bf16* gate = nullptr;
    float* router_bias = nullptr;
    bf16 *down = nullptr, *up = nullptr, *sh_w1 = nullptr, *sh_w2 = nullptr;
};

struct Engine {
    ncx::Pack pack;
    int max_ctx = 8192, Tmax = 512;
    cudaStream_t st = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<Layer> L;
    bf16 *embed = nullptr, *lm_head = nullptr, *final_norm = nullptr, *ones768 = nullptr;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    uint8_t* d_stage = nullptr;
    size_t stage_cap = 0;
    size_t bytes_trunk = 0, bytes_experts = 0, bytes_state = 0;
    int pos = 0;
    std::string taps_dir;

    // scratch
    float* d_streams = nullptr;
    int* d_ids = nullptr;
    bf16 *d_emb = nullptr, *d_normed = nullptr, *d_shortcut = nullptr, *d_mixer = nullptr, *d_ffn_in = nullptr, *d_ffn_out = nullptr,
         *d_shared_out = nullptr, *d_routed_out = nullptr, *d_shared_inter = nullptr, *d_dense_inter = nullptr;
    bf16 *d_gdp_fused = nullptr, *d_gdp_q = nullptr, *d_gdp_k = nullptr, *d_gdp_v = nullptr, *d_gdp_qc = nullptr, *d_gdp_kc = nullptr,
         *d_gdp_vc = nullptr, *d_gdp_gate = nullptr, *d_gdp_decay = nullptr, *d_gdp_beta = nullptr, *d_gdp_o = nullptr, *d_gdp_onorm = nullptr;
    void* d_gdp_wy = nullptr;
    size_t gdp_wy_bytes = 0;
    bf16 *d_dsa_q = nullptr, *d_dsa_k = nullptr, *d_dsa_v = nullptr, *d_dsa_o = nullptr, *d_idx_qin = nullptr, *d_idx_q = nullptr,
         *d_idx_k = nullptr, *d_idx_kn = nullptr, *d_idx_w = nullptr;
    float *d_idx_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    uint32_t* d_idx_topk_scratch = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_router = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    bf16 *d_latent = nullptr, *d_zroute = nullptr, *d_znorm = nullptr;
    ncx::ExpertScratch xs;
    bf16* d_final_h = nullptr;
    float* d_logits = nullptr;
    int logit_rows = 0;

    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = pack.find(n)) return t;
        if (auto* t = pack.find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    void ensure_stage(size_t n) {
        if (n <= stage_cap) return;
        if (d_stage) CK(cudaFree(d_stage));
        CK(cudaMalloc(&d_stage, n));
        stage_cap = n;
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = pack.ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, src, t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, pack.ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    bool load(const std::string& path, int ctx, int tmax);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T);
    void run_dsa(Layer& l, int T);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    double t0 = now_s();
    std::string err;
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (!pack.have_e8p) {
        std::fprintf(stderr, "pack has no sq.e8p_tables\n");
        return false;
    }
    CK(cudaSetDevice(0));
    CK(cudaStreamCreate(&st));
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return false; }
    cublasSetStream(cb, st);
    d_e8p = dalloc<uint8_t>(2048);
    CK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));

    // ---------------- trunk ----------------
    embed = up_bf16("tok_embeddings.weight", VOCAB, H);
    lm_head = up_bf16("output.weight", VOCAB, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    {
        std::vector<uint16_t> ones(LAT, f2bf(1.0f));
        ones768 = dalloc<bf16>(LAT);
        CK(cudaMemcpy(ones768, ones.data(), LAT * 2, cudaMemcpyHostToDevice));
    }
    int moe_slot = 0;
    for (int lid : pack.layer_ids) {
        Layer l;
        l.lid = lid;
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                g.w_in = up_bf16(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                g.wo = up_bf16(p + "attention.wo.weight", H, DG);
                g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                g.A_log = up_f32(p + "attention.decay.A_log", GDP_HEADS);
                g.dt_bias = up_f32(p + "attention.decay.dt_bias", GDP_HEADS);
                g.o_norm = up_bf16(p + "attention.o_norm.weight", 1, DG);
                g.q_conv = dalloc<bf16>((size_t)DQ * 3, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)DK * 3, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                g.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                d.wq = up_bf16(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_bf16(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                d.kc = dalloc<bf16>((size_t)max_ctx * ATT_HD, &bytes_state);
                d.vc = dalloc<bf16>((size_t)max_ctx * ATT_HD, &bytes_state);
                d.ikc = dalloc<bf16>((size_t)max_ctx * IDX_HD, &bytes_state);
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_bf16(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_bf16(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
                l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                l.sh_w1 = up_bf16(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_bf16(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- routed experts: whole Section 4 into VRAM ----------------
    {
        const uint64_t n4 = pack.sec_len[4];
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        const uint8_t* src = pack.map + pack.sec_off[4];
        const size_t CH = 256ull << 20;
        // pageable -> device in chunks, overlapped by a small helper thread pool reading ahead (page cache warm-up)
        std::atomic<uint64_t> warm{0};
        std::thread warmer([&]() {
            volatile uint8_t sink = 0;
            for (uint64_t o = 0; o < n4; o += 2ull << 20) { sink ^= src[o]; warm.store(o); }
            (void)sink;
        });
        for (uint64_t o = 0; o < n4; o += CH) {
            size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
            CK(cudaMemcpy(d_sec4 + o, src + o, n, cudaMemcpyHostToDevice));
        }
        warmer.join();
        std::vector<ncx::ExpDesc> tab(pack.experts.size());
        for (size_t i = 0; i < tab.size(); ++i) {
            const ncx::Expert& x = pack.experts[i];
            tab[i].base = d_sec4 + (x.off - pack.sec_off[4]);
            tab[i].w2off = x.w2off;
            tab[i].c1 = x.c1;
            tab[i].c2 = x.c2;
            // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
            // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
            // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
            uint16_t fl = x.flags;
            if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
            if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
            tab[i].flags = fl;
        }
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts uploaded: %.2f GiB in %.1fs\n", bytes_experts / 1073741824.0, now_s() - t1);
    }

    // ---------------- scratch ----------------
    const size_t T = (size_t)Tmax;
    d_streams = dalloc<float>(T * R * H);
    d_ids = dalloc<int>(T);
    d_emb = dalloc<bf16>(T * H);
    d_normed = dalloc<bf16>(T * H);
    d_shortcut = dalloc<bf16>(T * H);
    d_mixer = dalloc<bf16>(T * H);
    d_ffn_in = dalloc<bf16>(T * H);
    d_ffn_out = dalloc<bf16>(T * H);
    d_shared_out = dalloc<bf16>(T * H);
    d_routed_out = dalloc<bf16>(T * H);
    d_shared_inter = dalloc<bf16>(T * IDIM);
    d_dense_inter = dalloc<bf16>(T * 12288);
    d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
    d_gdp_q = dalloc<bf16>(T * DQ);
    d_gdp_k = dalloc<bf16>(T * DK);
    d_gdp_v = dalloc<bf16>(T * DV);
    d_gdp_qc = dalloc<bf16>(T * DQ);
    d_gdp_kc = dalloc<bf16>(T * DK);
    d_gdp_vc = dalloc<bf16>(T * DV);
    d_gdp_gate = dalloc<bf16>(T * DG);
    d_gdp_decay = dalloc<bf16>(T * DD);
    d_gdp_beta = dalloc<bf16>(T * DB);
    d_gdp_o = dalloc<bf16>(T * DG);
    d_gdp_onorm = dalloc<bf16>(T * DG);
    gdp_wy_bytes = nc_gdp_wy_workspace_bytes(64, GDP_HEADS);
    CK(cudaMalloc(&d_gdp_wy, gdp_wy_bytes));
    d_dsa_q = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_dsa_k = dalloc<bf16>(T * ATT_HD);
    d_dsa_v = dalloc<bf16>(T * ATT_HD);
    d_dsa_o = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
    d_idx_qin = dalloc<bf16>(T * H);
    d_idx_q = dalloc<bf16>(T * IDX_HEADS * IDX_HD);
    d_idx_k = dalloc<bf16>(T * IDX_HD);
    d_idx_kn = dalloc<bf16>(T * IDX_HD);
    d_idx_w = dalloc<bf16>(T * IDX_HEADS);
    d_idx_scores = dalloc<float>((size_t)std::min(Tmax, IDX_TILE) * (size_t)max_ctx);
    d_idx_topk_scratch = dalloc<uint32_t>((size_t)2052 + (size_t)max_ctx);
    d_idx_topk = dalloc<int32_t>(T * DSA_TOPK);
    const size_t split_slots = std::max<size_t>(T, 64);
    d_split_o = dalloc<float>(split_slots * ATT_HEADS * ATT_HD);
    d_split_ml = dalloc<float>(split_slots * ATT_HEADS * 2);
    d_router = dalloc<float>(T * NEXP);
    d_topk_ids = dalloc<int32_t>(T * TOPK);
    d_topk_wts = dalloc<float>(T * TOPK);
    d_latent = dalloc<bf16>(T * LAT);
    d_zroute = dalloc<bf16>(T * LAT);
    d_znorm = dalloc<bf16>(T * LAT);
    xs.zp = dalloc<float>(T * LAT);
    xs.zh = dalloc<float>(T * LAT);
    xs.h = dalloc<float>(T * TOPK * IDIM);
    xs.a = dalloc<float>(T * TOPK * IDIM);
    xs.y = dalloc<float>(T * TOPK * LAT);
    d_final_h = dalloc<bf16>(T * H);
    logit_rows = std::min(Tmax, 128);
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    reset();
    size_t fb = 0, tb = 0;
    cudaMemGetInfo(&fb, &tb);
    std::fprintf(stderr, "[ncx] READY: trunk %.2f GiB + experts %.2f GiB + state %.2f GiB; GPU used %.2f GiB of %.2f GiB; load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, bytes_state / 1073741824.0, (tb - fb) / 1073741824.0,
                 tb / 1073741824.0, now_s() - t0);
    return true;
}

void Engine::reset() {
    pos = 0;
    for (auto& l : L) {
        if (l.mixer == 1) {
            CK(cudaMemsetAsync(l.gdp.q_conv, 0, (size_t)DQ * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.k_conv, 0, (size_t)DK * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.v_conv, 0, (size_t)DV * 3 * 2, st));
            CK(cudaMemsetAsync(l.gdp.ssm, 0, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, st));
        }
    }
    CK(cudaStreamSynchronize(st));
}

void Engine::run_gdp(Layer& l, int T) {
    Gdp& g = l.gdp;
    nc_bf16_linear(cb, d_normed, g.w_in, d_gdp_fused, T, GDP_FUSED, H, st);
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + DQ;
        pv = pk + DK;
        pg = pv + DV;
        pd = pg + DG;
        pb = pd + DD;
    } else {
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, T, st);
    }
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, g.q_conv, g.conv_w, DQ, pk, d_gdp_kc, g.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, d_gdp_vc,
                           g.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st);
    const bool use_wy = (T >= 32);
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm,
                                      d_gdp_o, T, GDP_HEADS, -1e30f, st, false, false)) {
        nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, g.ssm, d_gdp_o, T, GDP_HEADS, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, nullptr, false, false);
    }
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, GDP_HEADS, GDP_V, EPS, st);
    nc_bf16_linear(cb, d_gdp_onorm, g.wo, d_mixer, T, H, DG, st);
}

void Engine::run_dsa(Layer& l, int T) {
    Dsa& d = l.dsa;
    nc_bf16_linear(cb, d_normed, d.wq, d_dsa_q, T, ATT_HEADS * ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wk, d_dsa_k, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.wv, d_dsa_v, T, ATT_HD, H, st);
    nc_bf16_linear(cb, d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H, st);
    nc_kv_cache_append(d_dsa_k, d_dsa_v, d.kc, d.vc, pos, T, ATT_HD, st, NcKvType::BF16);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    nc_idx_k_cache_append(d_idx_kn, d.ikc, pos, T, IDX_HD, st);
    const int32_t* sparse = nullptr;
    if (pos + T > DSA_TOPK) {
        nc_bf16_linear(cb, d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H, st);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        nc_bf16_linear(cb, d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H, st);
        for (int t0 = 0; t0 < T; t0 += IDX_TILE) {
            const int tc = std::min(IDX_TILE, T - t0);
            nc_dsa_indexer_topk(d_idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, d_idx_w + (size_t)t0 * IDX_HEADS, d.ikc, d_idx_scores,
                                d_idx_topk + (size_t)t0 * DSA_TOPK, pos + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                true);
        }
        sparse = d_idx_topk;
    }
    nc_mqa_attention(d_dsa_q, d.kc, d.vc, sparse, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, pos, T, ATT_HEADS, ATT_HD, st, nullptr,
                     NcKvType::BF16, true);
    nc_bf16_linear(cb, d_dsa_o, d.wo, d_mixer, T, H, ATT_HEADS * ATT_HD, st);
}

void Engine::forward(const int* ids, int T) {
    if (T > Tmax || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", T, pos); std::exit(4); }
    CK(cudaMemcpyAsync(d_ids, ids, (size_t)T * 4, cudaMemcpyHostToDevice, st));
    ncx::launch_gather_embed(embed, d_ids, T, H, d_emb, st);
    nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    int bi = 0;
    for (auto& l : L) {
        // shortcut-MoE routed branch reads the PRE-mixer residual
        if (l.ffn == 2) {
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, false, nullptr);
            nc_bf16_linear_f32(cb, d_shortcut, l.gate, d_router, T, NEXP, H, st);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            nc_bf16_linear(cb, d_shortcut, l.down, d_latent, T, LAT, H, st);
            ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                       d_zroute, st);
            nc_rmsnorm_bf16(d_zroute, ones768, d_znorm, T, LAT, EPS, st);
            nc_bf16_linear(cb, d_znorm, l.up, d_routed_out, T, H, LAT, st);
        }
        if (l.mixer) {
            nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, false, nullptr);
            if (l.mixer == 1) run_gdp(l, T);
            else run_dsa(l, T);
            nc_wide_write(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, T, H, R, st, false);
        }
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            nc_bf16_linear(cb, d_ffn_in, l.d_w1, d_dense_inter, T, 12288, H, st);
            nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            nc_bf16_linear(cb, d_dense_inter, l.d_w2, d_ffn_out, T, H, 12288, st);
            nc_wide_write(d_streams, d_ffn_out, nullptr, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
        } else if (l.ffn == 2) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, false, nullptr);
            nc_bf16_linear(cb, d_ffn_in, l.sh_w1, d_shared_inter, T, IDIM, H, st);
            nc_clamped_relu2_inplace(d_shared_inter, (int64_t)T * IDIM, CLAMP, st);
            nc_bf16_linear(cb, d_shared_inter, l.sh_w2, d_shared_out, T, H, IDIM, st);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, false);
        }
        if (!taps_dir.empty() && pos == 0) {
            const int nt = std::min(T, 24);
            std::vector<float> h((size_t)nt * R * H);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), d_streams, h.size() * 4, cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/block_%02d.bin", taps_dir.c_str(), bi);
            FILE* f = std::fopen(fn, "wb");
            if (f) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
        }
        ++bi;
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error after block %d (lid %d): %s\n", bi - 1, l.lid, cudaGetErrorString(e)); std::exit(5); }
    }
    nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, false, nullptr);
    pos += T;
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    nc_bf16_linear_f32(cb, d_final_h + (size_t)row0 * H, lm_head, d_logits, n, VOCAB, H, st);
}

// ---------------------------------------------------------------------------------------------
void top64(const float* row, int* ids, float* vals, float* lse) {
    static thread_local std::vector<int> idx;
    idx.resize(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::sort(idx.begin(), idx.begin() + 64, [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int i = 0; i < 64; ++i) { ids[i] = idx[i]; vals[i] = row[idx[i]]; }
    double m = vals[0], s = 0;
    for (int i = 0; i < VOCAB; ++i) s += std::exp((double)row[i] - m);
    *lse = (float)(m + std::log(s));
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

int cmd_s5check(const std::string& model) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CK(cudaSetDevice(0));
    uint8_t* d_e8p = nullptr;
    CK(cudaMalloc(&d_e8p, 2048));
    if (pk.have_e8p) CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    if (pk.s5.empty()) { std::printf("no Section 5 records\n"); return 1; }
    const float* x = (const float*)(pk.s5_blob + pk.s5_x_off);
    int bad = 0;
    for (auto& r : pk.s5) {
        const int n = r.n_elems;
        uint8_t* d_enc = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_enc, r.enc_bytes));
        CK(cudaMalloc(&d_out, (size_t)n * 4));
        CK(cudaMemcpy(d_enc, pk.s5_blob + r.enc_off, r.enc_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(r.code_id, d_enc, 1, n, false, d_e8p, d_out, 0);
        std::vector<float> dec((size_t)n);
        CK(cudaMemcpy(dec.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const uint16_t* ref16 = (const uint16_t*)(pk.s5_blob + r.dec_off);
        double maxd = 0, maxref = 0;
        for (int i = 0; i < n; ++i) {
            // fp16 -> float
            uint16_t h = ref16[i];
            uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
            if (e == 0) { float f = std::ldexp((float)m, -24); std::memcpy(&bits, &f, 4); bits |= sgn; }
            else bits = sgn | ((e + 112) << 23) | (m << 13);
            float rf;
            std::memcpy(&rf, &bits, 4);
            maxd = std::max(maxd, (double)std::fabs(rf - dec[(size_t)i]));
            maxref = std::max(maxref, (double)std::fabs(rf));
        }
        double dot = 0, doth = 0;
        std::vector<float> xh(x, x + n);
        for (int cb2 = 0; cb2 < n; cb2 += 128) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        float u = xh[cb2 + i + j], v = xh[cb2 + i + j + len];
                        xh[cb2 + i + j] = u + v;
                        xh[cb2 + i + j + len] = u - v;
                    }
            for (int i = 0; i < 128; ++i) xh[cb2 + i] *= 0.08838834764831845f;
        }
        for (int i = 0; i < n; ++i) { dot += (double)dec[(size_t)i] * x[i]; doth += (double)dec[(size_t)i] * xh[(size_t)i]; }
        const bool ok = maxd <= 2e-3 * std::max(1.0, maxref) && std::fabs(dot - r.dot_f32) < 5e-3 && std::fabs(doth - r.dot_fwht) < 5e-3;
        std::printf("%-7s code=%d n=%d max|dec-ref16|=%.3e (max|ref|=%.3f) dot=%.5f (want %.5f) dot_fwht=%.5f (want %.5f) %s\n", r.code.c_str(),
                    r.code_id, n, maxd, maxref, dot, r.dot_f32, doth, r.dot_fwht, ok ? "OK" : "MISMATCH");
        if (!ok) ++bad;
        cudaFree(d_enc);
        cudaFree(d_out);
    }
    std::printf("s5check: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n"); return 1; }
    std::string cmd = argv[1], model, ids_s, prompts, out, taps;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = 512, first = 0;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--model") model = nx();
        else if (a == "--ids") ids_s = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") out = nx();
        else if (a == "--taps") taps = nx();
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str());
        else if (a == "--tmax") tmax = std::atoi(nx().c_str());
    }
    if (cmd == "s5check") return cmd_s5check(model);
    Engine e;
    e.taps_dir = taps;
    if (!e.load(model, ctx, tmax)) return 1;
    if (cmd == "gen") {
        // gen --prompts prompts.json --first-prompt A --max-prompts N --gen G : greedy continuation of the rendered prompts
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<float> row(VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            e.reset();
            double t0 = now_s();
            for (size_t o = 0; o < ids.size(); o += (size_t)tmax) {
                int T = (int)std::min<size_t>((size_t)tmax, ids.size() - o);
                e.forward(ids.data() + o, T);
                if (o + T == ids.size()) {
                    e.logits(T - 1, 1);
                    CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                }
            }
            double t1 = now_s();
            int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            std::vector<int> outv;
            for (int g = 0; g < gen; ++g) {
                outv.push_back(last);
                if (last == 2) break;  // </s>
                e.forward(&last, 1);
                e.logits(0, 1);
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
                last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            }
            double t2 = now_s();
            std::printf("GEN %s prefill %zu tok %.3fs | decode %zu tok %.3fs (%.1f tok/s) :", id.c_str(), ids.size(), t1 - t0, outv.size(), t2 - t1,
                        outv.size() / std::max(1e-9, t2 - t1));
            for (int t : outv) std::printf(" %d", t);
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    if (cmd == "run" || cmd == "dumptaps") {
        std::vector<int> ids = parse_ids(ids_s);
        double t0 = now_s();
        std::vector<float> row(VOCAB);
        int last = 0;
        for (size_t o = 0; o < ids.size(); o += (size_t)tmax) {
            int T = (int)std::min<size_t>((size_t)tmax, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) {
                e.logits(T - 1, 1);
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        double t1 = now_s();
        std::printf("prefill %zu tokens: %.3fs (%.1f tok/s)\n", ids.size(), t1 - t0, ids.size() / (t1 - t0));
        std::printf("gen:");
        double tg = now_s();
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            std::fflush(stdout);
            e.forward(&last, 1);
            e.logits(0, 1);
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        }
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", gen, now_s() - tg, gen / (now_s() - tg));
        else std::printf(" %d\n", last);
        return 0;
    }
    if (cmd == "golden") {
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::string mkdir = "mkdir -p '" + out + "'";
        if (std::system(mkdir.c_str()) != 0) return 1;
        std::vector<float> host((size_t)e.logit_rows * VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            double t0 = now_s();
            e.reset();
            const int n = (int)ids.size();
            std::vector<int> tids((size_t)n * 64);
            std::vector<float> tvals((size_t)n * 64), tlse((size_t)n);
            for (int o = 0; o < n; o += tmax) {
                const int T = std::min(tmax, n - o);
                e.forward(ids.data() + o, T);
                for (int r0 = 0; r0 < T; r0 += e.logit_rows) {
                    const int m = std::min(e.logit_rows, T - r0);
                    e.logits(r0, m);
                    CK(cudaMemcpy(host.data(), e.d_logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
                    std::vector<std::thread> th;
                    const int nth = 16;
                    for (int t = 0; t < nth; ++t)
                        th.emplace_back([&, t]() {
                            for (int r = t; r < m; r += nth) {
                                const int gi = o + r0 + r;
                                top64(host.data() + (size_t)r * VOCAB, &tids[(size_t)gi * 64], &tvals[(size_t)gi * 64], &tlse[(size_t)gi]);
                            }
                        });
                    for (auto& x : th) x.join();
                }
            }
            std::string fn = out + "/" + id + ".bin";
            FILE* fo = std::fopen(fn.c_str(), "wb");
            std::fwrite(&n, 4, 1, fo);
            for (int p = 0; p < n; ++p) {
                std::fwrite(&tlse[(size_t)p], 4, 1, fo);
                std::fwrite(&tids[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tvals[(size_t)p * 64], 4, 64, fo);
            }
            std::fclose(fo);
            std::fprintf(stderr, "[golden] %s: %d positions in %.1fs -> %s\n", id.c_str(), n, now_s() - t0, fn.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
