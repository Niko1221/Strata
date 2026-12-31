// ncsy_mtp.cpp - Cleanroom Fast Partial-MTP (DMTP-5) engine for ncsy (Intel SYCL).
#include "ncsy_mtp.hpp"
#include "ncsy_engine.hpp"
#include "../../ncx/ncx_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <thread>

namespace ncsy {

namespace sx = sycl::ext::oneapi::experimental;

struct MtpState::Graphs {
    std::optional<sx::command_graph<sx::graph_state::executable>> g_step0;
    std::optional<sx::command_graph<sx::graph_state::executable>> g_chain_ab;
    std::optional<sx::command_graph<sx::graph_state::executable>> g_chain_ba;
    std::optional<sx::command_graph<sx::graph_state::executable>> g_tail[2];  // chained tail after step0: 1 step (d=2) or 2 steps (d=2..3) in ONE graph!
};

MtpState::MtpState() : graphs(std::make_unique<Graphs>()) {}
MtpState::~MtpState() = default;

namespace {

// Repack wire S8_K [N, K] into C_S8R (int8 [N][K] + fp16 group scales [N][K/64])
void repack_s8k_mtp(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    int8_t* wq = reinterpret_cast<int8_t*>(dst);
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * K);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 262;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * K + static_cast<size_t>(i) * 256, bp + 6, 256);
                    for (int g = 0; g < 4; ++g) {
                        const float eff = D * div255(bp[2 + g]);
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff));
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

// Split wire S8_K [N, 2*H] directly into two C_S8R matrices W_e [N, H] and W_h [N, H]
void repack_s8k_split(const uint8_t* src, int N, int H, uint8_t* dst_e, uint8_t* dst_h) {
    const int nsb_h = H >> 8;
    const int nsb2 = nsb_h * 2;
    int8_t* qe = reinterpret_cast<int8_t*>(dst_e);
    uint16_t* se = reinterpret_cast<uint16_t*>(dst_e + static_cast<size_t>(N) * H);
    int8_t* qh = reinterpret_cast<int8_t*>(dst_h);
    uint16_t* sh = reinterpret_cast<uint16_t*>(dst_h + static_cast<size_t>(N) * H);
    for (int n = 0; n < N; ++n) {
        for (int i = 0; i < nsb_h; ++i) {
            const uint8_t* bpe = src + (static_cast<size_t>(n) * nsb2 + i) * 262;
            const float De = rd_half(bpe);
            std::memcpy(qe + static_cast<size_t>(n) * H + static_cast<size_t>(i) * 256, bpe + 6, 256);
            for (int g = 0; g < 4; ++g)
                se[static_cast<size_t>(n) * (H >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(De * div255(bpe[2 + g])));

            const uint8_t* bph = src + (static_cast<size_t>(n) * nsb2 + nsb_h + i) * 262;
            const float Dh = rd_half(bph);
            std::memcpy(qh + static_cast<size_t>(n) * H + static_cast<size_t>(i) * 256, bph + 6, 256);
            for (int g = 0; g < 4; ++g)
                sh[static_cast<size_t>(n) * (H >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(Dh * div255(bph[2 + g])));
        }
    }
}

MtpLinear upload_mtp_lin(Engine& E, const ncx::Pack& pk, const std::string& name) {
    const ncx::Tensor* pt = pk.find(name);
    if (!pt) throw std::runtime_error("dmtp5 missing tensor " + name);
    MtpLinear ml;
    ml.rows = static_cast<int>(pt->rows());
    ml.cols = static_cast<int>(pt->cols());
    ml.fwht = pt->fwht;
    const uint8_t* src = pk.ptr(*pt);
    if (pt->code == ncx::C_S8_K && (ml.cols % 256) == 0) {
        ml.code = C_S8R;
        const size_t nb = mat_bytes(C_S8R, static_cast<size_t>(ml.rows), static_cast<size_t>(ml.cols));
        std::vector<uint8_t> tmp(nb);
        repack_s8k_mtp(src, ml.rows, ml.cols, tmp.data());
        ml.dev = E.dalloc<uint8_t>(nb);
        E.q.memcpy(ml.dev, tmp.data(), nb).wait();
    } else {
        ml.code = code_of(pt->fmt);
        ml.dev = E.dalloc<uint8_t>(pt->bytes);
        E.q.memcpy(ml.dev, src, pt->bytes).wait();
    }
    return ml;
}

float* upload_mtp_f32(Engine& E, const ncx::Pack& pk, const std::string& name) {
    const ncx::Tensor* pt = pk.find(name);
    if (!pt) throw std::runtime_error("dmtp5 missing tensor " + name);
    const size_t n = static_cast<size_t>(pt->numel());
    float* d = E.dalloc<float>(n);
    if (pt->code == ncx::C_F32) {
        E.q.memcpy(d, pk.ptr(*pt), n * 4).wait();
    } else if (pt->code == ncx::C_BF16) {
        std::vector<float> tmp(n);
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(pk.ptr(*pt));
        for (size_t i = 0; i < n; ++i) tmp[i] = bf16f(bp[i]);
        E.q.memcpy(d, tmp.data(), n * 4).wait();
    } else {
        throw std::runtime_error("dmtp5 unsupported norm format for " + name);
    }
    return d;
}

// Single-row (N=1) MTP step body — 100% capturable by SYCL command_graph!
// When `use_gpu_emb` is true, embeds directly from `te.dev` (if non-null) or `m.d_draft_emb` using device index `d_emb_idx`.
void mtp_step_body(Engine& E, const float* h_in, float* h_out, MtpProxyResult* d_out,
                   bool use_gpu_emb = false, const int32_t* d_emb_idx = nullptr) {
    MtpState& m = E.mtp;
    const int D = E.D;
    const Tensor& te = E.T("tok_embeddings.weight");
    const Tensor& lm = E.T("output.weight");

    if (use_gpu_emb && d_emb_idx != nullptr) {
        const uint8_t* emb_tbl = te.dev ? te.dev : m.d_draft_emb;
        embed_rows(E.q, te.code, emb_tbl, d_emb_idx, m.emb, 1, D, E.e8p);
    } else if (te.dev) {
        embed_rows(E.q, te.code, te.dev, m.tok_d, m.emb, 1, D, E.e8p);
    } else {
        embed_rows(E.q, te.code, m.emb_raw_d, nullptr, m.emb, 1, D, E.e8p);
    }
    if (te.fwht) fwht128(E.q, m.emb, static_cast<size_t>(D / 128));

    // Split W_e / W_h: u0 = W_e(norm_e(emb)) + W_h(norm_h(h_in))
    rms_rows(E.q, m.emb, m.norm_e, m.pe, 1, D, 1e-5f);
    if (m.lin_e.fwht) fwht128(E.q, m.pe, static_cast<size_t>(D / 128));
    gemv(E.q, m.lin_e.code, m.lin_e.dev, D, D, m.pe, m.u0_e, 1, E.e8p);

    rms_rows(E.q, h_in, m.norm_h, m.ph, 1, D, 1e-5f);
    if (m.lin_h.fwht) fwht128(E.q, m.ph, static_cast<size_t>(D / 128));
    gemv(E.q, m.lin_h.code, m.lin_h.dev, D, D, m.ph, m.u0, 1, E.e8p);
    add_inplace(E.q, m.u0, m.u0_e, static_cast<size_t>(D));

    // Indexer-free bounded INT8 NoPE 16:1 MQA ring attention
    rms_rows(E.q, m.u0, m.attn_norm, m.x_attn, 1, D, 1e-5f);
    if (m.wq.fwht) fwht128(E.q, m.x_attn, static_cast<size_t>(D / 128));
    gemv(E.q, m.wk.code, m.wk.dev, 256, D, m.x_attn, m.k_buf, 1, E.e8p);
    gemv(E.q, m.wv.code, m.wv.dev, 256, D, m.x_attn, m.v_buf, 1, E.e8p);
    mtp_kv_ring_append_i8(E.q, m.k_buf, m.v_buf, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, m.d_ring_meta, 0, 1, m.W_mtp);
    gemv(E.q, m.wq.code, m.wq.dev, 4096, D, m.x_attn, m.q_buf, 1, E.e8p);
    mtp_mqa_ring_i8(E.q, m.q_buf, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, m.d_ring_meta, 0, 0, 1, m.W_mtp, 16, m.split_o, m.split_ml, m.attn_o);
    if (m.wo.fwht) fwht128(E.q, m.attn_o, 4096 / 128);
    gemv(E.q, m.wo.code, m.wo.dev, D, 4096, m.attn_o, m.mixer, 1, E.e8p);
    add_out(E.q, m.u1, m.u0, m.mixer, static_cast<size_t>(D));

    // ShortcutMoE: Hot-64 MXFP4 experts (top-6 resident-masked router, zero FWHT)
    rms_rows(E.q, m.u0, m.sc_norm, m.x_sc, 1, D, 1e-5f);
    gemv(E.q, m.gate.code, m.gate.dev, 512, D, m.x_sc, m.glog, 1, E.e8p);
    mtp_router_topk(E.q, m.glog, m.router_bias, m.d_res_mask, m.idx_d, m.wts, 1, m.topk, 3.16f);
    if (m.down.fwht) fwht128(E.q, m.x_sc, static_cast<size_t>(D / 128));
    gemv(E.q, m.down.code, m.down.dev, 768, D, m.x_sc, m.zin, 1, E.e8p);
    mtp_prep_items(E.q, m.idx_d, m.d_exp, m.items_d, m.zin, m.h_exp, m.eo, m.topk);
    if (m.bmg_mx4) mx4_experts<4096, 2>(E.q, m.items_d, m.topk);
    else gemv_multi(E.q, m.items_d, m.topk, 4096, 768, E.e8p);
    relu2(E.q, m.h_exp, static_cast<size_t>(m.topk) * 4096);
    if (m.bmg_mx4) mx4_experts<768, 4>(E.q, m.items_d + m.topk, m.topk);
    else gemv_multi(E.q, m.items_d + m.topk, m.topk, 768, 4096, E.e8p);
    mtp_combine_rms(E.q, m.eo, m.wts, m.zn, 1, m.topk, 1e-5f);
    if (m.up.fwht) fwht128(E.q, m.zn, 768 / 128);
    gemv(E.q, m.up.code, m.up.dev, D, 768, m.zn, m.routed_out, 1, E.e8p);

    // Shared expert
    rms_rows(E.q, m.u1, m.ffn_norm, m.x_ffn, 1, D, 1e-5f);
    if (m.sh_w1.fwht) fwht128(E.q, m.x_ffn, static_cast<size_t>(D / 128));
    gemv(E.q, m.sh_w1.code, m.sh_w1.dev, 4096, D, m.x_ffn, m.sh_h, 1, E.e8p);
    relu2(E.q, m.sh_h, 4096);
    if (m.sh_w2.fwht) fwht128(E.q, m.sh_h, 4096 / 128);
    gemv(E.q, m.sh_w2.code, m.sh_w2.dev, D, 4096, m.sh_h, m.sh_out, 1, E.e8p);

    // Fused 3-way residual + norm_out + 15.5 MiB 2-bit proxy draft head + top-64 exact rescore
    mtp_res3_rmsnorm(E.q, m.u1, m.sh_out, m.routed_out, m.norm_out, h_out, 1, D, 1e-5f);
    mtp_proxy_head(E.q, h_out, lm.fwht, lm.code, lm.dev, E.V, m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales,
                   MtpState::PROXY_TILES, m.d_proxy_xrot, m.d_proxy_act, m.d_proxy_tm, m.d_proxy_tz,
                   m.d_proxy_cval, m.d_proxy_crow, d_out, E.iq_tbl.iq3s_grid);
}

}  // namespace

bool mtp_load(Engine& E, const std::string& dmtp5_path) {
    MtpState& m = E.mtp;
    ncx::Pack pk;
    std::string err;
    if (!pk.open(dmtp5_path, err)) { std::fprintf(stderr, "[ncsy] dmtp5 open failed: %s\n", err.c_str()); return false; }
    if (!pk.read_sec1(err)) { std::fprintf(stderr, "[ncsy] dmtp5 read sec1 failed: %s\n", err.c_str()); return false; }
    const double t0 = now_s();
    const size_t tracked0 = E.tracked_bytes;

    // When the base model is GGUF (no sq.e8p_tables), populate E.e8p from the DMTP-5 pack if present
    if (pk.have_e8p && !E.has_e8p && E.e8p) {
        E.q.memcpy(E.e8p, pk.e8p, 2048).wait();
        E.has_e8p = true;
    }

    // Grab optional draft32k_ids_i32 from DMTP-5 pack Section 2 before closing pk (fallback for GGUF base models)
    std::vector<int32_t> mtp_ids32k;
    {
        const ncx::Json* lay = pk.manifest.get("section2_layout");
        const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
        if (ji && pk.map && pk.sec_off[2] > 0) {
            const uint64_t off_rel = static_cast<uint64_t>(ji->get("offset")->i64());
            if (pk.sec_off[2] + off_rel + 32768ull * 4 <= pk.size) {
                mtp_ids32k.resize(32768);
                std::memcpy(mtp_ids32k.data(), pk.map + pk.sec_off[2] + off_rel, 32768 * 4);
            }
        }
    }

    if (const char* v = std::getenv("NCSY_MTP_TOPK")) m.topk = std::max(1, std::min(10, std::atoi(v)));
    if (const char* v = std::getenv("NCSY_MTP_DEPTH")) m.max_depth = std::max(1, std::min(3, std::atoi(v)));
    if (const char* v = std::getenv("NCSY_MTP_DCUT")) m.dcut = static_cast<float>(std::atof(v));
    if (const char* v = std::getenv("NCSY_SPEC_MTPGATE")) {
        m.mtp_gate = std::atof(v);
        m.mtp_gate_sampled = m.mtp_gate;
    }
    if (const char* v = std::getenv("NCSY_SPEC_PROBE")) m.mtp_probe_every = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NCSY_SPEC_MARGIN")) m.margin = std::atof(v);
    if (E.o.mtp_depth > 0) m.max_depth = std::max(1, std::min(3, E.o.mtp_depth));
    if (E.o.dcut >= 0.f) m.dcut = E.o.dcut;
    m.graph_on = std::getenv("NCSY_MTP_NO_GRAPH") == nullptr;

    const int D = E.D;
    m.norm_e = upload_mtp_f32(E, pk, "mtp_norm_e.weight");
    m.norm_h = upload_mtp_f32(E, pk, "mtp_norm_h.weight");
    m.norm_out = upload_mtp_f32(E, pk, "mtp_norm.weight");

    // Split mtp_linear [3072, 6144] S8_K directly into W_e [3072, 3072] + W_h [3072, 3072] C_S8R (zero extra VRAM)
    {
        const ncx::Tensor* plin = pk.find("mtp_linear.weight");
        if (!plin || plin->code != ncx::C_S8_K) { std::fprintf(stderr, "[ncsy] dmtp5 expects S8_K mtp_linear.weight\n"); return false; }
        const size_t nb = mat_bytes(C_S8R, static_cast<size_t>(D), static_cast<size_t>(D));
        std::vector<uint8_t> te_buf(nb), th_buf(nb);
        repack_s8k_split(pk.ptr(*plin), D, D, te_buf.data(), th_buf.data());
        m.lin_e = MtpLinear{E.dalloc<uint8_t>(nb), C_S8R, D, D, plin->fwht};
        m.lin_h = MtpLinear{E.dalloc<uint8_t>(nb), C_S8R, D, D, plin->fwht};
        E.q.memcpy(m.lin_e.dev, te_buf.data(), nb);
        E.q.memcpy(m.lin_h.dev, th_buf.data(), nb).wait();
    }

    const std::string p = "mtp_layers.0.";
    m.attn_norm = upload_mtp_f32(E, pk, p + "attention_norm.weight");
    m.wq = upload_mtp_lin(E, pk, p + "attention.wq.weight");
    m.wk = upload_mtp_lin(E, pk, p + "attention.wk.weight");
    m.wv = upload_mtp_lin(E, pk, p + "attention.wv.weight");
    m.wo = upload_mtp_lin(E, pk, p + "attention.wo.weight");
    // Indexer-free: skip all 7 attention.indexer.* tensors; allocate 8K symmetric-INT8 NoPE KV ring (~4.1 MiB)
    m.kc_i8 = E.dalloc<int8_t>(static_cast<size_t>(m.W_mtp) * 256);
    m.vc_i8 = E.dalloc<int8_t>(static_cast<size_t>(m.W_mtp) * 256);
    m.ks_f32 = E.dalloc<float>(static_cast<size_t>(m.W_mtp));
    m.vs_f32 = E.dalloc<float>(static_cast<size_t>(m.W_mtp));
    m.d_ring_meta = E.dalloc<MtpRingMeta>(1);
    m.h_ring_meta = static_cast<MtpRingMeta*>(sycl::malloc_host(sizeof(MtpRingMeta), E.q));
    m.split_o = E.dalloc<float>(static_cast<size_t>(32) * 16 * 256);
    m.split_ml = E.dalloc<float>(static_cast<size_t>(32) * 16 * 2);

    m.ffn_norm = upload_mtp_f32(E, pk, p + "ffn_norm.weight");
    m.sc_norm = upload_mtp_f32(E, pk, p + "shortcut_moe_pre_norm.weight");
    m.gate = upload_mtp_lin(E, pk, p + "gate.weight");
    m.router_bias = upload_mtp_f32(E, pk, p + "router_biases");
    m.down = upload_mtp_lin(E, pk, p + "routed_expert_down_proj.weight");
    m.up = upload_mtp_lin(E, pk, p + "routed_expert_up_proj.weight");
    m.sh_w1 = upload_mtp_lin(E, pk, p + "shared_experts.w1.weight");
    m.sh_w2 = upload_mtp_lin(E, pk, p + "shared_experts.w2.weight");

    // Hot-64 MXFP4-only MTP experts (~204 MiB instead of 939 MiB, zero S2_E8P / FWHT!)
    size_t mtp_exp_bytes = 0;
    int n_loaded_exp = 0;
    {
        if (pk.experts.size() != 512) { std::fprintf(stderr, "[ncsy] dmtp5 expected 512 experts, found %zu\n", pk.experts.size()); return false; }
        std::vector<int> keep;
        for (int i = 0; i < 512 && static_cast<int>(keep.size()) < m.hot_experts; ++i) {
            if (pk.experts[static_cast<size_t>(i)].c1 == ncx::C_MXFP4 && pk.experts[static_cast<size_t>(i)].c2 == ncx::C_MXFP4) keep.push_back(i);
        }
        size_t tot = 0;
        std::vector<size_t> offs(keep.size());
        for (size_t k = 0; k < keep.size(); ++k) {
            offs[k] = tot;
            tot += (static_cast<size_t>(pk.experts[static_cast<size_t>(keep[k])].bytes) + 255u) & ~static_cast<size_t>(255u);
        }
        m.d_sec4 = E.dalloc<uint8_t>(tot);
        mtp_exp_bytes = tot;
        std::vector<ExpDev> tab(512, ExpDev{});
        std::vector<uint8_t> h_mask(512, 0);
        std::vector<uint8_t> hb;
        for (size_t k = 0; k < keep.size(); ++k) {
            const int e = keep[k];
            const ncx::Expert& x = pk.experts[static_cast<size_t>(e)];
            constexpr size_t matrix = 4096u * 768u / 32u * 17u;
            if ((x.w2off & 7u) || x.w2off < matrix || x.w2off > x.bytes || x.bytes - x.w2off < matrix)
                m.bmg_mx4 = false;
            hb.resize(x.bytes);
            if (!pk.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "[ncsy] dmtp5 hot expert read failed\n"); return false; }
            E.q.memcpy(m.d_sec4 + offs[k], hb.data(), x.bytes).wait();
            tab[static_cast<size_t>(e)] = ExpDev{m.d_sec4 + offs[k], x.w2off, x.c1, x.c2, 0, 0, 1, 0, 0};
            h_mask[static_cast<size_t>(e)] = 1;
        }
        n_loaded_exp = static_cast<int>(keep.size());
        if (n_loaded_exp < m.topk) m.bmg_mx4 = false;
        m.d_res_mask = E.dalloc<uint8_t>(512);
        m.d_exp = E.dalloc<ExpDev>(512);
        E.q.memcpy(m.d_res_mask, h_mask.data(), 512);
        E.q.memcpy(m.d_exp, tab.data(), 512 * sizeof(ExpDev)).wait();
    }
    pk.release_sec1();
    pk.close();

    // Build 15.47 MiB 2-bit unshrunk proxy draft head (16,384 Base + 512 Dynamic Context) directly from target output.weight!
    {
        const Tensor& lm = E.T("output.weight");
        const bool lm_ok = (lm.code == C_S8R || lm.code == C_S4R ||
                            lm.code == C_R4_IQ3S || lm.code == C_SOA_IQ3_S ||
                            lm.code == C_SOA_IQ4_XS || lm.code == C_SOA_Q4_K || lm.code == C_SOA_Q8_0);
        if (!lm_ok) {
            std::fprintf(stderr, "[ncsy] dmtp5 proxy head unsupported target output.weight code %d\n", lm.code);
            return false;
        }
        // Locate draft32k_ids_i32 in Section 2 of the trunk pack via manifest JSON
        ncx::Json jman;
        if (!E.is_gguf && !E.manifest_text.empty() && ncx::json_parse(E.manifest_text.data(), E.manifest_text.size(), jman, err)) {
            const ncx::Json* lay = jman.get("section2_layout");
            const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
            if (ji) {
                const uint64_t off_rel = static_cast<uint64_t>(ji->get("offset")->i64());
                m.ids32k.resize(32768);
                std::memcpy(m.ids32k.data(), E.mf.p + E.sec[2][0] + off_rel, 32768 * 4);
            }
        } else if (!E.is_gguf) {
            // Fallback for --idx mode: open trunk pack manifest quickly
            ncx::Pack tpk;
            if (tpk.open(E.o.pack, err)) {
                const ncx::Json* lay = tpk.manifest.get("section2_layout");
                const ncx::Json* ji = lay ? lay->get("draft32k_ids_i32") : nullptr;
                if (ji) {
                    const uint64_t off_rel = static_cast<uint64_t>(ji->get("offset")->i64());
                    m.ids32k.resize(32768);
                    std::memcpy(m.ids32k.data(), E.mf.p + E.sec[2][0] + off_rel, 32768 * 4);
                }
                tpk.close();
            }
        }
        if (m.ids32k.empty()) {
            if (!mtp_ids32k.empty()) {
                m.ids32k = std::move(mtp_ids32k);
            } else {
                m.ids32k.resize(32768);
                for (int i = 0; i < 32768; ++i) m.ids32k[static_cast<size_t>(i)] = i;
            }
        }

        m.in_sub.assign(static_cast<size_t>(E.V), 0);
        m.ctx_ids.assign(static_cast<size_t>(MtpState::PROXY_CTX), -1);
        std::vector<int32_t> base_toks;
        base_toks.reserve(MtpState::PROXY_BASE);
        for (int32_t id : m.ids32k) {
            if (id >= 0 && id < 5096 && !m.in_sub[static_cast<size_t>(id)] && static_cast<int>(base_toks.size()) < MtpState::PROXY_BASE) {
                m.in_sub[static_cast<size_t>(id)] = 1;
                base_toks.push_back(id);
            }
        }
        for (int32_t id : m.ids32k) {
            if (id >= 0 && id < E.V && !m.in_sub[static_cast<size_t>(id)] && static_cast<int>(base_toks.size()) < MtpState::PROXY_BASE) {
                m.in_sub[static_cast<size_t>(id)] = 1;
                base_toks.push_back(id);
            }
        }
        while (static_cast<int>(base_toks.size()) < MtpState::PROXY_BASE) base_toks.push_back(-1);

        m.d_dvocab = E.dalloc<int32_t>(MtpState::PROXY_ROWS);
        m.d_proxy_codes = E.dalloc<sycl::vec<uint32_t, 4>>(static_cast<size_t>(MtpState::PROXY_TILES) * 48 * 32);
        m.d_proxy_scales = E.dalloc<sycl::vec<sycl::half, 2>>(static_cast<size_t>(MtpState::PROXY_TILES) * 48 * 32);
        m.d_proxy_xrot = E.dalloc<float>(D);
        m.d_proxy_act = E.dalloc<MtpActBlk32>(96);
        m.d_proxy_tm = E.dalloc<float>(MtpState::PROXY_TILES);
        m.d_proxy_tz = E.dalloc<float>(MtpState::PROXY_TILES);
        m.d_proxy_cval = E.dalloc<float>(static_cast<size_t>(MtpState::PROXY_TILES) * 4);
        m.d_proxy_crow = E.dalloc<int32_t>(static_cast<size_t>(MtpState::PROXY_TILES) * 4);
        m.d_ctx_rows = E.dalloc<int32_t>(MtpState::PROXY_CTX);
        m.d_ctx_toks = E.dalloc<int32_t>(MtpState::PROXY_CTX);
        m.h_ctx_rows = static_cast<int32_t*>(sycl::malloc_host(MtpState::PROXY_CTX * sizeof(int32_t), E.q));
        m.h_ctx_toks = static_cast<int32_t*>(sycl::malloc_host(MtpState::PROXY_CTX * sizeof(int32_t), E.q));
        m.d_proxy_out = E.dalloc<MtpProxyResult>(4);
        m.h_proxy_out = static_cast<MtpProxyResult*>(sycl::malloc_host(4 * sizeof(MtpProxyResult), E.q));

        E.q.memset(m.d_dvocab + MtpState::PROXY_BASE, 0xFF, MtpState::PROXY_CTX * sizeof(int32_t));
        int32_t* d_base = sycl::malloc_device<int32_t>(MtpState::PROXY_BASE, E.q);
        E.q.memcpy(d_base, base_toks.data(), MtpState::PROXY_BASE * sizeof(int32_t));
        mtp_proxy_pack_rows(E.q, lm.code, lm.dev, E.V, nullptr, d_base, MtpState::PROXY_BASE,
                            m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, E.iq_tbl.iq3s_grid);
        E.q.wait();
        sycl::free(d_base, E.q);

        // GPU-readable draft embeddings (16,896 proxy rows, ~104 MiB BF16) enabling single-wait chained draft graphs!
        const Tensor& te = E.T("tok_embeddings.weight");
        if (!te.dev && E.emb_row_bytes > 0 && (E.emb_row_bytes % 4) == 0 && E.free_gib() >= 10.0 && !std::getenv("NCSY_NO_DRAFT_EMB")) {
            try {
                const size_t total_eb = static_cast<size_t>(MtpState::PROXY_ROWS) * E.emb_row_bytes;
                m.d_draft_emb = E.dalloc<uint8_t>(total_eb);
                m.d_ctx_emb = E.dalloc<uint8_t>(static_cast<size_t>(MtpState::PROXY_CTX) * E.emb_row_bytes);
                m.h_ctx_emb = static_cast<uint8_t*>(sycl::malloc_host(static_cast<size_t>(MtpState::PROXY_CTX) * E.emb_row_bytes, E.q));
                std::vector<uint8_t> h_base(static_cast<size_t>(MtpState::PROXY_BASE) * E.emb_row_bytes, 0);
                for (int r = 0; r < MtpState::PROXY_BASE; ++r) {
                    const int32_t tid = base_toks[static_cast<size_t>(r)];
                    if (tid >= 0 && tid < E.V) {
                        std::memcpy(h_base.data() + static_cast<size_t>(r) * E.emb_row_bytes,
                                    te.host + static_cast<size_t>(tid) * E.emb_row_bytes, E.emb_row_bytes);
                    }
                }
                E.q.memcpy(m.d_draft_emb, h_base.data(), h_base.size()).wait();
            } catch (...) {
                m.d_draft_emb = nullptr;
                m.d_ctx_emb = nullptr;
                m.h_ctx_emb = nullptr;
            }
        }
    }

    // Scratch buffers for batched KV-only catch-up (scratch_rows = 128) & single-row graph draft
    const size_t T = static_cast<size_t>(m.scratch_rows);
    m.tok_d = E.dalloc<int32_t>(T);
    m.tok_h = static_cast<int32_t*>(sycl::malloc_host(T * sizeof(int32_t), E.q));
    if (E.emb_row_bytes > 0) {
        m.emb_raw_d = E.dalloc<uint8_t>(T * E.emb_row_bytes);
        m.emb_raw_h = static_cast<uint8_t*>(sycl::malloc_host(T * E.emb_row_bytes, E.q));
    }
    m.emb = E.dalloc<float>(T * D);
    m.pe = E.dalloc<float>(T * D);
    m.ph = E.dalloc<float>(T * D);
    m.u0_e = E.dalloc<float>(T * D);
    m.u0 = E.dalloc<float>(T * D);
    m.u1 = E.dalloc<float>(D);
    m.out = E.dalloc<float>(D);
    m.out_b = E.dalloc<float>(D);
    m.h_prev = E.dalloc<float>(D);
    m.x_attn = E.dalloc<float>(T * D);
    m.q_buf = E.dalloc<float>(4096);
    m.k_buf = E.dalloc<float>(T * 256);
    m.v_buf = E.dalloc<float>(T * 256);
    m.attn_o = E.dalloc<float>(4096);
    m.mixer = E.dalloc<float>(D);
    m.x_sc = E.dalloc<float>(D);
    m.x_ffn = E.dalloc<float>(D);
    m.glog = E.dalloc<float>(512);
    m.zin = E.dalloc<float>(768);
    m.eo = E.dalloc<float>(10 * 768);
    m.zn = E.dalloc<float>(768);
    m.routed_out = E.dalloc<float>(D);
    m.sh_h = E.dalloc<float>(4096);
    m.sh_out = E.dalloc<float>(D);
    m.wts = E.dalloc<float>(10);
    m.h_exp = E.dalloc<float>(10 * 4096);
    m.idx_d = E.dalloc<int32_t>(10);
    m.items_d = E.dalloc<MultiItem>(20);

    const double mtp_core_mib = static_cast<double>(E.tracked_bytes - tracked0) / 1048576.0;

    // Allocate HIST_SLOTS GDP rollback buffers for owned GDP layers
    if (!mtp_init_rollback(E)) return false;

    m.look_on = std::getenv("NCSY_NO_LOOK") == nullptr;
    m.look_htab.assign(MtpState::LOOK_MASK + 1, -1);
    m.loaded = true;
    const double mtp_tot_mib = static_cast<double>(E.tracked_bytes - tracked0) / 1048576.0;
    std::fprintf(stderr, "[ncsy] Fast Partial-MTP (DMTP-5) loaded: %d/512 MXFP4 experts (%.1f MiB, top-%d), 2b proxy 16K+512 (15.5 MiB), "
                         "INT8 KV ring W=%d (4.1 MiB), MTP %.1f MiB (%.3f GiB) + GDP rollback %.1f MiB (%d slots), depth=%d dcut=%.2f look=%s graph=%s in %.1fs\n",
                 n_loaded_exp, mtp_exp_bytes / 1048576.0, m.topk, m.W_mtp,
                 mtp_core_mib, mtp_core_mib / 1024.0, mtp_tot_mib - mtp_core_mib, MtpState::HIST_SLOTS,
                 m.max_depth, m.dcut, m.look_on ? "on" : "off", m.graph_on ? "on" : "off", now_s() - t0);
    return true;
}

void mtp_refresh_rollback_slots(Engine& E) {
    MtpState& m = E.mtp;
    if (!m.rb_ready || m.n_rb <= 0) return;
    const size_t ng = m.gdp_S_hist.size();
    const size_t nslots = std::max<size_t>(1, E.slots.size());
    if (m.d_rb_slots.size() < nslots) m.d_rb_slots.resize(nslots, nullptr);
    std::vector<GdpRollbackDesc> desc;
    desc.reserve(ng * 2);
    for (size_t s = 0; s < nslots; ++s) {
        if (m.d_rb_slots[s]) continue;
        desc.clear();
        const auto& gS = (!E.slots.empty()) ? E.slots[s].gdp_S : E.gdp_S;
        const auto& gP = (!E.slots.empty()) ? E.slots[s].gdp_prev : E.gdp_prev;
        for (size_t i = 0; i < ng; ++i) {
            desc.push_back(GdpRollbackDesc{gS[i], m.gdp_S_hist[i], 24 * 64 * 128, 0});
            desc.push_back(GdpRollbackDesc{gP[i], m.gdp_prev_hist[i], 3 * 16896, 0});
        }
        GdpRollbackDesc* p = (s == 0 && m.d_rb) ? m.d_rb : E.dalloc<GdpRollbackDesc>(desc.size());
        E.q.memcpy(p, desc.data(), desc.size() * sizeof(GdpRollbackDesc)).wait();
        m.d_rb_slots[s] = p;
        if (s == 0) m.d_rb = p;
    }
}

bool mtp_init_rollback(Engine& E) {
    MtpState& m = E.mtp;
    if (m.rb_ready) {
        mtp_refresh_rollback_slots(E);
        return true;
    }
    const size_t ng = E.gdp_S.size();
    if (ng == 0) {
        m.rb_ready = true;
        return true;
    }
    try {
        m.gdp_S_hist.resize(ng, nullptr);
        m.gdp_prev_hist.resize(ng, nullptr);
        for (size_t i = 0; i < ng; ++i) {
            m.gdp_S_hist[i] = E.dalloc<float>(static_cast<size_t>(MtpState::HIST_SLOTS) * 24 * 64 * 128);
            m.gdp_prev_hist[i] = E.dalloc<float>(static_cast<size_t>(MtpState::HIST_SLOTS) * 3 * 16896);
        }
        m.n_rb = static_cast<int>(ng * 2);
        m.rb_max = 24 * 64 * 128;
        m.rb_ready = true;
        mtp_refresh_rollback_slots(E);
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ncsy] GDP rollback alloc failed on GPU%d (%s); disabling rollback\n", E.dev_idx, ex.what());
        m.rb_ready = false;
        m.n_rb = 0;
        return false;
    }
}

static inline uint32_t look_hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
    const uint32_t h = (static_cast<uint32_t>(a) * 2654435761u) ^
                       (static_cast<uint32_t>(b) * 2246822519u) ^
                       (static_cast<uint32_t>(c) * 3266489917u) ^
                       (static_cast<uint32_t>(d) * 668265263u);
    return (h ^ (h >> 16)) & MtpState::LOOK_MASK;
}

static void look_reset(MtpState& m, const int32_t* prompt, int n) {
    if (m.look_htab.size() != MtpState::LOOK_MASK + 1) m.look_htab.assign(MtpState::LOOK_MASK + 1, -1);
    else std::fill(m.look_htab.begin(), m.look_htab.end(), -1);
    m.look_toks.assign(prompt, prompt + std::max(0, n));
    for (int i = 3; i + 1 < n; ++i) {
        m.look_htab[look_hash4(prompt[i - 3], prompt[i - 2], prompt[i - 1], prompt[i])] = i;
    }
}

static void look_append(MtpState& m, const int32_t* toks, int n) {
    for (int i = 0; i < n; ++i) {
        const size_t sz = m.look_toks.size();
        if (sz >= 4) {
            const int p = static_cast<int>(sz - 1);
            m.look_htab[look_hash4(m.look_toks[sz - 4], m.look_toks[sz - 3], m.look_toks[sz - 2], m.look_toks[sz - 1])] = p;
        }
        m.look_toks.push_back(toks[i]);
    }
}

// 4-gram exact history match: proposes up to 4 tokens on 4-gram match, or up to 6-7 on 5+ gram match
static int look_propose(const MtpState& m, int32_t y_cur, int max_k, int32_t* out, int& match_len_out) {
    match_len_out = 0;
    if (!m.look_on || max_k <= 0) return 0;
    const size_t sz = m.look_toks.size();
    if (sz < 5 || m.look_toks[sz - 1] != y_cur) return 0;
    const int32_t a = m.look_toks[sz - 4], b = m.look_toks[sz - 3], c = m.look_toks[sz - 2], d = y_cur;
    const int p = m.look_htab[look_hash4(a, b, c, d)];
    if (p < 3 || static_cast<size_t>(p + 1) >= sz) return 0;
    if (m.look_toks[static_cast<size_t>(p - 3)] != a ||
        m.look_toks[static_cast<size_t>(p - 2)] != b ||
        m.look_toks[static_cast<size_t>(p - 1)] != c ||
        m.look_toks[static_cast<size_t>(p)] != d) return 0;
    int L = 4;
    while (L < 32 && p - L >= 0 && sz > static_cast<size_t>(L) &&
           m.look_toks[static_cast<size_t>(p - L)] == m.look_toks[sz - 1 - static_cast<size_t>(L)]) {
        ++L;
    }
    match_len_out = L;
    const int cap_k = std::min(max_k, L >= 5 ? 7 : 3);
    int k = 0;
    const size_t avail = sz - 1 - static_cast<size_t>(p);
    const int lim = std::min<int>(cap_k, static_cast<int>(avail));
    for (int i = 0; i < lim; ++i) {
        const int32_t tk = m.look_toks[static_cast<size_t>(p + 1 + i)];
        if (tk == 2) break;  // stop before EOS
        out[k++] = tk;
    }
    return k;
}

// Cost-model helpers ported from MIT ncx_spec2.inc
static inline double bin_q(const MtpState::CostBin& b, double prior, double n0 = 6.0) {
    return (b.acc + prior * n0) / (b.dr + n0);
}
static inline int prob_bin(float p) {
    static const float edges[MtpState::P_BINS - 1] = {0.25f, 0.45f, 0.65f, 0.78f, 0.88f, 0.94f, 0.975f};
    int b = 0;
    while (b < MtpState::P_BINS - 1 && p >= edges[b]) ++b;
    return b;
}
static inline double mp_prior(int d, int b) {
    static const double pr[2][MtpState::P_BINS] = {
        {0.16, 0.36, 0.56, 0.72, 0.84, 0.91, 0.96, 0.985},
        {0.12, 0.32, 0.52, 0.68, 0.80, 0.89, 0.94, 0.975},
    };
    return pr[d == 0 ? 0 : 1][std::max(0, std::min(MtpState::P_BINS - 1, b))];
}
static inline double mp_q(const MtpState& m, bool sampled, int d, int b) {
    const int dg = (d == 0) ? 0 : 1;
    const auto& tbl = sampled ? m.mp_s : m.mp;
    return bin_q(tbl[dg][b], mp_prior(dg, b), 8.0);
}
static inline double best_chain_q(const MtpState& m, bool sampled) {
    double hi = 0.0;
    for (int b = 0; b < MtpState::P_BINS; ++b) hi = std::max(hi, mp_q(m, sampled, 1, b));
    return hi;
}
static inline int look_bin(int L) { return L < 5 ? 0 : (L < 8 ? 1 : (L < 14 ? 2 : 3)); }
static inline double look_prior(int b) {
    static const double pr[4] = {0.42, 0.72, 0.88, 0.95};
    return pr[std::max(0, std::min(3, b))];
}
static inline bool cost_fresh(const MtpState& m, int t) {
    return t >= 1 && t <= MtpState::HIST_SLOTS && m.cn[t] >= 2 && (m.cost_tick - m.last_t[t]) < 96;
}
static double cost_est(const MtpState& m, int t) {
    t = std::max(1, std::min(MtpState::HIST_SLOTS, t));
    if (cost_fresh(m, t)) return m.cw[t];
    int lo = 0, hi = 0, below = 0;
    for (int u = 1; u <= MtpState::HIST_SLOTS; ++u) {
        if (u == t || !cost_fresh(m, u)) continue;
        if (u < t) { below = lo; lo = u; }
        else if (hi == 0) hi = u;
    }
    if (lo > 0 && hi > 0) return m.cw[lo] + (m.cw[hi] - m.cw[lo]) * static_cast<double>(t - lo) / static_cast<double>(hi - lo);
    if (lo > 0 && below > 0) {
        const double slope = std::max(m.cw[1] * 0.04, (m.cw[lo] - m.cw[below]) / static_cast<double>(lo - below));
        return m.cw[lo] + slope * static_cast<double>(t - lo);
    }
    const double c1 = m.cn[1] >= 1 ? m.cw[1] : 13.0;
    if (lo > 0) return m.cw[lo] + c1 * m.rho0 * static_cast<double>(t - lo);
    if (hi > 0) return std::max(c1 * 0.5, m.cw[hi] - c1 * m.rho0 * static_cast<double>(hi - t));
    return c1 * (1.0 + m.rho0 * static_cast<double>(t - 1));
}
static void cost_measured(MtpState& m, int t, double ms) {
    t = std::max(1, std::min(MtpState::HIST_SLOTS, t));
    if (m.seen[t] < (t == 1 ? 1 : 1)) { ++m.seen[t]; return; }
    const double alpha = (m.cn[t] == 0) ? 1.0 : ((m.cost_tick - m.last_t[t] >= 96) ? 0.5 : 0.25);
    m.cw[t] = (1.0 - alpha) * m.cw[t] + alpha * ms;
    ++m.cn[t];
    m.last_t[t] = m.cost_tick;
}
static double best_look_k(const MtpState& m, double q, int avail, int kmax, int& k_out) {
    double best = 0.0, E = 1.0, run = 1.0;
    k_out = 0;
    for (int k = 1; k <= std::min(avail, kmax); ++k) {
        run *= q;
        E += run;
        const double r = E / cost_est(m, k + 1);
        if (r > best) { best = r; k_out = k; }
    }
    return best;
}

static void reset_verify_costs(MtpState& m) {
    for (int t = 1; t <= MtpState::HIST_SLOTS; ++t) {
        m.cw[t] = 0.0;
        m.cn[t] = m.seen[t] = 0;
        m.last_t[t] = 0;
    }
    m.cal_plain_left = 3;  // one cold step and two measured single-row steps
}

void mtp_begin_request(Engine& E, const int32_t* prompt, int n) {
    MtpState& m = E.mtp;
    if (!m.loaded) return;
    look_reset(m, prompt, n);
    // Reset per-request rate ratio and recalibrate c1 when context depth shifts significantly
    m.mtp_rate_ratio = std::max(1.06, std::max(m.mtp_gate, m.mtp_gate_sampled) + 0.08);
    m.since_mtp = 0;
    if (m.last_req_ctx < 0 || std::abs(n - m.last_req_ctx) > 2048) {
        m.cost_tick += 128;
        reset_verify_costs(m);
    } else if (!cost_fresh(m, 1)) {
        m.cal_plain_left = 2;
    } else {
        m.cal_plain_left = 0;
    }
    m.last_req_ctx = n;
    for (int i = 0; i < MtpState::PROXY_CTX; ++i) {
        if (m.ctx_ids[static_cast<size_t>(i)] >= 0) {
            m.in_sub[static_cast<size_t>(m.ctx_ids[static_cast<size_t>(i)])] = 0;
            m.ctx_ids[static_cast<size_t>(i)] = -1;
        }
    }
    m.ctx_prompt_used = 0;
    m.ctx_reply_cursor = 0;
    m.pend_rows.clear();
    m.pend_toks.clear();
    E.q.memset(m.d_dvocab + MtpState::PROXY_BASE, 0xFF, MtpState::PROXY_CTX * sizeof(int32_t));
    for (int i = n - 1; i >= 0 && m.ctx_prompt_used < MtpState::PROXY_PROMPT; --i) {
        const int32_t tok = prompt[i];
        if (tok < 0 || tok >= E.V || m.in_sub[static_cast<size_t>(tok)] != 0) continue;
        const int slot = m.ctx_prompt_used++;
        m.in_sub[static_cast<size_t>(tok)] = 2;
        m.ctx_ids[static_cast<size_t>(slot)] = tok;
        m.pend_rows.push_back(MtpState::PROXY_BASE + slot);
        m.pend_toks.push_back(tok);
    }
    mtp_flush_ctx(E);
}

void mtp_note_tokens(Engine& E, const int32_t* toks, int n) {
    MtpState& m = E.mtp;
    if (!m.loaded) return;
    look_append(m, toks, n);
    for (int i = 0; i < n; ++i) {
        const int32_t tok = toks[i];
        if (tok < 0 || tok >= E.V || m.in_sub[static_cast<size_t>(tok)] != 0) continue;
        const int slot = MtpState::PROXY_PROMPT + (m.ctx_reply_cursor++ & (MtpState::PROXY_CTX - MtpState::PROXY_PROMPT - 1));
        if (m.ctx_ids[static_cast<size_t>(slot)] >= 0) m.in_sub[static_cast<size_t>(m.ctx_ids[static_cast<size_t>(slot)])] = 0;
        m.in_sub[static_cast<size_t>(tok)] = 2;
        m.ctx_ids[static_cast<size_t>(slot)] = tok;
        m.pend_rows.push_back(MtpState::PROXY_BASE + slot);
        m.pend_toks.push_back(tok);
    }
}

void mtp_flush_ctx(Engine& E) {
    MtpState& m = E.mtp;
    if (!m.loaded || m.pend_rows.empty()) return;
    const Tensor& lm = E.T("output.weight");
    const int n = static_cast<int>(std::min<size_t>(m.pend_rows.size(), MtpState::PROXY_CTX));
    std::memcpy(m.h_ctx_rows, m.pend_rows.data(), static_cast<size_t>(n) * sizeof(int32_t));
    std::memcpy(m.h_ctx_toks, m.pend_toks.data(), static_cast<size_t>(n) * sizeof(int32_t));
    E.q.memcpy(m.d_ctx_rows, m.h_ctx_rows, static_cast<size_t>(n) * sizeof(int32_t));
    E.q.memcpy(m.d_ctx_toks, m.h_ctx_toks, static_cast<size_t>(n) * sizeof(int32_t));
    mtp_proxy_pack_rows(E.q, lm.code, lm.dev, E.V, m.d_ctx_rows, m.d_ctx_toks, n,
                        m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, E.iq_tbl.iq3s_grid);
    if (m.d_draft_emb && m.d_ctx_emb && m.h_ctx_emb) {
        const Tensor& te = E.T("tok_embeddings.weight");
        for (int i = 0; i < n; ++i) {
            const int32_t tid = m.pend_toks[static_cast<size_t>(i)];
            if (tid >= 0 && tid < E.V) {
                std::memcpy(m.h_ctx_emb + static_cast<size_t>(i) * E.emb_row_bytes,
                            te.host + static_cast<size_t>(tid) * E.emb_row_bytes, E.emb_row_bytes);
            }
        }
        E.q.memcpy(m.d_ctx_emb, m.h_ctx_emb, static_cast<size_t>(n) * E.emb_row_bytes);
        mtp_scatter_emb_rows(E.q, m.d_ctx_emb, m.d_ctx_rows, n, E.emb_row_bytes, m.d_draft_emb);
    }
    m.pend_rows.clear();
    m.pend_toks.clear();
}

// Fast KV-only MTP catch-up for N (token, trunk-hidden) pairs: populates 8K INT8 KV ring without running attention/MoE/head!
void mtp_forward_batch(Engine& E, const int32_t* tok, const float* hidden, int N, bool commit) {
    MtpState& m = E.mtp;
    if (!m.loaded || N <= 0) return;
    const int D = E.D;
    const Tensor& te = E.T("tok_embeddings.weight");
    int done = 0;
    while (done < N) {
        const int c = std::min(m.scratch_rows, N - done);
        sycl::event uploaded;
        if (te.dev) {
            std::memcpy(m.tok_h, tok + done, static_cast<size_t>(c) * sizeof(int32_t));
            uploaded = E.q.memcpy(m.tok_d, m.tok_h, static_cast<size_t>(c) * sizeof(int32_t));
            embed_rows(E.q, te.code, te.dev, m.tok_d, m.emb, c, D, E.e8p);
        } else {
            for (int i = 0; i < c; ++i) {
                std::memcpy(m.emb_raw_h + static_cast<size_t>(i) * E.emb_row_bytes,
                            te.host + static_cast<size_t>(tok[done + i]) * E.emb_row_bytes, E.emb_row_bytes);
            }
            uploaded = E.q.memcpy(m.emb_raw_d, m.emb_raw_h, static_cast<size_t>(c) * E.emb_row_bytes);
            embed_rows(E.q, te.code, m.emb_raw_d, nullptr, m.emb, c, D, E.e8p);
        }
        if (te.fwht) fwht128(E.q, m.emb, static_cast<size_t>(c) * (D / 128));
        rms_rows(E.q, m.emb, m.norm_e, m.pe, c, D, 1e-5f);
        if (m.lin_e.fwht) fwht128(E.q, m.pe, static_cast<size_t>(c) * (D / 128));
        E.mm(m.lin_e.code, m.lin_e.dev, D, D, m.pe, m.u0_e, c);
        rms_rows(E.q, hidden + static_cast<size_t>(done) * D, m.norm_h, m.ph, c, D, 1e-5f);
        if (m.lin_h.fwht) fwht128(E.q, m.ph, static_cast<size_t>(c) * (D / 128));
        E.mm(m.lin_h.code, m.lin_h.dev, D, D, m.ph, m.u0, c);
        add_inplace(E.q, m.u0, m.u0_e, static_cast<size_t>(c) * D);
        rms_rows(E.q, m.u0, m.attn_norm, m.x_attn, c, D, 1e-5f);
        if (m.wk.fwht) fwht128(E.q, m.x_attn, static_cast<size_t>(c) * (D / 128));
        E.mm(m.wk.code, m.wk.dev, 256, D, m.x_attn, m.k_buf, c);
        E.mm(m.wv.code, m.wv.dev, 256, D, m.x_attn, m.v_buf, c);
        mtp_kv_ring_append_i8(E.q, m.k_buf, m.v_buf, m.kc_i8, m.vc_i8, m.ks_f32, m.vs_f32, nullptr, m.mpos, c, m.W_mtp);
        if (commit) {
            m.mpos += c;
            m.mpos_lo = std::max(m.mpos_lo, m.mpos - m.W_mtp);
        }
        done += c;
        // LOOK can submit the next batch immediately. Both host buffers
        // are also reused by the next draft step, even across calls.
        if (done < N) E.q.wait();
        else uploaded.wait();
    }
}

// Batched tail prefill hook: called after each trunk prefill chunk; only populates MTP KV ring for the last W_mtp positions!
void mtp_prefill_tail(Engine& E, const int32_t* prompt, int Pn, const float* h_chunk, int chunk_off, int chunk_T, bool& have_prev) {
    MtpState& m = E.mtp;
    if (!m.loaded) return;
    const int first_cell = std::max(0, (Pn - 1) - m.W_mtp);
    const int c_beg = have_prev ? (chunk_off - 1) : chunk_off;
    const int c_end = chunk_off + chunk_T - 1;
    const int run_beg = std::max(c_beg, first_cell);
    const int run_end = std::min(c_end, Pn - 1);
    if (run_beg < run_end) {
        if (m.mpos < run_beg) { m.mpos = run_beg; m.mpos_lo = std::max(m.mpos_lo, run_beg); }
        if (have_prev && run_beg == chunk_off - 1) {
            int32_t t0 = prompt[chunk_off];
            mtp_forward_batch(E, &t0, m.h_prev, 1, true);
            if (run_end > chunk_off) mtp_forward_batch(E, prompt + chunk_off + 1, h_chunk, run_end - chunk_off, true);
        } else {
            mtp_forward_batch(E, prompt + run_beg + 1, h_chunk + static_cast<size_t>(run_beg - chunk_off) * E.D, run_end - run_beg, true);
        }
    } else if (c_end > m.mpos) {
        m.mpos = c_end;
        m.mpos_lo = std::max(m.mpos_lo, c_end);
    }
    if (chunk_off + chunk_T - 1 >= first_cell - 1 || chunk_off + chunk_T == Pn) {
        E.q.memcpy(m.h_prev, h_chunk + static_cast<size_t>(chunk_T - 1) * E.D, static_cast<size_t>(E.D) * 4);
        have_prev = true;
    }
}

MtpProxyResult mtp_draft_step(Engine& E, int32_t tok, int cell_pos, int step_kind) {
    MtpState& m = E.mtp;
    mtp_flush_ctx(E);
    const bool even_chain = (step_kind >= 2 && (step_kind & 1) == 0);
    const float* h_in = (step_kind == 0) ? m.h_prev : (even_chain ? m.out : m.out_b);
    float* h_out = even_chain ? m.out_b : m.out;
    auto& gslot = (step_kind == 0) ? m.graphs->g_step0 : (even_chain ? m.graphs->g_chain_ab : m.graphs->g_chain_ba);

    m.mpos_lo = std::max(m.mpos_lo, cell_pos + 1 - m.W_mtp);
    m.tok_h[0] = tok;
    m.h_ring_meta->pos = cell_pos;
    m.h_ring_meta->pos_lo = m.mpos_lo;
    m.h_ring_meta->n_tiles = MtpState::PROXY_TILES;
    m.h_ring_meta->pad = 0;
    const Tensor& te = E.T("tok_embeddings.weight");
    if (te.dev) {
        E.q.memcpy(m.tok_d, m.tok_h, sizeof(int32_t));
    } else {
        std::memcpy(m.emb_raw_h, te.host + static_cast<size_t>(tok) * E.emb_row_bytes, E.emb_row_bytes);
        E.q.memcpy(m.emb_raw_d, m.emb_raw_h, E.emb_row_bytes);
    }
    E.q.memcpy(m.d_ring_meta, m.h_ring_meta, sizeof(MtpRingMeta));

    if (m.graph_on) {
        if (!gslot.has_value()) {
            try {
                E.q.wait();
                sx::command_graph<sx::graph_state::modifiable> g(E.q.get_context(), E.q.get_device());
                g.begin_recording(E.q);
                mtp_step_body(E, h_in, h_out, m.d_proxy_out);
                g.end_recording();
                gslot.emplace(g.finalize());
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ncsy] MTP graph capture unavailable (%s); falling back to eager\n", ex.what());
                m.graph_on = false;
            }
        }
        if (m.graph_on && gslot.has_value()) {
            E.q.ext_oneapi_graph(*gslot);
        } else {
            mtp_step_body(E, h_in, h_out, m.d_proxy_out);
        }
    } else {
        mtp_step_body(E, h_in, h_out, m.d_proxy_out);
    }

    E.q.memcpy(m.h_proxy_out, m.d_proxy_out, sizeof(MtpProxyResult)).wait();
    return *m.h_proxy_out;
}

// Chained tail graph AFTER step 0 (executes steps 2..1+tail_steps on GPU with GPU-resident draft embeddings, ZERO intermediate waits!)
// Precondition: step 0 just ran, leaving its output hidden in m.out, its result in m.d_proxy_out[0], and d_ring_meta->pos == p0.
static bool mtp_draft_tail_graph(Engine& E, int tail_steps, MtpProxyResult* out_res) {
    MtpState& m = E.mtp;
    const Tensor& te = E.T("tok_embeddings.weight");
    if (tail_steps < 1 || tail_steps > 2 || !m.graph_on || (!te.dev && !m.d_draft_emb)) return false;

    auto& gslot = m.graphs->g_tail[tail_steps - 1];
    if (!gslot.has_value()) {
        try {
            E.q.wait();
            sx::command_graph<sx::graph_state::modifiable> g(E.q.get_context(), E.q.get_device());
            g.begin_recording(E.q);
            for (int s = 1; s <= tail_steps; ++s) {
                mtp_ring_step(E.q, m.d_ring_meta, m.W_mtp);
                const float* hin = (s & 1) ? m.out : m.out_b;
                float* hout = (s & 1) ? m.out_b : m.out;
                const int32_t* d_idx = te.dev ? &m.d_proxy_out[s - 1].tok : &m.d_proxy_out[s - 1].row;
                mtp_step_body(E, hin, hout, m.d_proxy_out + s, true, d_idx);
            }
            g.end_recording();
            gslot.emplace(g.finalize());
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ncsy] chained MTP tail graph unavailable (%s); falling back\n", ex.what());
            return false;
        }
    }
    E.q.ext_oneapi_graph(*gslot);
    E.q.memcpy(m.h_proxy_out + 1, m.d_proxy_out + 1, static_cast<size_t>(tail_steps) * sizeof(MtpProxyResult)).wait();
    for (int s = 0; s < tail_steps; ++s) out_res[s] = m.h_proxy_out[1 + s];
    return true;
}

// One lossless speculative decode cycle: measured per-window-size cost model + calibrated acceptance + OFF state
// with periodic probe (ported from MIT ncx_spec2.inc + P03 Step 5 fix). Supports both greedy (sample_row == nullptr)
// and bit-exact sampled drafting (prep_sampler + sample_row).
int mtp_spec_cycle(Engine& E, int32_t y_cur, int budget, std::vector<int32_t>& emitted, bool& stop,
                   const std::function<void(int)>& prep_sampler,
                   const std::function<int(int)>& sample_row,
                   Engine* peer0, float* h_stage) {
    MtpState& m = E.mtp;
    constexpr int32_t EOS = 2;
    const bool sampled = static_cast<bool>(sample_row);
    const bool ordered = E.is_gguf && !peer0 && !sampled;
    // Ordered verification can stop at the first rejection. Its timings
    // cannot price a batch of the same proposed width, or vice versa.
    if (m.ordered_costs != ordered) {
        reset_verify_costs(m);
        m.ordered_costs = ordered;
    }
    emitted.clear();
    stop = false;
    ++m.cycles;
    ++m.cost_tick;

    const double c1 = (m.cn[1] >= 1) ? m.cw[1] : 13.0;
    const double plain_rate = 1.0 / c1;
    const double eff_gate = sampled ? m.mtp_gate_sampled : m.mtp_gate;

    const double td0 = now_s();
    const int max_win = std::min(MtpState::HIST_SLOTS - 1, std::max(0, budget - 1));
    int32_t chain[MtpState::HIST_SLOTS];
    int K = 0;
    int src = 0;  // 0=plain, 1=LOOK, 2=DMTP-5
    int look_b = 0;
    bool mtp_cell_done = false;
    m.last_mtp_len = 0;

    const bool calibrating = (m.cal_plain_left > 0);
    if (calibrating) --m.cal_plain_left;

    // 1. Evaluate zero-cost history LOOK candidate
    int32_t look_ch[MtpState::HIST_SLOTS];
    int look_k = 0, look_L = 0;
    double look_rate = 0.0;
    if (!calibrating && budget > 1 && max_win > 0) {
        const int avail = look_propose(m, y_cur, max_win, look_ch, look_L);
        if (avail > 0) {
            look_b = look_bin(look_L);
            const double q_look = bin_q(m.lb[look_b], look_prior(look_b));
            const double r = best_look_k(m, q_look, avail, max_win, look_k);
            if (look_k > 0 && r > plain_rate * (1.0 + m.margin)) {
                look_rate = r;
            } else {
                look_k = 0;
            }
        }
    }
    const bool look_strong = (look_k >= 3 && look_L >= 5 && look_rate >= plain_rate * 1.35) ||
                             (look_k >= 4 && look_L >= 8);

    if (look_strong) {
        K = look_k;
        for (int i = 0; i < K; ++i) chain[i] = look_ch[i];
        src = 1;
        ++m.look_cycles;
        m.look_drafted += static_cast<uint64_t>(K);
    } else if (!calibrating && budget > 1 && max_win > 0) {
        ++m.since_mtp;
        if (m.mtp_rate_ratio >= eff_gate || m.since_mtp >= m.mtp_probe_every) {
            m.since_mtp = 0;
            const double tm0 = now_s();
            int32_t ch[MtpState::HIST_SLOTS];
            float pr[MtpState::HIST_SLOTS];
            int ch_n = 0;

            const int p0 = m.mpos;
            const int max_d = std::max(1, std::min({m.max_depth, max_win, 3}));
            const MtpProxyResult pr1 = mtp_draft_step(E, y_cur, p0, 0);
            m.mpos = p0 + 1;
            mtp_cell_done = true;
            ch[ch_n] = pr1.tok;
            pr[ch_n] = pr1.prob;
            ++ch_n;

            const int b0 = prob_bin(pr1.prob);
            double run_cur = mp_q(m, sampled, 0, b0);
            double E_cur = 1.0 + run_cur;
            const double q_hi = best_chain_q(m, sampled);

            if (max_d >= 2 && pr1.tok != EOS && pr1.prob >= m.dcut) {
                const double spent_ms = 1e3 * (now_s() - tm0);
                const double r_cur = E_cur / (cost_est(m, 2) + spent_ms);
                const double r_next = (E_cur + run_cur * q_hi) / (cost_est(m, 3) + spent_ms + m.mtp_step_ms);
                const bool probe_sz = !cost_fresh(m, 3) && (run_cur >= 0.45);
                if (r_next > r_cur || probe_sz) {
                    // Decide whether to chain 2 tail steps (d=2..3) in ONE graph (when step 1 is strong) or 1 tail step (d=2)
                    const double r_d3 = (E_cur + run_cur * q_hi * (1.0 + q_hi)) / (cost_est(m, 4) + spent_ms + 2.0 * m.mtp_step_ms);
                    const bool want_tail2 = (max_d >= 3) && (pr1.prob >= 0.62f || (!cost_fresh(m, 4) && run_cur >= 0.55) || r_d3 > r_next);
                    const int tail_n = want_tail2 ? 2 : 1;
                    MtpProxyResult tail_res[2];
                    const double ts = now_s();
                    if (mtp_draft_tail_graph(E, tail_n, tail_res)) {
                        const double t_tail = 1e3 * (now_s() - ts);
                        m.mtp_step_ms = 0.8 * m.mtp_step_ms + 0.2 * (t_tail / static_cast<double>(tail_n));
                        for (int s = 0; s < tail_n; ++s) {
                            if (s > 0 && (ch[ch_n - 1] == EOS || pr[ch_n - 1] < m.dcut)) break;
                            ch[ch_n] = tail_res[s].tok;
                            pr[ch_n] = tail_res[s].prob;
                            ++ch_n;
                        }
                    } else {
                        for (int d = 1; d < max_d; ++d) {
                            if (ch[ch_n - 1] == EOS || pr[ch_n - 1] < m.dcut) break;
                            const double sp = 1e3 * (now_s() - tm0);
                            const double rc = E_cur / (cost_est(m, d + 1) + sp);
                            const double rn = (E_cur + run_cur * q_hi) / (cost_est(m, d + 2) + sp + m.mtp_step_ms);
                            const bool ps = !cost_fresh(m, d + 2) && (run_cur >= 0.45);
                            if (rn <= rc && !ps) break;
                            const double t1 = now_s();
                            const MtpProxyResult prd = mtp_draft_step(E, ch[ch_n - 1], p0 + d, d + 1);
                            m.mtp_step_ms = 0.8 * m.mtp_step_ms + 0.2 * (1e3 * (now_s() - t1));
                            ch[ch_n] = prd.tok;
                            pr[ch_n] = prd.prob;
                            ++ch_n;
                            const int bd = prob_bin(prd.prob);
                            run_cur *= mp_q(m, sampled, d, bd);
                            E_cur += run_cur;
                        }
                    }
                }
            }

            const double dt = 1e3 * (now_s() - tm0);
            m.mtp_draft_ms = 0.8 * m.mtp_draft_ms + 0.2 * dt;

            // Pick k_best maximizing total cycle rate E / (cost(k + 1) + dt) including already-spent draft time dt
            const double plain_with_dt = 1.0 / (c1 + dt);
            double E_acc = 1.0, run_acc = 1.0, best = 0.0;
            int k_best = 0;
            for (int k = 1; k <= ch_n && k <= max_win; ++k) {
                const int idx = k - 1;
                const int b = prob_bin(pr[idx]);
                m.last_b[idx] = b;
                const double qk = mp_q(m, sampled, idx, b);
                run_acc *= qk;
                E_acc += run_acc;
                const double r = E_acc / (cost_est(m, k + 1) + dt);
                if (r > best) { best = r; k_best = k; }
            }
            if (k_best > 0 && k_best < ch_n && k_best < max_win && !cost_fresh(m, k_best + 2)) {
                double jprob = 1.0;
                for (int i = 0; i <= k_best; ++i) jprob *= mp_q(m, sampled, i, m.last_b[i]);
                if (jprob >= 0.55) ++k_best;
            }

            if (look_k > 0 && look_rate > best && look_rate > plain_rate * (1.0 + m.margin)) {
                K = look_k;
                for (int i = 0; i < K; ++i) chain[i] = look_ch[i];
                src = 1;
                ++m.look_cycles;
                m.look_drafted += static_cast<uint64_t>(K);
            } else if (k_best > 0 && best > plain_with_dt) {
                K = k_best;
                for (int i = 0; i < K; ++i) chain[i] = ch[i];
                src = 2;
                m.last_mtp_len = k_best;
                ++m.mtp_cycles;
                m.mtp_drafted += static_cast<uint64_t>(K);
            } else {
                // P03 Step 5 fix: count drafts that were paid for but dropped so the OFF gate closes cleanly!
                const double ratio = c1 / (c1 + dt);
                m.mtp_rate_ratio = 0.90 * m.mtp_rate_ratio + 0.10 * ratio;
            }
        } else if (look_k > 0) {
            K = look_k;
            for (int i = 0; i < K; ++i) chain[i] = look_ch[i];
            src = 1;
            ++m.look_cycles;
            m.look_drafted += static_cast<uint64_t>(K);
        }
    }
    m.drafted += static_cast<uint64_t>(K);
    const double tv0 = now_s();
    m.t_draft += tv0 - td0;

    // Target inputs: [y_cur, chain[0..K-1]].
    int32_t vt[MtpState::HIST_SLOTS];
    vt[0] = y_cur;
    for (int i = 0; i < K; ++i) vt[i + 1] = chain[i];
    const int T = K + 1;
    const int pos0 = E.past;

    int32_t am[MtpState::HIST_SLOTS];
    int n_acc = 0;
    if (ordered) {
        // GGUF misses use different arithmetic on the CPU and GPU. Even a
        // fully accepted batch delays expert promotions between its rows.
        // Use the greedy entry for every row, including K == 0: forward()
        // grows KV before the post-prompt expert exchange.
        for (int r = 0; r < T; ++r) {
            // Consume the preceding hidden state before forward overwrites
            // it. The draft step has already appended y_cur when it ran.
            if (r > 0 || !mtp_cell_done)
                mtp_forward_batch(E, vt + r, r == 0 ? m.h_prev : E.hfin_raw, 1, true);
            E.forward(vt + r, 1, nullptr, 1);
            am[r] = E.next_token_greedy();
            if (r == K || am[r] != chain[r] || chain[r] == EOS) break;
            ++n_acc;
        }
    } else if (peer0 && h_stage) {
        peer0->record_hist = (K > 0);
        peer0->forward_stage0(vt, T, h_stage);
        peer0->record_hist = false;
        E.record_hist = (K > 0);
        E.forward_stage1(h_stage, T, nullptr, T, true);
        E.record_hist = false;
    } else {
        E.record_hist = (K > 0);
        E.prefill_chunk(vt, T, true, T);
        E.record_hist = false;
    }

    if (sampled) {
        if (prep_sampler) prep_sampler(T);
        for (int r = 0; r <= K; ++r) {
            am[r] = sample_row(r);
            if (r < K && am[r] == chain[r] && chain[r] != EOS) {
                ++n_acc;
            } else {
                break;
            }
        }
    } else if (!ordered) {
        argmax_rows(E.q, E.logits, E.V, E.am_d, T);
        E.q.memcpy(E.am_h, E.am_d, static_cast<size_t>(T) * sizeof(int32_t)).wait();
        for (int r = 0; r < T; ++r) am[r] = E.am_h[r];
        while (n_acc < K && am[n_acc] == chain[n_acc]) ++n_acc;
        for (int j = 0; j < n_acc; ++j) if (chain[j] == EOS) { n_acc = j; break; }
    }
    if (n_acc > budget - 1) n_acc = std::max(0, budget - 1);

    const double tp0 = now_s();
    const double dt_ver = tp0 - tv0;
    m.t_verify += dt_ver;
    const bool warm_ver = (m.seen[T] >= 1) && (dt_ver * 1e3 < 2.8 * c1);
    cost_measured(m, T, dt_ver * 1e3);

    // 1-launch GPU rollback of owned GDP layers to post-token slot n_acc (skipped on 100% accept!) + rewind DSA KV position!
    if (!ordered && K > 0 && n_acc < K) {
        if (m.rb_ready && m.n_rb > 0) {
            gdp_rollback_all(E.q, m.rb_for_slot(E.bound_slot), m.n_rb, n_acc, m.rb_max);
        }
        if (peer0 && peer0->mtp.rb_ready && peer0->mtp.n_rb > 0) {
            gdp_rollback_all(peer0->q, peer0->mtp.rb_for_slot(peer0->bound_slot), peer0->mtp.n_rb, n_acc, peer0->mtp.rb_max);
        }
    }
    E.past = pos0 + n_acc + 1;
    if (!E.slots.empty()) E.slots[static_cast<size_t>(E.bound_slot)].past = E.past;
    if (peer0) {
        peer0->past = pos0 + n_acc + 1;
        if (!peer0->slots.empty()) peer0->slots[static_cast<size_t>(peer0->bound_slot)].past = peer0->past;
    }

    // Emit accepted drafts + bonus target token
    for (int j = 0; j < n_acc && !stop; ++j) {
        if (static_cast<int>(emitted.size()) >= budget) { stop = true; break; }
        emitted.push_back(chain[j]);
        if (chain[j] == EOS) stop = true;
    }
    const int32_t bonus = am[n_acc];
    if (!stop && static_cast<int>(emitted.size()) < budget) {
        emitted.push_back(bonus);
        if (bonus == EOS) stop = true;
    }
    m.accepted += static_cast<uint64_t>(n_acc);
    m.emitted += static_cast<uint64_t>(emitted.size());
    if (K == 0) {
        ++m.plain_cycles;
    } else if (src == 1) {
        m.look_accepted += static_cast<uint64_t>(n_acc);
        m.lb[look_b].acc = 0.98 * m.lb[look_b].acc + static_cast<double>(n_acc);
        m.lb[look_b].dr = 0.98 * m.lb[look_b].dr + static_cast<double>(std::min(K, n_acc + 1));
    } else if (src == 2) {
        m.mtp_accepted += static_cast<uint64_t>(n_acc);
        auto& tbl = sampled ? m.mp_s : m.mp;
        for (int k = 0; k < m.last_mtp_len; ++k) {
            if (k > n_acc) break;
            auto& b = tbl[k == 0 ? 0 : 1][m.last_b[k]];
            b.acc = 0.98 * b.acc + (k < n_acc ? 1.0 : 0.0);
            b.dr = 0.98 * b.dr + 1.0;
        }
        if (warm_ver) {
            const double cyc_ms = dt_ver * 1e3 + m.mtp_draft_ms;
            const double ratio = (static_cast<double>(emitted.size()) / cyc_ms) / plain_rate;
            m.mtp_rate_ratio = 0.90 * m.mtp_rate_ratio + 0.10 * ratio;
        }
    }

    // Update LOOK history + dynamic context arena + sync MTP 8K KV ring + save h_prev
    if (n_acc > 0) mtp_note_tokens(E, chain, n_acc);
    mtp_note_tokens(E, &bonus, 1);
    if (!ordered) {
        if (!mtp_cell_done) mtp_forward_batch(E, &y_cur, m.h_prev, 1, true);
        if (n_acc > 0) mtp_forward_batch(E, chain, E.hfin_raw, n_acc, true);
    }
    const int last_row = ordered ? 0 : n_acc;
    E.q.memcpy(m.h_prev, E.hfin_raw + static_cast<size_t>(last_row) * E.D, static_cast<size_t>(E.D) * 4);
    m.t_post += now_s() - tp0;
    return static_cast<int>(emitted.size());
}

}  // namespace ncsy
