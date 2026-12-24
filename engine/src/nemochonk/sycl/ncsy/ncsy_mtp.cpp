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
void mtp_step_body(Engine& E, const float* h_in, float* h_out) {
    MtpState& m = E.mtp;
    const int D = E.D;
    const Tensor& te = E.T("tok_embeddings.weight");
    const Tensor& lm = E.T("output.weight");

    if (te.dev) embed_rows(E.q, te.code, te.dev, m.tok_d, m.emb, 1, D, E.e8p);
    else embed_rows(E.q, te.code, m.emb_raw_d, nullptr, m.emb, 1, D, E.e8p);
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
    gemv_multi(E.q, m.items_d, m.topk, 4096, 768, E.e8p);
    relu2(E.q, m.h_exp, static_cast<size_t>(m.topk) * 4096);
    gemv_multi(E.q, m.items_d + m.topk, m.topk, 768, 4096, E.e8p);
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
                   m.d_proxy_cval, m.d_proxy_crow, m.d_proxy_out, E.iq_tbl.iq3s_grid);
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
            hb.resize(x.bytes);
            if (!pk.pread_all(hb.data(), x.off, x.bytes)) { std::fprintf(stderr, "[ncsy] dmtp5 hot expert read failed\n"); return false; }
            E.q.memcpy(m.d_sec4 + offs[k], hb.data(), x.bytes).wait();
            tab[static_cast<size_t>(e)] = ExpDev{m.d_sec4 + offs[k], x.w2off, x.c1, x.c2, 0, 0, 1, 0, 0};
            h_mask[static_cast<size_t>(e)] = 1;
        }
        n_loaded_exp = static_cast<int>(keep.size());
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
        m.d_proxy_out = E.dalloc<MtpProxyResult>(1);
        m.h_proxy_out = static_cast<MtpProxyResult*>(sycl::malloc_host(sizeof(MtpProxyResult), E.q));

        E.q.memset(m.d_dvocab + MtpState::PROXY_BASE, 0xFF, MtpState::PROXY_CTX * sizeof(int32_t));
        int32_t* d_base = sycl::malloc_device<int32_t>(MtpState::PROXY_BASE, E.q);
        E.q.memcpy(d_base, base_toks.data(), MtpState::PROXY_BASE * sizeof(int32_t));
        mtp_proxy_pack_rows(E.q, lm.code, lm.dev, E.V, nullptr, d_base, MtpState::PROXY_BASE,
                            m.d_dvocab, m.d_proxy_codes, m.d_proxy_scales, E.iq_tbl.iq3s_grid);
        E.q.wait();
        sycl::free(d_base, E.q);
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

    // Allocate 4-slot GDP rollback buffers for all 32 GDP layers (~121 MiB)
    std::vector<GdpRollbackDesc> desc;
    const size_t ng = E.gdp_S.size();
    m.gdp_S_hist.resize(ng, nullptr);
    m.gdp_prev_hist.resize(ng, nullptr);
    for (size_t i = 0; i < ng; ++i) {
        m.gdp_S_hist[i] = E.dalloc<float>(static_cast<size_t>(MtpState::HIST_SLOTS) * 24 * 64 * 128);
        m.gdp_prev_hist[i] = E.dalloc<float>(static_cast<size_t>(MtpState::HIST_SLOTS) * 3 * 16896);
        desc.push_back(GdpRollbackDesc{E.gdp_S[i], m.gdp_S_hist[i], 24 * 64 * 128, 0});
        desc.push_back(GdpRollbackDesc{E.gdp_prev[i], m.gdp_prev_hist[i], 3 * 16896, 0});
    }
    m.n_rb = static_cast<int>(desc.size());
    m.rb_max = 24 * 64 * 128;
    m.d_rb = E.dalloc<GdpRollbackDesc>(desc.size());
    E.q.memcpy(m.d_rb, desc.data(), desc.size() * sizeof(GdpRollbackDesc)).wait();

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

// 4-gram exact history match: proposes up to 4 tokens on 4-gram match, or up to 6-7 on 5+ gram match (zero false-positive 3-gram bloat!)
static int look_propose(const MtpState& m, int32_t y_cur, int max_k, int32_t* out) {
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
    // Check if 5-gram also matches -> allow wider window (up to 7); on 4-gram only cap at 3 (T=4 single-pass R=4 GEMV!)
    const bool match5 = (p >= 4 && sz >= 6 && m.look_toks[static_cast<size_t>(p - 4)] == m.look_toks[sz - 5]);
    const int cap_k = std::min(max_k, match5 ? 7 : 3);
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

void mtp_begin_request(Engine& E, const int32_t* prompt, int n) {
    MtpState& m = E.mtp;
    if (!m.loaded) return;
    look_reset(m, prompt, n);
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
        if (te.dev) {
            std::memcpy(m.tok_h, tok + done, static_cast<size_t>(c) * sizeof(int32_t));
            E.q.memcpy(m.tok_d, m.tok_h, static_cast<size_t>(c) * sizeof(int32_t));
            embed_rows(E.q, te.code, te.dev, m.tok_d, m.emb, c, D, E.e8p);
        } else {
            for (int i = 0; i < c; ++i) {
                std::memcpy(m.emb_raw_h + static_cast<size_t>(i) * E.emb_row_bytes,
                            te.host + static_cast<size_t>(tok[done + i]) * E.emb_row_bytes, E.emb_row_bytes);
            }
            E.q.memcpy(m.emb_raw_d, m.emb_raw_h, static_cast<size_t>(c) * E.emb_row_bytes);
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
        if (done < N) E.q.wait();  // protect m.tok_h before next chunk overwrite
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
                mtp_step_body(E, h_in, h_out);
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
            mtp_step_body(E, h_in, h_out);
        }
    } else {
        mtp_step_body(E, h_in, h_out);
    }

    E.q.memcpy(m.h_proxy_out, m.d_proxy_out, sizeof(MtpProxyResult)).wait();
    return *m.h_proxy_out;
}

// One lossless speculative decode cycle: tries zero-cost 3-gram LOOK first (up to 7 drafts), else chains DMTP-5
// depth 1..max_depth with adaptive cost gating, runs ONE batched trunk verify with skipped full-accept GDP rollback,
// emits exact greedy tokens (accepted drafts + bonus token), and keeps MTP 8K KV ring + LOOK + context arena synced!
int mtp_spec_cycle(Engine& E, int32_t y_cur, int budget, std::vector<int32_t>& emitted, bool& stop) {
    MtpState& m = E.mtp;
    constexpr int32_t EOS = 2;
    emitted.clear();
    stop = false;
    ++m.cycles;

    const double td0 = now_s();
    const int max_win = std::min(MtpState::HIST_SLOTS - 1, std::max(0, budget - 1));
    int eff_max_d = std::max(1, std::min(m.max_depth, std::max(1, max_win)));
    // Adaptive cost gate: scale DMTP-5 chain depth and confidence threshold with acceptance and VRAM residency
    // so high-acceptance prompts (code/JSON/prose) keep full speedups while low-acceptance or tight-VRAM runs back off cleanly!
    const bool tight_vram = !E.ents.empty() && (static_cast<size_t>(E.n_resident) * 5u < E.ents.size() * 3u);
    if (m.ewma_ver[4] > 0.0 && m.ewma_ver[2] > 0.0 && m.ewma_ver[4] > 1.45 * m.ewma_ver[2] && m.ewma_acc < 0.42) {
        eff_max_d = std::min(eff_max_d, 2);
    }
    if (E.is_gguf && m.cycles >= 4) {
        if (m.ewma_acc < 0.28 || (tight_vram && m.ewma_acc < 0.36)) eff_max_d = std::min(eff_max_d, 1);
        else if (m.ewma_acc < 0.40 || tight_vram) eff_max_d = std::min(eff_max_d, 2);
    }

    int32_t chain[MtpState::HIST_SLOTS];
    int K = 0;
    bool used_look = false;
    if (budget > 1 && max_win > 0) {
        const int k_look = look_propose(m, y_cur, max_win, chain);
        if (k_look >= 2 || (k_look == 1 && eff_max_d == 1)) {
            K = k_look;
            used_look = true;
            ++m.look_cycles;
            m.look_drafted += static_cast<uint64_t>(K);
        } else {
            ++m.mtp_cycles;
            const int p0 = m.mpos;
            const MtpProxyResult pr1 = mtp_draft_step(E, y_cur, p0, 0);
            m.mpos = p0 + 1;
            const bool skip_low_conf = E.is_gguf && (
                (tight_vram && pr1.prob < 0.55f) ||
                (m.cycles >= 6 && m.ewma_acc < 0.28 && pr1.prob < 0.58f) ||
                (m.cycles >= 8 && m.ewma_acc < 0.34 && pr1.prob < 0.42f));
            if (!skip_low_conf) {
                chain[K++] = pr1.tok;
                MtpProxyResult prev = pr1;
                const int d_lim = (pr1.prob >= 0.72f && !tight_vram) ? std::max(eff_max_d, std::min(m.max_depth, std::max(1, max_win))) : eff_max_d;
                for (int d = 2; d <= d_lim; ++d) {
                    const float cut = (d >= 4) ? m.dcut_hi : m.dcut;
                    if (prev.tok == EOS || prev.prob < cut) break;
                    const MtpProxyResult pr = mtp_draft_step(E, prev.tok, p0 + d - 1, d);
                    chain[K++] = pr.tok;
                    prev = pr;
                }
                m.mtp_drafted += static_cast<uint64_t>(K);
            }
        }
    }
    m.drafted += static_cast<uint64_t>(K);
    const double tv0 = now_s();
    const double dt_draft = tv0 - td0;
    m.t_draft += dt_draft;
    if (!used_look && K > 0) m.ewma_draft = 0.85 * m.ewma_draft + 0.15 * (dt_draft / static_cast<double>(K));

    // Batched lossless trunk verification: [y_cur, chain[0..K-1]]
    int32_t vt[MtpState::HIST_SLOTS];
    vt[0] = y_cur;
    for (int i = 0; i < K; ++i) vt[i + 1] = chain[i];
    const int T = K + 1;
    const int pos0 = E.past;

    E.record_hist = (K > 0);
    E.prefill_chunk(vt, T, true, T);
    E.record_hist = false;

    argmax_rows(E.q, E.logits, E.V, E.am_d, T);
    E.q.memcpy(E.am_h, E.am_d, static_cast<size_t>(T) * sizeof(int32_t)).wait();

    int n_acc = 0;
    while (n_acc < K && E.am_h[n_acc] == chain[n_acc]) ++n_acc;
    for (int j = 0; j < n_acc; ++j) if (chain[j] == EOS) { n_acc = j; break; }
    if (n_acc > budget - 1) n_acc = std::max(0, budget - 1);

    const double tp0 = now_s();
    const double dt_ver = tp0 - tv0;
    m.t_verify += dt_ver;
    if (T >= 1 && T <= MtpState::HIST_SLOTS) {
        m.ewma_ver[T] = (m.ewma_ver[T] > 0.0) ? (0.85 * m.ewma_ver[T] + 0.15 * dt_ver) : dt_ver;
    }
    if (K > 0) {
        const double rate = static_cast<double>(n_acc) / static_cast<double>(K);
        m.ewma_acc = 0.85 * m.ewma_acc + 0.15 * rate;
    }

    // 1-launch GPU rollback of all 32 GDP layers to post-token slot n_acc (skipped on 100% accept!) + rewind DSA KV position!
    if (K > 0 && n_acc < K) gdp_rollback_all(E.q, m.d_rb, m.n_rb, n_acc, m.rb_max);
    E.past = pos0 + n_acc + 1;

    // Emit accepted drafts + bonus target token
    for (int j = 0; j < n_acc && !stop; ++j) {
        if (static_cast<int>(emitted.size()) >= budget) { stop = true; break; }
        emitted.push_back(chain[j]);
        if (chain[j] == EOS) stop = true;
    }
    const int32_t bonus = E.am_h[n_acc];
    if (!stop && static_cast<int>(emitted.size()) < budget) {
        emitted.push_back(bonus);
        if (bonus == EOS) stop = true;
    }
    m.accepted += static_cast<uint64_t>(n_acc);
    if (used_look) m.look_accepted += static_cast<uint64_t>(n_acc);
    else m.mtp_accepted += static_cast<uint64_t>(n_acc);
    m.emitted += static_cast<uint64_t>(emitted.size());

    // Update LOOK history + dynamic context arena + sync MTP 8K KV ring + save h_prev
    if (n_acc > 0) mtp_note_tokens(E, chain, n_acc);
    mtp_note_tokens(E, &bonus, 1);
    if (used_look) {
        // LOOK skipped mtp_draft_step(y_cur, p0, 0), so append (y_cur, h_prev) first to keep m.mpos 100% synced!
        mtp_forward_batch(E, &y_cur, m.h_prev, 1, true);
    }
    if (n_acc > 0) mtp_forward_batch(E, chain, E.hfin_raw, n_acc, true);
    E.q.memcpy(m.h_prev, E.hfin_raw + static_cast<size_t>(n_acc) * E.D, static_cast<size_t>(E.D) * 4);
    m.t_post += now_s() - tp0;
    return static_cast<int>(emitted.size());
}

}  // namespace ncsy
