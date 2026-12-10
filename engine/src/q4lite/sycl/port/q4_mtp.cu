// src/q4lite/q4_mtp.cu - see q4_mtp.hpp (1-Layer Co-Trained MTP Drafter + Lossless Speculative Decode, Gate G5).
#include "q4_mtp.hpp"

#include "q4_engine.hpp"
#include "q4_glue.hpp"
#include "ling32_kernels.hpp"
#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), (n ? n : 1) * sizeof(T)), what, err);
}

struct MtpTInfo {
    std::string fmt;
    std::vector<int64_t> shape;
    uint64_t off = 0, bytes = 0;
};

}  // namespace

// ================================================================================================ MtpModel
void MtpModel::release() {
    if (trunk_arena_) { cudaFree(trunk_arena_); trunk_arena_ = nullptr; }
    if (sec4_) { cudaFree(sec4_); sec4_ = nullptr; }
    if (d_experts_) { cudaFree(d_experts_); d_experts_ = nullptr; }
    h_experts_.clear();
    trunk_bytes_ = sec4_bytes_ = 0;
    w = MtpTrunk{};
}

bool MtpModel::load(const std::string& path, int device, std::string& err) {
    release();
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().layout != artifact::StrataLayout::Page16K) {
        err = "MTP file is not a 16 KiB .strata v1.1/v1.2 shard: " + path;
        return false;
    }

    std::map<std::string, MtpTInfo> T;
    try {
        const auto m = strata::ling32::json::json_parse(rd.manifest_json());
        const auto* role = m.get("shard_role");
        if (!role || role->str() != "mtp_drafter_1L") {
            err = "MTP manifest shard_role is not 'mtp_drafter_1L'";
            return false;
        }
        const auto& ts = m.at("trunk_tensors");
        for (size_t i = 0; i < ts.size(); ++i) {
            const auto& t = ts[i];
            MtpTInfo ti;
            ti.fmt = t.at("format").str();
            for (size_t d = 0; d < t.at("shape").size(); ++d) ti.shape.push_back(t.at("shape")[d].i());
            ti.off = static_cast<uint64_t>(t.at("offset").i());
            ti.bytes = static_cast<uint64_t>(t.at("bytes").i());
            T[t.at("name").str()] = std::move(ti);
        }
    } catch (const std::exception& ex) {
        err = std::string("MTP manifest: ") + ex.what();
        return false;
    }

    struct Req {
        std::string name;
        int64_t numel;
        bool as_bf16;
        void* slot_ptr;
        size_t byte_off;
    };
    std::vector<Req> reqs;
    size_t total_bytes = 0;
    auto plan_f32 = [&](const std::string& name, int64_t numel, const float** slot) {
        total_bytes = (total_bytes + 255) & ~size_t(255);
        reqs.push_back(Req{name, numel, false, slot, total_bytes});
        total_bytes += static_cast<size_t>(numel) * 4;
    };
    auto plan_bf16 = [&](const std::string& name, int64_t numel, const uint16_t** slot) {
        total_bytes = (total_bytes + 255) & ~size_t(255);
        reqs.push_back(Req{name, numel, true, slot, total_bytes});
        total_bytes += static_cast<size_t>(numel) * 2;
    };

    constexpr int64_t D = 2048, HD = 8192, R = 256, I = 512;
    plan_f32 ("mtp.pre_fc_norm_embedding.weight", D,      &w.pre_emb_norm);
    plan_f32 ("mtp.pre_fc_norm_hidden.weight",    HD,     &w.pre_hid_norm);
    plan_bf16("mtp.fc_embedding.weight",          D * D,  &w.fc_emb);
    plan_bf16("mtp.fc_hidden.weight",             D * D,  &w.fc_hid);

    plan_f32 ("mtp.layers.0.attn_hyper_connection.hc_norm.weight",               HD,      &w.ahc_norm);
    plan_bf16("mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", R * HD,  &w.ahc_down);
    plan_bf16("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",   HD * R,  &w.ahc_up);
    plan_bf16("mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",   4 * HD,  &w.ahc_inj);

    plan_f32 ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight",                HD,      &w.mhc_norm);
    plan_bf16("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",  R * HD,  &w.mhc_down);
    plan_bf16("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",    HD * R,  &w.mhc_up);
    plan_bf16("mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",    4 * HD,  &w.mhc_inj);

    plan_f32 ("mtp.hyper_connection_mixer.hc_norm.weight",                       HD,      &w.fhc_norm);
    plan_bf16("mtp.hyper_connection_mixer.input_mix_weight_down.weight",         R * HD,  &w.fhc_down);
    plan_bf16("mtp.hyper_connection_mixer.input_mix_weight_up.weight",           HD * R,  &w.fhc_up);

    plan_bf16("mtp.layers.0.self_attn.q_proj.weight",                 8192 * D,    &w.q_proj);
    plan_bf16("mtp.layers.0.self_attn.k_proj.weight",                 512 * D,     &w.k_proj);
    plan_bf16("mtp.layers.0.self_attn.v_proj.weight",                 512 * D,     &w.v_proj);
    plan_bf16("mtp.layers.0.self_attn.o_proj.weight",                 D * 4096,    &w.o_proj);
    plan_f32 ("mtp.layers.0.self_attn.q_norm.weight",                 256,         &w.q_norm);
    plan_f32 ("mtp.layers.0.self_attn.k_norm.weight",                 256,         &w.k_norm);
    plan_bf16("mtp.layers.0.self_attn.indexer.index_qk_proj.weight",  640 * D,     &w.ix_qk);
    plan_f32 ("mtp.layers.0.self_attn.indexer.q_layernorm.weight",    128,         &w.ix_q_ln);
    plan_f32 ("mtp.layers.0.self_attn.indexer.k_layernorm.weight",    128,         &w.ix_k_ln);

    plan_f32 ("mtp.layers.0.mlp.gate.weight",                         256 * D,     &w.router);
    plan_bf16("mtp.layers.0.mlp.shared_expert.gate_proj.weight",      I * D,       &w.sh_g);
    plan_bf16("mtp.layers.0.mlp.shared_expert.up_proj.weight",        I * D,       &w.sh_u);
    plan_bf16("mtp.layers.0.mlp.shared_expert.down_proj.weight",      D * I,       &w.sh_d);
    plan_f32 ("mtp.layers.0.mlp.shared_expert_gate.weight",           D,           &w.sh_gate);

    const uint64_t sec1_base = rd.header().sections[1].file_offset;
    std::vector<uint8_t> h_trunk(total_bytes, 0);
    std::vector<uint16_t> bf_tmp;
    std::vector<float> f32_tmp;
    for (const Req& r : reqs) {
        auto it = T.find(r.name);
        if (it == T.end()) { err = "MTP missing trunk tensor: " + r.name; return false; }
        int64_t ne = 1;
        for (int64_t d : it->second.shape) ne *= d;
        if (ne != r.numel) { err = "MTP shape mismatch on " + r.name; return false; }
        uint8_t* dst = h_trunk.data() + r.byte_off;
        if (r.as_bf16) {
            uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
            if (it->second.fmt == "BF16") {
                if (!rd.read_at(sec1_base + it->second.off, dst16, static_cast<size_t>(r.numel) * 2, err)) return false;
            } else if (it->second.fmt == "F32") {
                f32_tmp.resize(static_cast<size_t>(r.numel));
                if (!rd.read_at(sec1_base + it->second.off, f32_tmp.data(), static_cast<size_t>(r.numel) * 4, err)) return false;
                for (int64_t i = 0; i < r.numel; ++i) dst16[i] = f32_to_bf16(f32_tmp[static_cast<size_t>(i)]);
            } else {
                err = "MTP unsupported trunk format " + it->second.fmt + " on " + r.name;
                return false;
            }
        } else {
            float* dst32 = reinterpret_cast<float*>(dst);
            if (it->second.fmt == "BF16") {
                bf_tmp.resize(static_cast<size_t>(r.numel));
                if (!rd.read_at(sec1_base + it->second.off, bf_tmp.data(), static_cast<size_t>(r.numel) * 2, err)) return false;
                for (int64_t i = 0; i < r.numel; ++i) dst32[i] = bf16_to_f32(bf_tmp[static_cast<size_t>(i)]);
            } else if (it->second.fmt == "F32") {
                if (!rd.read_at(sec1_base + it->second.off, dst32, static_cast<size_t>(r.numel) * 4, err)) return false;
            } else {
                err = "MTP unsupported trunk format " + it->second.fmt + " on " + r.name;
                return false;
            }
        }
    }

    const auto& dir = rd.expert_directory();
    if (dir.size() != 256) { err = "MTP expected 256 experts in Section 3, got " + std::to_string(dir.size()); return false; }
    h_experts_.resize(256);
    std::vector<uint8_t> h_sec4;
    h_sec4.reserve(200ull << 20);
    uint16_t ones_f16[512];
    for (int i = 0; i < 512; ++i) ones_f16[i] = 0x3C00u;

    std::vector<uint8_t> body;
    const size_t sb_gu = (1024 * 2048) / 256;
    for (size_t eid = 0; eid < 256; ++eid) {
        const auto& ent = dir[eid];
        if (!rd.read_expert_body(eid, body, err)) return false;
        const size_t gu_b = sb_gu * static_cast<size_t>(sb_bytes(ent.gu_code_id));
        const size_t gu_al = (gu_b + 255) & ~size_t(255);
        const bool has_sxd = (ent.dn_offset >= 1024 + gu_b);

        h_sec4.resize((h_sec4.size() + 255) & ~size_t(255));
        const uint64_t dst_off = h_sec4.size();
        if (has_sxd) {
            h_sec4.insert(h_sec4.end(), body.begin(), body.end());
            ExpertDesc d{};
            d.off = dst_off; d.gu_code = ent.gu_code_id; d.dn_code = ent.dn_code_id;
            d.dn_off = ent.dn_offset; d.body_bytes = ent.body_bytes;
            h_experts_[eid] = d;
        } else {
            if (ent.dn_offset != gu_al) {
                err = "MTP expert " + std::to_string(eid) + " unexpected dn_offset " + std::to_string(ent.dn_offset);
                return false;
            }
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(ones_f16);
            h_sec4.insert(h_sec4.end(), p1, p1 + 1024);
            h_sec4.insert(h_sec4.end(), body.begin(), body.end());
            ExpertDesc d{};
            d.off = dst_off; d.gu_code = ent.gu_code_id; d.dn_code = ent.dn_code_id;
            d.dn_off = ent.dn_offset + 1024; d.body_bytes = static_cast<uint32_t>(body.size() + 1024);
            h_experts_[eid] = d;
        }
    }

    if (!cu_ok(cudaSetDevice(device), "MTP cudaSetDevice", err)) return false;
    trunk_bytes_ = total_bytes;
    sec4_bytes_  = h_sec4.size();
    if (!dalloc(&trunk_arena_, total_bytes, "MTP trunk", err) ||
        !dalloc(&sec4_, h_sec4.size(), "MTP experts", err) ||
        !dalloc(&d_experts_, 256, "MTP expert dir", err)) {
        release();
        return false;
    }
    if (!cu_ok(cudaMemcpy(trunk_arena_, h_trunk.data(), trunk_bytes_, cudaMemcpyHostToDevice), "MTP trunk H2D", err) ||
        !cu_ok(cudaMemcpy(sec4_, h_sec4.data(), sec4_bytes_, cudaMemcpyHostToDevice), "MTP experts H2D", err) ||
        !cu_ok(cudaMemcpy(d_experts_, h_experts_.data(), 256 * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP dir H2D", err)) {
        release();
        return false;
    }
    for (const Req& r : reqs) {
        if (r.as_bf16) *static_cast<const uint16_t**>(r.slot_ptr) = reinterpret_cast<const uint16_t*>(trunk_arena_ + r.byte_off);
        else *static_cast<const float**>(r.slot_ptr) = reinterpret_cast<const float*>(trunk_arena_ + r.byte_off);
    }
    return true;
}

// ================================================================================================ MtpEngine
struct MtpEngine::Impl {
    cudaStream_t s = nullptr;
    int device = 0;
    int max_n = 0, max_ctx = 0;
    int mtp_vocab = 65536;

    AttnShape as{};
    AttnOptions attn_opt{};
    AttnWeights attn_w{};
    AttnState attn_st{};
    AttnScratch attn_sc{};
    AttnVerifyBuf attn_vb{};
    void* attn_arena = nullptr;

    gpu::GroupWork gw{};

    int* d_ids = nullptr;
    int* d_ridx = nullptr;
    int* d_top1 = nullptr;

    float *d_x = nullptr, *d_xr = nullptr, *d_emb = nullptr, *d_en = nullptr, *d_e2 = nullptr;
    float *d_Rm = nullptr, *d_Rnext = nullptr, *d_r39_cur = nullptr, *d_r39_win = nullptr;
    float *d_hn = nullptr, *d_u = nullptr, *d_t = nullptr, *d_raw = nullptr, *d_y = nullptr;
    float *pj_q = nullptr, *pj_k = nullptr, *pj_v = nullptr, *pj_ix = nullptr, *pj_o = nullptr;
    float *d_rlog = nullptr, *d_rw = nullptr, *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_a = nullptr, *d_sh_y = nullptr, *d_sg = nullptr;
    float *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    float *d_lg = nullptr;
    L::Q8Blk *d_q8_in = nullptr, *d_q8_mid = nullptr;

    bool step_batch(const GpuModel& main, const MtpModel& mtp, const float* d_R_in, const int* h_ids, int N, int pos0,
                    float* d_Rout, int* h_top1, AttnVerifyBuf* vb, std::string& err) {
        const Q4Cfg& c = main.cfg;
        const MtpTrunk& W = mtp.w;
        const int D = c.D, HD = c.hcD();

        if (!cu_ok(cudaMemcpyAsync(d_ids, h_ids, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
        L::embed_s8k(main.embed.p, D, d_ids, N, d_x, s);
        L::fwht128(d_x, d_emb, N, D, s);

        gpu::rmsnorm_1pw(d_emb, W.pre_emb_norm, N, D, c.eps, d_en, s);
        gpu::gemv_bf16(W.fc_emb, D, D, d_en, N, d_e2, s);

        gpu::rmsnorm_1pw(d_R_in, W.pre_hid_norm, N, HD, c.eps, d_hn, s);
        gpu::gemv_bf16(W.fc_hid, D, D, d_hn, N * c.hc, d_Rout, s);
        gpu::mtp_add_emb(d_Rout, d_e2, N, c.hc, D, s);

        gpu::hc_norm(d_Rout, W.ahc_norm, N, c.hc, D, c.eps, d_hn, s);
        gpu::gemv_bf16(W.ahc_down, c.hc_rank, HD, d_hn, N, d_t, s);
        gpu::hc_down_act(d_t, N, c.hc_rank, c.hc, s);
        gpu::gemv_bf16(W.ahc_up, HD, c.hc_rank, d_t, N, d_u, s);
        gpu::hc_mix(d_u, d_hn, N, c.hc, D, d_x, s);

        if (!h_top1) {
            gpu::gemv_bf16(W.q_proj, 2 * c.q_dim(), D, d_x, N, pj_q, s);
            gpu::gemv_bf16(W.k_proj, c.kv_dim(), D, d_x, N, pj_k, s);
            gpu::gemv_bf16(W.v_proj, c.kv_dim(), D, d_x, N, pj_v, s);
            gpu::gemv_bf16(W.ix_qk, as.ix_width(), D, d_x, N, pj_ix, s);
            return attn_run(as, attn_w, attn_st, attn_sc, pj_q, pj_k, pj_v, pj_ix, N, pos0, pj_o, s, err, attn_opt, vb);
        }

        gpu::gemv_bf16(W.ahc_inj, c.hc, HD, d_hn, N, d_raw, s);
        gpu::gemv_bf16(W.q_proj, 2 * c.q_dim(), D, d_x, N, pj_q, s);
        gpu::gemv_bf16(W.k_proj, c.kv_dim(), D, d_x, N, pj_k, s);
        gpu::gemv_bf16(W.v_proj, c.kv_dim(), D, d_x, N, pj_v, s);
        gpu::gemv_bf16(W.ix_qk, as.ix_width(), D, d_x, N, pj_ix, s);
        if (!attn_run(as, attn_w, attn_st, attn_sc, pj_q, pj_k, pj_v, pj_ix, N, pos0, pj_o, s, err, attn_opt, vb)) return false;
        gpu::gemv_bf16(W.o_proj, D, c.q_dim(), pj_o, N, d_y, s);
        gpu::hc_inject(d_Rout, d_y, d_raw, N, c.hc, D, s);

        gpu::hc_norm(d_Rout, W.mhc_norm, N, c.hc, D, c.eps, d_hn, s);
        gpu::gemv_bf16(W.mhc_down, c.hc_rank, HD, d_hn, N, d_t, s);
        gpu::hc_down_act(d_t, N, c.hc_rank, c.hc, s);
        gpu::gemv_bf16(W.mhc_up, HD, c.hc_rank, d_t, N, d_u, s);
        gpu::hc_mix_rot(d_u, d_hn, N, c.hc, D, d_x, d_xr, d_q8_in, true, s);
        gpu::gemv_bf16(W.mhc_inj, c.hc, HD, d_hn, N, d_raw, s);

        gpu::gemv2_f32(W.router, c.n_exp, d_rlog, W.sh_gate, 1, d_sg, D, d_x, N, s);
        gpu::route_topk(d_rlog, N, c.n_exp, c.top_k, c.norm_topk, d_ridx, d_rw, s);

        gpu::gemv_bf16(W.sh_g, c.I_shared, D, d_x, N, d_sh_g, s);
        gpu::gemv_bf16(W.sh_u, c.I_shared, D, d_x, N, d_sh_u, s);
        gpu::swiglu_f32(d_sh_g, d_sh_u, N * c.I_shared, d_sh_a, s);
        gpu::gemv_bf16(W.sh_d, D, c.I_shared, d_sh_a, N, d_sh_y, s);

        gpu::moe_gu(mtp.sec4_, mtp.d_experts_, 0, d_ridx, N, c.top_k, c.n_exp, D, c.I_moe, d_q8_in, true, d_gu, s, nullptr);
        gpu::moe_act(mtp.sec4_, mtp.d_experts_, 0, d_ridx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_q8_mid, true, s, nullptr);
        gpu::moe_dn(mtp.sec4_, mtp.d_experts_, 0, d_ridx, N, c.top_k, c.n_exp, D, c.I_moe, d_q8_mid, true, d_ye, s, nullptr);

        gpu::moe_merge(d_ye, d_rw, d_sh_y, d_sg, N, c.top_k, D, d_y, s);
        gpu::hc_inject(d_Rout, d_y, d_raw, N, c.hc, D, s);

        const float* r_last = d_Rout + static_cast<size_t>(N - 1) * HD;
        gpu::hc_norm(r_last, W.fhc_norm, 1, c.hc, D, c.eps, d_hn, s);
        gpu::gemv_bf16(W.fhc_down, c.hc_rank, HD, d_hn, 1, d_t, s);
        gpu::hc_down_act(d_t, 1, c.hc_rank, c.hc, s);
        gpu::gemv_bf16(W.fhc_up, HD, c.hc_rank, d_t, 1, d_u, s);
        gpu::hc_mix_rot(d_u, d_hn, 1, c.hc, D, d_x, d_xr, d_q8_in, true, s);
        const int v_draft = (mtp_vocab > 0 && mtp_vocab < c.V) ? mtp_vocab : c.V;
        DevMat head_sub = main.head;
        head_sub.rows = v_draft;
        gemv_dense(head_sub, d_q8_in, true, 1, d_lg, v_draft, s);
        gpu::argmax_rows(d_lg, 1, v_draft, d_top1, s);
        if (!cu_ok(cudaMemcpyAsync(h_top1, d_top1, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP top1 D2H", err)) return false;
        if (!cu_ok(cudaStreamSynchronize(s), "MTP step sync", err)) return false;
        return true;
    }
};

MtpEngine::MtpEngine() : p_(new Impl) {}
MtpEngine::~MtpEngine() { destroy(); delete p_; p_ = nullptr; }

void MtpEngine::set_mtp_vocab(int v) { if (p_) p_->mtp_vocab = v; }
int MtpEngine::mtp_vocab() const { return p_ ? p_->mtp_vocab : 65536; }
const float* MtpEngine::device_last_r39() const { return p_ ? p_->d_r39_cur : nullptr; }

size_t MtpEngine::estimate_vram_bytes(const Q4Cfg& c, int max_tokens, int max_ctx) {
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const int mn = std::max(max_tokens, 16);
    const int mc = ((max_ctx + 3) / 4) * 4;
    AttnShape as{};
    as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
    as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;
    const size_t attn_b = al(attn_scratch_bytes(as, mn, mc)) + al(attn_state_bytes(as, mc)) +
                          al(static_cast<size_t>(2 * as.hd + 2 * as.ixd) * 4) + al(attn_verify_bytes(as));
    const size_t M = static_cast<size_t>(mn), D = c.D, HD = c.hcD();
    const size_t sc_b = M * (6 * D + 3 * HD + c.hc_rank + c.hc + 2 * c.q_dim() + 2 * c.kv_dim() + as.ix_width() + c.q_dim() +
                             c.n_exp + c.top_k + 3 * c.I_shared + 1 + c.top_k * (3 * c.I_moe + D)) * 4 +
                        (33 * HD + static_cast<size_t>(c.V)) * 4 + (32ull << 20);
    return attn_b + sc_b;
}

bool MtpEngine::init(const GpuModel& main_model, const MtpModel& mtp_model, int max_tokens, int max_ctx, int device, std::string& err, int mtp_vocab) {
    destroy();
    main_ = &main_model;
    mtp_  = &mtp_model;
    const Q4Cfg& c = main_model.cfg;
    p_->device = device;
    p_->max_n = std::max(max_tokens, 16);
    p_->max_ctx = ((max_ctx + 3) / 4) * 4;
    p_->mtp_vocab = mtp_vocab;
    if (!cu_ok(cudaSetDevice(device), "MTP init setDevice", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&p_->s, cudaStreamNonBlocking), "MTP stream", err)) return false;

    AttnShape& as = p_->as;
    as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
    as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;

    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t asc_b = al(attn_scratch_bytes(as, p_->max_n, p_->max_ctx));
    const size_t ast_b = al(attn_state_bytes(as, p_->max_ctx));
    const size_t gam_b = al(static_cast<size_t>(2 * as.hd + 2 * as.ixd) * 4);
    const size_t avb_b = al(attn_verify_bytes(as));
    if (!cu_ok(cudaMalloc(&p_->attn_arena, asc_b + ast_b + gam_b + avb_b), "MTP attn arena", err)) return false;
    uint8_t* ap = static_cast<uint8_t*>(p_->attn_arena);
    if (!attn_scratch_assign(as, p_->max_n, p_->max_ctx, ap, p_->attn_sc)) { err = "MTP attn scratch"; return false; }
    ap += asc_b;
    if (!attn_state_assign(as, p_->max_ctx, ap, p_->attn_st)) { err = "MTP attn state"; return false; }
    ap += ast_b;
    float* gam = reinterpret_cast<float*>(ap);
    ap += gam_b;
    attn_gamma_1pw(mtp_model.w.q_norm, gam, as.hd, p_->s);
    attn_gamma_1pw(mtp_model.w.k_norm, gam + as.hd, as.hd, p_->s);
    attn_gamma_1pw(mtp_model.w.ix_q_ln, gam + 2 * as.hd, as.ixd, p_->s);
    attn_gamma_1pw(mtp_model.w.ix_k_ln, gam + 2 * as.hd + as.ixd, as.ixd, p_->s);
    p_->attn_w = AttnWeights{gam, gam + as.hd, gam + 2 * as.hd, gam + 2 * as.hd + as.ixd};
    if (!attn_verify_assign(as, ap, p_->attn_vb)) { err = "MTP attn verify"; return false; }

    const size_t M = static_cast<size_t>(p_->max_n), D = c.D, HD = c.hcD();
    const bool ok =
        dalloc(&p_->d_ids, M, "mtp ids", err) &&
        dalloc(&p_->d_ridx, M * c.top_k, "mtp ridx", err) &&
        dalloc(&p_->d_top1, 16, "mtp top1", err) &&
        dalloc(&p_->d_x, M * D, "mtp x", err) &&
        dalloc(&p_->d_xr, M * D, "mtp xr", err) &&
        dalloc(&p_->d_emb, M * D, "mtp emb", err) &&
        dalloc(&p_->d_en, M * D, "mtp en", err) &&
        dalloc(&p_->d_e2, M * D, "mtp e2", err) &&
        dalloc(&p_->d_Rm, M * HD, "mtp Rm", err) &&
        dalloc(&p_->d_Rnext, 16 * HD, "mtp Rnext", err) &&
        dalloc(&p_->d_r39_cur, HD, "mtp r39_cur", err) &&
        dalloc(&p_->d_r39_win, 16 * HD, "mtp r39_win", err) &&
        dalloc(&p_->d_hn, M * HD, "mtp hn", err) &&
        dalloc(&p_->d_u, M * HD, "mtp u", err) &&
        dalloc(&p_->d_t, M * c.hc_rank, "mtp t", err) &&
        dalloc(&p_->d_raw, M * c.hc, "mtp raw", err) &&
        dalloc(&p_->d_y, M * D, "mtp y", err) &&
        dalloc(&p_->pj_q, M * 2 * c.q_dim(), "mtp pj_q", err) &&
        dalloc(&p_->pj_k, M * c.kv_dim(), "mtp pj_k", err) &&
        dalloc(&p_->pj_v, M * c.kv_dim(), "mtp pj_v", err) &&
        dalloc(&p_->pj_ix, M * as.ix_width(), "mtp pj_ix", err) &&
        dalloc(&p_->pj_o, M * c.q_dim(), "mtp pj_o", err) &&
        dalloc(&p_->d_rlog, M * c.n_exp, "mtp rlog", err) &&
        dalloc(&p_->d_rw, M * c.top_k, "mtp rw", err) &&
        dalloc(&p_->d_sh_g, M * c.I_shared, "mtp sh_g", err) &&
        dalloc(&p_->d_sh_u, M * c.I_shared, "mtp sh_u", err) &&
        dalloc(&p_->d_sh_a, M * c.I_shared, "mtp sh_a", err) &&
        dalloc(&p_->d_sh_y, M * D, "mtp sh_y", err) &&
        dalloc(&p_->d_sg, M, "mtp sg", err) &&
        dalloc(&p_->d_gu, M * c.top_k * 2 * c.I_moe, "mtp gu", err) &&
        dalloc(&p_->d_act, M * c.top_k * c.I_moe, "mtp act", err) &&
        dalloc(&p_->d_ye, M * c.top_k * D, "mtp ye", err) &&
        dalloc(&p_->d_lg, static_cast<size_t>(c.V), "mtp lg", err) &&
        dalloc(&p_->d_q8_in, M * (D / 64), "mtp q8_in", err) &&
        dalloc(&p_->d_q8_mid, M * c.top_k * (c.I_moe / 64), "mtp q8_mid", err);
    if (!ok) return false;
    if (!gpu::grouped_alloc(p_->gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "MTP grouped_alloc failed"; return false; }
    reset();
    return true;
}

void MtpEngine::destroy() {
    if (!p_) return;
    gpu::grouped_free(p_->gw);
    if (p_->attn_arena) { cudaFree(p_->attn_arena); p_->attn_arena = nullptr; }
    float** fp[] = {&p_->d_x, &p_->d_xr, &p_->d_emb, &p_->d_en, &p_->d_e2, &p_->d_Rm, &p_->d_Rnext, &p_->d_r39_cur, &p_->d_r39_win,
                    &p_->d_hn, &p_->d_u, &p_->d_t, &p_->d_raw, &p_->d_y, &p_->pj_q, &p_->pj_k, &p_->pj_v, &p_->pj_ix, &p_->pj_o,
                    &p_->d_rlog, &p_->d_rw, &p_->d_sh_g, &p_->d_sh_u, &p_->d_sh_a, &p_->d_sh_y, &p_->d_sg,
                    &p_->d_gu, &p_->d_act, &p_->d_ye, &p_->d_lg};
    for (float** q : fp) if (*q) { cudaFree(*q); *q = nullptr; }
    if (p_->d_q8_in) { cudaFree(p_->d_q8_in); p_->d_q8_in = nullptr; }
    if (p_->d_q8_mid) { cudaFree(p_->d_q8_mid); p_->d_q8_mid = nullptr; }
    if (p_->d_ids) { cudaFree(p_->d_ids); p_->d_ids = nullptr; }
    if (p_->d_ridx) { cudaFree(p_->d_ridx); p_->d_ridx = nullptr; }
    if (p_->d_top1) { cudaFree(p_->d_top1); p_->d_top1 = nullptr; }
    if (p_->s) { cudaStreamDestroy(p_->s); p_->s = nullptr; }
    main_ = nullptr;
    mtp_ = nullptr;
    pos_ = 0;
}

void MtpEngine::reset() {
    pos_ = 0;
    if (p_ && p_->attn_st.k_pool) {
        attn_state_reset(p_->as, p_->attn_st, p_->s);
        cudaStreamSynchronize(p_->s);
    }
}

bool MtpEngine::prefill_kv(const float* d_R_prev, const int* next_ids, int N, std::string& err) {
    if (N <= 0) return true;
    int done = 0;
    while (done < N) {
        const int n = std::min(p_->max_n, N - done);
        if (!p_->step_batch(*main_, *mtp_, d_R_prev + static_cast<size_t>(done) * main_->cfg.hcD(), next_ids + done, n, pos_, p_->d_Rm, nullptr, nullptr, err))
            return false;
        pos_ += n;
        done += n;
    }
    return cu_ok(cudaStreamSynchronize(p_->s), "MTP prefill sync", err);
}

bool MtpEngine::generate_greedy(Q4Engine& main_eng, int first_tok, const float* d_last_r39, int gen_tokens, int draft_k,
                                std::vector<int>& out_tokens, MtpStats& stats, std::string& err,
                                const int* prompt_ids, int prompt_len) {
    if (gen_tokens <= 0) return true;
    out_tokens.push_back(first_tok);
    int emitted = 1;
    if (emitted >= gen_tokens) return true;

    const size_t HD = main_->cfg.hcD();
    if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, d_last_r39, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP init r39", err)) return false;

    static const bool use_pld = (!std::getenv("STRATA_Q4_PLD") || std::atoi(std::getenv("STRATA_Q4_PLD")) != 0);
    std::vector<int> hist;
    if (use_pld && prompt_ids && prompt_len > 0) {
        const int tail = std::min(prompt_len, 16384);
        hist.assign(prompt_ids + (prompt_len - tail), prompt_ids + prompt_len);
    }
    hist.push_back(first_tok);

    int cur_tok = first_tok;
    int draft_tok[8] = {};
    std::vector<int> win;
    std::vector<int> v_top1;

    while (emitted < gen_tokens) {
        const int rem = gen_tokens - emitted;
        int K = std::max(0, std::min({draft_k, rem - 1, 6}));
        bool used_pld = false;

        // Lossless Prompt+Output Suffix N-Gram Lookup (PLD): zero-cost multi-token draft when last 4/3 tokens match earlier span!
        if (use_pld && rem - 1 >= 2 && hist.size() >= 8) {
            const int H = static_cast<int>(hist.size());
            const int s_lo = std::max(0, H - 8192);
            int m_end = -1;
            for (int ng = 4; ng >= 3 && m_end < 0; --ng) {
                const int a0 = H - ng;
                for (int i = H - 3; i >= s_lo + ng - 1; --i) {
                    bool eq = true;
                    for (int j = 0; j < ng; ++j) {
                        if (hist[static_cast<size_t>(i - ng + 1 + j)] != hist[static_cast<size_t>(a0 + j)]) { eq = false; break; }
                    }
                    if (eq && (H - 1 - i) >= 2) { m_end = i; break; }
                }
            }
            if (m_end >= 0) {
                const int k_pld = std::min({rem - 1, 6, H - 1 - m_end});
                if (k_pld >= 2) {
                    K = k_pld;
                    used_pld = true;
                    for (int k = 0; k < K; ++k) draft_tok[k] = hist[static_cast<size_t>(m_end + 1 + k)];
                    stats.draft_proposed += K;
                    for (int k = 0; k < K; ++k) stats.step_proposed[k]++;
                }
            }
        }

        const auto td0 = std::chrono::steady_clock::now();
        if (!used_pld) {
            for (int k = 0; k < K; ++k) {
                const float* r_in = (k == 0) ? p_->d_r39_cur : ((k & 1) ? p_->d_Rm : p_->d_Rnext);
                float* r_out      = (k & 1) ? p_->d_Rnext : p_->d_Rm;
                const int tok_in  = (k == 0) ? cur_tok : draft_tok[k - 1];
                AttnVerifyBuf* vb = (k == 0) ? &p_->attn_vb : nullptr;
                if (!p_->step_batch(*main_, *mtp_, r_in, &tok_in, 1, pos_ + k, r_out, &draft_tok[k], vb, err)) return false;
                stats.draft_proposed++;
                stats.step_proposed[k]++;
            }
        }
        const auto td1 = std::chrono::steady_clock::now();
        stats.draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        win.resize(static_cast<size_t>(1 + K));
        win[0] = cur_tok;
        for (int k = 0; k < K; ++k) win[static_cast<size_t>(1 + k)] = draft_tok[k];

        const auto tv0 = std::chrono::steady_clock::now();
        if (K > 0) main_eng.checkpoint();
        if (!main_eng.forward_top1(win.data(), 1 + K, v_top1, err)) return false;

        int acc = 0;
        while (acc < K && v_top1[static_cast<size_t>(acc)] == draft_tok[acc]) {
            stats.draft_accepted++;
            stats.step_accepted[acc]++;
            ++acc;
        }
        stats.verify_cycles++;

        for (int j = 0; j < acc && emitted < gen_tokens; ++j) {
            out_tokens.push_back(draft_tok[j]);
            hist.push_back(draft_tok[j]);
            ++emitted;
        }
        const int next_tok = v_top1[static_cast<size_t>(acc)];
        if (emitted < gen_tokens) {
            out_tokens.push_back(next_tok);
            hist.push_back(next_tok);
            ++emitted;
        }

        const bool more = (emitted < gen_tokens);
        if (more) {
            if (used_pld) {
                // Assemble [d_r39_cur (prev), main R39[0 .. acc - 1]] into d_r39_win[0 .. acc] for batched KV populate!
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win, p_->d_r39_cur, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD r39[0]", err))
                    return false;
                if (acc > 0) {
                    if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win + HD, main_eng.device_last_streams(), static_cast<size_t>(acc) * HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD r39[1..acc]", err))
                        return false;
                }
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, main_eng.device_last_streams() + static_cast<size_t>(acc) * HD, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD next r39", err))
                    return false;
            } else {
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win, main_eng.device_last_streams(), static_cast<size_t>(acc + 1) * HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP save win R39", err))
                    return false;
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, p_->d_r39_win + static_cast<size_t>(acc) * HD, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP set next R39", err))
                    return false;
            }
        }
        if (K > 0) {
            if (!main_eng.rollback(1 + acc, err)) return false;
        }
        const auto tv1 = std::chrono::steady_clock::now();
        stats.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        if (!more) break;

        if (used_pld) {
            if (!p_->step_batch(*main_, *mtp_, p_->d_r39_win, win.data(), 1 + acc, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
            pos_ += 1 + acc;
        } else if (K > 0) {
            if (!attn_rollback(p_->as, p_->attn_w, p_->attn_st, p_->attn_sc, p_->attn_vb, 1, p_->s, err, p_->attn_opt)) return false;
            pos_ += 1;
            if (acc > 0) {
                if (!p_->step_batch(*main_, *mtp_, p_->d_r39_win, draft_tok, acc, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
                pos_ += acc;
            }
        } else {
            if (!p_->step_batch(*main_, *mtp_, p_->d_r39_cur, &cur_tok, 1, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
            pos_ += 1;
        }
        cur_tok = next_tok;
    }
    return true;
}

namespace {

bool mtp_finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97) {
        if (!std::isfinite(lg[i])) return false;
    }
    return true;
}

void mtp_apply_penalties(float* lg, int V, const MtpSampleParams& sp, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!sp.has_penalty() || sp.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = sp.pen_last_n < 0 ? 0 : std::max(0, n - sp.pen_last_n);
    if (sp.pen_from >= 0) lo = std::max(lo, std::min(sp.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) {
        if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    }
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (sp.pen_repeat != 1.0f) x = x > 0 ? x / sp.pen_repeat : x * sp.pen_repeat;
        x -= sp.pen_freq * static_cast<float>(b - a) + sp.pen_present;
        a = b;
    }
}

// Exact speculative rejection against deterministic draft token `draft_id` (Q(draft_id) = 1.0, Q(other) = 0.0):
//   - Accept `draft_id` with probability P(draft_id) -> Pr[emit draft_id] = P(draft_id)
//   - On reject (prob 1 - P(draft_id)), sample from {P(x) : x != draft_id} / (1 - P(draft_id)) -> Pr[emit y] = P(y).
// When draft_id < 0, simply draws one sample from P.
int mtp_sample_or_verify(const float* lg, int V, const MtpSampleParams& sp, int draft_id, bool& accepted, std::mt19937_64& rng) {
    accepted = false;
    if (sp.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) {
            if (lg[i] > lg[best]) best = i;
        }
        if (draft_id >= 0 && best == draft_id) accepted = true;
        return best;
    }
    const int K = std::min(std::max(1, sp.top_k), 64);
    int idx[64];
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    double pr[64], z = 0.0;
    for (int i = 0; i < n; ++i) {
        pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / sp.temperature);
        z += pr[i];
    }
    int cut = n;
    if (sp.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && pr[c2] >= sp.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    if (sp.top_p < 1.0f) {
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += pr[i] / z;
            if (acc >= sp.top_p) { cut = i + 1; break; }
        }
    }
    double zc = 0.0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    double prob[64];
    int j_draft = -1;
    for (int i = 0; i < cut; ++i) {
        prob[i] = pr[i] / std::max(1e-30, zc);
        if (idx[i] == draft_id) j_draft = i;
    }
    if (draft_id >= 0) {
        const double p_d = (j_draft >= 0) ? prob[j_draft] : 0.0;
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        if (u < p_d) {
            accepted = true;
            return draft_id;
        }
        double rem_mass = 0.0;
        for (int i = 0; i < cut; ++i) {
            if (i != j_draft) rem_mass += prob[i];
        }
        if (rem_mass <= 1e-12) {
            accepted = true;
            return draft_id;
        }
        double r = std::uniform_real_distribution<double>(0.0, rem_mass)(rng);
        for (int i = 0; i < cut; ++i) {
            if (i == j_draft) continue;
            r -= prob[i];
            if (r <= 0.0) return idx[i];
        }
        for (int i = cut - 1; i >= 0; --i) {
            if (i != j_draft) return idx[i];
        }
        return draft_id;
    }
    double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (int i = 0; i < cut; ++i) {
        r -= prob[i];
        if (r <= 0.0) return idx[i];
    }
    return idx[cut - 1];
}

}  // namespace

bool MtpEngine::generate_serve(Q4Engine& main_eng, int first_tok, const float* d_last_r39,
                               int max_more_tokens, int draft_k, const MtpSampleParams& sp, std::mt19937_64& rng,
                               std::vector<int>& seq_tokens,
                               const std::function<bool(int)>& on_token,
                               const std::function<bool()>& should_stop,
                               bool& hit_nonfinite, MtpStats& stats, std::string& err) {
    hit_nonfinite = false;
    if (max_more_tokens <= 0) return true;

    const int V = main_->cfg.V;
    const size_t HD = main_->cfg.hcD();
    if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, d_last_r39, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP serve init r39", err))
        return false;

    static const bool use_pld = (!std::getenv("STRATA_Q4_PLD") || std::atoi(std::getenv("STRATA_Q4_PLD")) != 0);
    const bool greedy_plain = sp.is_greedy_plain();

    int cur_tok = first_tok;
    int emitted = 0;
    int draft_tok[8] = {};
    std::vector<int> win, v_top1, cnt_scratch;
    std::vector<float> v_logits;

    while (emitted < max_more_tokens) {
        if (should_stop && should_stop()) break;
        const int rem = max_more_tokens - emitted;
        const int ctx_room = main_eng.opt.max_ctx - main_eng.pos();
        if (ctx_room <= 0) break;
        int K = std::max(0, std::min({draft_k, rem - 1, ctx_room - 1, 6}));
        bool used_pld = false;

        if (use_pld && K >= 2 && seq_tokens.size() >= 8) {
            const int H = static_cast<int>(seq_tokens.size());
            const int s_lo = std::max(0, H - 8192);
            int m_end = -1;
            for (int ng = 4; ng >= 3 && m_end < 0; --ng) {
                const int a0 = H - ng;
                for (int i = H - 3; i >= s_lo + ng - 1; --i) {
                    bool eq = true;
                    for (int j = 0; j < ng; ++j) {
                        if (seq_tokens[static_cast<size_t>(i - ng + 1 + j)] != seq_tokens[static_cast<size_t>(a0 + j)]) { eq = false; break; }
                    }
                    if (eq && (H - 1 - i) >= 2) { m_end = i; break; }
                }
            }
            if (m_end >= 0) {
                const int k_pld = std::min({rem - 1, ctx_room - 1, 6, H - 1 - m_end});
                if (k_pld >= 2) {
                    K = k_pld;
                    used_pld = true;
                    for (int k = 0; k < K; ++k) draft_tok[k] = seq_tokens[static_cast<size_t>(m_end + 1 + k)];
                    stats.draft_proposed += K;
                    for (int k = 0; k < K; ++k) stats.step_proposed[k]++;
                }
            }
        }

        const auto td0 = std::chrono::steady_clock::now();
        if (!used_pld) {
            for (int k = 0; k < K; ++k) {
                const float* r_in = (k == 0) ? p_->d_r39_cur : ((k & 1) ? p_->d_Rm : p_->d_Rnext);
                float* r_out      = (k & 1) ? p_->d_Rnext : p_->d_Rm;
                const int tok_in  = (k == 0) ? cur_tok : draft_tok[k - 1];
                AttnVerifyBuf* vb = (k == 0) ? &p_->attn_vb : nullptr;
                if (!p_->step_batch(*main_, *mtp_, r_in, &tok_in, 1, pos_ + k, r_out, &draft_tok[k], vb, err)) return false;
                stats.draft_proposed++;
                stats.step_proposed[k]++;
            }
        }
        stats.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        win.resize(static_cast<size_t>(1 + K));
        win[0] = cur_tok;
        for (int k = 0; k < K; ++k) win[static_cast<size_t>(1 + k)] = draft_tok[k];

        const auto tv0 = std::chrono::steady_clock::now();
        if (K > 0) main_eng.checkpoint();
        if (greedy_plain) {
            if (!main_eng.forward_top1(win.data(), 1 + K, v_top1, err)) return false;
        } else {
            if (!main_eng.forward(win.data(), 1 + K, 1 + K, &v_logits, err)) return false;
        }

        int acc = 0;
        int next_tok = 0;
        int pushed_round = 0;
        bool stop_cb = false;

        if (greedy_plain) {
            while (acc < K && v_top1[static_cast<size_t>(acc)] == draft_tok[acc]) {
                stats.draft_accepted++;
                stats.step_accepted[acc]++;
                ++acc;
            }
            next_tok = v_top1[static_cast<size_t>(acc)];
            for (int j = 0; j < acc && emitted < max_more_tokens; ++j) {
                seq_tokens.push_back(draft_tok[j]);
                ++emitted;
                ++pushed_round;
                if (on_token && !on_token(draft_tok[j])) { stop_cb = true; break; }
            }
            if (!stop_cb && emitted < max_more_tokens) {
                seq_tokens.push_back(next_tok);
                ++emitted;
                ++pushed_round;
                if (on_token && !on_token(next_tok)) stop_cb = true;
            }
        } else {
            for (int j = 0; j <= K; ++j) {
                float* row_lg = v_logits.data() + static_cast<size_t>(j) * V;
                if (!mtp_finite_row(row_lg, V)) {
                    hit_nonfinite = true;
                    if (K > 0) (void)main_eng.rollback(0, err);
                    return true;
                }
                mtp_apply_penalties(row_lg, V, sp, seq_tokens, cnt_scratch);
                if (j < K) {
                    bool ok_acc = false;
                    const int picked = mtp_sample_or_verify(row_lg, V, sp, draft_tok[j], ok_acc, rng);
                    if (ok_acc) {
                        stats.draft_accepted++;
                        stats.step_accepted[j]++;
                        ++acc;
                        seq_tokens.push_back(draft_tok[j]);
                        ++emitted;
                        ++pushed_round;
                        if (on_token && !on_token(draft_tok[j])) { stop_cb = true; break; }
                        if (emitted >= max_more_tokens) { stop_cb = true; break; }
                    } else {
                        next_tok = picked;
                        seq_tokens.push_back(next_tok);
                        ++emitted;
                        ++pushed_round;
                        if (on_token && !on_token(next_tok)) stop_cb = true;
                        break;
                    }
                } else {
                    bool dummy = false;
                    next_tok = mtp_sample_or_verify(row_lg, V, sp, -1, dummy, rng);
                    seq_tokens.push_back(next_tok);
                    ++emitted;
                    ++pushed_round;
                    if (on_token && !on_token(next_tok)) stop_cb = true;
                }
            }
        }
        stats.verify_cycles++;

        // Maintain invariant: main_eng.pos() == seq_tokens.size() - 1 (last emitted token stays unfed for next turn RESUME)
        const int commit_n = std::max(0, std::min(1 + K, pushed_round));
        const bool more = !stop_cb && (emitted < max_more_tokens);

        if (commit_n > 0) {
            const int r39_idx = commit_n - 1;
            if (used_pld) {
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win, p_->d_r39_cur, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD r39[0]", err))
                    return false;
                if (r39_idx > 0) {
                    if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win + HD, main_eng.device_last_streams(), static_cast<size_t>(r39_idx) * HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD r39[1..acc]", err))
                        return false;
                }
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, main_eng.device_last_streams() + static_cast<size_t>(r39_idx) * HD, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "PLD next r39", err))
                    return false;
            } else {
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_win, main_eng.device_last_streams(), static_cast<size_t>(r39_idx + 1) * HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP save win R39", err))
                    return false;
                if (!cu_ok(cudaMemcpyAsync(p_->d_r39_cur, p_->d_r39_win + static_cast<size_t>(r39_idx) * HD, HD * sizeof(float), cudaMemcpyDeviceToDevice, p_->s), "MTP set next R39", err))
                    return false;
            }
        }

        if (K > 0) {
            if (!main_eng.rollback(commit_n, err)) return false;
        }
        stats.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();

        if (commit_n > 0) {
            if (used_pld) {
                if (!p_->step_batch(*main_, *mtp_, p_->d_r39_win, win.data(), commit_n, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
                pos_ += commit_n;
            } else if (K > 0) {
                if (!attn_rollback(p_->as, p_->attn_w, p_->attn_st, p_->attn_sc, p_->attn_vb, 1, p_->s, err, p_->attn_opt)) return false;
                pos_ += 1;
                if (commit_n > 1) {
                    if (!p_->step_batch(*main_, *mtp_, p_->d_r39_win, draft_tok, commit_n - 1, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
                    pos_ += commit_n - 1;
                }
            } else {
                if (!p_->step_batch(*main_, *mtp_, p_->d_r39_cur, &cur_tok, 1, pos_, p_->d_Rm, nullptr, nullptr, err)) return false;
                pos_ += 1;
            }
        } else if (K > 0 && !used_pld) {
            if (!attn_rollback(p_->as, p_->attn_w, p_->attn_st, p_->attn_sc, p_->attn_vb, 0, p_->s, err, p_->attn_opt)) return false;
        }

        if (!more) break;
        cur_tok = seq_tokens.back();
    }
    return true;
}

}  // namespace strata::q4lite
