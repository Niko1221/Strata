// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_arch_switches.hpp"
#include "q4_bw.hpp"
#include "q4_rdna23.hpp"
#include "q4_specmoeoff.hpp"
#include "q4_tier.hpp"
#include "q4_halo.hpp"
#include "strata/core/q4_arch_switch.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    bool stream_pack = false;
    bool bf16_gates = false;
    size_t cursor = 0;
    uint8_t* stage = nullptr;
    uint8_t* d_stage = nullptr;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    bool put_bytes(size_t at, const void* host, size_t n) {
        if (dry) return true;
        cudaError_t e = cudaMemcpy(m.arena_ + at, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
        return true;
    }

    bool upload_raw(const TensorInfo& t, int section, size_t at) {
        if (dry) return true;
        const uint64_t base = f.section_offset(section) + t.off;
        for (uint64_t done = 0; done < t.bytes; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            cudaError_t e = cudaMemcpy(m.arena_ + at + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
            if (opt.verify_upload) {
                std::vector<uint8_t> back(n);
                cudaMemcpy(back.data(), m.arena_ + at + done, n, cudaMemcpyDeviceToHost);
                if (std::memcmp(back.data(), stage, n) != 0) ++verify_fail;
            }
        }
        return true;
    }

    const TensorInfo* find(const std::string& name, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }

    bool shape_is(const TensorInfo& t, std::initializer_list<int64_t> want) {
        bool ok = t.shape.size() == want.size();
        size_t i = 0;
        for (auto w : want) ok = ok && i < t.shape.size() && t.shape[i++] == w;
        if (!ok) {
            std::string a, b;
            for (auto d : t.shape) a += std::to_string(d) + " ";
            for (auto d : want) b += std::to_string(d) + " ";
            err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        }
        return ok;
    }

    // S_K matrix [rows, cols]; when stream_pack && pack_ok && code == 8, stream-repacks directly into (qp, ep) inside arena_ without keeping raw 262-B S8_K duplicates (~1.73 GiB saved).
    bool mat(const std::string& name, int rows, int cols, DevMat& out, bool pack_ok = true) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        if (stream_pack && pack_ok && code == 8) {
            const size_t qb = static_cast<size_t>(rows) * cols, eb = static_cast<size_t>(rows) * (cols / 64) * 4;
            const size_t q_at = slot(qb), e_at = slot(eb);
            out.p = nullptr;
            out.code = code;
            out.rows = rows;
            out.cols = cols;
            out.qp = dry ? nullptr : reinterpret_cast<const int8_t*>(dev(q_at));
            out.ep = dry ? nullptr : reinterpret_cast<const float*>(dev(e_at));
            m.trunk_bytes += qb + eb;
            if (!dry) {
                const size_t row_b = static_cast<size_t>(cols / 256) * sk_bytes(8);
                const int max_r = std::max(1, static_cast<int>(kStage / row_b));
                const uint64_t base = f.section_offset(1) + t->off;
                int8_t* qd = reinterpret_cast<int8_t*>(m.arena_ + q_at);
                float* ed = reinterpret_cast<float*>(m.arena_ + e_at);
                for (int r0 = 0; r0 < rows; r0 += max_r) {
                    const int nr = std::min(max_r, rows - r0);
                    const size_t nb = static_cast<size_t>(nr) * row_b;
                    if (!f.reader().read_at(base + static_cast<uint64_t>(r0) * row_b, stage, nb, err)) return false;
                    cudaError_t e = cudaMemcpy(d_stage, stage, nb, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (S8_K stage)"); return false; }
                    ling32::gpu::repack_s8(d_stage, nr, cols, qd + static_cast<size_t>(r0) * cols, ed + static_cast<size_t>(r0) * (cols / 64), 0);
                }
                cudaError_t se = cudaDeviceSynchronize();
                if (se != cudaSuccess) { err = cuda_err(se, "repack_s8 (inline)"); return false; }
                m.packed_bytes += qb + eb;
            }
            return true;
        }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, 1, at)) return false;
        out.p = dev(at);
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16 / F16 / S_K widened on the host).  shape (optional): checked when non-empty.
    bool f32(const std::string& name, int64_t numel, const float*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            std::vector<float> v;
            if (!f.read_float(*t, 1, v, err) || !put_bytes(at, v.data(), v.size() * 4)) return false;
        }
        out = reinterpret_cast<const float*>(dev(at));
        m.trunk_bytes += static_cast<uint64_t>(numel) * 4;
        return true;
    }

    // BF16 vector / matrix on the device (BF16 uploaded directly when stored as BF16 on file; F32 / F16 / S_K converted via RNE).
    bool bf16(const std::string& name, int64_t numel, const uint16_t*& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t nb = static_cast<size_t>(numel) * 2;
        const size_t at = slot(nb);
        if (!dry) {
            if (t->fmt_str == "BF16" && t->bytes == nb) {
                if (!upload_raw(*t, 1, at)) return false;
            } else {
                std::vector<float> v;
                if (!f.read_float(*t, 1, v, err)) return false;
                std::vector<uint16_t> vb(v.size());
                for (size_t i = 0; i < v.size(); ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &v[i], 4);
                    if ((u & 0x7FFFFFFFu) > 0x7F800000u) vb[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
                    else { u += 0x7FFFu + ((u >> 16) & 1u); vb[i] = static_cast<uint16_t>(u >> 16); }
                }
                if (!put_bytes(at, vb.data(), nb)) return false;
            }
        }
        out = reinterpret_cast<const uint16_t*>(dev(at));
        m.trunk_bytes += nb;
        return true;
    }

    bool hc(const std::string& p, HcWeights& h, bool inject) {
        const Q4Cfg& c = m.cfg;
        const int hd = c.hcD();
        if (!f32(p + ".hc_norm.weight", hd, h.norm) || !mat(p + ".input_mix_weight_down.weight", c.hc_rank, hd, h.down) ||
            !mat(p + ".input_mix_weight_up.weight", hd, c.hc_rank, h.up))
            return false;
        if (inject && !mat(p + ".block_inject_weight.weight", c.hc, hd, h.inject)) return false;
        return true;
    }

    bool trunk() {
        const Q4Cfg& c = m.cfg;
        const int D = c.D;
        const std::string lm = "model.language_model.";
        if (!mat("lm_head.weight", c.V, D, m.head)) return false;
        if (opt.embed_on_host) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!dry) {
                void* hp = nullptr;
                cudaError_t e = cudaMallocHost(&hp, static_cast<size_t>(t->bytes));
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (embed_tokens)"); return false; }
                m.h_embed_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                m.h_embed = m.h_embed_buf_;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed, false)) {
            return false;
        }
        if (m.embed.code != 8) { err = "embed_tokens is not S8_K"; return false; }
        if (!hc(lm + "hyper_connection_mixer", m.mixer, false)) return false;
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = lm + "layers." + std::to_string(il);
            L.is_full = c.is_full[il] != 0;
            if (!hc(p + ".attn_hyper_connection", L.hc_attn, true) || !hc(p + ".mlp_hyper_connection", L.hc_mlp, true)) return false;
            if (L.is_full) {
                AttnLayer& a = L.attn;
                const std::string pa = p + ".self_attn";
                if (!mat(pa + ".q_proj.weight", c.n_head * 2 * c.head_dim, D, a.q) || !mat(pa + ".k_proj.weight", c.kv_dim(), D, a.k) || !mat(pa + ".v_proj.weight", c.kv_dim(), D, a.v) ||
                    !mat(pa + ".o_proj.weight", D, c.q_dim(), a.o) || !f32(pa + ".q_norm.weight", c.head_dim, a.q_norm) || !f32(pa + ".k_norm.weight", c.head_dim, a.k_norm) ||
                    !mat(pa + ".indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, a.ix_qk) ||
                    !f32(pa + ".indexer.q_layernorm.weight", c.ix_dim, a.ix_q_ln) || !f32(pa + ".indexer.k_layernorm.weight", c.ix_dim, a.ix_k_ln))
                    return false;
            } else {
                GdnLayer& g = L.gdn;
                const std::string pa = p + ".linear_attn";
                const bool ab_ok = bf16_gates
                    ? (bf16(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a_bf16) && bf16(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b_bf16))
                    : (f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) && f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b));
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out) ||
                    !ab_ok ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            const bool gate_ok = bf16_gates
                ? bf16(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate_bf16)
                : f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate);
            const bool pack_sh = !arch::monomoe_on(opt.device);
            if (!gate_ok || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate, pack_sh) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up, pack_sh) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down, pack_sh) ||
                !f32(pm + ".shared_expert_gate.weight", D, e.sh_gate_w))
                return false;
            if (c.has_ple(il)) {
                PleLayer& pl = L.ple;
                const std::string pp = p + ".ple";
                pl.present = true;
                if (!f32(pp + ".conv1d.weight", int64_t(c.hcD()) * c.ple_conv_k, pl.conv) || !mat(pp + ".key_proj.weight", c.hcD(), c.ple_dim, pl.key) ||
                    !mat(pp + ".value_proj.weight", D, c.ple_dim, pl.value) || !f32(pp + ".norm_key.weight", c.hcD(), pl.norm_key) ||
                    !f32(pp + ".norm_query.weight", c.hcD(), pl.norm_query) || !f32(pp + ".norm_conv.weight", c.hcD(), pl.norm_conv))
                    return false;
            }
        }
        return true;
    }

    // Section 4 -> one device block (chunked reads through the staging buffer)
    bool experts() {
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), static_cast<size_t>(total));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (experts, " + std::to_string(total >> 20) + " MiB)"); return false; }
        for (uint64_t done = 0; done < total; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
            if (!f.reader().read_at(base + done, stage, n, err)) return false;
            e = cudaMemcpy(m.sec4_ + done, stage, n, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); return false; }
        }
        m.d_sec4 = m.sec4_;
        m.expert_bytes = total;
        return true;
    }
};

std::unordered_set<const uint8_t*>& s8f_skip() { static std::unordered_set<const uint8_t*> s; return s; }

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    device_ = opt.device;
    LoaderImpl L(*this, f, opt, err);
    {
#ifdef STRATA_RTX30_CUDA
        static const bool pf_exp = [] {
            const char* e = std::getenv("STRATA_RTX30_Q4_PF_EXP");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        const bool pack_on = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8") ||
                             (pf_exp && strata::core::rtx30_q4_fast(device_));
#else  // not STRATA_RTX30_CUDA: the base text
        const bool pack_on = strata::core::q4_arch_flag("STRATA_Q4_PACK_S8");
#endif  // STRATA_RTX30_CUDA
        const char* np1 = std::getenv("STRATA_Q4_NO_PACKED");
        const char* np2 = std::getenv("STRATA_Q4_NO_PACK");
        const char* pf = std::getenv("STRATA_Q4_PF_I8");
        const char* pft = std::getenv("STRATA_Q4_PF_I8_TRUNK");
        bool ok = pack_on && !(np1 && np1[0] == '1') && !np2;
#if defined(STRATA_USE_HIP)
        // HIP: stream-pack inline when the register-direct int8 WMMA trunk path is active (gfx11 / gfx12 default); keep Strix Halo wire-direct unless STRATA_Q4_PACK_S8=1 explicitly
        cudaDeviceProp dp{};
        const bool wmma_card = cudaGetDeviceProperties(&dp, device_) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
        const bool halo_keep_raw = halo_q4_mode(device_) != 0 && !strata::core::q4_arch_env_set("STRATA_Q4_PACK_S8");
        ok = ok && wmma_card && !halo_keep_raw && !(pf && pf[0] == '0') && !(pft && pft[0] == '0');
#else
        (void) pf; (void) pft;
#endif
        L.stream_pack = ok;
#if defined(STRATA_USE_HIP)
        // On RDNA3/4 wave32 HIP, FP32 k_router outperforms BF16 k_router_bf16 unless explicitly requested.
        L.bf16_gates = strata::core::q4_arch_env_set("STRATA_Q4_BF16_GATES")
                           ? strata::core::q4_arch_flag("STRATA_Q4_BF16_GATES", /*lossy=*/true)
                           : false;
#else
        L.bf16_gates = strata::core::q4_arch_flag("STRATA_Q4_BF16_GATES", /*lossy=*/true);
#endif
    }
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    layers.clear();
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    const uint64_t need = arena_size_ + (opt.load_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    if (need > freeb) {
        err = "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string((opt.load_experts ? f.section_bytes(4) : 0) >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
    L.stage = static_cast<uint8_t*>(st);
    if (L.stream_pack) {
        e = cudaMalloc(reinterpret_cast<void**>(&L.d_stage), kStage);
        if (e != cudaSuccess) { cudaFreeHost(st); err = cuda_err(e, "cudaMalloc (S8_K repack stage)"); return false; }
    }
    L.dry = false;
    L.cursor = 0;
    const bool trunk_ok = L.trunk();
    if (L.d_stage) { cudaFree(L.d_stage); L.d_stage = nullptr; }
    if (!trunk_ok) { cudaFreeHost(st); return false; }
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; cudaFreeHost(st); return false; }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; cudaFreeHost(st); return false; }
        if (!L.experts()) { cudaFreeHost(st); return false; }
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n);
        for (int il = 0; il < cfg.n_layers; ++il)
            for (int eid = 0; eid < cfg.n_exp; ++eid) {
                const auto& en = f.expert(il, eid);
                ExpertDesc d;
                d.off = en.body_offset;
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(en.dn_offset);
                d.body_bytes = static_cast<int>(en.body_bytes);
                const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
                experts[k] = d;
                slabs[k] = sec4_ + d.off;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); cudaFreeHost(st); return false; }
        d_slab_ptrs = slab_tab_;
    }
    const bool bw_s8f = bw::s8f_on(device_);
    // STRATA_HALO_Q4 fast form: S8_K gdn.qkv and gdn.z (Ultra) run on gemv_s8f instead of 1-warp gemv_sk (EXACT mode and switch-off keep s8f_skip unchanged)
    const bool halo_s8f_gdn = halo_q4_fast(device_) && halo_q4_env_sub("STRATA_HALO_Q4_S8F_GDN", true);
    for (const Layer& Ly : layers) {   // the S8_K matrices that never had a packed copy (build_packed_s8 skips them): the file-form decode GEMV is no better than Ling's generic one there (Ultra GDN in-projections: 0.975), so S8F leaves them alone
        if (!bw_s8f && !halo_s8f_gdn) {
            for (const DevMat* dm : {&Ly.gdn.qkv, &Ly.gdn.z, &Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
        } else {
            // Blackwell FAST mode (Defect B2 fix) and the Strix Halo fast form: remove gdn.qkv and gdn.z from s8f_skip; keep sh_gate/sh_up on fused gemv2_swiglu_s8
            for (const DevMat* dm : {&Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
        }
    }
    cudaFreeHost(st);
    cudaDeviceSynchronize();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    if (const char* np = std::getenv("STRATA_Q4_NO_PACKED")) if (np[0] == '1') return true;   // test switch: no packed copies (the file-form kernels run)
    const bool r97_on = r9700::enabled(device_);
    if (r97_on && std::getenv("STRATA_R9700_Q4_PACK_S8") != nullptr && !r9700::pack_s8_on(device_)) return true;
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && !m.qp && m.code == 8 && m.cols % 64 == 0) { mats.push_back(&m); } };
    if (!(r97_on && r9700::vhead_on(device_))) add(head);
    add(mixer.down); add(mixer.up);
    const bool bw_pack_gdn = bw::s8f_on(device_) && bw::device_profile(device_).allow_qp_full;
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        if (bw_pack_gdn) { add(L.gdn.qkv); add(L.gdn.z); }
        add(L.gdn.out);
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    uint64_t need = 0;
    for (DevMat* m : mats) need += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    size_t freeb = 0, totalb = 0;
    freeb = static_cast<size_t>(q4_free_device_bytes(device_, nullptr)); (void)totalb;
    const uint64_t r97_extra = r97_on ? (1536ull << 20) : 0ull;
    const char* pp = std::getenv("STRATA_Q4_PACK_PARTIAL");
    const bool partial = pp && pp[0] == 1;
    if (!partial && need + keep_free + r97_extra > freeb) return true;   // not enough room: keep VRAM for 100% resident experts + 128K KV
    uint64_t used = 0;
    size_t packed_mats = 0;
    for (DevMat* m : mats) {
        const size_t qb = static_cast<size_t>(m->rows) * m->cols, eb = static_cast<size_t>(m->rows) * (m->cols / 64) * 4;
        const uint64_t bytes = static_cast<uint64_t>(qb) + eb;
        if (partial && used + bytes + keep_free + r97_extra > freeb) continue;   // pack what fits in list order; the rest keep the file-form GEMV
        void* buf = nullptr;
        cudaError_t e = cudaMalloc(&buf, qb + eb);
        if (e != cudaSuccess) {
            if (partial) break;   // fragmented: what is packed so far still helps
            err = cuda_err(e, "cudaMalloc (packed S8_K)"); return false;
        }
        packed_bufs_.push_back(buf);
        int8_t* q = static_cast<int8_t*>(buf);
        float* ep = reinterpret_cast<float*>(static_cast<uint8_t*>(buf) + qb);
        ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
        m->qp = q;
        m->ep = ep;
        packed_bytes += qb + eb;
        used += bytes;
        ++packed_mats;
    }
    if (partial) std::fprintf(stderr, "pack-partial: %zu/%zu S8_K mats packed (%.2f GiB of %.2f wanted; free %.2f GiB, keep %.2f GiB)\n",
                              packed_mats, mats.size(), packed_bytes / 1073741824.0, need / 1073741824.0, freeb / 1073741824.0, keep_free / 1073741824.0);
    cudaDeviceSynchronize();
    return true;
}

bool GpuModel::build_bw_vhead(uint64_t keep_free, std::string& err) {
    if (r9700::vhead_on(device_) && has_data(head) && head.code == 8) {
        if (!r9700::vhead_forced(device_) && experts_host > 0) return true;
        return gpu::r9700_vhead_build(vhead_bp, head.p, head.qp, head.ep, head.rows, head.cols, keep_free, device_, err);
    }
    if (!bw::vhead_on(device_) || !has_data(head) || head.code != 8) return true;
    // Never steal 242 MiB from MoE experts when any expert overflowed to host (5070 Ti / 5080 / 5090 high-ctx or C64) unless explicitly forced
    if (!bw::vhead_forced(device_) && experts_host > 0) return true;
    return gpu::bw_vhead_build(vhead_bp, head.p, head.qp, head.ep, head.rows, head.cols, keep_free, device_, err);
}

bool GpuModel::sync_rdna23_slab_split(std::string& err) {
    if (!gpu::rdna23_cpu_moe_on(device_) && !specmoeoff::specmoeoff_on() && !specmoeoff::more_prefetch_on()) return true;
    const size_t n = rdna23_vram_slabs.size();
    if (n == 0) return true;
    if (!vram_slab_tab_) {
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&vram_slab_tab_), n * sizeof(void*));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (rdna23 vram slab table)"); return false; }
    }
    cudaError_t e = cudaMemcpy(vram_slab_tab_, rdna23_vram_slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy (rdna23 vram slab table)"); return false; }
    d_vram_slab_ptrs = vram_slab_tab_;
    return true;
}

bool GpuModel::load_ple_hot_seed(const Q4File& f, std::string& err) {
    if (ple_seed_buf_) { cudaFree(ple_seed_buf_); ple_seed_buf_ = nullptr; }
    d_ple_seed_q8 = nullptr;
    ple_seed_rows = 0;
    ple_seed_row_bytes = 0;
    ple_seed_head_dim = 0;
    ple_seed_ids.clear();
    ple_seed_order.clear();
    const TensorInfo* ti = f.man().find2("ple_hot_seed_ids_u32");
    const TensorInfo* tq = f.man().find2("ple_hot_seed_q8_0");
    if (!ti || !tq || ti->bytes == 0 || (ti->bytes & 3) != 0) return true;
    const int n_heads = (cfg.ngram - 1) * cfg.ngram_heads;
    if (n_heads <= 0 || cfg.ple_dim <= 0 || (cfg.ple_dim % n_heads) != 0) return true;
    const int head_dim = cfg.ple_dim / n_heads;
    if ((head_dim & 31) != 0) return true;
    const int row_bytes = (head_dim / 32) * 34;   // Q8_0: 34 bytes per 32-element block
    const uint64_t n_rows = ti->bytes / 4;
    if (n_rows == 0 || n_rows * static_cast<uint64_t>(row_bytes) != tq->bytes) return true;
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice (ple hot seed)"; return false; }
    std::vector<uint8_t> raw;
    if (!f.read_tensor(*ti, 2, raw, err)) return false;
    ple_seed_ids.resize(static_cast<size_t>(n_rows));
    std::memcpy(ple_seed_ids.data(), raw.data(), static_cast<size_t>(ti->bytes));
    ple_seed_order.resize(static_cast<size_t>(n_rows));
    for (uint32_t i = 0; i < static_cast<uint32_t>(n_rows); ++i) ple_seed_order[i] = i;
    std::sort(ple_seed_order.begin(), ple_seed_order.end(), [&](uint32_t a, uint32_t b) { return ple_seed_ids[a] < ple_seed_ids[b]; });
    if (!f.read_tensor(*tq, 2, raw, err)) { ple_seed_ids.clear(); ple_seed_order.clear(); return false; }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&ple_seed_buf_), raw.size());
    if (e == cudaSuccess) e = cudaMemcpy(ple_seed_buf_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        if (ple_seed_buf_) { cudaFree(ple_seed_buf_); ple_seed_buf_ = nullptr; }
        ple_seed_ids.clear();
        ple_seed_order.clear();
        err = cuda_err(e, "PLE hot seed upload");
        return false;
    }
    d_ple_seed_q8 = ple_seed_buf_;
    ple_seed_rows = static_cast<int>(n_rows);
    ple_seed_row_bytes = row_bytes;
    ple_seed_head_dim = head_dim;
    std::printf("PLE hot seed: %d rows on GPU (%.2f MiB Q8_0)\n", ple_seed_rows, raw.size() / 1048576.0);
    return true;
}

void GpuModel::release() {
#if defined(STRATA_USE_HIP)
    gpu::r9700_vhead_release(vhead_bp);
#else
    gpu::bw_vhead_release(vhead_bp);
#endif
    for (void* p : packed_bufs_) cudaFree(p);
    packed_bufs_.clear();
    packed_bytes = 0;
    if (ple_seed_buf_) { cudaFree(ple_seed_buf_); ple_seed_buf_ = nullptr; }
    d_ple_seed_q8 = nullptr;
    ple_seed_rows = ple_seed_row_bytes = ple_seed_head_dim = 0;
    ple_seed_ids.clear();
    ple_seed_order.clear();
    if (arena_) cudaFree(arena_);
    if (sec4_) cudaFree(sec4_);
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(const_cast<uint8_t**>(slab_tab_));
    if (vram_slab_tab_) cudaFree(const_cast<uint8_t**>(vram_slab_tab_));
    if (h_embed_buf_) cudaFreeHost(h_embed_buf_);
    if (h_sec4_) cudaFreeHost(h_sec4_);
    h_sec4_ = nullptr;
    expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    expert_in_vram.clear();
    rdna23_host_slabs.clear();
    rdna23_vram_slabs.clear();
    arena_ = sec4_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    vram_slab_tab_ = nullptr;
    h_embed_buf_ = nullptr;
    h_embed = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    d_vram_slab_ptrs = nullptr;
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

}  // namespace strata::q4lite
