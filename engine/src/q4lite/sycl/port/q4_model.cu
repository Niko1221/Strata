// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_moe.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }

struct StrpRank {
    std::vector<uint32_t> order;
    std::vector<float> p_hit;
    std::string how;
};

StrpRank compute_expert_order(const Q4File& f, const std::string& mode) {
    const int L = f.cfg().n_layers, E = f.cfg().n_exp;
    const size_t n = static_cast<size_t>(L) * E;
    StrpRank res;
    res.p_hit.assign(n, static_cast<float>(f.cfg().top_k) / static_cast<float>(std::max(1, E)));

    if (mode == "id") {
        res.order.resize(n);
        std::iota(res.order.begin(), res.order.end(), 0u);
        res.how = "expert id order";
        return res;
    }

    if (const TensorInfo* t = f.man().find("sq.expert_profile_strp")) {
        std::vector<uint8_t> v;
        std::string err;
        if (f.read_tensor(*t, 1, v, err) && v.size() >= 8 && std::memcmp(v.data(), "STRP", 4) == 0) {
            uint32_t cnt = 0;
            std::memcpy(&cnt, v.data() + 4, 4);
            if (cnt == n && v.size() == 8 + static_cast<size_t>(cnt) * 16) {
                struct Rec { float score; uint32_t k; };
                std::vector<Rec> r(n);
                std::vector<uint8_t> seen(n, 0);
                bool ok = true;
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t* p = v.data() + 8 + i * 16;
                    uint16_t il = 0, eid = 0;
                    float ph = 0.0f, sc = 0.0f;
                    uint32_t bytes = 0;
                    std::memcpy(&il, p, 2);
                    std::memcpy(&eid, p + 2, 2);
                    std::memcpy(&ph, p + 4, 4);
                    std::memcpy(&sc, p + 8, 4);
                    std::memcpy(&bytes, p + 12, 4);
                    if (il >= L || eid >= E) { ok = false; break; }
                    const uint32_t k = static_cast<uint32_t>(il) * E + eid;
                    if (seen[k] || bytes != f.expert(il, eid).body_bytes) { ok = false; break; }
                    seen[k] = 1;
                    res.p_hit[k] = ph;
                    r[i] = {sc, k};
                }
                if (ok) {
                    std::stable_sort(r.begin(), r.end(), [](const Rec& a, const Rec& b) { return a.score > b.score; });
                    res.order.resize(n);
                    for (size_t i = 0; i < n; ++i) res.order[i] = r[i].k;
                    res.how = "STRP profile";
                    return res;
                }
            }
        }
    }

    if (const TensorInfo* t = f.man().find("sq.rank_map")) {
        std::vector<uint8_t> v;
        std::string err;
        if (f.read_tensor(*t, 1, v, err) && v.size() == n * 2) {
            const uint16_t* rm = reinterpret_cast<const uint16_t*>(v.data());
            res.order.clear();
            res.order.reserve(n);
            bool ok = true;
            for (int r = 0; r < E && ok; ++r) {
                for (int il = 0; il < L; ++il) {
                    const int eid = rm[static_cast<size_t>(il) * E + r];
                    if (eid < 0 || eid >= E) { ok = false; break; }
                    res.order.push_back(static_cast<uint32_t>(il) * E + eid);
                }
            }
            if (ok && res.order.size() == n) {
                res.how = "rank map";
                return res;
            }
        }
    }

    res.order.resize(n);
    std::iota(res.order.begin(), res.order.end(), 0u);
    res.how = "expert id order (no usable profile)";
    return res;
}

}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    bool do_pack = true;
    bool embed_host_active = false;
    size_t cursor = 0;
    uint8_t* stage = nullptr;
    uint8_t* d_repack_tmp = nullptr;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e)
        : m(mm), f(ff), opt(o), err(e) {
#if defined(STRATA_USE_SYCL)
        const char* pf = std::getenv("STRATA_Q4_PACK_FORCE");
        do_pack = opt.pack_in_place && (std::getenv("STRATA_Q4_NO_PACK") == nullptr) && !(pf && pf[0] == '0');
#else
        do_pack = false;
#endif
        embed_host_active = opt.embed_on_host;
    }

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    uint8_t* dev_mut(size_t at) const { return dry ? nullptr : m.arena_ + at; }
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

    // S_K matrix [rows, cols]; when keep_raw is false and do_pack is true on SYCL, repacks directly into (qp, ep)
    // inside the trunk arena (eliminating ~1.66 GiB of duplicate unpacked S8_K/S6_K VRAM).
    bool mat(const std::string& name, int rows, int cols, DevMat& out, bool keep_raw = false) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        const size_t row_raw = static_cast<size_t>(cols / 256) * sk_bytes(code);
        if (t->bytes != static_cast<uint64_t>(rows) * row_raw) { err = "tensor " + name + ": byte count"; return false; }

#if defined(STRATA_USE_SYCL)
        if (!keep_raw && do_pack && (code == 8 || code == 6) && (cols % 64 == 0)) {
            const size_t qb = static_cast<size_t>(rows) * cols;
            const size_t eb = static_cast<size_t>(rows) * (cols / 64) * 4;
            const size_t q_at = slot(qb);
            const size_t e_at = slot(eb);
            if (!dry) {
                int8_t* q_dst = reinterpret_cast<int8_t*>(dev_mut(q_at));
                float* e_dst = reinterpret_cast<float*>(dev_mut(e_at));
                const uint64_t base = f.section_offset(1) + t->off;
                const int batch_rows = std::max(1, static_cast<int>(kStage / row_raw));
                for (int r0 = 0; r0 < rows; r0 += batch_rows) {
                    const int nr = std::min(batch_rows, rows - r0);
                    const size_t nb = static_cast<size_t>(nr) * row_raw;
                    if (!f.reader().read_at(base + static_cast<uint64_t>(r0) * row_raw, stage, nb, err)) return false;
                    cudaError_t ce = cudaMemcpy(d_repack_tmp, stage, nb, cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMemcpy H2D (repack)"); return false; }
                    gpu::repack_sk_s8(d_repack_tmp, code, nr, cols,
                                      q_dst + static_cast<size_t>(r0) * cols,
                                      e_dst + static_cast<size_t>(r0) * (cols / 64), nullptr);
                    cudaDeviceSynchronize();
                }
                out.p = nullptr;
                out.qp = q_dst;
                out.ep = e_dst;
                m.packed_bytes += align_up(qb) + align_up(eb);
            }
            out.code = code;
            out.rows = rows;
            out.cols = cols;
            m.trunk_bytes += align_up(qb) + align_up(eb);
            return true;
        }
#else
        (void)keep_raw;
#endif
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, 1, at)) return false;
        out.p = dev(at);
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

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
        if (embed_host_active) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!dry) {
                if (!m.h_embed_buf_) {
                    err = "internal: h_embed_buf_ not preallocated";
                    return false;
                }
                if (!f.read_tensor(*t, 1, m.h_embed_buf_, err)) return false;
                m.h_embed = m.h_embed_buf_;
#if defined(STRATA_USE_SYCL)
                // SYCL USM host memory is directly readable by device kernels (embed_s8k fetches only N rows over PCIe).
                m.embed.p = m.h_embed_buf_;
#endif
            }
            m.embed.code = ling32::fmt_sk_code(t->fmt);
            m.embed.rows = c.V;
            m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed, /*keep_raw=*/true)) {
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
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out) ||
                    !f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) || !f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b) ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            if (!f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate) || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down) ||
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

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    LoaderImpl L(*this, f, opt, err);

    // Pre-allocate pinned USM host buffer for embed_tokens if requested; gracefully fall back to VRAM if host pinning fails.
    if (L.embed_host_active) {
        const TensorInfo* te = f.man().find("model.language_model.embed_tokens.weight");
        if (!te) { err = "the file has no tensor model.language_model.embed_tokens.weight"; return false; }
        void* hp = nullptr;
        if (cudaMallocHost(&hp, static_cast<size_t>(te->bytes)) == cudaSuccess && hp) {
            h_embed_buf_ = static_cast<uint8_t*>(hp);
        } else {
            std::fprintf(stderr, "q4lite: note: pinned host allocation for embed_tokens (%llu MiB) unavailable; keeping embed_tokens in VRAM\n",
                         static_cast<unsigned long long>(te->bytes >> 20));
            L.embed_host_active = false;
        }
    }

    // Pass 1: compute trunk arena size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    packed_bytes = 0;
    layers.clear();

    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
#if defined(STRATA_USE_SYCL)
    const uint64_t min_vram_need = arena_size_ + opt.reserve_bytes + (L.do_pack ? kStage : 0);
    if (min_vram_need > freeb) {
        err = "not enough device memory for trunk + reserve: need " + std::to_string(min_vram_need >> 20) +
              " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + reserve " + std::to_string(opt.reserve_bytes >> 20) +
              "), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
#else
    const uint64_t need = arena_size_ + (opt.load_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    if (need > freeb) {
        err = "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string((opt.load_experts ? f.section_bytes(4) : 0) >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
#endif

    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); return false; }
    L.stage = static_cast<uint8_t*>(st);
#if defined(STRATA_USE_SYCL)
    if (L.do_pack) {
        e = cudaMalloc(reinterpret_cast<void**>(&L.d_repack_tmp), kStage);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (repack stage)"); cudaFreeHost(st); return false; }
    }
#endif
    L.dry = false;
    L.cursor = 0;
    const bool trunk_ok = L.trunk();
    if (L.d_repack_tmp) { cudaFree(L.d_repack_tmp); L.d_repack_tmp = nullptr; }
    if (!trunk_ok) { cudaFreeHost(st); return false; }
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; cudaFreeHost(st); return false; }

    // Upload sq.e8p_tables from Section 1 if present in manifest (2048 B E8 lattice codebook)
    if (const TensorInfo* te8 = f.man().find("sq.e8p_tables")) {
        if (te8->bytes == 2048) {
            std::vector<uint8_t> raw_e8;
            if (!f.read_tensor(*te8, 1, raw_e8, err) || !gpu::moe_set_e8p_table(raw_e8.data())) {
                if (err.empty()) err = "failed to upload sq.e8p_tables";
                cudaFreeHost(st);
                return false;
            }
        }
    } else {
        gpu::moe_init(opt.device);
    }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; cudaFreeHost(st); return false; }
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n, nullptr);
#if defined(STRATA_USE_SYCL)
        const uint64_t total_exp_bytes = f.section_bytes(4);
        std::vector<uint64_t> file_off(n, 0);
        uint64_t check_sum = 0;
        for (int il = 0; il < cfg.n_layers; ++il) {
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
                file_off[k] = en.body_offset;
                check_sum += en.body_bytes;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        }
        if (check_sum != total_exp_bytes) {
            err = "expert directory bytes do not match Section 4";
            cudaFreeHost(st);
            return false;
        }

        // Query live remaining VRAM after trunk allocation
        size_t free_after_trunk = 0, tot_now = 0;
        cudaMemGetInfo(&free_after_trunk, &tot_now);
        // Leave extra 32 MiB margin for d_experts + slab_tab_ + alignment
        const uint64_t table_margin = 32ull << 20;
        uint64_t auto_budget = (free_after_trunk > opt.reserve_bytes + table_margin)
                               ? (free_after_trunk - opt.reserve_bytes - table_margin)
                               : 0;
        uint64_t vram_budget = auto_budget;
        if (opt.expert_frac >= 0.0) {
            vram_budget = std::min<uint64_t>(auto_budget, static_cast<uint64_t>(opt.expert_frac * static_cast<double>(total_exp_bytes)));
        } else if (opt.vram_budget_bytes >= 0) {
            vram_budget = std::min<uint64_t>(auto_budget, static_cast<uint64_t>(opt.vram_budget_bytes));
        }

        const StrpRank sr = compute_expert_order(f, opt.expert_order);
        order_source = sr.how;
        std::vector<uint8_t> in_vram(n, 0);
        uint64_t planned_vram = 0;
        if (vram_budget >= total_exp_bytes) {
            std::fill(in_vram.begin(), in_vram.end(), 1);
            planned_vram = total_exp_bytes;
        } else {
            for (uint32_t k : sr.order) {
                const uint64_t b = static_cast<uint64_t>(experts[k].body_bytes);
                if (planned_vram + b > vram_budget) continue;
                in_vram[k] = 1;
                planned_vram += b;
            }
        }

        // Order all experts by file offset for sequential streaming reads, and pack VRAM experts into <= 512 MiB
        // device chunks and host experts into <= 128 MiB USM pinned host chunks (safe on i915 8 GB GTT & WDDM).
        std::vector<uint32_t> by_file(n);
        std::iota(by_file.begin(), by_file.end(), 0u);
        std::sort(by_file.begin(), by_file.end(), [&](uint32_t a, uint32_t b) { return file_off[a] < file_off[b]; });

        constexpr size_t kVramChunkCap = 512ull << 20;
        constexpr size_t kHostChunkCap = 128ull << 20;

        uint8_t* cur_vchunk = nullptr;
        size_t cur_voff = 0, cur_vcap = 0;
        uint8_t* cur_hchunk = nullptr;
        size_t cur_hoff = 0, cur_hcap = 0;

        // Pre-compute total remaining VRAM/host bytes from each index so trailing chunks aren't over-allocated
        std::vector<uint64_t> rem_vram(n + 1, 0), rem_host(n + 1, 0);
        for (size_t idx = n; idx > 0; --idx) {
            const uint32_t k = by_file[idx - 1];
            const uint64_t b = align_up(static_cast<size_t>(experts[k].body_bytes), 64);
            rem_vram[idx - 1] = rem_vram[idx] + (in_vram[k] ? b : 0);
            rem_host[idx - 1] = rem_host[idx] + (in_vram[k] ? 0 : b);
        }

        std::vector<uint8_t*> host_dst(n, nullptr);
        std::vector<uint8_t*> dev_dst(n, nullptr);
        std::vector<int> vram_chunk_id(n, -1);
        for (size_t idx = 0; idx < n; ++idx) {
            const uint32_t k = by_file[idx];
            const size_t eb = align_up(static_cast<size_t>(experts[k].body_bytes), 64);
            if (in_vram[k]) {
                if (!cur_vchunk || cur_voff + eb > cur_vcap) {
                    const size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(kVramChunkCap, std::max<uint64_t>(eb, rem_vram[idx])));
                    uint8_t* vp = nullptr;
                    if (cudaMalloc(reinterpret_cast<void**>(&vp), alloc_sz) == cudaSuccess && vp) {
                        sec4_chunks_.push_back(vp);
                        cur_vchunk = vp;
                        cur_voff = 0;
                        cur_vcap = alloc_sz;
                    } else {
                        // Fail-soft: demote remaining overflow experts to pinned USM host memory instead of aborting load
                        in_vram[k] = 0;
                    }
                }
                if (in_vram[k]) {
                    dev_dst[k] = cur_vchunk + cur_voff;
                    vram_chunk_id[k] = static_cast<int>(sec4_chunks_.size()) - 1;
                    slabs[k] = dev_dst[k];
                    cur_voff += eb;
                    expert_vram_bytes += experts[k].body_bytes;
                    ++experts_vram;
                    continue;
                }
            }
            // Host USM pinned slab (<= 128 MiB per allocation)
            if (!cur_hchunk || cur_hoff + eb > cur_hcap) {
                const size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(kHostChunkCap, std::max<uint64_t>(eb, rem_host[idx] + eb)));
                void* hp = nullptr;
                e = cudaMallocHost(&hp, alloc_sz);
                if (e != cudaSuccess || !hp) {
                    err = cuda_err(e, ("cudaMallocHost (pinned USM expert slab " + std::to_string(alloc_sz >> 20) + " MiB)").c_str());
                    cudaFreeHost(st);
                    return false;
                }
                host_sec4_chunks_.push_back(hp);
                cur_hchunk = static_cast<uint8_t*>(hp);
                cur_hoff = 0;
                cur_hcap = alloc_sz;
            }
            host_dst[k] = cur_hchunk + cur_hoff;
            slabs[k] = host_dst[k];   // USM host pointer is directly readable on device
            cur_hoff += eb;
            expert_host_bytes += experts[k].body_bytes;
            ++experts_host;
        }

        // Stream Section 4 sequentially in <= 64 MiB windows and scatter to VRAM / pinned USM host chunks
        const uint64_t s4_base = f.section_offset(4);
        size_t i0 = 0;
        while (i0 < n) {
            const uint64_t w0 = file_off[by_file[i0]];
            uint64_t w1 = w0;
            size_t i1 = i0;
            while (i1 < n && file_off[by_file[i1]] == w1 && (w1 + experts[by_file[i1]].body_bytes - w0 <= kStage || i1 == i0)) {
                w1 += experts[by_file[i1]].body_bytes;
                ++i1;
            }
            if (!f.reader().read_at(s4_base + w0, L.stage, static_cast<size_t>(w1 - w0), err)) {
                cudaFreeHost(st);
                return false;
            }
            size_t a = i0;
            while (a < i1) {
                const uint32_t k = by_file[a];
                const size_t len0 = static_cast<size_t>(experts[k].body_bytes);
                const uint8_t* src = L.stage + (file_off[k] - w0);
                if (in_vram[k]) {
                    // Coalesce contiguous VRAM destinations within the same VRAM chunk
                    size_t b = a + 1;
                    size_t run_src = len0;
                    uint8_t* dst0 = dev_dst[k];
                    uint8_t* expected_next = dst0 + align_up(len0, 64);
                    if (align_up(len0, 64) == len0) {
                        const int cid0 = vram_chunk_id[k];
                        while (b < i1) {
                            const uint32_t kb = by_file[b];
                            const size_t lb = static_cast<size_t>(experts[kb].body_bytes);
                            if (!in_vram[kb] || vram_chunk_id[kb] != cid0 || dev_dst[kb] != expected_next || align_up(lb, 64) != lb) break;
                            run_src += lb;
                            expected_next += lb;
                            ++b;
                        }
                    }
                    e = cudaMemcpy(dst0, src, run_src, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); cudaFreeHost(st); return false; }
                    a = b;
                } else {
                    std::memcpy(host_dst[k], src, len0);
                    ++a;
                }
            }
            i0 = i1;
        }

        double h2d_bytes_tok = 0.0;
        for (size_t k = 0; k < n; ++k) {
            if (!in_vram[k]) h2d_bytes_tok += static_cast<double>(sr.p_hit[k]) * static_cast<double>(experts[k].body_bytes);
        }
        est_h2d_mb_per_tok = h2d_bytes_tok / 1048576.0;
        tier_mode = (experts_host == 0) ? "A" : "B";
        expert_bytes = total_exp_bytes;
        d_sec4 = !sec4_chunks_.empty() ? sec4_chunks_[0] : (!host_sec4_chunks_.empty() ? static_cast<const uint8_t*>(host_sec4_chunks_[0]) : nullptr);
#else
        if (!L.experts()) { cudaFreeHost(st); return false; }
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
        expert_vram_bytes = expert_bytes;
        experts_vram = static_cast<int>(n);
        tier_mode = "A";
#endif
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMemcpy(d_experts, experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e == cudaSuccess) e = cudaMemcpy(slab_tab_, slabs.data(), n * sizeof(void*), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); cudaFreeHost(st); return false; }
        d_slab_ptrs = slab_tab_;
    }
    cudaFreeHost(st);
    cudaDeviceSynchronize();
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    // When pack_in_place already packed all S8_K/S6_K trunk matrices into (qp, ep) during load(), nothing remains to duplicate!
    std::vector<DevMat*> mats;
#if defined(STRATA_USE_SYCL)
    auto add = [&](DevMat& m) { if (m.p && !m.qp && (m.code == 8 || m.code == 6) && m.cols % 64 == 0) mats.push_back(&m); };
#else
    auto add = [&](DevMat& m) { if (m.p && !m.qp && m.code == 8 && m.cols % 64 == 0) mats.push_back(&m); };
#endif
    add(head);
    add(mixer.down); add(mixer.up);
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        add(L.gdn.qkv); add(L.gdn.z); add(L.gdn.out);
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_gate); add(L.moe.sh_up); add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    if (mats.empty()) return true;
    auto al256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    uint64_t need = 0;
    for (DevMat* m : mats) need += al256(static_cast<size_t>(m->rows) * m->cols) + al256(static_cast<size_t>(m->rows) * (m->cols / 64) * 4);
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    if (need + keep_free > freeb) return true;
    constexpr size_t kSlabCap = 1ull << 30;
    size_t i0 = 0;
    while (i0 < mats.size()) {
        size_t slab_sz = 0, i1 = i0;
        while (i1 < mats.size()) {
            const size_t item = al256(static_cast<size_t>(mats[i1]->rows) * mats[i1]->cols) +
                                al256(static_cast<size_t>(mats[i1]->rows) * (mats[i1]->cols / 64) * 4);
            if (slab_sz + item > kSlabCap && i1 > i0) break;
            slab_sz += item;
            ++i1;
        }
        uint8_t* slab = nullptr;
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&slab), slab_sz);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packed S8_K slab)"); return false; }
        packed_bufs_.push_back(slab);
        size_t cur = 0;
        for (size_t j = i0; j < i1; ++j) {
            DevMat* m = mats[j];
            const size_t qb = al256(static_cast<size_t>(m->rows) * m->cols);
            const size_t eb = al256(static_cast<size_t>(m->rows) * (m->cols / 64) * 4);
            int8_t* q = reinterpret_cast<int8_t*>(slab + cur); cur += qb;
            float* ep = reinterpret_cast<float*>(slab + cur);  cur += eb;
#if defined(STRATA_USE_SYCL)
            gpu::repack_sk_s8(m->p, m->code, m->rows, m->cols, q, ep, nullptr);
#else
            ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, nullptr);
#endif
            m->qp = q;
            m->ep = ep;
        }
        packed_bytes += slab_sz;
        i0 = i1;
    }
    cudaDeviceSynchronize();
    return true;
}

void GpuModel::release() {
    for (void* p : packed_bufs_) if (p) cudaFree(p);
    packed_bufs_.clear();
    packed_bytes = 0;
    if (arena_) cudaFree(arena_);
    if (sec4_) cudaFree(sec4_);
    for (uint8_t* p : sec4_chunks_) if (p) cudaFree(p);
    sec4_chunks_.clear();
    for (void* p : host_sec4_chunks_) if (p) cudaFreeHost(p);
    host_sec4_chunks_.clear();
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(const_cast<uint8_t**>(slab_tab_));
    if (h_embed_buf_) cudaFreeHost(h_embed_buf_);
    arena_ = sec4_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    h_embed_buf_ = nullptr;
    h_embed = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    trunk_bytes = expert_bytes = expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    est_h2d_mb_per_tok = 0.0;
    tier_mode = "A";
    order_source.clear();
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[384];
    if (experts_host > 0) {
        std::snprintf(b, sizeof b,
                      "q4lite: tier %s (%s), trunk %.2f GiB%s, experts %.2f GiB VRAM (%d) + %.2f GiB USM-host (%d, est %.1f MiB/tok PCIe), %zu layers, load %.1f s",
                      tier_mode.c_str(), order_source.c_str(), trunk_bytes / 1073741824.0,
                      h_embed ? " (+0.48 GiB host embed)" : "",
                      expert_vram_bytes / 1073741824.0, experts_vram,
                      expert_host_bytes / 1073741824.0, experts_host, est_h2d_mb_per_tok,
                      layers.size(), load_seconds);
    } else {
        std::snprintf(b, sizeof b,
                      "q4lite: tier A, trunk %.2f GiB%s, experts %.2f GiB (%d VRAM), %zu layers, load %.1f s",
                      trunk_bytes / 1073741824.0,
                      h_embed ? " (+0.48 GiB host embed)" : "",
                      expert_bytes / 1073741824.0, experts_vram, layers.size(), load_seconds);
    }
    return b;
}

std::string GpuModel::describe_expert_profile(const Q4File& f) const {
    const StrpRank sr = compute_expert_order(f, "strp");
    char b[256];
    std::snprintf(b, sizeof b, "expert ranking: %s (%zu experts)\n", sr.how.c_str(), sr.order.size());
    return b;
}

}  // namespace strata::q4lite
