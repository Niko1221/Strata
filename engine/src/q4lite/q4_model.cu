// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_moe.hpp"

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
    size_t cursor = 0;
    uint8_t* stage = nullptr;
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

    // S_K matrix [rows, cols]
    bool mat(const std::string& name, int rows, int cols, DevMat& out) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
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
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed)) {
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

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    LoaderImpl L(*this, f, opt, err);
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    layers.clear();
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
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
    L.dry = false;
    L.cursor = 0;
    if (!L.trunk()) { cudaFreeHost(st); return false; }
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
        // Allocate Section 4 in <= 2 GiB expert-aligned chunks on SYCL / Level Zero so no single USM buffer
        // exceeds 4 GiB (avoids 32-bit stateful surface wrap and >20 GiB 2 MiB page-alias driver issues on B70).
        struct ExpLoc { uint64_t off, bytes; size_t k; };
        std::vector<ExpLoc> order;
        order.reserve(n);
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
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
                order.push_back({en.body_offset, en.body_bytes, k});
            }
        }
        std::sort(order.begin(), order.end(), [](const ExpLoc& a, const ExpLoc& b) { return a.off < b.off; });
        constexpr uint64_t kMaxChunk = 2ull << 30;
        const uint64_t s4_base = f.section_offset(4);
        size_t i0 = 0;
        while (i0 < order.size()) {
            const uint64_t c_off = order[i0].off;
            uint64_t c_end = c_off;
            size_t i1 = i0;
            while (i1 < order.size() && (order[i1].off + order[i1].bytes - c_off <= kMaxChunk || i1 == i0)) {
                c_end = order[i1].off + order[i1].bytes;
                ++i1;
            }
            const uint64_t c_len = c_end - c_off;
            uint8_t* c_ptr = nullptr;
            e = cudaMalloc(reinterpret_cast<void**>(&c_ptr), static_cast<size_t>(c_len));
            if (e != cudaSuccess) {
                err = cuda_err(e, ("cudaMalloc (expert chunk " + std::to_string(c_len >> 20) + " MiB)").c_str());
                cudaFreeHost(st);
                return false;
            }
            sec4_chunks_.push_back(c_ptr);
            for (uint64_t done = 0; done < c_len; done += kStage) {
                const size_t nb = static_cast<size_t>(std::min<uint64_t>(kStage, c_len - done));
                if (!f.reader().read_at(s4_base + c_off + done, L.stage, nb, err)) { cudaFreeHost(st); return false; }
                e = cudaMemcpy(c_ptr + done, L.stage, nb, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (expert chunk)"); cudaFreeHost(st); return false; }
            }
            for (size_t j = i0; j < i1; ++j) slabs[order[j].k] = c_ptr + (order[j].off - c_off);
            expert_bytes += c_len;
            i0 = i1;
        }
        d_sec4 = sec4_chunks_.empty() ? nullptr : sec4_chunks_[0];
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
    std::vector<DevMat*> mats;
#if defined(STRATA_USE_SYCL)
    auto add = [&](DevMat& m) { if (m.p && (m.code == 8 || m.code == 6) && m.cols % 64 == 0) mats.push_back(&m); };
#else
    auto add = [&](DevMat& m) { if (m.p && m.code == 8 && m.cols % 64 == 0) mats.push_back(&m); };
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
    auto al256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    uint64_t need = 0;
    for (DevMat* m : mats) need += al256(static_cast<size_t>(m->rows) * m->cols) + al256(static_cast<size_t>(m->rows) * (m->cols / 64) * 4);
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    if (need + keep_free > freeb) return true;   // not enough room: keep plain S8_K GEMV
#if defined(STRATA_USE_SYCL)
    if (!std::getenv("STRATA_Q4_PACK_FORCE") && (trunk_bytes + expert_bytes + need > (25600ull << 20))) return true;
#endif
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
    layers.clear();
    experts.clear();
}

std::string GpuModel::report() const {
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

}  // namespace strata::q4lite
