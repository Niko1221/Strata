// src/ling32/ling32_model.cu - loads a Ling-3.2-Air .strata onto the GPU (see ling32_model.hpp).
#include "ling32_model.hpp"

#include "strata/ling32/ling32_sk.hpp"
#include "ling32_trace.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <cstdio>
#include <cstring>
#include <thread>
#include <atomic>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#endif

namespace strata::ling32 {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 128u << 20;  // pinned staging buffer
inline size_t align_up(size_t n, size_t a = kAlign) { return (n + a - 1) / a * a; }
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x40);  // NaN stays a NaN
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);               // round to nearest even
}
std::string cuda_err(cudaError_t e, const char* what) { return std::string(what) + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Ling32File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    size_t cursor = 0;
    uint8_t* stage = nullptr;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Ling32File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}

    // arena slot of `bytes`: the offset (dry pass: only counted)
    size_t slot(size_t bytes) {
        const size_t at = cursor;
        cursor += align_up(bytes);
        return at;
    }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    bool put_bytes(size_t at, const void* host, size_t n) {
        if (dry) return true;
        cudaError_t e = cudaMemcpy(m.arena_ + at, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
        if (opt.verify_upload) {
            std::vector<uint8_t> back(n);
            e = cudaMemcpy(back.data(), m.arena_ + at, n, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy D2H"); return false; }
            if (std::memcmp(back.data(), host, n) != 0) ++verify_fail;
        }
        return true;
    }

    // read a whole tensor from the file straight to the arena in staged chunks
    bool upload_raw(const TensorInfo& t, int section, size_t at) {
        if (dry) return true;
        if (f.is_gguf()) {
            if (t.bytes <= kStage) {
                if (!f.read_tensor(t, section, stage, err)) return false;
                cudaError_t e = cudaMemcpy(m.arena_ + at, stage, static_cast<size_t>(t.bytes), cudaMemcpyHostToDevice);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D"); return false; }
                if (opt.verify_upload) {
                    std::vector<uint8_t> back(static_cast<size_t>(t.bytes));
                    cudaMemcpy(back.data(), m.arena_ + at, back.size(), cudaMemcpyDeviceToHost);
                    if (std::memcmp(back.data(), stage, back.size()) != 0) ++verify_fail;
                }
                return true;
            }
            std::vector<uint8_t> buf(static_cast<size_t>(t.bytes));
            if (!f.read_tensor(t, section, buf.data(), err)) return false;
            for (uint64_t done = 0; done < t.bytes; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, t.bytes - done));
                std::memcpy(stage, buf.data() + done, n);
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
        const TensorInfo* t = section == 1 ? m_find1(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }
    const TensorInfo* m_find1(const std::string& n) { return f.man().find(n); }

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
    bool mat(const std::string& name, int rows, int cols, DevMat& out, int section = 1) {
        const TensorInfo* t = find(name, section);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_superblock_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, section, at)) return false;
        out.p = dev(at);
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        if (section == 1) { ++m.trunk_tensors_loaded; m.trunk_bytes += t->bytes; }
        return true;
    }

    // S_K matrices of equal codec and width stacked row-wise in one slab; the parts stay addressable as views
    bool mat_stack2(const std::vector<std::string>& names, const std::vector<int>& rows, int cols, DevMat& whole, const std::vector<DevMat*>& views) {
        std::vector<const TensorInfo*> ts;
        size_t total = 0;
        int code = 0, all_rows = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const TensorInfo* t = find(names[i]);
            if (!t || !shape_is(*t, {rows[i], cols})) return false;
            if (!fmt_is_sk(t->fmt) || (code && fmt_sk_code(t->fmt) != code)) { err = "the stacked tensors " + names[i] + " differ in codec or are not S_K"; return false; }
            code = fmt_sk_code(t->fmt);
            ts.push_back(t);
            total += t->bytes;
            all_rows += rows[i];
        }
        const size_t at = slot(total);
        size_t off = 0;
        const uint8_t* base = dev(at);
        for (size_t i = 0; i < ts.size(); ++i) {
            if (!upload_raw(*ts[i], 1, at + off)) return false;
            *views[i] = DevMat{base ? base + off : nullptr, code, rows[i], cols};
            off += ts[i]->bytes;
            ++m.trunk_tensors_loaded;
        }
        m.trunk_bytes += total;
        whole = DevMat{base, code, all_rows, cols};
        return true;
    }

    // the five KDA input projections stacked in one slab (equal codec required)
    bool mat_stack(const std::vector<std::string>& names, int rows, int cols, DevMat& out) {
        std::vector<const TensorInfo*> ts;
        for (const auto& n : names) {
            const TensorInfo* t = find(n);
            if (!t || !shape_is(*t, {rows, cols})) return false;
            if (!fmt_is_sk(t->fmt) || (!ts.empty() && t->fmt != ts[0]->fmt)) { err = "the stacked tensors " + n + " differ in codec"; return false; }
            ts.push_back(t);
        }
        size_t total = 0;
        for (auto* t : ts) total += t->bytes;
        const size_t at = slot(total);
        size_t off = 0;
        for (auto* t : ts) {
            if (!upload_raw(*t, 1, at + off)) return false;
            off += t->bytes;
            ++m.trunk_tensors_loaded;
        }
        m.trunk_bytes += total;
        out.p = dev(at);
        out.code = fmt_sk_code(ts[0]->fmt);
        out.rows = rows * static_cast<int>(names.size());
        out.cols = cols;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16, F16 or S_K widened on the host)
    bool f32(const std::string& name, int64_t numel, const float*& out, int section = 1, const std::vector<int64_t>* shape_check = nullptr) {
        const TensorInfo* t = find(name, section);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        (void)shape_check;
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            if (t->fmt == Fmt::F32 && static_cast<size_t>(t->bytes) <= kStage) {
                std::vector<uint8_t> raw(t->bytes);
                if (!f.read_tensor(*t, section, raw.data(), err) || !put_bytes(at, raw.data(), raw.size())) return false;
            } else {
                std::vector<float> v;
                if (!f.read_float(*t, section, v, err) || !put_bytes(at, v.data(), v.size() * 4)) return false;
            }
        }
        out = reinterpret_cast<const float*>(dev(at));
        if (section == 1) { ++m.trunk_tensors_loaded; m.trunk_bytes += static_cast<uint64_t>(numel) * 4; }
        return true;
    }

    // kv_b_proj [H*(nope+v), kv_lora] -> wk_b [H, nope, kv_lora], wv_b [H, v, kv_lora] (BF16)
    bool mla_split(const std::string& name, MlaLayer& L) {
        const Cfg& c = m.cfg;
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {int64_t(c.H) * (c.nope + c.vhead), c.kv_lora})) return false;
        const size_t kb = size_t(c.H) * c.nope * c.kv_lora * 2, vb = size_t(c.H) * c.vhead * c.kv_lora * 2;
        const size_t ak = slot(kb), av = slot(vb);
        if (!dry) {
            std::vector<uint16_t> src;
            if (t->fmt == Fmt::BF16) {
                src.resize(t->bytes / 2);
                if (!f.read_tensor(*t, 1, src.data(), err)) return false;
            } else {  // an S_K or float kv_b_proj: widen, then round to BF16
                std::vector<float> v;
                if (!f.read_float(*t, 1, v, err)) return false;
                src.resize(v.size());
                for (size_t i = 0; i < v.size(); ++i) src[i] = f32_to_bf16(v[i]);
            }
            std::vector<uint16_t> wk(kb / 2), wv(vb / 2);
            const size_t rowlen = c.kv_lora, per_head = size_t(c.nope + c.vhead);
            for (int h = 0; h < c.H; ++h) {
                std::memcpy(wk.data() + size_t(h) * c.nope * rowlen, src.data() + (h * per_head) * rowlen, size_t(c.nope) * rowlen * 2);
                std::memcpy(wv.data() + size_t(h) * c.vhead * rowlen, src.data() + (h * per_head + c.nope) * rowlen, size_t(c.vhead) * rowlen * 2);
            }
            if (!put_bytes(ak, wk.data(), kb) || !put_bytes(av, wv.data(), vb)) return false;
        }
        L.wk_b = reinterpret_cast<const uint16_t*>(dev(ak));
        L.wv_b = reinterpret_cast<const uint16_t*>(dev(av));
        m.mla_split_bytes += kb + vb;
        ++m.trunk_tensors_loaded;
        return true;
    }

    bool trunk() {
        const Cfg& c = m.cfg;
        const int D = c.D, C = c.kda_channels();
        if (!mat("model.word_embeddings.weight", c.V, D, m.embed) || !mat("lm_head.weight", c.V, D, m.head) || !f32("model.norm.weight", D, m.final_norm)) return false;
        if (m.embed.code != 8) { err = "model.word_embeddings.weight is not S8_K"; return false; }
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = "model.layers." + std::to_string(il), pa = p + ".attention";
            L.is_mla = c.is_mla(il);
            L.is_moe = c.is_moe(il);
            if (!f32(p + ".input_layernorm.weight", D, L.in_ln) || !f32(p + ".post_attention_layernorm.weight", D, L.post_ln)) return false;
            if (L.is_mla) {
                MlaLayer& a = L.mla;
                if (c.q_lora > 0) {
                    if (!mat(pa + ".q_a_proj.weight", c.q_lora, D, a.q_a) || !f32(pa + ".q_a_layernorm.weight", c.q_lora, a.q_a_ln) ||
                        !mat(pa + ".q_b_proj.weight", c.mla_q_dim(), c.q_lora, a.q_b))
                        return false;
                } else {
                    if (!mat(pa + ".q_proj.weight", c.mla_q_dim(), D, a.q)) return false;
                }
                if (!mat(pa + ".kv_a_proj_with_mqa.weight", c.mla_latent_vals(), D, a.kva) ||
                    !f32(pa + ".kv_a_layernorm.weight", c.kv_lora, a.kva_ln) || !f32(pa + ".g_proj.weight", int64_t(c.H) * D, a.g_proj) ||
                    !mla_split(pa + ".kv_b_proj.weight", a) || !mat(pa + ".dense.weight", D, c.H * c.vhead, a.dense))
                    return false;
            } else {
                KdaLayer& a = L.kda;
                if (!mat_stack({pa + ".q_proj.weight", pa + ".k_proj.weight", pa + ".v_proj.weight", pa + ".f_proj.weight", pa + ".g_proj.weight"}, C, D, a.qkvfg) ||
                    !mat(pa + ".o_proj.weight", D, C, a.o) || !f32(pa + ".q_conv1d.weight", int64_t(C) * c.conv_k, a.qconv) || !f32(pa + ".k_conv1d.weight", int64_t(C) * c.conv_k, a.kconv) ||
                    !f32(pa + ".v_conv1d.weight", int64_t(C) * c.conv_k, a.vconv) || !f32(pa + ".b_proj.weight", int64_t(c.H) * D, a.b_proj) || !f32(pa + ".A_log", c.H, a.A_log) ||
                    !f32(pa + ".dt_bias", C, a.dt_bias) || !f32(pa + ".o_norm.weight", c.hd, a.o_norm))
                    return false;
                if (c.conv_k != 4) { err = "short_conv_kernel_size is not 4"; return false; }
            }
            if (!L.is_moe) {
                if (!mat(p + ".mlp.gate_proj.weight", c.I_dense, D, L.dense.gate) || !mat(p + ".mlp.up_proj.weight", c.I_dense, D, L.dense.up) || !mat(p + ".mlp.down_proj.weight", D, c.I_dense, L.dense.down)) return false;
            } else {
                MoeLayer& e = L.moe;
                if (!f32(p + ".mlp.gate.weight", int64_t(c.n_exp) * D, e.gate_w) || !f32(p + ".mlp.gate.expert_bias", c.n_exp, e.gate_bias) ||
                    !mat(p + ".mlp.shared_experts.gate_proj.weight", c.I_shared, D, e.sh_gate) || !mat(p + ".mlp.shared_experts.up_proj.weight", c.I_shared, D, e.sh_up) ||
                    !mat(p + ".mlp.shared_experts.down_proj.weight", D, c.I_shared, e.sh_down))
                    return false;
            }
        }
        if (c.is_looped()) {
            const int core_len = c.loop_core_len(), r = c.loop_gate_rank;
            m.loop_layers.assign(static_cast<size_t>(core_len), LoopLayer{});
            for (int ci = 0; ci < core_len; ++ci) {
                const std::string lp = "model.layers." + std::to_string(c.loop_start + ci) + ".loop_adapter.";
                LoopLayer& lw = m.loop_layers[static_cast<size_t>(ci)];
                if (!f32(lp + "msg_query.weight", int64_t(2) * D, lw.msg_query) ||
                    !f32(lp + "attn_ctrl_down.weight", int64_t(r) * 2 * D, lw.ctrl_down[0]) ||
                    !f32(lp + "attn_ctrl_gain.weight", int64_t(D) * r, lw.ctrl_gain[0]) ||
                    !f32(lp + "attn_ctrl_forget.weight", int64_t(D) * r, lw.ctrl_forget[0]) ||
                    !f32(lp + "ffn_ctrl_down.weight", int64_t(r) * 2 * D, lw.ctrl_down[1]) ||
                    !f32(lp + "ffn_ctrl_gain.weight", int64_t(D) * r, lw.ctrl_gain[1]) ||
                    !f32(lp + "ffn_ctrl_forget.weight", int64_t(D) * r, lw.ctrl_forget[1]))
                    return false;
            }
        }
        return true;
    }

    bool lookahead() {
        const Cfg& c = m.cfg;
        for (int il = c.first_k_dense; il < c.n_layers; ++il)
            for (int k = 0; k < 2; ++k) {
                if (!((opt.lookahead_ks >> k) & 1)) continue;
                const std::string base = std::string("lookahead_router_k") + (k ? "4" : "2") + ".layers." + std::to_string(il);
                const uint64_t before = cursor;
                if (!mat(base + ".weight", c.n_exp, c.D, m.layers[il].moe.look[k], 2) || !f32(base + ".bias", c.n_exp, m.layers[il].moe.look_bias[k], 2)) return false;
                m.lookahead_bytes += cursor - before;
            }
        return true;
    }

    bool i32(const std::string& name, int64_t numel, const int32_t*& out, int section) {
        const TensorInfo* t = find(name, section);
        if (!t) return false;
        if (t->fmt != Fmt::I32 || t->numel() != numel) { err = "tensor " + name + " is not I32 [" + std::to_string(numel) + "]"; return false; }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, section, at)) return false;
        out = reinterpret_cast<const int32_t*>(dev(at));
        return true;
    }

    // Section 4 -> one device block, double-buffered reads
    bool map_experts() {
#if defined(__linux__)
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, opt.device) != cudaSuccess || !prop.pageableMemoryAccess) {
            err = "map_experts needs a GPU that reads pageable host memory (pageableMemoryAccess = 1, the GB10 does); this one does not";
            return false;
        }
        const long page = ::sysconf(_SC_PAGESIZE);
        const uint64_t a0 = base / page * page, lead = base - a0;
        const int fd = ::open(f.path().c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open the model file to map it"; return false; }
        void* p = ::mmap(nullptr, static_cast<size_t>(lead + total), PROT_READ, MAP_SHARED, fd, static_cast<off_t>(a0));
        ::close(fd);
        if (p == MAP_FAILED) { err = "mmap of Section 4 failed"; return false; }
        m.map_base_ = p;
        m.map_len_ = static_cast<size_t>(lead + total);
        ::madvise(p, m.map_len_, MADV_WILLNEED);
        if (opt.lock_mapped && ::mlock(p, m.map_len_) != 0) std::fprintf(stderr, "note: mlock of the mapped experts failed (RLIMIT_MEMLOCK); continuing unlocked\n");
        // read every page once so the cache is warm before the first token (parallel: the disk is the limit on a cold start)
        {
            const int nt = std::max(1, opt.map_threads);
            std::vector<std::thread> th;
            std::vector<unsigned long long> sums(nt, 0);
            const size_t chunk = 16ull << 20;
            std::atomic<size_t> next{0};
            for (int t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    const volatile uint8_t* b = static_cast<const volatile uint8_t*>(p);
                    unsigned long long s = 0;
                    for (;;) {
                        const size_t at = next.fetch_add(chunk);
                        if (at >= m.map_len_) break;
                        const size_t end = std::min<size_t>(m.map_len_, at + chunk);
                        for (size_t o = at; o < end; o += static_cast<size_t>(page)) s += b[o];
                    }
                    sums[t] = s;
                });
            for (auto& x : th) x.join();
        }
        const uint8_t* b4 = static_cast<const uint8_t*>(p) + lead;
        m.sec4_mapped_ = b4;
        m.expert_bytes = total;
        m.experts_mapped = true;
        if (opt.verify_upload) {  // the bytes the GPU will read against a plain read of the file
            std::vector<uint8_t> a;
            for (size_t k = 0; k < m.experts.size(); k += std::max<size_t>(1, m.experts.size() / 7)) {
                const ExpertDesc& d = m.experts[k];
                a.resize(d.body_bytes);
                if (!f.reader().read_at(base + d.off, a.data(), a.size(), err)) return false;
                if (std::memcmp(a.data(), b4 + d.off, a.size()) != 0) ++verify_fail;
            }
        }
        return true;
#else
        err = "map_experts is Linux only";
        return false;
#endif
    }

    // Section 4 in chunks: device memory while the driver gives it (1 GiB pieces, then 256 MiB, then 64 MiB; the end of it goes back as the engine's reserve), then pinned host memory (1 GiB pieces, the last one
    // just big enough).  Slabs are packed whole into the chunks in file order; m.slab_tab_ gets each slab's address.  `rd` reads Section 4 bytes (off, n) into a page-aligned staging buffer.
    template <class Rd>
    bool upload_segmented(Rd& rd, uint8_t* stage_buf, uint64_t total) {
        constexpr size_t kMiB = 1ull << 20, kGiB = 1ull << 30;
        const size_t nexp = m.experts.size();
        std::vector<uint32_t> ord(nexp);
        for (size_t k = 0; k < nexp; ++k) ord[k] = static_cast<uint32_t>(k);
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) { return m.experts[a].off < m.experts[b].off; });
        struct Chunk { uint8_t* dev; uint8_t* host; size_t cap; bool is_host; };
        std::vector<Chunk> ch;
        // 1. device chunks, as many as the driver gives
        {
            uint64_t got = 0;
            uint64_t limit = total + 2 * kGiB;   // STRATA_L32_SEG_DEVMAX_MIB=N: stop at N MiB of device chunks (tests of the pinned part)
            if (const char* dv = std::getenv("STRATA_L32_SEG_DEVMAX_MIB")) limit = std::strtoull(dv, nullptr, 10) * kMiB;
            l32::trace("segmented: allocating device chunks (1 GiB pieces first)");
            for (const size_t piece : {kGiB, 256 * kMiB, 64 * kMiB, 16 * kMiB}) {
                while (got + (limit < total + 2 * kGiB ? piece : 0) <= limit && got < limit) {
                    void* p = nullptr;
                    if (cudaMalloc(&p, piece) != cudaSuccess) { cudaGetLastError(); break; }
                    ch.push_back({static_cast<uint8_t*>(p), nullptr, piece, false});
                    got += piece;
                    if (piece == kGiB && ch.size() % 8 == 0) l32::trace("segmented: %.0f GiB of device chunks", got / 1073741824.0);
                }
                l32::trace("segmented: %.2f GiB of device chunks after the %.0f MiB pieces", got / 1073741824.0, piece / 1048576.0);
            }
            if (got < total && !std::getenv("STRATA_L32_SEG_DEVMAX_MIB")) {   // the driver ran out: give back the engine's share (activations, KV, state)
                const uint64_t give = std::max<uint64_t>(opt.reserve_bytes, 1280 * kMiB);
                uint64_t freed = 0;
                while (freed < give && !ch.empty()) { freed += ch.back().cap; cudaFree(ch.back().dev); ch.pop_back(); }
            }
            for (auto& c : ch) m.exp_chunks_.push_back({c.dev, false});
        }
        // 2. pack: device chunks first, then pinned host chunks allocated as needed
        struct Dest { uint32_t chunk; uint64_t off; };
        std::vector<Dest> dest(nexp);
        uint64_t remaining = 0;
        for (size_t k = 0; k < nexp; ++k) remaining += (static_cast<uint64_t>(m.experts[k].body_bytes) + 255) / 256 * 256;
        size_t cur = 0, n_dev = ch.size();
        uint64_t used = 0;
        bool host_checked = false;
        for (uint32_t k : ord) {
            const uint64_t n = (static_cast<uint64_t>(m.experts[k].body_bytes) + 255) / 256 * 256;
            for (;;) {
                if (cur < ch.size() && used + n <= ch[cur].cap) break;
                if (cur < ch.size()) { ++cur; used = 0; }
                if (cur < ch.size()) continue;
                // a new pinned host chunk
                if (!host_checked) {
                    host_checked = true;
                    uint64_t avail = ~0ull;
#if defined(_WIN32)
                    MEMORYSTATUSEX ms;
                    ms.dwLength = sizeof ms;
                    if (GlobalMemoryStatusEx(&ms)) avail = ms.ullAvailPhys;
#endif
                    std::fprintf(stderr, "ling32: routed experts: %.2f GiB in %zu device chunks, %.2f GiB to pin in host memory (system RAM available %.1f GiB, keeping %.0f GiB free)\n",
                                 (total - remaining) / 1073741824.0, n_dev, remaining / 1073741824.0, avail == ~0ull ? -1.0 : avail / 1073741824.0, opt.host_free_floor / 1073741824.0);
                    if (avail != ~0ull && avail < remaining + opt.host_free_floor) {
                        err = "not enough free system RAM for the pinned part of the routed experts";
                        return false;
                    }
                }
                size_t cap = static_cast<size_t>(std::min<uint64_t>(kGiB, (remaining + 16 * kMiB + 64 * kMiB - 1) / (64 * kMiB) * (64 * kMiB)));
                void* h = nullptr;
#if defined(_WIN32)
                // hipHostMalloc memory counts against the same ~63 GiB the driver lets a process allocate for the GPU as device memory does; ordinary pages registered with the driver do not
                l32::trace("segmented: pinned chunk, VirtualAlloc %.2f GiB", cap / 1073741824.0);
                h = VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!h) { err = "VirtualAlloc failed for a pinned chunk of the routed experts"; return false; }
                l32::trace("segmented: pinned chunk, cudaHostRegister %.2f GiB", cap / 1073741824.0);
                cudaError_t e = cudaHostRegister(h, cap, cudaHostRegisterMapped | cudaHostRegisterPortable);
                l32::trace("segmented: pinned chunk registered (%s)", e == cudaSuccess ? "ok" : "failed");
                if (e != cudaSuccess) { cudaGetLastError(); VirtualFree(h, 0, MEM_RELEASE); err = cuda_err(e, "cudaHostRegister (pinned chunk of the routed experts)"); return false; }
#else
                cudaError_t e = cudaHostAlloc(&h, cap, cudaHostAllocMapped | cudaHostAllocPortable);
                if (e != cudaSuccess) { cudaGetLastError(); err = cuda_err(e, "cudaHostAlloc (pinned chunk of the routed experts)"); return false; }
#endif
                m.exp_chunks_.push_back({h, true});
                std::fprintf(stderr, "ling32: pinned chunk %zu (%.2f GiB) registered\n", ch.size() - n_dev + 1, cap / 1073741824.0);
                void* dp = h;
                if (cudaHostGetDevicePointer(&dp, h, 0) != cudaSuccess) { cudaGetLastError(); dp = h; }
                ch.push_back({static_cast<uint8_t*>(dp), static_cast<uint8_t*>(h), cap, true});
                used = 0;
            }
            dest[k] = {static_cast<uint32_t>(cur), used};
            used += n;
            remaining -= n;
        }
        // 3. upload in groups of consecutive slabs that fit the staging buffer
        std::fprintf(stderr, "ling32: planned %zu chunks, uploading\n", ch.size());
        const uint64_t sbase = f.section_offset(4);
        std::vector<const uint8_t*> tab(nexp);
        std::vector<const uint8_t*> host_of(nexp, nullptr);   // the CPU address of a slab that lives in pinned host memory
        size_t i0 = 0;
        while (i0 < nexp) {
            const uint64_t first = m.experts[ord[i0]].off;
            size_t i1 = i0;
            while (i1 < nexp && m.experts[ord[i1]].off + m.experts[ord[i1]].body_bytes - first <= kStage) ++i1;
            if (i1 == i0) { err = "a routed-expert slab is larger than the staging buffer"; return false; }
            const uint64_t span = m.experts[ord[i1 - 1]].off + m.experts[ord[i1 - 1]].body_bytes - first;
            bool good = true;
            std::string er;
            rd(first, static_cast<size_t>(span), stage_buf, good, er);
            if (!good) { err = er; return false; }
            for (size_t k = i0; k < i1; ++k) {
                const ExpertDesc& d = m.experts[ord[k]];
                const Dest& de = dest[ord[k]];
                const Chunk& c = ch[de.chunk];
                if (c.is_host) {
                    std::memcpy(c.host + de.off, stage_buf + (d.off - first), d.body_bytes);
                } else {
                    const cudaError_t e = cudaMemcpy(c.dev + de.off, stage_buf + (d.off - first), d.body_bytes, cudaMemcpyHostToDevice);
                    if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); return false; }
                }
                tab[ord[k]] = c.dev + de.off;
                if (c.is_host) host_of[ord[k]] = c.host + de.off;
            }
            i0 = i1;
            if (((first >> 30) / 4) != ((m.experts[ord[i0 < nexp ? i0 : nexp - 1]].off >> 30) / 4)) std::fprintf(stderr, "ling32: uploaded %.1f GiB\n", (first + span) / 1073741824.0);
        }
        m.seg_tab_host_ = std::move(tab);
        m.experts_segmented = true;
        std::fprintf(stderr, "ling32: all slabs uploaded, verifying\n");
        if (opt.verify_upload && !f.is_gguf()) {
            std::vector<uint8_t> a, b;
            for (size_t k = 0; k < nexp; k += std::max<size_t>(1, nexp / 7)) {
                const ExpertDesc& d = m.experts[k];
                a.resize(d.body_bytes);
                b.resize(d.body_bytes);
                if (!f.reader().read_at(sbase + d.off, a.data(), a.size(), err)) return false;
                if (host_of[k]) std::memcpy(b.data(), host_of[k], b.size());   // (a device-side copy out of the registered pages is not needed and stalled on Windows)
                else cudaMemcpy(b.data(), m.seg_tab_host_[k], b.size(), cudaMemcpyDeviceToHost);
                if (a != b) ++verify_fail;
            }
        }
        std::fprintf(stderr, "ling32: %s\n", "segmented upload verified"); 
        return true;
    }

    bool experts() {
        if (opt.map_experts) {
            if (f.is_gguf()) { err = "map_experts is only supported for .strata files; GGUF experts are transcoded into GPU memory"; return false; }
            return map_experts();
        }
        const uint64_t total = f.section_bytes(4);
        bool seg = opt.segmented_experts;
        if (const char* sv = std::getenv("STRATA_L32_SEGMENTED"); sv && sv[0] == '1') seg = true;
        cudaError_t e = cudaSuccess;
        if (!seg) {
            l32::trace("experts: ONE cudaMalloc of %.2f GiB", total / 1073741824.0);
            e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), total);
            l32::trace("experts: the single cudaMalloc %s", e == cudaSuccess ? "succeeded" : "failed");
            if (e != cudaSuccess) {
                cudaGetLastError();
                m.sec4_ = nullptr;
                std::fprintf(stderr, "ling32: one allocation of %.2f GiB failed (%s): routed experts go into chunks (device memory first, then pinned host memory)\n", total / 1073741824.0, cudaGetErrorString(e));
                seg = true;
            }
        }
        if (f.is_gguf()) {
            std::vector<uint8_t> gguf_sec4(static_cast<size_t>(total));
            if (!f.transcode_all_experts(gguf_sec4.data(), total, err)) return false;
            std::fprintf(stderr, "ling32: GGUF routed experts transcoded (FWHT-128 + S_K), %.2f GiB\n", total / 1073741824.0);
            uint8_t* pin = nullptr;
            if ((e = cudaMallocHost(reinterpret_cast<void**>(&pin), kStage)) != cudaSuccess) { err = cuda_err(e, "cudaMallocHost"); return false; }
            auto rd_mem = [&](uint64_t off, size_t n, uint8_t* dst, bool& good, std::string& er) {
                (void)er;
                good = true;
                std::memcpy(dst, gguf_sec4.data() + off, n);
            };
            if (seg) {
                const bool sok = upload_segmented(rd_mem, pin, total);
                cudaFreeHost(pin);
                if (!sok) return false;
                m.expert_bytes = total;
                return true;
            }
            for (uint64_t done = 0; done < total; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, total - done));
                std::memcpy(pin, gguf_sec4.data() + done, n);
                e = cudaMemcpy(m.sec4_ + done, pin, n, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) { cudaFreeHost(pin); err = cuda_err(e, "cudaMemcpy H2D (GGUF experts)"); return false; }
            }
            cudaFreeHost(pin);
            m.expert_bytes = total;
            return true;
        }
        uint8_t* pin[2] = {nullptr, nullptr};
        l32::trace("experts: cudaMallocHost 2 x %.0f MiB staging", kStage / 1048576.0);
        for (auto& p : pin)
            if ((e = cudaMallocHost(reinterpret_cast<void**>(&p), kStage)) != cudaSuccess) { err = cuda_err(e, "cudaMallocHost"); return false; }
        l32::trace("experts: staging pinned, uploading (%s)", seg ? "segmented" : "one block");
        const uint64_t base = f.section_offset(4);
        bool ok = true;
        std::string rerr;
        size_t n_prev = 0;
        uint64_t off_prev = 0;
        int cur = 0;
#if defined(__linux__)
        // read with pread and drop each chunk from the page cache right after: 77 GiB of slabs must not sit in the cache next to the copy in GPU memory
        // (on a unified-memory machine they are the same RAM)
        const int fd = ::open(f.path().c_str(), O_RDONLY);
        auto rd = [&](uint64_t off, size_t n, uint8_t* dst, bool& good, std::string& er) {
            good = true;
            if (fd < 0) { good = f.reader().read_at(base + off, dst, n, er); return; }
            size_t got = 0;
            while (got < n) {
                const ssize_t r = ::pread(fd, dst + got, n - got, static_cast<off_t>(base + off + got));
                if (r <= 0) { good = false; er = "pread failed or short at Section 4 offset " + std::to_string(off + got); return; }
                got += static_cast<size_t>(r);
            }
            posix_fadvise(fd, static_cast<off_t>(base + off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
        };
#elif defined(_WIN32)
        // unbuffered reads (FILE_FLAG_NO_BUFFERING): 81 GB of slabs must not pass through the Windows file cache on a machine with 32 GB of system RAM.  The pinned staging
        // buffers are page aligned and the section is 16 KiB aligned; anything else falls back to the buffered reader.  STRATA_L32_BUFFERED=1 turns this off.
        HANDLE wh = INVALID_HANDLE_VALUE;
        if (const char* bv = std::getenv("STRATA_L32_BUFFERED"); !(bv && bv[0] == '1'))
            wh = CreateFileA(f.path().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        auto rd = [&](uint64_t off, size_t n, uint8_t* dst, bool& good, std::string& er) {
            good = true;
            const uint64_t at = base + off;
            if (wh == INVALID_HANDLE_VALUE || (at & 4095u) || (reinterpret_cast<uintptr_t>(dst) & 4095u) || n > kStage) { good = f.reader().read_at(at, dst, n, er); return; }
            const size_t want = (n + 4095u) & ~static_cast<size_t>(4095u);
            size_t got = 0;
            while (got < want) {
                const uint64_t pos = at + got;
                OVERLAPPED ov = {};
                ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFu);
                ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(want - got, 1u << 30));
                DWORD r = 0;
                if (!ReadFile(wh, dst + got, chunk, &r, &ov) || r == 0) break;
                got += r;
                if (r < chunk) break;
            }
            if (got < n) { good = false; er = "unbuffered read failed or short at Section 4 offset " + std::to_string(off + got); }
        };
#else
        auto rd = [&](uint64_t off, size_t n, uint8_t* dst, bool& good, std::string& er) { good = f.reader().read_at(base + off, dst, n, er); };
#endif
        if (seg) {
            const bool sok = upload_segmented(rd, pin[0], total);
            for (auto& p : pin) cudaFreeHost(p);
#if defined(__linux__)
            if (fd >= 0) ::close(fd);
#endif
#if defined(_WIN32)
            if (wh != INVALID_HANDLE_VALUE) CloseHandle(wh);
#endif
            std::fprintf(stderr, "ling32: %s\n", "staging buffers released"); 
            if (!sok) return false;
            m.expert_bytes = total;
            return true;
        }
        bool good = true;
        size_t n0 = static_cast<size_t>(std::min<uint64_t>(kStage, total));
        if (n0) rd(0, n0, pin[0], good, rerr);
        if (!good) { err = rerr; ok = false; }
        n_prev = n0;
        off_prev = 0;
        for (uint64_t next = n0; ok && n_prev; ) {
            const size_t nn = static_cast<size_t>(std::min<uint64_t>(kStage, total - next));
            bool good2 = true;
            std::string er2;
            std::thread th;
            if (nn) th = std::thread(rd, next, nn, pin[cur ^ 1], std::ref(good2), std::ref(er2));
            e = cudaMemcpy(m.sec4_ + off_prev, pin[cur], n_prev, cudaMemcpyHostToDevice);
            if (th.joinable()) th.join();
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy H2D (experts)"); ok = false; break; }
            if (!good2) { err = er2; ok = false; break; }
            off_prev = next;
            n_prev = nn;
            next += nn;
            cur ^= 1;
        }
        for (auto& p : pin) cudaFreeHost(p);
#if defined(__linux__)
        if (fd >= 0) ::close(fd);
#endif
#if defined(_WIN32)
        if (wh != INVALID_HANDLE_VALUE) CloseHandle(wh);
#endif
        if (!ok) return false;
        m.expert_bytes = total;
        if (opt.verify_upload) {  // a few slabs back from the device against the file
            std::vector<uint8_t> a, b;
            for (size_t k = 0; k < m.experts.size(); k += std::max<size_t>(1, m.experts.size() / 7)) {
                const ExpertDesc& d = m.experts[k];
                a.resize(d.body_bytes);
                b.resize(d.body_bytes);
                if (!f.reader().read_at(base + d.off, a.data(), a.size(), err)) return false;
                cudaMemcpy(b.data(), m.sec4_ + d.off, b.size(), cudaMemcpyDeviceToHost);
                if (a != b) ++verify_fail;
            }
        }
        return true;
    }
};

bool GpuModel::load(const Ling32File& f, const LoadOptions& opt, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    release();
    cfg = f.cfg();
    const Cfg& c = cfg;
    cudaError_t e = cudaSetDevice(opt.device);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaSetDevice"); return false; }
    LoaderImpl L(*this, f, opt, err);
    l32::trace("loader: start (device %d)", opt.device);

    // expert directory -> descriptors
    const auto& dir = f.expert_directory();
    l32::trace("loader: validating the expert directory (%zu entries)", dir.size());
    if (!f.validate_directory(err)) return false;
    l32::trace("loader: expert directory valid");
    experts.resize(dir.size());
    for (size_t i = 0; i < dir.size(); ++i)
        experts[i] = {dir[i].body_offset, dir[i].gu_code_id, dir[i].dn_code_id, static_cast<int>(dir[i].dn_offset), static_cast<int>(dir[i].body_bytes)};
    {
        int mx = 4;
        size_t cnt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t i = 0; i < dir.size(); ++i) {
            mx = std::max(mx, std::max<int>(dir[i].gu_code_id, dir[i].dn_code_id));
            ++cnt[std::min<int>(8, dir[i].gu_code_id)];
            ++cnt[std::min<int>(8, dir[i].dn_code_id)];
        }
        std::fprintf(stderr, "ling32: routed expert matrices by code: S4 %zu, S5 %zu, S6 %zu, S8 %zu\n", cnt[4], cnt[5], cnt[6], cnt[8]);
        gpu::set_moe_max_code(mx);
        std::fprintf(stderr, "ling32: routed experts use S_K codes up to S%d_K\n", mx);
    }
    l32::trace("loader: reading the rank map");
    if (!f.load_rank_map(rank_to_eid, eid_to_rank, err)) {  // the rank map is Section 2 (optional for Mode A)
        rank_to_eid.clear();
        eid_to_rank.clear();
        err.clear();
    }
    l32::trace("loader: rank map done");

    // plan the arena (dry pass), then check the memory before allocating anything
    L.dry = true;
    if (!L.trunk() || (opt.load_lookahead && !L.lookahead())) return false;
    trunk_bytes = 0; mla_split_bytes = 0; lookahead_bytes = 0; trunk_tensors_loaded = 0;
    arena_size_ = L.cursor;
    l32::trace("loader: dry pass done, trunk arena %.2f GiB; cudaMemGetInfo", arena_size_ / 1073741824.0);
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    l32::trace("loader: cudaMemGetInfo free %.2f GiB of %.2f GiB", free_b / 1073741824.0, total_b / 1073741824.0);
#if defined(__linux__)
    {   // unified memory (GB10, Strix Halo): the GPU shares the host RAM and cudaMemGetInfo counts only MemFree, not the page cache the kernel gives back on demand
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, opt.device) == cudaSuccess && prop.integrated) {
            if (FILE* mi = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                unsigned long long kb = 0;
                while (std::fgets(line, sizeof line, mi))
                    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
                std::fclose(mi);
                if (kb * 1024ull > free_b) free_b = static_cast<size_t>(kb * 1024ull);
            }
        }
    }
#endif
    const uint64_t need = arena_size_ + (opt.load_experts && !opt.map_experts ? f.section_bytes(4) : 0) + opt.reserve_bytes;
    bool integrated = false;
    {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, opt.device) == cudaSuccess) integrated = prop.integrated != 0;
    }
    // On a unified-memory machine neither number is exact: memory the driver holds from an earlier process shows as "used" yet is handed to the next
    // cudaMalloc (measured on the GB10: 80 GiB allocate and memset with only 59 GiB "available").  There the allocation itself decides.
    if (free_b < need && !integrated) {
        char buf[320];
        std::snprintf(buf, sizeof buf, "Mode A needs %.2f GiB of GPU memory (trunk %.2f + routed experts %.2f + %.2f reserved) and %.2f GiB are free; the tiered modes (B, C) are not built yet",
                      need / 1073741824.0, arena_size_ / 1073741824.0, f.section_bytes(4) / 1073741824.0, opt.reserve_bytes / 1073741824.0, free_b / 1073741824.0);
        err = buf;
        return false;
    }
    l32::trace("loader: cudaMalloc trunk arena %.2f GiB", arena_size_ / 1073741824.0);
    e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc for the trunk"); arena_ = nullptr; return false; }
    l32::trace("loader: cudaMalloc trunk arena done; cudaMallocHost staging %.0f MiB", kStage / 1048576.0);
    e = cudaMallocHost(reinterpret_cast<void**>(&L.stage), kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost"); return false; }
    l32::trace("loader: staging buffer pinned; uploading the trunk");
    L.dry = false;
    L.cursor = 0;
    layers.clear();
    const bool ok = L.trunk() && (!opt.load_lookahead || L.lookahead());
    cudaFreeHost(L.stage);
    L.stage = nullptr;
    if (!ok) return false;
    l32::trace("loader: trunk uploaded");
    // everything not loaded is counted: the trunk table minus what the layer table named
    trunk_tensors_skipped = f.man().trunk.size() > trunk_tensors_loaded ? f.man().trunk.size() - trunk_tensors_loaded : 0;
    if (opt.load_experts) l32::trace("loader: routed experts, Section 4 = %.2f GiB (load_experts, map_experts=%d)", f.section_bytes(4) / 1073741824.0, opt.map_experts ? 1 : 0);
    if (opt.load_experts && !L.experts()) return false;
    l32::trace("loader: experts() returned");
    std::fprintf(stderr, "ling32: %s\n", "experts() returned");
    e = cudaMalloc(reinterpret_cast<void**>(&d_experts), experts.size() * sizeof(ExpertDesc));
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc"); d_experts = nullptr; return false; }
    cudaMemcpy(d_experts, experts.data(), experts.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    std::fprintf(stderr, "ling32: %s\n", "expert descriptors copied");
    d_sec4 = experts_mapped ? sec4_mapped_ : sec4_;
    if (opt.load_experts) {  // the slab table the MoE kernels read (a tiered store replaces it per layer)
        std::vector<const uint8_t*> tab(experts.size());
        for (size_t k = 0; k < experts.size(); ++k) tab[k] = experts_segmented ? seg_tab_host_[k] : d_sec4 + experts[k].off;
        e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), tab.size() * sizeof(const uint8_t*));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc"); slab_tab_ = nullptr; return false; }
        cudaMemcpy(slab_tab_, tab.data(), tab.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice);
        d_slab_ptrs = slab_tab_;
    }
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensors differ between the file and the device after the upload"; return false; }
    (void)c;
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m && m.code == 8 && !m.qp) mats.push_back(&m); };
    add(head);
    for (auto& L : layers) {
        add(L.kda.qkvfg); add(L.kda.o);
        add(L.mla.q); add(L.mla.q_a); add(L.mla.q_b); add(L.mla.kva); add(L.mla.dense);
        add(L.dense.gate); add(L.dense.up); add(L.dense.down);
        add(L.moe.sh_gate); add(L.moe.sh_up); add(L.moe.sh_down);
    }
    if (mtp.loaded) {   // the MTP layer's chain steps are single-token decodes too
        add(mtp.eh);
        add(mtp.layer.mla.q); add(mtp.layer.mla.kva); add(mtp.layer.mla.dense);
        add(mtp.layer.moe.sh_gate); add(mtp.layer.moe.sh_up); add(mtp.layer.moe.sh_down);
    }
    uint64_t need = 0;
    for (const DevMat* m : mats) need += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    if (need == 0 || need + keep_free > fr) return true;   // not enough room: the superblock kernels stay in use
    for (DevMat* m : mats) {
        int8_t* q = nullptr;
        float* ep = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&q), static_cast<size_t>(m->rows) * m->cols) != cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&ep), static_cast<size_t>(m->rows) * (m->cols / 64) * 4) != cudaSuccess) {
            cudaGetLastError();
            if (q) cudaFree(q);
            err = "cudaMalloc (packed S8_K copies)";
            return false;
        }
        gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
        m->qp = q;
        m->ep = ep;
        packed_bufs_.push_back(q);
        packed_bufs_.push_back(ep);
        packed_bytes += static_cast<uint64_t>(m->rows) * m->cols + static_cast<uint64_t>(m->rows) * (m->cols / 64) * 4;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { err = std::string("repack_s8: ") + cudaGetErrorString(e); return false; }
    return true;
}

bool GpuModel::build_mla_expanded(std::string& err) {
#if defined(STRATA_USE_HIP)
    err = "the expanded-form MLA prefill is CUDA only for now";
    return false;
#else
    std::vector<MlaLayer*> mlas;   // the trunk MLA layers and, when the sidecar is loaded, the MTP layer (its prefill chunks take the expanded form too: the speculative prefill otherwise pays the absorbed attention for one extra layer)
    for (auto& L : layers) mlas.push_back(&L.mla);
    if (mtp.loaded) mlas.push_back(&mtp.layer.mla);
    for (MlaLayer* Mp : mlas) {
        MlaLayer& M = *Mp;
        if (!M.wk_b || !M.wv_b || M.wk16) continue;
        const size_t nk = static_cast<size_t>(cfg.H) * cfg.nope * cfg.kv_lora, nv = static_cast<size_t>(cfg.H) * cfg.vhead * cfg.kv_lora;
        uint16_t *k16 = nullptr, *v16 = nullptr;
        if (cudaMalloc(reinterpret_cast<void**>(&k16), nk * 2) != cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&v16), nv * 2) != cudaSuccess) {
            cudaGetLastError();
            if (k16) cudaFree(k16);
            err = "cudaMalloc (fp16 MLA projection weights)";
            return false;
        }
        gpu::mla_exp_convert_weights(M.wk_b, nk, k16, 0);
        gpu::mla_exp_convert_weights(M.wv_b, nv, v16, 0);
        M.wk16 = k16;
        M.wv16 = v16;
        mla_exp_bufs_.push_back(k16);
        mla_exp_bufs_.push_back(v16);
        mla_exp_bytes += (nk + nv) * 2;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { err = std::string("mla_exp_convert_weights: ") + cudaGetErrorString(e); return false; }
    return true;
#endif
}

bool GpuModel::load_mtp(const std::string& path, std::string& err) {
    for (void* p : mtp_bufs_) cudaFree(p);
    mtp_bufs_.clear();
    drop_mtp_host();
    mtp = MtpWeights{};
    if (layers.empty()) { err = "load_mtp: load the trunk first"; return false; }
    const Cfg& c = cfg;
    const int D = c.D;
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().layout != artifact::StrataLayout::Page16K) { err = "not a .strata v1.1 file: " + path; return false; }
    std::string kind;
    if (!rd.manifest_top_string("kind", kind) || kind != "mtp_sidecar") { err = "not an MTP sidecar (manifest kind): " + path; return false; }
    json::JVal man;
    try { man = json::json_parse(rd.manifest_json()); } catch (const std::exception& ex) { err = std::string("MTP sidecar manifest: ") + ex.what(); return false; }
    std::unordered_map<std::string, TensorInfo> tab;
    detail::load_table(man.get("trunk_tensors"), tab);
    const json::JVal* mj = man.get("mtp");
    if (const json::JVal* b = man.get("build")) mtp.build = b->str();
    if (const json::JVal* lj = man.get("license")) if (const json::JVal* sp = lj->get("spdx")) mtp.license_spdx = sp->str();
    if (mj) {
        if (const json::JVal* v = mj->get("gu_code")) mtp.gu_code = std::atoi(v->str().c_str() + 1);
        if (const json::JVal* v = mj->get("dn_code")) mtp.dn_code = std::atoi(v->str().c_str() + 1);
        if (const json::JVal* v = mj->get("dense_code")) mtp.dense_code = std::atoi(v->str().c_str() + 1);
    }
    const uint64_t s1 = rd.header().sections[1].file_offset;
    auto up = [&](const TensorInfo& t, const void* host, size_t n, const void** out) -> bool {
        void* d = nullptr;
        cudaError_t e = cudaMalloc(&d, std::max<size_t>(n, 16));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (MTP)"); return false; }
        mtp_bufs_.push_back(d);
        e = cudaMemcpy(d, host, n, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy (MTP)"); return false; }
        mtp.bytes += n;
        *out = d;
        (void)t;
        return true;
    };
    auto find = [&](const std::string& n) -> const TensorInfo* {
        auto it = tab.find("mtp." + n);
        if (it == tab.end()) { err = "MTP sidecar has no tensor mtp." + n; return nullptr; }
        return &it->second;
    };
    auto raw = [&](const TensorInfo& t, std::vector<uint8_t>& buf) -> bool {
        buf.resize(static_cast<size_t>(t.bytes));
        return rd.read_at(s1 + t.off, buf.data(), buf.size(), err);
    };
    auto f32 = [&](const std::string& n, int64_t numel, const float*& out) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->fmt != Fmt::F32 || t->numel() != numel) { err = "mtp." + n + " is not F32 [" + std::to_string(numel) + "]"; return false; }
        std::vector<uint8_t> b;
        const void* d = nullptr;
        if (!raw(*t, b) || !up(*t, b.data(), b.size(), &d)) return false;
        out = static_cast<const float*>(d);
        return true;
    };
    auto mat = [&](const std::string& n, int64_t rows, int64_t cols, DevMat& m) -> bool {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (!fmt_is_sk(t->fmt) || t->shape.size() != 2 || t->shape[0] != rows || t->shape[1] != cols) { err = "mtp." + n + " has the wrong format or shape"; return false; }
        std::vector<uint8_t> b;
        const void* d = nullptr;
        if (!raw(*t, b) || !up(*t, b.data(), b.size(), &d)) return false;
        m.p = static_cast<const uint8_t*>(d);
        m.code = fmt_sk_code(t->fmt);
        m.rows = static_cast<int>(rows);
        m.cols = static_cast<int>(cols);
        return true;
    };
    Layer& L = mtp.layer;
    L.is_mla = L.is_moe = true;
    MlaLayer& a = L.mla;
    MoeLayer& e = L.moe;
    if (!f32("input_layernorm.weight", D, L.in_ln) || !f32("post_attention_layernorm.weight", D, L.post_ln) || !f32("enorm.weight", D, mtp.enorm) || !f32("hnorm.weight", D, mtp.hnorm) ||
        !f32("final_layernorm.weight", D, mtp.final_ln) || !mat("eh_proj.weight", D, 2 * D, mtp.eh) || !mat("attention.q_proj.weight", c.mla_q_dim(), D, a.q) ||
        !mat("attention.kv_a_proj_with_mqa.weight", c.mla_latent_vals(), D, a.kva) || !f32("attention.kv_a_layernorm.weight", c.kv_lora, a.kva_ln) ||
        !f32("attention.g_proj.weight", int64_t(c.H) * D, a.g_proj) || !mat("attention.dense.weight", D, c.H * c.vhead, a.dense) || !f32("mlp.gate.weight", int64_t(c.n_exp) * D, e.gate_w) ||
        !f32("mlp.gate.expert_bias", c.n_exp, e.gate_bias) || !mat("mlp.shared_experts.gate_proj.weight", c.I_shared, D, e.sh_gate) ||
        !mat("mlp.shared_experts.up_proj.weight", c.I_shared, D, e.sh_up) || !mat("mlp.shared_experts.down_proj.weight", D, c.I_shared, e.sh_down))
        return false;
    if (tab.count("mtp.draft_head.weight") && !mat("draft_head.weight", c.V, D, mtp.dhead)) return false;
    {   // kv_b_proj BF16 [H * (nope + v), kv_lora] -> wk_b / wv_b, as the trunk's MLA layers
        const TensorInfo* t = find("attention.kv_b_proj.weight");
        if (!t) return false;
        if (t->fmt != Fmt::BF16 || t->shape.size() != 2 || t->shape[0] != int64_t(c.H) * (c.nope + c.vhead) || t->shape[1] != c.kv_lora) { err = "mtp.attention.kv_b_proj.weight is not BF16 [H*(nope+v), kv_lora]"; return false; }
        std::vector<uint8_t> b;
        if (!raw(*t, b)) return false;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(b.data());
        const size_t rowlen = c.kv_lora, per_head = size_t(c.nope + c.vhead);
        std::vector<uint16_t> wk(size_t(c.H) * c.nope * rowlen), wv(size_t(c.H) * c.vhead * rowlen);
        for (int h = 0; h < c.H; ++h) {
            std::memcpy(wk.data() + size_t(h) * c.nope * rowlen, src + (h * per_head) * rowlen, size_t(c.nope) * rowlen * 2);
            std::memcpy(wv.data() + size_t(h) * c.vhead * rowlen, src + (h * per_head + c.nope) * rowlen, size_t(c.vhead) * rowlen * 2);
        }
        const void *dk = nullptr, *dv = nullptr;
        if (!up(*t, wk.data(), wk.size() * 2, &dk) || !up(*t, wv.data(), wv.size() * 2, &dv)) return false;
        a.wk_b = static_cast<const uint16_t*>(dk);
        a.wv_b = static_cast<const uint16_t*>(dv);
    }
    // the 512 routed experts
    const auto& dir = rd.expert_directory();
    if (dir.size() != static_cast<size_t>(c.n_exp)) { err = "MTP sidecar: Section 3 holds " + std::to_string(dir.size()) + " experts, expected " + std::to_string(c.n_exp); return false; }
    const uint64_t sec4_bytes = rd.header().sections[4].byte_length, sec4_off = rd.header().sections[4].file_offset;
    std::vector<ExpertDesc> desc(dir.size());
    int mx = 0;
    for (size_t i = 0; i < dir.size(); ++i) {
        const auto& d = dir[i];
        if (d.expert_id != i || d.body_offset + d.body_bytes > sec4_bytes || d.body_offset % kPage16K != 0) { err = "MTP sidecar: bad expert directory entry " + std::to_string(i); return false; }
        desc[i] = {d.body_offset, d.gu_code_id, d.dn_code_id, static_cast<int>(d.dn_offset), static_cast<int>(d.body_bytes)};
        mx = std::max<int>(mx, std::max<int>(d.gu_code_id, d.dn_code_id));
        mtp.min_code = std::min<int>(mtp.min_code, std::min<int>(d.gu_code_id, d.dn_code_id));
        if (!sk_superblock_bytes(d.gu_code_id) || !sk_superblock_bytes(d.dn_code_id)) { err = "MTP sidecar: expert " + std::to_string(i) + " uses a code this engine has no GPU kernel for (S" + std::to_string(std::max<int>(d.gu_code_id, d.dn_code_id)) + ")"; return false; }
    }
    uint8_t* dsec4 = nullptr;
    cudaError_t ce = cudaSuccess;
    if (mtp_pool) {   // the experts go to pinned RAM; the tier store serves them from there (LRU slots on the card, evictable like the trunk's experts)
        uint8_t* hs = nullptr;
        ce = cudaHostAlloc(reinterpret_cast<void**>(&hs), static_cast<size_t>(sec4_bytes), cudaHostAllocPortable);
        if (ce != cudaSuccess) { err = cuda_err(ce, "cudaHostAlloc (MTP experts)"); return false; }
        mtp.h_sec4 = hs;
        mtp.sec4_bytes = sec4_bytes;
        mtp.h_desc = desc;
        for (uint64_t done = 0; done < sec4_bytes; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, sec4_bytes - done));
            if (!rd.read_at(sec4_off + done, hs + done, n, err)) return false;
        }
    } else {
        ce = cudaMalloc(reinterpret_cast<void**>(&dsec4), static_cast<size_t>(sec4_bytes));
        if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMalloc (MTP experts)"); return false; }
        mtp_bufs_.push_back(dsec4);
        {
            std::vector<uint8_t> stg(kStage);
            for (uint64_t done = 0; done < sec4_bytes; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, sec4_bytes - done));
                if (!rd.read_at(sec4_off + done, stg.data(), n, err)) return false;
                ce = cudaMemcpy(dsec4 + done, stg.data(), n, cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMemcpy (MTP experts)"); return false; }
            }
        }
        mtp.bytes += sec4_bytes;
    }
    ExpertDesc* dd = nullptr;
    ce = cudaMalloc(reinterpret_cast<void**>(&dd), desc.size() * sizeof(ExpertDesc));
    if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMalloc"); return false; }
    mtp_bufs_.push_back(dd);
    cudaMemcpy(dd, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice);
    const uint8_t** dt = nullptr;
    if (!mtp_pool) {
        std::vector<const uint8_t*> tabp(desc.size());
        for (size_t i = 0; i < desc.size(); ++i) tabp[i] = dsec4 + desc[i].off;
        ce = cudaMalloc(reinterpret_cast<void**>(&dt), tabp.size() * sizeof(const uint8_t*));
        if (ce != cudaSuccess) { err = cuda_err(ce, "cudaMalloc"); return false; }
        mtp_bufs_.push_back(dt);
        cudaMemcpy(dt, tabp.data(), tabp.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice);
    }
    mtp.d_sec4 = dsec4;
    mtp.d_experts = dd;
    mtp.d_slab_ptrs = dt;
    mtp.loaded = true;
    std::fprintf(stderr, "ling32: MTP sidecar %s: build %s, licence %s, experts S%d / S%d, %.2f GiB on the card\n", path.c_str(), mtp.build.c_str(), mtp.license_spdx.c_str(), mtp.gu_code, mtp.dn_code, mtp.bytes / 1073741824.0);
    return true;
}

void GpuModel::drop_mtp_host() {
    if (mtp.h_sec4) { cudaFreeHost(mtp.h_sec4); mtp.h_sec4 = nullptr; }
}

void GpuModel::release() {
    for (void* p : mtp_bufs_) cudaFree(p);
    mtp_bufs_.clear();
    drop_mtp_host();
    mtp = MtpWeights{};
    for (void* p : packed_bufs_) cudaFree(p);
    packed_bufs_.clear();
    for (void* p : mla_exp_bufs_) cudaFree(p);
    mla_exp_bufs_.clear();
    mla_exp_bytes = 0;
    packed_bytes = 0;
    if (arena_) cudaFree(arena_);
    if (sec4_) cudaFree(sec4_);
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(slab_tab_);
    for (auto& c : exp_chunks_) {
        if (!c.second) { cudaFree(c.first); continue; }
#if defined(_WIN32)
        cudaHostUnregister(c.first);
        VirtualFree(c.first, 0, MEM_RELEASE);
#else
        cudaFreeHost(c.first);
#endif
    }
    exp_chunks_.clear();
    seg_tab_host_.clear();
    experts_segmented = false;
#if defined(__linux__)
    if (map_base_) { ::munmap(map_base_, map_len_); }
#endif
    map_base_ = nullptr; map_len_ = 0; sec4_mapped_ = nullptr; slab_tab_ = nullptr; d_slab_ptrs = nullptr; experts_mapped = false;
    arena_ = nullptr; sec4_ = nullptr; d_experts = nullptr; d_sec4 = nullptr;
    arena_used_ = arena_size_ = 0;
    layers.clear();
    loop_layers.clear();
    experts.clear();
    embed = head = DevMat{};
    final_norm = nullptr;
}

std::string GpuModel::report() const {
    char b[512];
    std::snprintf(b, sizeof b, "loaded %llu trunk tensors (%llu in the file not loaded: the DFly drafter section, sq.*): trunk %.2f GiB (MLA split %.1f MiB, lookahead %.1f MiB), routed experts %.2f GiB resident, in %.1f s",
                  static_cast<unsigned long long>(trunk_tensors_loaded), static_cast<unsigned long long>(trunk_tensors_skipped), arena_size_ / 1073741824.0, mla_split_bytes / 1048576.0,
                  lookahead_bytes / 1048576.0, expert_bytes / 1073741824.0, load_seconds);
    return b;
}

}  // namespace strata::ling32

#if defined(STRATA_USE_HIP) && defined(_WIN32)
// the shim routes cudaMemGetInfo through the main engine's WDDM-budget helper (src/core/device.cu); the standalone Ling build uses the runtime's own numbers
namespace strata::hip_compat {
hipError_t mem_get_info(size_t* free_bytes, size_t* total_bytes) { return hipMemGetInfo(free_bytes, total_bytes); }
}  // namespace strata::hip_compat
#endif
