// ling32_metal_main.cpp - Ling-3.2-Air on Apple Metal (L32-METAL).  Host driver: loads the .strata file (trunk into one arena, Section 4 as ONE no-copy
// buffer over an mmap of the file), builds the dispatch tape of the 42 layers and runs it through the mtl_rt runtime.  The kernels are MSL
// (ling32_core.metal), compiled at run time with the model constants in the prelude.
//   ling32-metal --model F.strata --jobs jobs.jsonl --out DIR [--ctx N] [--chunk N] [--only id,id] [--gen N] [--tf N] [--layers-for id,id]
//   ling32-metal --model F.strata --ids 1,2,3 --gen 16
#include "mtl_rt.h"
#include "strata/ling32/ling32_file.hpp"
#include "strata/ling32/ling32_json.hpp"
#include "strata/quant/sk_codecs.hpp"
#include "ling32_metal_serve.hpp"

#include <atomic>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// the one symbol of the shared CPU quant code that ling32_file.cpp links against (read_float of an S_K tensor): not used by the Metal engine's loader
namespace strata::quant::sk {
void dequant_sk_row(const uint8_t*, SkCode, float*, size_t) noexcept { std::fprintf(stderr, "ling32-metal: dequant_sk_row is not built\n"); std::abort(); }
}

using namespace strata::ling32;

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// A Mac with little memory: there is no hard minimum, the advice is 128 GB (the same recommendation as METAL_MIN_RAM_GIB in terminal/strata_control/ling32_family.py).  While the model
// and the engine buffers are made, a failure of the Metal runtime (it ends the process with exit code 4 and a one-line technical message) is followed by this note in plain words.
static std::atomic<bool> g_loading{false};
static double g_ws_gib = 0;
static void loading_failed_note() {
    if (!g_loading.load()) return;
    std::fprintf(stderr, "ling32-metal: this Mac could not hold the model in memory (its GPU allows about %.0f GiB at once). Ling runs best on a Mac with 128 GB or more; with less memory it may not load or be very slow. Close other programs, or use a Mac with more memory.\n", g_ws_gib);
}
static std::string fmt(const char* f, ...) {
    char b[4096];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}
static double rss_gib() {   // resident size of this process (task_info), GiB
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) != KERN_SUCCESS) return 0;
    return info.resident_size / 1073741824.0;
}

// ============================================================================================ model on the device
struct Mat {
    size_t off = 0;
    int code = 0, rows = 0, cols = 0;
};
struct KdaW { Mat qkvfg, o; size_t qconv = 0, kconv = 0, vconv = 0, b_proj = 0, A_log = 0, dt_bias = 0, o_norm = 0; };
struct MlaW { Mat q, q_a, q_b, kva, dense; size_t q_a_ln = 0, kva_ln = 0, g_proj = 0, wk_b = 0, wv_b = 0; };
struct LoopW { size_t msg_query = 0; size_t ctrl_down[2] = {}, ctrl_gain[2] = {}, ctrl_forget[2] = {}; };
struct LayerW {
    bool is_mla = false, is_moe = false;
    size_t in_ln = 0, post_ln = 0;
    KdaW kda;
    MlaW mla;
    Mat dg, du, dd;                       // dense MLP
    size_t gate_w = 0, gate_bias = 0;     // router
    Mat sg, su, sd;                       // shared expert
};
struct ExpertDescH { uint64_t off; int gu_code, dn_code, dn_off, body_bytes; };

struct Model {
    Cfg c;
    mtl::Buffer arena;     // trunk
    size_t arena_bytes = 0;
    mtl::Buffer sec4;      // Section 4 (routed experts), no-copy over the mmap (.strata) or transcoded buffer (.gguf)
    void* sec4_map = nullptr;
    size_t sec4_len = 0;
    mtl::Buffer desc;      // ExpertDescH [(il - first_k) * E + eid]
    Mat embed, head;
    size_t final_norm = 0;
    std::vector<LayerW> L;
    std::vector<LoopW> loop_w;
    int max_code = 4;
};

struct Loader {
    Ling32File& f;
    Model& m;
    std::string err;
    bool dry = true;
    size_t cur = 0;
    uint8_t* base = nullptr;
    size_t slot(size_t bytes) {
        const size_t at = (cur + 255) & ~size_t(255);
        cur = at + bytes;
        return at;
    }
    const TensorInfo* find(const std::string& n, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(n) : f.man().find2(n);
        if (!t) err = "tensor " + n + " is not in the file";
        return t;
    }
    bool shape_is(const TensorInfo& t, std::vector<int64_t> want) {
        if (t.shape == want) return true;
        std::string a, b;
        for (auto d : t.shape) a += std::to_string(d) + " ";
        for (auto d : want) b += std::to_string(d) + " ";
        err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        return false;
    }
    bool read(const TensorInfo& t, size_t at) {
        if (dry) return true;
        return f.read_tensor(t, 1, base + at, err);
    }
    bool mat(const std::string& name, int rows, int cols, Mat& out) {
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!fmt_is_sk(t->fmt) || cols % 256) { err = "tensor " + name + " is not an S_K matrix"; return false; }
        const int code = fmt_sk_code(t->fmt);
        if (t->bytes != uint64_t(rows) * (cols / 256) * sk_superblock_bytes(code)) { err = name + ": byte count"; return false; }
        const size_t at = slot(t->bytes);
        if (!read(*t, at)) return false;
        out = {at, code, rows, cols};
        return true;
    }
    bool mat_stack(const std::vector<std::string>& names, int rows, int cols, Mat& out) {
        std::vector<const TensorInfo*> ts;
        for (auto& n : names) {
            const TensorInfo* t = find(n);
            if (!t || !shape_is(*t, {rows, cols})) return false;
            if (!fmt_is_sk(t->fmt) || (!ts.empty() && t->fmt != ts[0]->fmt)) { err = "stacked tensors differ in codec: " + n; return false; }
            ts.push_back(t);
        }
        size_t total = 0;
        for (auto* t : ts) total += t->bytes;
        const size_t at = slot(total);
        size_t off = 0;
        for (auto* t : ts) {
            if (!read(*t, at + off)) return false;
            off += t->bytes;
        }
        out = {at, fmt_sk_code(ts[0]->fmt), rows * int(names.size()), cols};
        return true;
    }
    bool f32(const std::string& name, int64_t numel, size_t& out) {
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = name + ": element count"; return false; }
        const size_t at = slot(size_t(numel) * 4);
        if (!dry) {
            if (t->fmt == Fmt::F32) { if (!f.read_tensor(*t, 1, base + at, err)) return false; }
            else {
                std::vector<float> v;
                if (!f.read_float(*t, 1, v, err)) return false;
                std::memcpy(base + at, v.data(), v.size() * 4);
            }
        }
        out = at;
        return true;
    }
    bool mla_split(const std::string& name, MlaW& L) {
        const Cfg& c = m.c;
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {int64_t(c.H) * (c.nope + c.vhead), c.kv_lora})) return false;
        if (t->fmt != Fmt::BF16) { err = name + ": kv_b_proj is not BF16"; return false; }
        const size_t kb = size_t(c.H) * c.nope * c.kv_lora * 2, vb = size_t(c.H) * c.vhead * c.kv_lora * 2;
        const size_t ak = slot(kb), av = slot(vb);
        if (!dry) {
            std::vector<uint16_t> src(t->bytes / 2);
            if (!f.read_tensor(*t, 1, src.data(), err)) return false;
            const size_t rowlen = c.kv_lora, per_head = size_t(c.nope + c.vhead);
            for (int h = 0; h < c.H; ++h) {
                std::memcpy(base + ak + size_t(h) * c.nope * rowlen * 2, src.data() + (h * per_head) * rowlen, size_t(c.nope) * rowlen * 2);
                std::memcpy(base + av + size_t(h) * c.vhead * rowlen * 2, src.data() + (h * per_head + c.nope) * rowlen, size_t(c.vhead) * rowlen * 2);
            }
        }
        L.wk_b = ak;
        L.wv_b = av;
        return true;
    }
    bool trunk() {
        const Cfg& c = m.c;
        const int D = c.D, C = c.kda_channels();
        cur = 0;
        if (!mat("model.word_embeddings.weight", c.V, D, m.embed) || !mat("lm_head.weight", c.V, D, m.head) || !f32("model.norm.weight", D, m.final_norm)) return false;
        if (m.embed.code != 8) { err = "the embedding is not S8_K"; return false; }
        m.L.assign(c.n_layers, LayerW{});
        for (int il = 0; il < c.n_layers; ++il) {
            LayerW& L = m.L[il];
            const std::string p = "model.layers." + std::to_string(il), pa = p + ".attention";
            L.is_mla = c.is_mla(il);
            L.is_moe = c.is_moe(il);
            if (!f32(p + ".input_layernorm.weight", D, L.in_ln) || !f32(p + ".post_attention_layernorm.weight", D, L.post_ln)) return false;
            if (L.is_mla) {
                MlaW& a = L.mla;
                if (c.q_lora > 0) {
                    if (!mat(pa + ".q_a_proj.weight", c.q_lora, D, a.q_a) || !f32(pa + ".q_a_layernorm.weight", c.q_lora, a.q_a_ln) ||
                        !mat(pa + ".q_b_proj.weight", c.mla_q_dim(), c.q_lora, a.q_b))
                        return false;
                } else {
                    if (!mat(pa + ".q_proj.weight", c.mla_q_dim(), D, a.q)) return false;
                }
                if (!mat(pa + ".kv_a_proj_with_mqa.weight", c.mla_latent_vals(), D, a.kva) ||
                    !f32(pa + ".kv_a_layernorm.weight", c.kv_lora, a.kva_ln) || !f32(pa + ".g_proj.weight", int64_t(c.H) * D, a.g_proj) || !mla_split(pa + ".kv_b_proj.weight", a) ||
                    !mat(pa + ".dense.weight", D, c.H * c.vhead, a.dense))
                    return false;
            } else {
                KdaW& a = L.kda;
                if (!mat_stack({pa + ".q_proj.weight", pa + ".k_proj.weight", pa + ".v_proj.weight", pa + ".f_proj.weight", pa + ".g_proj.weight"}, C, D, a.qkvfg) ||
                    !mat(pa + ".o_proj.weight", D, C, a.o) || !f32(pa + ".q_conv1d.weight", int64_t(C) * c.conv_k, a.qconv) || !f32(pa + ".k_conv1d.weight", int64_t(C) * c.conv_k, a.kconv) ||
                    !f32(pa + ".v_conv1d.weight", int64_t(C) * c.conv_k, a.vconv) || !f32(pa + ".b_proj.weight", int64_t(c.H) * D, a.b_proj) || !f32(pa + ".A_log", c.H, a.A_log) ||
                    !f32(pa + ".dt_bias", C, a.dt_bias) || !f32(pa + ".o_norm.weight", c.hd, a.o_norm))
                    return false;
            }
            if (!L.is_moe) {
                if (!mat(p + ".mlp.gate_proj.weight", c.I_dense, D, L.dg) || !mat(p + ".mlp.up_proj.weight", c.I_dense, D, L.du) || !mat(p + ".mlp.down_proj.weight", D, c.I_dense, L.dd)) return false;
            } else {
                if (!f32(p + ".mlp.gate.weight", int64_t(c.n_exp) * D, L.gate_w) || !f32(p + ".mlp.gate.expert_bias", c.n_exp, L.gate_bias) ||
                    !mat(p + ".mlp.shared_experts.gate_proj.weight", c.I_shared, D, L.sg) || !mat(p + ".mlp.shared_experts.up_proj.weight", c.I_shared, D, L.su) ||
                    !mat(p + ".mlp.shared_experts.down_proj.weight", D, c.I_shared, L.sd))
                    return false;
            }
        }
        if (c.is_looped()) {
            const int core_len = c.loop_core_len(), r = c.loop_gate_rank;
            m.loop_w.assign(core_len, LoopW{});
            for (int ci = 0; ci < core_len; ++ci) {
                const std::string lp = "model.layers." + std::to_string(c.loop_start + ci) + ".loop_adapter.";
                LoopW& lw = m.loop_w[ci];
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
};

static void prefault(const uint8_t* p, size_t len, int nthreads) {   // read every 16 KiB page once so that the GPU never waits for the SSD
    std::vector<std::thread> th;
    std::vector<uint64_t> sums(nthreads, 0);
    const size_t pg = 16384, npg = len / pg;
    std::atomic<size_t> next{0};
    const double t0 = now_s();
    std::atomic<size_t> done{0};
    for (int i = 0; i < nthreads; ++i)
        th.emplace_back([&, i] {
            uint64_t s = 0;
            for (;;) {
                const size_t b = next.fetch_add(4096);   // 64 MiB per grab
                if (b >= npg) break;
                const size_t e = std::min(npg, b + 4096);
                for (size_t k = b; k < e; ++k) s += *(volatile const uint8_t*)(p + k * pg);
                done += e - b;
            }
            sums[i] = s;
        });
    size_t lastp = 0;
    while (done.load() < npg) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2000));
        const size_t d = done.load();
        if (d - lastp > npg / 10) { std::fprintf(stderr, "ling32-metal: prefault %.0f%% (%.1f GiB, %.0f s)\n", 100.0 * d / npg, d * pg / 1073741824.0, now_s() - t0); lastp = d; }
    }
    for (auto& t : th) t.join();
}

static bool load_model(mtl::Context& cx, Ling32File& f, Model& m, bool prefault_on, std::string& err) {
    const double t0 = now_s();
    m.c = f.cfg();
    Loader L{f, m, "", true, 0, nullptr};
    if (!f.validate_directory(err)) return false;
    if (!L.trunk()) { err = L.err; return false; }
    m.arena_bytes = L.cur;
    m.arena = cx.alloc(m.arena_bytes);
    L.base = m.arena.as<uint8_t>();
    L.dry = false;
    if (!L.trunk()) { err = L.err; return false; }
    std::fprintf(stderr, "ling32-metal: trunk %.2f GiB in the arena (%.1f s, rss %.1f GiB)\n", m.arena_bytes / 1073741824.0, now_s() - t0, rss_gib());
    const uint64_t len4 = f.section_bytes(4);
    if (f.is_gguf()) {
        m.sec4 = cx.alloc(len4);
        m.sec4_len = len4;
        if (!f.transcode_all_experts(m.sec4.ptr, len4, err)) return false;
        std::fprintf(stderr, "ling32-metal: GGUF routed experts transcoded (FWHT-128 + S_K), %.2f GiB (%.1f s, rss %.1f GiB)\n", len4 / 1073741824.0, now_s() - t0, rss_gib());
    } else {
        // Section 4: one no-copy buffer over a read-only private mapping of the file
        const uint64_t off4 = f.section_offset(4);
        if (off4 % 16384 || len4 % 16384) { err = "Section 4 is not 16 KiB aligned"; return false; }
        const int fd = open(f.path().c_str(), O_RDONLY);
        if (fd < 0) { err = "open " + f.path(); return false; }
        m.sec4_map = mmap(nullptr, len4, PROT_READ, MAP_PRIVATE, fd, off4);
        close(fd);
        if (m.sec4_map == MAP_FAILED) { err = "mmap of Section 4 failed"; return false; }
        m.sec4_len = len4;
        if (prefault_on) prefault(static_cast<const uint8_t*>(m.sec4_map), len4, 8);
        std::fprintf(stderr, "ling32-metal: Section 4 mapped, %.2f GiB (%.1f s, rss %.1f GiB)\n", len4 / 1073741824.0, now_s() - t0, rss_gib());
        m.sec4 = cx.wrap(m.sec4_map, len4);
    }
    const auto& dir = f.expert_directory();
    std::vector<ExpertDescH> d(dir.size());
    int mx = 4;
    for (size_t i = 0; i < dir.size(); ++i) {
        d[i] = {dir[i].body_offset, dir[i].gu_code_id, dir[i].dn_code_id, int(dir[i].dn_offset), int(dir[i].body_bytes)};
        mx = std::max(mx, std::max<int>(dir[i].gu_code_id, dir[i].dn_code_id));
    }
    m.max_code = mx;
    m.desc = cx.alloc(d.size() * sizeof(ExpertDescH));
    std::memcpy(m.desc.ptr, d.data(), d.size() * sizeof(ExpertDescH));
    std::fprintf(stderr, "ling32-metal: model loaded in %.1f s, rss %.1f GiB\n", now_s() - t0, rss_gib());
    return true;
}

// ============================================================================================ engine
struct Ref {
    const mtl::Buffer* b;
    size_t off;
};

struct Engine {
    mtl::Context& cx;
    Model& m;
    Cfg c;
    int lib = -1;
    int D, C, Nmax, max_ctx;
    int moe_tb = 64;   // experts with at least this many rows: full tiles of this size on the big kernels (0: off)
    int moe_g = 2;   // tiles of one expert per threadgroup (they share the decoded weights)
    int moe_mm_min = 0, moe_tm = 16;   // N >= moe_mm_min: routed experts grouped by expert on the matrix unit
    mtl::Buffer m_srt, m_pos, m_rowexp, m_tiles, m_tiles2, m_meta, m_xh, m_xl, m_gu, m_ah, m_al, m_ye;
    int mm_min = 0, mm_terms = 2;   // N >= mm_min: dense S_K matrices on the neural-accelerator matmul (0 = never)
    mtl::Buffer xh, xl, mpart, trace, mtp_arena;
    std::map<const void*, std::vector<size_t>> lbeg;   // build(): per tape, the index of the first dispatch of every layer (the profile of single layers)
    bool mla_mma = true;   // prefill attention on simdgroup matrices
    bool kda_mma = true;   // chunk-parallel KDA walk on simdgroup matrices
    bool mla_mmah = true;  // decode / verify attention on simdgroup matrices (8 heads per product)
    int mla_kch = 256;     // keys per split of that kernel
    bool mla_ht4 = false;  // prefill attention with 4 heads per threadgroup (measured 2.5 times slower than one head: off)
    bool mtp_grouped = true;   // the MTP layer's experts grouped on the matrix unit in the prefill chunks
    bool mla_dmpp = false;  // decode attention above mla_thr on the matrix unit with all 32 heads per block (mla_attn_mpps): measured +2.6 %% at 16K (noisy), equal at 32K: off
    int mla_kcm = 256;     // keys per split of that kernel (a multiple of 128)
    int mla_thr = 8192;    // contexts (position of the first row) from which the matrix-unit decode attention is used
    float route_tol = 2e-5f;   // batches: tokens with a router near tie below this get exact logits
    bool f32_mm = true;    // that GEMV on fp32 simdgroup matrices
    bool fast_f32 = true;  // N > 16: plain fp32 GEMV for the router / beta / gate matrices
    int logits_rows = 0;   // rows of the logits buffer (0: Nmax + 128)
    int mm_tm128 = 1 << 30;   // N >= this: 128-token tiles in the dense matrix-unit GEMM (measured 15 %% slower than 64-token tiles: off)
    bool no_mm_now = false, mm_shared = true;   // mm_shared false: the shared experts keep the plain GEMV in the matrix-unit modes (bisecting)
    int trace_pos = -1, trace_row = -1;   // --trace-pos T: for token T the router input, logits and routing of every MoE layer (trace_words() per layer)
    static constexpr int trace_stride() { return 2560 + 512 + 16; }
    int mla_kc = 256;   // keys per split of the decode attention (0: the single-pass kernel)
    std::map<std::string, mtl::Pipeline> pipes;
    // work buffers
    mtl::Buffer ids, pos, rope, dlt, x, h, cur, fa, proj, qn, kn, vc, ko, beta, q, q_lat, q_lat_n, ckv, qabs, ctx, av, gate, g, u, a, rlog, ridx, rw, gu, actp, ye, logits, kscr, layer_out;
    // Bailing Loop Adapter scratch buffers (allocated only when c.is_looped())
    mtl::Buffer h_prelude, loop_states[2], loop_keys, loop_msg_a, loop_msg_m, loop_cat, loop_z, loop_gain, loop_forget, loop_gated;
    std::vector<mtl::Buffer> cache;     // per state slot (MLA only)
    std::vector<mtl::Buffer> cacheh;    // the same rows as halves: hi rows then lo rows, row stride 576 (the matrix-unit prefill attention)
    mtl::Buffer qhb, qlb;               // query halves of a chunk
    bool mla_mpp = true;                // prefill attention on the matrix unit (hi / lo halves)
    bool mla_exp = true;                // expanded-form MLA prefill attention (per-head keys / values projected once per chunk) while pos0 + N <= exp_cap
    int exp_cap_opt = 32768;            // keys the expanded workspace holds (the workspace is 4 planes of [H][cap][128] halves)
    int exp_cap = 0;                    // the effective cap (0: the expanded form is off)
    mtl::Buffer ex_kh, ex_kl, ex_vh, ex_vl, qeh, qel;
    std::map<size_t, std::pair<mtl::Buffer, mtl::Buffer>> exp_w;   // fp16 x 256 copies of wk_b / wv_b, by the arena offset of wk_b
    size_t cache_rows() const { return size_t((max_ctx + 64 + 7) / 8 * 8); }
    std::vector<size_t> s_off, h_off;   // per layer state offsets
    Ref posr{nullptr, 0};               // MLA position buffer override (the MTP layer uses its own); null: `pos`
    bool allow_grouped = true;          // false while the MTP layer is built (its experts are S2: no matrix-unit decoder)
    std::shared_ptr<struct MtpRt> mtp;  // the speculative path (ling32_metal_mtp.hpp)
    bool snap_active = false;           // build(): the KDA layers of N > 1 batches keep per-token snapshots (the speculative verify)
    int snap_slots = 0, ext_len = 0, n_kda = 0;
    mtl::Buffer snapS, snapH, dummy;
    mtl::Buffer S_pool, hist_pool, S_ck, hist_ck;
    size_t S_sz = 0, hist_sz = 0;
    int pos_ = 0, ckpt_pos_ = 0;
    // pictures (forward_mm): the rope table of a call with M-RoPE positions / a rope delta (rows pos_ .. pos_ + N - 1, same layout as `rope`), the picture rows and their flags.  mm_mode (set for the
    // duration of one call, part of the tape key): bit 0 = the MLA layers read mm_rope, bit 1 = the picture rows replace the embeddings.  0 = the plain engine, nothing here is touched.
    mtl::Buffer mm_rope, mm_emb, mm_flag;
    int mm_mode = 0, rope_delta_ = 0;
    bool capture_layers = false, capture_all = false;
    mtl::Buffer cap;
    std::map<std::pair<int, int>, std::vector<mtl::Dispatch>> tapes;
    double last_gpu_s = 0;

    Engine(mtl::Context& cx_, Model& m_) : cx(cx_), m(m_), c(m_.c) {}

    const mtl::Pipeline& P(const std::string& name) {
        auto it = pipes.find(name);
        if (it == pipes.end()) it = pipes.emplace(name, cx.pipeline(lib, name)).first;
        return it->second;
    }
    static std::string prelude_for(const Cfg& c) {
        std::string s;
        s += fmt("#define L32_D %d\n#define L32_H %d\n#define L32_HD %d\n#define L32_C %d\n#define L32_KVL %d\n#define L32_NOPE %d\n#define L32_ROPE %d\n#define L32_VH %d\n", c.D, c.H, c.hd,
                 c.H * c.hd, c.kv_lora, c.nope, c.rope, c.vhead);
        s += fmt("#define L32_E %d\n#define L32_TOPK %d\n#define L32_I %d\n#define L32_NGROUP %d\n#define L32_TOPKG %d\n", c.n_exp, c.top_k, c.I_moe, c.n_group, c.topk_group);
        s += fmt("#define L32_EPS %.9ef\n#define L32_KDA_LB %.9ef\n#define L32_SCALE %.9ef\n", c.eps, c.kda_lower_bound, c.routed_scale);
        if (const char* tm = std::getenv("L32_COMB_PROBE")) s += fmt("#define COMB_PROBE %d\n", std::atoi(tm));   // timing probe of moe_combine_norm / add_rmsnorm (wrong results)
        if (const char* tm = std::getenv("L32_ROUTE_PROBE")) s += fmt("#define ROUTE_PROBE %d\n", std::atoi(tm));   // timing probe of the router kernel (wrong results)
        if (const char* tm = std::getenv("L32_MPP_TS")) s += fmt("#define MLA_MPP_TS %d\n", std::atoi(tm));   // experiments: fp16 products of the prefill attention (scores / values)
        if (const char* tm = std::getenv("L32_MPP_TP")) s += fmt("#define MLA_MPP_TP %d\n", std::atoi(tm));
        if (const char* kb = std::getenv("L32_MPP_KB")) s += fmt("#define MLA_MPP_KB %d\n", std::atoi(kb));   // keys per block of the matrix-unit prefill attention (experiments)
        return s;
    }
    bool init(const std::string& kdir, int max_ctx_, int nmax, std::string& err) {
        D = c.D;
        C = c.kda_channels();
        Nmax = nmax;
        max_ctx = max_ctx_;
        cx.kernel_dir = kdir;
        cx.ggml_common_path.clear();
        lib = cx.compile({"ling32_core.metal", "ling32_decode.metal", "ling32_attn.metal", "ling32_mtp.metal", "ling32_mpp.metal"}, prelude_for(c));
        const size_t N = Nmax + 128;   // rows padded: the matmul tiles read and write whole 64-row tiles
        ids = cx.alloc(N * 4); dlt = cx.alloc(N * D * 4);
        { const size_t Kmax = std::max<size_t>({size_t(D), size_t(C), size_t(c.I_dense), size_t(c.I_shared), size_t(c.H) * c.vhead, size_t(c.q_lora)}); xh = cx.alloc(N * Kmax * 2); xl = cx.alloc(N * Kmax * 2); }
        pos = cx.alloc(16);
        x = cx.alloc(N * D * 4); h = cx.alloc(N * D * 4); cur = cx.alloc(N * D * 4); fa = cx.alloc(N * D * 4);
        proj = cx.alloc(N * 5 * C * 4); qn = cx.alloc(N * C * 4); kn = cx.alloc(N * C * 4); vc = cx.alloc(N * C * 4); ko = cx.alloc(N * C * 4);
        beta = cx.alloc(N * c.H * 4);
        q = cx.alloc(N * c.mla_q_dim() * 4); ckv = cx.alloc(N * c.mla_latent_vals() * 4);
        if (c.q_lora > 0) { q_lat = cx.alloc(N * c.q_lora * 4); q_lat_n = cx.alloc(N * c.q_lora * 4); }
        if (c.is_looped()) {
            const int core_len = c.loop_core_len();
            if (core_len > 64) { err = "loop core length exceeds Metal kernel limit (64)"; return false; }
            h_prelude = cx.alloc(N * D * 4);
            loop_states[0] = cx.alloc(size_t(core_len) * N * D * 4);
            if (c.loop_passes > 2) loop_states[1] = cx.alloc(size_t(core_len) * N * D * 4);
            loop_keys = cx.alloc(size_t(core_len) * N * D * 4);
            loop_msg_a = cx.alloc(N * D * 4);
            loop_msg_m = cx.alloc(N * D * 4);
            loop_cat = cx.alloc(N * 2 * D * 4);
            loop_z = cx.alloc(N * c.loop_gate_rank * 4);
            loop_gain = cx.alloc(N * D * 4);
            loop_forget = cx.alloc(N * D * 4);
            loop_gated = cx.alloc(N * D * 4);
        }
        qabs = cx.alloc(N * c.H * c.kv_lora * 4); ctx = cx.alloc(N * c.H * c.kv_lora * 4); av = cx.alloc(N * c.H * c.vhead * 4); gate = cx.alloc(N * c.H * 4);
        const int Ig = std::max(c.I_dense, c.I_shared);
        g = cx.alloc(N * Ig * 4); u = cx.alloc(N * Ig * 4); a = cx.alloc(N * Ig * 4);
        rlog = cx.alloc(N * c.n_exp * 4); ridx = cx.alloc(N * c.top_k * 4); rw = cx.alloc(N * c.top_k * 4);
        gu = cx.alloc(N * c.top_k * 2 * c.I_moe * 4); actp = cx.alloc(N * c.top_k * c.I_moe * 4); ye = cx.alloc(N * c.top_k * D * 4);
        logits = cx.alloc(size_t(logits_rows > 0 ? logits_rows : int(N)) * size_t(c.V) * 4);   // golden runs need a row per chunk token, serving a few
        {
            const size_t Pm = N * c.top_k, rowsm = Pm + size_t(c.n_exp) * 32;
            m_pos = cx.alloc(Pm * 4);
            if (moe_mm_min > 0) {
                m_srt = cx.alloc(rowsm * 4); m_rowexp = cx.alloc(rowsm * 4); m_tiles = cx.alloc((Pm / 16 + c.n_exp + 8) * 8); m_tiles2 = cx.alloc((Pm / 16 + c.n_exp + 8) * 8); m_meta = cx.alloc(256);
                m_xh = cx.alloc(rowsm * D * 2); m_xl = cx.alloc(rowsm * D * 2); m_gu = cx.alloc(rowsm * 2 * c.I_moe * 4);
                m_ah = cx.alloc(rowsm * c.I_moe * 2); m_al = cx.alloc(rowsm * c.I_moe * 2); m_ye = cx.alloc(rowsm * D * 4);
            }
        }
        const size_t kscr_per = 3 * 8 * c.hd + 2 * 8 * 8 + 8 + c.hd;
        kscr = cx.alloc(((N + 7) / 8) * c.H * kscr_per * 4);
        const int ns = c.n_slots();
        layer_out = cx.alloc(size_t(ns) * D * 4);
        if (mla_kc > 0) mpart = cx.alloc(size_t(16) * c.H * ((max_ctx + std::min({mla_kc, mla_kch, mla_kcm}) - 1) / std::min({mla_kc, mla_kch, mla_kcm})) * (c.kv_lora + 2) * 4);
        // RoPE table [pos][rope/2] (cos, sin), angles in double like the CUDA kernel's
        rope = cx.alloc(size_t(max_ctx) * (c.rope / 2) * 8);
        {
            float* r = rope.as<float>();
            const double TWO_PI = 6.283185307179586;
            for (int p = 0; p < max_ctx; ++p)
                for (int j = 0; j < c.rope / 2; ++j) {
                    const double inv = std::pow(c.rope_theta, -2.0 * j / double(c.rope));
                    const double ang = std::fmod(double(p) * inv, TWO_PI);
                    r[(size_t(p) * (c.rope / 2) + j) * 2] = float(std::cos(ang));
                    r[(size_t(p) * (c.rope / 2) + j) * 2 + 1] = float(std::sin(ang));
                }
        }
        S_sz = size_t(c.H) * c.hd * c.hd;
        hist_sz = size_t(3) * C * 3;
        const int nk = c.n_kda_slots();
        n_kda = nk;
        S_pool = cx.alloc(S_sz * nk * 4); hist_pool = cx.alloc(hist_sz * nk * 4);
        S_ck = cx.alloc(S_sz * nk * 4); hist_ck = cx.alloc(hist_sz * nk * 4);
        s_off.assign(ns, 0); h_off.assign(ns, 0);
        cache.assign(ns, mtl::Buffer{});
        cacheh.assign(ns, mtl::Buffer{});
        exp_cap = 0;
        if (mla_exp && mla_mpp && c.H == 32 && c.nope == 128 && c.vhead == 128 && c.rope == 64 && c.kv_lora == 512) {
            exp_cap = std::min(exp_cap_opt, int(cache_rows()) - 64) / 64 * 64;   // the projection reads cache rows up to cap + 63
            if (exp_cap >= 128) {
                const size_t pl = size_t(c.H) * size_t(exp_cap) * 128 * 2, NR = (size_t(N) + 63) / 64 * 64;
                ex_kh = cx.alloc(pl); ex_kl = cx.alloc(pl); ex_vh = cx.alloc(pl); ex_vl = cx.alloc(pl);
                qeh = cx.alloc(size_t(c.H) * NR * (c.nope + c.rope) * 2); qel = cx.alloc(size_t(c.H) * NR * (c.nope + c.rope) * 2);
            } else exp_cap = 0;
        }
        if (mla_mpp) { qhb = cx.alloc(size_t(N) * c.H * c.mla_latent_vals() * 2); qlb = cx.alloc(size_t(N) * c.H * c.mla_latent_vals() * 2); }
        int k = 0;
        for (int s = 0; s < ns; ++s) {
            if (c.slot_is_mla(s)) { cache[s] = cx.alloc(cache_rows() * c.mla_latent_vals() * 4); cacheh[s] = cx.alloc(cache_rows() * c.mla_latent_vals() * 4); }   // halves: 2 x rows x W x 2 bytes
            else { s_off[s] = size_t(k) * S_sz * 4; h_off[s] = size_t(k) * hist_sz * 4; ++k; }
        }
        (void)err;
        return true;
    }
    // create every pipeline up front (the first request would otherwise wait ~9 s for the matrix-unit kernels to compile)
    void warm(bool with_mtp) {
        std::vector<std::string> names = {"gemv_f32", "rmsnorm", "embed_s8k", "fwht128_rows", "swiglu_k", "kda_step_fused", "kda_prep", "kda_hist", "kda_chunk_pre", "kda_chunk_seq", "mla_prep_cache", "mla_prep_q",
                                          "mla_qabs", "mla_attn_mma", "mla_attn_part2", "mla_attn_part4", "mla_attn_combine", "mla_out2", "alflb_route2", "moe_gu", "moe_act", "moe_dn", "moe_combine_norm", "add_rmsnorm", "copy_u32",
                                          "x_to_half", "moe_plan", "moe_gather", "moe_act_rows", "gemv_f32_nt", "gemv_f32_mm", "mla_q_halves", "mla_attn_mpp", "mla_attn_mpps", "mla_q_halves_e", "mla_proj_kv", "mla_attn_exp", "bf16_to_f16s", "alflb_route2x", "mla_attn_mmah", "mla_attn_mma4", "kda_chunk_seq", "kda_chunk_seq_mma", "embed_override"};
        for (int code : {4, 5, 6, 8}) {
            for (int nt : {1, 4, 16}) names.push_back(fmt("gemv_sk_%d_%d", code, nt));
            names.push_back(fmt("mm_dense_%d_2", code));
            names.push_back(fmt("mm_dense_%d_2_128", code));
        }
        for (int tm : {16, 32}) { names.push_back(fmt("moe_mm_gu_%d_2", tm)); names.push_back(fmt("moe_mm_dn_%d_2", tm)); }
        names.push_back("moe_mm_gu_big_2"); names.push_back("moe_mm_dn_big_2");
        if (c.is_looped()) for (const char* n : {"vec_add", "loop_rms_stack", "loop_depth_read", "loop_gate_prep", "loop_gate_apply"}) names.push_back(n);
        if (with_mtp) for (const char* n : {"gemv_sk_2_1", "gemv_sk_3_1", "mtp_cat", "argmax_rows", "topc_stage1", "topc_pick", "kda_rollback_s", "kda_rollback_h"}) names.push_back(n);
        const double t0 = now_s();
        for (auto& n : names) P(n);
        std::fprintf(stderr, "ling32-metal: %zu pipelines ready in %.1f s\n", names.size(), now_s() - t0);
    }
    void reset() {
        std::memset(S_pool.ptr, 0, S_pool.bytes);
        std::memset(hist_pool.ptr, 0, hist_pool.bytes);
        pos_ = 0;
        rope_delta_ = 0;
    }
    void checkpoint() {
        std::memcpy(S_ck.ptr, S_pool.ptr, S_pool.bytes);
        std::memcpy(hist_ck.ptr, hist_pool.ptr, hist_pool.bytes);
        ckpt_pos_ = pos_;
    }
    void restore() {
        std::memcpy(S_pool.ptr, S_ck.ptr, S_pool.bytes);
        std::memcpy(hist_pool.ptr, hist_ck.ptr, hist_pool.bytes);
        pos_ = ckpt_pos_;
    }

    // ---- the tape
    struct Tape {
        std::vector<mtl::Dispatch>& v;
        Engine& E;
        bool nb_next = false;   // the next dispatch needs no barrier before it (independent of everything since the last barrier)
        void add(const std::string& kernel, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tgx) {
            static const std::string skip = std::getenv("L32_SKIP_DISP") ? std::getenv("L32_SKIP_DISP") : "";   // TIMING EXPERIMENT ONLY (results are wrong): ",name1,name2," drops these dispatches from the tape
            if (!skip.empty() && skip.find("," + kernel + ",") != std::string::npos) { nb_next = false; return; }
            static const int cnw = std::getenv("L32_CNW") ? std::atoi(std::getenv("L32_CNW")) : 1;   // the combine / add + norm kernels of decode and verify rows (up to 4 rows) run with 1024 threads per row instead of 256 (bit-identical result, shorter load chain: 1-row step -5.1 %); env L32_CNW=0 turns it off (1 both, 2 add only, 3 combine only)
            std::string kname = kernel;
            if (cnw && gx <= 4 && ((kernel == "add_rmsnorm" && cnw != 3) || (kernel == "moe_combine_norm" && cnw != 2))) { kname += "_w"; tgx = 1024; }
            mtl::Dispatch d;
            d.p = &E.P(kname);
            d.args = std::move(args);
            d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
            d.tg[0] = tgx;
            d.barrier = !nb_next; nb_next = false;
            v.push_back(std::move(d));
        }
        // the grid (3 x uint32 threadgroup counts) comes from a GPU buffer
        void add_ind(const std::string& kernel, std::vector<mtl::Arg> args, Ref grid, uint32_t tgx) {
            add(kernel, std::move(args), 1, 1, 1, tgx);
            v.back().indirect = grid.b;
            v.back().ind_off = grid.off;
        }
    };
    static mtl::Arg B(const Ref& r) { return mtl::Arg::B(*r.b, r.off); }
    static mtl::Arg I(int v) { return mtl::Arg::V<int>(v); }
    static mtl::Arg Fl(float v) { return mtl::Arg::V<float>(v); }
    // arena offsets: bit 62 set = the MTP sidecar's arena
    static constexpr size_t kMtpBit = size_t(1) << 62;
    Ref ar(size_t off) { return (off & kMtpBit) ? Ref{&mtp_arena, off & (kMtpBit - 1)} : Ref{&m.arena, off}; }
    Ref R(const mtl::Buffer& b, size_t off = 0) { return {&b, off}; }

    // concurrency: with the matrix-unit paths on (they share the half-precision activation buffers) every dispatch keeps its barrier
    bool conc(int N) const { return !(mm_min > 0 && N >= mm_min) && !(moe_mm_min > 0 && N >= moe_mm_min); }
    void NB(Tape& t, int N) { if (conc(N)) t.nb_next = true; }
    void gemv(Tape& t, const Mat& W, Ref in, int N, Ref out, int out_stride, bool acc) {
        if (!no_mm_now && mm_min > 0 && N >= mm_min && !acc && W.rows % 64 == 0 && W.cols % 64 == 0 && out_stride == W.rows && (W.code == 4 || W.code == 5 || W.code == 6 || W.code == 8)) {
            t.add("x_to_half", {B(in), B(R(xh)), B(R(xl)), I(N * W.cols)}, (N * W.cols + 255) / 256, 1, 1, 256);
            const int tm = N >= mm_tm128 ? 128 : 64;
            t.add(fmt("mm_dense_%d_%d%s", W.code, mm_terms, tm == 128 ? "_128" : ""), {B(ar(W.off)), B(R(xh)), B(R(xl)), B(out), I(W.rows), I(W.cols), I(N)}, W.rows / 64, (N + tm - 1) / tm, 1, 128);
            return;
        }
        const int NT = N <= 1 ? 1 : N <= 4 ? 4 : 16;
        t.add(fmt("gemv_sk_%d_%d", W.code, NT), {B(ar(W.off)), B(in), B(out), I(W.rows), I(W.cols), I(N), I(out_stride), I(acc ? 1 : 0)}, (W.rows + 3) / 4, (N + NT - 1) / NT, 1, 128);
    }
    void gemv_f32(Tape& t, size_t W, int rows, int K, Ref in, int N, Ref out) {
        if (N > 16 && fast_f32 && f32_mm && rows % 32 == 0 && K % 8 == 0) { t.add("gemv_f32_mm", {B(ar(W)), B(in), B(out), I(rows), I(K), I(N)}, rows / 32, (N + 31) / 32, 1, 128); return; }
        if (N > 16 && fast_f32) { t.add("gemv_f32_nt", {B(ar(W)), B(in), B(out), I(rows), I(K), I(N)}, (rows + 3) / 4, (N + 15) / 16, 1, 128); return; }   // batches: the plain kernel (decode keeps the error-free one)
        t.add("gemv_f32", {B(ar(W)), B(in), B(out), I(rows), I(K), I(N)}, (rows + 3) / 4, N, 1, 128);
    }
    void rmsnorm_w(Tape& t, Ref in, size_t gamma, Ref out, int N, int width) {
        t.add("rmsnorm", {B(in), B(ar(gamma)), B(out), I(width), I(gamma ? 1 : 0)}, N, 1, 1, 256);
    }
    void rmsnorm(Tape& t, Ref in, size_t gamma, Ref out, int N) {
        rmsnorm_w(t, in, gamma, out, N, D);
    }
    void swiglu(Tape& t, Ref gg, Ref uu, Ref out, int N, int Iw, float lim) {
        t.add("swiglu_k", {B(gg), B(uu), B(out), I(Iw), Fl(lim)}, (Iw + 255) / 256, N, 1, 256);
    }

    void kda_layer(Tape& t, int phys, int slot, int N) {
        const KdaW& K = m.L[phys].kda;
        const int H = c.H;
        gemv(t, K.qkvfg, R(h), N, R(proj), 5 * C, false);
        NB(t, N);
        gemv_f32(t, K.b_proj, H, D, R(h), N, R(beta));
        const Ref S = R(S_pool, s_off[slot]), hist = R(hist_pool, h_off[slot]);
        if (N <= 16) {
            const bool sn = snap_active && N > 1;   // speculative verify: per-token snapshots of S and the raw conv inputs for the rollback
            const Ref snr = sn ? R(snapS, s_off[slot] * size_t(snap_slots)) : R(dummy), exr = sn ? R(snapH, h_off[slot] / (hist_sz * 4) * size_t(3) * C * size_t(ext_len) * 4) : R(dummy);
            t.add("kda_step_fused", {B(S), B(R(proj)), B(ar(K.qconv)), B(ar(K.kconv)), B(ar(K.vconv)), B(hist), B(R(beta)), B(ar(K.A_log)), B(ar(K.dt_bias)), B(ar(K.o_norm)), B(R(ko)), I(N), I(5 * C), B(snr), B(exr), I(sn ? ext_len : 0)}, H, 1, 1, c.hd);
        } else {
            t.add("kda_prep", {B(R(proj)), B(ar(K.qconv)), B(ar(K.kconv)), B(ar(K.vconv)), B(hist), B(R(qn)), B(R(kn)), B(R(vc)), I(5 * C)}, N, H, 1, c.hd);
            const int nch = (N + 7) / 8;
            t.add("kda_chunk_pre", {B(R(qn)), B(R(kn)), B(R(proj, size_t(3) * C * 4)), B(R(beta)), B(ar(K.A_log)), B(ar(K.dt_bias)), B(R(kscr)), I(N), I(5 * C)}, H, nch, 1, c.hd);
            if (kda_mma && c.hd == 128) t.add("kda_chunk_seq_mma", {B(S), B(R(vc)), B(R(proj, size_t(4) * C * 4)), B(ar(K.o_norm)), B(R(ko)), B(R(kscr)), I(N), I(5 * C)}, H, 1, 1, 256);
            else t.add("kda_chunk_seq", {B(S), B(R(vc)), B(R(proj, size_t(4) * C * 4)), B(ar(K.o_norm)), B(R(ko)), B(R(kscr)), I(N), I(5 * C)}, H, 1, 1, c.hd);
            t.add("kda_hist", {B(R(proj)), B(hist), I(5 * C), I(N)}, (C + 127) / 128, 3, 1, 128);   // 128 threads per group: thread_position_in_grid = group * 128 + tid
        }
        gemv(t, K.o, R(ko), N, R(dlt), D, false);
    }
    void kda_layer(Tape& t, int il, int N) { kda_layer(t, il, il, N); }
    // the bf16 projection weights of one MLA layer as fp16 x 256 (exact), once
    void convert_mla_exp(const MlaW& M) {
        if (exp_cap <= 0 || exp_w.count(M.wk_b)) return;
        const size_t n = size_t(c.H) * 128 * c.kv_lora;
        auto& pr = exp_w[M.wk_b];
        pr.first = cx.alloc(n * 2); pr.second = cx.alloc(n * 2);
        std::vector<mtl::Dispatch> ds;
        Tape t{ds, *this};
        t.add("bf16_to_f16s", {B(ar(M.wk_b)), B(R(pr.first)), I(int(n))}, uint32_t((n + 255) / 256), 1, 1, 256);
        t.add("bf16_to_f16s", {B(ar(M.wv_b)), B(R(pr.second)), I(int(n))}, uint32_t((n + 255) / 256), 1, 1, 256);
        cx.run_graph(ds);
    }
    void mla_block(Tape& t, const MlaW& M, const mtl::Buffer& cacheb, const mtl::Buffer& cachehb, int N) {
        const int H = c.H, W = c.mla_latent_vals();
        const bool use_exp = exp_cap > 0 && N >= 32 && N > 16;
        if (use_exp) convert_mla_exp(M);
        const int absmin = use_exp ? exp_cap : -1;   // the absorbed kernels exit when pos0 + N <= absmin (the expanded ones handle that regime)
        const Ref posref = posr.b ? posr : R(pos);
        if (c.q_lora > 0) {
            gemv(t, M.q_a, R(h), N, R(q_lat), c.q_lora, false);
            rmsnorm_w(t, R(q_lat), M.q_a_ln, R(q_lat_n), N, c.q_lora);
            gemv(t, M.q_b, R(q_lat_n), N, R(q), c.mla_q_dim(), false);
        } else {
            gemv(t, M.q, R(h), N, R(q), c.mla_q_dim(), false);
        }
        NB(t, N);
        gemv(t, M.kva, R(h), N, R(ckv), W, false);
        NB(t, N);
        gemv_f32(t, M.g_proj, H, D, R(h), N, R(gate));
        const mtl::Buffer& rope_tab = (mm_mode & 1) ? mm_rope : rope;   // pictures: the table of this call (M-RoPE positions / rope delta), same layout and kernels
        t.add("mla_prep_cache", {B(R(ckv)), B(ar(M.kva_ln)), B(R(cacheb)), B(R(rope_tab)), B(posr.b ? posr : R(pos)), I(W), B(R(cachehb, 0)), B(R(cachehb, cache_rows() * W * 2))}, N, 1, 1, 256);
        NB(t, N);
        t.add("mla_prep_q", {B(R(q)), B(R(rope_tab)), B(posr.b ? posr : R(pos))}, N, H, 1, 32);
        NB(t, N);
        static const bool qabs_d = !std::getenv("L32_QABS_D") || std::atoi(std::getenv("L32_QABS_D")) != 0;   // decode / verify rows: one simdgroup per tile, 8-byte weight loads (bit-identical); L32_QABS_D=0: the plain kernel
        if (qabs_d && N <= 4) t.add("mla_qabs_d", {B(R(q)), B(ar(M.wk_b)), B(R(qabs)), B(posref), I(absmin), I(N)}, N * H, c.kv_lora / 128, 1, 32);
        else t.add("mla_qabs", {B(R(q)), B(ar(M.wk_b)), B(R(qabs)), B(posref), I(absmin), I(N)}, N * H, c.kv_lora / 128, 1, 128);
        if (N <= 16 && mla_kc > 0) {   // decode / verify: split-K over the keys (32 heads alone would leave the GPU idle)
            const float asc = 1.0f / std::sqrt(float(c.nope + c.rope));
            const bool use_mmah = mla_mmah && H % 8 == 0 && H % 4 == 0 && max_ctx > mla_thr;   // long contexts only: the latency of one split block (about 160 us) loses to part4 below about 8K
            const int INF = 0x7fffffff;
            const int S = (max_ctx + mla_kc - 1) / mla_kc;
            const int hi4 = use_mmah ? mla_thr : INF;
            if (H % 4 == 0) t.add("mla_attn_part4", {B(R(qabs)), B(R(q)), B(R(cacheb)), B(posr.b ? posr : R(pos)), B(R(mpart)), Fl(asc), I(S), I(mla_kc), I(0), I(hi4)}, N, H / 4, S, 256);
            else t.add("mla_attn_part2", {B(R(qabs)), B(R(q)), B(R(cacheb)), B(posr.b ? posr : R(pos)), B(R(mpart)), Fl(asc), I(S), I(mla_kc)}, N, H, S, 256);
            t.add("mla_attn_combine", {B(R(mpart)), B(R(ctx)), I(S), B(posr.b ? posr : R(pos)), I(0), I(hi4), I(mla_kc)}, N * H, 1, 1, 256);
            if (use_mmah && mla_dmpp && mla_mpp && H == 32 && qhb.handle) {   // pos0 >= mla_thr: split-K on the matrix unit, one block per token and split with ALL 32 heads: every cache row is read once
                const int S3 = (max_ctx + mla_kcm - 1) / mla_kcm;
                t.add("mla_q_halves", {B(R(qabs)), B(R(q)), B(R(qhb)), B(R(qlb)), B(posref), I(-1), I(N)}, N * H, 1, 1, 64);
                t.add("mla_attn_mpps", {B(R(qhb)), B(R(qlb)), B(R(cachehb, 0)), B(R(cachehb, cache_rows() * W * 2)), B(posr.b ? posr : R(pos)), B(R(mpart)), Fl(asc), I(S3), I(mla_kcm), I(mla_thr)}, N, S3, 1, 256);
                t.add("mla_attn_combine", {B(R(mpart)), B(R(ctx)), I(S3), B(posr.b ? posr : R(pos)), I(mla_thr), I(INF), I(mla_kcm)}, N * H, 1, 1, 256);
            } else if (use_mmah) {   // pos0 >= mla_thr: 8 heads per matrix product, a cache tile is read for 8 heads
                const int S2 = (max_ctx + mla_kch - 1) / mla_kch;
                t.add("mla_attn_mmah", {B(R(qabs)), B(R(q)), B(R(cacheb)), B(posr.b ? posr : R(pos)), B(R(mpart)), Fl(asc), I(S2), I(mla_kch), I(mla_thr), I(INF)}, N, H / 8, S2, 128);
                t.add("mla_attn_combine", {B(R(mpart)), B(R(ctx)), I(S2), B(posr.b ? posr : R(pos)), I(mla_thr), I(INF), I(mla_kch)}, N * H, 1, 1, 256);
            }
        } else {
            if (use_exp) {   // expanded form (pos0 + N <= exp_cap): per-head keys / values from the latent cache, attention with 192-deep scores and a 128-wide value
                const auto& pr = exp_w.at(M.wk_b);
                const int NR = (N + 63) / 64 * 64;
                t.add("mla_q_halves_e", {B(R(q)), B(R(qeh)), B(R(qel)), I(NR), B(posref), I(exp_cap), I(N)}, N * H, 1, 1, 64);
                t.add("mla_proj_kv", {B(R(cachehb, 0)), B(R(cachehb, cache_rows() * W * 2)), B(R(pr.first)), B(R(pr.second)), B(R(ex_kh)), B(R(ex_kl)), B(R(ex_vh)), B(R(ex_vl)), B(posref), I(N), I(exp_cap)}, uint32_t(exp_cap / 64), H, 2, 128);
                t.add("mla_attn_exp", {B(R(qeh)), B(R(qel)), B(R(ex_kh)), B(R(ex_kl)), B(R(ex_vh)), B(R(ex_vl)), B(R(cachehb, 0)), B(R(cachehb, cache_rows() * W * 2)), B(posref), B(R(gate)), B(R(av)), Fl(1.0f / std::sqrt(float(c.nope + c.rope))), I(N), I(NR), I(exp_cap)}, uint32_t((N + 63) / 64), H, 1, 256);
            }
            if (mla_mpp && H == 32 && qhb.handle) {   // matrix unit: one threadgroup per token, 32 heads x 64 keys per product, halves hi / lo
                t.add("mla_q_halves", {B(R(qabs)), B(R(q)), B(R(qhb)), B(R(qlb)), B(posref), I(absmin), I(N)}, N * H, 1, 1, 64);
                t.add("mla_attn_mpp", {B(R(qhb)), B(R(qlb)), B(R(cachehb, 0)), B(R(cachehb, cache_rows() * W * 2)), B(posref), B(R(ctx)), Fl(1.0f / std::sqrt(float(c.nope + c.rope))), I(absmin), I(N)}, N, 1, 1, 256);
            } else if (mla_ht4 && H % 4 == 0) t.add("mla_attn_mma4", {B(R(qabs)), B(R(q)), B(R(cacheb)), B(posr.b ? posr : R(pos)), B(R(ctx)), Fl(1.0f / std::sqrt(float(c.nope + c.rope))), I(N)}, (N + 7) / 8, H / 4, 1, 256);
            else t.add("mla_attn_mma", {B(R(qabs)), B(R(q)), B(R(cacheb)), B(posr.b ? posr : R(pos)), B(R(ctx)), Fl(1.0f / std::sqrt(float(c.nope + c.rope))), I(N)}, (N + 7) / 8, H, 1, 128);
        }
        t.add("mla_out2", {B(R(ctx)), B(ar(M.wv_b)), B(R(gate)), B(R(av)), B(posref), I(absmin), I(N)}, N, H, 4, 128);
        gemv(t, M.dense, R(av), N, R(dlt), D, false);
    }
    void dense_ffn(Tape& t, int il, int N) {
        const LayerW& L = m.L[il];
        gemv(t, L.dg, R(cur), N, R(g), c.I_dense, false);
        NB(t, N);
        gemv(t, L.du, R(cur), N, R(u), c.I_dense, false);
        swiglu(t, R(g), R(u), R(a), N, c.I_dense, 0.0f);
        gemv(t, L.dd, R(a), N, R(dlt), D, false);
        // x += down, and the next layer's input norm (a dense layer is never the last one)
        t.add("add_rmsnorm", {B(R(x)), B(R(dlt)), B(ar(m.L[il + 1].in_ln)), B(R(h)), I(1)}, N, 1, 1, 256);
    }
    void dense_ffn_nofuse(Tape& t, int il, int N) {
        const LayerW& L = m.L[il];
        gemv(t, L.dg, R(cur), N, R(g), c.I_dense, false);
        NB(t, N);
        gemv(t, L.du, R(cur), N, R(u), c.I_dense, false);
        swiglu(t, R(g), R(u), R(a), N, c.I_dense, 0.0f);
        gemv(t, L.dd, R(a), N, R(dlt), D, false);
        t.add("vec_add", {B(R(x)), B(R(dlt)), I(N * D)}, uint32_t((size_t(N) * D + 255) / 256), 1, 1, 256);
    }
    void moe_block(Tape& t, const LayerW& L, int il, int N, const mtl::Buffer& sec4b, const mtl::Buffer& descb, int base, float limR, float limS, size_t next_ln, bool has_next) {
        gemv_f32(t, L.gate_w, c.n_exp, D, R(cur), N, R(rlog));
        if (trace_row >= 0) {   // debugging: router input and logits of one token
            const size_t base_w = size_t(il) * trace_stride();
            t.add("copy_u32", {B(R(cur, size_t(trace_row) * D * 4)), B(R(trace, base_w * 4)), I(D)}, (D + 255) / 256, 1, 1, 256);
            t.add("copy_u32", {B(R(rlog, size_t(trace_row) * c.n_exp * 4)), B(R(trace, (base_w + D) * 4)), I(c.n_exp)}, (c.n_exp + 255) / 256, 1, 1, 256);
        }
        NB(t, N);
        t.add("fwht128_rows", {B(R(cur)), B(R(fa)), I(N * D / 128)}, (N * D / 128 + 3) / 4, 1, 1, 128);
        // shared expert: dlt = down(swiglu(gate cur, up cur)), added to x by the combine
        NB(t, N);
        no_mm_now = !mm_shared;
        gemv(t, L.sg, R(cur), N, R(g), c.I_shared, false);
        NB(t, N);
        gemv(t, L.su, R(cur), N, R(u), c.I_shared, false);
        if (N > 16 && fast_f32 && route_tol > 0.0f) t.add("alflb_route2x", {B(R(rlog)), B(ar(L.gate_bias)), B(R(ridx)), B(R(rw)), B(ar(L.gate_w)), B(R(cur)), Fl(route_tol)}, N, 1, 1, 256);   // near ties: exact logits
        else {
            static const bool route_w = !std::getenv("L32_ROUTE_W") || std::atoi(std::getenv("L32_ROUTE_W")) != 0;   // decode / verify rows (<= 4): 1024 threads per token, same selection; L32_ROUTE_W=0: the plain kernel
            const bool route_w_ok = (c.topk_group * (c.n_exp / c.n_group)) == 256;
            if (route_w && route_w_ok && N <= 4) t.add("alflb_route2w", {B(R(rlog)), B(ar(L.gate_bias)), B(R(ridx)), B(R(rw))}, N, 1, 1, 1024);
            else t.add("alflb_route2", {B(R(rlog)), B(ar(L.gate_bias)), B(R(ridx)), B(R(rw))}, N, 1, 1, 256);
        }
        if (trace_row >= 0) {
            const size_t base_w = size_t(il) * trace_stride() + D + c.n_exp;
            t.add("copy_u32", {B(R(ridx, size_t(trace_row) * c.top_k * 4)), B(R(trace, base_w * 4)), I(c.top_k)}, 1, 1, 1, 32);
            t.add("copy_u32", {B(R(rw, size_t(trace_row) * c.top_k * 4)), B(R(trace, (base_w + c.top_k) * 4)), I(c.top_k)}, 1, 1, 1, 32);
        }
        NB(t, N);
        swiglu(t, R(g), R(u), R(a), N, c.I_shared, limS);
        gemv(t, L.sd, R(a), N, R(dlt), D, false);
        no_mm_now = false;
        // routed experts
        const int P = N * c.top_k;
        const bool last = !has_next;
        if (allow_grouped && moe_mm_min > 0 && N >= moe_mm_min) {   // the pairs grouped by expert, tiles of moe_tm rows on the matrix unit
            const std::string sfx = fmt("%d_%d", moe_tm, mm_terms >= 2 ? 2 : 1);
            t.add("moe_plan", {B(R(ridx)), I(P), I(moe_tm), B(R(m_srt)), B(R(m_pos)), B(R(m_rowexp)), B(R(m_tiles)), B(R(m_meta)), I(2 * c.I_moe / 64), I(D / 64), I(moe_g), B(R(m_tiles2)), I(moe_tb)}, 1, 1, 1, 512);
            t.add_ind("moe_gather", {B(R(fa)), B(R(m_srt)), B(R(m_xh)), B(R(m_xl))}, R(m_meta, 9 * 4), 256);
            const std::string sfxb = mm_terms >= 2 ? "2" : "1";
            if (moe_tb > 0) t.add_ind("moe_mm_gu_big_" + sfxb, {B(R(sec4b)), B(R(descb)), B(R(m_xh)), B(R(m_xl)), B(R(m_gu)), B(R(m_tiles2)), I(base)}, R(m_meta, 14 * 4), 128);
            t.add_ind("moe_mm_gu_" + sfx, {B(R(sec4b)), B(R(descb)), B(R(m_xh)), B(R(m_xl)), B(R(m_gu)), B(R(m_tiles)), I(base)}, R(m_meta, 3 * 4), 128);
            t.add_ind("moe_act_rows", {B(R(sec4b)), B(R(descb)), B(R(m_rowexp)), B(R(m_srt)), B(R(m_gu)), B(R(m_ah)), B(R(m_al)), I(base), Fl(limR)}, R(m_meta, 9 * 4), (c.I_moe / 128) * 32);
            if (moe_tb > 0) t.add_ind("moe_mm_dn_big_" + sfxb, {B(R(sec4b)), B(R(descb)), B(R(m_ah)), B(R(m_al)), B(R(m_ye)), B(R(m_tiles2)), I(base)}, R(m_meta, 17 * 4), 128);
            t.add_ind("moe_mm_dn_" + sfx, {B(R(sec4b)), B(R(descb)), B(R(m_ah)), B(R(m_al)), B(R(m_ye)), B(R(m_tiles)), I(base)}, R(m_meta, 6 * 4), 128);
            t.add("moe_combine_norm", {B(R(x)), B(R(m_ye)), B(R(rw)), B(R(dlt)), B(ar(next_ln)), B(R(h)), I(last ? 0 : 1), B(R(m_pos)), I(1)}, N, 1, 1, 256);
            return;
        }
        NB(t, N);
        t.add("moe_gu", {B(R(sec4b)), B(R(descb)), B(R(ridx)), B(R(fa)), B(R(gu)), I(base)}, (2 * c.I_moe + 3) / 4, P, 1, 128);
        t.add("moe_act",{B(R(sec4b)), B(R(descb)), B(R(ridx)), B(R(gu)), B(R(actp)), I(base), Fl(limR)}, P, 1, 1, (c.I_moe / 128) * 32);
        t.add("moe_dn", {B(R(sec4b)), B(R(descb)), B(R(ridx)), B(R(actp)), B(R(ye)), I(base)}, (D + 3) / 4, P, 1, 128);
        t.add("moe_combine_norm", {B(R(x)), B(R(ye)), B(R(rw)), B(R(dlt)), B(ar(next_ln)), B(R(h)), I(last ? 0 : 1), B(R(m_pos)), I(0)}, N, 1, 1, 256);
    }
    void moe_ffn(Tape& t, int il, int N) {
        const bool has_next = il + 1 < c.n_layers;
        moe_block(t, m.L[il], il, N, m.sec4, m.desc, (il - c.first_k_dense) * c.n_exp, c.routed_limit(il), c.shared_limit(il), has_next ? m.L[il + 1].in_ln : 0, has_next);
    }
    void moe_ffn_nofuse(Tape& t, int il, int N) {
        moe_block(t, m.L[il], il, N, m.sec4, m.desc, (il - c.first_k_dense) * c.n_exp, c.routed_limit(il), c.shared_limit(il), 0, false);
    }
    void loop_control(Tape& t, const LoopW& lw, int site, Ref msg, size_t ln_off, Ref norm_out, int N) {
        t.add("loop_gate_prep", {B(R(x)), B(msg), B(R(loop_cat))}, uint32_t(N), 2, 1, 256);
        gemv_f32(t, lw.ctrl_down[site], c.loop_gate_rank, 2 * D, R(loop_cat), N, R(loop_z));
        gemv_f32(t, lw.ctrl_gain[site], D, c.loop_gate_rank, R(loop_z), N, R(loop_gain));
        gemv_f32(t, lw.ctrl_forget[site], D, c.loop_gate_rank, R(loop_z), N, R(loop_forget));
        t.add("loop_gate_apply", {B(R(x)), B(msg), B(R(loop_gain)), B(R(loop_forget)), B(R(loop_gated)), I(N * D)}, uint32_t((size_t(N) * D + 255) / 256), 1, 1, 256);
        rmsnorm(t, R(loop_gated), ln_off, norm_out, N);
    }
    void build(std::vector<mtl::Dispatch>& v, int N, int n_logits) {
        Tape t{v, *this};
        build_body(t, v, N, n_logits);
    }
    void build_body(Tape& t, std::vector<mtl::Dispatch>& v, int N, int n_logits) {
        t.add("embed_s8k", {B(ar(m.embed.off)), B(R(ids)), B(R(x))}, N, 1, 1, 256);
        if (mm_mode & 2) t.add("embed_override", {B(R(mm_emb)), B(R(mm_flag)), B(R(x))}, N, 1, 1, 256);   // pictures: the rows with a flag take the picture embedding
        // capture_all (dump mode): cap = [embed N*D][x_out of every step N*D][route_idx of every step N*8][route_w N*8], all 4-byte words
        auto cap_copy = [&](Ref src, size_t word_off, int words) { t.add("copy_u32", {B(src), B(R(cap, word_off * 4)), I(words)}, (words + 255) / 256, 1, 1, 256); };
        const int NS = c.n_slots();
        const size_t ND = size_t(N) * D, cap_route = size_t(NS + 1) * ND;
        if (capture_all) cap_copy(R(x), 0, int(ND));
        if (!c.is_looped()) {
            for (int il = 0; il < c.n_layers; ++il) {
                { auto& lb = lbeg[&v]; lb.resize(size_t(il) + 1, 0); lb[il] = v.size(); }
                const LayerW& L = m.L[il];
                if (il == 0) t.add("add_rmsnorm", {B(R(x)), B(R(dlt)), B(ar(L.in_ln)), B(R(h)), I(0)}, N, 1, 1, 256);   // h = RMSNorm(embedding); later layers get h from the previous layer's last kernel
                if (L.is_mla) mla_block(t, L.mla, cache[il], cacheh[il], N); else kda_layer(t, il, N);
                t.add("add_rmsnorm", {B(R(x)), B(R(dlt)), B(ar(L.post_ln)), B(R(cur)), I(1)}, N, 1, 1, 256);   // x += attention output; cur = post-attention norm
                if (L.is_moe) moe_ffn(t, il, N); else dense_ffn(t, il, N);
                if (capture_all) {
                    cap_copy(R(x), size_t(il + 1) * ND, int(ND));
                    if (L.is_moe) {
                        cap_copy(R(ridx), cap_route + size_t(il) * N * 8, N * 8);
                        cap_copy(R(rw), cap_route + size_t(NS + il) * N * 8, N * 8);
                    }
                }
                if (capture_layers) t.add("copy_row_k", {B(R(x, size_t(N - 1) * D * 4)), B(R(layer_out, size_t(il) * D * 4)), I(D)}, (D + 255) / 256, 1, 1, 256);
            }
        } else {
            // Looped schedule (LingLoop): prelude [0..loop_start) -> loop_passes passes over [loop_start..loop_end) -> coda [loop_end..n_layers)
            const uint32_t gnd = uint32_t((ND + 255) / 256);
            int step = 0;
            auto record_step = [&](const LayerW& L) {
                if (capture_all) {
                    cap_copy(R(x), size_t(step + 1) * ND, int(ND));
                    if (L.is_moe) {
                        cap_copy(R(ridx), cap_route + size_t(step) * N * 8, N * 8);
                        cap_copy(R(rw), cap_route + size_t(NS + step) * N * 8, N * 8);
                    }
                }
                if (capture_layers) t.add("copy_row_k", {B(R(x, size_t(N - 1) * D * 4)), B(R(layer_out, size_t(step) * D * 4)), I(D)}, (D + 255) / 256, 1, 1, 256);
                ++step;
            };
            auto run_plain = [&](int il, int slot) {
                { auto& lb = lbeg[&v]; lb.resize(size_t(step) + 1, 0); lb[step] = v.size(); }
                const LayerW& L = m.L[il];
                rmsnorm(t, R(x), L.in_ln, R(h), N);
                if (L.is_mla) mla_block(t, L.mla, cache[slot], cacheh[slot], N); else kda_layer(t, il, slot, N);
                t.add("add_rmsnorm", {B(R(x)), B(R(dlt)), B(ar(L.post_ln)), B(R(cur)), I(1)}, N, 1, 1, 256);
                if (L.is_moe) moe_ffn_nofuse(t, il, N); else dense_ffn_nofuse(t, il, N);
                record_step(L);
            };
            // Prelude
            for (int il = 0; il < c.loop_start; ++il) run_plain(il, il);
            t.add("copy_u32", {B(R(x)), B(R(h_prelude)), I(int(ND))}, gnd, 1, 1, 256);
            // Core passes
            const int core_len = c.loop_core_len();
            int prev_buf = 0, cur_buf = 0;
            for (int p = 0; p < c.loop_passes; ++p) {
                if (p > 0) {
                    t.add("loop_rms_stack", {B(R(loop_states[prev_buf])), B(R(loop_keys))}, uint32_t(core_len * N), 1, 1, 256);
                    t.add("copy_u32", {B(R(h_prelude)), B(R(x)), I(int(ND))}, gnd, 1, 1, 256);
                }
                for (int ci = 0; ci < core_len; ++ci) {
                    const int il = c.loop_start + ci;
                    const int slot = (p == 0) ? il : (c.n_layers + (p - 1) * core_len + ci);
                    if (p == 0) {
                        run_plain(il, slot);
                    } else {
                        { auto& lb = lbeg[&v]; lb.resize(size_t(step) + 1, 0); lb[step] = v.size(); }
                        const LayerW& L = m.L[il];
                        const LoopW& lw = m.loop_w[ci];
                        t.add("loop_depth_read", {B(R(loop_states[prev_buf])), B(R(loop_keys)), B(ar(lw.msg_query)), B(R(loop_msg_a)), B(R(loop_msg_m)), I(core_len), I(N)}, uint32_t(N), 2, 1, 256);
                        loop_control(t, lw, 0, R(loop_msg_a), L.in_ln, R(h), N);
                        if (L.is_mla) mla_block(t, L.mla, cache[slot], cacheh[slot], N); else kda_layer(t, il, slot, N);
                        t.add("vec_add", {B(R(x)), B(R(dlt)), I(int(ND))}, gnd, 1, 1, 256);
                        loop_control(t, lw, 1, R(loop_msg_m), L.post_ln, R(cur), N);
                        if (L.is_moe) moe_ffn_nofuse(t, il, N); else dense_ffn_nofuse(t, il, N);
                        record_step(L);
                    }
                    if (p + 1 < c.loop_passes)
                        t.add("copy_u32", {B(R(x)), B(R(loop_states[cur_buf], size_t(ci) * ND * 4)), I(int(ND))}, gnd, 1, 1, 256);
                }
                if (p + 1 < c.loop_passes) { prev_buf = cur_buf; cur_buf ^= 1; }
            }
            // Coda
            for (int il = c.loop_end; il < c.n_layers; ++il) run_plain(il, il);
        }
        if (n_logits > 0) {
            rmsnorm(t, R(x, size_t(N - n_logits) * D * 4), m.final_norm, R(h), n_logits);
            gemv(t, m.head, R(h), n_logits, R(logits), c.V, false);
        }
    }
    // runs ids[0..N) at the next positions; logits of the last n_logits tokens are left in `logits` (rows of V floats)
    bool forward(const int* tok, int N, int n_logits, std::string& err) {
        if (rope_delta_ != 0) return forward_mm(tok, N, n_logits, l32m_vis::MmChunk{}, err);   // the text that follows a prompt with pictures: rotated at pos + delta
        return forward_impl(tok, N, n_logits, 0, err);
    }
    // Pictures: mm.embeds / mm.is_embed (rows of this call that take a picture embedding instead of the embedding of their id) and mm.mpos (the (T, H, W) rope positions of every token of the
    // call); without mpos the tokens rotate at pos + rope_delta_.  A call with neither and no rope delta is the plain forward.
    bool forward_mm(const int* tok, int N, int n_logits, const l32m_vis::MmChunk& mm, std::string& err) {
        if (N < 1 || N > Nmax) { err = "forward: bad N"; return false; }
        if (pos_ + N > max_ctx) { err = "context full"; return false; }
        int mode = 0;
        if (mm.embeds) {
            if (!mm.is_embed) { err = "forward_mm: embeds without is_embed"; return false; }
            if (!mm_emb.handle) { mm_emb = cx.alloc((size_t(Nmax) + 128) * D * 4); mm_flag = cx.alloc(size_t(Nmax) + 128); }
            std::memcpy(mm_emb.ptr, mm.embeds, size_t(N) * D * 4);
            std::memcpy(mm_flag.ptr, mm.is_embed, size_t(N));
            mode |= 2;
        }
        if (mm.mpos || rope_delta_ != 0) {
            if (!mm_rope.handle) mm_rope = cx.alloc(size_t(max_ctx) * (c.rope / 2) * 8);
            const int half = c.rope / 2;
            float* r = mm_rope.as<float>();
            const double TWO_PI = 6.283185307179586;
            std::vector<double> inv(half);
            for (int j = 0; j < half; ++j) inv[j] = std::pow(c.rope_theta, -2.0 * j / double(c.rope));   // the table of init() (angles in double, like the CUDA kernel's)
            for (int t = 0; t < N; ++t)
                for (int j = 0; j < half; ++j) {
                    const int p = mm.mpos ? mm.mpos[size_t(t) * 3 + strata::ling32::vision_mrope_axis(j)] : pos_ + t + rope_delta_;
                    const double ang = std::fmod(double(p) * inv[j], TWO_PI);
                    r[(size_t(pos_ + t) * half + j) * 2] = float(std::cos(ang));
                    r[(size_t(pos_ + t) * half + j) * 2 + 1] = float(std::sin(ang));
                }
            mode |= 1;
        }
        return forward_impl(tok, N, n_logits, mode, err);
    }
    void set_rope_delta(int d) { rope_delta_ = d; }
    bool forward_impl(const int* tok, int N, int n_logits, int mode, std::string& err) {
        if (N < 1 || N > Nmax) { err = "forward: bad N"; return false; }
        if (pos_ + N > max_ctx) { err = "context full"; return false; }
        std::memcpy(ids.ptr, tok, size_t(N) * 4);
        *pos.as<int>() = pos_;
        {
            const int want = (trace_pos >= pos_ && trace_pos < pos_ + N) ? trace_pos - pos_ : -1;
            if (want != trace_row) { trace_row = want; tapes.clear(); }
            if (trace_row >= 0 && !trace.handle) trace = cx.alloc(size_t(c.n_layers) * trace_stride() * 4);
        }
        auto key = std::make_pair(N, mode ? n_logits + (mode << 20) : n_logits);   // picture calls have tapes of their own; the plain key is unchanged
        auto it = tapes.find(key);
        if (it == tapes.end()) {
            if (tapes.size() > 12) tapes.clear();
            it = tapes.emplace(key, std::vector<mtl::Dispatch>{}).first;
            mm_mode = mode;
            build(it->second, N, n_logits);
            mm_mode = 0;
        }
        last_gpu_s = cx.run_graph(it->second);
        pos_ += N;
        return true;
    }
    const float* logits_row(int r) const { return logits.as<float>() + size_t(r) * c.V; }
    int position() const { return pos_; }
    int checkpoint_pos() const { return ckpt_pos_; }
};

// ============================================================================================ run modes
static void top_k_row(const float* row, int V, int K, int32_t* ids, float* vals, float* lse) {
    std::vector<int> idx(V);
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    const double mx = row[idx[0]];
    double s = 0;
    for (int i = 0; i < V; ++i) s += std::exp(double(row[i]) - mx);
    *lse = float(mx + std::log(s));
    for (int k = 0; k < K; ++k) { ids[k] = idx[k]; vals[k] = row[idx[k]]; }
}
static int argmax_row(const float* row, int V) {
    int b = 0;
    for (int i = 1; i < V; ++i) if (row[i] > row[b]) b = i;
    return b;
}

// the cost of every dispatch of layer `il` of a tape: GPU time of the first k dispatches for k = begin .. end, differenced (the dispatches run in sequence, one barrier each)
static void profile_layer(Engine& E, const std::vector<mtl::Dispatch>& tape, int il, int reps) {
    const auto it = E.lbeg.find(&tape);
    if (it == E.lbeg.end() || il + 1 >= int(it->second.size()) || tape.empty()) return;
    const size_t b = it->second[il], e = it->second[il + 1];
    auto tm_range = [&](size_t b0, size_t e0) { std::vector<mtl::Dispatch> sub(tape.begin() + b0, tape.begin() + e0); double best = 1e9; for (int r = 0; r < reps; ++r) best = std::min(best, E.cx.run_graph(sub)); return best; };
    std::printf("[layer %d (%s), %zu dispatches, each run alone in its own command buffer, best of %d]\n", il, E.m.L[il].is_mla ? "MLA" : "KDA", e - b, reps);
    double tot = 0;
    for (size_t k = b; k < e; ++k) {
        const double d = tm_range(k, k + 1);
        std::printf("  %-18s %8.1f us  grid %u x %u x %u\n", tape[k].p->name.c_str(), d * 1e6, tape[k].grid[0], tape[k].grid[1], tape[k].grid[2]);
        tot += d;
    }
    std::printf("  sum %.1f us, the layer as one command buffer %.1f us\n", tot * 1e6, tm_range(b, e) * 1e6);
}

// GPU time of every layer of a tape (prefix differencing at the layer boundaries) and the embedding / head parts
static void profile_layers_all(Engine& E, const std::vector<mtl::Dispatch>& tape, int reps) {
    const auto it = E.lbeg.find(&tape);
    if (it == E.lbeg.end() || tape.empty()) return;
    const auto& lb = it->second;
    auto tm_range = [&](size_t b0, size_t e0) { std::vector<mtl::Dispatch> sub(tape.begin() + b0, tape.begin() + e0); double best = 1e9; for (int r = 0; r < reps; ++r) best = std::min(best, E.cx.run_graph(sub)); return best; };
    double kda = 0, mla = 0, tot = 0;
    int nk = 0, nm = 0;
    for (size_t il = 0; il < lb.size(); ++il) {
        const size_t e = il + 1 < lb.size() ? lb[il + 1] : tape.size();
        const double d = tm_range(lb[il], e);
        tot += d;
        if (il < 8 || il % 6 == 5) std::printf("  layer %2zu %s: %.2f ms\n", il, E.m.L[il].is_mla ? "MLA" : "KDA", d * 1e3);
        if (E.m.L[il].is_mla) { mla += d; ++nm; } else { kda += d; ++nk; }
    }
    std::printf("  [layers] KDA layers %.1f ms (%d), MLA layers %.1f ms (%d), sum %.1f ms\n", kda * 1e3, nk, mla * 1e3, nm, tot * 1e3);
}

// GPU time per kernel kind: the tape without that kind, run `reps` times (best of): what the kind costs inside the step (dispatches of other kinds keep their inputs from the last real run)
static void profile_tape(Engine& E, const std::vector<mtl::Dispatch>& tape, int reps, const char* what) {
    if (tape.empty()) { std::printf("[profile %s: no tape]\n", what); return; }
    auto timeit = [&](const std::vector<mtl::Dispatch>& t) {
        double best = 1e9;
        for (int r = 0; r < reps; ++r) best = std::min(best, E.cx.run_graph(t));
        return best;
    };
    const double full = timeit(tape);
    std::map<std::string, int> cnt;
    for (auto& d : tape) ++cnt[d.p->name];
    std::vector<std::pair<double, std::string>> rows;
    for (auto& kv : cnt) {
        std::vector<mtl::Dispatch> t;
        for (auto& d : tape) if (d.p->name != kv.first) t.push_back(d);
        rows.push_back({full - timeit(t), kv.first});
    }
    std::sort(rows.rbegin(), rows.rend());
    std::printf("[profile %s: %zu dispatches, %.3f ms]\n", what, tape.size(), full * 1e3);
    double sum = 0;
    for (auto& r : rows) {
        std::printf("  %-22s x%-4d %8.3f ms  %5.1f %%\n", r.second.c_str(), cnt[r.second], r.first * 1e3, 100.0 * r.first / full);
        sum += r.first;
    }
    std::printf("  (sum of the parts %.3f ms)\n", sum * 1e3);
}

// synthetic S_K GEMV bandwidth: nmat matrices of rows x K (random bytes, a valid-enough layout: only the speed matters), one token
static void bench_gemv(mtl::Context& cx, int lib, const std::string& kernel, int code, int rows, int K, int nmat, int ntok) {
    const int nsb = K / 256, sbb = sk_superblock_bytes(code);
    const size_t per = (size_t(rows) * nsb * sbb + 255) & ~size_t(255);
    mtl::Buffer W = cx.alloc(per * nmat), xb = cx.alloc(size_t(K) * ntok * 4), ob = cx.alloc(size_t(rows) * ntok * 4 * nmat);
    uint32_t s = 12345;
    uint8_t* w = W.as<uint8_t>();
    for (size_t i = 0; i < W.bytes; ++i) { s = s * 1664525u + 1013904223u; w[i] = uint8_t(s >> 24); }
    for (size_t i = 0; i < W.bytes; i += per) {   // sane headers: fp16 D = small, scales
        for (size_t r = 0; r < size_t(rows) * nsb; ++r) { uint8_t* b = w + i + r * sbb; b[0] = 0x66; b[1] = 0x2e; }
    }
    float* x = xb.as<float>();
    for (int i = 0; i < K * ntok; ++i) x[i] = float(i % 17) * 0.01f - 0.08f;
    mtl::Pipeline p = cx.pipeline(lib, kernel);
    for (int barrier = 0; barrier < 2; ++barrier) {
        std::vector<mtl::Dispatch> ds;
        for (int i = 0; i < nmat; ++i) {
            mtl::Dispatch d;
            d.p = &p;
            d.args = {mtl::Arg::B(W, per * i), mtl::Arg::B(xb), mtl::Arg::B(ob, size_t(rows) * ntok * 4 * i), mtl::Arg::V<int>(rows), mtl::Arg::V<int>(K), mtl::Arg::V<int>(ntok), mtl::Arg::V<int>(rows), mtl::Arg::V<int>(0)};
            d.grid[0] = (rows + 3) / 4; d.grid[1] = 1; d.grid[2] = 1; d.tg[0] = 128;
            d.barrier = barrier != 0;
            ds.push_back(d);
        }
        double best = 1e9;
        cx.run_graph(ds);
        for (int r = 0; r < 6; ++r) best = std::min(best, cx.run_graph(ds));
        std::printf("%-14s S%d rows %5d K %5d x%d tok, %2d matrices (%.1f MiB): %.3f ms  %.1f GB/s  (barrier %d, %.2f us per dispatch)\n", kernel.c_str(), code, rows, K, ntok, nmat,
                    per * nmat / 1048576.0, best * 1e3, per * nmat / best / 1e9, barrier, best * 1e6 / nmat);
    }
    cx.free(W); cx.free(xb); cx.free(ob);
}

#include "ling32_metal_mtp.hpp"

struct Opts {
    std::string model, jobs, out, ids, kernels = ".", only, layers_for;
    int ctx = 8192, chunk = 512, gen = -1, tf = -1, topk = 64;
    bool prefault = true, check = false;
    std::string dump;
    bool profile = false, bench_gemv = false, serve = false;
    int reps = 0;
    std::string cmp_a, cmp_b, mtp;
    bool warm = false;
    int spec_k = 0;   // 0: adaptive (1..3 per cycle)
    bool mtp_k_model = false;
    bool spec_mtp = false;   // --spec mtp: draft with the MTP layer of the sidecar (--mtp FILE)
    int cmp_n = 0;
    int moe_g = 2;
    int moe_tb = 64;
    int mm_min = 32, mm_terms = 2, moe_mm_min = 32, moe_tm = 16, mla_kc = 256, trace_pos = -1;
    bool mm_shared = true;
    int mm_tm128 = 1 << 30;
    bool mla_mma = true;
    bool fast_f32 = true;
    float route_tol = 2e-5f;
    bool f32_mm = true;
    bool kda_mma = true;
    bool mla_mmah = true;
    bool mla_mpp = true;
    int mla_kch = 256;
    int mla_thr = 8192;
    bool mla_dmpp = false;
    bool mla_exp = true;
    int exp_cap = 32768;
    bool mtp_grouped = true;
    int mla_kcm = 256;
    bool mla_ht4 = false;
    int logits_rows = 0;
    int bench_prompt = 0;
    int bench_rows = 0;   // --bench-rows 1: time the multi-row decode step (1..8 rows, logits of every row) at a fixed position after the prompt
    VisionRunOpts vis;       // --vision FILE --image F [--image G ...] --vision-device auto|cpu|gpu --vision-threads N --vision-max-pixels N --newline-id N (the prompt's <|image_pad|> placeholders)
    std::string mm_runs;     // --mm-runs FILE: a batch of picture / text prompts in one process (run_mm_batch)
};

static bool prefill_rows(Engine& E, const Opts& o, const std::vector<int>& prompt, const std::function<void(const float*, int)>& sink, std::string& err) {
    const int V = E.c.V;
    size_t at = 0;
    (void)V;
    while (at < prompt.size()) {
        const int n = int(std::min<size_t>(o.chunk, prompt.size() - at));
        if (!E.forward(prompt.data() + at, n, sink ? n : 0, err)) return false;
        if (sink) sink(E.logits.as<float>(), n);
        at += n;
    }
    return true;
}

static int run_jobs(Engine& E, const Opts& o, Ling32File& f) {
    const int V = E.c.V, K = o.topk;
    std::filesystem::create_directories(o.out);
    std::ifstream jf(o.jobs);
    std::string line, err;
    auto wanted = [&](const std::string& id, const std::string& list) { return !list.empty() && ("," + list + ",").find("," + id + ",") != std::string::npos; };
    int n_jobs = 0;
    while (std::getline(jf, line)) {
        if (line.find('{') == std::string::npos) continue;
        const json::JVal j = json::json_parse(line);
        const std::string id = j.at("id").str();
        if (!o.only.empty() && !wanted(id, o.only)) continue;
        std::vector<int> prompt, cont;
        for (const auto& v : j.at("prompt_ids").a) prompt.push_back(int(v.i()));
        if (const json::JVal* cc = j.get("cont_ids")) for (const auto& v : cc->a) cont.push_back(int(v.i()));
        const int gen = o.gen >= 0 ? o.gen : (j.get("gen") ? int(j.at("gen").i()) : 128);
        const int tf = o.tf >= 0 ? o.tf : (j.get("tf") ? int(j.at("tf").i()) : 64);
        E.reset();
        std::vector<int32_t> tid;
        std::vector<float> tv, lse;
        bool nan = false;
        std::vector<float> last_prompt_row;
        auto sink = [&](const float* rows, int n) {
            for (int r = 0; r < n; ++r) {
                const float* row = rows + size_t(r) * V;
                last_prompt_row.assign(row, row + V);
                for (int v = 0; v < V; ++v) nan = nan || !std::isfinite(row[v]);
                const size_t at = tid.size() / K;
                tid.resize((at + 1) * K);
                tv.resize((at + 1) * K);
                lse.resize(at + 1);
                top_k_row(row, V, K, tid.data() + at * K, tv.data() + at * K, lse.data() + at);
            }
        };
        E.capture_layers = wanted(id, o.layers_for);
        if (E.capture_layers) E.tapes.clear();
        const double ta = now_s();
        if (!prefill_rows(E, o, prompt, sink, err)) { std::fprintf(stderr, "job %s: %s\n", id.c_str(), err.c_str()); return 1; }
        const double t_pre = now_s() - ta;
        if (E.capture_layers) {
            std::ofstream lf(std::filesystem::path(o.out) / (id + ".layers.f32"), std::ios::binary);
            lf.write(reinterpret_cast<const char*>(E.layer_out.ptr), std::streamsize(size_t(E.c.n_layers) * E.D * 4));
            E.capture_layers = false;
            E.tapes.clear();
        }
        if (E.trace_pos >= 0 && E.trace.handle) std::ofstream(std::filesystem::path(o.out) / (id + ".trace.f32"), std::ios::binary).write((const char*)E.trace.ptr, std::streamsize(size_t(E.c.n_layers) * Engine::trace_stride() * 4));
        const std::vector<float> after_prompt = last_prompt_row;
        E.checkpoint();
        const int nfed = std::min<int>(tf, int(cont.size()));
        double t_dec = 0;
        for (int i = 0; i < nfed; ++i) {
            const double tb = now_s();
            if (!E.forward(&cont[i], 1, 1, err)) { std::fprintf(stderr, "job %s: %s\n", id.c_str(), err.c_str()); return 1; }
            t_dec += now_s() - tb;
            sink(E.logits.as<float>(), 1);
        }
        const int P = int(lse.size());
        {
            std::ofstream b(std::filesystem::path(o.out) / (id + ".tf.bin"), std::ios::binary);
            const int32_t hdr[2] = {P, K};
            b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
            b.write(reinterpret_cast<const char*>(tid.data()), std::streamsize(tid.size() * 4));
            b.write(reinterpret_cast<const char*>(tv.data()), std::streamsize(tv.size() * 4));
            b.write(reinterpret_cast<const char*>(lse.data()), std::streamsize(lse.size() * 4));
        }
        std::vector<int> gen_ids;
        double t_gen = 0;
        if (gen > 0 && E.mtp) {   // the greedy continuation through the speculative path (it must equal the plain one)
            int first = 0;
            if (!spec_start(E, prompt, o.chunk, first, err)) { std::fprintf(stderr, "job %s: %s\n", id.c_str(), err.c_str()); return 1; }
            const double td = now_s();
            gen_ids.push_back(first);
            std::vector<int> com;
            bool stop = first == E.c.eos_id || first == E.c.pad_id;
            while (!stop && int(gen_ids.size()) < gen) {
                if (!spec_cycle(E, com, err)) { std::fprintf(stderr, "job %s: %s\n", id.c_str(), err.c_str()); return 1; }
                for (int tkn : com) {
                    gen_ids.push_back(tkn);
                    if (tkn == E.c.eos_id || tkn == E.c.pad_id) { stop = true; break; }
                    if (int(gen_ids.size()) >= gen) break;
                }
            }
            if (int(gen_ids.size()) > gen) gen_ids.resize(gen);
            t_gen = now_s() - td;
        } else if (gen > 0) {
            E.restore();
            std::vector<float> last = after_prompt;
            const double td = now_s();
            for (int i = 0; i < gen; ++i) {
                const int next = argmax_row(last.data(), V);
                gen_ids.push_back(next);
                if (next == E.c.eos_id || next == E.c.pad_id) break;
                if (!E.forward(&next, 1, 1, err)) { std::fprintf(stderr, "job %s: %s\n", id.c_str(), err.c_str()); return 1; }
                last.assign(E.logits.as<float>(), E.logits.as<float>() + V);
            }
            t_gen = now_s() - td;
        }
        std::ostringstream js;
        js << "{\"id\":\"" << id << "\",\"prompt_len\":" << prompt.size() << ",\"positions\":" << P << ",\"nan\":" << (nan ? "true" : "false") << ",\"prefill_s\":" << t_pre
           << ",\"decode_tok_s\":" << (gen_ids.size() > 1 ? gen_ids.size() / std::max(1e-9, t_gen) : 0.0) << ",\"gen_ids\":[";
        for (size_t i = 0; i < gen_ids.size(); ++i) js << (i ? "," : "") << gen_ids[i];
        js << "]}\n";
        std::ofstream(std::filesystem::path(o.out) / (id + ".gen.json")) << js.str();
        std::printf("job %-12s prompt %5zu tok: prefill %.2f s (%.0f tok/s), %d fed back %.1f tok/s, generated %zu tokens at %.1f tok/s%s  rss %.1f GiB\n", id.c_str(), prompt.size(), t_pre,
                    prompt.size() / std::max(1e-9, t_pre), nfed, nfed / std::max(1e-9, t_dec), gen_ids.size(), gen_ids.size() / std::max(1e-9, t_gen), nan ? "  NaN/Inf IN LOGITS" : "", rss_gib());
        std::fflush(stdout);
        ++n_jobs;
    }
    std::printf("%d jobs done\n", n_jobs);
    (void)f;
    return 0;
}

#ifdef L32_EMBED
#include "l32_embedded.inc"
// the MSL sources are embedded in the binary (build_mac.sh): written once to <TMPDIR>/strata-ling32-kernels-<hash>/ and compiled from there
static std::string kernels_dir(const std::string& req) {
    if (!req.empty() && req != ".") return req;
    uint64_t h = 1469598103934665603ull;
    for (const auto& f : l32_emb_files)
        for (unsigned long i = 0; i < f.size; ++i) h = (h ^ f.data[i]) * 1099511628211ull;
    const char* tmp = std::getenv("TMPDIR");
    const std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/strata-ling32-kernels-" + fmt("%016llx", (unsigned long long)h);
    std::filesystem::create_directories(dir);
    for (const auto& f : l32_emb_files) {
        const std::string p = dir + "/" + f.name;
        std::error_code ec;
        if (std::filesystem::exists(p, ec) && std::filesystem::file_size(p, ec) == f.size) continue;
        std::ofstream(p + ".tmp", std::ios::binary).write(reinterpret_cast<const char*>(f.data), std::streamsize(f.size));
        std::filesystem::rename(p + ".tmp", p, ec);
    }
    return dir;
}
#else
static std::string kernels_dir(const std::string& req) { return req; }
#endif

#ifndef LING32_VERSION
#error "LING32_VERSION is a build define: the shared engine version (tools/packaging/ling32/engine_version.py; build_mac.sh passes it)"
#endif
#ifndef L32_BUILD_ID
#define L32_BUILD_ID __DATE__ " " __TIME__
#endif

// --mm-runs FILE [--vision V]: a batch of picture / text prompts in ONE process (the model is loaded once), the format of the CUDA program's --mm-runs (phaseA-tests/ling32/vision/e2e_batch.tmpl):
//   one line per run:  tag;ids_file;backend;image[,image...];gen      backend: cpu | gpu (gpu: the Metal encoder when there is one; cpu: the CPU encoder) | none (text only); ids_file: comma separated token ids (one <|image_pad|> per
//   picture, or the full runs); greedy decoding, stops on the end tokens.  Prints  RUN ... / GEN tag: ids / MARGIN tag: top-1 minus top-2 logit of every step / LOGITS tag: hash of the
//   last prompt row's logits (bit patterns: equal hashes = bit-identical logits, the text-only check with and without --vision)
static int run_mm_batch(Engine& E, const Opts& o, l32m_vis::VisionRun* vr, std::string& err) {
    std::ifstream bf(o.mm_runs);
    if (!bf) { err = "cannot open " + o.mm_runs; return 1; }
    const int V = E.c.V, D = E.D;
    std::string line;
    while (std::getline(bf, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::stringstream ls(line);
        for (std::string t; std::getline(ls, t, ';');) f.push_back(t);
        if (f.size() < 5) { err = "bad batch line: " + line; return 1; }
        const std::string tag = f[0];
        VisionRunOpts vo = o.vis;
        vo.images.clear();
        for (std::stringstream is(f[3]); is.good();) { std::string t; std::getline(is, t, ','); if (!t.empty()) vo.images.push_back(t); }
        const int gen = std::atoi(f[4].c_str());
        std::vector<int> ids;
        {
            std::ifstream idf(f[1]);
            std::string t;
            while (std::getline(idf, t, ',')) ids.push_back(std::atoi(t.c_str()));
        }
        if (ids.empty()) { err = "no ids in " + f[1]; return 1; }
        E.reset();
        const double t0 = now_s();
        l32m_vis::MmPrompt mp;
        double t_vis = 0;
        if (f[2] == "none") {
            mp.ids = ids;
            for (size_t t = 0; t < ids.size(); t += size_t(o.chunk)) {
                const int n = int(std::min<size_t>(size_t(o.chunk), ids.size() - t));
                if (!E.forward(ids.data() + t, n, t + size_t(n) >= ids.size() ? 1 : 0, err)) return 1;
            }
        } else {
            if (!vr) { err = "pictures need --vision FILE"; return 1; }
            vr->force_cpu(f[2] == "cpu");
            if (!l32m_vis::build_mm_prompt(*vr, vo, ids, D, mp, err, false)) return 1;
            t_vis = now_s() - t0;
            std::printf("RUN %s: %zu pictures, encoder %s, %zu prompt tokens, pictures ready in %.2f s\n", tag.c_str(), vo.images.size(), (f[2] == "cpu" ? "cpu" : vr->backend()).c_str(), mp.ids.size(), t_vis);
            if (!l32m_vis::prefill_mm(E, o.chunk, mp, err)) return 1;
        }
        const double t_pre = now_s() - t0;
        uint64_t hsh = 1469598103934665603ull;
        for (int v = 0; v < V; ++v) { uint32_t u; std::memcpy(&u, E.logits_row(0) + v, 4); hsh = (hsh ^ u) * 1099511628211ull; }
        std::vector<int> out;
        std::vector<float> margin;
        const double td = now_s();
        for (int i = 0; i < gen; ++i) {
            const float* lg = E.logits_row(0);
            const int next = argmax_row(lg, V);
            float second = -INFINITY;
            for (int v = 0; v < V; ++v) if (v != next && lg[v] > second) second = lg[v];
            margin.push_back(lg[next] - second);
            out.push_back(next);
            if (next == E.c.eos_id || next == E.c.pad_id) break;
            if (!E.forward(&next, 1, 1, err)) return 1;
        }
        const double t_gen = now_s() - td;
        std::printf("RUN %s: prompt %zu tokens, ready+prefill %.2f s, generated %zu tokens in %.2f s (%.1f tok/s)\nGEN %s:", tag.c_str(), mp.ids.size(), t_pre, out.size(), t_gen, out.size() / std::max(1e-9, t_gen), tag.c_str());
        for (int t : out) std::printf(" %d", t);
        std::printf("\nMARGIN %s:", tag.c_str());
        for (float m : margin) std::printf(" %.4f", m);
        std::printf("\nLOGITS %s: %016llx\n", tag.c_str(), static_cast<unsigned long long>(hsh));
        std::fflush(stdout);
        E.set_rope_delta(0);
    }
    return 0;
}

// --info FILE [--kv]: Section 0 only (no GPU, no model load).  --kv: one line key=value for the launcher, the keys of the CUDA / HIP engine (images=1: reads pictures with --vision FILE, tiers=A: Mode A only)
static int cmd_info(const std::string& file, bool kv) {
    Ling32File f;
    std::string err;
    if (!f.open(file, err, false)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    const Cfg& c = f.cfg();
    if (kv) {
        std::printf("arch=ling32 layers=%d vocab=%d drafter=none mtp=1 images=1 vision=gpu tiers=A\n", c.n_layers, c.V);   // vision=gpu: pictures are encoded on the Metal GPU (the CPU encoder only as the fallback of a picture)
        return 0;
    }
    int mla = 0;
    for (int il = 0; il < c.n_layers; ++il) mla += c.is_mla(il);
    std::printf("%s  %s%s\n", c.is_looped() ? "LingLoop (BailingMoE-v3 Looped)" : "Ling-3.2-Air", file.c_str(), f.is_gguf() ? "  [GGUF]" : "");
    std::printf("  layers %d (%d KDA + %d MLA), %d dense + %d MoE, hidden %d, vocab %d, heads %d x %d\n", c.n_layers, c.n_layers - mla, mla, c.first_k_dense, c.n_moe(), c.D, c.V, c.H, c.hd);
    std::printf("  MoE: %d experts, top-%d of %d groups x %d, inter %d, shared %d, scale %.2f; MLA: q_lora %d kv_lora %d nope %d rope %d v %d theta %.0f\n", c.n_exp, c.top_k, c.n_group, c.n_exp / c.n_group,
                c.I_moe, c.I_shared, c.routed_scale, c.q_lora, c.kv_lora, c.nope, c.rope, c.vhead, c.rope_theta);
    if (c.is_looped())
        std::printf("  Loop: core [%d..%d) x %d passes, gate_rank %d, state slots %d (%d KDA + %d MLA)\n", c.loop_start, c.loop_end, c.loop_passes, c.loop_gate_rank, c.n_slots(), c.n_kda_slots(), c.n_mla_slots());
    std::printf("  backend metal, Mode A (experts in one %s), MTP speculative decoding with --mtp FILE --spec mtp\n", f.is_gguf() ? "transcoded buffer" : "mapped buffer");
    return 0;
}

// --export-tokenizer FILE DIR: tokenizer.hf.json, chat_template.jinja and ling32_tokens.json from Section 0 (no GPU, no model load); the same files as the CUDA / HIP program writes
static int cmd_export_tokenizer(const std::string& file, const std::string& dir) {
    Ling32File f;
    std::string err;
    if (!f.open(file, err, true)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::filesystem::path d(dir);
    if (f.man().tokenizer_json.empty() || f.man().chat_template.empty()) {
        std::fprintf(stderr, "strata-ling32: this file's Section 0 has no tokenizer_json / chat_template\n");
        return 1;
    }
    char tok[256];
    std::snprintf(tok, sizeof tok, "{\"eos\":[%d,156892],\"pad\":%d,\"sampling\":{\"temperature\":0.6,\"top_p\":0.95,\"top_k\":20,\"repetition_penalty\":1.0}}\n", f.cfg().eos_id, f.cfg().pad_id);
    auto wr = [](const std::filesystem::path& p, const std::string& s) { std::ofstream o(p, std::ios::binary); o.write(s.data(), static_cast<std::streamsize>(s.size())); return static_cast<bool>(o); };
    if (!wr(d / "tokenizer.hf.json", f.man().tokenizer_json) || !wr(d / "chat_template.jinja", f.man().chat_template) || !wr(d / "ling32_tokens.json", tok)) {
        std::fprintf(stderr, "strata-ling32: cannot write into %s\n", dir.c_str());
        return 1;
    }
    std::printf("tokenizer: %zu bytes, chat template: %zu bytes\n", f.man().tokenizer_json.size(), f.man().chat_template.size());
    return 0;
}

// --vision-encode VISION.strata IMAGE [IMAGE ...] [--vision-threads N] [--vision-max-pixels N] [--out FILE]: picture -> embeddings on the CPU, no language model loaded, no GPU (the form of
// the CUDA program's --vision-encode: its --out file compares byte for byte with this one's)
static int cmd_vision_encode(int argc, char** argv) {
    VisionRunOpts vo;
    vo.file = argv[2];
    std::string out, kernels_arg;
    bool compare = false, prof = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--vision-device") vo.backend = nx();
        else if (a == "--vision-threads") vo.threads = std::atoi(nx().c_str());
        else if (a == "--vision-max-pixels") vo.max_pixels = std::atoll(nx().c_str());
        else if (a == "--out") out = nx();
        else if (a == "--compare") compare = true;
        else if (a == "--prof") prof = true;
        else if (a == "--kernels") kernels_arg = nx();
        else vo.images.push_back(a);
    }
    std::string err;
    std::unique_ptr<mtl::Context> cxp;
    std::string kdir;
    if (vo.backend != "cpu") { cxp.reset(new mtl::Context); kdir = kernels_dir(kernels_arg); }
    l32m_vis::VisionRun vr(vo, cxp.get(), kdir);
    const double t_load = now_s();
    if (!vr.init(err)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
    std::printf("encoder: %s (config read in %.2f s)\n", vr.backend().c_str(), now_s() - t_load);
    if (prof && vr.gpu()) vr.gpu()->set_prof(true);   // GPU time per kernel of every picture (stderr)
    if (compare) {   // the Metal encoder against the CPU one on the same pictures: relative L2 error of the residual stream after the patch embedding, blocks 0 / 13 / 26, the merger norm and the output
        if (!vr.gpu()) { std::fprintf(stderr, "strata-ling32: --compare needs the Metal encoder\n"); return 1; }
        VisionWeights W;
        if (!W.load(vo.file, err)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
        VisionCfg c = W.c;
        if (vo.max_pixels > 0) c.max_pixels = std::min<int64_t>(c.max_pixels, vo.max_pixels);
        for (const std::string& img : vo.images) {
            PreparedImage im;
            if (!vision_prepare_file(c, img, im, err)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
            VisionCheckpoints cc, cg;
            std::vector<float> ec, eg;
            double t0 = now_s();
            if (!vision_encode_cpu(W, im, ec, err, vo.threads, &cc)) { std::fprintf(stderr, "strata-ling32: cpu: %s\n", err.c_str()); return 1; }
            const double t_cpu = now_s() - t0;
            for (int rep = 0; rep < 2; ++rep) {   // the first call loads the weights and compiles the kernels
                t0 = now_s();
                if (!vr.gpu()->encode(im, eg, err, &cg)) { std::fprintf(stderr, "strata-ling32: gpu: %s\n", err.c_str()); return 1; }
                std::printf("%s: %d patches, gpu call %d: %.0f ms wall (gpu %.0f ms, host prep %.0f ms); cpu %.0f ms\n", img.c_str(), im.gh * im.gw, rep + 1, (now_s() - t0) * 1000.0, vr.gpu()->last_gpu_ms(), vr.gpu()->last_host_ms(), t_cpu * 1000.0);
            }
            auto rel = [](const char* nm, const std::vector<float>& a, const std::vector<float>& b) {
                double d = 0, n = 0, mx = 0;
                const size_t m = std::min(a.size(), b.size());
                for (size_t i = 0; i < m; ++i) { const double e = double(a[i]) - double(b[i]); d += e * e; n += double(b[i]) * double(b[i]); mx = std::max(mx, std::fabs(e)); }
                std::printf("  %-8s rel L2 %.3e  max abs %.3e  (%zu values%s)\n", nm, std::sqrt(d / std::max(n, 1e-30)), mx, m, a.size() != b.size() ? ", SIZES DIFFER" : "");
            };
            rel("embed", cg.embed, cc.embed);
            rel("blk0", cg.blk0, cc.blk0);
            rel("blk13", cg.blk13, cc.blk13);
            rel("blk26", cg.blk26, cc.blk26);
            rel("merged", cg.merged, cc.merged);
            rel("out", eg, ec);
            if (!out.empty()) { std::ofstream(out + ".gpu.f32", std::ios::binary).write(reinterpret_cast<const char*>(eg.data()), std::streamsize(eg.size() * 4)); std::ofstream(out + ".cpu.f32", std::ios::binary).write(reinterpret_cast<const char*>(ec.data()), std::streamsize(ec.size() * 4)); }
        }
        return 0;
    }
    std::ofstream of;
    if (!out.empty()) of.open(out, std::ios::binary);
    VisionCfg c = vr.cfg();
    if (vo.max_pixels > 0) c.max_pixels = std::min<int64_t>(c.max_pixels, vo.max_pixels);
    for (const std::string& img : vo.images) {
        PreparedImage im;
        const double tp = now_s();
        if (!vision_prepare_file(c, img, im, err)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
        const double t_prep = now_s() - tp;
        std::vector<float> e;
        double ms = 0;
        if (!vr.encode(im, e, err, &ms)) { std::fprintf(stderr, "strata-ling32: %s\n", err.c_str()); return 1; }
        double ss = 0;
        size_t bad = 0;
        for (float v : e) { ss += double(v) * v; bad += !std::isfinite(v); }
        std::printf("%s: %dx%d -> grid %dx%d, %d embeddings x %d, rms %.5f, non-finite %zu, prepare %.0f ms, encode %.0f ms\n", img.c_str(), im.w, im.h, im.gh, im.gw, im.tokens(), c.out_dim,
                    std::sqrt(ss / std::max<size_t>(1, e.size())), bad, t_prep * 1000.0, ms);
        if (of) of.write(reinterpret_cast<const char*>(e.data()), std::streamsize(e.size() * 4));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 3 && !std::strcmp(argv[1], "--vision-encode")) return cmd_vision_encode(argc, argv);
    if (argc >= 4 && !std::strcmp(argv[1], "--export-tokenizer")) return cmd_export_tokenizer(argv[2], argv[3]);
    if (argc >= 2 && !std::strcmp(argv[1], "--version")) { std::printf("strata-ling32 %s (metal, build %s)\n", LING32_VERSION, L32_BUILD_ID); return 0; }   // no GPU, no model: the engine installer probes this
    if (argc >= 3 && !std::strcmp(argv[1], "--info")) return cmd_info(argv[2], argc >= 4 && !std::strcmp(argv[3], "--kv"));
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model") o.model = nx();
        else if (a == "--jobs") o.jobs = nx();
        else if (a == "--out") o.out = nx();
        else if (a == "--ids") o.ids = nx();
        else if (a == "--kernels") o.kernels = nx();
        else if (a == "--ctx") o.ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") o.chunk = std::atoi(nx().c_str());
        else if (a == "--gen") o.gen = std::atoi(nx().c_str());
        else if (a == "--tf") o.tf = std::atoi(nx().c_str());
        else if (a == "--topk") o.topk = std::atoi(nx().c_str());
        else if (a == "--only") o.only = nx();
        else if (a == "--layers-for") o.layers_for = nx();
        else if (a == "--no-prefault") o.prefault = false;
        else if (a == "--check") o.check = true;
        else if (a == "--dump") o.dump = nx();
        else if (a == "--profile") o.profile = true;
        else if (a == "--serve") { o.serve = true; o.warm = true; }
        else if (a == "--warm") o.warm = true;
        else if (a == "--mtp") o.mtp = nx();
        else if (a == "--mtp-k-model") o.mtp_k_model = true;   // the old modelled-price K controller (kept for comparison)
        else if (a == "--spec-k") o.spec_k = std::atoi(nx().c_str());   // alias of --spec-block (K = drafts per cycle, 1..3)
        else if (a == "--spec-block") { const int b = std::atoi(nx().c_str()); o.spec_k = std::min(3, std::max(1, b - 1)); }   // CUDA: tokens per verify block (K + 1)
        else if (a == "--spec-adaptive") {}   // accepted, no-op: the draft count is adaptive by default (spec_k 0)
        else if (a == "--spec") {
            const std::string v = nx();
            if (v == "mtp") o.spec_mtp = true;
            else if (v == "dfly") { std::fprintf(stderr, "ERR --spec dfly was removed: the speculative drafter is the MTP layer (--mtp FILE --spec mtp)\n"); return 2; }
            else { std::fprintf(stderr, "ERR unknown --spec value %s (expected mtp)\n", v.c_str()); return 2; }
        }
        else if (a == "--reps") o.reps = std::atoi(nx().c_str());
        else if (a == "--cmp") { o.cmp_a = nx(); o.cmp_b = nx(); o.cmp_n = std::atoi(nx().c_str()); }
        else if (a == "--mm-min") o.mm_min = std::atoi(nx().c_str());
        else if (a == "--mm-terms") o.mm_terms = std::atoi(nx().c_str());
        else if (a == "--moe-mm-min") o.moe_mm_min = std::atoi(nx().c_str());
        else if (a == "--moe-tm") o.moe_tm = std::atoi(nx().c_str());
        else if (a == "--moe-g") o.moe_g = std::atoi(nx().c_str());
        else if (a == "--moe-tb") o.moe_tb = std::atoi(nx().c_str());
        else if (a == "--mla-kc") o.mla_kc = std::atoi(nx().c_str());
        else if (a == "--no-mm-shared") o.mm_shared = false;
        else if (a == "--no-mla-mma") o.mla_mma = false;
        else if (a == "--exact-router") o.fast_f32 = false;
        else if (a == "--no-f32-mm") o.f32_mm = false;
        else if (a == "--route-tol") o.route_tol = float(std::atof(nx().c_str()));
        else if (a == "--no-kda-mma") o.kda_mma = false;
        else if (a == "--no-mla-mmah") o.mla_mmah = false;
        else if (a == "--no-mla-mpp") o.mla_mpp = false;
        else if (a == "--mla-kch") o.mla_kch = std::atoi(nx().c_str());
        else if (a == "--mla-thr") o.mla_thr = std::atoi(nx().c_str());
        else if (a == "--dmpp") o.mla_dmpp = true;
        else if (a == "--no-mla-exp") o.mla_exp = false;
        else if (a == "--exp-cap") o.exp_cap = std::atoi(nx().c_str());
        else if (a == "--no-mtp-grouped") o.mtp_grouped = false;
        else if (a == "--mla-kcm") o.mla_kcm = std::max(128, std::atoi(nx().c_str()) / 128 * 128);
        else if (a == "--mla-ht4") o.mla_ht4 = true;
        else if (a == "--logits-rows") o.logits_rows = std::atoi(nx().c_str());
        else if (a == "--mm-tm128") o.mm_tm128 = std::atoi(nx().c_str());
        else if (a == "--trace-pos") o.trace_pos = std::atoi(nx().c_str());
        else if (a == "--bench-gemv") o.bench_gemv = true;
        else if (a == "--bench-prompt") o.bench_prompt = std::atoi(nx().c_str());
        else if (a == "--bench-rows") o.bench_rows = std::atoi(nx().c_str());
        else if (a == "--vision") o.vis.file = nx();
        else if (a == "--image") o.vis.images.push_back(nx());
        else if (a == "--vision-device") o.vis.backend = nx();   // auto | cpu | gpu: this engine has the CPU encoder only
        else if (a == "--vision-idle") (void)nx();   // the CUDA engine's GPU encoder unloads after this many idle seconds: nothing to unload here
        else if (a == "--vision-threads") o.vis.threads = std::atoi(nx().c_str());
        else if (a == "--newline-id") o.vis.newline_id = std::atoi(nx().c_str());
        else if (a == "--vision-max-pixels") o.vis.max_pixels = std::atoll(nx().c_str());
        else if (a == "--mm-runs") o.mm_runs = nx();
        else { std::fprintf(stderr, "ERR unknown option %s\n", a.c_str()); return 2; }
    }
    if (!o.cmp_a.empty()) {   // two --dump directories: per layer the largest residual difference and the routing agreement (no GPU, no model)
        const int N = o.cmp_n, D = 2560, NL = 42;
        auto rd = [](const std::string& p, size_t n) { std::vector<float> v(n); std::ifstream f(p, std::ios::binary); f.read((char*)v.data(), std::streamsize(n * 4)); return f.gcount() == std::streamsize(n * 4) ? v : std::vector<float>(); };
        for (int il = 0; il < NL; ++il) {
            const auto a = rd(o.cmp_a + fmt("/x_out_%d.f32", il), size_t(N) * D), b = rd(o.cmp_b + fmt("/x_out_%d.f32", il), size_t(N) * D);
            if (a.empty() || b.empty()) { std::printf("layer %d: missing\n", il); continue; }
            double mx = 0, am = 0;
            for (size_t i = 0; i < a.size(); ++i) { mx = std::max(mx, std::fabs(double(a[i]) - b[i])); am = std::max(am, std::fabs(double(a[i]))); }
            std::string rt;
            const auto ia = rd(o.cmp_a + fmt("/route_idx_%d.i32", il), size_t(N) * 8), ib = rd(o.cmp_b + fmt("/route_idx_%d.i32", il), size_t(N) * 8);
            if (!ia.empty() && !ib.empty()) {
                int same = 0;
                for (int t = 0; t < N; ++t) {
                    std::vector<int> x(8), y(8);
                    std::memcpy(x.data(), ia.data() + t * 8, 32);
                    std::memcpy(y.data(), ib.data() + t * 8, 32);
                    std::sort(x.begin(), x.end());
                    std::sort(y.begin(), y.end());
                    same += x == y;
                }
                rt = fmt("  routes %d/%d", same, N);
            }
            std::printf("layer %2d: maxabs %.3e rel %.3e%s", il, mx, mx / std::max(1e-30, am), rt.c_str());
            if (std::getenv("CMP_TOKENS")) {   // the tokens whose row differs by more than 1e-3
                std::printf("  bad tokens:");
                for (int t = 0; t < N; ++t) {
                    double d = 0;
                    for (int k = 0; k < D; ++k) d = std::max(d, std::fabs(double(a[size_t(t) * D + k]) - b[size_t(t) * D + k]));
                    if (d > 1e-3) std::printf(" %d(%.2g)", t, d);
                }
            }
            std::printf("\n");
        }
        return 0;
    }
    o.kernels = kernels_dir(o.kernels);
    if (o.spec_mtp && o.mtp.empty()) { std::fprintf(stderr, "ERR --spec mtp needs --mtp FILE (the sidecar)\n"); return 2; }
    if (o.model.empty() && !o.bench_gemv) { std::fprintf(stderr, "usage: ling32-metal --model F.strata (--jobs J --out DIR | --ids 1,2,3 --gen N) [--kernels DIR] [--ctx N] [--chunk N]\n"); return 2; }
    std::string err;
    Ling32File f;
    if (!o.check && !o.bench_gemv && !f.open(o.model, err, false)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }   // --check: the default (real) config, no file
    mtl::Context cx;
    std::fprintf(stderr, "ling32-metal: device %s, working set %.1f GiB, max buffer %.1f GiB\n", cx.device_name().c_str(), cx.recommended_working_set() / 1073741824.0,
                 cx.max_buffer_length() / 1073741824.0);
    if (o.bench_gemv) {
        cx.kernel_dir = o.kernels;
        cx.ggml_common_path.clear();
        const int lib = cx.compile({"ling32_core.metal", "ling32_decode.metal", "ling32_attn.metal", "ling32_mtp.metal", "ling32_mpp.metal"}, Engine::prelude_for(Cfg{}));
        {   // dispatch overhead: n tiny dependent kernels with / without a barrier between them
            mtl::Pipeline p = cx.pipeline(lib, "copy_u32");
            mtl::Buffer a = cx.alloc(4096), b = cx.alloc(4096);
            for (int barrier = 0; barrier < 2; ++barrier) {
                for (int n : {100, 1000}) {
                    std::vector<mtl::Dispatch> ds;
                    for (int i = 0; i < n; ++i) {
                        mtl::Dispatch d;
                        d.p = &p;
                        d.args = {mtl::Arg::B(i & 1 ? a : b), mtl::Arg::B(i & 1 ? b : a), mtl::Arg::V<int>(64)};
                        d.grid[0] = 1; d.tg[0] = 64;
                        d.barrier = barrier != 0;
                        ds.push_back(d);
                    }
                    double best = 1e9;
                    cx.run_graph(ds);
                    for (int r = 0; r < 8; ++r) best = std::min(best, cx.run_graph(ds));
                    std::printf("empty dispatch chain: n %4d barrier %d: %.3f ms = %.2f us per dispatch\n", n, barrier, best * 1e3, best * 1e6 / n);
                }
            }
        }
        if (std::getenv("BENCH_DEC")) {   // the packed-bit weight decode against the reference decode, on random payloads: every half bit pattern must be equal
            mtl::Buffer pb = cx.alloc(512), ob = cx.alloc(32 * 8 * 2), nb = cx.alloc(32 * 8 * 2);
            uint32_t s = 12345;
            int bad_total = 0;
            for (int code : {4, 5, 6, 8}) {
                mtl::Pipeline p = cx.pipeline(lib, fmt("dec_check_%d", code));
                int bad = 0;
                for (int trial = 0; trial < 200; ++trial) {
                    for (size_t i = 0; i < pb.bytes; ++i) { s = s * 1664525u + 1013904223u; pb.as<uint8_t>()[i] = uint8_t(s >> 24); }
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(pb), mtl::Arg::B(ob), mtl::Arg::B(nb)};
                    d.grid[0] = 1; d.tg[0] = 32;
                    std::vector<mtl::Dispatch> ds(1, d);
                    cx.run_graph(ds);
                    for (int i = 0; i < 32 * 8; ++i) bad += ob.as<uint16_t>()[i] != nb.as<uint16_t>()[i];
                }
                std::printf("dec_check code %d: %d mismatching halves of %d\n", code, bad, 200 * 32 * 8);
                bad_total += bad;
            }
            std::printf("dec_check: %s\n", bad_total == 0 ? "PASS (bit-identical)" : "FAIL");
        }
        if (std::getenv("BENCH_MM")) {   // the dense matrix-unit GEMM: speed with and without the weight decoder (probe), tiles of 64 and 128 tokens
            const int rows = 20480, K = 2560, Nt = 2048;
            mtl::Buffer W = cx.alloc(size_t(rows) * (K / 256) * 262), xh = cx.alloc(size_t(Nt + 128) * K * 2), xl = cx.alloc(size_t(Nt + 128) * K * 2), Cb = cx.alloc(size_t(Nt + 128) * rows * 4);
            uint32_t s = 777;
            for (size_t i = 0; i < W.bytes; ++i) { s = s * 1664525u + 1013904223u; W.as<uint8_t>()[i] = uint8_t(s >> 24); }
            for (const char* nm : {"mm_dense_8_2", "mm_dense_8_2_128", "mm_db_8_2", "mm_db_8_2_128", "mm_probe_8_2_64", "mm_probe_8_2_128"}) {
                mtl::Pipeline p = cx.pipeline(lib, nm);
                const int tm = std::strstr(nm, "128") ? 128 : 64;
                mtl::Dispatch d;
                d.p = &p;
                d.args = {mtl::Arg::B(W), mtl::Arg::B(xh), mtl::Arg::B(xl), mtl::Arg::B(Cb), mtl::Arg::V<int>(rows), mtl::Arg::V<int>(K), mtl::Arg::V<int>(Nt)};
                d.grid[0] = rows / 64; d.grid[1] = Nt / tm; d.grid[2] = 1; d.tg[0] = 128;
                std::vector<mtl::Dispatch> ds(4, d);
                double best = 1e9;
                cx.run_graph(ds);
                for (int r = 0; r < 5; ++r) best = std::min(best, cx.run_graph(ds) / 4);
                std::printf("%-18s rows %d K %d N %d: %.2f ms = %.1f TFLOP/s (two MMAs per product)\n", nm, rows, K, Nt, best * 1e3, 4.0 * Nt * rows * K / best / 1e12);
            }
        }
        const char* only = std::getenv("BENCH_KERNEL");
        for (int code : {4, 5, 6, 8}) {
            const std::string kn = only ? std::string(only) + "_" + std::to_string(code) + "_1" : fmt("gemv_sk_%d_1", code);
            bench_gemv(cx, lib, kn, code, 20480, 2560, 24, 1);   // the KDA q/k/v/f/g projection
            bench_gemv(cx, lib, kn, code, 1536, 2560, 256, 1);    // routed expert gate/up rows
            bench_gemv(cx, lib, kn, code, 2560, 768, 256, 1);     // routed expert down rows
        }
        return 0;
    }
    if (o.check) {   // compile the kernels and build every pipeline the tape uses, no model load
        Model m0;
        m0.c = f.cfg();
        Engine E0(cx, m0);
        cx.kernel_dir = o.kernels;
        cx.ggml_common_path.clear();
        E0.lib = cx.compile({"ling32_core.metal", "ling32_decode.metal", "ling32_attn.metal", "ling32_mtp.metal", "ling32_mpp.metal"}, Engine::prelude_for(f.cfg()));
        std::vector<std::string> names = {"gemv_f32", "rmsnorm", "embed_s8k", "fwht128_rows", "swiglu_k", "kda_step_fused", "kda_prep", "kda_hist", "kda_chunk_pre", "kda_chunk_seq",
                                          "mla_prep_cache", "mla_prep_q", "mla_qabs", "mla_attn_part2", "mla_out2", "alflb_route2", "mla_q_halves", "mla_attn_mpp", "mla_attn_mpps", "mla_q_halves_e", "mla_proj_kv", "mla_attn_exp", "bf16_to_f16s", "mla_attn_combine", "mla_out", "alflb_route", "moe_gu", "moe_act", "moe_dn", "moe_combine_norm", "add_rmsnorm", "copy_row_k"};
        for (int code : {4, 5, 6, 8}) for (int nt : {1, 4, 16}) names.push_back(fmt("gemv_sk_%d_%d", code, nt));
        for (auto& n : names) {
            const mtl::Pipeline& p = E0.P(n);
            std::printf("%-20s max threads %4d  simd %2d  static tgmem %6d\n", n.c_str(), p.max_threads, p.simd_width, p.static_tg_mem);
        }
        return 0;
    }
    std::unique_ptr<l32m_vis::VisionRun> vrun;   // pictures: the CPU encoder, its weights (829 MiB) read before the model so that a bad file fails fast
    if (!o.vis.file.empty() || !o.vis.images.empty()) {
        vrun.reset(new l32m_vis::VisionRun(o.vis, &cx, o.kernels));
        const double tv = now_s();
        if (!vrun->init(err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
        std::fprintf(stderr, "ling32-metal: picture encoder: %s, config read in %.2f s\n", vrun->backend().c_str(), now_s() - tv);
    }
    Model m;
    g_ws_gib = cx.recommended_working_set() / 1073741824.0;
    std::error_code fsz_ec;
    const double fsz_gib = double(std::filesystem::file_size(o.model, fsz_ec)) / 1073741824.0;   // the model file is what the buffers hold (about 81 GiB); the engine buffers come on top
    if (!fsz_ec && fsz_gib > g_ws_gib)
        std::fprintf(stderr, "ling32-metal: warning: the model needs about %.0f GiB and this Mac's GPU allows about %.0f GiB at once; it may not load or be very slow (Ling runs best on a Mac with 128 GB or more)\n", fsz_gib, g_ws_gib);
    g_loading = true;
    std::atexit(loading_failed_note);
    if (!load_model(cx, f, m, o.prefault, err)) { g_loading = false; std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    Engine E(cx, m);
    E.mm_min = o.mm_min; E.mm_terms = o.mm_terms; E.moe_mm_min = o.moe_mm_min; E.moe_tm = o.moe_tm; E.moe_g = std::min(4, std::max(1, o.moe_g)); E.moe_tb = o.moe_tb; E.mla_kc = o.mla_kc; E.trace_pos = o.trace_pos; E.mm_shared = o.mm_shared; E.mm_tm128 = o.mm_tm128; E.mla_mma = o.mla_mma; E.fast_f32 = o.fast_f32; E.f32_mm = o.f32_mm; E.route_tol = o.route_tol; E.kda_mma = o.kda_mma; E.mla_mmah = o.mla_mmah; E.mla_mpp = o.mla_mpp; E.mla_kch = o.mla_kch; E.mla_thr = o.mla_thr; E.mla_dmpp = o.mla_dmpp; E.mla_exp = o.mla_exp; E.exp_cap_opt = o.exp_cap; E.mtp_grouped = o.mtp_grouped; E.mla_kcm = o.mla_kcm; E.mla_ht4 = o.mla_ht4; E.logits_rows = o.logits_rows;
    if (o.logits_rows == 0 && o.jobs.empty() && o.dump.empty()) E.logits_rows = 16;   // serving and speed runs read the last row(s) only
    if (!E.init(o.kernels, o.ctx, o.chunk, err)) { g_loading = false; std::fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    std::fprintf(stderr, "ling32-metal: engine ready, rss %.1f GiB\n", rss_gib());
    if (o.spec_mtp) {
        if (!mtp_init(E, o.mtp, o.spec_k, err)) { g_loading = false; std::fprintf(stderr, "mtp: %s\n", err.c_str()); return 1; }
        if (o.mtp_k_model) E.mtp->mtp_kmode = 3;
        std::fprintf(stderr, "ling32-metal: rss %.1f GiB with the MTP sidecar\n", rss_gib());
    }
    if (o.warm) {
        E.warm(o.spec_mtp);
        const double tw = now_s();   // the first command buffer wires the 77 GiB expert buffer (~9 s): do it before the first request
        const int tok0 = 1000;
        E.reset();
        E.forward(&tok0, 1, 1, err);
        E.reset();
        std::fprintf(stderr, "ling32-metal: first command buffer (wiring) %.1f s\n", now_s() - tw);
    }
    if (o.serve && vrun && vrun->gpu()) {   // the Metal picture encoder: weights on the GPU and kernels compiled before the first request
        std::string verr;
        const double tv = now_s();
        if (vrun->gpu()->preload(verr)) std::fprintf(stderr, "ling32-metal: picture encoder ready in %.2f s, rss %.1f GiB\n", now_s() - tv, rss_gib());
        else std::fprintf(stderr, "ling32-metal: picture encoder (Metal): %s; pictures use the CPU encoder\n", verr.c_str());
    }
    g_loading = false;       // the model and the engine buffers are made
    if (o.serve) {   // the protocol goes to a dup of stdout; everything else printed to stdout is moved to stderr
        l32m_serve::g_out = fdopen(dup(1), "w");
        dup2(2, 1);
        l32m_serve::ServeCfg sc;
        sc.max_ctx = o.ctx;
        sc.chunk = o.chunk;
        sc.layers = E.c.n_layers;
        sc.vocab = E.c.V;
        sc.eos[0] = E.c.eos_id;
        sc.eos[1] = E.c.pad_id;
        sc.model_base = std::filesystem::path(o.model).filename().string();
        sc.vision = vrun.get();
        sc.vopts = o.vis;
        if (E.mtp) {
            sc.spec_run = [&E, &o](const std::vector<int>& ids, int limit, float temp, float top_p, int top_k, uint64_t seed, int resume, const std::function<bool(int)>& emit,
                                   l32m_serve::ServeSpecResult& res, std::string& err) -> bool {
                (void)limit;
                SpecSampler smp;
                smp.temperature = temp;
                smp.top_p = top_p;
                smp.top_k = top_k;
                smp.rng.seed(seed ? seed : std::random_device{}());
                MtpRt& Rt = *E.mtp;
                Rt.cycles = Rt.drafted = Rt.accepted = Rt.committed_total = 0;
                int first = 0;
                if (!spec_start(E, ids, o.chunk, first, err, &smp, resume)) return false;
                int shown_last = 0;
                if (!emit(first)) { if (!spec_flush(E, 0, err)) return false; res.fed = E.pos_; return true; }
                std::vector<int> com;
                bool go = true;
                while (go) {
                    if (E.pos_ + Rt.Kmax + 2 > E.max_ctx) break;   // the context is full: the request ends here (finish = length)
                    if (!spec_cycle(E, com, err, &smp)) return false;
                    int n_em = 0;
                    for (int tkn : com) { ++n_em; if (!emit(tkn)) { go = false; break; } }
                    if (!go) shown_last = n_em;
                }
                if (!spec_flush(E, shown_last, err)) return false;   // the state to the fed positions of the shown tokens: the next request resumes from there
                res.drafted = Rt.drafted;
                res.accepted = Rt.accepted;
                res.cycles = Rt.cycles;
                res.tokens_per_verify = Rt.cycles ? double(Rt.committed_total) / Rt.cycles : 0.0;
                res.fed = E.pos_;
                return true;
            };
        }
        return l32m_serve::serve(E, sc);
    }
    if (!o.mm_runs.empty()) { const int rc = run_mm_batch(E, o, vrun.get(), err); if (rc) std::fprintf(stderr, "mm-runs: %s\n", err.c_str()); return rc; }
    if (!o.jobs.empty()) return run_jobs(E, o, f);
    if (!o.ids.empty() || o.bench_prompt > 0) {
        std::vector<int> prompt;
        std::stringstream ss(o.ids);
        std::string tk;
        while (std::getline(ss, tk, ',')) prompt.push_back(std::atoi(tk.c_str()));
        for (int i = 0; i < o.bench_prompt; ++i) prompt.push_back(int((uint64_t(i) * 7919u + 13u) % uint64_t(E.c.V - 1000)) + 500);   // a synthetic prompt (speed runs)
        E.reset();
        const int V = E.c.V, D = E.D, NS = E.c.n_slots();
        if (!o.dump.empty()) {   // the whole prompt in ONE forward, every step's output / routing and all logits written as raw float32 / int32 files (the names of ling32_pyref.py ref)
            const int N = int(prompt.size());
            if (N > E.Nmax) { std::fprintf(stderr, "--chunk must be >= the prompt length for --dump\n"); return 1; }
            E.capture_all = true;
            E.cap = cx.alloc((size_t(NS + 1) * N * D + size_t(2) * NS * N * 8) * 4);
            if (!E.forward(prompt.data(), N, N, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            std::filesystem::create_directories(o.dump);
            auto wr = [&](const std::string& name, const void* p, size_t bytes) { std::ofstream(std::filesystem::path(o.dump) / name, std::ios::binary).write((const char*)p, std::streamsize(bytes)); };
            const uint32_t* cw = E.cap.as<uint32_t>();
            const size_t ND = size_t(N) * D, cap_route = size_t(NS + 1) * ND;
            wr("embed.f32", cw, ND * 4);
            auto step_phys = [&](int st) {
                if (!E.c.is_looped()) return st;
                const int core_len = E.c.loop_core_len();
                if (st < E.c.loop_start) return st;
                if (st < E.c.loop_start + E.c.loop_passes * core_len) return E.c.loop_start + (st - E.c.loop_start) % core_len;
                return E.c.loop_end + (st - E.c.loop_start - E.c.loop_passes * core_len);
            };
            for (int st = 0; st < NS; ++st) {
                wr(fmt("x_out_%d.f32", st), cw + size_t(st + 1) * ND, ND * 4);
                if (E.m.L[step_phys(st)].is_moe) {
                    wr(fmt("route_idx_%d.i32", st), cw + cap_route + size_t(st) * N * 8, size_t(N) * 8 * 4);
                    wr(fmt("route_w_%d.f32", st), cw + cap_route + size_t(NS + st) * N * 8, size_t(N) * 8 * 4);
                }
            }
            {   // only the last rows (a full [N][V] matrix is hundreds of MB and the link to the PC is slow)
                const int nr = std::min(N, 8);
                wr("logits.f32", E.logits.as<float>() + size_t(N - nr) * V, size_t(nr) * V * 4);
            }
            std::printf("dumped %d tokens to %s\n", N, o.dump.c_str());
            return 0;
        }
        if (o.bench_rows > 0) {   // the verify-shaped step: N rows through the whole trunk (weights read once), logits of every row, timed at a fixed position (the state keeps advancing: only the time matters)
            for (size_t at = 0; at < prompt.size(); at += size_t(E.Nmax)) {
                const int len = int(std::min<size_t>(size_t(E.Nmax), prompt.size() - at));
                if (!E.forward(prompt.data() + at, len, 1, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            }
            std::vector<int> bids(16, 1234);
            for (int n : {1, 2, 3, 4, 6, 8}) {
                for (int w = 0; w < 5; ++w) { E.forward(bids.data(), n, n, err); E.pos_ -= n; }
                const int reps = 60;
                const double tb = now_s();
                for (int r = 0; r < reps; ++r) { E.forward(bids.data(), n, n, err); E.pos_ -= n; }
                const double ms = (now_s() - tb) * 1000.0 / reps;
                std::printf("rows %d: %.3f ms per step (logits of all rows)\n", n, ms);
            }
            return 0;
        }
        if (E.mtp) {   // speculative greedy generation
            const int gen_n = o.gen >= 0 ? o.gen : 16;
            for (int rep = 0; rep <= o.reps; ++rep) {
                const double t0 = now_s();
                int first = 0;
                if (!spec_start(E, prompt, o.chunk, first, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                const double t_pre = now_s() - t0;
                std::vector<int> outv = {first}, com;
                E.mtp->cycles = E.mtp->drafted = E.mtp->accepted = E.mtp->committed_total = 0;
                E.mtp->gpu_s = E.mtp->wall_s = 0;
                const double t1 = now_s();
                while (int(outv.size()) < gen_n) {
                    if (!spec_cycle(E, com, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                    for (int tkn : com) outv.push_back(tkn);
                }
                outv.resize(gen_n);
                const double t_gen = now_s() - t1;
                MtpRt& Rt = *E.mtp;
                std::printf("spec run %d: prefill %zu tokens in %.3f s (%.1f tok/s); %d tokens in %.3f s = %.2f tok/s; %ld cycles, %.2f tokens per cycle, drafts accepted %.1f %%, %.2f ms per cycle (gpu %.2f)\n", rep,
                            prompt.size(), t_pre, prompt.size() / std::max(1e-9, t_pre), gen_n, t_gen, (gen_n - 1) / std::max(1e-9, t_gen), Rt.cycles, Rt.cycles ? double(Rt.committed_total) / Rt.cycles : 0.0,
                            Rt.drafted ? 100.0 * Rt.accepted / Rt.drafted : 0.0, Rt.cycles ? Rt.wall_s * 1e3 / Rt.cycles : 0.0, Rt.cycles ? Rt.gpu_s * 1e3 / Rt.cycles : 0.0);
                if (rep == o.reps && o.profile) {
                    for (auto& kv : E.mtp->cyc) {
                        if (std::get<0>(kv.first) != E.mtp->K + 1) continue;   // the steady cycle (all drafts of the last one accepted: update pass of K + 1 rows)
                        char nm[64];
                        std::snprintf(nm, sizeof nm, "spec cycle (update rows %d, rollback %d)", std::get<0>(kv.first), std::get<1>(kv.first) - 1);
                        profile_tape(E, kv.second, 5, nm);
                        break;
                    }
                }
                if (rep == o.reps) {
                    std::printf("ids:");
                    for (int tkn : outv) std::printf(" %d", tkn);
                    std::printf("\n");
                }
            }
            return 0;
        }
        // plain generation: chunked prefill (logits of the last token only), then greedy decode steps
        const int gen = o.gen >= 0 ? o.gen : 16;
        for (int rep = 0; rep < o.reps; ++rep) {   // extra runs: the first one pays the pipeline compilation
            E.reset();
            const double tr = now_s();
            size_t at2 = 0;
            while (at2 < prompt.size()) {
                const int n = int(std::min<size_t>(o.chunk, prompt.size() - at2));
                const bool lastc = at2 + n == prompt.size();
                if (!E.forward(prompt.data() + at2, n, lastc ? 1 : 0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
                at2 += n;
            }
            std::printf("prefill run %d: %zu tokens in %.3f s = %.1f tok/s\n", rep, prompt.size(), now_s() - tr, prompt.size() / (now_s() - tr));
        }
        const double t0 = now_s();
        size_t at = 0;
        E.reset();
        while (at < prompt.size()) {
            const int n = int(std::min<size_t>(o.chunk, prompt.size() - at));
            const bool lastc = at + n == prompt.size();
            if (!E.forward(prompt.data() + at, n, lastc ? 1 : 0, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            at += n;
        }
        const double t_pre = now_s() - t0;
        std::vector<int> out;
        const double t1 = now_s();
        for (int i = 0; i < gen; ++i) {
            const int next = argmax_row(E.logits_row(0), V);
            out.push_back(next);
            if (next == E.c.eos_id || next == E.c.pad_id) break;
            if (!E.forward(&next, 1, 1, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
        const double t_gen = now_s() - t1;
        if (o.profile) {
            profile_layer(E, E.tapes[{1, 1}], 3, 5); profile_layer(E, E.tapes[{1, 1}], 5, 5);
            profile_tape(E, E.tapes[{1, 1}], 8, "decode step (N = 1)");
            { auto& tp = E.tapes[{std::min<int>(o.chunk, int(prompt.size())), 0}]; profile_layers_all(E, tp, 3); profile_layer(E, tp, 3, 3); profile_layer(E, tp, 5, 3); }
        }
        std::printf("prefill %zu tokens in %.3f s (%.1f tok/s); generated %zu tokens in %.3f s (%.2f tok/s)\nids:", prompt.size(), t_pre, prompt.size() / std::max(1e-9, t_pre), out.size(), t_gen,
                    out.size() / std::max(1e-9, t_gen));
        for (int t : out) std::printf(" %d", t);
        std::printf("\n");
    }
    return 0;
}
