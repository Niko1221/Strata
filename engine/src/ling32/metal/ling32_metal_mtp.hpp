// ling32_metal_mtp.hpp - speculative decoding with the upstream MTP layer (Ling-3.2-Air-MTP.strata sidecar) on Metal, GREEDY acceptance.
// Included by ling32_metal_main.cpp after the Engine.  One command buffer per cycle:
//   [KDA rollback to the snapshot of the last accepted row] [MTP update pass over the verified rows] [K draft steps (draft head top-C, exact re-score)] [verify of K + 1 rows with KDA snapshots] [argmax of the K + 1 rows]
// The host then compares the drafts with the argmax rows (the accepted prefix a, the bonus token), and the next cycle starts from there.
#pragma once

#include "strata/artifact/strata_reader.hpp"

#include <random>
#include <thread>
#include <tuple>
#include <unordered_map>

struct MtpModel {
    bool loaded = false;
    mtl::Buffer arena, sec4, desc;   // Section 1 as is (+ the split kv_b), the 512 experts' slabs (Section 4), their descriptors
    LayerW L;                        // is_mla = is_moe = true: in_ln, post_ln (bit 62 set: offsets into `arena`), mla, router, shared expert
    Mat eh, dhead;                   // eh_proj [D, 2D]; the draft head (S2_K [V, D]) or empty
    size_t enorm = 0, hnorm = 0, final_ln = 0;
    int gu_code = 0, dn_code = 0;
    uint64_t bytes = 0;
};

static bool load_mtp(mtl::Context& cx, const Cfg& c, const std::string& path, MtpModel& M, std::string& err) {
    using namespace strata;
    artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    if (rd.header().layout != artifact::StrataLayout::Page16K) { err = "not a .strata v1.1 file: " + path; return false; }
    std::string kind;
    if (!rd.manifest_top_string("kind", kind) || kind != "mtp_sidecar") { err = "not an MTP sidecar (manifest kind): " + path; return false; }
    json::JVal man;
    try { man = json::json_parse(rd.manifest_json()); } catch (const std::exception& ex) { err = std::string("MTP sidecar manifest: ") + ex.what(); return false; }
    std::unordered_map<std::string, TensorInfo> tab;
    detail::load_table(man.get("trunk_tensors"), tab);
    const auto& s1 = rd.header().sections[1];
    const size_t kb = size_t(c.H) * c.nope * c.kv_lora * 2, vb = size_t(c.H) * c.vhead * c.kv_lora * 2;
    const size_t s1len = (size_t(s1.byte_length) + 255) & ~size_t(255);
    M.arena = cx.alloc(s1len + kb + vb);
    for (size_t done = 0; done < s1.byte_length; done += (256ull << 20)) {
        const size_t n = std::min<size_t>(256ull << 20, size_t(s1.byte_length) - done);
        if (!rd.read_at(s1.file_offset + done, M.arena.as<uint8_t>() + done, n, err)) return false;
    }
    M.bytes = M.arena.bytes;
    const size_t BIT = size_t(1) << 62;
    auto find = [&](const std::string& n) -> const TensorInfo* {
        auto it = tab.find("mtp." + n);
        if (it == tab.end()) { err = "MTP sidecar has no tensor mtp." + n; return nullptr; }
        return &it->second;
    };
    auto mat = [&](const std::string& n, int rows, int cols, Mat& out) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (!fmt_is_sk(t->fmt) || t->shape.size() != 2 || t->shape[0] != rows || t->shape[1] != cols) { err = "mtp." + n + " has the wrong format or shape"; return false; }
        out = {size_t(t->off) | BIT, fmt_sk_code(t->fmt), rows, cols};
        return true;
    };
    auto f32 = [&](const std::string& n, int64_t numel, size_t& out) {
        const TensorInfo* t = find(n);
        if (!t) return false;
        if (t->fmt != Fmt::F32 || t->numel() != numel) { err = "mtp." + n + " is not F32 [" + std::to_string(numel) + "]"; return false; }
        out = size_t(t->off) | BIT;
        return true;
    };
    const int D = c.D;
    LayerW& L = M.L;
    L.is_mla = L.is_moe = true;
    if (!f32("input_layernorm.weight", D, L.in_ln) || !f32("post_attention_layernorm.weight", D, L.post_ln) || !f32("enorm.weight", D, M.enorm) || !f32("hnorm.weight", D, M.hnorm) ||
        !f32("final_layernorm.weight", D, M.final_ln) || !mat("eh_proj.weight", D, 2 * D, M.eh) || !mat("attention.q_proj.weight", c.mla_q_dim(), D, L.mla.q) ||
        !mat("attention.kv_a_proj_with_mqa.weight", c.mla_latent_vals(), D, L.mla.kva) || !f32("attention.kv_a_layernorm.weight", c.kv_lora, L.mla.kva_ln) ||
        !f32("attention.g_proj.weight", int64_t(c.H) * D, L.mla.g_proj) || !mat("attention.dense.weight", D, c.H * c.vhead, L.mla.dense) || !f32("mlp.gate.weight", int64_t(c.n_exp) * D, L.gate_w) ||
        !f32("mlp.gate.expert_bias", c.n_exp, L.gate_bias) || !mat("mlp.shared_experts.gate_proj.weight", c.I_shared, D, L.sg) || !mat("mlp.shared_experts.up_proj.weight", c.I_shared, D, L.su) ||
        !mat("mlp.shared_experts.down_proj.weight", D, c.I_shared, L.sd))
        return false;
    if (tab.count("mtp.draft_head.weight") && !mat("draft_head.weight", c.V, D, M.dhead)) return false;
    {   // kv_b_proj BF16 [H * (nope + v), kv_lora] -> wk_b, wv_b (appended behind Section 1)
        const TensorInfo* t = find("attention.kv_b_proj.weight");
        if (!t) return false;
        if (t->fmt != Fmt::BF16 || t->shape.size() != 2 || t->shape[0] != int64_t(c.H) * (c.nope + c.vhead) || t->shape[1] != c.kv_lora) { err = "mtp.attention.kv_b_proj.weight is not BF16 [H*(nope+v), kv_lora]"; return false; }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(M.arena.as<uint8_t>() + t->off);
        const size_t rowlen = c.kv_lora, per_head = size_t(c.nope + c.vhead);
        uint8_t* wk = M.arena.as<uint8_t>() + s1len;
        uint8_t* wv = wk + kb;
        for (int h = 0; h < c.H; ++h) {
            std::memcpy(wk + size_t(h) * c.nope * rowlen * 2, src + (h * per_head) * rowlen, size_t(c.nope) * rowlen * 2);
            std::memcpy(wv + size_t(h) * c.vhead * rowlen * 2, src + (h * per_head + c.nope) * rowlen, size_t(c.vhead) * rowlen * 2);
        }
        L.mla.wk_b = s1len | BIT;
        L.mla.wv_b = (s1len + kb) | BIT;
    }
    // the 512 routed experts: Section 4 into memory, descriptors with offsets relative to it
    const auto& dir = rd.expert_directory();
    if (dir.size() != size_t(c.n_exp)) { err = "MTP sidecar: Section 3 holds " + std::to_string(dir.size()) + " experts, expected " + std::to_string(c.n_exp); return false; }
    const auto& s4 = rd.header().sections[4];
    M.sec4 = cx.alloc((size_t(s4.byte_length) + 16383) & ~size_t(16383));
    for (size_t done = 0; done < s4.byte_length; done += (256ull << 20)) {
        const size_t n = std::min<size_t>(256ull << 20, size_t(s4.byte_length) - done);
        if (!rd.read_at(s4.file_offset + done, M.sec4.as<uint8_t>() + done, n, err)) return false;
    }
    M.bytes += M.sec4.bytes;
    std::vector<ExpertDescH> d(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        d[i] = {dir[i].body_offset, dir[i].gu_code_id, dir[i].dn_code_id, int(dir[i].dn_offset), int(dir[i].body_bytes)};
        M.gu_code = dir[i].gu_code_id;
        M.dn_code = dir[i].dn_code_id;
    }
    M.desc = cx.alloc(d.size() * sizeof(ExpertDescH));
    std::memcpy(M.desc.ptr, d.data(), d.size() * sizeof(ExpertDescH));
    M.loaded = true;
    return true;
}

struct MtpRt {
    MtpModel M;
    int K = 3;                     // drafts of the current cycle
    int Kmax = 3;                  // snapshot / buffer size; adaptive: K is chosen per cycle in 1..Kmax
    bool adaptive = false;
    int mtp_kmode = 0;             // 0: the measured rule (K = 1 or 2 by the first-slot acceptance), 3: the old modelled-price controller
    float alpha[8] = {0.85f, 0.77f, 0.55f, 0.4f, 0.3f, 0.3f, 0.3f, 0.3f};   // P(slot j accepted | the slots before it were)
    double step_ms[8] = {0, 17.2, 21.1, 25.7, 32.5, 40, 48, 56};         // modelled cycle time per K (ms)
    int C = 16;                    // candidates re-scored with the exact head
    mtl::Buffer mE, mcat, mout, mrow, mlog, part_v, part_i, cand_id, cand_val, mpos_arr, mnxt, agm, mcache, mcacheh;
    std::map<std::tuple<int, int, int>, std::vector<mtl::Dispatch>> cyc;   // (rows of the update pass, rollback index + 1, K)
    std::map<std::tuple<int, int, int>, std::vector<mtl::Dispatch>> pre;   // prefill chunk: (n, n_logits, rows of the update pass)
    // the state between cycles
    int bonus = -1, upd_cnt = 0, rb = -1;
    std::vector<int> upd_tokens;
    long cycles = 0, drafted = 0, accepted = 0, committed_total = 0;
    int last_p = 0;                // the position of row 0 of the last verify and the tokens that cycle committed (spec_flush)
    std::vector<int> last_out;
    double gpu_s = 0, wall_s = 0;
};

// one MTP layer pass over N rows: row i has the hidden X[i] (the trunk's pre-norm residual when `trunk`, else the MTP layer's own previous output), the token tok[i] that follows it, and
// sits at MTP cache position *posr + i.  Leaves the layer output (after final_layernorm) in mout [N][D]; clobbers x, h, cur, dlt and the layer scratch like a trunk layer.
static void mtp_pass(Engine& E, Engine::Tape& t, int N, Ref X, int trunk, Ref tok, Ref posref) {
    MtpRt& R = *E.mtp;
    MtpModel& M = R.M;
    const int D = E.D;
    t.add("embed_s8k", {Engine::B(E.ar(E.m.embed.off)), Engine::B(tok), Engine::B(E.R(R.mE))}, N, 1, 1, 256);
    t.add("mtp_cat", {Engine::B(E.R(R.mE)), Engine::B(X), Engine::B(E.ar(E.m.final_norm)), Engine::B(E.ar(M.enorm)), Engine::B(E.ar(M.hnorm)), Engine::B(E.R(R.mcat)), Engine::I(trunk)}, N, 1, 1, 256);
    E.gemv(t, M.eh, E.R(R.mcat), N, E.R(E.x), D, false);
    const bool sg = E.allow_grouped;
    E.allow_grouped = E.mtp_grouped ? sg : false;   // the sidecar's S2 / S3 experts on the matrix unit too (grouped by expert) for the prefill chunks
    E.posr = posref;
    t.add("add_rmsnorm", {Engine::B(E.R(E.x)), Engine::B(E.R(E.dlt)), Engine::B(E.ar(M.L.in_ln)), Engine::B(E.R(E.h)), Engine::I(0)}, N, 1, 1, 256);
    E.mla_block(t, M.L.mla, R.mcache, R.mcacheh, N);
    t.add("add_rmsnorm", {Engine::B(E.R(E.x)), Engine::B(E.R(E.dlt)), Engine::B(E.ar(M.L.post_ln)), Engine::B(E.R(E.cur)), Engine::I(1)}, N, 1, 1, 256);
    E.moe_block(t, M.L, E.c.n_layers, N, M.sec4, M.desc, 0, 0.0f, 0.0f, 0, false);
    E.posr = Ref{nullptr, 0};
    E.allow_grouped = sg;
    t.add("rmsnorm", {Engine::B(E.R(E.x)), Engine::B(E.ar(M.final_ln)), Engine::B(E.R(R.mout)), Engine::I(D), Engine::I(1)}, N, 1, 1, 256);
}

static bool mtp_init(Engine& E, const std::string& path, int K, std::string& err) {
    auto R = std::make_shared<MtpRt>();
    if (!load_mtp(E.cx, E.c, path, R->M, err)) return false;
    E.mtp = R;
    R->adaptive = K <= 0;
    R->Kmax = K <= 0 ? 3 : K;
    R->K = R->Kmax;
    K = R->Kmax;
    mtl::Context& cx = E.cx;
    const size_t N = E.Nmax + 128, D = E.D;
    E.mtp_arena = R->M.arena;   // (Engine::ar() resolves bit-62 offsets here)
    R->mE = cx.alloc(N * D * 4); R->mcat = cx.alloc(N * 2 * D * 4); R->mout = cx.alloc(N * D * 4); R->mrow = cx.alloc(D * 4);
    R->mlog = cx.alloc(size_t(E.c.V) * 4);
    R->part_v = cx.alloc(128 * 16 * 4); R->part_i = cx.alloc(128 * 16 * 4); R->cand_id = cx.alloc(64 * 4); R->cand_val = cx.alloc(64 * 4);
    R->mpos_arr = cx.alloc(64 * 4); R->mnxt = cx.alloc(N * 4); R->agm = cx.alloc(64 * 4);
    R->mcache = cx.alloc(E.cache_rows() * E.c.mla_latent_vals() * 4);
    R->mcacheh = cx.alloc(E.cache_rows() * E.c.mla_latent_vals() * 4);
    // KDA snapshots of a verify of up to K + 1 rows
    E.snap_slots = K;
    E.ext_len = 3 + K + 1;
    int nk = 0;
    for (int il = 0; il < E.c.n_layers; ++il) if (!E.c.is_mla(il)) ++nk;
    E.snapS = cx.alloc(size_t(nk) * E.snap_slots * E.S_sz * 4);
    E.snapH = cx.alloc(size_t(nk) * 3 * E.C * E.ext_len * 4);
    E.dummy = cx.alloc(256);
    std::fprintf(stderr, "ling32-metal: MTP sidecar loaded: %.2f GiB, experts S%d / S%d, K = %d, KDA snapshots %.2f GiB\n", R->M.bytes / 1073741824.0, R->M.gu_code, R->M.dn_code, K,
                 (E.snapS.bytes + E.snapH.bytes) / 1073741824.0);
    return true;
}

// the draft step j of a cycle: the draft head's logits for the hidden row `mrow`, the top-C, the exact re-score; ids[slot] = the draft token
static void mtp_draft(Engine& E, Engine::Tape& t, int slot) {
    MtpRt& R = *E.mtp;
    E.gemv(t, R.M.dhead, E.R(R.mrow), 1, E.R(R.mlog), E.c.V, false);
    t.add("topc_stage1", {Engine::B(E.R(R.mlog)), Engine::B(E.R(R.part_v)), Engine::B(E.R(R.part_i)), Engine::I(E.c.V), Engine::I(R.C)}, 128, 1, 1, 256);
    t.add("topc_pick", {Engine::B(E.R(R.part_v)), Engine::B(E.R(R.part_i)), Engine::B(E.ar(E.m.head.off)), Engine::B(E.R(R.mrow)), Engine::B(E.R(E.ids, size_t(slot) * 4)), Engine::B(E.R(R.cand_id)),
                      Engine::B(E.R(R.cand_val)), Engine::I(R.C)}, 1, 1, 1, 256);
}

static void build_cycle(Engine& E, std::vector<mtl::Dispatch>& v, int cnt, int rb) {
    MtpRt& R = *E.mtp;
    Engine::Tape t{v, E};
    const int K = R.K, D = E.D;
    if (rb >= 0) {   // the verify of the previous cycle kept more KDA state than the accepted prefix: back to the snapshot of row rb
        t.add("kda_rollback_s", {Engine::B(E.R(E.S_pool)), Engine::B(E.R(E.snapS)), Engine::I(rb), Engine::I(int(E.S_sz)), Engine::I(E.snap_slots)}, (int(E.S_sz) + 255) / 256, E.n_kda, 1, 256);
        t.add("kda_rollback_h", {Engine::B(E.R(E.hist_pool)), Engine::B(E.R(E.snapH)), Engine::I(rb), Engine::I(E.ext_len)}, (3 * E.C + 255) / 256, E.n_kda, 1, 256);
    }
    // the MTP update pass over the rows kept by the last verify (x still holds their residuals), then the drafts
    mtp_pass(E, t, cnt, E.R(E.x), 1, E.R(R.mnxt), E.R(R.mpos_arr, 0));
    t.add("copy_u32", {Engine::B(E.R(R.mout, size_t(cnt - 1) * D * 4)), Engine::B(E.R(R.mrow)), Engine::I(D)}, (D + 255) / 256, 1, 1, 256);
    for (int j = 1; j <= K; ++j) {
        mtp_draft(E, t, j);
        if (j < K) {
            mtp_pass(E, t, 1, E.R(R.mrow), 0, E.R(E.ids, size_t(j) * 4), E.R(R.mpos_arr, size_t(j) * 4));
            t.add("copy_u32", {Engine::B(E.R(R.mout)), Engine::B(E.R(R.mrow)), Engine::I(D)}, (D + 255) / 256, 1, 1, 256);
        }
    }
    // the verify of [bonus, d1 .. dK]
    E.snap_active = true;
    E.build_body(t, v, K + 1, K + 1);
    E.snap_active = false;
    t.add("argmax_rows", {Engine::B(E.R(E.logits)), Engine::B(E.R(R.agm)), Engine::I(E.c.V)}, K + 1, 1, 1, 1024);
}

// the prefill chunk with the MTP rows: the layer pass over the rows whose next token is known
static void build_prefill_chunk(Engine& E, std::vector<mtl::Dispatch>& v, int N, int n_logits, int cnt) {
    MtpRt& R = *E.mtp;
    Engine::Tape t{v, E};
    E.build_body(t, v, N, n_logits);
    if (cnt > 0) mtp_pass(E, t, cnt, E.R(E.x), 1, E.R(R.mnxt), E.R(R.mpos_arr, 0));
}

// prefill `prompt` in chunks with the MTP cache rows; returns the first generated token (greedy) and leaves the cycle state ready.  Resets the engine.
struct SpecSampler {   // temperature <= 0: greedy.  Else the baseline sampler of the serve loop: top-k (<= 64), softmax(1/T), top-p cut, renormalise
    float temperature = 0.0f, top_p = 1.0f;
    int top_k = 64;
    std::mt19937_64 rng{1};
};
// the truncated distribution of one logits row: tokens (sorted by logit, ties by index) and their probabilities
struct SparseDist {
    int n = 0;
    int tok[64];
    double p[64];
    double prob(int t) const { for (int i = 0; i < n; ++i) if (tok[i] == t) return p[i]; return 0.0; }
};
static void make_dist(const float* lg, int V, const SpecSampler& s, SparseDist& d) {
    const int K = std::min(std::max(1, s.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.tok[p] = d.tok[p - 1]; --p; }
        val[p] = x;
        d.tok[p] = i;
    }
    double z = 0;
    for (int i = 0; i < n; ++i) { d.p[i] = std::exp((double(val[i]) - val[0]) / s.temperature); z += d.p[i]; }
    int cut = n;
    if (s.top_p < 1.0f) { double acc = 0; for (int i = 0; i < n; ++i) { acc += d.p[i] / z; if (acc >= s.top_p) { cut = i + 1; break; } } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.p[i];
    for (int i = 0; i < cut; ++i) d.p[i] /= zc;
    d.n = cut;
}
static int sample_dist(const SparseDist& d, std::mt19937_64& rng, int skip_tok) {   // skip_tok >= 0: that token is removed and the rest renormalised (the rejection step)
    double z = 0;
    for (int i = 0; i < d.n; ++i) if (d.tok[i] != skip_tok) z += d.p[i];
    if (!(z > 0)) return d.tok[0];
    double r = std::uniform_real_distribution<double>(0, z)(rng);
    for (int i = 0; i < d.n; ++i) { if (d.tok[i] == skip_tok) continue; r -= d.p[i]; if (r <= 0) return d.tok[i]; }
    for (int i = d.n - 1; i >= 0; --i) if (d.tok[i] != skip_tok) return d.tok[i];
    return d.tok[0];
}

static bool spec_start(Engine& E, const std::vector<int>& prompt, int chunk, int& first, std::string& err, SpecSampler* smp = nullptr, int resume_from = 0) {
    MtpRt& R = *E.mtp;
    if (resume_from > 0) {   // the state already holds the first resume_from tokens (KDA state, latent caches, MTP cache rows): only the rest is read
        if (E.pos_ != resume_from) { err = "resume: the engine is not at the resume position"; return false; }
    } else {
        E.reset();
    }
    const int n = int(prompt.size()), D = E.D;
    int at = resume_from;
    while (at < n) {
        const int len = std::min(chunk, n - at);
        const bool last = at + len == n;
        const int cnt = last ? len - 1 : len;   // the last row of the last chunk waits for the first token
        std::memcpy(E.ids.ptr, prompt.data() + at, size_t(len) * 4);
        for (int i = 0; i < cnt; ++i) R.mnxt.as<int>()[i] = prompt[at + i + 1];
        R.mpos_arr.as<int>()[0] = at;
        *E.pos.as<int>() = E.pos_;
        const auto key = std::make_tuple(len, last ? 1 : 0, cnt);
        auto it = R.pre.find(key);
        if (it == R.pre.end()) {
            if (R.pre.size() > 12) R.pre.clear();
            it = R.pre.emplace(key, std::vector<mtl::Dispatch>{}).first;
            build_prefill_chunk(E, it->second, len, last ? 1 : 0, cnt);
        }
        E.cx.run_graph(it->second);
        if (at == resume_from && cnt > 0) {   // experiment (env L32_MTP_DUMP=FILE): the MTP layer's output rows of the first chunk, to compare two builds / paths
            if (const char* dp = std::getenv("L32_MTP_DUMP")) { if (FILE* df = std::fopen(dp, "wb")) { std::fwrite(R.mout.as<float>(), 4, size_t(cnt) * D, df); std::fclose(df); } }
        }
        E.pos_ += len;
        if (last) {
            if (smp && smp->temperature > 0) { SparseDist d0; make_dist(E.logits_row(0), E.c.V, *smp, d0); first = sample_dist(d0, smp->rng, -1); }
            else first = argmax_row(E.logits_row(0), E.c.V);
            // the first update pass of the first cycle reads x row 0: the last prompt row moves there
            std::memcpy(E.x.ptr, E.x.as<float>() + size_t(len - 1) * D, size_t(D) * 4);
        }
        at += len;
    }
    R.bonus = first;
    R.upd_cnt = 1;
    R.upd_tokens = {first};
    R.rb = -1;
    (void)err;
    return true;
}

// one cycle; the committed tokens (the accepted drafts, then the bonus token) go to `out`
static bool spec_cycle(Engine& E, std::vector<int>& out, std::string& err, SpecSampler* smp = nullptr) {
    MtpRt& R = *E.mtp;
    if (R.adaptive) {
        // Measured on m1002 (serve path, chunk 4096; chat / code set and 4K documents): fixed K = 2 gives 102.9 / 74.6 tok/s, K = 1 101.9 / 82.2, K = 3 92.9 / 60.5, and the former modelled-price controller 94.0 / 73.8: it
        // lost 9-10 % to the best fixed K (a second slot that is never reached stays at its prior, so it kept trying K = 2 and paid for every switch).  K = 3 never won except on one tool prompt.
        // Rule: K = 2 while the first slot is accepted often (>= 0.78), K = 1 below 0.70, with hysteresis; never K = 3.
        if (R.mtp_kmode == 3) {   // the old modelled-price controller (--mtp-k-model)
            double best = 0, prod = 1, toks = 1;
            int bk = 1;
            for (int k = 1; k <= R.Kmax; ++k) {
                prod *= R.alpha[k - 1];
                toks += prod;
                const double sp = toks / R.step_ms[k];
                if (sp > best) { best = sp; bk = k; }
            }
            R.K = bk;
        } else if (R.K != 2 && R.alpha[0] >= 0.78f) R.K = 2;
        else if (R.K == 2 && R.alpha[0] < 0.70f) R.K = 1;
        else if (R.K != 1 && R.K != 2) R.K = 2;
    }
    const int K = R.K, p = E.pos_, cnt = R.upd_cnt;
    if (p + K + 1 > E.max_ctx) { err = "context full"; return false; }
    int* ids = E.ids.as<int>();
    ids[0] = R.bonus;
    for (int i = 0; i < cnt; ++i) R.mnxt.as<int>()[i] = R.upd_tokens[i];
    int* mp = R.mpos_arr.as<int>();
    mp[0] = p - cnt;
    for (int j = 1; j <= K; ++j) mp[j] = p - 1 + j;
    *E.pos.as<int>() = p;
    const auto key = std::make_tuple(cnt, R.rb + 1, K);
    auto it = R.cyc.find(key);
    if (it == R.cyc.end()) {
        if (R.cyc.size() > 40) R.cyc.clear();
        it = R.cyc.emplace(key, std::vector<mtl::Dispatch>{}).first;
        build_cycle(E, it->second, cnt, R.rb);
    }
    const double t0 = now_s();
    R.gpu_s += E.cx.run_graph(it->second);
    R.wall_s += now_s() - t0;
    const int* g = R.agm.as<int>();
    int a = 0;
    out.clear();
    if (smp && smp->temperature > 0) {   // speculative sampling with the greedy drafts as a point-mass proposal: accept d with probability p(d), else draw from p without d
        const int V = E.c.V;
        std::vector<SparseDist> dist(K + 1);
        std::vector<std::thread> th;
        for (int r = 0; r <= K; ++r) th.emplace_back([&, r] { make_dist(E.logits_row(r), V, *smp, dist[r]); });
        for (auto& t : th) t.join();
        bool rejected = false;
        while (a < K) {
            const double pd = dist[a].prob(ids[a + 1]);
            if (std::uniform_real_distribution<double>(0.0, 1.0)(smp->rng) < pd) { out.push_back(ids[a + 1]); ++a; continue; }
            out.push_back(sample_dist(dist[a], smp->rng, ids[a + 1]));
            rejected = true;
            break;
        }
        if (!rejected) out.push_back(sample_dist(dist[K], smp->rng, -1));
    } else {
        while (a < K && ids[a + 1] == g[a]) ++a;
        for (int i = 1; i <= a; ++i) out.push_back(ids[i]);
        out.push_back(g[a]);
    }
    ++R.cycles;
    for (int j = 0; j < K && j <= a; ++j) R.alpha[j] = 0.92f * R.alpha[j] + 0.08f * (j < a ? 1.0f : 0.0f);   // the slots this cycle reached
    R.drafted += K;
    R.accepted += a;
    R.committed_total += a + 1;
    R.upd_cnt = a + 1;
    R.upd_tokens = out;
    R.last_p = p;
    R.last_out = out;
    R.rb = a < K ? a : -1;
    R.bonus = out.back();
    E.pos_ += a + 1;
    return true;
}

// the end of a request: bring the state to exactly the fed positions of the tokens that were shown, so that the next request can continue from there.
// shown_last = how many of the tokens of the last cycle were emitted (the request may stop inside a block; 0 / >= its size: all, or no cycle has run).
// The KDA state goes back to the snapshot of the last kept verify row (the rows after a rejected or unshown token are dropped), the MTP cache rows of the kept rows are written.
// After it the engine holds T0 + shown - 1 positions (every shown token but the last is fed), E.pos_ says so, and nothing is pending.
static void build_flush(Engine& E, std::vector<mtl::Dispatch>& v, int cnt, int rb) {
    MtpRt& R = *E.mtp;
    Engine::Tape t{v, E};
    if (rb >= 0) {
        t.add("kda_rollback_s", {Engine::B(E.R(E.S_pool)), Engine::B(E.R(E.snapS)), Engine::I(rb), Engine::I(int(E.S_sz)), Engine::I(E.snap_slots)}, (int(E.S_sz) + 255) / 256, E.n_kda, 1, 256);
        t.add("kda_rollback_h", {Engine::B(E.R(E.hist_pool)), Engine::B(E.R(E.snapH)), Engine::I(rb), Engine::I(E.ext_len)}, (3 * E.C + 255) / 256, E.n_kda, 1, 256);
    }
    mtp_pass(E, t, cnt, E.R(E.x), 1, E.R(R.mnxt), E.R(R.mpos_arr, 0));
}
static bool spec_flush(Engine& E, int shown_last, std::string& err) {
    MtpRt& R = *E.mtp;
    if (R.upd_cnt <= 0) return true;
    if (R.cycles > 0 && shown_last > 0 && shown_last < int(R.last_out.size())) {   // stopped inside the block: keep the rows of the shown tokens only
        const int j = shown_last - 1;
        R.upd_cnt = j + 1;
        R.upd_tokens.assign(R.last_out.begin(), R.last_out.begin() + j + 1);
        R.rb = j;
        R.bonus = R.last_out[j];
        E.pos_ = R.last_p + j + 1;
    }
    const int cnt = R.upd_cnt, p = E.pos_;
    for (int i = 0; i < cnt; ++i) R.mnxt.as<int>()[i] = R.upd_tokens[i];
    R.mpos_arr.as<int>()[0] = p - cnt;
    const auto key = std::make_tuple(cnt, R.rb + 1, -1);   // K = -1: the flush variant
    auto it = R.cyc.find(key);
    if (it == R.cyc.end()) {
        it = R.cyc.emplace(key, std::vector<mtl::Dispatch>{}).first;
        build_flush(E, it->second, cnt, R.rb);
    }
    E.cx.run_graph(it->second);
    R.upd_cnt = 0;
    R.rb = -1;
    (void)err;
    return true;
}
