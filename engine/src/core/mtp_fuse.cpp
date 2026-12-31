// src/core/mtp_fuse.cpp - the MTP drafter's optional short path (MtpDrafter, include/strata/core/mtp.hpp).
//
// SPDX-License-Identifier: MIT
//
//   STRATA_DRAFT_FUSE=1          the draft graphs are recorded with the joined kernels of kernels/draft_fuse.hpp and linked throughout: 21 kernels one behind
//                                the other and 3 beside them instead of 45.  The same tokens and probabilities, bit for bit.
//   STRATA_DRAFT_LOADER=<blocks> a loader (verify_kernels.hpp, l2_loader) beside each draft graph asks for the layer's matrices and the first
//                                STRATA_DRAFT_LOADER_HEAD MiB (default 40) of the draft head while the small kernels leave the memory bus free.
//   STRATA_DRAFT_CHAIN=1 | 2     see MtpDrafter::draft_chain_mode
//   STRATA_DRAFT_DUMP=<file>     every round's drafts and probabilities as text (tools: drafts_cmp.py)
//   STRATA_DRAFT_ROUTE=1 | 2     the router in one launch or in two (default); STRATA_DRAFT_ATTN_BLOCKS=<n>: blocks of the attention's chunk pass (256)
//   STRATA_DRAFT_PRODUCTS=0 | 1  the Q8_0 products by the engine's own launches (default on cards with fewer than 84 shader units, where the joined ones are
//                                slower: K, V, Q 33 instead of 16 us on an RTX 5070) or by the joined ones (default on larger cards)
// All off (or without effect) by default.  A model, card or setting the kernels were not written for keeps the usual path, with a line in the log.
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/draft_fuse.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {
namespace {
constexpr float EPS = 1e-6f;
int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }
bool fuse_env() { static const bool on = env_int("STRATA_DRAFT_FUSE", 0) != 0; return on; }
int route_mode() { static const int m = env_int("STRATA_DRAFT_ROUTE", 2) == 1 ? 1 : 2; return m; }
// asked while a graph is recorded, with the drafter's card current
bool joined_products() {
    static const int env = env_int("STRATA_DRAFT_PRODUCTS", -1);
    if (env >= 0) return env != 0;
    int dev = 0, units = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return units >= 84;
}
int loader_blocks() { static const int n = std::max(0, std::min(env_int("STRATA_DRAFT_LOADER", 0), 64)); return n; }

struct PdlOn {   // the whole graph is linked: every kernel in it waits before it reads
    bool prev, prev_link;
    PdlOn() : prev(strata::kernels::pdl_scope()), prev_link(strata::kernels::draft_link_scope()) {
        strata::kernels::pdl_scope() = true;
        strata::kernels::draft_link_scope() = true;
    }
    ~PdlOn() {
        strata::kernels::pdl_scope() = prev;
        strata::kernels::draft_link_scope() = prev_link;
    }
};
}  // namespace

int MtpDrafter::draft_chain_mode() {
    static const int mode = std::max(0, std::min(env_int("STRATA_DRAFT_CHAIN", 0), 2));
    return mode;
}

// One line a round: the cell of draft 0, the accepted row, the token the chain starts from, the head's tier, then token:probability (the float's bits) per draft.
void MtpDrafter::draft_dump(int64_t p, int a, int32_t token, const int32_t* drafts, const float* probs, int n, int tier) {
    static std::FILE* const f = [] {
        const char* v = std::getenv("STRATA_DRAFT_DUMP");
        std::FILE* x = v != nullptr && v[0] != '\0' ? std::fopen(v, "w") : nullptr;
        if (v != nullptr && v[0] != '\0' && x == nullptr) std::fprintf(stderr, "strata mtp: STRATA_DRAFT_DUMP: cannot write %s\n", v);
        return x;
    }();
    if (f == nullptr) return;
    static std::mutex mu;
    const std::lock_guard<std::mutex> lock(mu);
    std::fprintf(f, "%lld %d %d %d", (long long) (p + a), a, (int) token, tier);
    for (int j = 0; j < n; ++j) {
        const float v = ((const volatile float*) probs)[j];
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        std::fprintf(f, " %d:%08x", (int) drafts[j], bits);
    }
    std::fputc('\n', f);
    std::fflush(f);
}

void MtpDrafter::draft_fuse_release() {
    if (df_.mem) cudaFree(df_.mem);
    if (df_.list) cudaFree(df_.list);
    if (df_.start) cudaFree(df_.start);
    if (df_.zero) cudaFree(df_.zero);
    if (df_.loader_cs) cudaStreamDestroy(df_.loader_cs);
    if (df_.loader_ev) cudaEventDestroy(df_.loader_ev);
    df_ = DraftFuse{};
}

// Called by draft() before it captures anything: decides once per drafter, allocates (nothing may be allocated inside a capture)
void MtpDrafter::draft_fuse_prepare() {
    if (loader_blocks() > 0 && df_.loader_state == 0) df_.loader_state = draft_loader_prepare() ? 1 : -1;
    if (!fuse_env() || df_.state != 0) return;
    df_.state = -1;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const NativeEmbed* ne = native_embed();
    const char* why = nullptr;
    auto is_q8 = [&](const char* name) { int ty = -1; const void* w = wq(name, ty); return w != nullptr && ty == 8 && !native_q8_0_is_inplace(w) && ((uintptr_t) w & 15u) == 0; };
    const char* head_gr = std::getenv("STRATA_MTP_FUSE_HEAD_GR");
    if (head_gr == nullptr) head_gr = std::getenv("STRATA_FUSE_HEAD_GR");
    if (!draft_fuse_supported()) why = "the card or the build has no programmatic dependent launch (sm_90+, STRATA_DF_PDL)";
    else if (g.n_embd != 2048 || g.hc != 4 || g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256 || g.n_ff != 512 || g.n_expert != 256 || ss_->k != 8)
        why = "another model shape";
    else if (ne == nullptr || ne->type() != 30 || ne->dev_table() == nullptr) why = "the token table is not BF16";
    else if (hnorm_stream_ || q4_ || q4_head_ || mtp_sparse_kv_on_ || rr_res_ != nullptr) why = "a drafter option it does not know";
    else if (!st_.kv_int8 || st_.kv_q4 || st_.kv_hybrid || st_.kv_rot || kv_fp8_enabled() || st_.k_q == nullptr) why = "the K/V format is not INT8";
    else if (!native_experts_ || !native_moe_combine_enabled() || !native_router_enabled() || !strata::core::q4_router_fast(g.n_expert, ss_->k) ||
             !native_rope_enabled() || !native_norm_rope_usable(256, 64) || !shared_expert_native_bf16_enabled() || !fused_gr_supported(g.n_embd, g.hc, g.hc_lr))
        why = "one of the engine's default kernels is switched off";
    else if (!strata::core::q4_opt_enabled() || (head_gr != nullptr && std::atoi(head_gr) == 0)) why = "the head's hyper-connection read is not joined with the write before it";
    else if (env_int("STRATA_QSA_DEC_FP16TC", 1) == 0) why = "STRATA_QSA_DEC_FP16TC=0";
    else {
        for (const char* n : {"fc_embedding.weight", "fc_hidden.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.q_proj.weight", "self_attn.o_proj.weight",
                              "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"})
            if (!is_q8(n)) why = "a projection is not plain Q8_0";
        DraftHeads probe;
        if (why == nullptr && !draft_heads_rope(probe, rope_scaling(), 64)) why = "the rope configuration";
    }
    if (why == nullptr) {
        uint64_t used = 0;
        auto take = [&](uint64_t bytes) { const uint64_t at = used; used += (bytes + 255) & ~255ull; return at; };
        const uint64_t T = kDraftFuseMaxT;
        const uint64_t e = take(T * 64 * 36), h = take(T * 256 * 36), hq = take(16 * 36), ga = take(512 * 4), up = take(512 * 4), gs = take(16), c = take(64 * 4);
        if (cudaMalloc((void**) &df_.mem, used) != cudaSuccess || cudaMemset(df_.mem, 0, used) != cudaSuccess) {
            (void) cudaGetLastError();
            why = "no memory for its buffers";
        } else {
            df_.xq_e = df_.mem + e; df_.xq_h = df_.mem + h; df_.sh_hq = df_.mem + hq;
            df_.sh_gate = (float*) (df_.mem + ga); df_.sh_up = (float*) (df_.mem + up); df_.sh_g = (float*) (df_.mem + gs);
            df_.cnt = (unsigned*) (df_.mem + c);
            vram_ += used;
        }
    }
    if (why != nullptr) {
        std::fprintf(stderr, "strata mtp: STRATA_DRAFT_FUSE=1 has no effect: %s\n", why);
        return;
    }
    df_.state = 1;
    std::fprintf(stderr, "strata mtp: STRATA_DRAFT_FUSE=1: joined draft kernels (trigger %s, router mode %d, matrix products %s)\n", draft_trigger_early() ? "early" : "late",
                 route_mode(), joined_products() ? "joined" : "the engine's");
}

bool MtpDrafter::draft_loader_prepare() {
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return false;
#else
    if (q4_ || q4_head_ || dhead_ == nullptr || head_ == nullptr || dhead_type_ != head_->type()) {
        std::fprintf(stderr, "strata mtp: STRATA_DRAFT_LOADER is off: it needs the draft head's subset in the main head's format\n");
        return false;
    }
    std::vector<unsigned long long> list;
    uint64_t dense = 0;
    auto put = [&](const void* p, uint64_t bytes) {   // 16 KiB a hint, the length in 16-byte units in the upper bits
        const unsigned long long from = (unsigned long long) (uintptr_t) p & ~15ull, to = ((unsigned long long) (uintptr_t) p + bytes) & ~15ull;
        for (unsigned long long at = from; at < to; at += 16384) list.push_back(at | (std::min<unsigned long long>(16384, to - at) / 16) << 48);
    };
    // in the order the layer reads them.  The two input projections are missing: the step reads them itself before a hint could help.
    for (const char* n : {"attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight", "attn_hyper_connection.input_mix_weight_up.weight",
                          "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.q_proj.weight", "self_attn.o_proj.weight",
                          "mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.block_inject_weight.weight", "mlp_hyper_connection.input_mix_weight_up.weight",
                          "mlp.gate.weight", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
                          "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight"})
        for (const Tensor& t : tensors_)
            if (t.name == n) { put(dense_ + t.off, t.bytes); dense += t.bytes; }
    // the head's first rows; both tiers of a two-tier subset begin with the same ones
    const uint64_t head_all = (uint64_t) active_dvocab(0) * (uint64_t) head_->row_bytes();
    const uint64_t head = std::min<uint64_t>(head_all, (uint64_t) std::max(0, env_int("STRATA_DRAFT_LOADER_HEAD", 40)) << 20);
    if (head > 0) put(dhead_, head);
    if (list.empty()) return false;
    const int32_t start[2] = {0, (int32_t) list.size()};
    int lo = 0, hi = 0;
    (void) cudaDeviceGetStreamPriorityRange(&lo, &hi);
    const bool ok = cudaMalloc((void**) &df_.list, list.size() * 8) == cudaSuccess && cudaMalloc((void**) &df_.start, 64) == cudaSuccess &&
                    cudaMalloc((void**) &df_.zero, 64) == cudaSuccess && cudaMemcpy(df_.list, list.data(), list.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess &&
                    cudaMemcpy(df_.start, start, sizeof start, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemset(df_.zero, 0, 64) == cudaSuccess &&
                    cudaStreamCreateWithPriority(&df_.loader_cs, cudaStreamNonBlocking, hi) == cudaSuccess &&
                    cudaEventCreateWithFlags(&df_.loader_ev, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata mtp: STRATA_DRAFT_LOADER is off: no memory or no stream for it\n");
        return false;
    }
    std::fprintf(stderr, "strata mtp: STRATA_DRAFT_LOADER=%d: a loader beside each draft step, %.1f MiB of the layer and %.1f of %.1f MiB of its head\n", loader_blocks(),
                 (double) dense / 1048576.0, (double) head / 1048576.0, (double) head_all / 1048576.0);
    return true;
#endif
}

MtpDrafter::DraftLoader::DraftLoader(MtpDrafter& d_, cudaStream_t cs_in, int tier) : d(d_), cs(cs_in) {
    (void) tier;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if (d.df_.loader_state != 1) return;
    if (cudaEventRecord(d.df_.loader_ev, cs) != cudaSuccess || cudaStreamWaitEvent(d.df_.loader_cs, d.df_.loader_ev, 0) != cudaSuccess) return;
    open = true;
    strata::core::sm120_fill::hit(strata::core::sm120_fill::kL2Loader);
    strata::kernels::l2_loader(d.df_.list, d.df_.start, 1, d.df_.zero, loader_blocks(), d.df_.loader_cs);
#endif
}
MtpDrafter::DraftLoader::~DraftLoader() {   // CUDA refuses a capture with a branch left open; the hints are out long before the step ends
    if (!open) return;
    (void) cudaEventRecord(d.df_.loader_ev, d.df_.loader_cs);
    (void) cudaStreamWaitEvent(cs, d.df_.loader_ev, 0);
}

bool MtpDrafter::draft_fuse_takes(int T, bool coupled) const {
    return df_.state == 1 && !coupled && T >= 1 && T <= strata::kernels::kDraftFuseMaxT && !dual_stream_active() && !top2_env() && !top4_on_ && window_R_ != nullptr;
}

bool MtpDrafter::record_round_fused(int T, cudaStream_t cs, std::string& err) { return record_layer_fused(T, 0, 2 * max_t_ - 1, 0, cs, err); }
bool MtpDrafter::record_step_fused(int j, cudaStream_t cs, std::string& err) {
    const int row = max_t_ + j - 1;
    return record_layer_fused(1, row, row, j, cs, err);
}

// The whole step: T catch-up rows at step rows row0.. (their K/V), then the layer's rest for one row at step row rest_row, the head, draft j.
// j == 0: the inputs are the host's (tokens, the check's residual rows); later steps take the token and the residual the step before left in tok_ / R_.
bool MtpDrafter::record_layer_fused(int T, int row0, int rest_row, int j, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    if (!decode_ready(err)) return false;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HCN = HC * N, K = ss_->k;
    const PdlOn linked;
    const bool joined = joined_products();
    static const int attn_blocks = std::max(2, env_int("STRATA_DRAFT_ATTN_BLOCKS", 256));
    int ty = 0;
    auto w8 = [&](const char* name) { return wq(name, ty); };
    try {
        const bool round = j == 0;
        const NativeEmbed* ne = native_embed();
        // ---- the inputs, both projections and their sum
        DraftFront f;
        f.table = (const uint16_t*) ne->dev_table();
        f.row_bytes = ne->row_bytes();
        f.tok = round ? m_tok_ : tok_;
        f.g_emb = f32("pre_fc_norm_embedding.weight");
        f.g_hid = f32("pre_fc_norm_hidden.weight");
        f.R = round ? window_R_ : R_;
        f.xq_e = df_.xq_e;
        f.xq_h = df_.xq_h;
        f.n_tok = T;
        f.eps = EPS;
        auto copy = [&](void* dst, const void* src, int64_t words) { f.copy[f.n_copy++] = MappedCopy{dst, src, words}; };
        if (round && cond_all_rows_ && d_cum_ != nullptr && m_gate_ != nullptr) {   // the chain as one graph: every step's records at once
            copy(step_, m_step_, (int64_t) 2 * max_t_ * 4);
            copy(pos_, m_pos_, (int64_t) 2 * max_t_ * NH);
            copy(row_, m_row_, 2);
            copy(d_cum_ + 1, m_gate_, 2);
        } else if (round) {
            copy(step_, m_step_, (int64_t) T * 4);
            copy(pos_, m_pos_, (int64_t) T * NH);
            copy(row_, m_row_, 2);
            copy(step_ + rest_row * 4, m_step_ + rest_row * 4, 4);
            copy(pos_ + rest_row * NH, m_pos_ + rest_row * NH, NH);
        } else if (cond_copy_records_) {
            copy(step_ + row0 * 4, m_step_ + row0 * 4, 4);
            copy(pos_ + row0 * NH, m_pos_ + row0 * NH, NH);
        }
        draft_front(f, cs);
        if (joined) {
            draft_in(w8("fc_embedding.weight"), w8("fc_hidden.weight"), df_.xq_e, df_.xq_h, R_, T, cs);
        } else {
            native_mmvq(8, w8("fc_embedding.weight"), df_.xq_e, e2_, (int) N, (int) N, T, cs);
            for (int c0 = 0; c0 < T * HC; c0 += 8)
                native_mmvq(8, w8("fc_hidden.weight"), df_.xq_h + (size_t) c0 * (N / 32) * 36, h2_ + (size_t) c0 * N, (int) N, (int) N, (int) std::min<int64_t>(8, T * HC - c0), cs);
            add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        }

        // ---- the hyper-connection reads: this is the one place that calls them
        struct Hc { const char *norm, *down, *up, *inject; };
        auto hc_read = [&](const Hc& h, int n, bool apply, const float* bo_prev, const float* inj_prev, float* inj_out, float* mixed, uint8_t* q8) {
            FusedGrArgs fa[kDraftFuseMaxT];
            for (int t = 0; t < n; ++t) {
                FusedGrArgs& a = fa[t];
                a.R = R_ + (size_t) t * HCN; a.R_out = R_ + (size_t) t * HCN; a.apply = apply;
                if (apply) { a.bo_prev = bo_prev + t * N; a.inj_prev = inj_prev + t * HC; }
                a.w_norm = f32(h.norm); a.w_down = bf16(h.down); a.w_up = bf16(h.up); a.w_inject = h.inject != nullptr ? bf16(h.inject) : nullptr;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed + t * N;
                a.q8_mixed = q8 + (size_t) t * (N / 32) * 36;
                a.q8_cnt = df_.cnt;
            }
            if (!fused_gr_read_multi(fa, n, xn_, cs)) native_quantize_q8_1(mixed, q8, (int) N, n, cs);
        };
        hc_read({"attn_hyper_connection.hc_norm.weight", "attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.input_mix_weight_up.weight",
                 "attn_hyper_connection.block_inject_weight.weight"}, T, false, nullptr, nullptr, inj_, mixed_, xq_);

        // ---- attention: K and V of every row, Q of the accepted one
        const DraftRows kvq[3] = {{w8("self_attn.k_proj.weight"), kcur_, 512, false}, {w8("self_attn.v_proj.weight"), vcur_, 512, false},
                                  {w8("self_attn.q_proj.weight"), qfull_, 8192, true}};
        if (joined) {
            draft_rows(kvq, 3, xq_, row_, T, cs);
        } else {
            if (!(T >= 2 && native_mmvq_pair(8, kvq[0].w, kvq[1].w, xq_, kcur_, vcur_, (int) N, 512, T, cs))) {
                native_mmvq(8, kvq[0].w, xq_, kcur_, (int) N, 512, T, cs);
                native_mmvq(8, kvq[1].w, xq_, vcur_, (int) N, 512, T, cs);
            }
            if (T > 1) {   // the engine's product takes its activations at a fixed place: the accepted row first (draft_heads copies R_ and inj_ once more, the same values)
                copy_row_to_first(row_, R_, HCN, inj_, HC, mixed_, N, cs);
                native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs);
            }
            native_mmvq(8, kvq[2].w, xq_, qfull_, (int) N, 8192, 1, cs);
        }
        DraftHeads h;
        h.k = kcur_; h.v = vcur_; h.g_k = f32("self_attn.k_norm.weight");
        h.q_full = qfull_; h.g_q = f32("self_attn.q_norm.weight"); h.q = qcur_;
        h.pos_kv = pos_ + row0 * NH; h.pos_q = pos_ + rest_row * NH; h.step = step_ + row0 * 4;
        h.k_q = st_.k_q; h.v_q = st_.v_q; h.k_scale = st_.k_scale; h.v_scale = st_.v_scale; h.table = st_.page_table; h.host = st_.host;
        h.page_size = (int) qsa_shapes(g).page_size; h.n_tok = T; h.eps = EPS;
        h.row = row_; h.R = R_; h.inj = inj_;
        if (!draft_heads_rope(h, rope_scaling(), 64)) { err = "mtp: the rope configuration changed"; return false; }
        draft_heads(h, cs);
        int32_t* const step = step_ + rest_row * 4;
        if (floor_on_ && m_floor_ != nullptr) window_ids_floor(step, 1, window_ > 0 ? (int) window_ : 0x7fffffff, ident_, cap_, m_floor_, cs);
        else if (window_ > 0) window_ids(step, 1, (int) window_, ident_, cap_, cs);
        draft_attn_chunks(qcur_, qsa_attn_pools(st_), ident_, step, cap_, h.page_size, attn_scratch_, attn_blocks, cs);
        draft_merge_gate_q8(attn_scratch_, cap_, step, qfull_, xq_, cs);
        const void* w_o = w8("self_attn.o_proj.weight");
        native_mmvq(8, w_o, xq_, bo_, (int) (NH * g.head_dim), (int) N, 1, cs);
        hc_read({"mlp_hyper_connection.hc_norm.weight", "mlp_hyper_connection.input_mix_weight_down.weight", "mlp_hyper_connection.input_mix_weight_up.weight",
                 "mlp_hyper_connection.block_inject_weight.weight"}, 1, true, bo_, inj_, inj2_, mixed_, hit_xq_);

        // ---- the experts, the shared one beside them
        if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        const DraftRows gu[2] = {{w8("mlp.shared_expert.gate_proj.weight"), df_.sh_gate, 512, false}, {w8("mlp.shared_expert.up_proj.weight"), df_.sh_up, 512, false}};
        if (joined) draft_rows(gu, 2, hit_xq_, row_, 1, side_);
        else for (const DraftRows& m : gu) native_mmvq(8, m.w, hit_xq_, m.y, (int) N, m.n_out, 1, side_);
        draft_shared_mid(df_.sh_gate, df_.sh_up, df_.sh_hq, mixed_, bf16("mlp.shared_expert_gate.weight"), df_.sh_g, side_);
        draft_shared_down(w8("mlp.shared_expert.down_proj.weight"), df_.sh_hq, df_.sh_g, shared_, side_);
        if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        const uint16_t* w_router = bf16("mlp.gate.weight");
        if (route_mode() == 2) bf16_gemv_fp32_mmvf_multi(mixed_, N, w_router, logits_, g.n_expert, (int) N, (int) g.n_expert, 1, cs);
        draft_route(route_mode(), mixed_, w_router, logits_, ids_, w_, experts_, (int64_t) expert_layout_.bytes, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, K, K, hit_xq_, hit_scratch_, parts_, cs);
        if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        native_moe_combine(parts_, w_, shared_, y_, N, K, cs);

        // ---- the final mixer (with the experts' write folded in), the head, the choice
        hc_read({"hyper_connection_mixer.hc_norm.weight", "hyper_connection_mixer.input_mix_weight_down.weight", "hyper_connection_mixer.input_mix_weight_up.weight", nullptr}, 1,
                true, y_, inj2_, dummy_inj_, sample_, xq_);
        const bool sub = dhead_ != nullptr;
        const int nv = (int) (sub ? active_dvocab(tier_rec_) : n_vocab_);
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N, nv, 1, cs);
        draft_pick(head_logits_, nv, sub ? dvocab_ : nullptr, out_ids_, probs_, tok_, m_out_, j, m_prob_, cond_tail_.handle != 0ull ? &cond_tail_ : nullptr, cs);
        if (cond_tail_.handle != 0ull) cond_gate_fused_ = true;
        if (force_on_) force_token(tok_, m_force_, j, cs);
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kDraftFuse);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace strata::core
