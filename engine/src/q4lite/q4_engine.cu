// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_loop.hpp"
#include "q4_hc.hpp"
#include "q4_moe.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/ngram.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {
bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
    bool tc = false;          // tensor-core grouped kernels for batches of >= tc_min_n tokens
    int tc_min_n = 64, tc_mode = 0;
    unsigned tc_mask = 0;     // the expert codes of the model
};
// the codes of the loaded experts: the tensor-core kernels have codes 1 and 3..8 (code 2, or no experts loaded yet: the scalar grouped kernels)
bool tc_codes_ok(const GpuModel& m, MoeScratch& ms) {
    unsigned mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    ms.tc_mask = mask;
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8))) == 0;
}
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s,
                const uint8_t* const* slab = nullptr) {
    const Q4Cfg& c = m.cfg;
    const uint8_t* const* sp = slab ? slab : m.d_slab_ptrs;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    static const bool use_fused = std::getenv("STRATA_Q4_FUSED") != nullptr;   // the three-kernel chain is faster at N = 1 (KEXP: 33-43 us vs 52-58 us)
    if (use_fused && N == 1 && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, sp, s);
    } else if (ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
        gpu::grouped_tc_route(ms.gw, d_idx, P, s);
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, sp, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, sp);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, sp);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, sp);
    }
}
}  // namespace

struct Q4Stage::Impl {
    cudaStream_t s = nullptr, s2 = nullptr;   // s2: the shared expert runs beside the router and the routed experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::unique_ptr<Mixers> mix;
    std::unique_ptr<LoopAdapter> loop;   // opt.loop_passes >= 2
    bool loop_bypass = false;            // set_loop_bypass: the stock single pass
    float *loop_anchor = nullptr, *loop_mprev = nullptr;   // [max_tokens, hc*D]: the core's input state, the previous pass's exit state
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    std::vector<int32_t> ids_hist;     // all tokens fed so far (PLE needs only the last two; kept for debugging)
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    int* d_argmax = nullptr;
    float* ple_snap = nullptr;         // speculative window: PLE conv history before the window
    int32_t ple_ctx_save[2] = {0, 0};
    int spec_pos0 = 0, spec_n = 0;
    bool spec_open = false;
    std::vector<int> spec_ids;
    // graph-based speculative windows (spec_launch): one verify graph and one commit graph per window size n = 2..16
    int* d_keep = nullptr;             // device: the accepted count of the last window
    int* d_p0 = nullptr;               // device: the position of the window's first token
    int h_p0 = 0;
    bool win_req = false, win_mode = false;
    int win_state[17] = {0};           // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    cudaGraphExec_t gwin[17] = {nullptr}, gcom[17] = {nullptr};
    int win_start_ctx[2] = {0, 0};
    // sampling windows (host accept): the verify graph without the accept kernel, the commit launched later with the host's keep
    bool win_sample = false;
    int win_n = 0;
    int win_stateS[17] = {0}, win_stateCS[17] = {0};
    cudaGraphExec_t gwinS[17] = {nullptr}, gcomS[17] = {nullptr};
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    // embed_tokens on the host (12 GB cards): the S8_K rows of the N tokens are copied to d_embrows, embed_s8k then reads them with the ids 0..N-1 (d_iota)
    uint8_t *d_embrows = nullptr, *h_embstage = nullptr;
    cudaEvent_t ev_emb = nullptr;      // q4dev: the last copy out of h_embstage (a pipelined chunk must not refill it before)
    // q4dev: pinned staging of the ids and the PLE rows (a copy from pageable memory waits for the whole stream first, which would serialise the pipelined stages)
    int* ids_pin[2] = {nullptr, nullptr};
    float* ple_pin[2] = {nullptr, nullptr};
    cudaEvent_t ev_in[2] = {nullptr, nullptr};
    int in_turn = 0;
    int* d_iota = nullptr;
    size_t embrow_bytes = 0;
    MoeScratch moe;
    unsigned int* rctr = nullptr;   // the fused router's ticket counter
    bool graphs = true, graph_ready = false, gdn_pos_dirty = false, has_ple = false;
    std::vector<cudaGraphExec_t> gexec;   // decode graphs: one per segment between two eager points
    // q4dev: the prefill stager.  For a forward() of at least pf_min tokens the experts of a layer that live in pinned host memory are copied by DMA (copy stream pf_cs) into one
    // of two VRAM buffers, one layer ahead of the MoE that reads them; that layer's MoE kernels get a per-layer slab table pointing at the copies.  Each host expert then crosses
    // PCIe once per chunk instead of once per token tile of the zero-copy kernels.  Experts beyond a buffer's capacity stay zero-copy.  STRATA_Q4_PF_STAGE_MIN=0: off.
    int pf_min = 256;
    bool pf_on = true, pf_active = false;
    cudaStream_t pf_cs = nullptr;
    uint8_t* pf_buf[2] = {nullptr, nullptr};
    size_t pf_cap = 0;
    const uint8_t** pf_htab = nullptr;   // pinned [n_layers][n_exp]
    const uint8_t** pf_dtab = nullptr;   // device [n_layers][n_exp]
    cudaEvent_t pf_ready[2] = {nullptr, nullptr}, pf_done[2] = {nullptr, nullptr};
    double pf_bytes = 0, pf_fwd = 0;     // statistics: bytes staged, staged forwards
    std::vector<float> ple_host;
    std::vector<uint32_t> ple_rows;
    // the PLE rows of the NEXT prefill chunk, gathered on the host while the GPU runs this one (hint_next): valid for exactly these ids and this context
    std::vector<int32_t> hint, pre_ids;
    std::vector<float> pre_host;
    std::vector<uint32_t> pre_rows;
    int32_t pre_ctx[2] = {0, 0};
    bool pre_valid = false;
    int V = 0;
};

Q4Stage::Q4Stage() : p_(new Impl) {}
Q4Stage::~Q4Stage() { destroy(); }

bool Q4Stage::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
    if (opt.layer_end < 0 || opt.layer_end > model.cfg.n_layers) opt.layer_end = model.cfg.n_layers;   // q4dev layer split
    if (opt.layer_begin < 0 || opt.layer_begin >= opt.layer_end) { err = "engine: bad layer range"; return false; }
    if (opt.loop_passes >= 2 && (opt.layer_begin != 0 || opt.layer_end != model.cfg.n_layers)) { err = "engine: the Loop does not run on a layer split"; return false; }
    auto env_int = [](const char* name, int dflt) { const char* e = std::getenv(name); return e && e[0] ? std::atoi(e) : dflt; };
#if defined(STRATA_USE_HIP)
    constexpr int kTcDefault = 0;   // the HIP tensor-core paths are Ling's (gemv_sk g_tc_min_n), not these kernels
#else
    constexpr int kTcDefault = 1;   // CUDA sm_70+: tensor-core prefill is the default (STRATA_Q4_TC_MIN_N=0 / STRATA_Q4_MOE_TC=0 turn it off)
#endif
    if (opt.tc_min_n < 0) opt.tc_min_n = kTcDefault ? env_int("STRATA_Q4_TC_MIN_N", 32) : 0;
    if (opt.tc_mode < 0) opt.tc_mode = env_int("STRATA_Q4_TC_MODE", 0);
#if defined(STRATA_USE_HIP)
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", 1);   // HIP: the WMMA grouped experts are on by default (gfx11 / gfx12, golden unchanged); STRATA_Q4_MOE_TC=0 turns them off
#else
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", kTcDefault);
#endif
    gpu::g_dense_tc_min_n = opt.tc_min_n;   // process-wide switch of the dense projections (q4_model.hpp gemv_dense): batches with N >= tc_min_n go to the tensor-core GEMM
    gpu::g_dense_tc_mode = opt.tc_mode;
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
#if defined(STRATA_USE_HIP)
    {   // AMD wave32 WMMA (gfx11 / gfx12): the trunk projections of prompt batches go through Ling's WMMA GEMM (exact integer weights, group-scaled hi/lo activations, tc mode 2), as the Ling engine's defaults do;
        // other AMD targets (RDNA2) keep the dp4a / float GEMV.  STRATA_Q4_TC_MIN_N=0 turns it off, n > 0 sets the batch size from which it is used.
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0)) {
            const char* e = std::getenv("STRATA_Q4_TC_MIN_N");
            ling32::gpu::g_tc_min_n = e ? std::atoi(e) : 16;
            ling32::gpu::g_tc_mode = 2;
            if (std::strncmp(dp.gcnArchName, "gfx12", 5) == 0) {
                if (ling32::gpu::g_w2_nt == 0) ling32::gpu::g_w2_nt = 4;
                if (ling32::gpu::g_w2_etn == 0) ling32::gpu::g_w2_etn = 2;
                if (ling32::gpu::g_w2_pack < 0) ling32::gpu::g_w2_pack = 1;
            } else {
                ling32::gpu::g_w2_pack = 0;
            }
        }
    }
#endif
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return false;
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s2, cudaStreamNonBlocking), "stream 2", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_fork, cudaEventDisableTiming), "event", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_join, cudaEventDisableTiming), "event", err))
        return false;
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) && dalloc(&I.hn, M * HD, "hn", err) && dalloc(&I.u, M * HD, "u", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.xr, M * D, "xr", err) && dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
              dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.gu, M * c.top_k * 2 * c.I_moe, "gu", err) && dalloc(&I.act, M * c.top_k * c.I_moe, "act", err) && dalloc(&I.ye, M * c.top_k * D, "ye", err) &&
              dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(opt.logits_rows) * D, "xlast", err) &&
              dalloc(&I.rot, M * HD, "rot", err) && dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err);
    if (!ok) return false;
    for (int b = 0; b < 2; ++b)
        if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.ids_pin[b]), M * sizeof(int)), "pinned ids", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_in[b], cudaEventDisableTiming), "event", err))
            return false;
    if (model.h_embed) {
        I.embrow_bytes = static_cast<size_t>(D / 256) * 262;
        std::vector<int> iota(M);
        for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int>(i);
        ok = cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embrows), M * I.embrow_bytes), "embed rows", err) && cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage), M * I.embrow_bytes), "embed stage", err) &&
             dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        if (!ok) return false;
    }
    bool has_ple = false;
    for (int il = opt.layer_begin; il < opt.layer_end; ++il) has_ple = has_ple || model.layers[il].ple.present;
    I.has_ple = has_ple;
#if defined(STRATA_USE_HIP)
    // HIP graphs cost more than they save on RDNA (R9700, Compact: 46 tok/s with, 68 without): off unless STRATA_Q4_GRAPH=1
    I.graphs = std::getenv("STRATA_Q4_GRAPH") != nullptr && std::getenv("STRATA_Q4_GRAPH")[0] == '1';
#else
    I.graphs = std::getenv("STRATA_Q4_GRAPH") == nullptr || std::getenv("STRATA_Q4_GRAPH")[0] != '0';
#endif
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) && dalloc(&I.ple_embr, M * pe, "ple_embr", err) && dalloc(&I.ple_key, M * HD, "ple_key", err) && dalloc(&I.ple_kn, M * HD, "ple_kn", err) && dalloc(&I.ple_qn, M * HD, "ple_qn", err) &&
             dalloc(&I.ple_val, M * D, "ple_val", err) && dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
             dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        if (!ok) return false;
        I.ple_host.resize(M * pe);
        for (int b = 0; b < 2; ++b) if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.ple_pin[b]), M * pe * sizeof(float)), "pinned ple", err)) return false;
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.pre_rows.resize(I.ple_rows.size());
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }
    if (!dalloc(&I.d_argmax, static_cast<size_t>(opt.logits_rows), "argmax", err) || !dalloc(&I.d_keep, 8, "keep", err) || !dalloc(&I.d_p0, 8, "p0", err)) return false;
    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return false; }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return false;
    cudaMemset(I.moe.ctr, 0, 32 * sizeof(int));
    if (!dalloc(&I.rctr, 8, "router ctr", err)) return false;
    cudaMemset(I.rctr, 0, 8 * sizeof(unsigned int));
    if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return false; }
    if (opt.moe_tc_min_tokens < 0) opt.moe_tc_min_tokens = env_int("STRATA_Q4_MOE_TC_MIN_N", 64);
    if (opt.moe_tc_mode < 0) opt.moe_tc_mode = env_int("STRATA_Q4_MOE_TC_MODE", 0);
    I.moe.tc_min_n = opt.moe_tc_min_tokens;
    I.moe.tc_mode = opt.moe_tc_mode;
    I.moe.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(opt.device);   // the expert codes are read per call (the experts may be loaded after init)
    if (opt.loop_passes >= 2) {   // the owner's Loop: loaded before the mixers so that they know the core range
        I.loop.reset(new LoopAdapter);
        if (!I.loop->load(opt.loop_file, opt.loop_coda, opt.loop_passes, c.D, c.hc, c.n_layers, opt.max_tokens, opt.device, err)) return false;
        opt.loop_core_start = I.loop->core_start();
        opt.loop_core_end = I.loop->core_end();
        if (!dalloc(&I.loop_anchor, M * HD, "loop anchor", err) || !dalloc(&I.loop_mprev, M * HD, "loop mprev", err)) return false;
        I.graphs = false;   // the decode graphs know nothing of the extra passes
        std::fprintf(stderr, "q4lite: %s\n", I.loop->summary().c_str());
    }
    if (const char* e = std::getenv("STRATA_Q4_PF_STAGE_MIN")) { I.pf_min = std::atoi(e); I.pf_on = I.pf_min > 0; }
    if (I.pf_on) {
        const size_t nt = static_cast<size_t>(c.n_layers) * c.n_exp;
        if (cudaStreamCreateWithFlags(&I.pf_cs, cudaStreamNonBlocking) != cudaSuccess ||
            cudaMallocHost(reinterpret_cast<void**>(&I.pf_htab), nt * sizeof(void*)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&I.pf_dtab), nt * sizeof(void*)) != cudaSuccess) { (void)cudaGetLastError(); I.pf_on = false; }
        for (int b = 0; b < 2 && I.pf_on; ++b)
            if (cudaEventCreateWithFlags(&I.pf_ready[b], cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&I.pf_done[b], cudaEventDisableTiming) != cudaSuccess) I.pf_on = false;
    }
    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return false;
    }
    reset();
    return true;
}

void Q4Stage::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    for (cudaGraphExec_t g : I.gexec) if (g) cudaGraphExecDestroy(g);
    I.gexec.clear();
    for (int n = 0; n < 17; ++n) {
        if (I.gwin[n]) { cudaGraphExecDestroy(I.gwin[n]); I.gwin[n] = nullptr; }
        if (I.gcom[n]) { cudaGraphExecDestroy(I.gcom[n]); I.gcom[n] = nullptr; }
        if (I.gwinS[n]) { cudaGraphExecDestroy(I.gwinS[n]); I.gwinS[n] = nullptr; }
        if (I.gcomS[n]) { cudaGraphExecDestroy(I.gcomS[n]); I.gcomS[n] = nullptr; }
        I.win_state[n] = I.win_stateS[n] = I.win_stateCS[n] = 0;
    }
    if (I.d_keep) { cudaFree(I.d_keep); I.d_keep = nullptr; }
    if (I.d_p0) { cudaFree(I.d_p0); I.d_p0 = nullptr; }
    I.graph_ready = false;
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    if (I.loop) { I.loop->destroy(); I.loop.reset(); }
    if (I.loop_anchor) { cudaFree(I.loop_anchor); I.loop_anchor = nullptr; }
    if (I.loop_mprev) { cudaFree(I.loop_mprev); I.loop_mprev = nullptr; }
    gpu::grouped_free(I.moe.gw);
    gpu::dense_release();
    if (I.pf_cs) { cudaStreamSynchronize(I.pf_cs); cudaStreamDestroy(I.pf_cs); I.pf_cs = nullptr; }
    for (int b = 0; b < 2; ++b) {
        if (I.pf_buf[b]) { cudaFree(I.pf_buf[b]); I.pf_buf[b] = nullptr; }
        if (I.pf_ready[b]) { cudaEventDestroy(I.pf_ready[b]); I.pf_ready[b] = nullptr; }
        if (I.pf_done[b]) { cudaEventDestroy(I.pf_done[b]); I.pf_done[b] = nullptr; }
    }
    if (I.pf_htab) { cudaFreeHost(I.pf_htab); I.pf_htab = nullptr; }
    if (I.pf_dtab) { cudaFree(I.pf_dtab); I.pf_dtab = nullptr; }
    if (I.pf_fwd > 0) std::fprintf(stderr, "q4dev: prefill stager: %.0f staged forwards, %.2f GiB copied\n", I.pf_fwd, I.pf_bytes / 1073741824.0);
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    if (I.rctr) { cudaFree(I.rctr); I.rctr = nullptr; }
    float** fp[] = {&I.h, &I.hn, &I.u, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.act, &I.ye, &I.ple_emb, &I.ple_key, &I.ple_kn, &I.ple_qn, &I.ple_val,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.rot, &I.trot, &I.shr, &I.ple_embr, &I.ple_snap};
    for (float** p : fp) if (*p) { cudaFree(*p); *p = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_embrows) { cudaFree(I.d_embrows); I.d_embrows = nullptr; }
    if (I.d_iota) { cudaFree(I.d_iota); I.d_iota = nullptr; }
    if (I.h_embstage) { cudaFreeHost(I.h_embstage); I.h_embstage = nullptr; }
    if (I.ev_emb) { cudaEventDestroy(I.ev_emb); I.ev_emb = nullptr; }
    for (int b = 0; b < 2; ++b) {
        if (I.ids_pin[b]) { cudaFreeHost(I.ids_pin[b]); I.ids_pin[b] = nullptr; }
        if (I.ple_pin[b]) { cudaFreeHost(I.ple_pin[b]); I.ple_pin[b] = nullptr; }
        if (I.ev_in[b]) { cudaEventDestroy(I.ev_in[b]); I.ev_in[b] = nullptr; }
    }
    if (I.d_argmax) { cudaFree(I.d_argmax); I.d_argmax = nullptr; }
    I.spec_open = false;
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    if (I.s2) { cudaStreamDestroy(I.s2); I.s2 = nullptr; }
    if (I.ev_fork) { cudaEventDestroy(I.ev_fork); I.ev_fork = nullptr; }
    if (I.ev_join) { cudaEventDestroy(I.ev_join); I.ev_join = nullptr; }
    m_ = nullptr;
}

void Q4Stage::set_loop_bypass(bool b) { p_->loop_bypass = b; }
bool Q4Stage::loop_loaded() const { return p_->loop != nullptr; }

void Q4Stage::set_graphs(bool on) { if (p_) p_->graphs = on && p_->graphs; }

void Q4Stage::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.ids_hist.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    I.pre_valid = false;
    I.hint.clear();
    if (I.ple_hist) cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
    if (I.mix) I.mix->reset();
    cudaStreamSynchronize(I.s);
}

// ---- q4dev conversation cache (q4_engine.hpp)
namespace { struct SnapHdr { int32_t magic, pos, ctx0, ctx1; }; constexpr int32_t kSnapMagic = 0x51344453; }   // "SD4Q"
size_t Q4Stage::snap_bytes() const {
    const Q4Cfg& c = m_->cfg;
    return sizeof(SnapHdr) + sizeof(float) * c.hcD() * (c.ple_conv_k - 1) * c.ngram + p_->mix->snap_bytes(pos_, false);
}
bool Q4Stage::snap_save(uint8_t* host, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (I.spec_open || I.win_mode) { err = "snapshot inside a speculative window"; return false; }
    cudaStreamSynchronize(I.s);
    const SnapHdr h{kSnapMagic, pos_, I.ple_ctx[0], I.ple_ctx[1]};
    std::memcpy(host, &h, sizeof h);
    const size_t pb = sizeof(float) * c.hcD() * (c.ple_conv_k - 1) * c.ngram;
    if (I.ple_hist && cudaMemcpyAsync(host + sizeof h, I.ple_hist, pb, cudaMemcpyDeviceToHost, I.s) != cudaSuccess) { err = "snapshot copy (ple)"; return false; }
    if (!I.mix->snap_io(pos_, false, host + sizeof h + pb, true, I.s, err)) return false;
    return cu_ok(cudaStreamSynchronize(I.s), "snapshot save", err);
}
bool Q4Stage::snap_load(const uint8_t* host, int& pos_out, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    SnapHdr h;
    std::memcpy(&h, host, sizeof h);
    if (h.magic != kSnapMagic || h.pos < 0 || h.pos > opt.max_ctx) { err = "snapshot: bad header"; return false; }
    cudaStreamSynchronize(I.s);
    if (opt.kv_elastic && !I.mix->ensure_ctx(h.pos + 1, err)) return false;
    const size_t pb = sizeof(float) * c.hcD() * (c.ple_conv_k - 1) * c.ngram;
    if (I.ple_hist && cudaMemcpyAsync(I.ple_hist, host + sizeof h, pb, cudaMemcpyHostToDevice, I.s) != cudaSuccess) { err = "snapshot copy (ple)"; return false; }
    if (!I.mix->snap_io(h.pos, false, const_cast<uint8_t*>(host) + sizeof h + pb, false, I.s, err)) return false;
    if (!cu_ok(cudaStreamSynchronize(I.s), "snapshot load", err)) return false;
    pos_ = h.pos;
    I.ple_ctx[0] = h.ctx0;
    I.ple_ctx[1] = h.ctx1;
    I.ids_hist.clear();
    I.pre_valid = false;
    I.hint.clear();
    I.gdn_pos_dirty = true;   // the decode graphs read the GDN layers' host position counters: bring them to pos before the next graph step
    I.spec_open = false;
    I.win_mode = false;
    I.win_req = false;
    pos_out = h.pos;
    return true;
}
size_t Q4Stage::kv_bytes(int pos) const { return p_->mix->snap_bytes(pos, true); }
bool Q4Stage::kv_save(int pos, uint8_t* host, std::string& err) {
    Impl& I = *p_;
    cudaStreamSynchronize(I.s);
    if (!I.mix->snap_io(pos, true, host, true, I.s, err)) return false;
    return cu_ok(cudaStreamSynchronize(I.s), "kv save", err);
}
bool Q4Stage::kv_load(int pos, const uint8_t* host, std::string& err) {
    Impl& I = *p_;
    cudaStreamSynchronize(I.s);
    if (opt.kv_elastic && !I.mix->ensure_ctx(pos + 1, err)) return false;
    if (!I.mix->snap_io(pos, true, const_cast<uint8_t*>(host), false, I.s, err)) return false;
    return cu_ok(cudaStreamSynchronize(I.s), "kv load", err);
}

void Q4Stage::hint_next(const int* ids, int n) {
    if (!p_) return;
    if (ids && n > 0) p_->hint.assign(ids, ids + n);
    else p_->hint.clear();
}

std::string Q4Stage::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls\n", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Stage::last_streams(std::vector<float>& out, int rows, std::string& err) {
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    return cu_ok(cudaMemcpy(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "streams D2H", err);
}

bool Q4Stage::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (pos_ + N > opt.max_ctx) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }
    if (opt.kv_elastic && !I.mix->ensure_ctx(pos_ + N, err)) return false;   // Q4-ELASTIC: map the KV chunks this call needs (the expert tier gives them up)
    if (n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits too large"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        cudaStreamSynchronize(s);
        std::vector<float> v(static_cast<size_t>(N) * width);
        cudaMemcpy(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        cudaStreamSynchronize(s);
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++prof_calls_;
    const int L0 = opt.layer_begin, L1 = opt.layer_end;          // q4dev layer split: this stage's layers
    const bool st_first = L0 == 0, st_last = L1 == c.n_layers;
    if (!st_last && n_logits > 0) { err = "forward: only the last stage returns logits"; return false; }
    if (st_first && !m_->embed.p && !m_->h_embed) { err = "embed_tokens is neither on the device nor on the host"; return false; }
    const int turn = I.in_turn;   // q4dev: pinned inputs of this call (the buffer of this turn was last read two calls ago)
    I.in_turn ^= 1;
    cudaEventSynchronize(I.ev_in[turn]);
    std::memcpy(I.ids_pin[turn], ids, static_cast<size_t>(N) * sizeof(int));
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, I.ids_pin[turn], N * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
    if (st_first && !m_->embed.p) {   // host-resident embedding table: gather the rows of the N tokens
        if (I.ev_emb) cudaEventSynchronize(I.ev_emb);   // q4dev: the previous chunk's rows have left the buffer
        else cudaEventCreateWithFlags(&I.ev_emb, cudaEventDisableTiming);
        for (int i = 0; i < N; ++i) {
            if (ids[i] < 0 || ids[i] >= c.V) { err = "forward: token id out of range"; return false; }
            std::memcpy(I.h_embstage + static_cast<size_t>(i) * I.embrow_bytes, m_->h_embed + static_cast<size_t>(ids[i]) * I.embrow_bytes, I.embrow_bytes);
        }
        if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
        cudaEventRecord(I.ev_emb, s);
    }

    // ---- the pieces of a forward pass: every one is plain kernel launches (no host work, no sync), so a run of them can be captured into a CUDA graph
    auto f_embed = [&](cudaStream_t st) {
        if (!st_first) return;   // a later stage: the previous one's streams are in I.h already
        if (m_->embed.p) L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, st);
        else L::embed_s8k(I.d_embrows, D, I.d_iota, N, I.x, st);
        L::fwht128(I.x, I.xr, N, D, st);   // the embedding rows are stored in the FWHT-128 domain
        gpu::hc_repeat(I.xr, N, c.hc, D, I.h, st);
    };
    // hyper-connection read: h -> x (the mixed input of the sub-layer) and raw (the inject weights); optionally xr = fwht128(x)
    static const bool no_fuse = std::getenv("STRATA_Q4_NOFUSE") != nullptr;
    auto f_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
        if (!no_fuse && hw.down.qp && hw.up.qp && (!hw.inject.p || hw.inject.qp) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N)) {
            gpu::hc_read_fused(I.h, hw.norm, hw.down.qp, hw.down.ep, hw.up.qp, hw.up.ep, hw.inject.p ? hw.inject.qp : nullptr, hw.inject.p ? hw.inject.ep : nullptr, c.hc, D, c.hc_rank, c.eps, N, I.hn,
                               I.rot, I.t, I.raw, I.x, st);
        } else {
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, st);
            L::fwht128(I.hn, I.rot, N, HD, st);
            gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, st);
            L::fwht128(I.t, I.trot, N, c.hc_rank, st);
            gemv_dense(hw.up, I.trot, N, I.u, HD, st);
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
            if (hw.inject.p) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
        }
        if (want_xr) L::fwht128(I.x, I.xr, N, D, st);
    };
    auto f_inject = [&](cudaStream_t st) { gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st); };
    std::string stage_err;   // the SSD tier's failure (f_moe cannot return one)
    // ---- q4dev prefill stager (see Impl): layer il's host experts into buffer il & 1 on the copy stream, its table, then the ready event
    const size_t pf_align = 16384;
    auto pf_issue = [&](int il) {
        const int b = il & 1;
        cudaStreamWaitEvent(I.pf_cs, I.pf_done[b], 0);   // the MoE that read this buffer last (layer il - 2) has finished
        const uint8_t** ht = I.pf_htab + static_cast<size_t>(il) * c.n_exp;
        size_t off = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const size_t k = static_cast<size_t>(il) * c.n_exp + e;
            const uint8_t* src = m_->h_slab_ptrs[k];
            ht[e] = src;
            if (m_->expert_in_vram[k] || !src) continue;
            const size_t nb = m_->experts[k].body_bytes;
            if (off + nb > I.pf_cap) continue;          // over capacity: stays zero-copy
            cudaMemcpyAsync(I.pf_buf[b] + off, src, nb, cudaMemcpyHostToDevice, I.pf_cs);
            ht[e] = I.pf_buf[b] + off;
            off += (nb + pf_align - 1) / pf_align * pf_align;
            I.pf_bytes += static_cast<double>(nb);
        }
        cudaMemcpyAsync(I.pf_dtab + static_cast<size_t>(il) * c.n_exp, ht, c.n_exp * sizeof(void*), cudaMemcpyHostToDevice, I.pf_cs);
        cudaEventRecord(I.pf_ready[b], I.pf_cs);
    };
    I.pf_active = false;
    if (I.pf_on && N >= I.pf_min && m_->h_slab_ptrs && m_->experts_host > 0 && !m_->stager && !(I.loop && !I.loop_bypass) && !opt.capture) {
        if (!I.pf_buf[0]) {   // first staged forward (the serve warm-up): two buffers of the largest per-layer host share at this moment (the most host experts there will be)
            size_t cap = 0;
            for (int il = L0; il < L1; ++il) {
                size_t lb = 0;
                for (int e = 0; e < c.n_exp; ++e) {
                    const size_t k = static_cast<size_t>(il) * c.n_exp + e;
                    if (!m_->expert_in_vram[k]) lb += (m_->experts[k].body_bytes + pf_align - 1) / pf_align * pf_align;
                }
                cap = std::max(cap, lb);
            }
            {   // q4dev: at most 160 MiB per buffer by default (STRATA_Q4_PF_STAGE_MIB): beyond it the experts stay zero-copy, the VRAM stays with the experts
                const char* e = std::getenv("STRATA_Q4_PF_STAGE_MIB");
                cap = std::min(cap, static_cast<size_t>(e ? std::atoll(e) : 160) << 20);
            }
            if (cap == 0 || cudaMalloc(reinterpret_cast<void**>(&I.pf_buf[0]), cap) != cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&I.pf_buf[1]), cap) != cudaSuccess) {
                (void)cudaGetLastError();
                if (I.pf_buf[0]) { cudaFree(I.pf_buf[0]); I.pf_buf[0] = nullptr; }
                I.pf_on = false;
                std::fprintf(stderr, "q4dev: prefill stager off (no room for 2 x %.0f MiB)\n", cap / 1048576.0);
            } else {
                I.pf_cap = cap;
                std::fprintf(stderr, "q4dev: prefill stager on: 2 x %.0f MiB staging buffers, from %d tokens per forward\n", cap / 1048576.0, I.pf_min);
            }
        }
        if (I.pf_on) {
            I.pf_active = true;
            I.pf_fwd += 1;
            cudaStreamSynchronize(I.pf_cs);   // the previous forward's tables are copied: they may be rewritten now
            cudaEventRecord(I.pf_done[0], s);  // the copies wait for everything before this forward (the buffers' last readers)
            cudaEventRecord(I.pf_done[1], s);
            pf_issue(L0);
        }
    }
    auto f_moe = [&](int il, cudaStream_t st) {
        const MoeLayer& e = m_->layers[il].moe;
        L::fwht128(I.x, I.xr, N, D, st);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
        // the shared expert on a second stream (fork / join with events: also inside a captured graph) beside the router and the routed experts
        const bool two = !opt.profile && I.s2 && !std::getenv("STRATA_Q4_ONE_STREAM");
        cudaStream_t s2 = two ? I.s2 : st;
        if (two) { cudaEventRecord(I.ev_fork, st); cudaStreamWaitEvent(s2, I.ev_fork, 0); }
        const bool sh_tc = N > 1 && gpu::g_dense_tc_min_n > 0 && N >= gpu::g_dense_tc_min_n && gpu::dense_gemm(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, I.xr, N, I.sh_a, c.I_shared, s2) &&
                           gpu::dense_gemm(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, I.xr, N, I.shr, c.I_shared, s2);
        if (sh_tc) gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);   // prefill batches: two tensor-core GEMMs + the SwiGLU
        else L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s2);
        L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
        gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, s2);
        const bool fused_router = !std::getenv("STRATA_Q4_NOFUSE") && gpu::router_fused_ok(c.n_exp, D, c.top_k, N);
        if (!fused_router) L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s2);   // BF16 tensors are plain (unrotated x)
        if (two) cudaEventRecord(I.ev_join, s2);
        if (fused_router) {
            gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st);   // router + shared-expert gate dot + softmax/top-k in one launch
        } else {
            L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
            gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
        }
        if (opt.profile) sec("router_shared");
        if (m_->stager && !m_->stager->stage(il, N * c.top_k, I.ridx, st, stage_err) && stage_err.empty()) stage_err = "expert staging failed";   // the SSD tier: the selected experts become addressable
        if (I.pf_active) {
            if (il + 1 < L1) pf_issue(il + 1);   // the next layer's copies run beside this layer's MoE (the other buffer)
            cudaStreamWaitEvent(st, I.pf_ready[il & 1], 0);
            moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, I.pf_dtab);
            cudaEventRecord(I.pf_done[il & 1], st);
        } else
        moe_routed(*m_, I.moe, opt.moe_tc_min_n, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st);
        if (opt.profile) sec("moe_routed");
        if (two) cudaStreamWaitEvent(st, I.ev_join, 0);
        gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
    };
    auto f_final = [&](cudaStream_t st) {
        if (!st_last) return;
        f_hc_read(m_->mixer, false, st);
        if (n_logits > 0) {
            const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
            L::fwht128(xl, I.xlast, n_logits, D, st);
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
        }
    };
    // PLE: host hash + SSD gather + upload (eager), then kernels
    auto e_ple_gather = [&](bool& ok) {
        if (I.pre_valid && static_cast<int>(I.pre_ids.size()) == N && std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) && I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1]) {
            I.ple_host.swap(I.pre_host);   // gathered during the previous chunk
        } else {
            I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_host.data(), err)) { err = "PLE gather: " + err; ok = false; return; }
        }
        I.pre_valid = false;
        std::memcpy(I.ple_pin[turn], I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float));
        if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_pin[turn], static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) { ok = false; return; }
    };
    auto f_ple = [&](int il, cudaStream_t st) {
        const Layer& Ly = m_->layers[il];
        L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
        gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
        gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
        gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
        gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
        gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
        gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, st);
        if (I.win_mode) gpu::ple_conv_only(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, N, HD, c.ple_conv_k, c.ngram, st);   // a verify window leaves the history to ple_hist_commit
        else gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, st);
    };

    if (I.ple && I.has_ple) {
        bool pok = true;
        e_ple_gather(pok);
        if (!pok) return false;
    }
    cudaEventRecord(I.ev_in[turn], s);   // q4dev: this turn's pinned inputs are on the card once the stream gets here
    if (I.win_req) {
        // ---- graph-based verify window (spec_launch): embed -> layers (window mixers: state untouched) -> head -> argmax -> accept (device keep), then the commit graph.
        // The first window of each size runs eagerly (kernel warm-up), the second one captures the two graphs, later ones launch them.  No host sync here.
        I.win_req = false;
        const bool verify_only = I.win_sample || !st_last;   // q4dev: a stage before the last runs the verify only (its commit waits for the last stage's count: commit_launch)
        if (!I.mix->window_graph_ok(N)) { err = "window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 16 || n_logits != (st_last ? N : 0)) { err = "window: N must be 2..16 with logits for every row"; return false; }
        I.h_p0 = pos_;
        if (!cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "p0 H2D", err)) return false;
        if (!I.mix->set_window_pos(pos_, N, s, err)) return false;
        I.win_mode = true;
        auto body_verify = [&](cudaStream_t st) -> bool {
            f_embed(st);
            for (int il = L0; il < L1; ++il) {
                const Layer& Ly = m_->layers[il];
                if (Ly.ple.present && I.ple) f_ple(il, st);
                f_hc_read(Ly.hc_attn, true, st);
                if (Ly.is_full ? !I.mix->attn_window(il, I.x, I.xr, N, I.y, st, err) : !I.mix->gdn_window(il, I.x, I.xr, N, I.y, st, err)) return false;
                f_inject(st);
                f_hc_read(Ly.hc_mlp, false, st);
                f_moe(il, st);
                if (!stage_err.empty()) { err = stage_err; return false; }
                f_inject(st);
            }
            f_final(st);
            if (!verify_only) {   // greedy window: the argmax of every row and the accepted count on the device; a sampling window leaves the logits to the host
                L::argmax_rows(I.lg, N, c.V, I.d_argmax, st);
                gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
            }
            return true;
        };
        auto body_commit = [&](cudaStream_t st) -> bool {
            if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
            if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            return true;
        };
        auto capture_graph = [&](cudaGraphExec_t& ge, const std::function<bool(cudaStream_t)>& body) -> bool {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "window graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("window graph end: ") + cudaGetErrorString(e); return false; }
            e = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { err = std::string("window graph instantiate: ") + cudaGetErrorString(e); return false; }
            return true;
        };
        bool ok = true;
        I.win_n = N;
        if (verify_only) {
            if (I.win_stateS[N] == 0 || !I.graphs) {
                ok = body_verify(s);
                if (ok && I.graphs) I.win_stateS[N] = 1;
            } else {
                if (I.win_stateS[N] == 1) {
                    ok = capture_graph(I.gwinS[N], body_verify);
                    if (ok) I.win_stateS[N] = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(I.gwinS[N], s), "window graph launch", err);
            }
        } else if (I.win_state[N] == 0 || !I.graphs) {
            ok = body_verify(s) && body_commit(s);
            if (ok && I.graphs) I.win_state[N] = 1;
        } else {
            if (I.win_state[N] == 1) {
                ok = capture_graph(I.gwin[N], body_verify) && capture_graph(I.gcom[N], body_commit);
                if (ok) I.win_state[N] = 2;
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin[N], s), "window graph launch", err) && cu_ok(cudaGraphLaunch(I.gcom[N], s), "commit graph launch", err);
        }
        I.win_mode = false;
        return ok;
    }
    const bool graphs = I.graphs && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager;   // the SSD tier syncs the stream at every MoE layer
    if (graphs) {
        // ---- decode with CUDA graphs: the GDN / MoE / hyper-connection work between two eager points (the PLE gather, an attention mixer) is one captured graph
        if (I.gdn_pos_dirty || !I.graph_ready) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
        int seg = 0;
        bool ok = true;
        auto run_seg = [&](const std::function<bool(cudaStream_t)>& body) -> bool {
            if (static_cast<int>(I.gexec.size()) <= seg) I.gexec.resize(seg + 1, nullptr);
            if (!I.gexec[seg]) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "graph begin", err)) return false;
                const bool bok = body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("graph end: ") + cudaGetErrorString(e); return false; }
                e = cudaGraphInstantiate(&I.gexec[seg], g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { err = std::string("graph instantiate: ") + cudaGetErrorString(e); return false; }
            }
            ++seg;
            return cu_ok(cudaGraphLaunch(I.gexec[seg - 1], s), "graph launch", err);
        };
        // the sequence of segments is the same for every token: each begins where the previous eager point ended
        bool first = true;   // the first segment starts with the embedding
        auto seg_begin_layer = [&](int il) {};
        (void)seg_begin_layer;
        // attention layers inside the graph (device-side position, constant-grid kernels) when the mixers support it: the only eager point left is the PLE gather
        const bool attn_in_graph = I.mix->decode_graph_ok() && !std::getenv("STRATA_Q4_ATTN_EAGER");
        if (attn_in_graph && !I.mix->set_decode_pos(pos_, s, err)) return false;
        int il = L0;
        bool carry_sub1 = false;   // layer il's attention mixer has just run eagerly: its inject and the mlp half come first in the next segment
        while (il < L1 && ok) {
            const bool is_ple = m_->layers[il].ple.present && I.ple && !(il == 0 && false);
            // one segment: [embed] [ple] ... layers ... up to (and including) the hc read of the next attention layer, or the end
            const int il0 = il;
            const bool carry = carry_sub1;
            const bool first_here = first;
            int stop_attn = -1;   // the attention layer that ends this segment
            std::vector<int> layers_here;
            for (int l = il; l < L1; ++l) {
                layers_here.push_back(l);
                if (!attn_in_graph && m_->layers[l].is_full && !(l == il && carry)) { stop_attn = l; break; }
                if (l + 1 < L1 && m_->layers[l + 1].ple.present && I.ple) break;   // the next layer needs a PLE gather first
            }
            ok = run_seg([&](cudaStream_t st) -> bool {
                if (first_here) f_embed(st);
                if (is_ple) f_ple(il0, st);
                for (size_t k = 0; k < layers_here.size(); ++k) {
                    const int l = layers_here[k];
                    const Layer& Ly = m_->layers[l];
                    if (!(k == 0 && carry)) {
                        f_hc_read(Ly.hc_attn, true, st);
                        if (Ly.is_full) {
                            if (!attn_in_graph) break;   // the segment ends before the attention mixer
                            if (!I.mix->attn_decode(l, I.x, I.xr, I.y, st, err)) return false;
                        } else if (!I.mix->gdn(l, I.x, I.xr, N, pos_, I.y, st, err)) {
                            return false;
                        }
                    }
                    f_inject(st);
                    f_hc_read(Ly.hc_mlp, false, st);
                    f_moe(l, st);
                    f_inject(st);
                }
                if (stop_attn < 0 && layers_here.back() + 1 == L1) f_final(st);
                return true;
            });
            first = false;
            if (!ok) return false;
            if (stop_attn >= 0) {
                // eager attention mixer (position-dependent host arguments), then the next segment carries on with its inject
                if (!I.mix->attn(stop_attn, I.x, I.xr, N, pos_, I.y, s, err)) return false;
                carry_sub1 = true;
                il = stop_attn;
            } else {
                carry_sub1 = false;
                il = layers_here.back() + 1;
            }
        }
        if (!ok) return false;
        if (n_logits > 0 && logits) {
            logits->resize(static_cast<size_t>(n_logits) * c.V);
            if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (n_logits > 0 && argmax_out) {
            L::argmax_rows(I.lg, n_logits, c.V, I.d_argmax, s);
            if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        I.graph_ready = true;
        I.gdn_pos_dirty = true;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- generic path (prefill, verify batches, capture, profile)
    if (I.gdn_pos_dirty) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
    f_embed(s);
    capture(-1, "embed", I.x, D);
    sec("embed");
    const bool loop_run = I.loop != nullptr && !I.loop_bypass;
    int loop_pass = 0;   // the core pass the layer body runs for (0 = stock; the owner's Loop adds LoRAs on the passes >= 1 and on the coda)
    auto run_layer = [&](int il) -> bool {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        if (Ly.ple.present && I.ple) {
            f_ple(il, s);
            capture(il, "after_ple", I.h, HD);
        }
        sec("ple");
        f_hc_read(Ly.hc_attn, true, s);
        sec("hc_pre");
        capture(il, "attn_x", I.x, D);
        const bool okm = Ly.is_full ? I.mix->attn(il, I.x, I.xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, I.xr, N, pos_, I.y, s, err);
        if (!okm) return false;
        if (loop_run) I.loop->lora_add(0, loop_pass, il, I.x, I.y, N, s);   // the owner's Loop: attn LoRA on the token mixer's output
        capture(il, "mixer_y", I.y, D);
        sec(Ly.is_full ? "attn" : "gdn");
        f_inject(s);
        capture(il, "h_attn", I.h, HD);
        f_hc_read(Ly.hc_mlp, false, s);
        sec("hc_pre");
        capture(il, "mlp_x", I.x, D);
        f_moe(il, s);
        if (!stage_err.empty()) { err = stage_err; return false; }
        if (loop_run) I.loop->lora_add(1, loop_pass, il, I.x, I.y, N, s);   // mlp LoRA on the MoE block's output
        if (opt.capture) {
            capture(il, "moe_y", I.y, D);
            cudaStreamSynchronize(s);
            std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
            std::vector<float> rwv(ri.size());
            cudaMemcpy(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost);
            std::vector<float> rf(ri.begin(), ri.end());
            cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
            cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
        }
        f_inject(s);
        capture(il, "h_out", I.h, HD);
        return true;
    };
    if (!loop_run) {
        for (int il = L0; il < L1; ++il)
            if (!run_layer(il)) return false;
    } else {
        // the owner's Loop (q4_loop.hpp): the stock pass over the prelude and the core, T - 1 extra core passes from the core's input state, then the coda
        LoopAdapter& LA = *I.loop;
        const size_t hb = static_cast<size_t>(N) * HD * sizeof(float);
        LA.set_flags(ids, N, pos_, s);
        for (int il = 0; il < LA.core_end(); ++il) {
            if (!run_layer(il)) return false;
            if (il == LA.core_start() - 1) cudaMemcpyAsync(I.loop_anchor, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        for (int p = 1; p < LA.passes(); ++p) {
            loop_pass = p;
            I.mix->set_pass(p);
            cudaMemcpyAsync(I.h, I.loop_anchor, hb, cudaMemcpyDeviceToDevice, s);
            for (int il = LA.core_start(); il < LA.core_end(); ++il) {
                LA.mixer(il, I.h, I.loop_mprev, N, s);
                if (!run_layer(il)) { I.mix->set_pass(0); return false; }
            }
            cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s);
        }
        loop_pass = 0;
        I.mix->set_pass(0);
        for (int il = LA.core_end(); il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    }
    f_final(s);
    if (I.ple && I.has_ple && !I.hint.empty() && !opt.profile) {
        // the whole chunk is queued: gather the PLE rows of the next chunk (host hash + table reads) while the GPU works
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 <= opt.max_tokens) {
            int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
            I.pre_host.resize(I.ple_host.size());
            I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
            std::string gerr;
            I.pre_valid = I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.pre_host.data(), gerr);
            I.pre_ids = I.hint;
            I.pre_ctx[0] = ctx[0];
            I.pre_ctx[1] = ctx[1];
        }
        I.hint.clear();
    }
    capture(c.n_layers, "mixer_out", I.x, D);
    sec("hc_final");
    if (n_logits > 0 && logits) {
        logits->resize(static_cast<size_t>(n_logits) * c.V);
        if (!cu_ok(cudaMemcpyAsync(logits->data(), I.lg, logits->size() * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
    }
    if (n_logits > 0 && argmax_out) {
        L::argmax_rows(I.lg, n_logits, c.V, I.d_argmax, s);
        if (!cu_ok(cudaMemcpyAsync(argmax_out, I.d_argmax, n_logits * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
    }
    if (!(defer_sync && n_logits == 0 && !opt.capture && !opt.profile) && !cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;   // q4dev: a pipelined chunk does not wait
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
    pos_ += N;
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void Q4Stage::release_stager() {
    Impl& I = *p_;
    if (I.pf_cs) cudaStreamSynchronize(I.pf_cs);
    for (int b = 0; b < 2; ++b) if (I.pf_buf[b]) { cudaFree(I.pf_buf[b]); I.pf_buf[b] = nullptr; }
    I.pf_cap = 0;
    I.pf_on = false;   // later host experts (the KV took chunks) are read in place
}
bool Q4Stage::is_last() const { return m_ && opt.layer_end == m_->cfg.n_layers; }
float* Q4Stage::io_streams() { return p_->h; }
int* Q4Stage::keep_dev() { return p_->d_keep; }

bool Q4Stage::window_ok(int N) const { return m_ && p_->mix && p_->graphs && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= opt.logits_rows && p_->mix->window_graph_ok(N); }

bool Q4Stage::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    Impl& I = *p_;
    if (!window_ok(N)) { err = "spec_launch: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch: the eager window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    I.win_req = true;
    I.win_sample = sample;
    const bool ok = forward(ids, N, is_last() ? N : 0, nullptr, err, nullptr);
    I.win_sample = false;
    I.win_n = N;
    return ok;
}

bool Q4Stage::spec_logits(float* host, int N, std::string& err) {
    Impl& I = *p_;
    return cu_ok(cudaMemcpyAsync(host, I.lg, static_cast<size_t>(N) * m_->cfg.V * sizeof(float), cudaMemcpyDeviceToHost, I.s), "window logits D2H", err) && cu_ok(cudaStreamSynchronize(I.s), "window logits", err);
}

// the commit of a sampling window with the host's accepted count: d_keep and the token that follows the kept rows (the drafter's refresh reads it from the argmax slots) go in
bool Q4Stage::spec_commit_keep(int keep, int next_tok, std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    if (keep < 1 || keep > N) { err = "spec_commit_keep: keep out of range"; return false; }
    cudaStream_t s = I.s;
    if (!cu_ok(cudaMemcpyAsync(I.d_keep, &keep, sizeof(int), cudaMemcpyHostToDevice, s), "keep H2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_argmax + (keep - 1), &next_tok, sizeof(int), cudaMemcpyHostToDevice, s), "next token H2D", err))
        return false;
    return commit_launch(err);
}

// q4dev: the commit of the last window with the count already in d_keep (graph after the first eager run)
bool Q4Stage::commit_launch(std::string& err) {
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    cudaStream_t s = I.s;
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        return true;
    };
    if (I.win_stateCS[N] == 0 || !I.graphs) {
        const bool ok = body(s);
        if (ok && I.graphs) I.win_stateCS[N] = 1;
        return ok;
    }
    if (I.win_stateCS[N] == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
        const bool bok = body(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); return false; }
        e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
        I.win_stateCS[N] = 2;
    }
    return cu_ok(cudaGraphLaunch(I.gcomS[N], s), "commit graph launch", err);
}

void Q4Stage::spec_finish(int keep) {
    Impl& I = *p_;
    for (int i = 0; i < keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
}

Q4Stage::SpecDev Q4Stage::spec_dev() const { return SpecDev{p_->d_ids, p_->d_argmax, p_->d_keep, p_->d_p0, p_->h}; }

const float* Q4Stage::streams_dev() const { return p_->h; }
cudaStream_t Q4Stage::stream() const { return p_->s; }

bool Q4Stage::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    Impl& I = *p_;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > opt.logits_rows) { err = "forward_spec: N must be 2..16 and within max_tokens / logits_rows"; return false; }
    if (I.spec_open) { err = "forward_spec: the previous window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(ids, ids + N);
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    const size_t hist_bytes = I.ple_hist ? sizeof(float) * static_cast<size_t>(m_->cfg.hcD()) * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram : 0;
    if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_snap, I.ple_hist, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple snapshot", err)) return false;
    I.mix->checkpoint();
    if (!forward(ids, N, is_last() ? N : 0, nullptr, err, is_last() ? argmax_out : nullptr)) return false;
    I.spec_open = true;
    return true;
}

bool Q4Stage::spec_commit(int n_keep, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (!I.spec_open) { err = "spec_commit: no open window"; return false; }
    if (n_keep < 1 || n_keep > I.spec_n) { err = "spec_commit: n_keep out of range"; return false; }
    I.spec_open = false;
    if (!I.mix->rollback(I.spec_pos0, n_keep, err)) return false;
    if (n_keep < I.spec_n) {
        // PLE: the conv history back to before the window, then advanced by the kept tokens' normed gates (still in ple_gvn from the window); the context = the last two tokens
        if (I.ple_hist) {
            const size_t hist_bytes = sizeof(float) * static_cast<size_t>(c.hcD()) * (c.ple_conv_k - 1) * c.ngram;
            if (!cu_ok(cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple restore", err)) return false;
            for (const Layer& Ly : m_->layers)
                if (Ly.ple.present) {
                    gpu::ple_conv_add(I.hn, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);   // h = scratch (hn): only the history matters
                    break;
                }
            if (!cu_ok(cudaStreamSynchronize(I.s), "spec_commit", err)) return false;
        }
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        for (int i = 0; i < n_keep; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    }
    pos_ = I.spec_pos0 + n_keep;
    I.gdn_pos_dirty = true;   // the next graph decode re-syncs the mixers' host position counters
    return true;
}

}  // namespace strata::q4lite
