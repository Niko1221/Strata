// sy_graph.h - 42-layer hy_v4_flash forward on Intel Arc (SYCL):
//   * SYCL command_graph / command_buffer capture & replay for decode (T=1) and verify (T=2..8): ~1300 launches -> 85 replays
//   * Quantized S_K kv_b decode/verify + single-layer 29 MB prefill scratch (-0.76 GiB VRAM, 3x less decode kv_b bandwidth)
//   * Scratch buffer aliasing (o_h=H1, kv_f=F1, ctx_h=F2 -> -164 MB at Tc=1024, -327 MB at Tc=2048)
//   * Unified hy4::CpuExperts (AVX-512 VBMI/VNNI + AVX2 + two-term hi + cold SSD) + multi-slab SyVramExpertCache
//   * Deterministic two-launch hc_mix2 (f96da6f22) and batch-invariant MLA split-K (61e7db340) preserved intact
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif
#include "hy4_cpu_experts.h"
#include "hy4_engram.h"
#include "sy_common.h"
#include "sy_dfly_v3_turbo.hpp"
#include "sy_engram_gguf.h"
#include "sy_esimd_mla_q8.dp.hpp"
#include "sy_esimd_moe_decode_v3.dp.hpp"
#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gemm_xmx.h"
#include "sy_gguf_experts.hpp"
#include "sy_gguf_portable.h"
#include "sy_gpuexp.h"
#include "sy_indexer.h"
#include "sy_kernels.h"
#include "sy_kv_resident.h"
#include "sy_l0_copy_engine.hpp"
#include "sy_linear.h"
#include "sy_mla.h"
#include "sy_model.h"
#include "sy_vision.h"
#include "sy_vram_cache.h"
#include "sy_peer.h"
#include "sy_xe2_flash_mla.dp.hpp"
#include "sy_xe2_mla.hpp"
#include "sy_xe2_mla_xmx_v3.dp.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"

namespace hy4s {

static bool load_npy_f32(const std::string& path, std::vector<float>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    unsigned char h[10];
    if (fread(h, 1, 10, f) != 10) { fclose(f); return false; }
    const size_t hl = (size_t)h[8] | ((size_t)h[9] << 8);
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, (long)(10 + hl), SEEK_SET);
    out.resize((size_t)(sz - 10 - (long)hl) / 4);
    const size_t n = fread(out.data(), 4, out.size(), f);
    fclose(f);
    return n == out.size();
}

static void save_npy_f32(const std::string& path, const float* d, const std::vector<int64_t>& shape) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    sh += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t tot = 10 + hdr.size() + 1;
    size_t pad = (64 - tot % 64) % 64;
    hdr += std::string(pad, ' ') + "\n";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite("\x93NUMPY", 1, 6, f);
    unsigned char ver[2] = {1, 0};
    fwrite(ver, 1, 2, f);
    uint16_t hl = (uint16_t)hdr.size();
    fwrite(&hl, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    size_t n = 1;
    for (auto s : shape) n *= (size_t)s;
    fwrite(d, 4, n, f);
    fclose(f);
}

struct EngramDev {
    float* lnw = nullptr;
    float* kvb = nullptr;
    float* egate = nullptr;
    float* pre_gamma = nullptr;
    float* hcs = nullptr;
};

// Tree-8 speculative verification topology (M <= 8 nodes rooted at logical position p0).
// Node 0 is always the anchor (parent = -1, depth = 0). Nodes are in topological order (parent[i] < i).
struct TreeSpec {
    int M = 0;
    int32_t tok[8] = {};
    int8_t parent[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
    uint8_t depth[8] = {};
    uint8_t anc[8][8] = {};

    int max_depth() const {
        int md = 0;
        for (int i = 0; i < M; ++i) md = std::max(md, (int)depth[i]);
        return md;
    }
    void build_anc() {
        for (int i = 0; i < M; ++i) {
            int d = (int)depth[i];
            int cur = i;
            while (cur >= 0 && d >= 0) {
                anc[i][d] = (uint8_t)cur;
                cur = parent[cur];
                --d;
            }
        }
    }
    TreePos to_tree_pos() const {
        TreePos tp{};
        tp.n = M;
        for (int i = 0; i < M; ++i) {
            tp.depth[i] = depth[i];
            for (int d = 0; d < 8; ++d) tp.anc[i][d] = anc[i][d];
        }
        return tp;
    }
};

// Shared placement helper for sy_main & sy_serve: partitions Section 4 experts across
//   Tier 0: SyVramExpertCache on primary GPU 0 (multi-slab <= 1.4 GiB/slab, auto-sized from free VRAM or --vram-experts-gb)
//   Tier 0b: SyPeerExperts on secondary GPU(s) (--gpus 0,1 / --gpus 2 / --devices / HY4_GPUS)
//   Tier 1: hy4::CpuExperts RAM arena (AVX-512 VBMI/VNNI or AVX2 + optional two-term "hi")
//   Tier 2: hy4::CpuExperts cold SSD tier (when remaining experts exceed RAM budget)
inline bool setup_experts_unified(const std::string& model_path, int threads, double vram_experts_gb_arg, double ram_experts_gb_arg,
                                  size_t reserve_vram_bytes, size_t host_overhead_bytes, bool hi_act,
                                  SyVramExpertCache& vcache, hy4::CpuExperts& ucx, std::string& err,
                                  const std::vector<int>& peer_devs = {}, SyPeerExperts* peers = nullptr) {
    // 1. Determine VRAM expert cache budget (caller includes DFly2 reserve in reserve_vram_bytes when !df.ok so plain & DFly2 match!)
    size_t vram_budget = 0;
    if (vram_experts_gb_arg >= 0.0) {
        vram_budget = (size_t)(vram_experts_gb_arg * 1073741824.0);
    } else if (const char* env_v = std::getenv("HY4S_VRAM_EXPERTS_GB")) {
        const double g = atof(env_v);
        vram_budget = g > 0.0 ? (size_t)(g * 1073741824.0) : 0;
    } else {
        const size_t tot = dev_caps().global_mem;
        const size_t used = dev_bytes_allocated() + reserve_vram_bytes;
        const size_t safe_cap = (size_t)((double)tot * 0.94);
        if (safe_cap > used + (256ull << 20)) vram_budget = safe_cap - used;
    }

    if (!vcache.init(model_path, vram_budget, err, 1400)) return false;
    vcache.set_q8_act(!hi_act);

    // 1b. Populate secondary peer GPU(s) with the next hottest Section 4 experts
    std::vector<std::vector<bool>> vram_mask;
    vcache.build_vram_mask(vram_mask);
    std::vector<std::vector<bool>> peer_mask;
    if (peers && !peer_devs.empty()) {
        const size_t per_peer_budget = (vram_experts_gb_arg > 0.0) ? (size_t)(vram_experts_gb_arg * 1073741824.0) : 0;
        if (!peers->init(model_path, peer_devs, vram_mask, per_peer_budget, err, 1400)) return false;
        peers->set_q8_act(!hi_act);
        peers->mark_peer_mask(peer_mask);
    }

    // 2. Partition remaining experts into RAM arena vs cold SSD using Section 3 rank order
    std::vector<uint16_t> eor, codes;
    std::vector<uint32_t> bbytes;
    if (!hy4::CpuExperts::read_rank_table(model_path, eor, codes, err)) return false;
    if (!hy4::CpuExperts::read_body_bytes(model_path, bbytes, err)) return false;
    const int NL = (int)(eor.size() / 512);

    uint64_t ram_budget = 0;
    if (ram_experts_gb_arg > 0.0) {
        ram_budget = (uint64_t)(ram_experts_gb_arg * 1e9);
    } else if (const char* env_r = std::getenv("HY4S_RAM_BUDGET_GB")) {
        ram_budget = (uint64_t)(atof(env_r) * 1e9);
    } else {
        const uint64_t sys_ram = hy4::CpuExperts::ram_budget_bytes();
        const uint64_t keep = host_overhead_bytes + (uint64_t)(8.5 * 1e9);  // OS + SYCL runtime + KV + bounce ring + Engram
        ram_budget = sys_ram > keep ? (sys_ram - keep) : 0;
    }

    std::vector<std::vector<bool>> cpu_mask(NL, std::vector<bool>(512, false));
    std::vector<std::vector<bool>> cold_mask(NL, std::vector<bool>(512, false));
    uint64_t ram_used = 0, n_cpu = 0, n_cold = 0, cold_bytes = 0;
    bool ram_full = false;
    for (int rk = 0; rk < 512; ++rk) {
        for (int L = 0; L < NL; ++L) {
            const size_t idx = (size_t)L * 512 + rk;
            const int e = eor[idx];
            const uint64_t sz = ((uint64_t)bbytes[idx] + 4095ull) & ~4095ull;
            if (vcache.active() && vram_mask[L][e]) {
                // Initially in VRAM; mark cold_mask as on-disk fallback in case adaptive cache evicts it later (0 RAM cost!)
                cold_mask[L][e] = true;
                continue;
            }
            if (peers && peers->active() && L < (int)peer_mask.size() && peer_mask[L][e]) {
                // Static peer-GPU resident: neither RAM nor cold SSD needed during decode!
                continue;
            }
            if (!ram_full && ram_used + sz <= ram_budget) {
                cpu_mask[L][e] = true;
                ram_used += sz;
                ++n_cpu;
            } else {
                ram_full = true;
                cold_mask[L][e] = true;
                ++n_cold;
                cold_bytes += sz;
            }
        }
    }

#ifndef _WIN32
    // Evict stale file page cache before ucx allocates its anonymous arena so Linux doesn't stall on THP compaction!
    {
        int fd = ::open(model_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    }
#endif
    if (!ucx.init(model_path, threads, &cpu_mask, err)) return false;
    if (hi_act) ucx.set_hi_activations(true);

    bool any_cold = false;
    for (int L = 0; L < NL && !any_cold; ++L)
        for (int e = 0; e < 512; ++e)
            if (cold_mask[L][e]) { any_cold = true; break; }
#ifndef _WIN32
    if (any_cold) {
        // When cold tail is small (< 12 GB, e.g. 62 GB RAM box with SQ-64), default to buffered IO so Linux page cache holds it fast
        if (!std::getenv("STRATA_CPUEXP_COLD_IO") && cold_bytes < (uint64_t)(12.0 * 1e9))
            hy4s_setenv("STRATA_CPUEXP_COLD_IO", "buffered", 0);
        if (!ucx.set_cold_experts(cold_mask, err)) return false;
    }
#endif
    fprintf(stderr, "[experts] unified pool (%s, %d thr, act=%s): %d GPU0 VRAM (%.2f GiB), %d peer VRAM (%.2f GiB), %llu RAM (%.2f GB, load %.1f s), %llu cold SSD (%.2f GB)\n",
            ucx.kernel_name(), ucx.n_threads(), ucx.hi_activations() ? "hi" : "q8",
            vcache.num_slots(), vcache.device_bytes() / 1073741824.0,
            peers ? peers->total_experts() : 0, peers ? peers->total_device_bytes() / 1073741824.0 : 0.0,
            (unsigned long long)n_cpu, ucx.arena_bytes() / 1e9, ucx.load_seconds(),
            (unsigned long long)n_cold, cold_bytes / 1e9);
    return true;
}

// I7: Pure graph-key MLA split field builder (unit-testable!).
// For KV_FP16, populates (TK, S, tps) via FP16 mla_choose_splits().
// For KV_Q8_0 / KV_Q4_0, strips unused FP16 (TK, tps) fields completely and stores ONLY the
// coarse Q8_0 split count in S (at most 2 values across 0..2047 instead of ~44 captures/width!).
inline void make_graph_key_mla_fields(int kv_fmt, bool xe2_on, const MlaAttnArgs& a, bool batch_inv,
                                      int& out_TK, int& out_S, int& out_tps) {
    if (kv_fmt == KV_FP16) {
        mla_choose_splits(a, out_TK, out_S, out_tps);
        return;
    }
    out_TK = 0;
    out_tps = 0;
    if (kv_fmt == KV_Q8_0 && xe2_on) {
        MlaAttnArgs a_eff = a;
        if (batch_inv && a_eff.M <= 8) a_eff.M = 1;
        out_S = mla_v2::mla_q8_choose_splits(a_eff);
    } else {
        out_S = 0;
    }
}

class Runner {
public:
    SyModel& g;
    const hy4::Cfg& c;
    hy4::CpuExperts& ucx;
    SyVramExpertCache* vcache = nullptr;
    SyPeerExperts* peers = nullptr;
    SyGgufExperts* gguf_exp = nullptr;
    GgufEngramPrefetcher gguf_eng;
    SwaRingJournal swa_journal;
    int kv_fmt = KV_FP16;
    bool gguf_engram_ready = false;
    size_t engram_row_bytes_ = 100u;
    int max_ctx, Tc;
    int expert_act = 1;
    GpuExperts* gx = nullptr;
    int gx_min_T = 32;
    int kv_host_above = 24000;
    int kv_host_above_cli = -1;
    int kv_resident_req = -1;  // --kv-resident <cells>: -1=auto, 0=off, >0=hot VRAM window cells
    bool kv_resident_on = false;
    bool kv_using_res = false;
    int kv_resident_cells = 0;
    int kv_res_slots = 0;
    int kv_full_slots = 0;
    size_t kv_host_bytes = 0;
    size_t kv_vram_bytes = 0;
    std::vector<half*> kcache_host;
    std::vector<half*> kcache_res;
    int iring = 0;
    int score_rows = 256;

    // Device buffers
    int32_t* d_ids = nullptr;
    StepParams* d_step = nullptr;
    StepParams* h_step = nullptr;
    float *x = nullptr, *pre = nullptr, *post = nullptr, *cur_f = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *sub = nullptr;
    half *cur_h = nullptr, *qr_h = nullptr, *qa_h = nullptr, *o_h = nullptr, *H1 = nullptr, *z_h = nullptr, *er_h = nullptr, *hfin = nullptr, *ctx_h = nullptr;
    float *z_f = nullptr, *zout_f = nullptr, *zout_gpu_f = nullptr, *moe_w = nullptr, *logits = nullptr;
    int32_t *moe_idx = nullptr, *d_argmax = nullptr;
    float* d_pack = nullptr;
    float* h_pack = nullptr;
    float* hc_part = nullptr;
    uint32_t* hc_cnt = nullptr;
    float* h_z = nullptr;
    float* h_zout = nullptr;
    int32_t* h_idx = nullptr;
    float* h_w = nullptr;
    uint8_t h_use_cpu[16 * 16] = {};
    void* mla_ws = nullptr;
    size_t mla_ws_bytes = 0;
    float* kv_f = nullptr;  // aliased to F1!
    uint8_t* d_eraw[4] = {};
    uint8_t* d_evalid[4] = {};
    EngramDev eng_dev[4];
    // Single-layer reusable fp16 scratch: dq_buf (32 MiB) for oneMKL dequant-once dense prefill (aliases wk_tmp; wv_tmp independent)
    half* dq_buf = nullptr;
    half* wk_tmp = nullptr;
    half* wv_tmp = nullptr;
    std::vector<half*> kcache;

    // Vision & DFly2 capture
    VisionCtx* vis = nullptr;
    bool dfly_cap = false;
    int32_t *dkeys[5] = {}, *dnkc[5] = {};
    int cap_p0 = -1, cap_rows = 0;
    bool cap_list[5] = {};
    static int dfly_slot(int il) { return il == 25 ? 0 : il == 29 ? 1 : il == 33 ? 2 : il == 37 ? 3 : il == 41 ? 4 : -1; }
    void dfly_capture_alloc() {
        for (int d = 0; d < 5; ++d)
            if (!dkeys[d]) {
                dkeys[d] = dalloc<int32_t>((size_t)16 * (index_topk + 8));
                dnkc[d] = dalloc<int32_t>(16);
            }
        dfly_cap = true;
    }
    void dfly_capture_copy(int il, int T, bool use_list) {
        const int d = dfly_slot(il);
        if (d < 0 || !use_list) return;
        const int nr = std::min(T, 16), r0 = T - nr;
        d2d(dkeys[d], keys + (size_t)r0 * index_topk, (size_t)nr * index_topk * 4);
        d2d(dnkc[d], nkeys + r0, (size_t)nr * 4);
    }
    void dfly_capture(int il, int p0, int T, bool use_list) {
        const int d = dfly_slot(il);
        if (d < 0) return;
        const int nr = std::min(T, 16), r0 = T - nr;
        cap_p0 = p0 + r0;
        cap_rows = nr;
        cap_list[d] = use_list;
        dfly_capture_copy(il, T, use_list);
    }

    int ring = 0, slots_sparse = 0, logit_rows = 1;
    hy4::EngramMeta emeta;
    hy4::EngramIO eio;
    bool engram_ready = false;
    double t_engram_cpu = 0, t_engram_wait = 0, t_cpu_exp = 0;
    bool dump = false, dbg_layers = false;
    std::string force_route_dir;
    int cur_p0 = 0;
    std::string dump_dir = ".";
    int index_on = 1;
    int index_topk = 2048;

    // Indexer state
    std::vector<half*> ivg, pooled;
    half* tmp_pooled = nullptr;  // [16][128] temporary per-node pooled keys for Tree-8 speculative verify
    float *ik_f = nullptr, *iv_f = nullptr, *ig_f = nullptr, *iq_f = nullptr, *hw_f = nullptr, *score = nullptr;
    half *ik_h = nullptr, *iq_h = nullptr;
    int32_t *keys = nullptr, *nkeys = nullptr;
    size_t ldS = 0;
    bool last_use_list = false;

    // Fixed decode/verify pre-quantized activation buffers (allocated once in init -> command_graph pointer-stable!)
    uint8_t* d_cur_act_q8 = nullptr;
    uint8_t* d_qa_act_q8 = nullptr;
    uint8_t* d_cur_grp_q8 = nullptr;
    uint64_t prequant_reuse_hits = 0;
    uint64_t pf_prequant_reuse_hits = 0;

    // Wave-B V2/V3: opt-in --route-prior, opt-in --expert-mask bias rows, Layer-Major, ARCH-13 & ARCH-18 telemetry
    float route_prior_lambda = 0.0f;
    std::vector<float*> d_masked_bias;  // [n_layers] non-null only when --expert-mask is active
    uint64_t dfly_b_eq_k_calls = 0;
    uint64_t dfly_prequant_reuse_hits = 0;
    uint64_t layer_major_superchunks = 0;
    int last_superchunk_S = 1;
    int layer_major_pinned_usm = 0;
    turbo_v3::DflySlimStatsV3 dfly_slim_stats{};
    turbo_v3::DflyTurboStatsV3 dfly_turbo_stats{};

    void init_expert_mask_bias(const strata::hy4_flash::ExpertMask& mask) {
        for (float* p : d_masked_bias) if (p) dfree(p);
        d_masked_bias.clear();
        if (!mask.active()) return;
        d_masked_bias.assign(c.n_layers, nullptr);
        std::vector<float> h_src(512, 0.0f), h_dst(512, 0.0f);
        for (int il = 1; il < c.n_layers; ++il) {
            const std::string bnm = L(il) + ".mlp.gate.e_score_correction_bias";
            const float* d_src = (const float*)tw(bnm);
            if (d_src) {
                d2h(h_src.data(), d_src, 512 * sizeof(float));
                wait();
            } else {
                std::fill(h_src.begin(), h_src.end(), 0.0f);
            }
            mask.build_masked_bias_row(il - 1, d_src ? h_src.data() : nullptr, h_dst.data(), 512);
            d_masked_bias[il] = dalloc<float>(512);
            h2d(d_masked_bias[il], h_dst.data(), 512 * sizeof(float));
        }
        wait();
    }

    // SYCL command_graph state
    bool graph_enabled = false;
    uint64_t graph_replays = 0, graph_captures = 0;

#if HY4S_HAS_GRAPH
    struct GraphKey {
        int T = 0, use_list = 0, dfly_cap = 0, engram_on = 0, is_tree = 0, kv_tier = 0, v2_prelaunch = 0;
        int swa_TK = 0, swa_S = 0, swa_tps = 0;
        int sp_TK = 0, sp_S = 0, sp_tps = 0;
        bool operator==(const GraphKey& o) const {
            return T == o.T && use_list == o.use_list && dfly_cap == o.dfly_cap && engram_on == o.engram_on && is_tree == o.is_tree &&
                   kv_tier == o.kv_tier && v2_prelaunch == o.v2_prelaunch &&
                   swa_TK == o.swa_TK && swa_S == o.swa_S && swa_tps == o.swa_tps &&
                   sp_TK == o.sp_TK && sp_S == o.sp_S && sp_tps == o.sp_tps;
        }
    };
    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    struct GraphSet {
        GraphKey key;
        std::unique_ptr<ExecGraph> g_init;
        std::unique_ptr<ExecGraph> g_l1_pre;
        std::vector<std::unique_ptr<ExecGraph>> g_shared;     // [42]
        std::vector<std::unique_ptr<ExecGraph>> g_post_next;  // [42]
    };
    std::vector<std::unique_ptr<GraphSet>> gcache_;
    std::unique_ptr<ExecGraph> g_head_[9];  // cached head(T, 0) for T = 1..8
#endif

    Runner(SyModel& gm, hy4::CpuExperts& cxe, int max_ctx_, int max_chunk, int logit_rows_)
        : g(gm), c(gm.man.c), ucx(cxe), max_ctx(max_ctx_), Tc(max_chunk), logit_rows(logit_rows_) {}

    const void* tw(const std::string& name) const { return g.tw(name); }
    const hy4::TInfo& ti(const std::string& name) const { return g.ti(name); }
    std::string L(int il) const { return "model.layers." + std::to_string(il); }
    int heads(int il) const { return c.is_swa[il] ? c.heads_swa : c.heads_sparse; }
    double theta(int il) const { return c.is_swa[il] ? c.theta_swa : c.theta_sparse; }

    // Call strictly on committed tokens for bitwise plain == DFly2 adaptive VRAM cache promotion
    void commit_vram_adapt(int n_committed, int next_pos) {
        if (gguf_exp && gguf_exp->active() && !dump && !tap && force_route_dir.empty()) {
            gguf_exp->commit_adapt(n_committed, next_pos);
            return;
        }
        if (!vcache || !vcache->adaptive() || dump || tap || !force_route_dir.empty()) return;
        vcache->commit_tokens(n_committed, next_pos, [&](int L, int e) -> const uint8_t* {
            if (peers && peers->has_expert(L, e)) return nullptr;  // already resident on a peer GPU
            return ucx.view(L, e).body;
        });
    }
    void commit_vram_adapt_path(const int* path, int n_committed, int next_pos) {
        if (gguf_exp && gguf_exp->active() && !dump && !tap && force_route_dir.empty()) {
            gguf_exp->commit_adapt(n_committed, next_pos);
            return;
        }
        if (!vcache || !vcache->adaptive() || dump || tap || !force_route_dir.empty()) return;
        vcache->commit_tokens(n_committed, next_pos, [&](int L, int e) -> const uint8_t* { return ucx.view(L, e).body; }, 41, path);
    }
    void step_adapt() {
        if (gguf_exp && gguf_exp->active() && !dump && !tap && force_route_dir.empty()) {
            gguf_exp->commit_adapt(1, 0);
            return;
        }
        if (!vcache || !vcache->adaptive() || dump || tap || !force_route_dir.empty()) return;
        vcache->step_adapt([&](int L, int e) -> const uint8_t* {
            if (peers && peers->has_expert(L, e)) return nullptr;  // already resident on a peer GPU
            return ucx.view(L, e).body;
        });
    }

    // Compact accepted Tree-8 path (nodes path[0..n_accepted] -> contiguous slots p0..p0+n_accepted) across KV, IndexPool ivg/pooled, and DFly2 capture lists.
    void commit_tree_path(int p0, const int* path, int n_accepted) {
        const int m = n_accepted + 1;
        TreePos src{};
        src.n = m;
        bool need_compact = false;
        for (int k = 0; k < m; ++k) {
            src.depth[k] = (uint8_t)path[k];
            if (path[k] != k) need_compact = true;
        }
        const int g_lo = p0 / 4, g_hi = (p0 + m) / 4 - 1;
        for (int il = 0; il < c.n_layers; ++il) {
            const bool swa = c.is_swa[il];
            if (need_compact) {
                if (kv_fmt == KV_FP16) {
                    mla_compact_kv(kcache[il], swa ? ring : slots_sparse, p0, swa ? ring : 0, src);
                } else {
                    const size_t sb = mla_slot_bytes(kv_fmt);
                    uint8_t* base = reinterpret_cast<uint8_t*>(kcache[il]);
                    const int r = swa ? ring : 0;
                    for (int k = 0; k < m; ++k) {
                        const int src_i = path[k];
                        if (src_i == k) continue;
                        const int dslot = r > 0 ? ((p0 + k) % r) : (p0 + k);
                        const int sslot = r > 0 ? ((p0 + src_i) % r) : (p0 + src_i);
                        d2d(base + (size_t)dslot * sb, base + (size_t)sslot * sb, sb);
                    }
                }
                if (!swa && kv_resident_on) kv_mirror_sparse_(il, p0, nullptr, m);
            }
            if (!swa && index_on) {
                if (need_compact) idx::compact_ivg(ivg[il], p0, src, iring);
                if (g_hi >= g_lo) {
                    const std::string p = L(il) + ".self_attn.compressed_indexer";
                    idx::pool(ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), pooled[il], g_lo, g_hi - g_lo + 1, (float)theta(il), c.rms_eps, iring);
                }
            }
            if (dfly_cap && !swa) {
                const int ds = dfly_slot(il);
                if (ds >= 0 && cap_list[ds] && path[n_accepted] != n_accepted) {
                    d2d(dkeys[ds] + (size_t)n_accepted * index_topk, dkeys[ds] + (size_t)path[n_accepted] * index_topk, (size_t)index_topk * 4);
                    d2d(dnkc[ds] + n_accepted, dnkc[ds] + path[n_accepted], 4);
                }
            }
        }
    }

    // Per-section GPU timeline (prof2)
    bool prof2 = false;
    std::map<std::string, std::pair<double, int>> pacc;
    struct PEv { sycl::event a, b; std::string nm; };
    std::vector<PEv> pev;
    static bool sync_all_env() {
        static const bool v = std::getenv("HY4S_SYNCALL") != nullptr;
        return v;
    }
    struct PS {
        Runner* r;
        bool on;
        PEv e;
        PS(Runner* r_, const std::string& n) : r(r_), on(r_->prof2) {
            if (sync_all_env()) wait();
            if (!on) return;
            e.nm = n;
            e.a = Q().single_task([]() {});
        }
        ~PS() {
            if (sync_all_env()) wait();
            if (!on) return;
            e.b = Q().single_task([]() {});
            r->pev.push_back(e);
        }
    };
    void pflush() {
        if (!prof2 || pev.empty()) return;
        wait();
        for (auto& e : pev) {
            const double t0 = (double)e.a.get_profiling_info<sycl::info::event_profiling::command_start>();
            const double t1 = (double)e.b.get_profiling_info<sycl::info::event_profiling::command_start>();
            auto& a = pacc[e.nm];
            a.first += (t1 - t0) * 1e-6;
            a.second++;
        }
        pev.clear();
    }
    void pacc_report(const char* what, int steps) {
        if (!prof2) return;
        pflush();
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : pacc) v.push_back({kv.second.first, kv.first});
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "[prof2 %s] per-step GPU ms by section (marker kernels, /%d steps):\n", what, steps);
        double tot = 0;
        for (auto& p : v) {
            tot += p.first;
            fprintf(stderr, "  %-34s %8.3f ms  (%d calls/step)\n", p.second.c_str(), p.first / steps, pacc[p.second].second / steps);
        }
        fprintf(stderr, "  TOTAL %.3f ms\n", tot / steps);
        pacc.clear();
    }
    void lin(const std::string& name, const half* X, float* Y, int M) {
        const hy4::TInfo& t = ti(name);
        PS _p(this, std::string("lin ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
        if (is_gguf_fmt(t.fmt)) {
            gguf_kern::linear_gguf_auto(t.fmt, tw(name), (int)t.rows(), (int)t.cols(), X, Y, M, g.is_xe2_packed(name));
        } else {
            linear_auto(t.fmt, tw(name), (int)t.rows(), (int)t.cols(), X, Y, M, g.is_rp(name));
        }
    }
    void lin_prequant(const std::string& name, const half* X, const uint8_t* pre_act,
                      xe2::ActKind pre_kind, int pre_K, float* Y, int M) {
        if (pre_act && g.is_gguf && xe2::esimd_enabled()) {
            const hy4::TInfo& t = ti(name);
            const int cols = (int)t.cols();
            if (is_gguf_fmt(t.fmt) && cols == pre_K && g.is_xe2_packed(name) &&
                xe2::pack_supported(t.fmt, cols) && xe2::act_kind_for(t.fmt) == pre_kind) {
                if (M >= 1 && M <= 8) {
                    PS _p(this, std::string("lin_pq ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
                    if (xe2::gemv_packed(Q(), t.fmt, static_cast<const uint8_t*>(tw(name)), pre_act, Y, M, (int)t.rows(), cols)) {
                        ++prequant_reuse_hits;
                        return;
                    }
                } else if (M > 8) {
                    PS _p(this, std::string("lin_pq_pf ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
                    if (xe2::gemm_packed(Q(), t.fmt, static_cast<const uint8_t*>(tw(name)), pre_act, Y, M, (int)t.rows(), cols)) {
                        ++pf_prequant_reuse_hits;
                        return;
                    }
                }
            }
        }
        lin(name, X, Y, M);
    }
    bool mlp_moe_can_prequant(int il, int T, xe2::ActKind& ak) const {
        if (T < 1 || !g.is_gguf || !xe2::esimd_enabled()) return false;
        if (T <= 8 && !d_cur_act_q8) return false;
        if (T > 8 && (!d_cur_grp_q8 || T > Tc)) return false;
        const std::string dn_nm = L(il) + ".mlp.routed_expert_down_proj.weight";
        const hy4::TInfo& dn_ti = ti(dn_nm);
        if (!g.is_xe2_packed(dn_nm) || !xe2::pack_supported(dn_ti.fmt, (int)dn_ti.cols()) || (int)dn_ti.cols() != HID) return false;
        ak = xe2::act_kind_for(dn_ti.fmt);
        return true;
    }
    void embed_hc_dispatch(const int32_t* ids, float* out, int T) {
        if (g.is_gguf) {
            const hy4::TInfo& et = ti("model.embed_tokens.weight");
            gguf_kern::embed_hc_gguf(et.fmt, tw("model.embed_tokens.weight"), ids, out, T);
        } else {
            embed_hc((const uint8_t*)tw("model.embed_tokens.weight"), ids, out, T);
        }
    }
    void ensure_mla_ws(size_t need) {
        if (need <= mla_ws_bytes) return;
        wait();
        if (mla_ws) dfree(mla_ws);
        mla_ws_bytes = need + (need >> 2);
        mla_ws = dalloc<uint8_t>(mla_ws_bytes);
    }

    bool init(const std::string& engram_path, std::string& err) {
        const bool tr = std::getenv("HY4S_TRACE_INIT") != nullptr;
        const int T = Tc;
        if (tr) fprintf(stderr, "[trace] init:1 allocs T=%d\n", T);
        d_ids = dalloc<int32_t>(T);
        d_step = dalloc<StepParams>(1);
        h_step = halloc<StepParams>(1);
        x = dalloc<float>((size_t)T * 4 * HID);
        pre = dalloc<float>(T * 4);
        post = dalloc<float>(T * 4);
        hc_part = dalloc<float>((size_t)T * 24 * 9);
        hc_cnt = dalloc<uint32_t>(T);
        dzero(hc_cnt, (size_t)T * 4);
        cur_h = dalloc<half>((size_t)T * HID);
        cur_f = dalloc<float>((size_t)T * HID);
        sub = dalloc<float>((size_t)T * HID);
        const size_t big = (size_t)T * 16384;
        F1 = dalloc<float>(big);
        F2 = dalloc<float>(big);
        F3 = dalloc<float>(big);
        H1 = dalloc<half>(big);
        qr_h = dalloc<half>((size_t)T * 1024);
        qa_h = dalloc<half>((size_t)T * 64 * 576);
        // Buffer aliasing (non-overlapping lifetimes -> saves ~164 MB at Tc=1024, ~327 MB at Tc=2048!)
        o_h = H1;                            // o_h only live in attention; H1 only live in MLP
        ctx_h = reinterpret_cast<half*>(F2); // F2 dead between mla_prep_q and mla_vup; sizeof(F2) == T*64*512*2
        kv_f = F1;                           // kv_f only live in engram_layer (5*T*3072 = 15360*T <= 16384*T)
        if (std::getenv("HY4S_HASH")) d_hash = dalloc<uint64_t>(65536);
        d_pack = dalloc<float>((size_t)T * (32 + 1536));
        h_pack = halloc<float>((size_t)T * (32 + 1536));
        z_f = d_pack + (size_t)T * 32;
        moe_idx = (int32_t*)d_pack;
        moe_w = d_pack + (size_t)T * 16;
        h_z = h_pack + (size_t)T * 32;
        h_idx = (int32_t*)h_pack;
        h_w = h_pack + (size_t)T * 16;
        z_h = dalloc<half>((size_t)T * 1536);
        zout_f = dalloc<float>((size_t)T * 1536);
        zout_gpu_f = dalloc<float>((size_t)16 * 1536);
        h_zout = halloc<float>((size_t)T * 1536);
        hfin = dalloc<half>((size_t)T * HID);
        logits = dalloc<float>((size_t)logit_rows * c.vocab);
        d_argmax = dalloc<int32_t>(16);
        if (g.is_gguf && xe2::esimd_enabled()) {
            const size_t cur_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, HID),
                                            xe2::act_tok_stride(xe2::ActKind::Q8_K, HID));
            const size_t qa_str = std::max(xe2::act_tok_stride(xe2::ActKind::Q8_0, c.q_lora),
                                           xe2::act_tok_stride(xe2::ActKind::Q8_K, c.q_lora));
            d_cur_act_q8 = dalloc<uint8_t>((size_t)16 * cur_str);
            d_qa_act_q8 = dalloc<uint8_t>((size_t)16 * qa_str);
            if (dev_caps().global_mem >= (16ull << 30)) {
                const size_t grp_b = std::max(xe2::act_grp_bytes(xe2::ActKind::Q8_0, T, HID),
                                              xe2::act_grp_bytes(xe2::ActKind::Q8_K, T, HID));
                d_cur_grp_q8 = dalloc<uint8_t>(grp_b);
            }
        }

        // Pre-allocate split-K MLA workspace big enough for decode/verify so command_graph pointer never reallocates!
        mla_ws_bytes = (size_t)8 * 4 * 16 * (16 * 512 + 32) * sizeof(float);  // ~17 MB (covers up to M=8, NH=64, S=16)
        mla_ws = dalloc<uint8_t>(mla_ws_bytes);

        // KV caches (supports dual-tier --kv-resident Host USM + hot VRAM window, FP16/Q8_0/Q4_0 latent compression, + 30x512 SWA ring rollback journal)
        ring = ((512 + Tc + 15) / 16) * 16;
        kv_full_slots = ((max_ctx + 8 + 15) / 16) * 16;
        slots_sparse = kv_full_slots;
        int eff_kv_res_arg = kv_resident_req;
        if (eff_kv_res_arg < 0) {
            if (const char* kr = std::getenv("HY4S_KV_RESIDENT")) eff_kv_res_arg = std::atoi(kr);
            else if (const char* kr2 = std::getenv("HY4_KV_RESIDENT")) eff_kv_res_arg = std::atoi(kr2);
        }
        int n_sparse_layers = 0;
        for (int il = 0; il < c.n_layers; ++il) if (!c.is_swa[il]) ++n_sparse_layers;
        const uint64_t host_pin_cap = sy_host_pin_ceiling_bytes();
        const SyKvResidentDecision krd = plan_sy_kv_resident(
            dev_caps().global_mem, max_ctx, kv_fmt, n_sparse_layers, host_pin_cap, eff_kv_res_arg, kv_host_above_cli);
        kv_resident_on = false;
        kv_using_res = false;
        kv_resident_cells = 0;
        kv_res_slots = 0;
        kv_host_bytes = 0;
        kv_vram_bytes = 0;
        kcache.assign(c.n_layers, nullptr);
        kcache_host.assign(c.n_layers, nullptr);
        kcache_res.assign(c.n_layers, nullptr);
        size_t kvbytes = 0;
        if (krd.enabled) {
            kv_resident_cells = krd.resident_cells;
            kv_res_slots = ((kv_resident_cells + 8 + 15) / 16) * 16;
            const size_t full_by = mla_cache_bytes_fmt(kv_full_slots, kv_fmt);
            const size_t res_by = mla_cache_bytes_fmt(kv_res_slots, kv_fmt);
            bool ok_res = true;
            for (int il = 0; il < c.n_layers; ++il) {
                if (c.is_swa[il]) {
                    const size_t by = mla_cache_bytes_fmt(ring, kv_fmt);
                    kcache[il] = (half*)dalloc<uint8_t>(by);
                    dzero(kcache[il], by);
                    kv_vram_bytes += by;
                    kvbytes += by;
                } else {
                    uint8_t* hp = sycl::malloc_host<uint8_t>(full_by, Q());
                    if (!hp) { ok_res = false; break; }
                    std::memset(hp, 0, full_by);
                    kcache_host[il] = reinterpret_cast<half*>(hp);
                    kcache_res[il] = reinterpret_cast<half*>(dalloc<uint8_t>(res_by));
                    dzero(kcache_res[il], res_by);
                    kcache[il] = kcache_res[il];
                    kv_host_bytes += full_by;
                    kv_vram_bytes += res_by;
                    kvbytes += res_by;
                }
            }
            if (ok_res) {
                kv_resident_on = true;
                kv_using_res = true;
                slots_sparse = kv_res_slots;
                fprintf(stderr, "[runner] --kv-resident active (%s): %d VRAM cells (%.1f MiB VRAM) + %d full ctx Host USM (%.2f GiB RAM, pin cap %.1f GiB) -> saved %.2f GiB VRAM\n",
                        krd.reason, kv_resident_cells, kv_vram_bytes / 1048576.0, max_ctx,
                        kv_host_bytes / 1073741824.0, host_pin_cap / 1073741824.0,
                        (double)(krd.full_host_bytes > krd.vram_res_bytes ? (krd.full_host_bytes - krd.vram_res_bytes) : 0) / 1073741824.0);
            } else {
                // Non-fatal fallback: release any partial sparse allocations and fall back to standard path
                for (int il = 0; il < c.n_layers; ++il) {
                    if (c.is_swa[il]) continue;
                    if (kcache_host[il]) { sycl::free(kcache_host[il], Q()); kcache_host[il] = nullptr; }
                    if (kcache_res[il]) { dfree(kcache_res[il]); kcache_res[il] = nullptr; }
                    kcache[il] = nullptr;
                }
                kv_resident_cells = 0;
                kv_res_slots = 0;
                kv_host_bytes = 0;
                fprintf(stderr, "[runner] --kv-resident host USM allocation failed; falling back to standard KV path\n");
            }
        }
        if (!kv_resident_on) {
            slots_sparse = kv_full_slots;
            for (int il = 0; il < c.n_layers; ++il) {
                if (kcache[il] != nullptr) continue;  // SWA already allocated in partial fallback
                const int slots = c.is_swa[il] ? ring : slots_sparse;
                const size_t by = mla_cache_bytes_fmt(slots, kv_fmt);
                // I12: Decide sparse KV Host-RAM migration by real available VRAM bytes (not hardcoded 24,000 tok!).
                const bool host_kv = !c.is_swa[il] &&
                                     should_use_host_sparse_kv(dev_caps().global_mem, dev_bytes_allocated(),
                                                               max_ctx, kv_fmt, n_sparse_layers,
                                                               kv_host_above, kv_host_above_cli);
                if (host_kv) {
                    kcache[il] = (half*)halloc<uint8_t>(by);
                    std::memset(kcache[il], 0, by);
                    kv_host_bytes += by;
                } else {
                    kcache[il] = (half*)dalloc<uint8_t>(by);
                    dzero(kcache[il], by);
                    kv_vram_bytes += by;
                }
                kvbytes += by;
            }
        }
        swa_journal.init(c.is_swa, ring, kv_fmt);

        // Indexer state
        iring = ((Tc + 8 + 3) / 4) * 4;
        ivg.assign(c.n_layers, nullptr);
        pooled.assign(c.n_layers, nullptr);
        for (int il = 0; il < c.n_layers; ++il)
            if (!c.is_swa[il]) {
                ivg[il] = dalloc<half>((size_t)iring * 256);
                pooled[il] = dalloc<half>((size_t)(max_ctx / 4 + 8) * 128);
            }
        tmp_pooled = dalloc<half>(16 * 128);
        ik_f = dalloc<float>((size_t)Tc * 128);
        iv_f = dalloc<float>((size_t)Tc * 128);
        ig_f = dalloc<float>((size_t)Tc * 128);
        ik_h = dalloc<half>((size_t)Tc * 128);
        iq_f = dalloc<float>((size_t)Tc * 2048);
        iq_h = dalloc<half>((size_t)Tc * 2048);
        hw_f = dalloc<float>((size_t)Tc * 16);
        ldS = (size_t)(max_ctx / 4 + 8);
        score = dalloc<float>((size_t)std::min(Tc, score_rows) * ldS);
        keys = dalloc<int32_t>((size_t)Tc * (index_topk + 8));
        nkeys = dalloc<int32_t>((size_t)Tc);

        // Unified 32 MiB fp16 scratch for oneMKL dequant-once dense prefill (aliases wk_tmp=12.6 MB; wv_tmp stays independent!)
        constexpr size_t DQ_HALVES = (size_t)16 * 1024 * 1024;  // 32 MiB
        dq_buf = dalloc<half>(DQ_HALVES);
        wk_tmp = dq_buf;
        wv_tmp = dalloc<half>((size_t)64 * 256 * 512);
        register_dq_scratch(dq_buf, DQ_HALVES);

        // Engram (native GGUF Shard 2 / sibling ngram.gguf: F8_E4M3, BF16, IQ4_NL, Q8_0 OR legacy .strata)
        if (tr) fprintf(stderr, "[trace] init:2 engram is_gguf=%d engram_path='%s' s2='%s'\n", (int)g.is_gguf, engram_path.c_str(), g.gguf.shard2_path.c_str());
        if (g.is_gguf) {
            emeta.layers.resize(4);
            for (int mo = 0; mo < 4; ++mo) emeta.layers[mo] = g.gguf.engram_meta.layers[mo];
            const bool disable_eng = (engram_path == "__NONE__");
            const std::string ep_path = disable_eng ? std::string() : (!engram_path.empty() ? engram_path : g.gguf.shard2_path);
            if (!ep_path.empty()) {
                if (!gguf_eng.open(ep_path, g.gguf.engram_meta, err)) return false;
                engram_ready = true;
                gguf_engram_ready = true;
            }
            engram_row_bytes_ = gguf_engram_ready ? gguf_eng.row_bytes() : 100u;
            if (tr) fprintf(stderr, "[trace] init:3 engram tensors\n");
            auto ensure_f32 = [&](const std::string& nm, size_t n_elems) -> float* {
                const hy4::TInfo& info = ti(nm);
                if (info.fmt == FMT_F32 || info.fmt == FMT_GGUF_F32) {
                    return const_cast<float*>(reinterpret_cast<const float*>(tw(nm)));
                }
                float* dst = dalloc<float>(n_elems);
                if (info.fmt == FMT_GGUF_BF16) {
                    const uint16_t* src = reinterpret_cast<const uint16_t*>(tw(nm));
                    Q().parallel_for(NR((n_elems + 255) / 256, 256), [=](sycl::nd_item<1> it) {
                        const size_t i = it.get_global_id(0);
                        if (i < n_elems) dst[i] = sycl::bit_cast<float>(static_cast<uint32_t>(src[i]) << 16);
                    });
                } else {
                    const half* src = reinterpret_cast<const half*>(tw(nm));
                    Q().parallel_for(NR((n_elems + 255) / 256, 256), [=](sycl::nd_item<1> it) {
                        const size_t i = it.get_global_id(0);
                        if (i < n_elems) dst[i] = static_cast<float>(src[i]);
                    });
                }
                return dst;
            };
            for (int mo = 0; mo < 4; ++mo) {
                const int il = emeta.layers[mo];
                const std::string p = L(il) + ".engram_layer";
                EngramDev& e = eng_dev[mo];
                if (g.has_tensor(p + ".engram_lookup_norm.weight")) {
                    e.lnw = ensure_f32(p + ".engram_lookup_norm.weight", 16 * 96);
                    e.kvb = ensure_f32(p + ".engram_kv_b.weight", 5 * HID);
                    e.egate = ensure_f32(p + ".engram_gate.weight", 4 * HID);
                    e.pre_gamma = ensure_f32(p + ".engram_pre_gamma.weight", HID);
                    e.hcs = ensure_f32(p + ".engram_hc_scale.weight", 4 * HID);
                }
                d_eraw[mo] = dalloc<uint8_t>((size_t)Tc * 16 * engram_row_bytes_);
                d_evalid[mo] = dalloc<uint8_t>((size_t)Tc * 16);
            }
        } else {
            engram_row_bytes_ = 100u;
            if (!hy4::load_engram_meta_file(g.path, emeta, err)) return false;
            if (!engram_path.empty()) {
                if (!eio.open(engram_path, g.seed.data(), g.seed.size(), hy4::ENGRAM_DEFAULT_LRU_ROWS, 16, 8, err)) return false;
                engram_ready = true;
            }
            for (int mo = 0; mo < 4; ++mo) {
                const int il = emeta.layers[mo];
                const std::string p = L(il) + ".engram_layer";
                EngramDev& e = eng_dev[mo];
                e.lnw = dalloc<float>(16 * 96);
                e.kvb = dalloc<float>(5 * HID);
                e.egate = dalloc<float>(4 * HID);
                e.pre_gamma = dalloc<float>(HID);
                e.hcs = dalloc<float>(4 * HID);
                for (int ch = 0; ch < 16; ++ch) d2d(e.lnw + ch * 96, tw(p + ".lookup_per_head_norms." + std::to_string(ch) + ".weight"), 96 * 4);
                for (int j = 0; j < 4; ++j) {
                    d2d(e.kvb + j * HID, tw(p + ".key_projs." + std::to_string(j) + ".bias"), HID * 4);
                    d2d(e.hcs + j * HID, tw(p + ".unified_per_hc_scales." + std::to_string(j)), HID * 4);
                    std::vector<float> nk(HID), nq(HID), gg(HID);
                    d2h(nk.data(), tw(p + ".norm_key." + std::to_string(j) + ".weight"), HID * 4);
                    d2h(nq.data(), tw(p + ".norm_query." + std::to_string(j) + ".weight"), HID * 4);
                    wait();
                    for (int d = 0; d < HID; ++d) gg[d] = nk[d] * nq[d];
                    h2d(e.egate + j * HID, gg.data(), HID * 4);
                    wait();
                }
                d2d(e.kvb + 4 * HID, tw(p + ".value_proj.bias"), HID * 4);
                d2d(e.pre_gamma, tw(p + ".unified_pre_gamma"), HID * 4);
                d_eraw[mo] = dalloc<uint8_t>((size_t)Tc * 16 * 100);
                d_evalid[mo] = dalloc<uint8_t>((size_t)Tc * 16);
            }
        }
        er_h = dalloc<half>((size_t)Tc * 1536);
        ep_alloc();
        build_fuse();
        if (g.is_gguf) gguf_kern::prealloc_xe2_dec_scratch();

        // Enable SYCL command_graph when supported by device & runtime (HY4S_GRAPH=0 disables)
#if HY4S_HAS_GRAPH
        {
            const char* eg = std::getenv("HY4S_GRAPH");
            graph_enabled = dev_caps().has_graph && !(eg && eg[0] == '0');
        }
#endif
        wait();
        fprintf(stderr, "[runner] kv cache %.2f GB (%.2f GB host), ctx %d, chunk %d, graph=%d, device allocated %.2f GiB of %.2f GiB\n",
                kvbytes / 1e9, kv_host_bytes / 1e9, max_ctx, Tc, (int)graph_enabled,
                dev_bytes_allocated() / 1073741824.0, dev_caps().global_mem / 1073741824.0);
        return true;
    }

    // Engram prefetch / upload
    struct EPrep {
        std::vector<uint8_t> raw, valid;
        int p0 = -1, T = 0;
        bool is_tree = false;
        TreeSpec tree{};
        bool ok = false, pending = false;
        std::string err;
        std::future<void> fut;
        sycl::event used;
        bool have_used = false;
    };
    EPrep ep[3];
    int ep_next = 0;
    void ep_alloc() {
        for (int s = 0; s < 3; ++s) {
            ep[s].raw.resize((size_t)4 * Tc * 16 * engram_row_bytes_);
            ep[s].valid.resize((size_t)4 * Tc * 16);
        }
    }
    void ep_compute(EPrep* e, const int32_t* tok_all, int p0, int T, const TreeSpec* tree = nullptr) {
        std::string err;
        e->ok = true;
        const bool use_tree = tree != nullptr && tree->M > 0;
        const uint64_t gen_snap = gguf_engram_ready ? gguf_eng.current_gen() : 0ull;
        const EngramCarry carry_snap = gguf_engram_ready ? gguf_eng.save_carry() : EngramCarry{};
        // Priority layer order: 0 -> 1 -> 2 -> 3 (layers 1 -> 11 -> 21 -> 31)
        for (int mo = 0; mo < 4; ++mo) {
            std::vector<uint64_t> ids((size_t)T * 16);
            uint8_t* valid = e->valid.data() + (size_t)mo * Tc * 16;
            if (gguf_engram_ready) {
                if (use_tree) engram_hash_gguf_tree(gguf_eng.meta(), mo, tok_all, p0, tree->tok, tree->parent, T, &carry_snap, ids.data(), valid);
                else engram_hash_gguf(gguf_eng.meta(), mo, tok_all, p0, T, &carry_snap, ids.data(), valid);
                if (!use_tree && vis) vis->mask_engram(valid, p0, T);
                uint8_t* raw = e->raw.data() + (size_t)mo * Tc * 16 * engram_row_bytes_;
                if (!gguf_eng.fetch_rows(ids.data(), ids.size(), raw, err, gen_snap)) {
                    e->ok = false;
                    e->err = err;
                    return;
                }
            } else {
                if (use_tree) hy4::engram_hash_tree(emeta, mo, tok_all, p0, tree->tok, tree->parent, T, ids.data(), valid);
                else hy4::engram_hash(emeta, mo, tok_all, p0, p0 + T, ids.data(), valid);
                if (!use_tree && vis) vis->mask_engram(valid, p0, T);
                uint8_t* raw = e->raw.data() + (size_t)mo * Tc * 16 * engram_row_bytes_;
                if (!eio.fetch_raw(ids.data(), ids.size(), raw, err)) {
                    e->ok = false;
                    e->err = err;
                    return;
                }
            }
        }
    }
    void prefetch_engram(const int32_t* tok_all, int p0, int T, const TreeSpec* tree = nullptr) {
        if (!engram_ready) return;
        const bool use_tree = tree != nullptr && tree->M > 0;
        if (!use_tree) {
            for (int s = 0; s < 3; ++s)
                if (ep[s].pending && !ep[s].is_tree && ep[s].p0 == p0 && ep[s].T == T) return;
        }
        EPrep& e = ep[ep_next];
        if (e.fut.valid()) e.fut.wait();
        if (e.have_used) e.used.wait();
        e.p0 = p0;
        e.T = T;
        e.is_tree = use_tree;
        if (use_tree) e.tree = *tree;
        e.pending = true;
        e.fut = std::async(std::launch::async, [this, &e, tok_all, p0, T, use_tree]() { ep_compute(&e, tok_all, p0, T, use_tree ? &e.tree : nullptr); });
        ep_next = (ep_next + 1) % 3;
    }
    bool engram_prep(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        const double t0 = now_s();
        const bool use_tree = tree != nullptr && tree->M > 0;
        EPrep* e = nullptr;
        for (int s = 0; s < 3; ++s)
            if (ep[s].pending && ep[s].is_tree == use_tree && ep[s].p0 == p0 && ep[s].T == T) e = &ep[s];
        if (e) {
            e->fut.get();
            e->pending = false;
        } else {
            for (int s = 0; s < 3; ++s)
                if (ep[s].fut.valid()) ep[s].fut.wait();
            e = &ep[ep_next];
            if (e->have_used) e->used.wait();
            ep_next = (ep_next + 1) % 3;
            ep_compute(e, tok_all, p0, T, tree);
        }
        if (!e->ok) {
            err = e->err;
            return false;
        }
        sycl::event last;
        const size_t row_b = engram_row_bytes_;
        for (int mo = 0; mo < 4; ++mo) {
            Q().memcpy(d_eraw[mo], e->raw.data() + (size_t)mo * Tc * 16 * row_b, (size_t)T * 16 * row_b);
            last = Q().memcpy(d_evalid[mo], e->valid.data() + (size_t)mo * Tc * 16, (size_t)T * 16);
        }
        e->used = last;
        e->have_used = true;
        t_engram_cpu += now_s() - t0;
        return true;
    }

    // Single-module Engram prep for Layer-Major Superchunking (loads ONLY module `mo` at layers {1, 11, 21, 31}!).
    bool engram_prep_single_layer(int mo, const int32_t* tok_all, int p0, int T,
                                  const EngramCarry* carry_snap, std::string& err) {
        if (!engram_ready || mo < 0 || mo >= 4) return true;
        const double t0 = now_s();
        std::vector<uint64_t> ids((size_t)T * 16);
        std::vector<uint8_t> valid((size_t)T * 16);
        std::vector<uint8_t> raw((size_t)T * 16 * engram_row_bytes_);
        if (gguf_engram_ready) {
            const uint64_t gen_snap = gguf_eng.current_gen();
            engram_hash_gguf(gguf_eng.meta(), mo, tok_all, p0, T, carry_snap, ids.data(), valid.data());
            if (vis) vis->mask_engram(valid.data(), p0, T);
            if (!gguf_eng.fetch_rows(ids.data(), ids.size(), raw.data(), err, gen_snap)) return false;
        } else {
            hy4::engram_hash(emeta, mo, tok_all, p0, p0 + T, ids.data(), valid.data());
            if (vis) vis->mask_engram(valid.data(), p0, T);
            if (!eio.fetch_raw(ids.data(), ids.size(), raw.data(), err)) return false;
        }
        Q().memcpy(d_eraw[mo], raw.data(), raw.size());
        Q().memcpy(d_evalid[mo], valid.data(), valid.size()).wait();
        t_engram_cpu += now_s() - t0;
        return true;
    }

    // Diagnostics (hash / tap / dump)
    uint64_t* d_hash = nullptr;
    std::vector<std::string> hash_names;
    void tap_hash(const std::string& name, const float* dev, size_t n) {
        if (!d_hash || hash_names.size() >= 60000) return;
        const size_t slot = hash_names.size();
        hash_names.push_back("c" + std::to_string(cur_p0) + " " + name);
        uint64_t* out = d_hash + slot;
        Q().memset(out, 0, 8);
        const size_t G = 128;
        Q().parallel_for(NR(G, 256), [=](sycl::nd_item<1> it) {
            uint64_t acc = 0;
            for (size_t i = it.get_global_id(0); i < n; i += G * 256) {
                uint32_t b;
                std::memcpy(&b, dev + i, 4);
                uint64_t v = (uint64_t)b * 0x9E3779B97F4A7C15ull + (uint64_t)i * 0xD6E8FEB86659FD93ull;
                v ^= v >> 29;
                v *= 0xBF58476D1CE4E5B9ull;
                v ^= v >> 32;
                acc += v;
            }
            acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<uint64_t>());
            if (it.get_local_id(0) == 0) {
                sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a(*out);
                a.fetch_add(acc);
            }
        });
    }
    void hash_flush() {
        if (!d_hash || hash_names.empty()) return;
        wait();
        std::vector<uint64_t> h(hash_names.size());
        d2h(h.data(), d_hash, h.size() * 8);
        wait();
        for (size_t i = 0; i < h.size(); ++i) fprintf(stderr, "[hash] %s %016llx\n", hash_names[i].c_str(), (unsigned long long)h[i]);
        hash_names.clear();
    }

    std::vector<std::pair<std::string, std::vector<float>>>* tap = nullptr;
    void tap_dev(const std::string& name, const void* dev, size_t n, int kind) {
        if (!tap) return;
        wait();
        std::vector<float> h(n);
        if (kind == 0) d2h(h.data(), dev, n * 4);
        else if (kind == 1) {
            std::vector<half> hh(n);
            d2h(hh.data(), dev, n * 2);
            wait();
            for (size_t i = 0; i < n; ++i) h[i] = (float)hh[i];
        } else {
            std::vector<int32_t> hi(n);
            d2h(hi.data(), dev, n * 4);
            wait();
            for (size_t i = 0; i < n; ++i) h[i] = (float)hi[i];
        }
        wait();
        tap->push_back({name, std::move(h)});
    }
    void tap_keys(const std::string& name, int T) {
        if (!tap) return;
        wait();
        std::vector<int32_t> hk((size_t)T * index_topk), hn(T);
        d2h(hk.data(), keys, hk.size() * 4);
        d2h(hn.data(), nkeys, (size_t)T * 4);
        wait();
        std::vector<float> h((size_t)T * index_topk, 0.f), hnf(T);
        for (int t = 0; t < T; ++t) {
            hnf[t] = (float)hn[t];
            for (int j = 0; j < hn[t] && j < index_topk; ++j) h[(size_t)t * index_topk + j] = (float)hk[(size_t)t * index_topk + j];
        }
        tap->push_back({name + "_n", std::move(hnf)});
        tap->push_back({name, std::move(h)});
    }

    void maybe_dump(const std::string& name, int T, int D, const float* dev, int per_tok_streams = 0) {
        if (d_hash) tap_hash(name, dev, (size_t)T * D);
        if (tap) tap_dev(name, dev, (size_t)T * D, 0);
        if (!dump) return;
        wait();
        const size_t n = (size_t)T * D;
        std::vector<float> h(n);
        d2h(h.data(), dev, n * 4);
        wait();
        if (per_tok_streams) save_npy_f32(dump_dir + "/" + name + ".npy", h.data(), {T, per_tok_streams, D / per_tok_streams});
        else save_npy_f32(dump_dir + "/" + name + ".npy", h.data(), {T, D});
    }

    int engram_mod_of(int il) const {
        if (!engram_ready) return -1;
        for (int j = 0; j < 4; ++j)
            if (emeta.layers[j] == il) return j;
        return -1;
    }

    void engram_layer(int mo, int il, int T) {
        const std::string p = L(il) + ".engram_layer";
        EngramDev& e = eng_dev[mo];
        if (gguf_engram_ready) {
            engram_rows_gguf(gguf_eng.table_type(), d_eraw[mo], e.lnw, d_evalid[mo], er_h, T);
            lin(p + ".engram_kv.weight", er_h, kv_f, T);
            engram_apply_gguf(x, kv_f, e.kvb, e.egate, e.pre_gamma, e.hcs, d_evalid[mo], T);
            return;
        }
        engram_rows(d_eraw[mo], e.lnw, d_evalid[mo], er_h, T);
        for (int j = 0; j < 5; ++j) {
            const std::string nm = j < 4 ? p + ".key_projs." + std::to_string(j) + ".weight" : p + ".value_proj.weight";
            const hy4::TInfo& t = ti(nm);
            linear_auto(t.fmt, tw(nm), (int)t.rows(), (int)t.cols(), er_h, kv_f + (size_t)j * T * HID, T, g.is_rp(nm));
        }
        engram_apply(x, kv_f, e.kvb, e.egate, e.pre_gamma, e.hcs, d_evalid[mo], T);
    }

    // Deterministic two-launch hc_mix2 + fused reduce_norm (f96da6f22 preserved: zero atomics, cuts 84 launches/step!)
    void hc_mix_run(const float* xin, const float* hfn, const float* hsc, const float* hbs, int nout, int T) {
        hc_mix2(xin, hfn, hsc, hbs, pre, post, nout, c.rms_eps, c.hc_eps, c.hc_mag, T, hc_part, hc_cnt);
    }
    void hc_pre_run(const float* hfn, const float* hsc, const float* hbs, const float* nw, int nout, int T, const float* xin, half* outh, float* outf) {
        hc_mix2_reduce_norm(xin, hfn, hsc, hbs, nw, hc_part, pre, post, outh, outf, nout, c.rms_eps, c.hc_eps, c.hc_mag, c.rms_eps, T);
    }

    bool fuse_dec = false;
    float *kva2 = nullptr, *sg_f = nullptr, *su_f = nullptr, *so_f = nullptr;
    std::vector<GemvMulti> mg_att, mg_m1, mg_shd, mg_up;
    std::vector<char> mg_att_ok, mg_att_gate, mg_moe_ok;
    GemvMulti mg_mlp0;
    bool mg_mlp0_ok = false;
    bool mg_add(GemvMulti& m, const std::string& name, float* Y, int xmode, const half* Xh, const float* Xf, const float* Xg, const float* Xu) {
        const hy4::TInfo& t = ti(name);
        const bool fmt_ok = (t.fmt == FMT_S4 || t.fmt == FMT_S5 || t.fmt == FMT_S8);
        if (!g.is_rp(name) || !fmt_ok || t.shape.size() != 2 || m.n >= 3) return false;
        if (m.n == 0) m.K = (int)t.cols();
        else if (m.K != (int)t.cols()) return false;
        GemvJob& j = m.j[m.n++];
        j.W = (const uint8_t*)tw(name);
        j.Y = Y; j.Xh = Xh; j.Xf = Xf; j.Xg = Xg; j.Xu = Xu;
        j.N = (int)t.rows();
        j.row0 = m.total;
        j.xmode = xmode;
        j.fmt = t.fmt;
        m.total += j.N;
        return true;
    }
    void build_fuse() {
        const char* e = std::getenv("HY4S_FUSE");
        fuse_dec = !g.is_gguf && !(e && e[0] == '0');  // ON for .strata RP; GGUF uses Xe2 ESIMD XMX DPAS directly!
        const int NL = c.n_layers;
        mg_att.assign(NL, GemvMulti());
        mg_m1.assign(NL, GemvMulti());
        mg_shd.assign(NL, GemvMulti());
        mg_up.assign(NL, GemvMulti());
        mg_att_ok.assign(NL, 0);
        mg_att_gate.assign(NL, 0);
        mg_moe_ok.assign(NL, 0);
        mg_mlp0 = GemvMulti();
        mg_mlp0_ok = false;
        if (!fuse_dec) return;
        kva2 = dalloc<float>(8 * 576);
        sg_f = dalloc<float>(8 * 1536);
        su_f = dalloc<float>(8 * 1536);
        so_f = dalloc<float>(8 * HID);
        float* z1 = d_pack + 32;
        for (int il = 0; il < NL; ++il) {
            const std::string pa = L(il) + ".self_attn", pm = L(il) + ".mlp";
            mg_att_ok[il] = mg_add(mg_att[il], pa + ".q_a_proj.weight", F1, 0, cur_h, nullptr, nullptr, nullptr) &&
                            mg_add(mg_att[il], pa + ".kv_a_proj_with_mqa.weight", kva2, 0, cur_h, nullptr, nullptr, nullptr);
            if (mg_att_ok[il]) {
                // F3 is untouched between q_a_proj and mla_vup_sk -> 3-way fusion eliminates 42 launches + 42 redundant cur_h reads/step!
                mg_att_gate[il] = mg_add(mg_att[il], pa + ".linear_gate.weight", F3, 0, cur_h, nullptr, nullptr, nullptr) ? 1 : 0;
            }
            if (il == 0) {
                mg_mlp0_ok = mg_add(mg_mlp0, pm + ".gate_proj.weight", F1, 0, cur_h, nullptr, nullptr, nullptr) &&
                             mg_add(mg_mlp0, pm + ".up_proj.weight", F2, 0, cur_h, nullptr, nullptr, nullptr);
                continue;
            }
            mg_moe_ok[il] = mg_add(mg_m1[il], pm + ".routed_expert_down_proj.weight", z1, 0, cur_h, nullptr, nullptr, nullptr) &&
                            mg_add(mg_m1[il], pm + ".shared_experts.gate_proj.weight", sg_f, 0, cur_h, nullptr, nullptr, nullptr) &&
                            mg_add(mg_m1[il], pm + ".shared_experts.up_proj.weight", su_f, 0, cur_h, nullptr, nullptr, nullptr) &&
                            mg_add(mg_shd[il], pm + ".shared_experts.down_proj.weight", so_f, 2, nullptr, nullptr, sg_f, su_f) &&
                            mg_add(mg_up[il], pm + ".routed_expert_up_proj.weight", F2, 1, nullptr, zout_f, nullptr, nullptr);
        }
    }

    // IndexPool helpers (both eager host-p0 and graph device-p0, linear and Tree-8)
    // Per Hy4.1 strict FP32 spec (PR #50903): key_compressor value_proj & gate_proj run in forced FP32 when stored as F32!
    void idx_update(int il, int p0, int T, const StepParams* dp = nullptr, bool is_tree = false, TreePos tp = {},
                    const uint8_t* cur_act = nullptr, xe2::ActKind cur_ak = xe2::ActKind::Q8_0) {
        const std::string p = L(il) + ".self_attn.compressed_indexer";
        lin_prequant(p + ".token_key_projection.weight", cur_h, cur_act, cur_ak, HID, ik_f, T);
        const std::string kvp = p + ".key_value_projection.weight";
        const std::string kgp = p + ".key_gate_projection.weight";
        const bool fp32_comp = (ti(kvp).fmt == FMT_F32 || ti(kvp).fmt == FMT_GGUF_F32) &&
                               (ti(kgp).fmt == FMT_F32 || ti(kgp).fmt == FMT_GGUF_F32);
        if (fp32_comp) {
            rms_rows(ik_f, (const float*)tw(p + ".token_key_norm.weight"), F1, nullptr, 128, c.rms_eps, T, 128);
            linear_f32((const float*)tw(kvp), (int)ti(kvp).rows(), (int)ti(kvp).cols(), F1, iv_f, T);
            linear_f32((const float*)tw(kgp), (int)ti(kgp).rows(), (int)ti(kgp).cols(), F1, ig_f, T);
        } else {
            rms_rows(ik_f, (const float*)tw(p + ".token_key_norm.weight"), nullptr, ik_h, 128, c.rms_eps, T, 128);
            lin(kvp, ik_h, iv_f, T);
            lin(kgp, ik_h, ig_f, T);
        }
        if (is_tree) {
            if (dp) idx::store_dev(iv_f, ig_f, ivg[il], dp, T, iring);
            else idx::store(iv_f, ig_f, ivg[il], p0, T, iring);
            idx::pool_tree(ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), tmp_pooled, p0, tp, dp, T, (float)theta(il), c.rms_eps, iring);
        } else if (dp) {
            idx::store_dev(iv_f, ig_f, ivg[il], dp, T, iring);
            idx::pool_dev(ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), pooled[il], dp, T, (float)theta(il), c.rms_eps, iring);
        } else {
            idx::store(iv_f, ig_f, ivg[il], p0, T, iring);
            const int g_lo = p0 / 4, g_hi = (p0 + T) / 4 - 1;
            if (g_hi >= g_lo) idx::pool(ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), pooled[il], g_lo, g_hi - g_lo + 1, (float)theta(il), c.rms_eps, iring);
            if (vis && g_hi >= g_lo && vis->needs_fix(p0, T)) vis->pool_fix(pooled[il], g_lo, g_hi - g_lo + 1, (float)theta(il));
        }
    }

    void idx_select(int il, int p0, int T, const StepParams* dp = nullptr, bool is_tree = false, TreePos tp = {},
                    const uint8_t* cur_act = nullptr, xe2::ActKind cur_ak = xe2::ActKind::Q8_0,
                    const uint8_t* qa_act = nullptr, xe2::ActKind qa_ak = xe2::ActKind::Q8_0) {
        const std::string p = L(il) + ".self_attn.compressed_indexer";
        lin_prequant(p + ".query_projection.weight", qr_h, qa_act, qa_ak, c.q_lora, iq_f, T);
        if (is_tree) {
            idx::q_rope_tree(iq_f, iq_h, p0, tp, dp, (float)theta(il), T);
        } else if (dp) {
            idx::q_rope_dev(iq_f, iq_h, dp, (float)theta(il), T);
        } else {
            if (vis && vis->needs_fix(p0, T)) vis->iq_rope(iq_f, iq_h, T, p0, (float)theta(il));
            else idx::q_rope(iq_f, iq_h, p0, (float)theta(il), T);
        }
        lin_prequant(p + ".head_weight_projection.weight", cur_h, cur_act, cur_ak, HID, hw_f, T);
        const int n_top = index_topk / c.kpool - 1;
        if (is_tree) {
            idx::score_tree(iq_h, hw_f, pooled[il], tmp_pooled, score, p0, tp, dp, (int)ldS, 1.0f / std::sqrt((float)(128 * 16)), T);
            idx::select_tree(score, (int)ldS, p0, tp, dp, n_top, index_topk, keys, nkeys, T);
        } else if (dp) {
            idx::score_dev(iq_h, hw_f, pooled[il], score, dp, (int)ldS, 1.0f / std::sqrt((float)(128 * 16)), T);
            idx::select_dev(score, (int)ldS, dp, n_top, index_topk, keys, nkeys, T);
        } else {
            for (int t0 = 0; t0 < T; t0 += score_rows) {
                const int tb = std::min(score_rows, T - t0);
                int G = (p0 + t0 + tb) / 4;
                if (G < 1) G = 1;
                idx::score(iq_h + (size_t)t0 * 2048, hw_f + (size_t)t0 * 16, pooled[il], score, p0 + t0, G, (int)ldS, 1.0f / std::sqrt((float)(128 * 16)), tb);
                idx::select(score, (int)ldS, p0 + t0, n_top, index_topk, keys + (size_t)t0 * index_topk, nkeys + t0, tb);
            }
        }
    }

    // ---- Dual-tier --kv-resident <cells> tier switcher & mirror (hot VRAM <-> authoritative Host USM) ----
    void kv_select_tier(int max_needed_pos) {
        if (!kv_resident_on) return;
        const bool want_res = (max_needed_pos <= kv_resident_cells);
        if (want_res == kv_using_res) return;
        wait();
        kv_using_res = want_res;
        slots_sparse = want_res ? kv_res_slots : kv_full_slots;
        for (int il = 0; il < c.n_layers; ++il) {
            if (c.is_swa[il]) continue;
            kcache[il] = want_res ? kcache_res[il] : kcache_host[il];
        }
    }

    void kv_mirror_sparse_(int il, int p0, const StepParams* dp, int T) {
        if (!kv_resident_on) return;
        const size_t rb = mla_slot_bytes(kv_fmt);
        if (kv_using_res) {
            kv_mirror_rows_sycl(kcache_host[il], kcache_res[il], p0, dp, T, rb, 0);
        } else if (dp || p0 < kv_resident_cells) {
            // Keep hot VRAM prefix [0, kv_resident_cells) fresh if chunk/window straddles boundary!
            kv_mirror_rows_sycl(kcache_res[il], kcache_host[il], p0, dp, T, rb, kv_resident_cells);
        }
    }

    // Core attention kernels (works for both eager host-p0 and command_graph device-p0, linear and Tree-8!)
    void attention_layer_core(int il, int p0, int T, const StepParams* dp, bool force_use_list,
                              int g_TK, int g_S, int g_tps, bool is_tree = false, TreePos tp = {}) {
        const std::string pa = L(il) + ".self_attn";
        const int NH = heads(il);
        const bool swa = c.is_swa[il];
        const float* hfn = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_base");
        { PS _q(this, "hc_pre"); hc_pre_run(hfn, hsc, hbs, (const float*)tw(L(il) + ".input_layernorm.weight"), 8, T, x, cur_h, nullptr); }
        const bool fz = T >= 1 && T <= 8 && fuse_dec && !dump && mg_att_ok[il];
        const std::string qa_nm = pa + ".q_a_proj.weight";
        const hy4::TInfo& qa_ti = ti(qa_nm);
        const xe2::ActKind cur_ak = xe2::act_kind_for(qa_ti.fmt);
        const uint8_t* cur_act = nullptr;
        if (!fz && T >= 1 && T <= 8 && g.is_gguf && xe2::esimd_enabled() && d_cur_act_q8 &&
            g.is_xe2_packed(qa_nm) && xe2::pack_supported(qa_ti.fmt, (int)qa_ti.cols()) && (int)qa_ti.cols() == HID) {
            if (xe2::quantize_act_tokens_h(Q(), cur_ak, cur_h, d_cur_act_q8, T, HID)) {
                cur_act = d_cur_act_q8;
            }
        }
        if (fz) { PS _q(this, mg_att_gate[il] ? "lin q_a+kv_a+gate" : "lin q_a+kv_a"); k_gemv_multi(mg_att[il], T); }
        else lin_prequant(qa_nm, cur_h, cur_act, cur_ak, HID, F1, T);

        const std::string qb_nm = pa + ".q_b_proj.weight";
        const hy4::TInfo& qb_ti = ti(qb_nm);
        const xe2::ActKind qa_ak = xe2::act_kind_for(qb_ti.fmt);
        const uint8_t* qa_act = nullptr;
        const bool can_fuse_qa = (T >= 1 && T <= 8 && g.is_gguf && xe2::esimd_enabled() && d_qa_act_q8 &&
                                  g.is_xe2_packed(qb_nm) && xe2::pack_supported(qb_ti.fmt, (int)qb_ti.cols()) &&
                                  (int)qb_ti.cols() == c.q_lora && (c.q_lora & 255) == 0);
        if (can_fuse_qa) {
            bool need_qr_h = false;
            if (!swa && index_on) {
                const std::string qp_nm = pa + ".compressed_indexer.query_projection.weight";
                const hy4::TInfo& qp_ti = ti(qp_nm);
                need_qr_h = !(g.is_xe2_packed(qp_nm) && xe2::pack_supported(qp_ti.fmt, (int)qp_ti.cols()) &&
                              (int)qp_ti.cols() == c.q_lora && xe2::act_kind_for(qp_ti.fmt) == qa_ak);
            }
            { PS _q(this, "q_a_rms_quant");
              xe2::fused_rmsnorm_quant(Q(), qa_ak, F1, (const float*)tw(pa + ".q_a_layernorm.weight"),
                                       nullptr, need_qr_h ? qr_h : nullptr, d_qa_act_q8, T, c.q_lora, c.rms_eps); }
            qa_act = d_qa_act_q8;
            lin_prequant(qb_nm, qr_h, qa_act, qa_ak, c.q_lora, F2, T);
        } else {
            { PS _q(this, "q_a_rms"); rms_rows(F1, (const float*)tw(pa + ".q_a_layernorm.weight"), nullptr, qr_h, c.q_lora, c.rms_eps, T, 256); }
            lin(qb_nm, qr_h, F2, T);
        }
        if (!fz) lin_prequant(pa + ".kv_a_proj_with_mqa.weight", cur_h, cur_act, cur_ak, HID, F1, T);
        half* cache = kcache[il];
        const int cslots = swa ? ring : slots_sparse;
        if (kv_fmt != KV_FP16) {
            mla_write_kv_quant(kv_fmt, fz ? kva2 : F1, (const float*)tw(pa + ".kv_a_layernorm.weight"),
                               reinterpret_cast<uint8_t*>(cache), T, p0, dp, false, swa ? ring : 0, (float)theta(il), c.rms_eps, tp);
        } else if (dp) {
            mla_write_kv_dev(fz ? kva2 : F1, (const float*)tw(pa + ".kv_a_layernorm.weight"), cache, cslots, T, dp, false, swa ? ring : 0, (float)theta(il), c.rms_eps);
        } else {
            PS _q(this, "mla_write_kv");
            mla_write_kv(fz ? kva2 : F1, (const float*)tw(pa + ".kv_a_layernorm.weight"), cache, cslots, T, p0, swa ? ring : 0, (float)theta(il), c.rms_eps, tp);
        }

        if (!swa && kv_resident_on) kv_mirror_sparse_(il, p0, dp, T);

        bool use_list = false;
        if (!swa && index_on) {
            { PS _q(this, "idx_update"); idx_update(il, p0, T, dp, is_tree, tp, cur_act, cur_ak); }
            int max_pos = p0 + T;
            if (is_tree && !dp) {
                int md = 0;
                for (int i = 0; i < tp.n; ++i) md = std::max(md, (int)tp.depth[i]);
                max_pos = p0 + md + 1;
            }
            const bool do_sel = dp ? force_use_list : (max_pos > index_topk);
            if (do_sel) {
                { PS _q(this, "idx_select"); idx_select(il, p0, T, dp, is_tree, tp, cur_act, cur_ak, qa_act, qa_ak); }
                if (!dp && tap) tap_keys("L" + std::to_string(il) + "_keys", T);
                use_list = true;
            }
        }
        if (!dp) last_use_list = use_list;
        if (dfly_cap && !swa) {
            if (dp) dfly_capture_copy(il, T, use_list);
            else dfly_capture(il, p0, T, use_list);
        }

        if (!(fz && mg_att_gate[il])) lin_prequant(pa + ".linear_gate.weight", cur_h, cur_act, cur_ak, HID, F3, T);
        MlaAttnArgs a;
        a.M = T; a.NH = NH; a.p0 = p0;
        a.mode = swa ? MLA_WINDOW : (use_list ? MLA_LIST : MLA_CAUSAL);
        a.window = c.window;
        a.ring = swa ? ring : 0;
        a.cache_slots = cslots;
        a.tree = tp;
        if (use_list) { a.keys = keys; a.nkeys = nkeys; a.kmax = index_topk; }

        // ARCH-21: Unabsorbed Multi-Query XMX Flash-MLA Prefill (2.13x fewer FLOPs, 16x KV reuse, 0 B spills @ GRF128!)
        // Runs strictly AFTER idx_update/idx_select/linear_gate so F1, qa_h, wk_tmp(dq_buf), wv_tmp are 100% free
        // and F2 holds q_b (packed into qa_h BEFORE F2 is reused for V).
        bool unabs_done = false;
        if (g.is_gguf && T >= 64 && !dp && !is_tree && !tap && !vis && xe2::esimd_enabled() &&
            (kv_fmt == KV_Q8_0 || kv_fmt == KV_FP16) && (swa || !use_list)) {
            const std::string kb_nm = pa + ".attn_k_b.weight";
            const std::string vb_nm = pa + ".attn_v_b.weight";
            const int kb_fmt = ti(kb_nm).fmt;
            const int vb_fmt = ti(vb_nm).fmt;
            const void* kb_w = tw(kb_nm);
            const void* vb_w = tw(vb_nm);
            {
                PS _q(this, "flash_mla_unabs_xe2");
                if (kb_fmt == FMT_GGUF_BF16) {
                    flash_mla::dequant_bf16_kb_xe2(Q(), reinterpret_cast<const uint16_t*>(kb_w), wk_tmp, NH);
                } else {
                    gguf_kern::dequant_gguf_kb_to_fp16(kb_fmt, kb_w, wk_tmp, NH);
                }
                if (vb_fmt == FMT_GGUF_BF16) {
                    flash_mla::dequant_bf16_vb_xe2(Q(), reinterpret_cast<const uint16_t*>(vb_w), wv_tmp, NH);
                } else {
                    gguf_kern::dequant_gguf_vb_to_fp16(vb_fmt, vb_w, wv_tmp, NH);
                }
                const size_t qa_bytes = (size_t)Tc * 64u * 576u * sizeof(half);
                const size_t f1_bytes = (size_t)Tc * 16384u * sizeof(float);
                const size_t f2_bytes = (size_t)Tc * 16384u * sizeof(float);
                unabs_done = flash_mla::run_unabsorbed_prefill_xe2(
                    Q(), F2, cache, kv_fmt, wk_tmp, wv_tmp,
                    (const float*)tw(pa + ".learnable_sink_param"), F3, o_h,
                    qa_h, qa_bytes, F1, f1_bytes, F2, f2_bytes,
                    a, (float)theta(il));
            }
        }

        if (!unabs_done) {
            if (g.is_gguf) {
                const std::string kb_nm = pa + ".attn_k_b.weight";
                const int kb_fmt = ti(kb_nm).fmt;
                const void* kb_w = tw(kb_nm);
                if (T <= 16) {
                    PS _q(this, "mla_prep_q_gguf");
                    mla_prep_q_gguf(kb_fmt, kb_w, F2, qa_h, T, NH, p0, dp, false, (float)theta(il), tp);
                } else {
                    PS _q(this, "mla_prep_q_xmx");
                    if (kb_fmt == FMT_GGUF_BF16 && xe2::esimd_enabled()) {
                        flash_mla::dequant_bf16_kb_xe2(Q(), reinterpret_cast<const uint16_t*>(kb_w), wk_tmp, NH);
                    } else {
                        gguf_kern::dequant_gguf_kb_to_fp16(kb_fmt, kb_w, wk_tmp, NH);
                    }
                    mla_prep_q(F2, wk_tmp, qa_h, T, NH, p0, (float)theta(il));
                }
            } else {
                const std::string kvb_nm = pa + ".kv_b_proj.weight";
                const int kvb_fmt = ti(kvb_nm).fmt;
                const void* kvb_w = tw(kvb_nm);
                if (T <= 16) {
                    PS _q(this, "mla_prep_q_sk");
                    mla_prep_q_sk(kvb_fmt, kvb_w, F2, qa_h, T, NH, p0, dp, false, (float)theta(il), tp);
                } else {
                    PS _q(this, "mla_prep_q_xmx");
                    split_kvb(kvb_fmt, kvb_w, wk_tmp, wv_tmp, NH);
                    mla_prep_q(F2, wk_tmp, qa_h, T, NH, p0, (float)theta(il));
                }
            }
            if (!dp && !is_tree && vis && vis->needs_fix(p0, T)) {
                if (kv_fmt == KV_FP16) vis->fixk(fz ? kva2 : F1, cache, T, p0, swa ? ring : 0, (float)theta(il));
                else vis->fixk_bytes(fz ? kva2 : F1, reinterpret_cast<uint8_t*>(cache), T, p0, swa ? ring : 0,
                                     mla_slot_bytes(kv_fmt), kv_fmt == KV_Q8_0 ? mla_v2::kMlaQ8RopeOffset : (16u * 18u), (float)theta(il));
                vis->fixq(F2, qa_h, T, NH, p0, (float)theta(il));
            }
            if (kv_fmt != KV_FP16) {
                if (!dp && kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) {
                    int sp_q8 = mla_v2::mla_q8_choose_splits(a);
                    if (g_mla_batch_invariant != 0 && a.M <= 8) {
                        MlaAttnArgs a1 = a;
                        a1.M = 1;
                        sp_q8 = mla_v2::mla_q8_choose_splits(a1);
                    }
                    ensure_mla_ws(mla_v2::mla_q8_workspace_bytes(a.M, a.NH, sp_q8));
                }
                PS _q(this, "mla_attend_quant");
                mla_attend_quant(kv_fmt, qa_h, reinterpret_cast<const uint8_t*>(cache), (const float*)tw(pa + ".learnable_sink_param"), ctx_h, a, dp, false, mla_ws, mla_ws_bytes);
            } else if (dp) {
                mla_attend_dev(qa_h, cache, (const float*)tw(pa + ".learnable_sink_param"), ctx_h, a, dp, false, g_TK, g_S, g_tps, mla_ws, mla_ws_bytes);
            } else {
                ensure_mla_ws(mla_workspace_bytes(a));
                PS _q(this, "mla_attend");
                mla_attend(qa_h, cache, (const float*)tw(pa + ".learnable_sink_param"), ctx_h, a, mla_ws, mla_ws_bytes);
            }
            if (!dp && tap) tap_dev("L" + std::to_string(il) + "_ctx", ctx_h, (size_t)T * NH * 512, 1);
            if (g.is_gguf) {
                const std::string vb_nm = pa + ".attn_v_b.weight";
                const int vb_fmt = ti(vb_nm).fmt;
                const void* vb_w = tw(vb_nm);
                if (T <= 16) {
                    PS _q(this, "mla_vup_gguf");
                    mla_vup_gguf(vb_fmt, vb_w, ctx_h, F3, o_h, T, NH);
                } else {
                    PS _q(this, "mla_vup_xmx");
                    if (vb_fmt == FMT_GGUF_BF16 && xe2::esimd_enabled()) {
                        flash_mla::dequant_bf16_vb_xe2(Q(), reinterpret_cast<const uint16_t*>(vb_w), wv_tmp, NH);
                    } else {
                        gguf_kern::dequant_gguf_vb_to_fp16(vb_fmt, vb_w, wv_tmp, NH);
                    }
                    mla_vup(ctx_h, wv_tmp, F3, o_h, T, NH);
                }
            } else {
                const std::string kvb_nm = pa + ".kv_b_proj.weight";
                const int kvb_fmt = ti(kvb_nm).fmt;
                const void* kvb_w = tw(kvb_nm);
                if (T <= 16) {
                    PS _q(this, "mla_vup_sk");
                    mla_vup_sk(kvb_fmt, kvb_w, ctx_h, F3, o_h, T, NH);
                } else {
                    PS _q(this, "mla_vup_xmx");
                    mla_vup(ctx_h, wv_tmp, F3, o_h, T, NH);
                }
            }
        }
        lin(pa + ".o_proj.weight", o_h, F1, T);
        { PS _q(this, "o_norm_post"); add_rms_post(F1, nullptr, (const float*)tw(pa + ".post_proj_norm.weight"), x, post, HID, c.rms_eps, T); }
    }

    void attention_layer(int il, int p0, int T, bool is_tree = false, TreePos tp = {}) {
        attention_layer_core(il, p0, T, nullptr, false, 0, 0, 0, is_tree, tp);
    }

    // MoE layer sub-stages (shared between eager and command_graph!)
    void mlp_dense0(int T) {
        const std::string pm = L(0) + ".mlp";
        const float* hfn = (const float*)tw(L(0) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(0) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(0) + ".hc_mlp_layer.hc_pre.hc_base");
        { PS _q(this, "hc_pre"); hc_pre_run(hfn, hsc, hbs, (const float*)tw(L(0) + ".post_attention_layernorm.weight"), 8, T, x, cur_h, cur_f); }
        const bool fm0 = T >= 1 && T <= 8 && fuse_dec && !dump && mg_mlp0_ok;
        if (fm0) {
            PS _q(this, "lin mlp0 gate+up");
            k_gemv_multi(mg_mlp0, T);
        } else {
            const std::string gp_nm = pm + ".gate_proj.weight";
            const hy4::TInfo& gp_ti = ti(gp_nm);
            const xe2::ActKind cur_ak = xe2::act_kind_for(gp_ti.fmt);
            const uint8_t* cur_act = nullptr;
            if (T >= 1 && T <= 8 && g.is_gguf && xe2::esimd_enabled() && d_cur_act_q8 &&
                g.is_xe2_packed(gp_nm) && xe2::pack_supported(gp_ti.fmt, (int)gp_ti.cols()) && (int)gp_ti.cols() == HID) {
                if (xe2::quantize_act_tokens_h(Q(), cur_ak, cur_h, d_cur_act_q8, T, HID)) cur_act = d_cur_act_q8;
            }
            lin_prequant(gp_nm, cur_h, cur_act, cur_ak, HID, F1, T);
            lin_prequant(pm + ".up_proj.weight", cur_h, cur_act, cur_ak, HID, F2, T);
        }
        { PS _q(this, "swiglu"); swiglu_h(F1, F2, H1, (size_t)T * 13824); }
        lin(pm + ".down_proj.weight", H1, F3, T);
        { PS _q(this, "o_norm_post"); add_rms_post(F3, nullptr, (const float*)tw(pm + ".post_fc2_norm.weight"), x, post, HID, c.rms_eps, T); }
    }

    void mlp_moe_pre(int il, int T) {
        const std::string pm = L(il) + ".mlp";
        const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
        { PS _q(this, "hc_pre"); hc_pre_run(hfn, hsc, hbs, (const float*)tw(L(il) + ".post_attention_layernorm.weight"), 8, T, x, cur_h, cur_f); }
        moe_idx = (int32_t*)d_pack; moe_w = d_pack + (size_t)T * 16; z_f = d_pack + (size_t)T * 32;
        h_idx = (int32_t*)h_pack; h_w = h_pack + (size_t)T * 16; h_z = h_pack + (size_t)T * 32;
        const bool fm = T >= 1 && T <= 8 && fuse_dec && !dump && mg_moe_ok[il];
        xe2::ActKind cur_ak = xe2::ActKind::Q8_0;
        const uint8_t* cur_act = nullptr;
        if (!fm && mlp_moe_can_prequant(il, T, cur_ak)) {
            if (T <= 8) {
                if (xe2::quantize_act_tokens_h(Q(), cur_ak, cur_h, d_cur_act_q8, T, HID)) cur_act = d_cur_act_q8;
            } else {
                if (xe2::quantize_act_groups_h(Q(), cur_ak, cur_h, d_cur_grp_q8, T, HID)) cur_act = d_cur_grp_q8;
            }
        }
        {
            PS _q(this, "router");
            const std::string gnm = pm + ".gate.weight";
            const int gfmt = ti(gnm).fmt;
            if (gfmt == FMT_F32 || gfmt == FMT_GGUF_F32) linear_f32((const float*)tw(gnm), 512, HID, cur_f, F1, T);
            else lin_prequant(gnm, cur_h, cur_act, cur_ak, HID, F1, T);
        }
        {
            PS _q(this, "router_topk");
            const float* bias_ptr = (!d_masked_bias.empty() && il < (int)d_masked_bias.size() && d_masked_bias[il])
                                        ? d_masked_bias[il]
                                        : (const float*)tw(pm + ".gate.e_score_correction_bias");
            const l0v2::ExpertPtrTriple* exp_tbl = (route_prior_lambda > 0.0f && gguf_exp)
                                                       ? gguf_exp->layer_exp_table(il - 1)
                                                       : nullptr;
            l0v2::gpu_route_topk_hy4(Q(), F1, bias_ptr, moe_idx, moe_w, T, 512, 16, c.routed_scale,
                                     exp_tbl, route_prior_lambda);
        }
        if (d_hash) { tap_hash("L" + std::to_string(il) + "_router_logits", F1, (size_t)T * 512); tap_hash("L" + std::to_string(il) + "_router_w", moe_w, (size_t)T * 16); tap_hash("L" + std::to_string(il) + "_router_idx", (const float*)moe_idx, (size_t)T * 16); }
        if (fm) {
            GemvMulti m = mg_m1[il];
            m.j[0].Y = z_f;  // offset depends on T (d_pack + T*32)
            PS _q(this, "lin down+shared gate/up");
            k_gemv_multi(m, T);
        } else {
            lin_prequant(pm + ".routed_expert_down_proj.weight", cur_h, cur_act, cur_ak, HID, z_f, T);
        }
        if (d_hash) tap_hash("L" + std::to_string(il) + "_routed_down_z", z_f, (size_t)T * 1536);
    }

    void mlp_moe_shared(int il, int T) {
        const std::string pm = L(il) + ".mlp";
        const size_t nz = (size_t)T * 1536;
        const bool fm = T >= 1 && T <= 8 && fuse_dec && !dump && mg_moe_ok[il];
        if (fm) {
            k_gemv_multi(mg_shd[il], T);
        } else {
            xe2::ActKind cur_ak = xe2::ActKind::Q8_0;
            const uint8_t* cur_act = mlp_moe_can_prequant(il, T, cur_ak)
                                         ? (T <= 8 ? d_cur_act_q8 : d_cur_grp_q8)
                                         : nullptr;
            lin_prequant(pm + ".shared_experts.gate_proj.weight", cur_h, cur_act, cur_ak, HID, F1, T);
            lin_prequant(pm + ".shared_experts.up_proj.weight", cur_h, cur_act, cur_ak, HID, F3, T);
            { PS _q(this, "swiglu"); swiglu_h(F1, F3, H1, nz); }
            lin(pm + ".shared_experts.down_proj.weight", H1, F3, T);
        }
        if (d_hash && !fm) tap_hash("L" + std::to_string(il) + "_shared_out", F3, (size_t)T * HID);
    }

    void mlp_moe_post(int il, int T) {
        const std::string pm = L(il) + ".mlp";
        const size_t nz = (size_t)T * 1536;
        const bool fm = T >= 1 && T <= 8 && fuse_dec && !dump && mg_moe_ok[il];
        if (d_hash) tap_hash("L" + std::to_string(il) + "_routed_zout", zout_f, nz);
        if (fm) {
            k_gemv_multi(mg_up[il], T);
        } else {
            f2h(zout_f, z_h, nz);
            lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T);
        }
        if (d_hash) tap_hash("L" + std::to_string(il) + "_routed_up_out", F2, (size_t)T * HID);
        { PS _q(this, "combine_norm_post"); add_rms_post(F2, fm ? so_f : F3, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, HID, c.rms_eps, T); }
    }

    // Evaluate routed experts for MoE layer `il` (1..41) after `evw.wait()` (works identically for eager and graphed paths!)
    void run_routed_experts(int il, int T, bool use_gx) {
        const size_t nz = (size_t)T * 1536;
        const double tc = now_s();
        if (!force_route_dir.empty()) {
            std::vector<float> fi, fw;
            if (!load_npy_f32(force_route_dir + "/L" + std::to_string(il) + "_topk_idx.npy", fi) ||
                !load_npy_f32(force_route_dir + "/L" + std::to_string(il) + "_topk_w.npy", fw) ||
                fi.size() < (size_t)(cur_p0 + T) * 16) {
                fprintf(stderr, "force-route: cannot load layer %d\n", il);
                exit(5);
            }
            wait();
            for (size_t i = 0; i < (size_t)T * 16; ++i) { h_idx[i] = (int32_t)fi[(size_t)cur_p0 * 16 + i]; h_w[i] = fw[(size_t)cur_p0 * 16 + i]; }
        }
        if (gguf_exp && gguf_exp->active()) {
            gguf_exp->run_layer(il - 1, T, z_f, h_z, h_idx, h_w, zout_f, h_zout);
            t_cpu_exp += now_s() - tc;
            return;
        }
        if (use_gx) {
            if (peers && peers->active()) {
                uint8_t only_non_peer[512];
                peers->build_non_peer_mask(il - 1, only_non_peer);
                if (peers->xmx_overlap_enabled()) {
                    peers->launch_prefill_async(il - 1, T, z_f, h_idx, h_w);
                    gx->run(il - 1, T, z_f, h_idx, h_w, zout_f, only_non_peer);
                    peers->finish_prefill_async(T, zout_f);
                } else {
                    gx->run(il - 1, T, z_f, h_idx, h_w, zout_f, only_non_peer);
                    peers->run_prefill_tile_and_add(il - 1, T, z_f, h_idx, h_w, zout_f);
                }
            } else {
                gx->run(il - 1, T, z_f, h_idx, h_w, zout_f, nullptr);
            }
            t_cpu_exp += now_s() - tc;
            return;
        }
        if (std::getenv("HY4S_SKIP_EXPERTS")) {
            dzero(zout_f, nz * 4);
            t_cpu_exp += now_s() - tc;
            return;
        }
        // Decode / Verify (T <= 16): overlap CPU misses + peer GPU(s) + GPU 0 VRAM cache hits in parallel!
        int vhits = 0, phits = 0;
        const bool can_vcache = vcache && vcache->active() && T <= SyVramExpertCache::MAX_T;
        const bool can_peers = peers && peers->active() && T <= SyPeerExperts::MAX_DEC_T;
        if (can_vcache || can_peers) {
            if (can_vcache) {
                vhits = vcache->plan_decode(il - 1, T, h_idx, h_w, h_use_cpu);
            } else {
                std::memset(h_use_cpu, 1, (size_t)T * 16);
            }
            if (can_peers) {
                phits = peers->plan_decode(il - 1, T, h_idx, h_w, h_use_cpu);
            }
            const int cpu_need = T * 16 - vhits - phits;
            if (cpu_need > 0) ucx.submit(il - 1, T, h_z, h_idx, h_w, h_use_cpu, h_zout, false);
            if (phits > 0) peers->launch_decode(z_f, h_z);
            if (vhits > 0) vcache->launch_decode(z_f, zout_gpu_f);
            if (cpu_need > 0) ucx.wait();
        } else if (peers && peers->active()) {
            // T > 16 with !use_gx (e.g. T in 17..31 or --no-gpu-experts): split non-peer CPU vs peer GPU tiles.
            std::vector<uint8_t> use_cpu_big((size_t)T * 16, 1);
            int cpu_need_big = 0;
            for (size_t i = 0; i < (size_t)T * 16; ++i) {
                const int e = h_idx[i];
                if (peers->has_expert(il - 1, e)) use_cpu_big[i] = 0;
                else ++cpu_need_big;
            }
            if (peers->xmx_overlap_enabled()) {
                peers->launch_prefill_async(il - 1, T, z_f, h_idx, h_w);
                if (cpu_need_big > 0) {
                    ucx.submit(il - 1, T, h_z, h_idx, h_w, use_cpu_big.data(), h_zout, false);
                    ucx.wait();
                    h2d(zout_f, h_zout, nz * 4);
                } else {
                    dzero(zout_f, nz * 4);
                }
                peers->finish_prefill_async(T, zout_f);
            } else {
                if (cpu_need_big > 0) {
                    ucx.submit(il - 1, T, h_z, h_idx, h_w, use_cpu_big.data(), h_zout, false);
                    ucx.wait();
                    h2d(zout_f, h_zout, nz * 4);
                } else {
                    dzero(zout_f, nz * 4);
                }
                peers->run_prefill_tile_and_add(il - 1, T, z_f, h_idx, h_w, zout_f);
            }
            t_cpu_exp += now_s() - tc;
            return;
        } else {
            ucx.submit(il - 1, T, h_z, h_idx, h_w, nullptr, h_zout, false);
            ucx.wait();
        }
        t_cpu_exp += now_s() - tc;

        const int cpu_need = T * 16 - vhits - phits;
        bool zout_inited = false;
        if (vhits > 0) {
            d2d(zout_f, zout_gpu_f, nz * 4);
            zout_inited = true;
        }
        if (cpu_need > 0) {
            if (!zout_inited) {
                h2d(zout_f, h_zout, nz * 4);
                zout_inited = true;
            } else {
                h2d(zout_gpu_f, h_zout, nz * 4);
                SyVramExpertCache::add_zout(zout_f, zout_gpu_f, nz);
            }
        }
        if (phits > 0) {
            peers->finish_decode(T, zout_f, zout_inited);
        }
        if (!zout_inited) {
            dzero(zout_f, nz * 4);
        }
        if (dump && dbg_layers) {
            wait();
            const std::string nm = "L" + std::to_string(il) + "_";
            save_npy_f32(dump_dir + "/" + nm + "z_folded.npy", h_z, {T, 1536});
            std::vector<float> ti_((size_t)T * 16);
            for (size_t i = 0; i < ti_.size(); ++i) ti_[i] = (float)h_idx[i];
            save_npy_f32(dump_dir + "/" + nm + "topk_idx.npy", ti_.data(), {T, 16});
            save_npy_f32(dump_dir + "/" + nm + "topk_w.npy", h_w, {T, 16});
            std::vector<float> hzo(nz);
            d2h(hzo.data(), zout_f, nz * 4);
            wait();
            save_npy_f32(dump_dir + "/" + nm + "z_out.npy", hzo.data(), {T, 1536});
            maybe_dump(nm + "shared_out", T, HID, F3);
        }
    }

    void mlp_layer(int il, int T) {
        if (il == 0) {
            mlp_dense0(T);
            return;
        }
        const size_t nz = (size_t)T * 1536;
        mlp_moe_pre(il, T);
        const bool gx_now = !gguf_exp && gx != nullptr && T >= gx_min_T;
        const bool can_pre = (gguf_exp && gguf_exp->can_gpu_prelaunch_vram(il - 1, T) &&
                              !dump && force_route_dir.empty());
        if (can_pre && gguf_exp->layer_all_vram(il - 1)) {
            // 100%-VRAM or zero-sync vasync layer: ZERO host sync (evw.wait() eliminated completely)!
            mlp_moe_shared(il, T);
            gguf_exp->launch_gpu_vram_pre(il - 1, T, moe_idx, moe_w, z_f, zout_f);
            gguf_exp->note_zero_sync_layer(il - 1, T);
            mlp_moe_post(il, T);
            return;
        }
        const bool gpu_only_routed = gx_now || (gguf_exp && gguf_exp->prefill_gpu_only(il - 1, T));
        sycl::event evw = Q().memcpy(h_pack, d_pack, ((size_t)T * 32 + ((gpu_only_routed && !(dump && dbg_layers)) ? 0 : nz)) * 4);
        mlp_moe_shared(il, T);
        if (can_pre) {
            gguf_exp->launch_gpu_vram_pre(il - 1, T, moe_idx, moe_w, z_f, zout_gpu_f);
            evw.wait();
            const double tc = now_s();
            gguf_exp->finish_decode_with_prelaunched_vram(il - 1, T, z_f, h_z, h_idx, h_w, zout_gpu_f, zout_f, h_zout);
            t_cpu_exp += now_s() - tc;
            mlp_moe_post(il, T);
            return;
        }
        evw.wait();
        run_routed_experts(il, T, gx_now);
        mlp_moe_post(il, T);
    }

#if HY4S_HAS_GRAPH
    GraphSet* get_or_build_graph(int p0, int T, const TreeSpec* tree = nullptr) {
        const bool is_tree = tree != nullptr && tree->M > 0;
        const int max_pos = is_tree ? (p0 + tree->max_depth() + 1) : (p0 + T);
        const bool use_list = index_on && (max_pos > index_topk);
        MlaAttnArgs a_swa, a_sp;
        a_swa.M = T; a_swa.NH = c.heads_swa; a_swa.p0 = p0; a_swa.mode = MLA_WINDOW; a_swa.window = c.window; a_swa.ring = ring; a_swa.cache_slots = ring;
        a_sp.M = T; a_sp.NH = c.heads_sparse; a_sp.p0 = p0; a_sp.mode = use_list ? MLA_LIST : MLA_CAUSAL; a_sp.kmax = index_topk; a_sp.cache_slots = slots_sparse;
        const bool v2_pre_any = (gguf_exp && gguf_exp->active() && gguf_exp->raw_v2_layers() > 0 && !gguf_exp->has_peers() && T <= l0v2::kMaxTokV2);
        GraphKey k;
        k.T = T;
        k.use_list = use_list ? 1 : 0;
        k.dfly_cap = dfly_cap ? 1 : 0;
        k.engram_on = engram_ready ? 1 : 0;
        k.is_tree = is_tree ? 1 : 0;
        k.kv_tier = (kv_resident_on && kv_using_res) ? 1 : 0;
        k.v2_prelaunch = v2_pre_any ? 1 : 0;
        // I7: Strip unused FP16 split fields when kv_fmt != KV_FP16 so short chats (< 2,048) never thrash captures!
        make_graph_key_mla_fields(kv_fmt, xe2::esimd_enabled(), a_swa, g_mla_batch_invariant != 0, k.swa_TK, k.swa_S, k.swa_tps);
        make_graph_key_mla_fields(kv_fmt, xe2::esimd_enabled(), a_sp, g_mla_batch_invariant != 0, k.sp_TK, k.sp_S, k.sp_tps);
        size_t need_ws = (kv_fmt == KV_FP16) ? std::max(mla_workspace_bytes(a_swa), mla_workspace_bytes(a_sp)) : 0u;
        if (kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) {
            MlaAttnArgs a1s = a_swa; a1s.M = 1;
            MlaAttnArgs a1p = a_sp; a1p.M = 1;
            const int s_swa = std::max(mla_v2::mla_q8_choose_splits(a_swa), mla_v2::mla_q8_choose_splits(a1s));
            const int s_sp = std::max(mla_v2::mla_q8_choose_splits(a_sp), mla_v2::mla_q8_choose_splits(a1p));
            need_ws = std::max({need_ws,
                                mla_v2::mla_q8_workspace_bytes(T, a_swa.NH, s_swa),
                                mla_v2::mla_q8_workspace_bytes(T, a_sp.NH, s_sp)});
        }
        ensure_mla_ws(need_ws);

        for (auto& gs : gcache_)
            if (gs->key == k) return gs.get();

        // Cap cache at 16 graph sets to bound driver command-buffer memory
        if (gcache_.size() >= 16) {
            wait();
            gcache_.clear();
        }

        auto record = [&](auto&& fn) -> std::unique_ptr<ExecGraph> {
            sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> cg(Q().get_context(), Q().get_device());
            cg.begin_recording(Q());
            fn();
            cg.end_recording(Q());
            return std::make_unique<ExecGraph>(cg.finalize());
        };

        try {
            wait();
            moe_idx = (int32_t*)d_pack; moe_w = d_pack + (size_t)T * 16; z_f = d_pack + (size_t)T * 32;
            auto gs = std::make_unique<GraphSet>();
            gs->key = k;
            gs->g_shared.resize(c.n_layers);
            gs->g_post_next.resize(c.n_layers);

            auto att_dev = [&](int il) {
                const bool swa = c.is_swa[il];
                attention_layer_core(il, p0, T, d_step, use_list,
                                     swa ? k.swa_TK : k.sp_TK, swa ? k.swa_S : k.sp_S, swa ? k.swa_tps : k.sp_tps, is_tree);
            };

            // 1. g_init: embed + Layer 0 (engram if on L0 + attn + dense MLP)
            gs->g_init = record([&]() {
                embed_hc_dispatch(d_ids, x, T);
                const int mo0 = engram_mod_of(0);
                if (mo0 >= 0) engram_layer(mo0, 0, T);
                att_dev(0);
                mlp_dense0(T);
            });

            // 2. g_l1_pre: Layer 1 (engram + attn + moe_pre)
            gs->g_l1_pre = record([&]() {
                const int mo1 = engram_mod_of(1);
                if (mo1 >= 0) engram_layer(mo1, 1, T);
                att_dev(1);
                mlp_moe_pre(1, T);
            });

            // 3. Per MoE layer il = 1..41: g_shared[il] (fusing zero-stall GPU VRAM prelaunch!) and g_post_next[il]
            for (int il = 1; il < c.n_layers; ++il) {
                const bool pre_il = v2_pre_any && gguf_exp->can_gpu_prelaunch_vram(il - 1, T);
                const bool all_vram_il = pre_il && gguf_exp->layer_all_vram(il - 1);
                gs->g_shared[il] = record([&]() {
                    mlp_moe_shared(il, T);
                    if (pre_il) {
                        gguf_exp->launch_gpu_vram_pre(il - 1, T, moe_idx, moe_w, z_f,
                                                      all_vram_il ? zout_f : zout_gpu_f);
                    }
                });
                gs->g_post_next[il] = record([&]() {
                    mlp_moe_post(il, T);
                    if (il + 1 < c.n_layers) {
                        const int mo = engram_mod_of(il + 1);
                        if (mo >= 0) engram_layer(mo, il + 1, T);
                        att_dev(il + 1);
                        mlp_moe_pre(il + 1, T);
                    }
                });
            }
            ++graph_captures;
            GraphSet* ret = gs.get();
            gcache_.push_back(std::move(gs));
            return ret;
        } catch (const sycl::exception& e) {
            fprintf(stderr, "[graph] capture failed (%s), falling back to eager queue\n", e.what());
            graph_enabled = false;
            return nullptr;
        }
    }

    bool forward_chunk_graphed(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        const bool is_tree = tree != nullptr && tree->M > 0;
        GraphSet* gs = get_or_build_graph(p0, T, tree);
        if (!gs) return false;
        const size_t nz = (size_t)T * 1536;
        moe_idx = (int32_t*)d_pack; moe_w = d_pack + (size_t)T * 16; z_f = d_pack + (size_t)T * 32;
        h_idx = (int32_t*)h_pack; h_w = h_pack + (size_t)T * 16; h_z = h_pack + (size_t)T * 32;

        h_step->p0 = p0;
        h_step->tree_on = is_tree ? 1 : 0;
        h_step->tree = is_tree ? tree->to_tree_pos() : TreePos{};
        h2d(d_step, h_step, sizeof(StepParams));
        h2d(d_ids, is_tree ? tree->tok : (tok_all + p0), (size_t)T * 4);
        const bool defer_eng = engram_ready;
        if (defer_eng) prefetch_engram(tok_all, p0, T, tree);

        Q().ext_oneapi_graph(*gs->g_init);

        if (defer_eng) {
            const double tw0 = now_s();
            if (!engram_prep(tok_all, p0, T, err, tree)) return false;
            t_engram_wait += now_s() - tw0;
        }

        Q().ext_oneapi_graph(*gs->g_l1_pre);
        for (int il = 1; il < c.n_layers; ++il) {
            const bool pre_il = (gs->key.v2_prelaunch != 0) && gguf_exp && gguf_exp->can_gpu_prelaunch_vram(il - 1, T);
            const bool all_vram_il = pre_il && gguf_exp->layer_all_vram(il - 1);
            if (all_vram_il) {
                // 100%-VRAM or zero-sync vasync layer: ZERO host sync! GPU executes shared + resident MoE + post/next continuously!
                Q().ext_oneapi_graph(*gs->g_shared[il]);
                gguf_exp->note_zero_sync_layer(il - 1, T);
                Q().ext_oneapi_graph(*gs->g_post_next[il]);
                continue;
            }
            sycl::event evw = Q().memcpy(h_pack, d_pack, ((size_t)T * 32 + nz) * 4);
            Q().ext_oneapi_graph(*gs->g_shared[il]);
            evw.wait();
            if (pre_il) {
                const double tc = now_s();
                gguf_exp->finish_decode_with_prelaunched_vram(il - 1, T, z_f, h_z, h_idx, h_w, zout_gpu_f, zout_f, h_zout);
                t_cpu_exp += now_s() - tc;
                if (gguf_exp->has_io_error()) {
                    err = gguf_exp->last_io_error();
                    return false;
                }
            } else {
                run_routed_experts(il, T, false);
                if (gguf_exp && gguf_exp->has_io_error()) {
                    err = gguf_exp->last_io_error();
                    return false;
                }
            }
            Q().ext_oneapi_graph(*gs->g_post_next[il]);
        }

        const bool use_list = gs->key.use_list != 0;
        last_use_list = use_list;
        if (dfly_cap) {
            cap_p0 = p0;
            cap_rows = T;
            for (int d = 0; d < 5; ++d) cap_list[d] = use_list;
        }
        ++graph_replays;
        return true;
    }
#endif

    // Process tokens [p0, p0+T) (T <= Tc) of tok_all (or Tree-8 nodes when tree != nullptr). Returns false on error.
    bool forward_chunk(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        cur_p0 = p0;
        const bool is_tree = tree != nullptr && tree->M > 0;
        if (kv_resident_on) kv_select_tier(p0 + T);
#if HY4S_HAS_GRAPH
        if (graph_enabled && T <= 8 && !dump && !tap && !prof && !prof2 && !d_hash && vis == nullptr && force_route_dir.empty()) {
            if (forward_chunk_graphed(tok_all, p0, T, err, tree)) return true;
            if (!err.empty()) return false;
            // Fallback to eager if capture disabled graph_enabled
        }
#endif
        const TreePos tp = is_tree ? tree->to_tree_pos() : TreePos{};
        h2d(d_ids, is_tree ? tree->tok : (tok_all + p0), (size_t)T * 4);
        embed_hc_dispatch(d_ids, x, T);
        if (!is_tree && vis) vis->embed(x, p0, T);
        const int eng_first_layer = engram_ready ? emeta.layers[0] : 0;
        const bool defer_eng = engram_ready && (T <= 8 || eng_first_layer > 0);
        if (defer_eng) prefetch_engram(tok_all, p0, T, tree);
        else if (engram_ready && !engram_prep(tok_all, p0, T, err, tree)) return false;
        for (int il = 0; il < c.n_layers; ++il) {
            if (defer_eng && il == std::max(1, eng_first_layer)) {
                double tw0 = now_s();
                if (!engram_prep(tok_all, p0, T, err, tree)) return false;
                t_engram_wait += now_s() - tw0;
            }
            const int mo = engram_mod_of(il);
            double ta = 0;
            if (prof) { wait(); ta = now_s(); }
            if (mo >= 0 && engram_ready) {
                { PS _q(this, "engram_layer"); engram_layer(mo, il, T); }
                maybe_dump("x_L" + std::to_string(il) + "_engram", T, 4 * HID, x, 4);
            }
            if (prof) { wait(); double tb = now_s(); p_eng += tb - ta; ta = tb; }
            attention_layer(il, p0, T, is_tree, tp);
            maybe_dump("x_L" + std::to_string(il) + "_attn", T, 4 * HID, x, 4);
            if (prof) { wait(); double tb = now_s(); (c.is_swa[il] ? p_attn_swa : p_attn_sp) += tb - ta; ta = tb; }
            mlp_layer(il, T);
            if (gguf_exp && gguf_exp->has_io_error()) {
                err = gguf_exp->last_io_error();
                return false;
            }
            maybe_dump("x_L" + std::to_string(il) + "_mlp", T, 4 * HID, x, 4);
            if (prof) { wait(); double tb = now_s(); (il == 0 ? p_mlp0 : p_moe) += tb - ta; }
        }
        hash_flush();
        return true;
    }

    bool prof = false;
    double p_eng = 0, p_attn_swa = 0, p_attn_sp = 0, p_mlp0 = 0, p_moe = 0;
    void prof_report(const char* what) {
        if (!prof) return;
        fprintf(stderr, "[prof %s] engram %.3f s | attn swa(30) %.3f s sparse(12) %.3f s | mlp0 %.3f s | moe(41) %.3f s (cpu experts %.3f s)\n",
                what, p_eng, p_attn_swa, p_attn_sp, p_mlp0, p_moe, t_cpu_exp);
        p_eng = p_attn_swa = p_attn_sp = p_mlp0 = p_moe = 0;
    }

    // Wave-B Layer-Major 8K-32K Superchunk Prefill:
    // Holds exact FP32 residual streams `sc_x` (48 KiB/tok) + `sc_shared` (12 KiB/tok) + `sc_post` (16 B/tok) in host RAM
    // so every non-VRAM RAM/SSD expert is read ONCE per superchunk instead of S times (up to 8x less SSD/PCIe I/O on 64K-128K!)
    // while processing sub-chunks s=0..S-1 in strict causal order (0-ULP exact parity with chunk-major!).
    // Leaves the last sub-chunk's final hidden state directly in `x` on GPU and outputs `last_T_out` so `head(last_T_out, ...)` works immediately.
    bool forward_prefill_layer_major(const int32_t* tok_all, int start, int T0,
                                     int& last_T_out, std::string& err,
                                     const std::function<bool(int /*done*/, int /*total*/)>& progress_cb = nullptr) {
        const int N_rem = T0 - start;
        // I14: Allow Layer-Major prefill on subsequent text-only turns of a vision chat (when vis->n_rows == 0)!
        const bool vis_has_uncached_rows = (vis != nullptr && vis->n_rows > 0);
        if (N_rem <= Tc || vis_has_uncached_rows || !g.is_gguf || !gguf_exp || !gguf_exp->all_layers_raw_v2() ||
            gguf_exp->has_peers() || dump || tap || !force_route_dir.empty()) {
            // Fall back cleanly to standard chunk-major prefill
            int done = start;
            prefetch_engram(tok_all, done, std::min(Tc, T0 - done));
            while (done < T0) {
                const int T = std::min(Tc, T0 - done);
                if (done + T < T0) prefetch_engram(tok_all, done + T, std::min(Tc, T0 - (done + T)));
                if (!forward_chunk(tok_all, done, T, err)) return false;
                done += T;
                last_T_out = T;
                if (gguf_engram_ready) gguf_eng.advance_carry(tok_all, done);
                if (progress_cb && !progress_cb(done, T0)) return true;
            }
            if (gguf_exp && gguf_exp->active()) gguf_exp->seed_prefill_heat();
            return true;
        }

        // Determine safe currently-available host RAM so Layer-Major FP32 store (~60 KiB/tok) NEVER pushes 31.5 GB hosts into swap!
        size_t avail_ram = 4ull << 30;
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            avail_ram = std::min<size_t>(ms.ullAvailPhys, ms.ullAvailPageFile);
        }
#else
        {
            std::ifstream mf("/proc/meminfo");
            std::string k, u;
            uint64_t v = 0;
            while (mf >> k >> v >> u) {
                if (k == "MemAvailable:") { avail_ram = v * 1024ull; break; }
            }
        }
#endif
        const size_t kFloor = 2560ull << 20;  // keep >= 2.5 GiB free OS headroom
        const size_t kHostPerTok = (size_t)NHC * HID * 4u + (size_t)HID * 4u + 16u + 128u;  // ~61.6 KiB/tok
        const size_t usable_ram = (avail_ram > kFloor) ? (avail_ram - kFloor) : 0;
        const int needed_sc = (N_rem + Tc - 1) / Tc;
        int max_S_ram = (usable_ram >= (size_t)Tc * kHostPerTok) ? (int)(usable_ram / ((size_t)Tc * kHostPerTok)) : 1;
        // B1.4: Enforce per-SKU TDR-safe superchunk ceiling (e.g., 8192 Windows B70, 16384 Linux B70, 2048 Windows B580).
        const int sku_max_sc = (sku_profile().sku != v3::IntelSkuV3::Unknown)
                                   ? std::max(Tc, sku_profile().max_superchunk_tokens)
                                   : 32768;
        const auto plan = l0v2::plan_layer_major_superchunk(N_rem, Tc, avail_ram, kFloor, sku_max_sc);
        int S = std::min({needed_sc, max_S_ram, std::max(1, plan.subchunks_per_super), std::max(1, sku_max_sc / std::max(1, Tc)), 8});
        if (S > 1 && S < needed_sc) {
            int p2 = 1;
            while (p2 * 2 <= S) p2 *= 2;
            S = p2;
        }

        // Allocate transient GPU superchunk buffers (xq_tok_sc, dx_tok_sc, zout_sc_dev), halving S if VRAM is tight!
        int8_t* xq_tok_sc = nullptr;
        float* dx_tok_sc = nullptr;
        float* zout_sc_dev = nullptr;
        int N_sc_cap = 0;
        while (S >= 2) {
            N_sc_cap = std::min(N_rem, S * Tc);
            xq_tok_sc = sycl::malloc_device<int8_t>((size_t)N_sc_cap * 1536u, Q());
            dx_tok_sc = sycl::malloc_device<float>((size_t)N_sc_cap * 48u, Q());
            zout_sc_dev = sycl::malloc_device<float>((size_t)N_sc_cap * 1536u, Q());
            if (xq_tok_sc && dx_tok_sc && zout_sc_dev) break;
            if (xq_tok_sc) { sycl::free(xq_tok_sc, Q()); xq_tok_sc = nullptr; }
            if (dx_tok_sc) { sycl::free(dx_tok_sc, Q()); dx_tok_sc = nullptr; }
            if (zout_sc_dev) { sycl::free(zout_sc_dev, Q()); zout_sc_dev = nullptr; }
            S /= 2;
        }
        if (S < 2) {
            // Fall back cleanly to chunk-major if RAM or VRAM cannot hold S >= 2
            int done = start;
            prefetch_engram(tok_all, done, std::min(Tc, T0 - done));
            while (done < T0) {
                const int T = std::min(Tc, T0 - done);
                if (done + T < T0) prefetch_engram(tok_all, done + T, std::min(Tc, T0 - (done + T)));
                if (!forward_chunk(tok_all, done, T, err)) return false;
                done += T;
                last_T_out = T;
                if (gguf_engram_ready) gguf_eng.advance_carry(tok_all, done);
                if (progress_cb && !progress_cb(done, T0)) return true;
            }
            if (gguf_exp && gguf_exp->active()) gguf_exp->seed_prefill_heat();
            return true;
        }

        // Cancel any speculative chunk-0 Engram prefetch from sy_main so Layer-Major owns Engram I/O cleanly!
        for (int s = 0; s < 3; ++s) {
            if (ep[s].fut.valid()) {
                if (gguf_engram_ready) gguf_eng.cancel_all();
                ep[s].fut.wait();
                ep[s].pending = false;
            }
        }

        // Direct Pinned Host USM (`sycl::malloc_host`) for `sc_x` & `sc_shared` when safe within OS pin ceiling:
        // eliminates 100% of single-threaded host bounce memcpy and enables direct PCIe Gen5 DMA (~50+ GB/s)!
        const size_t sc_x_elems = (size_t)N_sc_cap * NHC * HID;
        const size_t sc_sh_elems = (size_t)N_sc_cap * HID;
        const size_t sc_pin_bytes = (sc_x_elems + sc_sh_elems) * sizeof(float);
        const size_t max_pin_cap = std::min<size_t>(2200ull << 20, avail_ram / 3u);
        float* sc_x_pin = nullptr;
        float* sc_sh_pin = nullptr;
        std::vector<float> sc_x_vec, sc_sh_vec, sc_post, sc_w;
        std::vector<int32_t> sc_idx;
        if (sc_pin_bytes <= max_pin_cap) {
            sc_x_pin = sycl::malloc_host<float>(sc_x_elems, Q());
            if (sc_x_pin) sc_sh_pin = sycl::malloc_host<float>(sc_sh_elems, Q());
            if (sc_x_pin && !sc_sh_pin) { sycl::free(sc_x_pin, Q()); sc_x_pin = nullptr; }
        }
        const bool use_pinned_sc = (sc_x_pin != nullptr && sc_sh_pin != nullptr);
        layer_major_pinned_usm = use_pinned_sc ? 1 : 0;

        constexpr size_t kBounceBytes = 16ull << 20;
        uint8_t* h_bounce[2] = {nullptr, nullptr};
        if (!use_pinned_sc) {
            h_bounce[0] = sycl::malloc_host<uint8_t>(kBounceBytes, Q());
            if (h_bounce[0]) h_bounce[1] = sycl::malloc_host<uint8_t>(kBounceBytes, Q());
            if (!h_bounce[1] && h_bounce[0]) { sycl::free(h_bounce[0], Q()); h_bounce[0] = nullptr; }
        }

        auto free_sc_gpu = [&]() {
            if (gguf_exp) gguf_exp->clear_layer_prefetch();
            wait();
            if (xq_tok_sc) { sycl::free(xq_tok_sc, Q()); xq_tok_sc = nullptr; }
            if (dx_tok_sc) { sycl::free(dx_tok_sc, Q()); dx_tok_sc = nullptr; }
            if (zout_sc_dev) { sycl::free(zout_sc_dev, Q()); zout_sc_dev = nullptr; }
            if (sc_x_pin) { sycl::free(sc_x_pin, Q()); sc_x_pin = nullptr; }
            if (sc_sh_pin) { sycl::free(sc_sh_pin, Q()); sc_sh_pin = nullptr; }
            if (h_bounce[0]) { sycl::free(h_bounce[0], Q()); h_bounce[0] = nullptr; }
            if (h_bounce[1]) { sycl::free(h_bounce[1], Q()); h_bounce[1] = nullptr; }
        };

        try {
            if (!use_pinned_sc) {
                sc_x_vec.resize(sc_x_elems);
                sc_sh_vec.resize(sc_sh_elems);
            }
            sc_post.resize((size_t)N_sc_cap * 4u);
            sc_idx.resize((size_t)N_sc_cap * 16u);
            sc_w.resize((size_t)N_sc_cap * 16u);
        } catch (...) {
            free_sc_gpu();
            err = "layer-major host allocation failed";
            return false;
        }
        float* sc_x_ptr = use_pinned_sc ? sc_x_pin : sc_x_vec.data();
        float* sc_sh_ptr = use_pinned_sc ? sc_sh_pin : sc_sh_vec.data();

        auto fast_h2d = [&](void* dev, const void* host, size_t bytes) {
            if (use_pinned_sc) {
                Q().memcpy(dev, host, bytes);
                return;
            }
            if (!h_bounce[0] || bytes < (4ull << 20)) {
                h2d(dev, host, bytes);
                return;
            }
            sycl::event ev[2];
            bool busy[2] = {false, false};
            size_t off = 0;
            int bi = 0;
            while (off < bytes) {
                const size_t chunk = std::min(kBounceBytes, bytes - off);
                if (busy[bi]) ev[bi].wait();
                std::memcpy(h_bounce[bi], static_cast<const uint8_t*>(host) + off, chunk);
                ev[bi] = Q().memcpy(static_cast<uint8_t*>(dev) + off, h_bounce[bi], chunk);
                busy[bi] = true;
                off += chunk;
                bi ^= 1;
            }
            if (busy[0]) ev[0].wait();
            if (busy[1]) ev[1].wait();
        };

        auto fast_d2h = [&](void* host, const void* dev, size_t bytes) {
            if (use_pinned_sc) {
                Q().memcpy(host, dev, bytes);
                return;
            }
            if (!h_bounce[0] || bytes < (4ull << 20)) {
                d2h(host, dev, bytes);
                wait();
                return;
            }
            sycl::event ev[2];
            size_t pending_off[2] = {0, 0};
            size_t pending_len[2] = {0, 0};
            bool busy[2] = {false, false};
            size_t off = 0;
            int bi = 0;
            while (off < bytes) {
                const size_t chunk = std::min(kBounceBytes, bytes - off);
                if (busy[bi]) {
                    ev[bi].wait();
                    std::memcpy(static_cast<uint8_t*>(host) + pending_off[bi], h_bounce[bi], pending_len[bi]);
                    busy[bi] = false;
                }
                ev[bi] = Q().memcpy(h_bounce[bi], static_cast<const uint8_t*>(dev) + off, chunk);
                pending_off[bi] = off;
                pending_len[bi] = chunk;
                busy[bi] = true;
                off += chunk;
                bi ^= 1;
            }
            for (int k = 0; k < 2; ++k) {
                const int j = (bi + k) & 1;
                if (busy[j]) {
                    ev[j].wait();
                    std::memcpy(static_cast<uint8_t*>(host) + pending_off[j], h_bounce[j], pending_len[j]);
                }
            }
        };

        // Async background Engram prefetcher for Layer-Major modules 0..3 (layers 1, 11, 21, 31):
        // overlaps NVMe QD=64 Engram reads under Layer 0 and Layers 2..10, 12..20, 22..30!
        struct ScEngramAsync {
            int mo = -1;
            int sc_p0 = 0;
            int N_sc = 0;
            std::vector<uint8_t> raw;
            std::vector<uint8_t> valid;
            bool ok = true;
            std::string err;
            std::future<void> fut;
            void wait_done() {
                if (fut.valid()) fut.wait();
            }
        } sc_eng;

        auto launch_sc_engram = [&](int next_mo, int cur_sc_p0, int cur_N_sc, const EngramCarry& carry_snap) {
            if (!engram_ready || next_mo < 0 || next_mo >= 4) return;
            sc_eng.wait_done();
            sc_eng.mo = next_mo;
            sc_eng.sc_p0 = cur_sc_p0;
            sc_eng.N_sc = cur_N_sc;
            sc_eng.ok = true;
            sc_eng.err.clear();
            sc_eng.fut = std::async(std::launch::async, [this, &sc_eng, tok_all, next_mo, cur_sc_p0, cur_N_sc, carry_snap]() {
                std::vector<uint64_t> ids((size_t)cur_N_sc * 16u);
                sc_eng.valid.resize((size_t)cur_N_sc * 16u);
                sc_eng.raw.resize((size_t)cur_N_sc * 16u * engram_row_bytes_);
                std::string lerr;
                if (gguf_engram_ready) {
                    const uint64_t gen_snap = gguf_eng.current_gen();
                    engram_hash_gguf(gguf_eng.meta(), next_mo, tok_all, cur_sc_p0, cur_N_sc, &carry_snap, ids.data(), sc_eng.valid.data());
                    if (vis) vis->mask_engram(sc_eng.valid.data(), cur_sc_p0, cur_N_sc);
                    if (!gguf_eng.fetch_rows(ids.data(), ids.size(), sc_eng.raw.data(), lerr, gen_snap)) {
                        sc_eng.ok = false;
                        sc_eng.err = lerr;
                    }
                } else {
                    hy4::engram_hash(emeta, next_mo, tok_all, cur_sc_p0, cur_sc_p0 + cur_N_sc, ids.data(), sc_eng.valid.data());
                    if (vis) vis->mask_engram(sc_eng.valid.data(), cur_sc_p0, cur_N_sc);
                    if (!eio.fetch_raw(ids.data(), ids.size(), sc_eng.raw.data(), lerr)) {
                        sc_eng.ok = false;
                        sc_eng.err = lerr;
                    }
                }
            });
        };

        auto upload_sc_engram_sub = [&](int mo, int s_off, int T_s, int p_s, const EngramCarry& carry_snap) -> bool {
            if (!engram_ready || mo < 0 || mo >= 4) return true;
            if (sc_eng.mo == mo) {
                const double tw0 = now_s();
                sc_eng.wait_done();
                t_engram_wait += now_s() - tw0;
                if (!sc_eng.ok) {
                    err = sc_eng.err;
                    return false;
                }
                const size_t rb = engram_row_bytes_;
                Q().memcpy(d_eraw[mo], sc_eng.raw.data() + (size_t)s_off * 16u * rb, (size_t)T_s * 16u * rb);
                Q().memcpy(d_evalid[mo], sc_eng.valid.data() + (size_t)s_off * 16u, (size_t)T_s * 16u);
                return true;
            }
            return engram_prep_single_layer(mo, tok_all, p_s, T_s, &carry_snap, err);
        };

        last_superchunk_S = S;
        fprintf(stderr, "[layer-major] active: S=%d (%d tok/superchunk, %.2f GiB host FP32, %.0f MiB transient GPU, %.1fx less SSD/PCIe MoE I/O, fused_CA=1 pinned_usm=%d pin_bounce=%d async_eng=1 l_next_ce=1)\n",
                S, N_sc_cap,
                (sc_x_elems * 4.0 + sc_sh_elems * 4.0 + sc_post.size() * 4.0 + sc_idx.size() * 4.0 + sc_w.size() * 4.0) / 1073741824.0,
                ((size_t)N_sc_cap * (1536u + 48u * 4u + 1536u * 4u)) / 1048576.0,
                (double)needed_sc / (double)std::max(1, (N_rem + N_sc_cap - 1) / N_sc_cap),
                use_pinned_sc ? 1 : 0, h_bounce[0] ? 1 : 0);

        int sc_p0 = start;
        while (sc_p0 < T0) {
            const int N_sc = std::min(N_sc_cap, T0 - sc_p0);
            const int nsub = (N_sc + Tc - 1) / Tc;
            if (kv_resident_on) kv_select_tier(sc_p0 + N_sc);
            const EngramCarry carry_sc = gguf_engram_ready ? gguf_eng.save_carry() : EngramCarry{};
            ++layer_major_superchunks;

            // Start async Engram prefetch for module 0 (Layer 1) BEFORE Layer 0 begins!
            const int mo0 = engram_mod_of(0);
            const int mo1 = (c.n_layers > 1) ? engram_mod_of(1) : -1;
            if (engram_ready) {
                if (mo0 >= 0) launch_sc_engram(mo0, sc_p0, N_sc, carry_sc);
                else if (mo1 >= 0) launch_sc_engram(mo1, sc_p0, N_sc, carry_sc);
            }

            // Fused Step 0 + Layer 1 Sub-pass A: keeps `x` on GPU across Layer 0 -> Layer 1 (saves 2x sc_x copies!)
            for (int s = 0; s < nsub; ++s) {
                const int p_s = sc_p0 + s * Tc;
                const int T_s = std::min(Tc, N_sc - s * Tc);
                cur_p0 = p_s;
                h2d(d_ids, tok_all + p_s, (size_t)T_s * 4u);
                embed_hc_dispatch(d_ids, x, T_s);
                if (mo0 >= 0 && engram_ready) {
                    if (!upload_sc_engram_sub(mo0, s * Tc, T_s, p_s, carry_sc)) { sc_eng.wait_done(); free_sc_gpu(); return false; }
                    engram_layer(mo0, 0, T_s);
                }
                attention_layer(0, p_s, T_s);
                mlp_dense0(T_s);
                if (c.n_layers > 1) {
                    if (mo1 >= 0 && engram_ready) {
                        if (!upload_sc_engram_sub(mo1, s * Tc, T_s, p_s, carry_sc)) { sc_eng.wait_done(); free_sc_gpu(); return false; }
                        engram_layer(mo1, 1, T_s);
                    }
                    attention_layer(1, p_s, T_s);
                    mlp_moe_pre(1, T_s);
                    xe2_v2::quantize_tokens_f32_q81(Q(), z_f,
                                                    xq_tok_sc + (size_t)s * Tc * 1536u,
                                                    dx_tok_sc + (size_t)s * Tc * 48u, T_s, 1536);
                    mlp_moe_shared(1, T_s);
                    d2h(sc_post.data() + (size_t)s * Tc * 4u, post, (size_t)T_s * 4u * 4u);
                    d2h(sc_idx.data() + (size_t)s * Tc * 16u, moe_idx, (size_t)T_s * 16u * 4u);
                    d2h(sc_w.data() + (size_t)s * Tc * 16u, moe_w, (size_t)T_s * 16u * 4u);
                    fast_d2h(sc_sh_ptr + (size_t)s * Tc * HID, F3, (size_t)T_s * HID * 4u);
                    fast_d2h(sc_x_ptr + (size_t)s * Tc * NHC * HID, x, (size_t)T_s * NHC * HID * 4u);
                    // WDDM TDR safety flush on large superchunks (0.03 ms/subchunk -> 100% immune to >2s batch timeout!)
                    if (use_pinned_sc) wait();
                } else if (s + 1 == nsub) {
                    last_T_out = T_s;
                }
            }
            if (use_pinned_sc) wait();
            // After Layer 1 Engram (`mo=0`) completes, overlap `mo=1` (Layer 11) under Layers 2..10!
            if (engram_ready && mo1 >= 0 && mo1 + 1 < 4) {
                launch_sc_engram(mo1 + 1, sc_p0, N_sc, carry_sc);
            }

            // Step 1: MoE Layers il = 1..41 — Sub-pass B(il) + Fused Sub-pass C(il) & Sub-pass A(il+1) (2x less sc_x traffic!)
            for (int il = 1; il < c.n_layers; ++il) {
                const std::string pm = L(il) + ".mlp";

                // Sub-pass B: ONE SINGLE Layer-Major MoE sweep across ALL N_sc tokens (reads each RAM/SSD expert ONCE!)
                {
                    const double tc = now_s();
                    if (!gguf_exp->run_layer_superchunk(il - 1, N_sc, xq_tok_sc, dx_tok_sc,
                                                        sc_idx.data(), sc_w.data(), zout_sc_dev)) {
                        sc_eng.wait_done();
                        free_sc_gpu();
                        err = gguf_exp->has_io_error()
                                  ? gguf_exp->last_io_error()
                                  : ("layer-major MoE superchunk sweep failed at layer " + std::to_string(il));
                        return false;
                    }
                    t_cpu_exp += now_s() - tc;
                }

                // Overlap Layer `il+1` cold-expert H2D on L0 V2 Copy Engine (`57.1 GB/s`) under Sub-pass C(il) + Sub-pass A(il+1)!
                const bool has_next = (il + 1 < c.n_layers);
                if (has_next) {
                    gguf_exp->prefetch_layer_cold_async(il);
                }

                // Fused Sub-pass C(il) + Sub-pass A(il + 1): keeps updated `x` on GPU across the layer boundary!
                const int mo_next = has_next ? engram_mod_of(il + 1) : -1;
                for (int s = 0; s < nsub; ++s) {
                    const int p_s = sc_p0 + s * Tc;
                    const int T_s = std::min(Tc, N_sc - s * Tc);
                    fast_h2d(x, sc_x_ptr + (size_t)s * Tc * NHC * HID, (size_t)T_s * NHC * HID * 4u);
                    h2d(post, sc_post.data() + (size_t)s * Tc * 4u, (size_t)T_s * 4u * 4u);
                    fast_h2d(F3, sc_sh_ptr + (size_t)s * Tc * HID, (size_t)T_s * HID * 4u);
                    const float* zout_s = zout_sc_dev + (size_t)s * Tc * 1536u;
                    f2h(zout_s, z_h, (size_t)T_s * 1536u);
                    lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T_s);
                    add_rms_post(F2, F3, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, HID, c.rms_eps, T_s);
                    if (has_next) {
                        cur_p0 = p_s;
                        if (mo_next >= 0 && engram_ready) {
                            if (!upload_sc_engram_sub(mo_next, s * Tc, T_s, p_s, carry_sc)) { sc_eng.wait_done(); free_sc_gpu(); return false; }
                            engram_layer(mo_next, il + 1, T_s);
                        }
                        attention_layer(il + 1, p_s, T_s);
                        mlp_moe_pre(il + 1, T_s);
                        xe2_v2::quantize_tokens_f32_q81(Q(), z_f,
                                                        xq_tok_sc + (size_t)s * Tc * 1536u,
                                                        dx_tok_sc + (size_t)s * Tc * 48u, T_s, 1536);
                        mlp_moe_shared(il + 1, T_s);
                        d2h(sc_post.data() + (size_t)s * Tc * 4u, post, (size_t)T_s * 4u * 4u);
                        d2h(sc_idx.data() + (size_t)s * Tc * 16u, moe_idx, (size_t)T_s * 16u * 4u);
                        d2h(sc_w.data() + (size_t)s * Tc * 16u, moe_w, (size_t)T_s * 16u * 4u);
                        fast_d2h(sc_sh_ptr + (size_t)s * Tc * HID, F3, (size_t)T_s * HID * 4u);
                        fast_d2h(sc_x_ptr + (size_t)s * Tc * NHC * HID, x, (size_t)T_s * NHC * HID * 4u);
                        if (use_pinned_sc) wait();
                    } else if (s + 1 == nsub) {
                        // Last layer, last sub-chunk: leave `x` directly on GPU for `head(T_s, ...)`!
                        last_T_out = T_s;
                    }
                }
                if (has_next) {
                    if (use_pinned_sc) wait();
                    if (engram_ready && mo_next >= 0 && mo_next + 1 < 4) {
                        launch_sc_engram(mo_next + 1, sc_p0, N_sc, carry_sc);
                    }
                }
            }

            sc_eng.wait_done();
            sc_p0 += N_sc;
            if (gguf_engram_ready) gguf_eng.advance_carry(tok_all, sc_p0);
            wait();
            if (progress_cb && !progress_cb(sc_p0, T0)) {
                free_sc_gpu();
                return true;
            }
        }

        sc_eng.wait_done();
        free_sc_gpu();
        if (gguf_exp && gguf_exp->active()) gguf_exp->seed_prefill_heat();
        return true;
    }

    // logits of chunk positions [first, T) into d logits [(T-first)][V]
    void head(int T, int first) {
        const int n = T - first;
#if HY4S_HAS_GRAPH
        if (graph_enabled && first == 0 && n >= 1 && n <= 8 && !prof2 && !dump && !tap) {
            if (!g_head_[n]) {
                try {
                    wait();
                    sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> cg(Q().get_context(), Q().get_device());
                    cg.begin_recording(Q());
                    const float* hfn = (const float*)tw("model.hc_head.hc_head_fn");
                    const float* hsc = (const float*)tw("model.hc_head.hc_head_scale");
                    const float* hbs = (const float*)tw("model.hc_head.hc_head_base");
                    hc_pre_run(hfn, hsc, hbs, (const float*)tw("model.norm.weight"), 4, n, x, hfin, nullptr);
                    const hy4::TInfo& lm = ti("lm_head.weight");
                    if (is_gguf_fmt(lm.fmt)) gguf_kern::linear_gguf_auto(lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), hfin, logits, n, g.is_xe2_packed("lm_head.weight"));
                    else linear_auto(lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), hfin, logits, n, g.is_rp("lm_head.weight"));
                    cg.end_recording(Q());
                    g_head_[n] = std::make_unique<ExecGraph>(cg.finalize());
                    ++graph_captures;
                } catch (const sycl::exception&) {
                    graph_enabled = false;
                }
            }
            if (g_head_[n]) {
                Q().ext_oneapi_graph(*g_head_[n]);
                return;
            }
        }
#endif
        const float* hfn = (const float*)tw("model.hc_head.hc_head_fn");
        const float* hsc = (const float*)tw("model.hc_head.hc_head_scale");
        const float* hbs = (const float*)tw("model.hc_head.hc_head_base");
        const float* xs = x + (size_t)first * 4 * HID;
        { PS _q(this, "head_hc_pre"); hc_pre_run(hfn, hsc, hbs, (const float*)tw("model.norm.weight"), 4, n, xs, hfin, nullptr); }
        const hy4::TInfo& lm = ti("lm_head.weight");
        if (is_gguf_fmt(lm.fmt)) gguf_kern::linear_gguf_auto(lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), hfin, logits, n, g.is_xe2_packed("lm_head.weight"));
        else linear_auto(lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), hfin, logits, n, g.is_rp("lm_head.weight"));
    }
};

inline const char* hy4s_kv_fmt_name(int kv_fmt) {
    return kv_fmt == KV_Q8_0 ? "q8_0" : kv_fmt == KV_Q4_0 ? "q4_0" : "fp16";
}

// Rule-2 Mandatory Zero-Env Startup Feature Telemetry & Kernel Dispatch Proof (A7)
inline void print_hy4_active_features(const SyModel& g, const Runner& r,
                                      const char* drafter_name, int draft_k) {
    const auto& caps = dev_caps();
    const char* arch = caps.is_xe2_plus ? "xe2" : caps.has_xmx_sg8 ? "alchemist" : "portable";
    const bool xe2_on = xe2::esimd_enabled();
    const bool gexp_on = (r.gguf_exp && r.gguf_exp->active());
    const bool compact_on = gexp_on ? r.gguf_exp->compact_slots_active() : false;
    const int ram_prepack_exp = gexp_on ? r.gguf_exp->ram_prepacked_experts() : 0;
    const bool ram_prepack_on = gexp_on ? (ram_prepack_exp > 0 || (xe2_on && r.gguf_exp->ram_experts() == 0 && g.is_gguf)) : false;
    const bool pp_2slot = gexp_on ? r.gguf_exp->pingpong_active() : false;
    const int vram_slots = gexp_on ? r.gguf_exp->vram_slots() : 0;
    const int ram_exp = gexp_on ? r.gguf_exp->ram_experts() : 0;
    const int ssd_exp = gexp_on ? r.gguf_exp->ssd_experts() : 0;
    const bool prequant_on = (g.is_gguf && xe2_on && r.d_cur_act_q8 != nullptr && r.d_qa_act_q8 != nullptr);
    std::fprintf(stderr,
        "HY4_FLASH_ACTIVE_FEATURES backend=sycl arch=%s vram_gib=%.2f xe2_esimd=%d "
        "trunk_q8=%d trunk_q8_tensors=%zu keep_emb_host=%d xe2_packed_tensors=%zu "
        "fused_rmsnorm_quant=%d act_prequant_reuse=%d "
        "compact_slots=%d ram_prepack=%d ram_prepack_experts=%d pingpong_2slot=%d tls_io_event=1 "
        "vram_slots=%d ram_experts=%d ssd_experts=%d chunk=%d kv=%s kv_host_above=%d "
        "graph=%d drafter=%s draft_k=%d\n",
        arch, caps.global_mem / 1073741824.0, xe2_on ? 1 : 0,
        g.trunk_q8_on ? 1 : 0, g.n_q8_compressed, g.keep_emb_host_on ? 1 : 0, g.xe2_packed.size(),
        prequant_on ? 1 : 0, prequant_on ? 1 : 0,
        compact_on ? 1 : 0, ram_prepack_on ? 1 : 0, ram_prepack_exp, pp_2slot ? 1 : 0,
        vram_slots, ram_exp, ssd_exp, r.Tc, hy4s_kv_fmt_name(r.kv_fmt), r.kv_host_above,
        r.graph_enabled ? 1 : 0, drafter_name ? drafter_name : "off", draft_k);
    std::fflush(stderr);
}

inline void print_hy4_dispatch_stats(const Runner& r) {
    const xe2::DispatchStats ds = xe2::get_dispatch_stats();
    GgufExpertStats gs{};
    if (r.gguf_exp && r.gguf_exp->active()) gs = r.gguf_exp->stats();
    std::fprintf(stderr,
        "HY4_FLASH_DISPATCH_STATS dpas_hits=%llu dpas_dense_gemm=%llu dpas_dense_gemv=%llu "
        "dpas_moe_dec=%llu dpas_moe_pf=%llu bf16_mv=%llu "
        "fused_rmsnorm_quant=%llu prequant_reuse=%llu graph_replays=%llu "
        "ram_prepack_hits=%llu pingpong_waves=%llu compact_vram_saved_mib=%.1f "
        "vram_hits=%llu ram_hits=%llu ssd_hits=%llu promotions=%llu\n",
        (unsigned long long)ds.dpas_total(),
        (unsigned long long)ds.dpas_dense_gemm,
        (unsigned long long)ds.dpas_dense_gemv,
        (unsigned long long)ds.dpas_moe_dec,
        (unsigned long long)ds.dpas_moe_pf,
        (unsigned long long)ds.bf16_mv,
        (unsigned long long)ds.fused_rmsnorm_quant,
        (unsigned long long)r.prequant_reuse_hits,
        (unsigned long long)r.graph_replays,
        (unsigned long long)gs.ram_prepack_hits,
        (unsigned long long)gs.pingpong_waves,
        gs.compact_vram_saved_bytes / 1048576.0,
        (unsigned long long)gs.vram_hits,
        (unsigned long long)gs.cpu_ram_hits,
        (unsigned long long)gs.cpu_ssd_hits,
        (unsigned long long)gs.promotions);
    std::fflush(stderr);
}

inline void print_hy4_v2_active_features(const SyModel& g, const Runner& r,
                                         const char* drafter_name, int draft_k) {
    const auto& caps = dev_caps();
    const char* arch = caps.is_xe2_plus ? "xe2" : caps.has_xmx_sg8 ? "alchemist" : "portable";
    const bool gexp_on = (r.gguf_exp && r.gguf_exp->active());
    const auto ce = gexp_on ? r.gguf_exp->copy_engine_info() : l0v2::CopyEngineInfo{};
    const int raw_layers = gexp_on ? r.gguf_exp->raw_v2_layers() : 0;
    const int ring_slots = gexp_on ? r.gguf_exp->stream_ring_slots() : 0;
    const int vram_slots = gexp_on ? r.gguf_exp->vram_slots() : 0;
    const int ram_exp = gexp_on ? r.gguf_exp->ram_experts() : 0;
    const int ssd_exp = gexp_on ? r.gguf_exp->ssd_experts() : 0;
    const GgufExpertStats gs = gexp_on ? r.gguf_exp->stats() : GgufExpertStats{};
    std::fprintf(stderr,
        "HY4_FLASH_V2_ACTIVE_FEATURES backend=sycl arch=%s vram_gib=%.2f "
        "raw_moe_v2=%d raw_moe_v2_layers=%d raw_vram_reclaimed_mib=%.1f raw_ram_reclaimed_mib=%.1f "
        "mla_q8_esimd=%d indexer_xmx_v2=%d bf16_xmx_v2=%d "
        "l0_v2=%d copy_engine=%d direct_l0=%d stream_ring_slots=%d "
        "gpu_router_v2=1 gpu_prelaunch_vram=%d layer_major_avail=%d "
        "async_promo_v2=%d route_prior=%.3f expert_mask=%d "
        "dfly_b_eq_k=%d kv=%s vram_slots=%d ram_experts=%d ssd_experts=%d "
        "graph=%d drafter=%s draft_k=%d\n",
        arch, caps.global_mem / 1073741824.0,
        (raw_layers > 0) ? 1 : 0, raw_layers,
        gs.raw_vram_reclaimed_bytes / 1048576.0, gs.raw_ram_reclaimed_bytes / 1048576.0,
        (r.kv_fmt == KV_Q8_0 && xe2::esimd_enabled()) ? 1 : 0,
        xe2::esimd_enabled() ? 1 : 0,
        (g.is_gguf && xe2::esimd_enabled()) ? 1 : 0,
        ce.l0_v2_detected ? 1 : 0, ce.using_copy_engine ? 1 : 0, ce.using_direct_l0 ? 1 : 0, ring_slots,
        (gexp_on && raw_layers > 0 && !r.gguf_exp->has_peers()) ? 1 : 0,
        (gexp_on && r.gguf_exp->all_layers_raw_v2() && !r.gguf_exp->has_peers()) ? 1 : 0,
        (gexp_on && ce.initialized) ? 1 : 0, r.route_prior_lambda,
        (gexp_on && r.gguf_exp->expert_mask_active()) ? 1 : 0,
        (drafter_name && std::string(drafter_name) == "dfly2.1") ? 1 : 0,
        hy4s_kv_fmt_name(r.kv_fmt), vram_slots, ram_exp, ssd_exp,
        r.graph_enabled ? 1 : 0, drafter_name ? drafter_name : "off", draft_k);
    std::fflush(stderr);
}

inline void print_hy4_v2_dispatch_stats(const Runner& r) {
    const auto mv = xe2_v2::get_moe_v2_stats();
    const auto ml = mla_v2::get_mla_v2_stats();
    const auto l0 = l0v2::get_l0v2_stats();
    GgufExpertStats gs{};
    if (r.gguf_exp && r.gguf_exp->active()) gs = r.gguf_exp->stats();
    std::fprintf(stderr,
        "HY4_FLASH_V2_DISPATCH_STATS raw_gu_fused=%llu raw_gu_mixed=%llu raw_dn=%llu raw_dec=%llu "
        "mt4=%llu mt8=%llu q3k_folded=%llu iq2s_l1=%llu q1_0_raw=%llu tok_quant_once=%llu "
        "mla_q8_esimd=%llu mla_q8_splitk=%llu indexer_xmx=%llu bf16_xmx_gemv=%llu bf16_xmx_gemm=%llu "
        "gpu_router=%llu gpu_prep_jobs=%llu gpu_res_dec_layers=%llu "
        "ce_waves=%llu ce_ring_slots=%llu ce_mb=%.1f "
        "layer_major_sc=%llu layer_major_S=%d layer_major_sweeps=%llu "
        "raw_vram_reclaimed_mib=%.1f raw_ram_reclaimed_mib=%.1f "
        "prefill_heat_seeded=%llu async_promo_queued=%llu async_promo_landed=%llu "
        "dfly_b_eq_k=%llu dfly_prequant_reuse=%llu\n",
        (unsigned long long)mv.raw_gu_fused_launches,
        (unsigned long long)mv.raw_gu_mixed_launches,
        (unsigned long long)mv.raw_dn_launches,
        (unsigned long long)mv.raw_dec_launches,
        (unsigned long long)mv.mt4_launches,
        (unsigned long long)mv.mt8_launches,
        (unsigned long long)mv.q3k_folded_launches,
        (unsigned long long)mv.iq2s_l1_launches,
        (unsigned long long)mv.q1_0_raw_launches,
        (unsigned long long)mv.tokens_quantized_once,
        (unsigned long long)ml.mla_q8_esimd_launches,
        (unsigned long long)ml.mla_q8_splitk_merges,
        (unsigned long long)ml.indexer_xmx_launches,
        (unsigned long long)ml.bf16_xmx_gemv_launches,
        (unsigned long long)ml.bf16_xmx_gemm_launches,
        (unsigned long long)l0.gpu_router_calls,
        (unsigned long long)l0.gpu_prep_jobs_calls,
        (unsigned long long)gs.gpu_resident_dec_layers,
        (unsigned long long)gs.ce_waves,
        (unsigned long long)gs.ce_ring_slots_submitted,
        gs.ce_bytes_transferred / 1048576.0,
        (unsigned long long)r.layer_major_superchunks,
        r.last_superchunk_S,
        (unsigned long long)gs.layer_major_sweeps,
        gs.raw_vram_reclaimed_bytes / 1048576.0,
        gs.raw_ram_reclaimed_bytes / 1048576.0,
        (unsigned long long)gs.prefill_heat_seeded,
        (unsigned long long)gs.async_promo_queued,
        (unsigned long long)gs.async_promo_landed,
        (unsigned long long)r.dfly_b_eq_k_calls,
        (unsigned long long)r.dfly_prequant_reuse_hits);
    std::fflush(stderr);
}

// ARCH-18 Option 2 (V3) Zero-Env Startup Feature Telemetry & Kernel Dispatch Proof (Rule 2.2)
inline void print_hy4_v3_active_features(const SyModel& g, const Runner& r,
                                         const char* drafter_name, int draft_k,
                                         bool session_3tier_on = false) {
    const auto& sp = sku_profile();
    const bool gexp_on = (r.gguf_exp && r.gguf_exp->active());
    const int dec_v3_layers = gexp_on ? r.gguf_exp->dec_v3_layers() : 0;
    const int full_vram_l = gexp_on ? r.gguf_exp->full_vram_layers() : 0;
    const int vasync_l = gexp_on ? r.gguf_exp->vasync_layers() : 0;
    const int usm_exp = gexp_on ? r.gguf_exp->usm_pinned_experts() : 0;
    const char* cpu_tier = gexp_on ? r.gguf_exp->fused_cpu_tier_name() : turbo_v3::fused_cpu_active_tier_name_v3();
    const char* dio_be = gexp_on ? r.gguf_exp->direct_io_backend_name() : "none";
    std::fprintf(stderr,
        "HY4_FLASH_V3_ACTIVE_FEATURES backend=sycl sku=%s arch_tag=%s vram_gib=%.2f "
        "b11_bf16_gate=1 b13_big_fill_zero=1 mla_xmx_v3=%d moe_dec_v3=%d moe_dec_v3_layers=%d "
        "hybrid_vram_packer=%d full_vram_layers=%d vasync_layers=%d usm_pinned_experts=%d "
        "fused_gu_cpu=1 fused_cpu_tier=%s direct_io_backend=%s "
        "dfly_slim=%d dfly_slim_tensors=%d dfly_slim_saved_mib=%.1f "
        "suffix_sam_v2=1 split_kv_2k_clamp=1 dual_think_platt=1 "
        "vision_512_subchunk=1 session_3tier=%d kv=%s drafter=%s draft_k=%d\n",
        sp.sku_name, sp.arch_tag, dev_caps().global_mem / 1073741824.0,
        (g.is_gguf && xe2::esimd_enabled()) ? 1 : 0,
        (dec_v3_layers > 0) ? 1 : 0, dec_v3_layers,
        (full_vram_l > 0) ? 1 : 0, full_vram_l, vasync_l, usm_exp,
        cpu_tier, dio_be,
        r.dfly_slim_stats.enabled ? 1 : 0, r.dfly_slim_stats.tensors_slimmed,
        r.dfly_slim_stats.bytes_saved / 1048576.0,
        session_3tier_on ? 1 : 0, hy4s_kv_fmt_name(r.kv_fmt),
        drafter_name ? drafter_name : "off", draft_k);
    std::fflush(stderr);
}

inline void print_hy4_v3_dispatch_stats(const Runner& r) {
    const auto mx = mla_v3::get_mla_xmx_v3_stats();
    const auto md = xe2_v3::get_moe_decode_v3_stats();
    const auto ds = xe2::get_dispatch_stats();
    GgufExpertStats gs{};
    if (r.gguf_exp && r.gguf_exp->active()) gs = r.gguf_exp->stats();
    const auto& dt = r.dfly_turbo_stats;
    std::fprintf(stderr,
        "HY4_FLASH_V3_DISPATCH_STATS b11_bf16_mv=%llu "
        "mla_prep_q_xmx_v3=%llu mla_vup_xmx_v3=%llu mla_v3_iq4=%llu "
        "moe_dec_v3_prep_quant=%llu moe_dec_v3_gu_ks2=%llu moe_dec_v3_gu_mix=%llu "
        "moe_dec_v3_dn_ks2=%llu moe_dec_v3_scatter=%llu moe_dec_v3_r1=%llu moe_dec_v3_r4=%llu moe_dec_v3_r8=%llu "
        "full_vram_layers=%d vasync_layers=%d evw_waits_avoided=%llu "
        "full_vram_zero_sync_runs=%llu vasync_zero_sync_runs=%llu "
        "fused_gu_cpu_exps=%llu fused_gu_cpu_toks=%llu "
        "direct_io_batches=%llu direct_io_mb=%.1f page_cache_evicted_mb=%.1f "
        "dfly_slim_saved_mib=%.1f sam_bypass_hits=%llu sam_tok_acc=%llu "
        "split_kv_clamped=%llu split_kv_engaged=%llu platt_think_upd=%llu platt_ans_upd=%llu\n",
        (unsigned long long)ds.bf16_mv,
        (unsigned long long)mx.prep_q_xmx_launches,
        (unsigned long long)mx.vup_xmx_launches,
        (unsigned long long)(mx.prep_q_iq4_nl_launches + mx.vup_iq4_nl_launches),
        (unsigned long long)md.prep_quant_fused_launches,
        (unsigned long long)md.gu_fused_ks2_launches,
        (unsigned long long)md.gu_mixed_ks2_launches,
        (unsigned long long)md.dn_ks2_launches,
        (unsigned long long)md.scatter_launches,
        (unsigned long long)md.r1_calls,
        (unsigned long long)md.r4_calls,
        (unsigned long long)md.r8_calls,
        gs.full_vram_layers, gs.vasync_layers,
        (unsigned long long)gs.wddm_evw_waits_avoided,
        (unsigned long long)gs.full_vram_zero_sync_layers_run,
        (unsigned long long)gs.vasync_zero_sync_layers_run,
        (unsigned long long)gs.fused_gu_cpu_experts,
        (unsigned long long)gs.fused_gu_cpu_tokens,
        (unsigned long long)gs.direct_io_batches,
        gs.direct_io_bytes / 1048576.0,
        gs.page_cache_evicted_bytes / 1048576.0,
        r.dfly_slim_stats.bytes_saved / 1048576.0,
        (unsigned long long)dt.sam_bypass_hits,
        (unsigned long long)dt.sam_tokens_accepted,
        (unsigned long long)dt.split_kv_clamped_rounds,
        (unsigned long long)dt.split_kv_engaged_rounds,
        (unsigned long long)dt.platt_think_updates,
        (unsigned long long)dt.platt_answer_updates);
    std::fflush(stderr);
}

// ARCH-21 (B70 SYCL Prefill Turbo) Zero-Env Startup Feature Telemetry & Kernel Dispatch Proof (Rule 2.2)
inline void print_hy4_pp_turbo_active_features(const SyModel& g, const Runner& r) {
    const auto& sp = sku_profile();
    const bool xe2_on = xe2::esimd_enabled();
    const bool gexp_on = (r.gguf_exp && r.gguf_exp->active());
    std::fprintf(stderr,
        "HY4_FLASH_PP_TURBO_ACTIVE_FEATURES backend=sycl sku=%s arch_tag=%s vram_gib=%.2f "
        "b25_swiz64x128=%d f32_esimd_gemm=%d unabs_flash_mla=%d mla_q8_pf_fast=%d "
        "engram_qd64=%d layer_major_max_sc=%d l_next_ce_prefetch=%d pf_prequant_reuse=%d\n",
        sp.sku_name, sp.arch_tag, dev_caps().global_mem / 1073741824.0,
        (g.is_gguf && xe2_on) ? 1 : 0,
        xe2_on ? 1 : 0,
        (g.is_gguf && xe2_on) ? 1 : 0,
        (r.kv_fmt == KV_Q8_0 && xe2_on) ? 1 : 0,
        r.gguf_engram_ready ? 1 : 0,
        sp.max_superchunk_tokens,
        (gexp_on && r.gguf_exp->all_layers_raw_v2() && !r.gguf_exp->has_peers()) ? 1 : 0,
        (r.d_cur_grp_q8 != nullptr) ? 1 : 0);
    std::fflush(stderr);
}

inline void print_hy4_pp_turbo_dispatch_stats(const Runner& r) {
    const auto ds = xe2::get_dispatch_stats();
    const auto fm = flash_mla::get_flash_mla_stats();
    const auto ml = mla_v2::get_mla_v2_stats();
    GgufExpertStats gs{};
    if (r.gguf_exp && r.gguf_exp->active()) gs = r.gguf_exp->stats();
    const uint64_t eng_qd64 = r.gguf_engram_ready ? r.gguf_eng.stats().qd64_batches : 0ull;
    std::fprintf(stderr,
        "HY4_FLASH_PP_TURBO_DISPATCH_STATS swiz64x128_q8=%llu swiz64x128_q4=%llu "
        "f32_esimd_gemm=%llu unabs_flash_mla=%llu unabs_swa=%llu unabs_causal=%llu unabs_kv_gemm=%llu "
        "mla_q8_pf_fast=%llu engram_qd64_batches=%llu l_next_ce_prefetch=%llu l_next_ce_prefetch_exps=%llu "
        "layer_major_S=%d layer_major_pinned_usm=%d pf_prequant_reuse=%llu\n",
        (unsigned long long)ds.swiz64x128_q8,
        (unsigned long long)ds.swiz64x128_q4,
        (unsigned long long)ds.f32_esimd_gemm,
        (unsigned long long)fm.unabs_calls,
        (unsigned long long)fm.unabs_swa_calls,
        (unsigned long long)fm.unabs_causal_calls,
        (unsigned long long)fm.kv_gemm_calls,
        (unsigned long long)ml.mla_q8_pf_fast_launches,
        (unsigned long long)eng_qd64,
        (unsigned long long)gs.l_next_ce_prefetch,
        (unsigned long long)gs.l_next_ce_prefetch_experts,
        r.last_superchunk_S,
        r.layer_major_pinned_usm,
        (unsigned long long)r.pf_prequant_reuse_hits);
    std::fflush(stderr);
}

// W0123 Review-Closure Rule-2 Zero-Env Telemetry (F13, I2, I4, I5, I6, I7, I10, I11, I12, I13, I14, I15, I16, I17)
inline void print_hy4_w0123_active_features(const Runner& r, const char* drafter_name) {
    const auto& sp = sku_profile();
    const bool gexp_on = (r.gguf_exp && r.gguf_exp->active());
    std::fprintf(stderr,
        "HY4_FLASH_SYCL_W0123_ACTIVE_FEATURES backend=sycl sku=%s arch_tag=%s vram_gib=%.2f "
        "f13_draft_off_strict=1 i2_vram_evict_to_ram=%d i4_2card_layout_aligned=1 "
        "i5_dfly_capture_exclude=1 i5_plain_probe_64=1 i6_dead_mtp_removed=1 "
        "i7_q8_graph_key_trimmed=1 i10_all_layer_warmup=%d i11_cpu_spin_rowsplit=%d "
        "i12_b60_21gib_kv_size=1 i13_exact_sampled_fullvocab=1 i14_vision_slice_scoped=1 "
        "i15_alchemist_fallback=%d i16_oom_err_stdout=1 i17_ssd_err_and_nan_guard=1 "
        "drafter=%s kv=%s kv_host_above=%d\n",
        sp.sku_name, sp.arch_tag, dev_caps().global_mem / 1073741824.0,
        gexp_on ? 1 : 0, gexp_on ? 1 : 0, gexp_on ? 1 : 0,
        sp.is_xe2_plus ? 0 : 1,
        drafter_name ? drafter_name : "off", hy4s_kv_fmt_name(r.kv_fmt), r.kv_host_above);
    std::fflush(stderr);
}

inline void print_hy4_w0123_dispatch_stats(const Runner& r,
                                           uint64_t dfly_cap_excl = 0,
                                           uint64_t dfly_plain_probes = 0) {
    GgufExpertStats gs{};
    if (r.gguf_exp && r.gguf_exp->active()) gs = r.gguf_exp->stats();
    std::fprintf(stderr,
        "HY4_FLASH_SYCL_W0123_DISPATCH_STATS vram_evicts_to_ram=%llu ram_swaps_ssd=%llu "
        "prefill_warmup_swaps=%llu cpu_spin_wakes=%llu cpu_sleep_wakes=%llu "
        "cpu_row_split_dispatches=%llu cpu_row_split_chunks=%llu "
        "graph_captures=%llu graph_replays=%llu dfly_cap_excluded=%llu dfly_plain_probes=%llu "
        "ssd_read_errors=%llu\n",
        (unsigned long long)gs.vram_evicts_to_ram,
        (unsigned long long)gs.ram_swaps_from_ssd_promo,
        (unsigned long long)gs.prefill_warmup_swaps,
        (unsigned long long)gs.cpu_pool_spin_wakes,
        (unsigned long long)gs.cpu_pool_sleep_wakes,
        (unsigned long long)gs.cpu_row_split_dispatches,
        (unsigned long long)gs.cpu_row_split_chunks,
        (unsigned long long)r.graph_captures,
        (unsigned long long)r.graph_replays,
        (unsigned long long)dfly_cap_excl,
        (unsigned long long)dfly_plain_probes,
        (unsigned long long)gs.ssd_read_errors);
    std::fflush(stderr);
}

}  // namespace hy4s
