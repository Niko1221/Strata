// metal/src/engine/window.cpp - the decode window on Metal: Verifier::init/run/commit's Metal side (the one backend
// hook, src/core/verify.cpp under STRATA_GPU_METAL).  Everything above it - the decode loop, MTP control, the serve
// protocol, the PLE table reads, the file tier - is the shared host code.
//
// The window is mac-kern's chain (metal/kernels, tests/token_chain.cpp) on the model GGUF itself: shard 1 is mmapped
// and wrapped no-copy as one MTLBuffer, every weight is read where it lies (unified memory: no upload, no expert
// cache), and one window is encoded as a dependency graph in one command buffer.  Its own state lives here (the GDN
// recurrence and conv history, the int8 K/V and the indexer per QSA layer, the PLE history): the engine's
// SessionState buffers are not used by it, except the PLE token window (ss.ple_prev) and table.
//
// First version (MAC-PLAN Phase 3 start): windows of one token (no MTP drafts yet: --mtp-max-t 1), greedy.  The PLE
// block's projections run on the GPU; its norms, gate and conv (10240 values) on the CPU between two command buffers
// (layer 0 | layers 1..47 + head).
#include "gguf_lite.h"
#include "mtl_rt.h"
#include "moe_tiles.h"
#include "resource_path.h"
#include "ref_quant.h"
#include "arena_budget.h"
#include "f16_auto.h"
#include "prompt_v6_types.h"
#include "ple_conv_kw.h"
#include "stream.h"
#if defined(STRATA_Q4_LITE)
#include "sx_stream.h"
#endif
#include "geo.h"
#include "msl_libs.h"
#include "loop_vhead.h"
#include "../../../src/image/vae/safetensors_lite.hpp"   // --loop-adapter (loop.inc)
#include <fstream>
#include "../../tests/coop_probe.h"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/weights.hpp"
#include "strata/core/progress.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/session.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/token_mask.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/kqp_switches.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/sampler.hpp"
#if defined(STRATA_Q4_LITE)
#include "strata/kernels/cvec.hpp"
#endif
namespace strata::gpu { void* host_view(const void* device_pointer); }
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <libproc.h>
#include <future>
#include <signal.h>
#include <unistd.h>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::gpu {
uint64_t purge_device_allocations(size_t min_bytes);   // metal/src/gpu/runtime.cpp
#if defined(STRATA_Q4_LITE)
void set_oom_reclaimer(uint64_t (*fn)(void*, size_t), void* user);
#endif
}  // namespace strata::gpu

namespace {
std::string engine_msl_dir() { return strata_metal::resource("STRATA_METAL_ENGINE_KERNELS", "engine-msl", STRATA_METAL_ENGINE_KERNELS_DEFAULT); }
}  // namespace

namespace strata::metal_engine {
#if defined(STRATA_Q4_LITE)
void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr);
uint64_t metal_cvec_gen();
void metal_cvec_copy_tables(std::vector<float>& dir, std::vector<float>& s, int& on);
#endif

// The prompt GDN scan kernel, chosen by chip and prompt length (gdn_prompt.metal, gdn_scan_r<IB, TB>; every choice is
// bit-identical to gdn_scanr_4: the token order and the arithmetic are the same, only the staged block size TB changes, which
// changes the threadgroup memory a core can hold at once).  Measured by metal/tests/gdn_chunk_bench:
//   Apple M4 (the base chip): gdn_scanr_4_8, 1.16x on the scan, 1.11x on the GDN prompt stage, T 512..32K
//   Apple M5 Max: gdn_scanr_4_4 from T >= 4096 (1.04x at 4K, 1.10x at 16K); below that the default is as fast
//   anything else (other chips, unknown names): gdn_scanr_4 as before
// STRATA_METAL_GDN_SCAN=<gdn_scanr_4 | gdn_scanr_4_8 | gdn_scanr_4_4 | gdn_scanr_4_2> forces a kernel (A/B and diagnosis).
static const char* gdn_scan_name(const std::string& device, int T) {
    static const std::string forced = [] {
        const char* e = std::getenv("STRATA_METAL_GDN_SCAN");
        const std::string s = e ? e : "";
        return (s == "gdn_scanr_4" || s == "gdn_scanr_4_8" || s == "gdn_scanr_4_4" || s == "gdn_scanr_4_2") ? s : std::string();
    }();
    if (!forced.empty()) return forced.c_str();
    if (device == "Apple M4") return "gdn_scanr_4_8";
    if (device == "Apple M1 Ultra") return "gdn_scanr_4_8";
    if (device == "Apple M5 Max" && T >= 4096) return "gdn_scanr_4_4";
    return "gdn_scanr_4";
}

// The M5 / M1 Ultra dense GEMM tiles for the prompt (bit-identical to the 64 x 64 tile: the tile only splits the output).
// STRATA_METAL_GEMM_TILES=0 keeps the old tiles everywhere.
static void gemm_tile(const std::string& device, int Nn, int K, int& tm, int& tn, int& sg) {
    static const bool off = [] { const char* e = std::getenv("STRATA_METAL_GEMM_TILES"); return e && std::string(e) == "0"; }();
    if (off) return;
    if (device.rfind("Apple M5", 0) == 0) {
        if (Nn == strata_metal::geo::N && K == strata_metal::geo::ZV) { tm = 64; tn = 128; sg = 4; }
        else if (Nn >= 6144) { tm = 128; tn = 64; sg = 4; }
    } else if (device == "Apple M1 Ultra") {
        // mm_bench on M1 Ultra: 64_32_2 hits 14.38 TFLOP/s (vs 64_64_4 13.97) and doubles grid occupancy for narrow N (hc_down N=260, K=8192)
        if (Nn >= 128 && Nn <= 512 && K >= 2048) { tm = 64; tn = 32; sg = 2; }
        else if (Nn >= 2048) { tm = 64; tn = 32; sg = 2; }
    }
}
// The four GDN input projections (qkv, z, alpha, beta) as ONE GEMM with a 16480 float output row (M5 family: 3.09 -> 2.87 ms a layer at
// T = 2048; gdn_pre / gdn_post read the pieces at that stride, function constant 7).  Bit-identical to the separate GEMMs.
// STRATA_METAL_GDN_FUSE=0 keeps the separate ones, =1 forces on.
static bool gdn_fused_inputs(const std::string& device) {
    static const char* e = std::getenv("STRATA_METAL_GDN_FUSE");
    if (e && std::string(e) == "0") return false;
    if (e && std::string(e) == "1") return true;
    return device.rfind("Apple M5", 0) == 0 || device.rfind("Apple M4", 0) == 0 || device == "Apple M1 Ultra";
}

namespace {

int g_slot_cap = 0;   // --batch N: the window keeps N + 1 sequences' running states side by side (set_batch_slots)

// Q4-KQ: the kernel sources define STRATA_KQ_DOWN to instantiate the K-quant / IQ4_XS / IQ3_S down experts (moe.metal, moe_mm.metal).
// The host asks for them only when a layer's down tensor has one of those types, so a Flash-Next set (Q5_1 / Q5_0 / Q8_0 / IQ4_NL / Q2_0
// downs) compiles the same kernel text as before and pays nothing for them.
std::string kq_down_prelude(const gguf::File& f) {
    for (int l = 0; l < 128; ++l) {
        const gguf::Tensor* t = f.find("blk." + std::to_string(l) + ".ffn_down_exps.weight");
        if (!t) continue;
        if (t->type == ref::Q2_K || t->type == ref::Q3_K || t->type == ref::Q4_K || t->type == ref::Q5_K || t->type == ref::Q6_K || t->type == ref::IQ3_S ||
            t->type == ref::IQ4_XS)
            return "#define STRATA_KQ_DOWN 1\n";
    }
    return "";
}

// A resident window (STRATA_METAL_STREAM=0, or a Mac whose memory holds the model) reads the model itself too: the device
// copies the shared host code uploaded for the CUDA-shaped kernels (the expert cache, the pack's dense pool, the native head)
// are never read on Metal, as in streaming, where stream_arena gives them back.  Give them back once here as well: on a
// 32 GB M1 Pro with GSQ-RCO resident they were ~15 GB, and macOS swapped.  STRATA_METAL_KEEP_HOST_WEIGHTS=1 keeps them.
void resident_purge() {
    static bool done = false;
    if (done) return;
    done = true;
    if (std::getenv("STRATA_METAL_KEEP_HOST_WEIGHTS") && std::string(std::getenv("STRATA_METAL_KEEP_HOST_WEIGHTS")) == "1") return;
    const uint64_t g = strata::gpu::purge_device_allocations(32u << 20);
    std::fprintf(stderr, "strata metal: resident window: %.2f GB of the host code's device weight copies given back (unused by the "
                         "Metal window)\n", g / 1e9);
}

namespace geo = strata_metal::geo;   // engine/geo.h: the shape this build is compiled for (kCompiledGeometry); Flash-Next's numbers by default
constexpr int N = geo::N, HC = geo::HC, LR = geo::LR, NFF = geo::NFF, TOPK = geo::TOPK, NEXP = geo::NEXP,
              MAXT = strata::kernels::kWindowMaxT, NVOCAB_MAX = 248320;
constexpr int G_NL = geo::NL, G_QI = geo::QI, G_NGDN = geo::NGDN, G_SS = geo::SS, G_HK = geo::HK, G_HV = geo::HV, G_CONV = geo::CONV,
              G_ZV = geo::ZV, G_GDNF = geo::GDN_FUSED, G_QH = geo::QH, G_QKV = geo::QKV, G_QD = geo::QD, G_IH = geo::IH, G_ID = geo::ID,
              G_BUD = geo::BUD, G_QCHUNKS = geo::QCHUNKS, G_QCHUNKS2 = geo::QCHUNKS2, G_QPREP = geo::QPREP, G_HCD = geo::HCD, G_QFULL = geo::QFULL, G_QOUT = geo::QOUT,
              G_KV = geo::KV, G_IQR = geo::IQR;
constexpr int kTopkSplit = 32, kTopkSlot = (G_BUD + 3) / 4 + 8;   // qsa2.metal TOPK_SPLIT / TOPK_SLOT
// bytes of the running state of one sequence, per layer
constexpr size_t GST_B = (size_t) 4 * G_SS * G_HV * G_SS;                       // GDN recurrence
constexpr size_t HIST_B = (size_t) 4 * G_CONV * 3;                              // GDN conv history
constexpr size_t PLEH_B = (size_t) 4 * strata::kernels::NG_HIST * G_HCD;        // PLE history
constexpr size_t TAIL_B = (size_t) 32 * 4 * G_ID;                               // indexer raw tail (32-cell ring; safe for speculative T <= 28)
constexpr size_t DEAD_B = (size_t) 4 * G_ID;                                    // indexer tail-block key
constexpr int P_NG = 0, P_MAXE = 640, P_GEXP = 16, P_GSTART = P_GEXP + P_MAXE, P_ETOK = P_GSTART + P_MAXE + 4,
              P_EW = P_ETOK + P_MAXE, P_TOKENT = P_EW + P_MAXE,
              P_ICOLD_GU = P_TOKENT + P_MAXE, P_IHOT_GU = P_ICOLD_GU + 4,
              P_ICOLD_DN = P_IHOT_GU + 4, P_IHOT_DN = P_ICOLD_DN + 4,
              P_COLD_G = P_IHOT_DN + 4, P_HOT_G = P_COLD_G + P_MAXE,
              P_INTS = P_HOT_G + P_MAXE, P_IGU = 4, P_IDN = 8;
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct GrArgs { uint32_t n_embd, hc, hc_lr, n_tok, apply; float eps; };
struct MoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff, n_tok, topk, n_expert, gx_gu, gx_dn, pad;
};
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
struct GlueArgs { uint32_t n, n_tok, n_embd, topk; };
struct ArgArgs { uint32_t n_vocab, parts; };
// the routed gate/up's i-quant grids from constant memory (QUANT_CTAB, function constant 23 of quant.metal): bitwise
// the threadgroup copy's values, 3-7% faster on the M5 Max; STRATA_METAL_CTAB=0 turns it off
bool g_apple7 = false;
bool metal_ctab() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_METAL_CTAB");
        return !(e && std::string(e) == "0");
    }();
    return on;
}
// STRATA_METAL_F16=1: use gemv16 for eligible dense GEMVs in decode windows and, unless
// STRATA_METAL_MTP_F16=0, the MTP drafter. The writers also prepare half planes (function constant 25); gemv16 decodes
// weights and inputs to half, accumulates each unit in half, then scales and
// reduces in float. Streamed IQ4_XS opts into this path for the Level 3 quality gate; streamed routed experts stay
// FP32. Unset: retain the resident IQ3_S / Q2_0 auto policy and opt in streamed IQ4_XS. STRATA_METAL_F16=0 turns
// it off; =1 turns it on for any pack. Existing resident M5 Max results: decode +9 to +15% for Q2_0 and +9 to +12%
// for IQ3_S, with top-1 agreement 97.1% / 96.2% and mean KL 0.009 / 0.016 against FP32.
bool g_f16_auto = false;
bool metal_f16() {
    static const int mode = [] { const char* e = std::getenv("STRATA_METAL_F16"); return e == nullptr || *e == '\0' ? -1 : (std::string(e) == "1" ? 1 : 0); }();
    return mode == 1 || (mode < 0 && g_f16_auto);
}
// the half plane a format reads: 0 raw, 1 x * 4^-(i % 4), 2 x * 2^-8 at odd i; -1 no fp16 decode
int x16_kind(int ty) {
    switch (ty) {
        case ref::IQ4_XS: case ref::Q8_0: case ref::IQ3_XXS: case ref::IQ3_S: case ref::NVFP4: return 0;
        case ref::Q2_0: return 1;
        case ref::Q2_K: case ref::Q3_K: case ref::Q4_K: case ref::Q5_K: case ref::Q6_K: return 2;
        default: return -1;
    }
}
// the tiles gemv.metal instantiates gemv16 on (GV16_SET)
bool gemv16_tile(int L, int R, int S, int K) {
    static const std::array<int, 4> t16[] = {{32, 1, 4, 1}, {32, 2, 4, 1}, {16, 1, 4, 1}, {16, 2, 4, 1}, {8, 1, 4, 1}, {8, 2, 4, 1}, {4, 2, 4, 1},
                                             {4, 1, 4, 1}, {32, 1, 8, 2}, {16, 1, 8, 4}, {2, 1, 4, 1}, {2, 2, 4, 1}, {1, 1, 4, 1}};
    return std::find(std::begin(t16), std::end(t16), std::array<int, 4>{L, R, S, K}) != std::end(t16);
}
// the writers of the window's x: their pipelines with the half planes (function constant 25) under STRATA_METAL_F16
mtl::Constants x16c(mtl::Constants c = {}) { return metal_f16() ? c.b(25, true) : c; }
std::string x16k(const std::string& k) { return metal_f16() ? k + "#h" : k; }
// MTP keeps its exact FP32 path available on an FP16-enabled build: STRATA_METAL_MTP_F16=0 is the per-drafter fallback.
bool mtp_f16() {
    static const bool enabled = [] { const char* e = std::getenv("STRATA_METAL_MTP_F16"); return !(e && std::string(e) == "0"); }();
    return metal_f16() && enabled;
}
mtl::Constants mtp_x16c(mtl::Constants c = {}) { return mtp_f16() ? c.b(25, true) : c; }
std::string mtp_x16k(const std::string& k) { return mtp_f16() ? k + "#mtp-h" : k; }

// ggml's reference Q4_0 row quantizer: used only for the optional gathered MTP head, never target logits.
void mtp_q4_0_row(const float* x, uint8_t* y, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = x[b * 32 + j];
            if (amax < std::fabs(v)) { amax = std::fabs(v); maxv = v; }
        }
        const float d = maxv / -8.0f, id = d ? 1.0f / d : 0.0f;
        const uint16_t dh = ref::f32_to_f16(d);
        uint8_t* block = y + (size_t) b * 18;
        std::memcpy(block, &dh, sizeof dh);
        for (int j = 0; j < 16; ++j) {
            const int lo = std::min(15, (int) (int8_t) (x[b * 32 + j] * id + 8.5f));
            const int hi = std::min(15, (int) (int8_t) (x[b * 32 + 16 + j] * id + 8.5f));
            block[2 + j] = (uint8_t) (lo | (hi << 4));
        }
    }
}

int xkind(int t) {
    switch (t) {
        case ref::Q2_0: return 1;
        case ref::Q4_K: case ref::Q5_K: return 2;
        case ref::Q6_K: case ref::Q3_K: case ref::Q2_K: return 3;
        default: return 0;
    }
}

// a prepared activation: 4 planes of MAXT rows of n, then the per-16 sums
struct Act {
    mtl::Buffer b;
    int n = 0;
    size_t plane_bytes() const { return (size_t) 4 * MAXT * n; }
    size_t x16_bytes() const { return plane_bytes() * 4 + plane_bytes() / 16; }   // the half planes' start (STRATA_METAL_F16)
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
std::function<void(bool)> g_token_hook;   // set_token_hook: the serve loop's arena rules, run at each token boundary
std::atomic<double> g_ran_at{-1e18};       // the last forward pass (Window::run): mem_spare's idle credit grows while busy
// STRATA_METAL_ARENA_ELASTIC=1: the streamed arena is laid out in ~1 GB chunks and follows spare memory (mem_spare)
bool arena_elastic_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_METAL_ARENA_ELASTIC"); return e && std::string(e) == "1"; }();
    return on;
}

}  // namespace

// the prompt chain's state (prompt_chain.inc): kernel libraries, the variant, buffers for chunks of C rows
struct PromptBufs {
    int lib = -1, lgdn = -1, lqsa = -1;
    bool k4 = false;
    bool v3e = false;
    bool v6 = false;             // ragged expert tiles (mm_gu6 / mm_down6): groups of ms 16-row subtiles share one weight decode
    bool v6tg = false;           // ragged expert tiles for M1-M4 (!k4): threadgroup-staged weights shared across ms 16-row subtiles
    int ms = 1;
    int v7gu = 0, v7dn = 0;      // Q6_K experts: mm_gu7 / mm_down7 row-split tiles of this width (0 = v6's kernel)
    bool fused = false;          // the GDN input projections as one GEMM (gdn_fused_inputs)            // the M5's expert kernels (v3): not for the trellis types, which have only v2
    bool sxhl = false;           // sxmm/sxsg: activations as fp16 hi + lo (two matmuls), Q4M_PF_HL=1 on
    bool sxmm = false;           // the .strata experts of a chunk as matmul2d GEMMs on S_K weights (q4m_mm.metal); else the pair kernels
    bool sxsg = false;           // M1-M4 simdgroup_half8x8 .strata prompt expert GEMMs (q4m_moe.metal, no MPP)
    bool gwy = false;            // PR 2.4 Q4M_GDN_WY: WY chunked GC=32 simdgroup_matrix GDN prompt scan (gdn_cprep2 + gdn_cstate2)
    bool rot_act = false;        // PR 2.4 Q4S_ROT_ACT: rotate fp16 prompt activations instead of de-rotating dense weights
    int C = 0, maxrows = 0, tm = 16;   // tm: the expert plan's tile height
    double gpu_ms = 0, host_ms = 0, mtp_ms = 0, hidden_ms = 0, emb_ms = 0, ple_ms = 0;   // hidden_ms: the host rows computed beside the GPU (pc_host_rows)
    int gu3[4] = {}, dn3[4] = {};
    mtl::Buffer R, R2, bo, inj[2], xn, xnh, V, loh, mixed, mixh, qkv, z, al, be, yg, ygh, gqn, gkn, gvc, ggb, gkq, go, qfull,
        kcur, vcur, iqr, ikr, qcur, qcurh, qidx, scores, qids, part, XQ, xqh, logits, ids, wts, bcnt, boff, eoff, tiles, meta,
        stok, sw, pos, XS, HS, YE, yr, gsh, ush, hh, ys, sgv, WD, WU, Wqkv, Wz, Wal, Wbe, Wout, Wq, Wk, Wv, Wiq, Wik, Wr,
        Wsg, Wshg, Wshu, Wshd, yf, Wcat, pemb, pembh, pkey, pval, keyn, qn, gated, normW, Wpk, Wpv, mixr, GU,
        gwy_U, gwy_W, gwy_lg, gwy_M;
    // Buffer has no releasing destructor. Keep each allocation once for workspace growth.
    std::vector<mtl::Buffer> owned;
    mtl::Buffer tkcand, tkcnt;      // qsa_topk_part_p / _merge_p: [C][tk_smax][slot] candidates, [C][tk_smax] counts
    int tk_smax = 0;
};

// The vision path (--vision, GENI requests), from the shared host code: the image rows of the prompt being read
// (host rows by absolute position, null = embed the token; set by prompt_run for its duration) and the M-RoPE table
// (int32 [cells][3] (t, h, w); mrope_table_set: the host view of the device table the server fills per request).
const float* const* g_embd_rows = nullptr;
const int32_t* g_mrope_host = nullptr;
const int32_t* g_mrope_dev = nullptr;

// the looped core's LoRA targets (loop.inc): the projections a pass's LoRA adds to
enum LoopT { kGdnQkv, kGdnZ, kGdnA, kGdnB, kGdnOut, kQsaQ, kQsaK, kQsaV, kQsaO, kMoeGate, kShGate, kShUp, kShDown, kAttn, kMlp, kLoopT };   // kAttn / kMlp: strata_dual_coda_loop_v1
bool loop_adapter_wanted();   // loop.inc: --loop-adapter given
void loop_coda_set(const char* sel);   // loop.inc: --loop-coda universal|compact
void loop_pullback_set(const char* spec);   // loop.inc: --loop-pullback b2plus|c0,c1,c2,c3

class Window {
public:
    bool init(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, const std::string& shard1, int max_t,
              int64_t max_cells, std::string& err);
    bool run(int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
    bool commit(int n_keep, std::string& err);
    bool finish(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, double t0);
    // The request's sampling for the head rows of the windows that follow (sample.metal): null = greedy, the in-graph argmax.  `hist` is the penalty
    // history, Tn rows of hist_len tokens (the last penalty_last_n of a row count, -1 = unused), read when the window's rows are sampled.
    void set_sampling(const strata::kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
    bool sample_rows(int Tn, int32_t* out, std::string& err);
    // The borrow lives through one synchronous verify window. No mask changes the existing path.
    const uint32_t* token_mask = nullptr;
    int64_t token_mask_words = 0;
    int token_mask_rows = 0;
    bool mask_head_rows(int Tn, int32_t* out, bool after_sampling, std::string& err);
    bool sample_slot_row(int row, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err);   // one slot's row of a batch window, its own params
    bool sample_run(int row0, int n, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hl, std::string& err);   // after run(): replaces out[0..Tn) (and tokout_) by the sampled tokens
    bool copy_logits(int t, float* host) const;
    // row t of the last window's head logits, in place; null past the window's rows (#879 host-side scan)
    const float* logits_row(int t) const {
        return t >= 0 && t < head_rows_ ? lm_.as<float>() + (size_t) t * (size_t) n_vocab_ : nullptr;
    }
    int64_t vocab() const { return n_vocab_; }
    bool ready() const { return cx_ != nullptr; }
    bool streaming() const { return stream_; }
    bool native_experts() const { return sx_on_; }
    // --serve's conversation checkpoints: the window's running state (the GDN recurrences and conv histories, the
    // PLE history, each QSA layer's indexer tail and tail-block key); the KV and pooled keys are positional
    bool checkpoint_save(strata::core::ConversationCheckpoint& c, std::string& err);
    bool checkpoint_restore(const strata::core::ConversationCheckpoint& c, std::string& err);
    void flush_archives() { if (cx_) cx_->flush_archives(); }
    // Conversation parking reads the K/V from the session's QsaStates.  On Metal the K/V lives only in this window's buffers
    // (the session's own pools are never written), so each owned QsaState is pointed at the window's buffers: the same
    // cell-major layout the generic snapshot copies as byte prefixes (kq/vq cells*512 B, scales cells*16 B, pooled rows*512 B).
    void bind_session(strata::core::SessionState& ss);
    void bind_draft(strata::core::QsaState& st);
    bool mtp_ready() const { return mtp_on_; }
    void reset();   // a new sequence (session_zero): the running state zeroed
    // ---- batch slots (--batch N): each slot is another sequence's running state (GDN recurrence and conv history, the PLE
    // history, each QSA layer's K/V, indexer tail and pooled keys).  The live members always hold ONE sequence's state (the
    // main one between calls); a slot's lives in a stash and is swapped in for its window (activate): the buffer objects stay
    // where they are (the cached dispatches point at them), only their contents are exchanged.
    bool slots_init(const std::vector<strata::core::SessionState*>& slots, std::string& err);
    int n_slots() const { return sets_.empty() ? 0 : (int) sets_.size() - 1; }
    int set_of(const strata::core::SessionState* s) const {
        auto it = set_of_ss_.find(s);
        return it == set_of_ss_.end() ? 0 : it->second;
    }
    // one window of S one-token rows, row t = slot rows[t] at position pos[t]: each runs and commits in its own state
    bool run_slots(const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool head = true, bool need_logits = false);
    void zero_slot(int b);
    // slot b's state <-> the main one (the GPU is idle between windows): the running state and the first `upto` cells of K/V
    bool slot_copy(bool into_slot, int b, int64_t upto, bool kv_only, std::string& err);
    void activate(int set);
    void set_max_t(int t) { max_t_ = std::min(t, kqp_metal_on_ ? MAXT : 8); }
    // ---- the MTP draft layer (mtp.hpp's math on mac-kern's kernels; the MTP GGUF from tools/mtp_pack.py)
    bool mtp_load(const std::string& gguf, int max_t, std::string& err);
    bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t first_needed, std::string& err);
    bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs,
                   float min_p, int* n_drafts, std::string& err);
    bool mtp_loaded() const { return mtp_on_; }
    // ---- DFlash2 (dflash2.inc): the taps of the tapped layers and the drafter
    bool taps_enable(const std::vector<int>& layers, std::string& err, bool block_input = false);
    void taps_set_cb(int64_t first_pos, const std::function<bool(const float*, int64_t, int64_t, std::string&)>& cb) { tap_first_ = first_pos; tap_cb_ = cb; }
    const float* tap_dec_ptr() const { return tap_dec_.as<float>(); }
    bool tap_deliver(const mtl::Buffer& buf, int rows, int64_t pos0, std::string& err);
    bool tap_deliver_dec(int rows, int64_t pos0, std::string& err) { return tap_deliver(tap_dec_, rows, pos0, err); }
    bool df2_ensure(const std::string& path, std::string& err);
    bool df2_bind(const std::string& vocab_file, std::string& err);
    bool df2_context_ptr(const float* taps, int64_t n, int64_t pos0, std::string& err);
    bool df2_prepare(std::string& err);
    void df2_set_cap(int n);
#if defined(STRATA_Q4_LITE)
    void df2_set_floor(int64_t pos, int64_t hi = -1);
#else
    void df2_set_floor(int64_t pos);
#endif
    int64_t df2_restore_lineage(const std::vector<int32_t>& cur_hist, int64_t cur_hi, const int32_t* ids, int64_t resume, std::string& err);
    void df2_kv_list(std::vector<mtl::Dispatch>& ds, int n, const mtl::Buffer& pos, size_t pos_off, const mtl::Buffer& rt, size_t rt_off);
    int64_t df2_floor() const;
    bool df2_draft(int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);
    bool df2_draft_block_only(int64_t s, int32_t anchor, int32_t* drafts, float* probs, std::string& err);
    bool df2_draft_block_overlap(int64_t s_start, const int32_t* prefix_toks, int n_prefix, int32_t* drafts, float* probs, int& n_out, std::string& err);
    uint64_t df2_bytes() const;
    double df2_gpu_ms() const;
    double df2_last_build_ms() const;
    // the prompt through mac-kern's prompt kernels (prompt_chain.inc)
    bool prompt(const int64_t* tokens, int64_t n, int64_t pos0,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
    struct MultiSeg {
        const int64_t* tokens = nullptr;
        int64_t n = 0;
        int64_t pos0 = 0;
        int set = 0;
        strata::core::SessionState* ss = nullptr;
    };
    bool prompt_multi(const std::vector<MultiSeg>& segs, std::string& err);
    bool kqp_metal_on() const { return kqp_metal_on_; }

private:
    const gguf::Tensor& T(const std::string& name) const {
        const gguf::Tensor* t = f_.find(name);
        if (!t) { std::fprintf(stderr, "strata metal: the model has no tensor %s\n", name.c_str()); std::exit(2); }
        return *t;
    }
    const mtl::Pipeline* P(int lib, const std::string& fn, const mtl::Constants& c, const std::string& key) {
        auto it = pcache_.find(key);
        if (it == pcache_.end()) {
            it = pcache_.emplace(key, cx_->pipeline(lib, fn, c)).first;
            pkey_of_[&it->second] = key;
        }
        return &it->second;
    }
    void push(std::vector<mtl::Dispatch>& ds, mtl::Dispatch d) {
        d.barrier = !nb_;
        nb_ = false;
        // timing only (WRONG answers): STRATA_METAL_SKIP=a,b,... runs the dispatches whose pipeline name contains one
        // of the words as empty grids (the marginal cost of a kernel class by leaving it out)
        static const std::vector<std::string> skip = [] {
            std::vector<std::string> v;
            if (const char* e = std::getenv("STRATA_METAL_SKIP")) {
                std::string s = e, w;
                for (char c : s + ",") { if (c == ',') { if (!w.empty()) v.push_back(w); w.clear(); } else w += c; }
            }
            return v;
        }();
        if (!skip.empty()) {
            const std::string& k = pkey_of_[d.p];
            for (const auto& w : skip)
                if (k.find(w) != std::string::npos) { d.indirect = nullptr; d.grid[0] = 0; break; }
        }
        mtl::require_fit(d, "engine dispatch (graph build)");   // a kernel Metal would skip silently: stop at the build, not at the first wrong answer
        ds.push_back(std::move(d));
    }
    std::map<const mtl::Pipeline*, std::string> pkey_of_;
    void gemv(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const Act& x, const mtl::Buffer& y, size_t y_stride,
              int ntok, size_t y_off = 0, const mtl::Buffer* wb = nullptr, bool mtp = false);
    void xprep(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const Act& out, int n);
    void act_rot(std::vector<mtl::Dispatch>& ds, const Act& a, int n, int ntok);
    void gr_read(std::vector<mtl::Dispatch>& ds, const std::string& pre, bool apply, const Act& out, bool final_, int ntok);
    void layer(std::vector<mtl::Dispatch>& ds, int l, int ntok, int64_t pos0);
    void ple_cpu(int T);
    // the MTP layer: the input branches + attention HC read + K/V append for `n` rows (srcR rows, host tokens) at
    // cells cell0..; with `full` (n == 1) the rest of the layer too and the draft head into mlm_/tokout_.  The
    // embedding rows go to memb_ rows erow..; tokens == nullptr: memb_ row erow already holds the embedding (put
    // there by mtp_embed on the GPU).  `slot`: the dense attention's cell list (one per draft step of a round).
    void mtp_encode(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, size_t src_off, int n, const int32_t* tokens,
                    int64_t cell0, bool full, int erow = 0, int slot = 0);
    // a draft round's step j on the GPU: the pick and its probability (dout_/dprob_ [j]), and with `embed` the picked
    // token's embedding into memb_ row 0 (the next step's input)
    void mtp_pick(std::vector<mtl::Dispatch>& ds, int j, bool embed);
    void gr_read_m(std::vector<mtl::Dispatch>& ds, const std::string& pre, mtl::Buffer& Rb, const mtl::Buffer& bo,
                   const mtl::Buffer& inj_in, const mtl::Buffer& inj_out, bool apply, const Act& out, bool final_, int ntok);
    const gguf::Tensor& TM(const std::string& name) const {
        const gguf::Tensor* x = fm_.find(name);
        if (!x) { std::fprintf(stderr, "strata metal: the MTP model has no tensor %s\n", name.c_str()); std::exit(2); }
        return *x;
    }
    size_t NM(const std::string& name) const {   // the folded (1 + w) copy of an F32 norm of the MTP model
        auto it = mnorm_off_.find(name);
        if (it == mnorm_off_.end()) { std::fprintf(stderr, "strata metal: no MTP norm %s\n", name.c_str()); std::exit(2); }
        return it->second;
    }

    strata::core::SessionState* ss_ = nullptr;        // the session whose sequence the live state is (the main one, or a batch slot's)
    strata::core::SessionState* main_ss_ = nullptr;   // the main session: it owns the PLE table (read by every slot)
    gguf::File f_;
    std::unique_ptr<mtl::Context> cx_;
    mtl::Buffer W_;
    // a model wrapped in chunks (mtl::Context::wrap): the routed experts are bound at the layer's first expert tensor,
    // their offsets made relative to it; returns that binding offset (0 when W_ is one buffer or the experts stream)
    size_t moe_rebase(uint64_t& g, uint64_t& u, uint64_t& d) const {
        if (stream_ || !W_.chunks) return 0;
        const uint64_t b = std::min({g, u, d});
        g -= b; u -= b; d -= b;
        return (size_t) b;
    }
    int lib_ = -1, lgdn_ = -1, lqsa_ = -1, lsmp_ = -1, lple_ = -1;
#if defined(STRATA_Q4_LITE)
    struct SampArgs {
        uint32_t n_vocab, parts, k, hist_len, pen_n, min_keep, flags;
        float top_p, min_p, inv_t, rep, freq, pres;
        uint32_t seed_lo, seed_hi, ctr_lo, ctr_hi;
    };
    bool samp_done_in_cb_ = false;
    uint64_t same_cb_samp_hits_ = 0;
    uint64_t zero_cut_windows_ = 0;
    bool samp_prepare(int n, const strata::kernels::SamplerParams& sp, const int32_t* hist_in, int hl, SampArgs& a, std::string& err);
#endif
    bool samp_on_ = false;
    strata::kernels::SamplerParams samp_;
    const int32_t* samp_hist_ = nullptr;
    int samp_hist_len_ = 0;
    mtl::Buffer sbias_, shist_, scv_, sci_;
    size_t shist_cap_ = 0, sbias_cap_ = 0;
    uint64_t samp_windows_ = 0;
    std::map<std::string, mtl::Pipeline> pcache_;
    bool nb_ = false;
    // ---- the looped recurrent core (loop.inc, --loop-adapter)
    struct LoopA;
    LoopA* lp_ = nullptr;
    int pass_ = 0;          // the core pass of the layer being encoded (0: the stock pass)
    bool r_live_ = false;   // R_ already holds the last sublayer's write: the next read applies nothing
#if defined(STRATA_Q4_LITE)
    // #11166: control vector (ESP / --control-vector-scaled): unified-memory tables + live on/off flag
    mtl::Buffer cvec_dir_, cvec_s_, cvec_on_;
    uint64_t cvec_gen_ = 0;
    bool cvec_sync(std::string& err);
    void cvec_dispatch(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, int l, const mtl::Buffer& R,
                       const mtl::Buffer& bo, const mtl::Buffer& inj, int ntok, bool write);
#endif
    std::vector<int>* cut_l_ = nullptr;             // encoding: the physical layer of each streaming cut
    const std::vector<int>* run_cut_l_ = nullptr;   // running: the same, read by at_cut
    bool loop_open(std::string& err);
    int loop_gi(int l) const;
    int loop_qi(int l) const;
    std::vector<std::pair<int, int>> gdn_slots() const;
    int loop_extra_qsa() const;   // the looped core's extra QSA slots (0 when stock)
    bool loop_tap_here(int l) const;   // DFlash2 taps: a core layer's on its last pass, the others' on pass 0
    bool loop_has(int l, int t) const;
    void loop_flags(const int32_t* tokens, int Tn, int64_t pos0);   // the dual-coda file: the rows' after-</think> flags
    void loop_lora(std::vector<mtl::Dispatch>& ds, int l, int t, const mtl::Buffer& x, uint32_t xs, const mtl::Buffer& y,
                   size_t y_off, uint32_t ys, int ntok);
    void loop_materialize(std::vector<mtl::Dispatch>& ds, int l, int ntok);
    void loop_copy(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, const mtl::Buffer& dst, int ntok);
    void loop_gnorm(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t w_off, const mtl::Buffer& out, bool rms, int ntok);
    void loop_entry(std::vector<mtl::Dispatch>& ds, int p, int ntok);
    void loop_mixer(std::vector<mtl::Dispatch>& ds, int p, int step, int ntok);
    void loop_proj_b(std::vector<mtl::Dispatch>& ds, size_t b_off, int rank, const mtl::Buffer& out, int ntok);
    void loop_rm_comb(std::vector<mtl::Dispatch>& ds, uint32_t mode, const mtl::Buffer& base, const mtl::Buffer& ns, size_t g1, size_t g2, int ntok);
    void loop_pullback(std::vector<mtl::Dispatch>& ds, int ntok);
    void loop_layers(std::vector<mtl::Dispatch>& ds, int Tn, int64_t pos0);
public:
    bool looped() const { return lp_ != nullptr; }
private:
    // ---- DFlash2 (dflash2.inc)
    struct Df2;
    Df2* df2_ = nullptr;
    bool df2_open(const std::string& path, std::string& err);
    bool df2_load_pack(std::string& err);
    bool df2_context(const mtl::Buffer& taps, size_t taps_off, int64_t n, int64_t pos0, std::string& err);
    void df2_ctx_list(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& taps, size_t taps_off, int n, const mtl::Buffer& pos, size_t pos_off, const mtl::Buffer& rt, size_t rt_off);
    void df2_block_list(std::vector<mtl::Dispatch>& ds, int start_row = 0);
    void df2_mm(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& qs, size_t qs_off, const mtl::Buffer& sc, size_t sc_off, uint32_t K, uint32_t rows, const mtl::Buffer& x, size_t x_off, uint32_t x_stride, const mtl::Buffer& y, size_t y_off, uint32_t y_stride, int ncol);
    void df2_mmn(std::vector<mtl::Dispatch>& ds, const std::string& name, const mtl::Buffer& x, size_t x_off, uint32_t x_stride, const mtl::Buffer& y, uint32_t y_stride, int ncol, bool reuse = false);
    void df2_mm4(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& qs, size_t qs_off, const mtl::Buffer& sc, size_t sc_off, uint32_t K, uint32_t rows, const mtl::Buffer& x, size_t x_off, const mtl::Buffer& y, uint32_t y_stride, int ncol, bool reuse);
    void df2_rms(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const mtl::Buffer& y, const char* wname, int rows);
    void df2_free();
    void df2_dump_rows(const mtl::Buffer& taps, size_t taps_off, int64_t n, int64_t pos0);
    void df2_dump_write(int64_t s, int32_t anchor);
    void df2_prof(const std::vector<mtl::Dispatch>& ds);
    bool taps_on_ = false;
    bool tap_block_input_ = false;
    std::vector<int> tap_layers_;
    int tap_slot_[64] = {};
    int ldf2_ = -1;
    mtl::Buffer tap_dec_, tap_pro_, df2_stage_;
    int tap_pro_rows_ = 0;
    int64_t df2_stage_rows_ = 0;
    int64_t tap_first_ = 0;
    std::function<bool(const float*, int64_t, int64_t, std::string&)> tap_cb_;
    void tap_dispatch(std::vector<mtl::Dispatch>& ds, int l, const mtl::Buffer& R, const mtl::Buffer& bo, const mtl::Buffer& inj, const mtl::Buffer& out, int rows);
    void tap_block_dispatch(std::vector<mtl::Dispatch>& ds, int l, const mtl::Buffer& x, uint32_t in_stride, const mtl::Buffer& out, int rows);
    mtl::Buffer& tap_pro_buf(int rows);
    int max_t_ = 1;
    int nexp_ = NEXP;   // the trunk's routed experts per layer (512, or 256 for the Coder); the MTP layer is always NEXP
    int64_t max_cells_ = 0;
    int64_t n_vocab_ = 0;
    float eps_ = 1e-6f;
    // buffers
    mtl::Buffer R_, bo_, inj_[2], xn_, lo_, qkv_, z_, al_, be_, yg_, logits_, ids_, wts_, plan_, plan_miss_, smap_miss_, h_, ye_, gsh_, ush_,
        ysh_, sg_, qfull_, kcur_, vcur_, iqr_, ikr_, qcur_, qidx_, scores_, qids_, tkcand_, tkcnt_, part_, cs_, lm_, apv_, api_, tokout_,
        emb_, pkey_, pval_, qkvL_, alL_, beL_, zL_, ydump_, keyn_, qn_, gated_, normW_, pleHist_;
    Act XA_, XF_, XY_, XQ_, XH_, XE_;
    bool tk_split_now_ = false;   // this window's selection takes qsa_topk_part + qsa_topk_merge (run() sets it; part of the window key)
    mtl::Buffer h16_;   // STRATA_METAL_F16: the routed gate/up's h as half, for the down
    // STRATA_KQP_METAL (default ON on Apple Silicon; STRATA_KQP_METAL=0 disables): wide batching, zero-barrier MMA, bit-plane LM head.
    bool kqp_metal_on_ = false;
    mtl::Buffer hprep_, hs16_;   // pre-scaled h and sequential per-16 sums for K-quant moe_down_p (0-ULP bit-exact)
    // Cleanroom lossless 2-stage Cauchy-Schwarz bit-plane LM head (vhead_bitplane.metal)
    bool vhead_on_ = false;
    int vhead_ty_ = -1;
    uint32_t vhead_ntiles_ = 0, vhead_s1_tgs_ = 0;
    mtl::Buffer vh_hi_, vh_d_, vh_rho_, vh_wnorm_;
    mtl::Buffer vh_xh_, vh_xns_, vh_xhe_, vh_xbad_, vh_thi_, vh_mlo_, vh_sval_, vh_srow_, vh_flo_, vh_seval_, vh_serow_, vh_s2v_, vh_s2r_;
    mutable bool lm_valid_ = false;
    mutable int lm_rows_ = 0;
    bool last_vhead_ = false;
    bool rows_need_logits_ = false;
    int last_head_T_ = 0;
    void vhead_init();
    void vhead_encode(std::vector<mtl::Dispatch>& ds, int ntok);
    void materialize_lm(int ntok) const;
    // GPU-repacked fragment-order Q8_0 buffer for peak-BW dense + HC + shared decode (T = 1..64)
    struct Fq8Entry { size_t q_off = 0, s_off = 0; };
    mtl::Buffer FQ8_;
    std::map<std::string, Fq8Entry> fq8_;
    void fq8_init(bool for_batch = false);
    int cur_inj_ = 0;
    // state
    std::vector<mtl::Buffer> gst_, ghist_[2], kq_, vq_, ksc_, vsc_, tail_, dead_, pooled_;
    // Experimental single-sequence verify: write the final recurrent state
    // here, then swap the buffer values into gst_ when the whole window is kept.
    std::vector<mtl::Buffer> gst_spec_;
    long long gdn_full_reuses_ = 0;
    // --batch N: every one of those is a view of set 0 in a bigger buffer holding all N + 1 sets (the slots' running states side
    // by side), so ONE dispatch can address any slot (rinfo_: the strides and each row's slot / cell / history parity)
    bool bigs_ok_ = false;
    std::vector<mtl::Buffer> gstBig_, hbBig_, kqBig_, vqBig_, kscBig_, vscBig_, tailBig_, deadBig_, pooledBig_;
    mtl::Buffer pleBig_, rinfo_, ginfo_, ikrL_;
    // Qwen4-35B-A3B .strata (GGUF key qwen4exp.strata_experts): the dense half is in the GGUF (tools: strata_to_gguf.py), the routed experts are read
    // from the owner's file by q4m_moe.metal (per-expert S_K codes 1..8, FWHT-128 convention); sx_on_ replaces the window's expert dispatches
    bool sx_on_ = false;
#if defined(STRATA_Q4_LITE)
    bool sx_stream_ = false;
    std::unique_ptr<strata_metal::SxStream> sx_st_;
#endif
    bool rot_ = false;   // qwen4exp.dense_rot: the dense weights are in the .strata's rotated domain (W H128 on K); every prepared activation they read is FWHT-128 rotated (q4m_act_rot)
    int lsx_ = -1;
    int lmm_ = -1;   // q4m_mm.metal (the prompt chunk's .strata expert GEMMs), compiled with sk_codes.metal and q4m_moe.metal
    mtl::Buffer sx4_, sxd_, sxr_, sgu_, sxp_xr_, sxp_gu_, sxp_act_, sxp_ye_, sxp_g_, sxg_;   // sxp_*: the prompt chunk's scratch
    int sxp_rows_ = 0;
    void* sx_map_ = nullptr;
    size_t sx_len_ = 0;
    bool sx_open(const std::string& path, int layers, mtl::Buffer& b4, mtl::Buffer& bd, void*& map, size_t& len, std::string& err, uint64_t dense_bytes = 0);
    bool mtp_sx_ = false;   // the draft layer's routed experts from MTP.strata
    mtl::Buffer sxm4_, sxmd_;
    void* sxm_map_ = nullptr;
    size_t sxm_len_ = 0;
    size_t st_gst_ = 0, st_hist_ = 0, st_kq_ = 0, st_sc_ = 0, st_tail_ = 0, st_dead_ = 0, st_pooled_ = 0, st_ple_ = 0;   // bytes between sets
    // --vision: the slots' own M-RoPE tables side by side (set idx at idx * st_mrope_), so a batch row rotates by its own
    // slot's table (rinfo_ row word 3: its offset in ints); allocated with the slots, only when the table is set
    mtl::Buffer mropeBig_;
    size_t st_mrope_ = 0;
    // STRATA_METAL_KV_ELASTIC=1: the QSA layers' per-cell pools (kq/vq/ksc/vsc/pooled, the MTP draft layer's included)
    // are slots of one anonymous mapping wrapped no-copy and never cleared, so a page commits only when a context
    // reaches it: --max-context 262144 costs what the conversation uses instead of the whole reservation at start.
    // The addresses never move (session pointers and cached graphs stay valid) and the mapping lives as long as the
    // process: unmapping under live Metal handles is the one unsafe thing here.
    bool kv_elastic_ = false;
    void* kvmap_ = nullptr;
    size_t kvmap_bytes_ = 0, kvoff_ = 0;
    mtl::Buffer kv_pool(size_t bytes);
    bool rows_ = false;       // the window being built / run holds batch slot rows (single or contiguous multi-row groups)
    bool rows_multi_ = false; // true when any slot in the last/current run_rows has >1 contiguous row (defers commit to commit_slot_prefixes)
    int rows_n_ = 0;
    int rows_ng_ = 0;
    strata::core::SessionState* rows_ss_[MAXT] = {};
    int rows_set_[MAXT] = {};
    int32_t rows_tok_[MAXT] = {};
    struct RowGrp { int slot = 0, set = 0, row0 = 0, n_rows = 0; int64_t pos0 = 0; };
    RowGrp rows_grp_[MAXT] = {};
    std::vector<float> rows_tail_snap_;   // saved QSA indexer tails [g * n_qsa * 4 * G_ID] for exact rollback on rejected drafts
    std::vector<float> solo_tail_snap_;   // saved QSA indexer tails for solo Window::run() -> commit() partial-accept rollback
    int64_t solo_pos0_ = 0;
    static mtl::Buffer view_of(const mtl::Buffer& big, size_t off, size_t bytes) {
        mtl::Buffer v = big;
        v.ptr = (char*) big.ptr + off;
        v.bias = big.bias + off;
        v.bytes = bytes;
        return v;
    }
    bool run_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool head = true);
    bool finish_rows(int S, const int32_t* tokens, bool head, int32_t* out, double t0);
public:
    bool commit_slot_prefixes(const int* keep, std::string& err);
    bool mtp_draft_slots(int A, const int* slots, const int* first_row, const int* keep, const int32_t* tok_rows,
                         const int64_t* pos0, int max_steps, int32_t* out_drafts, float* out_probs, float min_p,
                         int* out_n, std::string& err);
    void mtp_reset_slot(int b);
private:
    struct SeqSet {
        std::vector<mtl::Buffer> gst, gh0, gh1, kq, vq, ksc, vsc, tail, dead, pooled;
        mtl::Buffer pleHist;
        // --vision: this slot's own M-RoPE table (int32 [cells][3]), set by slot_copy into the slot from the request that
        // admitted it: the process's table is rebuilt by every request, the slot's is not.  Not swapped by activate.
        mtl::Buffer mrope;
        std::vector<float> ple_hist;
        std::vector<float> last_norm;
        int hp = 0, pend_fold = 0, last_T = 0;
        bool last_head = true;
        int32_t last_tokens[MAXT] = {};
        strata::core::SessionState* ss = nullptr;
    };
    std::vector<std::unique_ptr<SeqSet>> sets_;     // [0] the spare the main state is exchanged with, [b + 1] slot b
    std::map<const strata::core::SessionState*, int> set_of_ss_;
    int active_ = 0;
    void swap_state(SeqSet& o);
    void alloc_set(SeqSet& o, bool real, int idx = 0);
    int hp_ = 0;                     // which of the two history buffers holds the committed conv history (all layers)
    // commit(n) of a window of several tokens: the GDN fold of the kept prefix waits for the next window and runs at
    // the start of its command buffer (one submit and wait less a round).  Nothing else reads the GDN state between
    // the two (the drafter reads the window's rows and its own caches).  STRATA_METAL_LAZY_FOLD=0: at commit.
    int pend_fold_ = 0;
    bool win_head_ = true;      // the window being encoded has the head
    bool last_head_ = true;     // the last window had it
    // token_chain's --fuse (mac-kern): the GDN step writes the prepared y planes itself (no xprep), and a window whose
    // context is within the selection budget skips the QSA score and top-k (the cell list is the identity: qids_
    // holds it from init, restored after a window that selected).  STRATA_METAL_FUSE=0: off.
    // gr_norm2 / moe_combine_sh2 (gr.metal, glue.metal): the same arithmetic with the loads batched ahead of the stores / sums (the
    // originals wait one memory latency per loop iteration).  Bitwise the same outputs.  STRATA_METAL_LDB=0: the original kernels.
    bool ldb_ = !(std::getenv("STRATA_METAL_LDB") && std::string(std::getenv("STRATA_METAL_LDB")) == "0");
    const char* k_norm() const { return ldb_ ? "gr_norm2" : "gr_norm"; }
    const char* k_comb() const { return ldb_ ? "moe_combine_sh2" : "moe_combine_sh"; }
    bool fuse_ = !(std::getenv("STRATA_METAL_FUSE") && std::string(std::getenv("STRATA_METAL_FUSE")) == "0");
    bool qdirty_ = false;
    // STRATA_METAL_KPROF=T (test tooling): once, after the 20th cached window of T tokens with the head, the GPU time
    // of each kernel class alone (the window's own dispatches of that pipeline + weight role, run by themselves)
    void kprof(const std::vector<mtl::Dispatch>& ds, int Tn);
    // STRATA_METAL_STEPPROF=T (measurement, round 0215): once, after the 20th cached head window of T tokens, where one decode step's GPU time
    // goes IN SITU, by part: the window's dispatch list is run as prefixes ending at every barrier group (STRATA_METAL_STEPPROF_REPS runs each,
    // default 5, median); a group's time is the difference of two prefixes, so the gaps between dispatches and the overlap of the groups that
    // share a barrier are inside the numbers.  Also the weight bytes read per part (dense from the tensor table, experts from the routed ids of
    // every layer: the distinct experts) and the GB/s each part reaches.  STRATA_METAL_STEPPROF_OUT=path: one line per group.
    void stepprof(const std::vector<mtl::Dispatch>& ds, int Tn);
#ifdef STRATA_METAL_DEV_TOOLS
    void nanscan(const std::vector<mtl::Dispatch>& ds, int Tn, const int32_t* tokens);   // tools/nanscan.inc (dev builds only)
#endif
    void fold(std::vector<mtl::Dispatch>& ds, int n_keep, int hp);
    // the encoded window per (T, head, hp_): built once, then only the positions are patched (the host's encode cost)
    struct Cached {
        std::vector<mtl::Dispatch> ds;
        std::vector<int> cuts;                  // SSD streaming: the segment ends (one per layer, or 2 per layer when split_moe)
        std::vector<int> waits;                 // split_moe: delayed GPU wait points overlapping shared/hit experts with host+SSD
        std::vector<int> cut_l;                 // physical layer (or l*2 / l*2+1 when split_moe)
        std::vector<int> cut_gx_gu;             // split_moe: per-layer indirect grid x for moe_gu
        std::vector<int> cut_gx_dn;             // split_moe: per-layer indirect grid x for moe_down
        bool split_moe = false;
#if defined(STRATA_Q4_LITE)
        int samp_idx = -1;                      // SAME_CB_SAMP (#10795): dispatch index of samp_part inside ds (-1 if separate CB)
#endif
        std::vector<std::pair<int, int>> qsa;   // (dispatch, kind): 0 QsaArgs n_tok = T, 1 the merge (MAXT), 2 the scores
    };
    std::map<int, Cached> wcache_;
    bool f16_enc_ = false;   // STRATA_METAL_F16: eligible dense GEMVs in the current target decode window
    bool raw_x16_only_ = false;   // all tensors read raw float or raw half (no scaled planes / s16 needed in gr_up)
    std::vector<std::pair<int, int>>* rec_ = nullptr;
    // ---- SSD streaming (stream.h): the dense weights in W_, the routed experts in the arena
    std::unique_ptr<ExpertStream> st_;
    bool stream_ = false, st_pred_ = false;
    std::vector<int>* cuts_ = nullptr;
    std::vector<int>* waits_ = nullptr;
    std::vector<int>* cut_gx_gu_ = nullptr;
    std::vector<int>* cut_gx_dn_ = nullptr;
    bool build_split_moe_ = false;
    const std::vector<int>* run_cut_gx_gu_ = nullptr;
    const std::vector<int>* run_cut_gx_dn_ = nullptr;
    bool run_split_moe_ = false;
    uint64_t split_hit_layers_ = 0, split_miss_layers_ = 0;
    mtl::Buffer predL_, predL2_;     // 48 x MAXT x 512: layer l + 1's (l + 2's) router logits from layer l's FFN input
    int seg_T_ = 0;
    ArenaMem arena_mem_{};
    bool arena_mem_valid_ = false;
    bool stream_arena(std::string& err);
    double run_ds(Cached& c);
    double run_segs(const std::vector<mtl::Dispatch>& ds, const std::vector<int>& cuts);
    // prompts on the matrix units (prompt_chunk below)
    struct PromptGemm;
    PromptGemm* pg_ = nullptr;
    const int32_t* cut_ids_ = nullptr;    // the routed ids the handshake reads (a prompt chunk's; else ids_)
    const mtl::Buffer* mtp_src_ = nullptr;   // the rows the draft layer's prompt K/V read (a prompt chunk's; else R_)
    double pg_ms_ = 0;
    int64_t pg_tok_ = 0;
public:
    bool prompt_gemm_on(int64_t n) const;
    bool prompt_gemm_init(std::string& err);
    bool prompt_chunk(const int32_t* tokens, int Tn, int64_t pos0, std::string& err);
    int prompt_chunk_rows() const;
    int prompt_gemm_rows() const;   // the chunk prompt_gemm_init sizes PromptGemm for
    void prompt_region(bool hold) { if (stream_ && st_ && st_->ready()) st_->hold_region(hold); }
    bool stream_release() {
        if (cx_) cx_->set_keepalive_paused(true);
        const bool ok = st_ ? st_->release() : resident_release();
        if (!ok && cx_ && !(st_ ? st_->released() : res_released_)) cx_->set_keepalive_paused(false);
        return ok;
    }
    bool stream_refill();
    ExpertStream* arena() { return stream_ && st_ && st_->ready() ? st_.get() : nullptr; }
    // A resident model is the GGUF's own file pages (wrapped without a copy), so giving them back writes nothing.
    // STRATA_METAL_RESIDENT_RELEASE_GB=N gives back the last N GB of the file (0 or unset: all); the refill reads that
    // range back with parallel preads before the next request.
    bool res_released_ = false;
    size_t res_off_ = 0;
    bool resident_release() {
        if (stream_ || res_released_ || f_.map == nullptr) return false;
        const double t0 = now_ms();
        const size_t want = 0, pg = 16384;   // all of the file
        res_off_ = want == 0 || want >= f_.map_bytes ? 0 : (f_.map_bytes - want) / pg * pg;
        const uint64_t f0 = free_bytes();
        const size_t n = f_.map_bytes - res_off_;
        madvise((uint8_t*) f_.map + res_off_, n, MADV_DONTNEED);
        msync((uint8_t*) f_.map + res_off_, n, MS_INVALIDATE);
        res_released_ = true;
        std::fprintf(stderr, "strata metal resident: idle: %.1f GB of the model given back to macOS in %.0f ms (free memory %+.1f GB)\n",
                     n / 1e9, now_ms() - t0, ((double) free_bytes() - (double) f0) / 1e9);
        return true;
    }
    bool resident_refill() {
        if (!res_released_) return false;
        const double t0 = now_ms();
        // only the 8 MB chunks macOS actually took (mincore): pages nobody needed meanwhile are still in memory
        const size_t chunk = 8ull << 20, pg = 16384;
        std::vector<char> in((f_.map_bytes - res_off_ + pg - 1) / pg);
        mincore((uint8_t*) f_.map + res_off_, f_.map_bytes - res_off_, in.data());
        std::vector<size_t> todo;
        for (size_t o = res_off_; o < f_.map_bytes; o += chunk)
            for (size_t q = (o - res_off_) / pg, e = std::min(in.size(), (o - res_off_ + chunk) / pg); q < e; ++q)
                if (!(in[q] & MINCORE_INCORE)) { todo.push_back(o); break; }
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int i = 0; i < 8; ++i)
            th.emplace_back([&] {
                const int fd = ::open(f_.path.c_str(), O_RDONLY);
                if (fd < 0) return;
                std::vector<uint8_t> buf(chunk);
                for (size_t k; (k = next.fetch_add(1)) < todo.size();) (void) ::pread(fd, buf.data(), chunk, (off_t) todo[k]);
                ::close(fd);
            });
        for (auto& t : th) t.join();
        res_released_ = false;
        std::fprintf(stderr, "strata metal resident: resume: %.1f GB read back from the SSD in %.2f s\n", todo.size() * (chunk / 1e9),
                     (now_ms() - t0) / 1e3);
        return true;
    }
    static uint64_t free_bytes() {
        vm_statistics64_data_t v;
        mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &c) != KERN_SUCCESS) return 0;
        return (uint64_t) (v.free_count + v.speculative_count) * vm_page_size;
    }
    // The dense weights (W_, load_dense) offered to macOS when the arena is at its floor and memory is still short:
    // volatile, so macOS empties them instead of swapping other programs only if it needs the memory; taken back before
    // the next line (re-read when emptied)
    void dense_offer() {
        if (!stream_ || !st_ || dense_volatile_) return;
        cx_->set_volatile(W_, true);
        dense_volatile_ = true;
        std::fprintf(stderr, "strata metal stream: %.2f GB of dense weights offered to macOS (volatile until the next request)\n", W_.bytes / 1e9);
    }
    void dense_take_back() {
        if (!dense_volatile_) return;
        const double t0 = now_ms();
        const bool gone = cx_->set_volatile(W_, false);
        dense_volatile_ = false;
        if (gone && !st_->reload_dense(W_.as<uint8_t>())) { std::fprintf(stderr, "strata metal stream: re-reading the dense weights failed\n"); std::exit(6); }
        std::fprintf(stderr, "strata metal stream: dense weights taken back (%s) in %.0f ms\n", gone ? "macOS had emptied them: re-read" : "still held", now_ms() - t0);
    }
    uint64_t dense_offered() { return dense_volatile_ && !cx_->emptied(W_) ? W_.bytes : 0; }   // purgeable pages that are ours
    bool dense_volatile_ = false;
    void stream_report(FILE* f) const {
        if (!st_) return;
        st_->report(f);
        for (int t = 1; t <= MAXT; ++t)
            if (win_n_[t])
                std::fprintf(f, "stream windows T=%d     %d (%s): %.2f ms each (GPU incl. the host's turns %.2f ms)\n", t, win_n_[t],
                             t == 8 ? "prompt rows" : "decode", win_ms_[t] / win_n_[t], win_gpu_[t] / win_n_[t]);
        if (split_hit_layers_ || split_miss_layers_)
            std::fprintf(f, "stream split layers     %llu hit / %llu miss\n",
                         (unsigned long long) split_hit_layers_, (unsigned long long) split_miss_layers_);
    }
    void stream_save_profile(bool force_again = false) {
        if (!st_ || profile_save_path_.empty()) return;
        if (profile_saved_ && !force_again) return;
        if (st_->save_profile(profile_save_path_, profile_save_replace_)) profile_saved_ = true;
    }
    std::string profile_save_path_;
    bool profile_save_replace_ = false;
    bool profile_saved_ = false;
    int win_n_[MAXT + 1] = {};
    double win_ms_[MAXT + 1] = {}, win_gpu_[MAXT + 1] = {};
#if defined(STRATA_Q4_LITE)
    std::vector<int> turn_cuts_, turn_waits_, turn_layer_;   // run_ds / run_segs active cuts, waits, and original indices
#else
    std::vector<int> turn_cuts_, turn_layer_;   // run_segs' cuts and the layer of each
#endif
    void at_cut(int s) {
#if defined(STRATA_Q4_LITE)
        static const int raw_tail_r = [] {
            const char* e = std::getenv("STRATA_ROUTE_TAIL_SKIP");
            if (!e || !*e) return 0;
            return std::atoi(e);
        }();
        const int tail_max_t = kqp_metal_on_ ? 7 : 8;
        const int tail_r = (raw_tail_r >= 1 && raw_tail_r < TOPK && !cut_ids_ && seg_T_ > 0 && seg_T_ <= tail_max_t) ? raw_tail_r : 0;
        auto apply_tail_skip = [&](int layer, const int32_t* ids, int ne, int32_t* feed_ids, float* fw, bool* skipped) -> bool {
            bool is_miss[MAXT * TOPK];
            st_->check_misses(layer, ne, ids, is_miss);
            std::memcpy(fw, wts_.ptr, (size_t) ne * sizeof(float));
            bool any_skipped = false;
            for (int i = 0; i < ne; ++i) {
                const int32_t e = ids[i];
                if (is_miss[i]) {
                    int min_r = TOPK;
                    for (int j = 0; j < ne; ++j) if (ids[j] == e) min_r = std::min(min_r, j % TOPK);
                    if (min_r >= tail_r) { skipped[i] = true; any_skipped = true; }
                }
                feed_ids[i] = skipped[i] ? -1 : e;
            }
            if (any_skipped) {
                for (int t = 0; t < seg_T_; ++t) {
                    float orig_sum = 0.0f, kept_sum = 0.0f;
                    for (int r = 0; r < TOPK; ++r) {
                        const float w = fw[t * TOPK + r];
                        orig_sum += w;
                        if (!skipped[t * TOPK + r]) kept_sum += w;
                    }
                    if (kept_sum > 0.0f && kept_sum < orig_sum) {
                        const float sc = orig_sum / kept_sum;
                        for (int r = 0; r < TOPK; ++r)
                            fw[t * TOPK + r] = skipped[t * TOPK + r] ? 0.0f : fw[t * TOPK + r] * sc;
                    }
                }
            }
            return any_skipped;
        };
        auto collect_uniq = [](const int32_t* lid, int ne, int32_t* uniq) -> int {
            int nu = 0;
            for (int i = 0; i < ne; ++i) {
                const int32_t e = lid[i];
                if (e < 0) continue;
                bool seen = false;
                for (int u = 0; u < nu; ++u) if (uniq[u] == e) { seen = true; break; }
                if (!seen) uniq[nu++] = e;
            }
            std::sort(uniq, uniq + nu);
            return nu;
        };
#endif
        if (run_split_moe_ && run_cut_l_ && !cut_ids_) {
            const int code = (*run_cut_l_)[(size_t) s];
            const int l = code >> 1;
            if (code & 1) {
                st_->finish_layer();
                return;
            }
            const int32_t* ids = ids_.as<int32_t>();
            const float* pred = st_pred_ ? predL_.as<float>() + (size_t) l * MAXT * 512 : nullptr;
            const float* pred2 = predL2_.ptr ? predL2_.as<float>() + (size_t) l * MAXT * 512 : nullptr;
            const int ne = seg_T_ * TOPK;
#if defined(STRATA_Q4_LITE)
            int32_t feed_ids[MAXT * TOPK];
            float fw[MAXT * TOPK];
            bool skipped[MAXT * TOPK] = {};
            const bool any_skipped = tail_r > 0 && apply_tail_skip(l, ids, ne, feed_ids, fw, skipped);
            st_->begin_layer(l, seg_T_, TOPK, any_skipped ? feed_ids : ids, pred, pred2);
#else
            st_->begin_layer(l, seg_T_, TOPK, ids, pred, pred2);
#endif
            const int gx_gu = (*run_cut_gx_gu_)[(size_t) l];
            const int gx_dn = (*run_cut_gx_dn_)[(size_t) l];
            bool any_pend = false;
            for (int i = 0; i < ne; ++i) {
#if defined(STRATA_Q4_LITE)
                if (!skipped[i] && st_->pending(l, ids[i])) { any_pend = true; break; }
#else
                if (st_->pending(l, ids[i])) { any_pend = true; break; }
#endif
            }
            int32_t* pm = plan_miss_.as<int32_t>();
#if defined(STRATA_Q4_LITE)
            if (!any_pend && !any_skipped) {
#else
            if (!any_pend) {
#endif
                ++split_hit_layers_;
                pm[P_NG] = 0;
                pm[P_IGU] = gx_gu; pm[P_IGU + 1] = 0; pm[P_IGU + 2] = 1;
                pm[P_IDN] = gx_dn; pm[P_IDN + 1] = 0; pm[P_IDN + 2] = 1;
                return;
            }
#if defined(STRATA_Q4_LITE)
            if (any_pend) ++split_miss_layers_; else ++split_hit_layers_;
            int32_t lid[MAXT * TOPK], lw[MAXT * TOPK];
            std::memcpy(lid, any_skipped ? feed_ids : ids, (size_t) ne * sizeof(int32_t));
            if (any_skipped) std::memcpy(lw, fw, (size_t) ne * sizeof(int32_t));
            else std::memcpy(lw, wts_.ptr, (size_t) ne * sizeof(int32_t));
            int32_t uniq[MAXT * TOPK];
            const int nu = collect_uniq(lid, ne, uniq);
#else
            ++split_miss_layers_;
            int32_t lid[MAXT * TOPK], lw[MAXT * TOPK];
            std::memcpy(lid, ids, (size_t) ne * sizeof(int32_t));
            std::memcpy(lw, wts_.ptr, (size_t) ne * sizeof(int32_t));
            int32_t uniq[MAXT * TOPK];
            int nu = 0;
            for (int i = 0; i < ne; ++i) {
                const int32_t e = lid[i];
                bool seen = false;
                for (int u = 0; u < nu; ++u) if (uniq[u] == e) { seen = true; break; }
                if (!seen) uniq[nu++] = e;
            }
            std::sort(uniq, uniq + nu);
#endif
            int32_t hit_e[MAXT * TOPK], miss_e[MAXT * TOPK];
            int nh = 0, nm = 0;
            for (int u = 0; u < nu; ++u) {
                if (st_->pending(l, uniq[u])) miss_e[nm++] = uniq[u];
                else hit_e[nh++] = uniq[u];
            }
            const int pm_maxe = kqp_metal_on_ ? 640 : 128;
            const int pm_gstart = P_GEXP + pm_maxe, pm_etok = pm_gstart + pm_maxe + 4,
                      pm_ew = pm_etok + pm_maxe, pm_tokent = pm_ew + pm_maxe;
            int32_t* ph = plan_.as<int32_t>();
            int oe = 0;
            for (int gi = 0; gi < nh; ++gi) {
                const int32_t e = hit_e[gi];
                ph[P_GEXP + gi] = e;
                ph[pm_gstart + gi] = oe;
                for (int i = 0; i < ne; ++i) {
                    if (lid[i] == e) {
                        ph[pm_etok + oe] = i / TOPK;
                        ph[pm_ew + oe] = lw[i];
                        ph[pm_tokent + i] = oe;
                        ++oe;
                    }
                }
            }
            ph[pm_gstart + nh] = oe;
            ph[P_NG] = nh;
            ph[P_IGU] = gx_gu; ph[P_IGU + 1] = nh; ph[P_IGU + 2] = 1;
            ph[P_IDN] = gx_dn; ph[P_IDN + 1] = nh; ph[P_IDN + 2] = 1;
            uint32_t* smm = smap_miss_.as<uint32_t>();
            for (int gi = 0; gi < nm; ++gi) {
                const int32_t e = miss_e[gi];
                smm[e] = st_->slot_code_of(l, e);
                pm[P_GEXP + gi] = e;
                pm[pm_gstart + gi] = oe;
                for (int i = 0; i < ne; ++i) {
                    if (lid[i] == e) {
                        pm[pm_etok + oe] = i / TOPK;
                        pm[pm_ew + oe] = lw[i];
                        ph[pm_tokent + i] = oe;
                        ++oe;
                    }
                }
            }
#if defined(STRATA_Q4_LITE)
            if (any_skipped) {
                for (int i = 0; i < ne; ++i) if (skipped[i]) ph[pm_tokent + i] = MAXT * TOPK;
            }
#endif
            pm[pm_gstart + nm] = oe;
            pm[P_NG] = nm;
            pm[P_IGU] = gx_gu; pm[P_IGU + 1] = nm; pm[P_IGU + 2] = 1;
            pm[P_IDN] = gx_dn; pm[P_IDN + 1] = nm; pm[P_IDN + 2] = 1;
            return;
        }
        if (run_cut_l_ && (size_t) s < run_cut_l_->size()) s = (*run_cut_l_)[(size_t) s];   // (looped: the cut's physical layer)
#if defined(STRATA_Q4_LITE)
        if (sx_stream_) {
            sx_st_->ensure_layer(s, cut_ids_ ? cut_ids_ : ids_.as<int32_t>(), seg_T_ * TOPK, sxd_.as<strata_metal::SxDescH>());
            return;
        }
#endif
#if defined(STRATA_Q4_LITE)
        if (tail_r > 0) {
            const int32_t* ids = ids_.as<int32_t>();
            const int ne = seg_T_ * TOPK;
            int32_t feed_ids[MAXT * TOPK];
            float fw[MAXT * TOPK];
            bool skipped[MAXT * TOPK] = {};
            if (apply_tail_skip(s, ids, ne, feed_ids, fw, skipped)) {
                st_->at_layer(s, seg_T_, TOPK, feed_ids, st_pred_ ? predL_.as<float>() + (size_t) s * MAXT * 512 : nullptr,
                              predL2_.ptr ? predL2_.as<float>() + (size_t) s * MAXT * 512 : nullptr);
                int32_t lw[MAXT * TOPK];
                std::memcpy(lw, fw, (size_t) ne * sizeof(int32_t));
                int32_t uniq[MAXT * TOPK];
                const int nu = collect_uniq(feed_ids, ne, uniq);
                const int pm_maxe = kqp_metal_on_ ? 640 : 128;
                const int pm_gstart = P_GEXP + pm_maxe, pm_etok = pm_gstart + pm_maxe + 4,
                          pm_ew = pm_etok + pm_maxe, pm_tokent = pm_ew + pm_maxe;
                int32_t* ph = plan_.as<int32_t>();
                int oe = 0;
                for (int gi = 0; gi < nu; ++gi) {
                    const int32_t e = uniq[gi];
                    ph[P_GEXP + gi] = e;
                    ph[pm_gstart + gi] = oe;
                    for (int i = 0; i < ne; ++i) {
                        if (feed_ids[i] == e) {
                            ph[pm_etok + oe] = i / TOPK;
                            ph[pm_ew + oe] = lw[i];
                            ph[pm_tokent + i] = oe;
                            ++oe;
                        }
                    }
                }
                for (int i = 0; i < ne; ++i) if (skipped[i]) ph[pm_tokent + i] = MAXT * TOPK;
                ph[pm_gstart + nu] = oe;
                ph[P_NG] = nu;
                ph[P_IGU + 1] = nu;
                ph[P_IDN + 1] = nu;
                return;
            }
        }
#endif
        st_->at_layer(s, seg_T_, TOPK, cut_ids_ ? cut_ids_ : ids_.as<int32_t>(), st_pred_ && !cut_ids_ ? predL_.as<float>() + (size_t) s * MAXT * 512 : nullptr,
                      predL2_.ptr && !cut_ids_ ? predL2_.as<float>() + (size_t) s * MAXT * 512 : nullptr);
    }
private:
    std::vector<float> ple_hist_;    // NG_HIST x hc_dim normalized rows, row-fastest
    bool ple_on_ = false;
    int last_T_ = 0;
    mutable int head_rows_ = 0;      // rows of lm_ the last window's head wrote (logits_row)
    double last_gpu_ms_ = 0;
    int last_n_disp_ = 0;
    int32_t last_tokens_[MAXT] = {};
    std::vector<float> last_norm_;   // the window's normalized PLE rows (T x hc_dim), for commit
    // STRATA_METAL_LOGPOS=<path> (test tooling, one-token windows): per decode position the log-probability of the
    // token that came next (the next window's input: with --spec-follow, the forced text) and the top 64, in the
    // KL harness's row format (phaseA-tests cuda_p0/cuda_kl.py load_lp): pos, target, lp, argmax, 4 x 0, id:lp ...
    std::FILE* logpos_ = nullptr;
    bool lp_pend_ = false;
    int64_t lp_pos_ = 0, lp_first_ = -1;
    int32_t lp_arg_ = 0;
    double lp_lse_ = 0.0;
    std::vector<float> lp_row_;
    std::vector<std::pair<float, int32_t>> lp_top_;
    void logpos(int Tn, const int32_t* tokens, int64_t pos0, bool head);
    // STRATA_METAL_PROFILE=1: where a window's time goes, per window size (printed when the window goes away)
    struct Prof { int64_t n = 0; double pre = 0, rg = 0, gpu = 0, fin = 0, all = 0; };
    std::map<int, Prof> prof_;
    Prof cprof_, dprof_;   // commit (folds), the draft rounds
    double tp_pre_ = 0, tp_rg_ = 0;
    bool prof_printed_ = false;
public:
    void print_prof(bool periodic = false);
    ~Window();
    void prof_add(bool draft, double ms) { Prof& x = draft ? dprof_ : cprof_; ++x.n; x.all += ms; }
private:
    // the Q8_0 copies of the hyper-connection matrices (the default; STRATA_HC_Q8=0: the BF16 originals)
    // Gyro (agentionai's Hadamard-folded trellis experts, native_experts.txt v5 + hadamard.txt): the gate/up input is
    // H (s * x) and the down input H h, per block of 128; XR_ holds the rotated rows, hsx_/hsh_ the +/-1 signs
    bool had_on_ = false;
    int had_block_ = 128;
    bool gyro_dense_ = false;   // a trellis-expert file: its dense K-quants get their own GEMV tiles (gemv() below)
    bool had_gu(int l) const { return had_on_ && strata::kernels::cpu::hadamard_spec().gu(l); }
    bool had_dn(int l) const { return had_on_ && strata::kernels::cpu::hadamard_spec().down(l); }
    mtl::Buffer XR_, hsx_, hsh_;
    // one rotation dispatch: rows of `width` values (a multiple of 128) in place or from x to y; f16 = half rows
    void had_rows(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& x, size_t x_off,
                  const mtl::Buffer& y, size_t y_off, int rows, int width, const mtl::Buffer* signs, bool f16);
    // the prompt's h rows (half, padded rows of the expert tiles, their count in meta[8]): rotated in place, one
    // threadgroup a row through the indirect grid
    void had_rows_ind(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& h, const mtl::Buffer& meta);
    bool hc_q8_ = false;
    mtl::Buffer Q8_;
    std::map<std::string, size_t> q8off_;
#if defined(STRATA_Q4_LITE)
    // #10793: On-demand token_embd.weight streaming (saves ~785 MB - 1.0 GB in W_ in streaming mode):
    // memb_tab_ holds the active dvocab_ rows for single-CB GPU MTP + fast CPU lookup;
    // rare tokens outside dvocab_ fall back to F_NOCACHE pread via st_->read().
    bool te_stream_ = false;
    uint64_t te_off_ = 0;
    int te_type_ = 0;
    size_t te_rb_ = 0;
    mtl::Buffer memb_tab_;
    std::vector<int32_t> dvocab_inv_;
    void dequant_embd_row(int32_t tok, float* dst) const {
        if (tok < 0 || (int64_t) tok >= n_vocab_) { std::memset(dst, 0, (size_t) N * 4); return; }
        if (!te_stream_) {
            const gguf::Tensor& te = T("token_embd.weight");
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tok * ref::row_bytes(te.type, N), dst, N);
            return;
        }
        if (memb_tab_.ptr && (size_t) tok < dvocab_inv_.size()) {
            const int32_t idx = dvocab_inv_[(size_t) tok];
            if (idx >= 0) {
                ref::dequant(te_type_, (const uint8_t*) memb_tab_.ptr + (size_t) idx * te_rb_, dst, N);
                return;
            }
        }
        uint8_t raw[8192];
        if (te_rb_ <= sizeof(raw) && st_ && st_->read(raw, te_rb_, te_off_ + (uint64_t) tok * te_rb_)) {
            ref::dequant(te_type_, raw, dst, N);
        } else {
            std::vector<uint8_t> buf(te_rb_);
            if (st_ && st_->read(buf.data(), te_rb_, te_off_ + (uint64_t) tok * te_rb_))
                ref::dequant(te_type_, buf.data(), dst, N);
            else std::memset(dst, 0, (size_t) N * 4);
        }
    }
#endif
    // MTP
    bool mtp_on_ = false;
    uint32_t mtp_ring_mask_ = 0;   // MTP 4096-cell ring mask (0 when max_cells_ <= 4096)
    std::vector<int64_t> mtp_ring_pos_;   // logical cell index stored in each physical ring slot (-1 = empty)
    int lmtp_ = -1;
    gguf::File fm_;
    mtl::Buffer Wm_, mnorm_, mR_, memb_, men_, me2_, mhn_, mh2_, midx_, mbo_, minj_[2], mqids_, mlm_;
    std::map<std::string, size_t> mnorm_off_;
    std::vector<mtl::Buffer> mkq_, mvq_, mksc_, mvsc_, mtail_, mdead_, mpooled_;
    // the draft head over a token subset (data/draft_vocab.bin, as the CUDA drafter): its rows gathered from the head
    mtl::Buffer mhead_;
    gguf::Tensor mhead_t_;
    std::vector<int32_t> dvocab_;
    // the draft layer's BF16 matrices in Q8_0 (half the bytes a draft step reads; drafts only: the verify window
    // decides every token).  STRATA_METAL_MTP_Q8=0 keeps BF16.
    mtl::Buffer mq8_;
    std::map<std::string, gguf::Tensor> mq8t_;
    const mtl::Buffer& MB(const std::string& name) const { return mq8t_.count(name) ? mq8_ : Wm_; }
    const gguf::Tensor& TQ(const std::string& name) const {
        auto it = mq8t_.find(name);
        return it != mq8t_.end() ? it->second : TM(name);
    }
    Act XEn_, XHn_;
    PromptBufs pb_;
    // The drafter's K/V rows of a prompt chunk run on a second queue while the next chunk's main work runs on the first (the two touch
    // different buffers: the chunk's final residual rows are double-buffered, pb_.R / pb_.R2).  The drafter's rows of chunk c+1 wait for
    // chunk c's (they share the drafter's cache and scratch).  STRATA_METAL_MTP_OVERLAP=0: each chunk's rows run before the next chunk.
    bool mtp_ovl_ = !(std::getenv("STRATA_METAL_MTP_OVERLAP") && std::string(std::getenv("STRATA_METAL_MTP_OVERLAP")) == "0");
    void* mtp_async_ = nullptr;
    void mtp_wait() { if (mtp_async_) { cx_->wait_async(mtp_async_); mtp_async_ = nullptr; } }
    mtl::Buffer mpemb_;                    // the drafter's prompt embedding rows (mtp_prefill, one command buffer)
    size_t mpemb_rows_ = 0;
    const mtl::Buffer* membp_ = nullptr;   // mtp_encode's embedding rows (nullptr: memb_)
    const mtl::Buffer* mpsrc_ = nullptr;   // the drafter's prompt rows (nullptr: R_)
    // STRATA_KQP_METAL=1 batched sliding-ring slot MTP (512 cells/slot, lazy-allocated on first batch draft)
    static constexpr int kMtpRingCells = 512;
    static constexpr int kMtpBatchMaxSteps = 4;
    bool mtp_ring_init_ = false;
    mtl::Buffer mkqBig_, mvqBig_, mkscBig_, mvscBig_, mrinfo_, mrinfo_attn_, mqids_b_, mR_in_, mlm_b_, dout_b_, dprob_b_;
    size_t st_mkq_ = 0, st_msc_ = 0;
    std::vector<int64_t> mtp_slot_floor_;
    bool ensure_mtp_ring(std::string& err);
    void mtp_encode_batch(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, int n, const int32_t* tokens,
                          int slice, bool full);
    bool coop_k4();
    // the vision path: the embedding row of an absolute position (an image row, or null), the M-RoPE table rows a
    // window reads copied into mrope_ (qsa_prep's buffer 20, function constant 24)
    const float* img_row(int64_t pos) const { return g_embd_rows ? g_embd_rows[pos] : nullptr; }
    mtl::Buffer mrope_;
    // the PLE conv kernel as F16 (ple_conv_add reads half): the file's own F16 tensor, or an F32 one (Unsloth's)
    // narrowed with round-to-nearest-even as the host loader does
    mtl::Buffer plekw_;
    bool plekw_own_ = false;
    mtl::Arg kw_arg() { return plekw_own_ ? mtl::Arg::B(plekw_) : mtl::Arg::B(W_, T("blk.1.ple_conv1d.weight").offset); }
    const uint16_t* kw_host() {
        return plekw_own_ ? plekw_.as<uint16_t>()
                          : (const uint16_t*) ((const uint8_t*) W_.ptr + T("blk.1.ple_conv1d.weight").offset);
    }
    bool mrope_on() const { return g_mrope_host != nullptr; }
    void mrope_sync(int64_t c0, int64_t n) {
        if (!mrope_on()) return;
        const int64_t a = std::max<int64_t>(0, c0 & ~(int64_t) 3), b = std::min<int64_t>(max_cells_, c0 + n);
        // a batch slot's own window (activate, the slot-by-slot path): the slot's table, not the process's
        const SeqSet* live = active_ != 0 && (size_t) active_ < sets_.size() ? sets_[(size_t) active_].get() : nullptr;
        const int32_t* src = live != nullptr && live->mrope.bytes > 0 ? live->mrope.as<int32_t>() : g_mrope_host;
        if (b > a) std::memcpy(mrope_.as<int32_t>() + a * 3, src + a * 3, (size_t) (b - a) * 12);
    }
    mtl::Constants qsa_c() const { return mrope_on() ? mtl::Constants().b(24, true) : mtl::Constants(); }
    std::string qsa_k() const { return mrope_on() ? "qsa_prep#mrope" : "qsa_prep"; }
    int m5_layout_ = -1;   // the M5's matmul2d layout (coop_k4), asked once: the M4's tiles differ
    bool m5_layout() { if (m5_layout_ < 0) m5_layout_ = coop_k4() ? 1 : 0; return m5_layout_ == 1; }
    bool pc_setup(int C);
    void pc_kprof(const std::vector<mtl::Dispatch>& ds, int nT, int64_t pos0);
    // the chunk's host rows (the embedding rows and the PLE table rows): computed on a thread while the GPU runs the previous
    // chunk (STRATA_METAL_PROMPT_HOSTPIPE=0 computes them inline before each chunk)
    struct PcHost {
        int nT = 0;
        int64_t pos0 = -1;
        std::vector<float> emb, ple;
        double ms = 0, ms_emb = 0;
        bool ok = true;
        std::string err;
    };
    bool pc_host_rows(const int64_t* tokens, int nT, int64_t pos0, const int32_t prev_in[2], PcHost& out);
    std::future<PcHost> pc_next_;
    void pc_drain() { if (pc_next_.valid()) pc_next_.wait(); }
    bool pc_chunk(const int64_t* tokens, int nT, int64_t pos0, std::string& err, const int64_t* next_tokens = nullptr, int next_nT = 0);
    bool pc_chunk_multi(const std::vector<MultiSeg>& chunk_segs, int nT, std::string& err);
    // the draft round in one command buffer (msl/mtp_chain.metal): STRATA_METAL_MTP_CHAIN=0 runs a command buffer
    // per step with the host's pick and embedding (as before)
    int lchain_ = -1;
    bool chain_ = false;
    mtl::Buffer dout_, dprob_, posv_, dmap_;
};

namespace {
// A repack (metal_repack.py: <file>.repack.lock) or setup's model preparation (.preparing.lock) beside the GPU's file holds a lock
// with its pid.  The repack and the pack move 100+ GB through the disk and one holds up to 20 GB of memory: an engine of 70-90 GB
// beside them is what froze the 128 GB M5 Max twice (watchdog panics, 2026-10-13).  Returns the pid of a live one, else 0.
// STRATA_METAL_IGNORE_REPACK=1 starts anyway (your choice).
long repack_pid_running(const std::string& model_file) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::path(model_file).parent_path().empty() ? fs::path(".") : fs::path(model_file).parent_path();
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string n = e.path().filename().string();
        const bool lock = n == ".preparing.lock" || (n.size() > 12 && n.compare(n.size() - 12, 12, ".repack.lock") == 0);
        if (!lock) continue;
        std::FILE* f = std::fopen(e.path().string().c_str(), "r");
        long pid = 0;
        if (f) { if (std::fscanf(f, "%ld", &pid) != 1) pid = 0; std::fclose(f); }
        if (pid > 0 && pid != (long) getpid() && (kill((pid_t) pid, 0) == 0 || errno == EPERM)) return pid;
    }
    return 0;
}
}  // namespace

uint64_t metal_phys_bytes() {
    uint64_t phys = 0;
    size_t plen = sizeof(phys);
    sysctlbyname("hw.memsize", &phys, &plen, nullptr, 0);
    if (const char* pe = std::getenv("STRATA_METAL_PHYS_GB"); pe && *pe) {
        const double gb = std::atof(pe);
        if (gb > 0.0) phys = (uint64_t) (gb * (double) (1ull << 30));
    }
    return phys;
}

uint64_t metal_working_set_bytes(const mtl::Context& cx) {
    uint64_t ws = cx.recommended_working_set();
    if (const char* pe = std::getenv("STRATA_METAL_PHYS_GB"); pe && *pe) {
        const double gb = std::atof(pe);
        if (gb > 0.0) {
            const double frac = gb <= 24.0 ? (2.0 / 3.0) : 0.78;
            const uint64_t sim = (uint64_t) (gb * (double) (1ull << 30) * frac);
            if (ws == 0 || sim < ws) ws = sim;
        }
    }
    return ws;
}

static constexpr int NEXP_SX = 256;   // routed experts per layer of Qwen4-35B-A3B
// The routed experts of a Qwen4 .strata file: the header's section table (no zstd: the manifest is not needed), the expert directory
// (Section 3, 32-byte entries, [layer * n_expert + expert]) as the descriptor table of q4m_moe.metal, Section 4 mapped and wrapped.
bool Window::sx_open(const std::string& path, int layers, mtl::Buffer& b4, mtl::Buffer& bd, void*& map, size_t& len, std::string& err, uint64_t dense_bytes) {
#if defined(STRATA_Q4_LITE)
    using SxDescH = strata_metal::SxDescH;
#else
    struct SxDescH { uint64_t ptr; int32_t gu, dn, dn_off, body; };
#endif
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { err = "metal window: cannot open the .strata experts file " + path; return false; }
    uint8_t hdr[4096];
    const size_t got = std::fread(hdr, 1, sizeof hdr, fp);
    if (got != sizeof hdr || std::memcmp(hdr, "STRATA\0\1", 8) != 0) { std::fclose(fp); err = "metal window: " + path + " is not a .strata v1 file"; return false; }
    uint16_t nsec = 0;
    std::memcpy(&nsec, hdr + 14, 2);
    uint64_t probe = 0;
    std::memcpy(&probe, hdr + 0x10, 8);
    const size_t toff = probe < 4096 ? 0x20 : 0x10;
    if (nsec < 5 || nsec > 8) { std::fclose(fp); err = "metal window: unexpected section count in " + path; return false; }
    uint64_t fo[8] = {}, bl[8] = {};
    for (int i = 0; i < nsec; ++i) {
        std::memcpy(&fo[i], hdr + toff + 64 * i, 8);
        std::memcpy(&bl[i], hdr + toff + 64 * i + 8, 8);
    }
    const size_t n_ent = (size_t) (bl[3] / 32), want = (size_t) layers * (size_t) NEXP_SX;
    if (n_ent < want) { std::fclose(fp); err = "metal window: the expert directory has " + std::to_string(n_ent) + " entries, expected " + std::to_string(want); return false; }
    std::vector<uint8_t> dir((size_t) bl[3]);
    if (std::fseek(fp, (long) fo[3], SEEK_SET) != 0 || std::fread(dir.data(), 1, dir.size(), fp) != dir.size()) { std::fclose(fp); err = "metal window: cannot read the expert directory"; return false; }
    std::fclose(fp);
    std::vector<SxDescH> d(want);   // (MTP.strata pads its directory to 512 entries: the empty second half is not read)
    size_t max_expert = (size_t) 8 << 20;
    for (size_t i = 0; i < want; ++i) {
        const uint8_t* ep = dir.data() + 32 * i;
        uint64_t off; uint32_t bb, dno;
        std::memcpy(&off, ep + 8, 8);
        std::memcpy(&bb, ep + 16, 4);
        std::memcpy(&dno, ep + 20, 4);
        d[i] = {off, (int32_t) ep[2], (int32_t) ep[3], (int32_t) dno, (int32_t) bb};
        const uint16_t eid = (uint16_t) (ep[0] | (ep[1] << 8));
        if (eid != (uint16_t) (i % (size_t) NEXP_SX)) { err = "metal window: the expert directory is not in layer * 256 + expert order"; return false; }
        if ((size_t) bb > max_expert) max_expert = (size_t) bb;
    }
    if (fo[4] % 16384 || bl[4] % 16384) { err = "metal window: Section 4 of " + path + " is not 16 KiB aligned"; return false; }
#if defined(STRATA_Q4_LITE)
    // #11766 (F23): on tight-RAM Macs (e.g. 16 GB) where Section 4 + dense weights exceed Metal working set,
    // stream .strata experts through a bounded hot-expert LRU arena instead of failing or OOMing.
    if (layers == G_NL && strata_metal::SxStream::wanted((size_t) bl[4], (size_t) dense_bytes, *cx_)) {
        bd = cx_->alloc(want * sizeof(SxDescH));
        b4 = cx_->alloc(64);
        sx_st_ = std::make_unique<strata_metal::SxStream>();
        if (!sx_st_->init(*cx_, path, fo[4], bl[4], layers, NEXP_SX, d, (size_t) dense_bytes, bd.as<SxDescH>(), err)) {
            sx_st_.reset();
            return false;
        }
        sx_stream_ = true;
        map = nullptr;
        len = (size_t) bl[4];
        return true;
    }
#endif
    // #8352 / Q4-10: a .strata pack currently maps all of Section 4 into GPU memory; fail upfront with a clear
    // memory message rather than crashing inside Metal with kIOGPUCommandBufferCallbackErrorOutOfMemory on 16 GB Macs.
    const uint64_t rws_lim = metal_working_set_bytes(*cx_);
    const uint64_t sx_need = (uint64_t) bl[4] + dense_bytes;
    if (rws_lim > 0 && sx_need > rws_lim) {
        char msg[512];
        std::snprintf(msg, sizeof msg,
                      "metal window: this .strata pack needs %.1f GB of GPU memory (%.1f GB experts + %.1f GB dense weights), "
                      "which exceeds this Mac's %.1f GB GPU working set limit (a .strata pack currently keeps all experts resident "
                      "in GPU memory; use a smaller tier or a GGUF quant that can stream experts from the SSD)",
                      sx_need / 1e9, (double) bl[4] / 1e9, (double) dense_bytes / 1e9, rws_lim / 1e9);
        err = msg;
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "metal window: cannot open " + path; return false; }
    map = ::mmap(nullptr, (size_t) bl[4], PROT_READ, MAP_PRIVATE, fd, (off_t) fo[4]);
    ::close(fd);
    if (map == MAP_FAILED) { map = nullptr; err = "metal window: mmap of the experts of " + path + " failed"; return false; }
    len = (size_t) bl[4];
    // Pre-touch pages only when Section 4 fits comfortably within the GPU's working set; on 16 GB Macs running Compact/Balanced,
    // faulting all 14-25 GiB up-front causes kIOGPUCommandBufferCallbackErrorOutOfMemory (#8636/#9767).
    const size_t rws = (size_t) cx_->recommended_working_set();
    if (rws == 0 || len <= (rws / 4) * 3) {
        volatile uint8_t sink = 0;
        for (size_t o = 0; o < len; o += 16384) sink = sink + ((const uint8_t*) map)[o];
        (void) sink;
    }
    // Wrap Section 4 with overlap >= max_expert so every individual expert body sits contiguously inside one MTLBuffer chunk
    // even when Section 4 is hotness-ordered across layers and exceeds maxBufferLength (#9767).
    b4 = cx_->wrap(map, len, max_expert);
    if (b4.handle == nullptr) { err = "metal window: cannot wrap the experts of " + path + " as a Metal buffer"; return false; }
    cx_->keep_resident(b4, true);
    for (size_t i = 0; i < want; ++i) d[i].ptr = cx_->gpu_address(b4, (size_t) d[i].ptr);
    bd = cx_->alloc(want * sizeof(SxDescH));
    std::memcpy(bd.ptr, d.data(), want * sizeof(SxDescH));
    std::fprintf(stderr, "strata metal: Qwen4 .strata experts from %s (%.2f GiB, %zu experts, %zu chunk(s), max expert %.1f MiB)\n",
                 path.c_str(), len / 1073741824.0, want, b4.chunks ? b4.chunks->size() : (size_t) 1, max_expert / 1048576.0);
    return true;
}

bool Window::init(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, const std::string& shard1,
                  int max_t, int64_t max_cells, std::string& err) {
    ss_ = &ss;
    main_ss_ = &ss;
    max_t_ = std::min(max_t, MAXT);
    max_cells_ = max_cells;
    // The 19 fields the CUDA guard compares with the compiled shape (strata::geometry_unsupported, + rms_eps); the two it leaves free are
    // checked here: the routed experts per layer (the router kernels take NL = 16, i.e. 512, and 8, i.e. 256 for the expert-pruned
    // Coder) and the experts per token (the kernels are built for TOPK).
    const bool experts_ok = g.n_expert == NEXP || (NEXP == 512 && g.n_expert == 256);
    if (!strata::geometry_unsupported(g).empty() || !experts_ok || g.n_expert_used != TOPK) {
        err = "metal window: the geometry differs from Qwen3.8-Flash-Next's";
        return false;
    }
    nexp_ = (int) g.n_expert;   // 512, or 256 (the expert-pruned Coder); the routers' logits rows keep a 512-float stride either way
    eps_ = 1e-6f;
    const double t0 = now_ms();
    if (const long rp = repack_pid_running(shard1); rp > 0 && !(std::getenv("STRATA_METAL_IGNORE_REPACK") && std::string(std::getenv("STRATA_METAL_IGNORE_REPACK")) == "1")) {
        err = "metal window: a model repack or setup's preparation is running here (pid " + std::to_string(rp) + "): the engine is not started "
              "beside it (it froze a 128 GB Mac twice); wait for it to finish, or set STRATA_METAL_IGNORE_REPACK=1";
        return false;
    }
    if (!f_.open(shard1, err)) return false;
    cx_ = std::make_unique<mtl::Context>();
#if defined(STRATA_Q4_LITE)
    {
        auto reclaim_cb = [](void* u, size_t need) -> uint64_t {
            Window* w = static_cast<Window*>(u);
            uint64_t freed = strata::gpu::purge_device_allocations(1u << 20);
            if (w->st_ && w->st_->ready()) {
                const uint64_t ask = std::max<uint64_t>(need, 2ull << 30);
                freed += w->st_->shrink(ask);
                if (freed < ask) freed += w->st_->shed_prompt_band();
            }
            if (freed == 0 && !w->stream_) {
                resident_purge();
                freed += strata::gpu::purge_device_allocations(64u << 10);
            }
            return freed;
        };
        cx_->set_oom_reclaimer(reclaim_cb, this);
        strata::gpu::set_oom_reclaimer(reclaim_cb, this);
    }
#endif
    g_apple7 = cx_->has_family_apple(7) && !cx_->has_family_apple(8);
    if (const auto it = f_.meta_str.find("qwen4exp.strata_experts"); it != f_.meta_str.end()) {
        sx_on_ = true;
        uint64_t dense_bytes = 0;
        for (const auto& kv : f_.tensors) {
            if (kv.first == "per_layer_token_embd.weight") continue;
            if (kv.first.find("_exps.") != std::string::npos) continue;
            dense_bytes += kv.second.bytes;
        }
        if (!sx_open(it->second, G_NL, sx4_, sxd_, sx_map_, sx_len_, err, dense_bytes)) return false;
        if (const auto dr = f_.meta_str.find("qwen4exp.dense_rot"); dr != f_.meta_str.end() && dr->second == "1") {
            if (loop_adapter_wanted()) { err = "metal window: this GGUF keeps the dense weights in the .strata's rotated domain (qwen4exp.dense_rot); the Loop adapter reads the raw activations: convert with Q4S_ROT=0 for the Loop"; return false; }
            rot_ = true;
        }
    }
#if defined(STRATA_Q4_LITE)
    stream_ = sx_stream_ ? false : ExpertStream::wanted(f_, *cx_, max_cells);
    {
        std::vector<int> exp_types;
        exp_types.reserve((size_t) G_NL);
        for (int l = 0; l < G_NL; ++l) {
            if (const gguf::Tensor* g = f_.find("blk." + std::to_string(l) + ".ffn_gate_exps.weight"))
                exp_types.push_back((int) g->type);
        }
        g_f16_auto = !sx_on_ && f16_auto_for_dtypes(f_.path, exp_types, stream_, m5_layout());
    }
#else
    stream_ = ExpertStream::wanted(f_, *cx_);
    // STRATA_METAL_F16 unset: per-generation auto policy (M5: IQ3_S/Q2_0 resident + IQ4_XS streamed; M1-M4: K builds + IQ3_XXS too).
    g_f16_auto = !sx_on_ && f16_auto_for(f_.path, stream_, m5_layout());
#endif
    if (stream_) {
        // the model does not fit: the dense weights are read into memory below, the experts stream from the SSD
        st_ = std::make_unique<ExpertStream>();
        {   // the compiled shape's layers (Flash-Next 48; q4_lite 40: ExpertStream::open(f, err) assumes 48 and stops at "blk.40. has no routed experts")
            std::vector<std::string> pfx((size_t) G_NL);
            for (int l = 0; l < G_NL; ++l) pfx[(size_t) l] = "blk." + std::to_string(l) + ".";
            if (!st_->open(f_, pfx, err)) return false;
        }
    } else {
        // a Gyro file holds the PLE table (54 GB of the 92) in the same GGUF: the host code reads it with direct I/O,
        // no kernel touches it, so it is neither wrapped nor read ahead (it would take its 54 GB of file pages and
        // wired GPU residency); the rest is wrapped as the ranges around it
        const gguf::Tensor* ple = f_.find("per_layer_token_embd.weight");
        const size_t pg = 16384, maxlen = (size_t) cx_->max_buffer_length() / pg * pg;
        std::vector<std::pair<size_t, size_t>> ranges;
        size_t head = 0, tail = 0;
        if (ple && ple->bytes > 0) {
            head = std::min<size_t>(ple->offset / pg * pg, f_.map_bytes);
            tail = std::min<size_t>((ple->offset + ple->bytes + pg - 1) / pg * pg, f_.map_bytes);
            if (head > 0) ranges.push_back({0, head});
            if (tail < f_.map_bytes) ranges.push_back({tail, f_.map_bytes});
        }
        bool split = !ranges.empty() && !(std::getenv("STRATA_METAL_WRAP_PLE") && std::string(std::getenv("STRATA_METAL_WRAP_PLE")) == "1");
        for (const auto& rg : ranges)
            if (rg.second - rg.first > maxlen) split = false;
        if (split) {
            for (const auto& rg : ranges) madvise((uint8_t*) f_.map + rg.first, rg.second - rg.first, MADV_WILLNEED);
            // pages of the table the header parse or an earlier run left in the mapping: not wanted
            madvise((uint8_t*) f_.map + head, tail - head, MADV_RANDOM);
            W_ = cx_->wrap_ranges(f_.map, ranges);
        } else {
            madvise(f_.map, f_.map_bytes, MADV_WILLNEED);
            // the chunks of a model bigger than one Metal buffer overlap by the largest range bound at one offset: a tensor,
            // or a layer's routed experts (gate, up and down, bound together at the first of them: moe_rebase)
            size_t span = 0;
            // (the PLE table is read from the file by the shared host code, never by a kernel: a Gyro file holds it in the same
            // GGUF - 54 GB, more than a chunk can overlap by - so it does not set the span)
            for (const auto& kv : f_.tensors)
                if (kv.first != "per_layer_token_embd.weight") span = std::max<size_t>(span, kv.second.bytes);
            for (int l = 0; l < G_NL; ++l) {
                const std::string b = "blk." + std::to_string(l) + ".";
                const gguf::Tensor *g = f_.find(b + "ffn_gate_exps.weight"), *u = f_.find(b + "ffn_up_exps.weight"),
                                   *d = f_.find(b + "ffn_down_exps.weight");
                if (!g || !u || !d) continue;
                const uint64_t lo = std::min({g->offset, u->offset, d->offset});
                const uint64_t hi = std::max({g->offset + g->bytes, u->offset + u->bytes, d->offset + d->bytes});
                span = std::max<size_t>(span, hi - lo);
            }
            W_ = cx_->wrap(f_.map, f_.map_bytes, span);
        }
        if (W_.handle == nullptr) { err = "metal window: cannot wrap " + shard1 + " as a Metal buffer"; return false; }
    }
    n_vocab_ = (int64_t) T("output.weight").shape[1];
    if (const gguf::Tensor* e0 = f_.find("blk.0.ffn_gate_exps.weight")) gyro_dense_ = e0->type >= 144;
    if (strata::core::kqp_metal_enabled()) {
        if (strata::core::kqp_metal_device_ok(cx_->device_name())) {
            kqp_metal_on_ = true;
            std::fprintf(stderr, "strata metal: STRATA_KQP_METAL=1 active on %s (MAXT=%d, slot_cap=%d; every Metal KQP path is exact, "
                                 "=1 and STRATA_KQP_METAL_EXACT=1 run the same)\n",
                         cx_->device_name().c_str(), MAXT, g_slot_cap);
        } else {
            std::fprintf(stderr, "strata metal: STRATA_KQP_METAL=1 refused on unsupported device '%s' (keeping stock path)\n",
                         cx_->device_name().c_str());
        }
    }
    {
        using namespace strata_metal;
        auto cc = [&](const MslLib& L) { return cx_->compile(L.files, L.prelude); };
        // Enable GEMV_DECODE_ONCE on both Apple7 (M1) and Apple8 (M2) (#10989, #11345, #11348).
        const bool decode_once = cx_->has_family_apple(7) && !cx_->has_family_apple(9);
        lib_ = cc(lib_core(metal_f16(), kq_down_prelude(f_), kqp_metal_on_, decode_once));
        lgdn_ = cc(lib_gdn());
        lqsa_ = cc(lib_qsa());
        lsmp_ = cc(lib_sample());
        lple_ = cc(lib_ple(engine_msl_dir()));
        if (sx_on_) lsx_ = cx_->compile({"sk_codes.metal", "q4m_moe.metal"}, "");
    }
    if (loop_adapter_wanted() && !loop_open(err)) return false;

    const int MAXC = (int) std::max<int64_t>(4096, (max_cells + 64) / 4 * 4 + 64), MB = MAXC / 4 + 2;
    max_cells_ = MAXC;
    auto A = [&](size_t bytes) { return cx_->alloc(bytes); };
    R_ = A(4 * MAXT * HC * N); bo_ = A(4 * MAXT * N); inj_[0] = A(4 * MAXT * HC); inj_[1] = A(4 * MAXT * HC);
    xn_ = A(4 * MAXT * HC * N); lo_ = A(4 * MAXT * LR); qkv_ = A(4 * MAXT * G_CONV); z_ = A(4 * MAXT * G_ZV);
    al_ = A(4 * MAXT * G_HV); be_ = A(4 * MAXT * G_HV); yg_ = A(4 * MAXT * G_ZV); logits_ = A(4 * MAXT * 512);
    ids_ = A(4 * MAXT * TOPK); wts_ = A(4 * MAXT * TOPK); plan_ = A(4 * P_INTS); plan_miss_ = A(4 * P_INTS); smap_miss_ = A(4 * 512); h_ = A(4 * MAXT * TOPK * NFF);
#if defined(STRATA_Q4_LITE)
    ye_ = A(4 * (MAXT * TOPK + 1) * N);
    std::memset(ye_.as<float>() + (size_t) MAXT * TOPK * N, 0, (size_t) N * sizeof(float));
#else
    ye_ = A(4 * MAXT * TOPK * N);
#endif
    gsh_ = A(4 * MAXT * NFF); ush_ = A(4 * MAXT * NFF); ysh_ = A(4 * MAXT * N);
    sg_ = A(4 * MAXT * 4); qfull_ = A(4 * MAXT * G_QFULL); kcur_ = A(4 * MAXT * G_KV); vcur_ = A(4 * MAXT * G_KV);
    iqr_ = A(4 * MAXT * G_IQR); ikr_ = A(4 * MAXT * G_ID); qcur_ = A(4 * MAXT * G_QOUT); qidx_ = A(4 * MAXT * G_IH * G_ID);
    scores_ = A(4 * (size_t) MAXT * MB); qids_ = A(4 * MAXT * G_BUD);
    part_ = A(4 * (size_t) MAXT * G_QCHUNKS2 * G_QH * (G_QD + 2));
    tkcand_ = A(4 * (size_t) MAXT * kTopkSplit * kTopkSlot); tkcnt_ = A(4 * (size_t) MAXT * kTopkSplit);   // qsa_topk_part / _merge
    cs_ = A(8 * (size_t) (MAXC + 16) * 32); lm_ = A(4 * (size_t) MAXT * n_vocab_); apv_ = A(4 * MAXT * 120);
    api_ = A(4 * MAXT * 120); tokout_ = A(4 * MAXT); emb_ = A(4 * MAXT * N); pkey_ = A(4 * MAXT * G_HCD);
    pval_ = A(4 * MAXT * N);
    // the GDN layers' window inputs, kept per layer so commit() can fold the accepted prefix into the state
    const size_t NGS = gdn_slots().size();   // G_NGDN, plus the looped core's extra passes
    if (g_slot_cap == 0 && std::getenv("STRATA_METAL_GDN_REUSE") && std::string(std::getenv("STRATA_METAL_GDN_REUSE")) == "1") {
        gst_spec_.reserve(NGS);
        for (size_t i = 0; i < NGS; ++i) gst_spec_.push_back(A(GST_B));
        std::fprintf(stderr, "strata metal: retain full GDN verify states (%.1f MiB)\n", double(NGS * GST_B) / (1 << 20));
    }
    qkvL_ = A(4 * NGS * MAXT * G_CONV); alL_ = A(4 * NGS * MAXT * G_HV); beL_ = A(4 * NGS * MAXT * G_HV);
    zL_ = A(4 * NGS * MAXT * G_ZV); ydump_ = A(4 * MAXT * G_ZV);
    keyn_ = A(4 * MAXT * G_HCD); qn_ = A(4 * MAXT * G_HCD); gated_ = A(4 * MAXT * G_HCD); normW_ = A(4 * MAXT * G_HCD);
    mrope_ = A(12 * (size_t) (MAXC + 16));
    if (sx_on_) { sxr_ = A(4 * (size_t) MAXT * N); sgu_ = A(4 * (size_t) MAXT * TOPK * 2 * NFF); sxg_ = A(4 * (776 + (size_t) MAXT * TOPK)); }
    bigs_ok_ = g_slot_cap > 0;
    const size_t NSET = 1 + (size_t) std::max(0, g_slot_cap);
    auto R256 = [](size_t b) { return (b + 255) / 256 * 256; };
    st_gst_ = R256(GST_B); st_hist_ = R256(HIST_B); st_kq_ = R256((size_t) MAXC * G_QKV * G_QD);
    st_sc_ = R256(2 * (size_t) MAXC * G_QKV * 4); st_tail_ = R256(TAIL_B); st_dead_ = R256(DEAD_B);
    st_pooled_ = R256(2 * (size_t) MB * G_ID); st_ple_ = R256(PLEH_B);
    // the set-0 view of a new buffer of `bytes` per set (or a plain buffer when there are no batch slots)
    auto SV = [&](std::vector<mtl::Buffer>& bigs, size_t bytes, size_t stride, size_t per = 1, size_t which = 0,
                  bool kv = false) {
        auto make = [&](size_t b) { return kv && kv_elastic_ ? kv_pool(b) : A(b); };
        if (!bigs_ok_) { bigs.push_back(mtl::Buffer()); return make(bytes); }
        if (which == 0) bigs.push_back(make(stride * per * NSET));
        return view_of(bigs.back(), which * stride, bytes);
    };
    kv_elastic_ = std::getenv("STRATA_METAL_KV_ELASTIC") && std::string(std::getenv("STRATA_METAL_KV_ELASTIC")) == "1";
    if (kv_elastic_) {   // the 12 QSA layers' pools for every set, and the MTP draft layer's (mtp_load, after init)
        auto pg = [](size_t b) { return (b + 16383) / 16384 * 16384; };
        kvmap_bytes_ = 12 * (2 * pg(st_kq_ * NSET) + 2 * pg(st_sc_ * NSET) + pg(st_pooled_ * NSET)) +
                       2 * pg((size_t) MAXC * G_QKV * G_QD) + 2 * pg(2 * (size_t) MAXC * G_QKV * 4) + pg(4 * (size_t) MB * G_ID);
        kvmap_ = mmap(nullptr, kvmap_bytes_, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (kvmap_ == MAP_FAILED) { kvmap_ = nullptr; err = "metal window: the elastic K/V mapping failed"; return false; }
        std::fprintf(stderr, "strata metal: elastic K/V: %d cells reserved (%.2f GB of address space, mapped as the "
                             "context grows)\n", MAXC, kvmap_bytes_ / 1e9);
    }
    if (bigs_ok_) { pleBig_ = A(st_ple_ * NSET); pleHist_ = view_of(pleBig_, 0, PLEH_B); } else pleHist_ = A(PLEH_B);
    rinfo_ = A(4 * (8 + 4 * MAXT));
    st_mrope_ = R256(12 * (size_t) (MAXC + 16));
    auto act = [&](int n) {
        Act a;
        a.n = n;
        a.b = A(4 * ((size_t) 4 * MAXT * n + (size_t) MAXT * n / 16) + (metal_f16() ? (size_t) 2 * 3 * MAXT * n : 0));
        return a;
    };
    XA_ = act(N); XF_ = act(N); XY_ = act(G_ZV); XQ_ = act(G_QOUT); XH_ = act(NFF); XE_ = act(N);
    if (metal_f16()) h16_ = A(2 * (size_t) MAXT * TOPK * NFF);
    // Always allocate ikrL_ (~320 KiB) so solo multi-row windows save and roll back QSA indexer tails cleanly
    // without requiring STRATA_KQP_METAL=1 (fixes NULL deref in Window::commit on partial draft accept).
    ikrL_ = A(4 * (size_t) (G_NL / G_QI) * MAXT * G_ID);
    if (kqp_metal_on_) {
        hprep_ = A(4 * (size_t) MAXT * TOPK * NFF);
        hs16_ = A(4 * (size_t) MAXT * TOPK * (NFF / 16));
        ginfo_ = A(4 * 4 * (size_t) MAXT);
    }
    if (metal_f16() && !stream_) {
        bool ok = true;
        for (const auto& [nm, t] : f_.tensors) {
            if (t.shape.size() < 2) continue;
            if (nm.find("exps.weight") != std::string::npos) {
                if (t.type != ref::Q6_K && xkind(t.type) != 0) { ok = false; break; }
            } else if (xkind(t.type) != 0) {
                ok = false; break;
            }
        }
        raw_x16_only_ = ok;
    }
    {   // Gyro (native_experts.txt v5 + hadamard.txt): the rotation's signs and the rotated gate/up input
        const auto& hs = strata::kernels::cpu::hadamard_spec();
        had_on_ = hs.any();
        if (had_on_) {
            had_block_ = hs.block;
            if (had_block_ != 128) {
                err = "metal window: the pack's Hadamard block is " + std::to_string(had_block_) + "; the Metal rotation takes 128";
                return false;
            }
            XR_ = A(4 * MAXT * N);
            auto upload = [&](int w, mtl::Buffer& b) {
                if (const float* sg = strata::kernels::cpu::hadamard_signs(w)) {
                    b = A(4 * (size_t) w);
                    std::memcpy(b.ptr, sg, 4 * (size_t) w);
                }
            };
            upload(N, hsx_);
            upload(NFF, hsh_);
            std::fprintf(stderr, "strata metal: Hadamard-folded experts (block %d): the gate/up and down inputs are rotated on the GPU\n",
                         had_block_);
        }
    }
    // RoPE: cos/sin [pos][32] for the first 64 dims, NEOX pairs (i, i + 32), in double as build_rope_table
    const double base = f_.meta_num.count("qwen4exp.rope.freq_base") ? f_.meta_num["qwen4exp.rope.freq_base"] : 1e7;
    // Rope scaling (--rope-scaling linear|yarn, rope_scaling.hpp): the process config generate.cpp resolved before the
    // window exists.  None: the original loop, unchanged (bit-identical to the unscaled engine).  Linear/YaRN: the shared
    // table builder (setup_host.cpp, rope.cu's) fills cos/sin with the interpolated angles and YaRN's magnitude correction
    // (mscale) folded in, as the CUDA table path does.  Every qsa_prep dispatch (q, k, the indexer q and the pooled
    // indexer keys; decode, verify, prompt and the MTP draft layer) reads this one table, so mscale lands once per rotated
    // row.  The window's frequency base (the model file's) stays the base.
    const strata::kernels::RopeScaling& rsc = strata::kernels::rope_scaling();
    if (rsc.type == strata::kernels::RopeScalingType::None) {
        for (int p = 0; p < MAXC + 16; ++p)
            for (int i = 0; i < 32; ++i) {
                const double th = (double) p * std::pow(base, -2.0 * i / 64.0);
                cs_.as<float>()[(p * 32 + i) * 2] = (float) std::cos(th);
                cs_.as<float>()[(p * 32 + i) * 2 + 1] = (float) std::sin(th);
            }
    } else {
        strata::kernels::RopeScaling sc = rsc;
        if (sc.freq_base != base)
            std::fprintf(stderr, "strata metal: rope scaling: the resolved frequency base %g differs from the model "
                                 "file's %g; the window keeps the model file's\n", sc.freq_base, base);
        sc.freq_base = base;
        if (const char* why = strata::kernels::rope_scaling_invalid(sc)) {
            err = std::string("metal window: invalid rope scaling: ") + why;
            return false;
        }
        const int rows = MAXC + 16;
        std::vector<float> ct((size_t) rows * 32), st((size_t) rows * 32);
        strata::kernels::build_rope_table(64, sc, rows, ct.data(), st.data());
        float* cs = cs_.as<float>();
        for (size_t k = 0; k < (size_t) rows * 32; ++k) {
            cs[k * 2] = ct[k];
            cs[k * 2 + 1] = st[k];
        }
        double cd[2];
        sc.corr_dims(64, cd);
        std::fprintf(stderr, "strata metal: rope scaling %s in the window table: factor %g, freq_scale %g, base %g, "
                             "original context %g, ext_factor %g, mscale %.6f, correction pairs %g..%g, %d positions\n",
                     sc.type == strata::kernels::RopeScalingType::YaRN ? "yarn" : "linear", sc.factor, sc.freq_scale(),
                     sc.freq_base, sc.orig_ctx, sc.ext_factor, sc.mscale(), cd[0], cd[1], rows);
    }
    for (int t = 0; t < MAXT; ++t)
        for (int c = 0; c < G_BUD; ++c) qids_.as<int>()[t * G_BUD + c] = c;
    for (int l = 0; l < G_NL; ++l) {
        if (l % G_QI != G_QI - 1) {
            gst_.push_back(SV(gstBig_, GST_B, st_gst_));
            ghist_[0].push_back(SV(hbBig_, HIST_B, st_hist_, 2, 0));   // [set][parity]: the two parities side by side
            ghist_[1].push_back(SV(hbBig_, HIST_B, st_hist_, 2, 1));
        } else {
            kq_.push_back(SV(kqBig_, (size_t) MAXC * G_QKV * G_QD, st_kq_, 1, 0, true));
            vq_.push_back(SV(vqBig_, (size_t) MAXC * G_QKV * G_QD, st_kq_, 1, 0, true));
            ksc_.push_back(SV(kscBig_, 2 * (size_t) MAXC * G_QKV * 4, st_sc_, 1, 0, true));
            vsc_.push_back(SV(vscBig_, 2 * (size_t) MAXC * G_QKV * 4, st_sc_, 1, 0, true));
            tail_.push_back(SV(tailBig_, TAIL_B, st_tail_));
            dead_.push_back(SV(deadBig_, DEAD_B, st_dead_));
            pooled_.push_back(SV(pooledBig_, 2 * (size_t) MB * G_ID, st_pooled_, 1, 0, true));
        }
    }
    for (size_t k = (size_t) G_NGDN; k < NGS; ++k) {   // the looped core's extra passes: GDN slots, then QSA slots
        gst_.push_back(SV(gstBig_, GST_B, st_gst_));
        ghist_[0].push_back(SV(hbBig_, HIST_B, st_hist_, 2, 0));
        ghist_[1].push_back(SV(hbBig_, HIST_B, st_hist_, 2, 1));
    }
    for (int k = 0; k < loop_extra_qsa(); ++k) {
        kq_.push_back(SV(kqBig_, (size_t) MAXC * G_QKV * G_QD, st_kq_));
        vq_.push_back(SV(vqBig_, (size_t) MAXC * G_QKV * G_QD, st_kq_));
        ksc_.push_back(SV(kscBig_, 2 * (size_t) MAXC * G_QKV * 4, st_sc_));
        vsc_.push_back(SV(vscBig_, 2 * (size_t) MAXC * G_QKV * 4, st_sc_));
        tail_.push_back(SV(tailBig_, TAIL_B, st_tail_));
        dead_.push_back(SV(deadBig_, DEAD_B, st_dead_));
        pooled_.push_back(SV(pooledBig_, 2 * (size_t) MB * G_ID, st_pooled_));
    }
    bind_session(ss);
    // ---- the HC read in Q8_0 (the owner's default on Metal, as STRATA_HC_Q8 on gfx12): the BF16 down / up / inject
    // matrices quantized once at load (ggml's q8_0 rule, ref_quant), read by gr_down_q8 / gr_up_q8
    {
        const char* e = std::getenv("STRATA_HC_Q8");
        hc_q8_ = !(e && std::string(e) == "0");
    }
    {
        const double tq = now_ms();
        size_t tot = 0;
        std::vector<std::string> names;
        for (const auto& kv : f_.tensors) {
            const gguf::Tensor& x = kv.second;
            // BF16 (when the Q8_0 read is on) and any quantized non-Q8_0/non-F32 HC tensor (Gyro / Unsloth packs):
            // the decode window's hyper-connection kernels read BF16 or Q8_0 (with optional F32 inject rows)
            const bool conv = (x.type == ref::BF16 && hc_q8_) || (x.type != ref::BF16 && x.type != ref::Q8_0 && x.type != ref::F32);
            if (!conv || x.name.find("hc_") == std::string::npos || x.name.find("_norm") != std::string::npos) continue;
            uint64_t ne = 1;
            for (uint64_t d : x.shape) ne *= d;
            q8off_[x.name] = tot;
            names.push_back(x.name);
            tot += ne / 32 * 34;
        }
        Q8_ = cx_->alloc((tot + 4095) / 4096 * 4096 + 4096);   // + a page: a file with Q8_0 HC already has no copies
        std::vector<std::thread> th;
        const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
        for (unsigned k = 0; k < nth; ++k)
            th.emplace_back([&, k] {
                std::vector<float> tmp;
                std::vector<uint8_t> raw;
                for (size_t i = k; i < names.size(); i += nth) {
                    const gguf::Tensor& x = *f_.find(names[i]);
                    uint64_t ne = 1;
                    for (uint64_t d : x.shape) ne *= d;
                    tmp.resize(ne);
                    const uint8_t* src = (const uint8_t*) f_.map + x.offset;
                    if (stream_) {   // F_NOCACHE reads: the page cache is kept for the arena
                        raw.resize(x.bytes);
                        if (!st_->read(raw.data(), x.bytes, x.offset)) { std::fprintf(stderr, "strata metal: read failed\n"); std::exit(6); }
                        src = raw.data();
                    }
                    ref::dequant(x.type, src, tmp.data(), ne);
                    // a Q6_K / IQ4_NL matrix (Gyro) goes through BF16 first: the form the pack gives the CUDA engine
                    // (tools/iq_pack.py --compat-bf16), so the Q8_0 copy below is made from the same numbers
                    if (x.type != ref::BF16)
                        for (uint64_t i = 0; i < ne; ++i) tmp[i] = ref::bf16_to_f32(ref::f32_to_bf16(tmp[i]));
                    ref::quantize_q8_0(tmp.data(), ne, Q8_.as<uint8_t>() + q8off_[names[i]]);
                }
            });
        for (auto& x : th) x.join();
        std::fprintf(stderr, "strata metal: HC read in Q8_0 (STRATA_HC_Q8=0: BF16): %zu matrices, %.0f MB, made in %.0f ms\n",
                     names.size(), tot / 1e6, now_ms() - tq);
    }
    if (stream_) {
        std::vector<std::string> skip;   // the BF16 originals of the Q8_0 HC copies are not read again (a native pack's prompt chain reads them)
        if (hc_q8_ && !sx_on_)
            for (const auto& kv : q8off_) skip.push_back(kv.first);
#if defined(STRATA_Q4_LITE)
        const bool stream_embd = !(std::getenv("STRATA_METAL_STREAM_EMBD") && std::atoi(std::getenv("STRATA_METAL_STREAM_EMBD")) == 0);
        if (stream_embd) {
            if (const gguf::Tensor* te = f_.find("token_embd.weight")) {
                te_stream_ = true;
                te_off_ = te->offset;
                te_type_ = te->type;
                te_rb_ = ref::row_bytes(te->type, N);
                skip.push_back("token_embd.weight");
                std::fprintf(stderr, "strata metal stream: streaming token_embd.weight on demand (saved %.1f MB from dense W_; STRATA_METAL_STREAM_EMBD=0 disables)\n",
                             (double) te->bytes / 1e6);
            }
        }
#endif
        if (!st_->load_dense(f_, *cx_, skip, W_, err)) return false;
        const char* e = std::getenv("STRATA_METAL_PREFETCH");
        st_pred_ = !(e && std::atoi(e) <= 0);
        if (st_pred_) predL_ = A(4 * (size_t) G_NL * MAXT * 512);
        if (st_pred_ && st_->ahead2() > 0) predL2_ = A(4 * (size_t) G_NL * MAXT * 512);
        if (nexp_ < NEXP) {   // the predictor reads 512 logits a token: the columns past the trunk's experts must never win
            for (mtl::Buffer* pb : {&predL_, &predL2_})
                if (pb->ptr)
                    for (size_t r = 0; r < (size_t) G_NL * MAXT; ++r)
                        for (int c = nexp_; c < NEXP; ++c) pb->as<float>()[r * 512 + c] = -INFINITY;
        }
    }
    ple_on_ = ss.ple.ready() && f_.find("blk.1.ple_key.weight") != nullptr;
    // ple_conv_add reads F16.  F32 (Unsloth's UD-IQ3_XXS and up, Q8_0) and BF16 (Unsloth's UD-IQ1_S / IQ1_M / Q2_0 /
    // IQ2_XS / Q2_K_XL and their BF16 file) are narrowed here, as tools/iq_pack.py does for the host's pack; a BF16 tensor
    // read as F16 gave garbage from the first token on Metal only (the CUDA / HIP / SYCL engines read the pack's copy).
    // The rule is ple_conv_kw.h (tested without a GPU: metal/tests/ple_conv_kw_test.cpp).
    if (ple_on_) {
        const gguf::Tensor& k = T("blk.1.ple_conv1d.weight");
        const PleConvKw kp = ple_conv_kw_plan(k.type);
        if (kp == PleConvKw::unsupported) {
            err = "metal window: blk.1.ple_conv1d.weight is type " + std::to_string(k.type) +
                  ": the Metal PLE conv reads F16 (F32 and BF16 are converted at load)";
            return false;
        }
        if (kp != PleConvKw::file_f16) {
            const size_t ne = ple_conv_kw_elems(k.type, k.bytes);
            plekw_ = cx_->alloc((ne * 2 + 4095) / 4096 * 4096);
            ple_conv_kw_narrow(k.type, (const uint8_t*) W_.ptr + k.offset, ne, plekw_.as<uint16_t>());
            plekw_own_ = true;
        }
    }
    ple_hist_.assign((size_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM, 0.0f);
    last_norm_.assign((size_t) MAXT * strata::kernels::NG_HC_DIM, 0.0f);
    vhead_init();
    fq8_init();
    std::fprintf(stderr, "strata metal: decode window on %s: %s %s (%.1f GB), %d cells, PLE %s%s, ready in %.0f ms\n",
                 cx_->device_name().c_str(), shard1.c_str(), stream_ ? "streamed from the SSD (experts)" : "wrapped",
                 f_.file_bytes / 1e9, MAXC, ple_on_ ? "on" : "OFF", metal_f16() ? ", f16 decode" : "", now_ms() - t0);
    return true;
}

void Window::vhead_init() {
    if (!kqp_metal_on_ || stream_) return;
    const char* ev = std::getenv("STRATA_METAL_VHEAD");
    if (ev && std::string(ev) == "0") return;
    const bool force_on = ev && std::string(ev) == "1";
    const gguf::Tensor& ot = T("output.weight");
    const int ty = ot.type;
    if (ty != ref::Q6_K && ty != ref::Q8_0 && ty != ref::Q4_K && ty != ref::Q5_K) return;
    if (n_vocab_ < 32768 || (N % 256) != 0) return;

    const double t0 = now_ms();
    const uint64_t nrow = (uint64_t) n_vocab_;
    const uint64_t nb = (uint64_t) (N / 32);
    const uint64_t nrt = (nrow + 7u) / 8u;
    constexpr int kRhoGroups = 8;
    const uint64_t bpg = nb / (uint64_t) kRhoGroups;
    const size_t rb = ref::row_bytes(ty, N);
    const uint32_t s1_tgs = (uint32_t) ((nrt + 7u) / 8u);
    const uint64_t need_bytes =
        (nrt * nb * 32u * 8u + 4096u) + (nrt * nb * 8u * 2u + 4096u) +
        (nrow * (uint64_t) kRhoGroups * 2u + 4096u) + (nrow * 2u + 4096u) +
        ((uint64_t) MAXT * (uint64_t) N * 2u + 4096u) +
        ((uint64_t) MAXT * (uint64_t) nrt * 4u + 4096u) +
        3u * ((uint64_t) MAXT * (uint64_t) s1_tgs * 4u + 4096u) + 32768u;
    const uint64_t rws = metal_working_set_bytes(*cx_);
    if (!force_on && !aux_copy_fits(cx_->allocated(), need_bytes, rws)) {
        std::fprintf(stderr, "strata metal: skipping bit-plane LM head (+%.1f MiB would reach %.1f / %.1f GB GPU working set)\n",
                     need_bytes / 1048576.0, (cx_->allocated() + need_bytes) / 1e9, rws / 1e9);
        return;
    }

    vh_hi_    = cx_->alloc((size_t) (nrt * nb * 32u * 8u) + 4096u);   // uint2 fragment order (8 int8/lane)
    vh_d_     = cx_->alloc((size_t) (nrt * nb * 8u * 2u) + 4096u);
    vh_rho_   = cx_->alloc((size_t) (nrow * (uint64_t) kRhoGroups * 2u) + 4096u);
    vh_wnorm_ = cx_->alloc((size_t) (nrow * 2u) + 4096u);
    if (!vh_hi_.handle || !vh_d_.handle || !vh_rho_.handle || !vh_wnorm_.handle) return;

    vhead_ntiles_ = (uint32_t) nrt;
    vhead_s1_tgs_ = (vhead_ntiles_ + 7u) / 8u;  // RT=2, SG=4 -> 8 tiles/TG
    vh_xh_    = cx_->alloc((size_t) MAXT * (size_t) N * 2u + 4096u);
    vh_xns_   = cx_->alloc((size_t) MAXT * (size_t) kRhoGroups * 4u + 256u);
    vh_xhe_   = cx_->alloc((size_t) MAXT * 4u + 256u);
    vh_xbad_  = cx_->alloc((size_t) MAXT * 4u + 256u);
    vh_thi_   = cx_->alloc((size_t) MAXT * (size_t) vhead_ntiles_ * 4u + 4096u);
    vh_mlo_   = cx_->alloc((size_t) MAXT * (size_t) vhead_s1_tgs_ * 4u + 4096u);
    vh_sval_  = cx_->alloc((size_t) MAXT * (size_t) vhead_s1_tgs_ * 4u + 4096u);
    vh_srow_  = cx_->alloc((size_t) MAXT * (size_t) vhead_s1_tgs_ * 4u + 4096u);
    vh_flo_   = cx_->alloc((size_t) MAXT * 4u + 256u);
    vh_seval_ = cx_->alloc((size_t) MAXT * 4u + 256u);
    vh_serow_ = cx_->alloc((size_t) MAXT * 4u + 256u);
    vh_s2v_   = cx_->alloc((size_t) MAXT * 64u * 4u + 256u);
    vh_s2r_   = cx_->alloc((size_t) MAXT * 64u * 4u + 256u);

    auto f32_to_f16_up = [](float v) -> uint16_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 65504.0f) return 0x7C00u;
        uint16_t h = ref::f32_to_f16(v);
        if (ref::f16_to_f32(h) < v && h < 0x7BFFu) ++h;
        return h;
    };

    uint32_t* hi_p = vh_hi_.as<uint32_t>();
    uint16_t* d_p  = vh_d_.as<uint16_t>();
    uint16_t* rh_p = vh_rho_.as<uint16_t>();
    uint16_t* wn_p = vh_wnorm_.as<uint16_t>();
    const uint8_t* w_base = (const uint8_t*) W_.ptr + ot.offset;

    const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned k = 0; k < nth; ++k) {
        th.emplace_back([&, k] {
            std::vector<float> tile_w(8u * (size_t) N, 0.0f);
            int8_t q8_codes[8][32];
            for (uint64_t rt = k; rt < nrt; rt += nth) {
                const uint64_t r0 = rt * 8u;
                for (uint64_t fmr = 0; fmr < 8u; ++fmr) {
                    const uint64_t r = r0 + fmr;
                    if (r < nrow) ref::dequant(ty, w_base + r * rb, tile_w.data() + fmr * (size_t) N, N);
                    else std::memset(tile_w.data() + fmr * (size_t) N, 0, (size_t) N * 4u);
                }
                double err_sq[8][kRhoGroups] = {};
                double w_sq[8] = {};
                for (uint64_t b = 0; b < nb; ++b) {
                    const uint64_t grp = b / bpg;
                    for (uint64_t fmr = 0; fmr < 8u; ++fmr) {
                        const uint64_t r = r0 + fmr;
                        if (r >= nrow) {
                            d_p[(rt * nb + b) * 8u + fmr] = 0u;
                            std::memset(q8_codes[fmr], 0, 32);
                            continue;
                        }
                        if (ty == ref::Q8_0) {
                            const uint8_t* blk = w_base + r * rb + b * 34u;
                            uint16_t dh = 0;
                            std::memcpy(&dh, blk, 2);
                            const float dq = ref::f16_to_f32(dh);
                            d_p[(rt * nb + b) * 8u + fmr] = dh;
                            std::memcpy(q8_codes[fmr], blk + 2, 32);
                            double wsq = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const double wa = (double) dq * (double) q8_codes[fmr][j];
                                wsq += wa * wa;
                            }
                            w_sq[fmr] += wsq;
                            continue;
                        }
                        const float* wb = tile_w.data() + fmr * (size_t) N + b * 32u;
                        float amax = 0.0f;
                        for (int j = 0; j < 32; ++j) {
                            const float a = std::fabs(wb[j]);
                            if (a > amax) amax = a;
                        }
                        const float d32 = amax / 127.0f;
                        const uint16_t dh = ref::f32_to_f16(d32);
                        const float dq = ref::f16_to_f32(dh);
                        d_p[(rt * nb + b) * 8u + fmr] = dh;
                        const float inv = dq > 0.0f ? (1.0f / dq) : 0.0f;
                        double esq = 0.0, wsq = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            const int q = dq > 0.0f ? std::max(-127, std::min(127, (int) std::lrintf(wb[j] * inv))) : 0;
                            q8_codes[fmr][j] = (int8_t) q;
                            const double wa = (double) dq * (double) q;
                            const double diff = (double) wb[j] - wa;
                            esq += diff * diff;
                            wsq += wa * wa;
                        }
                        err_sq[fmr][grp] += esq;
                        w_sq[fmr] += wsq;
                    }
                    uint32_t* dst = hi_p + (rt * nb + b) * 64u;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int qid = lane >> 2, fm = (qid & 4) + ((lane >> 1) & 3), fn = (qid & 2) * 2 + (lane & 1) * 2;
                        const uint32_t b0 = (uint8_t) q8_codes[fm][0  + fn], b1 = (uint8_t) q8_codes[fm][1  + fn];
                        const uint32_t b2 = (uint8_t) q8_codes[fm][8  + fn], b3 = (uint8_t) q8_codes[fm][9  + fn];
                        const uint32_t b4 = (uint8_t) q8_codes[fm][16 + fn], b5 = (uint8_t) q8_codes[fm][17 + fn];
                        const uint32_t b6 = (uint8_t) q8_codes[fm][24 + fn], b7 = (uint8_t) q8_codes[fm][25 + fn];
                        dst[2 * lane + 0] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                        dst[2 * lane + 1] = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
                    }
                }
                for (uint64_t fmr = 0; fmr < 8u; ++fmr) {
                    const uint64_t r = r0 + fmr;
                    if (r >= nrow) continue;
                    for (int g = 0; g < kRhoGroups; ++g)
                        rh_p[r * (uint64_t) kRhoGroups + (uint64_t) g] = f32_to_f16_up((float) std::sqrt(err_sq[fmr][g]) * 1.015f);
                    wn_p[r] = f32_to_f16_up((float) std::sqrt(w_sq[fmr]) * 1.015f);
                }
            }
        });
    }
    for (auto& x : th) x.join();
    vhead_ty_ = ty;
    vhead_on_ = true;
    std::fprintf(stderr, "strata metal: bit-plane LM head (type %d, %lldx%d -> %.1f MiB Q8 screen) ready in %.0f ms\n",
                 ty, (long long) n_vocab_, N, (vh_hi_.bytes + vh_d_.bytes + vh_rho_.bytes + vh_wnorm_.bytes) / 1048576.0, now_ms() - t0);
}

void Window::fq8_init(bool for_batch) {
    (void) for_batch;
    if (!kqp_metal_on_ || stream_ || f16_enc_ || !fq8_.empty()) return;
    const char* ef = std::getenv("STRATA_METAL_FQ8");
    if (ef && std::string(ef) == "0") return;
    if (const char* e = std::getenv("STRATA_METAL_MMA_DENSE"); e && std::string(e) == "0") return;
    const bool force_on = ef && std::string(ef) == "1";
#if defined(STRATA_Q4_LITE)
    // F16: on single-chat M1-M4 with FP16 decode active, decode windows use f16_enc_=true and never read FQ8_,
    // wasting ~1.9 GB of unified memory. Defer FQ8 initialization until --batch activates multi-chat slots.
    if (!force_on && !for_batch && !m5_layout() && metal_f16()) {
        std::fprintf(stderr, "strata metal: deferring FQ8 dense repack (~1.9 GB saved in single-chat M1-M4 FP16 mode; "
                             "STRATA_METAL_FQ8=1 forces eager init)\n");
        return;
    }
#endif

    const double t0 = now_ms();
    auto up256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };

    struct Job {
        std::string key;
        const mtl::Buffer* b0 = nullptr; size_t o0 = 0;
        const mtl::Buffer* b1 = nullptr; size_t o1 = 0;
        uint32_t n_in = 0, n_out = 0, row_bytes = 0, n_split = 0;
        size_t q_off = 0, s_off = 0;
    };
    std::vector<Job> jobs;
    size_t tot = 0;

    // 1. Dense + shared Q8_0 matrices
    for (const auto& [name, t] : f_.tensors) {
        if (t.type != ref::Q8_0 || t.shape.size() < 2) continue;
        if (name == "output.weight" || name == "token_embd.weight") continue;
        if (name.find("mtp.") != std::string::npos || name.find("_exps.") != std::string::npos || name.find("hc_") != std::string::npos) continue;
        const uint32_t n_in = (uint32_t) t.shape[0], n_out = (uint32_t) t.shape[1];
        if (n_out < 32u || (n_in % 32u) != 0u) continue;
        const size_t nrt = (n_out + 7u) / 8u, nb = n_in / 32u;
        Job j;
        j.key = name; j.b0 = &W_; j.o0 = (size_t) t.offset;
        j.n_in = n_in; j.n_out = n_out; j.row_bytes = (uint32_t) ref::row_bytes(ref::Q8_0, n_in);
        j.q_off = tot; tot += up256(nrt * nb * 32u * 8u);
        j.s_off = tot; tot += up256(nrt * nb * 8u * 2u);
        jobs.push_back(std::move(j));
    }

    // 2. HC Q8_0 matrices (hc_*_up individually, hc_*_down + hc_*_inject fused into one contiguous FQ8 matrix)
    auto hc_src = [&](const gguf::Tensor& t) -> std::pair<const mtl::Buffer*, size_t> {
        auto it = q8off_.find(t.name);
        return it != q8off_.end() ? std::make_pair(&Q8_, it->second) : std::make_pair(&W_, (size_t) t.offset);
    };
    auto hc_is_q8 = [&](const gguf::Tensor& t) { return q8off_.count(t.name) || t.type == ref::Q8_0; };
    for (const auto& [name, t] : f_.tensors) {
        if (name.find("hc_") == std::string::npos || name.find("_norm") != std::string::npos) continue;
        if (!hc_is_q8(t) || t.shape.size() < 2) continue;
        if (name.size() >= 10 && name.compare(name.size() - 10, 10, "_up.weight") == 0) {
            const uint32_t n_in = (uint32_t) t.shape[0], n_out = (uint32_t) t.shape[1];
            if ((n_in % 32u) != 0u || (n_out % 8u) != 0u) continue;
            const auto [b0, o0] = hc_src(t);
            const size_t nrt = (n_out + 7u) / 8u, nb = n_in / 32u;
            Job j;
            j.key = name; j.b0 = b0; j.o0 = o0;
            j.n_in = n_in; j.n_out = n_out; j.row_bytes = (uint32_t) ref::row_bytes(ref::Q8_0, n_in);
            j.q_off = tot; tot += up256(nrt * nb * 32u * 8u);
            j.s_off = tot; tot += up256(nrt * nb * 8u * 2u);
            jobs.push_back(std::move(j));
        } else if (name.size() >= 12 && name.compare(name.size() - 12, 12, "_down.weight") == 0) {
            const std::string pre = name.substr(0, name.size() - 12);
            const gguf::Tensor* tin = f_.find(pre + "_inject.weight");
            if (tin && hc_is_q8(*tin)) {
                const uint32_t n_in = (uint32_t) t.shape[0], n_split = (uint32_t) t.shape[1];
                const uint32_t n_out = n_split + (uint32_t) tin->shape[1];
                if ((n_in % 32u) == 0u) {
                    const auto [b0, o0] = hc_src(t);
                    const auto [b1, o1] = hc_src(*tin);
                    const size_t nrt = (n_out + 7u) / 8u, nb = n_in / 32u;
                    Job j;
                    j.key = name + "+" + tin->name; j.b0 = b0; j.o0 = o0; j.b1 = b1; j.o1 = o1;
                    j.n_in = n_in; j.n_out = n_out; j.row_bytes = (uint32_t) ref::row_bytes(ref::Q8_0, n_in);
                    j.n_split = n_split;
                    j.q_off = tot; tot += up256(nrt * nb * 32u * 8u);
                    j.s_off = tot; tot += up256(nrt * nb * 8u * 2u);
                    jobs.push_back(std::move(j));
                }
            }
        }
    }
    if (jobs.empty() || tot == 0) return;
    const uint64_t rws = metal_working_set_bytes(*cx_);
    if (!force_on && !aux_copy_fits(cx_->allocated(), (uint64_t) tot + 4096u, rws)) {
        std::fprintf(stderr, "strata metal: skipping fragment-order Q8_0 (+%.1f MiB would reach %.1f / %.1f GB GPU working set)\n",
                     (tot + 4096u) / 1048576.0, (cx_->allocated() + tot + 4096u) / 1e9, rws / 1e9);
        return;
    }

    FQ8_ = cx_->alloc(tot + 4096u);
    if (!FQ8_.handle) return;

    struct RepackQ8Args { uint32_t n_in, n_out, row_bytes, n_split; };
    std::vector<mtl::Dispatch> ds;
    ds.reserve(jobs.size());
    nb_ = false;
    for (const auto& j : jobs) {
        RepackQ8Args a{j.n_in, j.n_out, j.row_bytes, j.n_split};
        mtl::Dispatch d;
        if (j.b1) {
            d.p = P(lib_, "repack_q8_frag2", {}, "repack_q8_frag2");
            d.args = {mtl::Arg::B(*j.b0, j.o0), mtl::Arg::B(*j.b1, j.o1),
                      mtl::Arg::B(FQ8_, j.q_off), mtl::Arg::B(FQ8_, j.s_off), mtl::Arg::V(a)};
        } else {
            d.p = P(lib_, "repack_q8_frag", {}, "repack_q8_frag");
            d.args = {mtl::Arg::B(*j.b0, j.o0),
                      mtl::Arg::B(FQ8_, j.q_off), mtl::Arg::B(FQ8_, j.s_off), mtl::Arg::V(a)};
        }
        d.grid[0] = (j.n_out + 7u) / 8u;
        d.grid[1] = j.n_in / 32u;
        d.tg[0] = 32u;
        push(ds, d);
        nb_ = true;   // all repacks write disjoint offsets in FQ8_: run concurrently in one command buffer!
        fq8_[j.key] = Fq8Entry{j.q_off, j.s_off};
    }
    nb_ = false;
    cx_->run_graph(ds);
    std::fprintf(stderr, "strata metal: fragment-order Q8_0 (%zu matrices, %.1f MiB) GPU-repacked in %.1f ms\n",
                 jobs.size(), tot / 1048576.0, now_ms() - t0);
}

void Window::vhead_encode(std::vector<mtl::Dispatch>& ds, int ntok) {
    struct VheadArgs { uint32_t n_in, n_out, n_tok, n_tiles, row_bytes, s1_tgs; } a{
        (uint32_t) N, (uint32_t) n_vocab_, (uint32_t) ntok, vhead_ntiles_,
        (uint32_t) ref::row_bytes(vhead_ty_, N), vhead_s1_tgs_};
    const gguf::Tensor& ot = T("output.weight");
    const std::string tstr = std::to_string(vhead_ty_);

    mtl::Dispatch d0;
    d0.p = P(lib_, "vhead_prep", {}, "vhead_prep");
    d0.args = {mtl::Arg::B(XA_.b), mtl::Arg::B(vh_xh_), mtl::Arg::B(vh_xns_), mtl::Arg::B(vh_xhe_), mtl::Arg::B(vh_xbad_), mtl::Arg::V(a)};
    d0.grid[0] = (uint32_t) ntok; d0.tg[0] = 256;
    push(ds, d0);

    mtl::Dispatch d1;
    d1.p = P(lib_, "vhead_stage1_q8_2_4", {}, "vhead_stage1_q8_2_4");
    d1.args = {mtl::Arg::B(vh_hi_), mtl::Arg::B(vh_d_), mtl::Arg::B(vh_rho_), mtl::Arg::B(vh_wnorm_),
               mtl::Arg::B(vh_xh_), mtl::Arg::B(vh_xns_), mtl::Arg::B(vh_xhe_), mtl::Arg::B(vh_thi_),
               mtl::Arg::B(vh_mlo_), mtl::Arg::B(vh_sval_), mtl::Arg::B(vh_srow_), mtl::Arg::V(a)};
    d1.grid[0] = vhead_s1_tgs_; d1.grid[1] = (uint32_t) ((ntok + 15) / 16); d1.tg[0] = 128;
    push(ds, d1);

    mtl::Dispatch d2;
    const std::string fn_seed = "vhead_seed_" + tstr;
    d2.p = P(lib_, fn_seed, {}, fn_seed);
    d2.args = {mtl::Arg::B(W_, ot.offset), mtl::Arg::B(XA_.b, XA_.plane_bytes() * xkind(vhead_ty_)),
               mtl::Arg::B(XA_.b, XA_.plane_bytes() * 4), mtl::Arg::B(vh_mlo_), mtl::Arg::B(vh_sval_), mtl::Arg::B(vh_srow_),
               mtl::Arg::B(vh_flo_), mtl::Arg::B(vh_seval_), mtl::Arg::B(vh_serow_), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) ntok; d2.tg[0] = 256;
    push(ds, d2);

    mtl::Dispatch d3;
    const std::string fn_s2 = "vhead_stage2_" + tstr;
    d3.p = P(lib_, fn_s2, {}, fn_s2);
    d3.args = {mtl::Arg::B(W_, ot.offset), mtl::Arg::B(XA_.b, XA_.plane_bytes() * xkind(vhead_ty_)),
               mtl::Arg::B(XA_.b, XA_.plane_bytes() * 4), mtl::Arg::B(vh_flo_), mtl::Arg::B(vh_thi_),
               mtl::Arg::B(vh_s2v_), mtl::Arg::B(vh_s2r_), mtl::Arg::V(a)};
    d3.grid[0] = 64u; d3.grid[1] = (uint32_t) ntok; d3.tg[0] = 128;
    push(ds, d3);

    mtl::Dispatch d4;
    d4.p = P(lib_, "vhead_finish", {}, "vhead_finish");
    d4.args = {mtl::Arg::B(vh_s2v_), mtl::Arg::B(vh_s2r_), mtl::Arg::B(vh_seval_), mtl::Arg::B(vh_serow_),
               mtl::Arg::B(vh_xbad_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
    d4.grid[0] = (uint32_t) ntok; d4.tg[0] = 64;
    push(ds, d4);
}

void Window::materialize_lm(int ntok) const {
    if ((lm_valid_ && lm_rows_ >= ntok) || ntok < 1 || ntok > MAXT) return;
    Window* self = const_cast<Window*>(this);
    std::vector<mtl::Dispatch> ds;
    self->nb_ = false;
    self->gemv(ds, T("output.weight"), XA_, lm_, (size_t) n_vocab_, ntok);
    self->cx_->run_graph(ds);
    lm_valid_ = true;
    lm_rows_ = ntok;
    head_rows_ = ntok;
}

// One pool of the elastic K/V, page-rounded so the next one starts on a page; it reports the size asked for, as an
// alloc() buffer does (bind_qsa counts the indexer's pooled rows from it).  No memset: an untouched page stays
// demand-zero, so a cell no context reaches costs nothing.
mtl::Buffer Window::kv_pool(size_t bytes) {
    const size_t al = (bytes + 16383) / 16384 * 16384;
    if (kvoff_ + al > kvmap_bytes_) {
        std::fprintf(stderr, "strata metal: the elastic K/V mapping is short (%zu + %zu > %zu)\n", kvoff_, al, kvmap_bytes_);
        std::exit(6);
    }
    mtl::Buffer b = cx_->wrap_map((uint8_t*) kvmap_ + kvoff_, al);
    b.bytes = bytes;
    kvoff_ += al;
    return b;
}

void Window::gemv(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const Act& x, const mtl::Buffer& y,
                  size_t y_stride, int ntok, size_t y_off, const mtl::Buffer* wb, bool mtp) {
    const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
    const int ty = t.type;
    int L = 16, Rr = 1, S = 4, K = 1;
    if (n_in >= 6144) { L = 32; Rr = 1; S = 8; K = 2; }
    else if (n_in == 640) { L = 8; Rr = 1; S = 4; K = 1; }
    else if (n_out == 1 && n_in >= 1024 && !f16_enc_) { L = 32; Rr = 1; S = 4; K = 4; }
    else if (n_out == 1 && n_in >= 1024 && ty == ref::F32) { L = 32; Rr = 1; S = 4; K = 4; }
    else if (n_out <= 64 && n_in >= 2048 && ty == ref::Q8_0) { L = 16; Rr = 1; S = 8; K = 4; }
    else if (n_out <= 640 || ty == ref::Q2_0 || ty == ref::BF16) { L = 32; Rr = 1; S = 4; K = 1; }
    static const bool gyro_tiles = !(std::getenv("STRATA_METAL_GYRO_TILES") && std::string(std::getenv("STRATA_METAL_GYRO_TILES")) == "0");   // off: the A/B arm
    if (gyro_dense_ && gyro_tiles && ntok >= 2) {
        // Gyro's dense weights are Q5_K / Q6_K / Q8_0 (3.6 GB a token).  gemv_parity --one on the M4, 2 tokens: Q5_K 2560->10240
        // 261 us with 16,1,4,1 against 210 with 2,1,4,1 (-20%), 2560->6144 158 -> 129, 6144->2560 162 -> 139, 2560->12288
        // 313 -> 247, and the shared down Q8_0 640->2560 36 -> 19 us with 4,2,4,1.  (The tile changes the order of the lane sums.)
        if (ty == ref::Q5_K && n_in == 2560 && n_out >= 6144) { L = 2; Rr = 1; S = 4; K = 1; }
        else if (ty == ref::Q5_K && n_in == 6144) { L = 2; Rr = 1; S = 4; K = 1; }
        else if (ty == ref::Q8_0 && n_in == 640) { L = 4; Rr = 2; S = 4; K = 1; }
    }
    {
        // windows of several tokens: NR rows a lane share each x load (the window's cost is its x traffic).  The sums
        // run in the same order for any NR, so the answers do not change.  STRATA_METAL_GEMV_NR (1, 2): the tile.
        static const int nr_env = [] { const char* e = std::getenv("STRATA_METAL_GEMV_NR"); return e ? std::atoi(e) : 1; }();
        if (ntok > 1 && nr_env == 2 && n_out >= 2048) {
            if (S == 8 && K == 2) { S = 4; K = 2; }
            if (S == 8 && K == 1) S = 4;
            if (K == 1 || (L == 32 && K == 2)) Rr = 2;
        }
    }
    static const bool mma_dense = !(std::getenv("STRATA_METAL_MMA_DENSE") && std::string(std::getenv("STRATA_METAL_MMA_DENSE")) == "0");
    auto fq_it = (!wb && !mtp && !f16_enc_ && ty == ref::Q8_0) ? fq8_.find(t.name) : fq8_.end();
    const bool use_fq8 = kqp_metal_on_ && mma_dense && fq_it != fq8_.end();
    // Keep non-FQ8 matrices (e.g. BF16 ple_key/ple_value/router) on a single exact reduction path across all T=1..64
    // so Plain (T=2), MTP (T=4), DFlash2 (T=8..16), and C1..C64 are 100% bit-exact!
    const bool use_mma_q8 = false;
    const bool use_mma_bf16 = false;
    const bool wide_gemv = kqp_metal_on_ && ntok > 8;
    const bool sg_ok_ty = (ty == ref::Q8_0 || ty == ref::Q6_K || ty == ref::Q4_K || ty == ref::Q3_K ||
                           ty == ref::Q2_K || ty == ref::IQ4_XS || ty == ref::Q5_K ||
                           ((ty == ref::F32 || ty == ref::BF16) && L == 32 && K == 1));
    const bool use_1row = kqp_metal_on_ && !use_fq8 && !use_mma_q8 && !use_mma_bf16 && ntok > 8 && n_out <= 64 && L == 32 && (K == 1 || K == 4) && Rr == 1 &&
                          (ty == ref::F32 || ty == ref::BF16 || ty == ref::Q8_0);
    const bool use_sg_sm = kqp_metal_on_ && !use_fq8 && !use_mma_q8 && !use_mma_bf16 && !use_1row && ntok > 8 && n_out < 1024 && L == 32 && K == 1 && Rr == 1 &&
                           (ty == ref::F32 || ty == ref::BF16 || ty == ref::Q8_0);
    const bool use_sg = kqp_metal_on_ && !use_fq8 && !use_mma_q8 && !use_mma_bf16 && !use_1row && !use_sg_sm && ntok > 8 && Rr == 1 && sg_ok_ty &&
                        ((K == 1 && (L == 16 || L == 32 || L == 8)) || (K == 2 && L == 32));
    const int k16 = (!use_fq8 && !use_mma_q8 && !use_mma_bf16 && !wide_gemv && !use_sg && !use_sg_sm && !use_1row && (f16_enc_ || (mtp && mtp_f16())) && x.n == n_in) ? x16_kind(ty) : -1;
    const bool f16 = k16 >= 0 && gemv16_tile(L, Rr, S, K);
    GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ntok, (uint32_t) ref::row_bytes(t.type, n_in), (uint32_t) n_in,
               (uint32_t) y_stride};
    mtl::Dispatch d;
    if (use_fq8) {
        const int mrt = (n_out >= 8192) ? 2 : 1;
        const int mks = (n_out <= 2048 && n_in >= 1024) ? 4 : ((n_out <= 6144 && n_in >= 1024) ? 2 : 1);
        const int msg = 4;
        const int mrs = msg / mks;
        const std::string fn = "gemv_fq8_" + std::to_string(mrt) + "_" + std::to_string(msg) + "_" + std::to_string(mks);
        d.p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
        d.args = {mtl::Arg::B(FQ8_, fq_it->second.q_off), mtl::Arg::B(FQ8_, fq_it->second.s_off),
                  mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        const int rpt = mrs * mrt * 8;
        d.grid[0] = (uint32_t) ((n_out + rpt - 1) / rpt);
        d.grid[1] = (uint32_t) ((ntok + 15) / 16);
        d.tg[0] = (uint32_t) (msg * 32);
        push(ds, d);
        return;
    }
    d.args = {mtl::Arg::B(wb ? *wb : W_, t.offset),
              f16 ? mtl::Arg::B(x.b, x.x16_bytes() + (size_t) k16 * 2 * MAXT * n_in) : mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
              mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
    if (use_mma_q8 || use_mma_bf16) {
        const int mrt = (n_out > 2048) ? 2 : 1;
        const int mks = (n_out <= 1024 && n_in >= 1024) ? 4 : 1;
        const int msg = 4;
        const int mrs = msg / mks;
        const std::string fn = std::string(use_mma_q8 ? "gemv_mma_q8_" : "gemv_mma_bf16_") +
                               std::to_string(mrt) + "_" + std::to_string(msg) + "_" + std::to_string(mks);
        d.p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
        const int rpt = mrs * mrt * 8;
        d.grid[0] = (uint32_t) ((n_out + rpt - 1) / rpt);
        d.grid[1] = (uint32_t) ((ntok + 15) / 16);
        d.tg[0] = (uint32_t) (msg * 32);
    } else if (use_1row) {
        const std::string fn = "gemv_1row_" + std::to_string(ty);
        d.p = P(lib_, fn, {}, fn);
        d.grid[0] = (uint32_t) ntok;
        d.grid[1] = (uint32_t) n_out;
        d.tg[0] = 32;
    } else if (use_sg_sm) {
        const std::string fn = "gemvsg_sm_" + std::to_string(ty);
        d.p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
        d.grid[0] = (uint32_t) ((n_out + 7) / 8);
        d.grid[1] = (uint32_t) ((ntok + 15) / 16);
        d.tg[0] = 128;
    } else if (use_sg) {
        const int th2 = ntok > 32 ? 2 : 1;
        const std::string fn = "gemvsg_" + std::to_string(ty) + "_" + std::to_string(L) + "_" +
                               std::to_string(K) + "_" + std::to_string(th2);
        d.p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
        d.grid[0] = (uint32_t) ((n_out + 31) / 32);
        d.tg[0] = (uint32_t) (128 * th2);
    } else {
        const std::string fn = std::string(wide_gemv ? "gemvw_" : (f16 ? "gemv16_" : "gemv_")) + std::to_string(ty) + "_" + std::to_string(L) + "_" +
                               std::to_string(Rr) + "_" + std::to_string(S) + "_" + std::to_string(K);
        d.p = P(lib_, fn, mtl::Constants().i(0, ntok), fn + "#" + std::to_string(ntok));
        const int rpt = (S / K) * (32 / L) * Rr;
        d.grid[0] = (n_out + rpt - 1) / rpt;
        d.tg[0] = S * 32;
    }
    push(ds, d);
}

void Window::xprep(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, const Act& out, int n) {
    mtl::Dispatch d;
    d.p = P(lib_, "xprep", x16c(), x16k("xprep"));
    const uint32_t nn = n, nt = MAXT;
    d.args = {mtl::Arg::B(x), mtl::Arg::B(out.b), mtl::Arg::V(nn), mtl::Arg::V(nt)};
    d.tg[0] = 256;
    d.grid[0] = (n / 16 * MAXT + 255) / 256;
    push(ds, d);
}

// the prepared activation of a dense GEMM group in the rotated domain (rot_): its raw plane FWHT-128 rotated in place, the other planes re-derived
void Window::act_rot(std::vector<mtl::Dispatch>& ds, const Act& a, int n, int ntok) {
    if (!rot_) return;
    mtl::Dispatch d;
    d.p = P(lsx_, "q4m_act_rot", {}, "q4m_act_rot");
    const uint32_t nn = n, nt = MAXT;
    d.args = {mtl::Arg::B(a.b), mtl::Arg::V(nn), mtl::Arg::V(nt)};
    d.grid[0] = (n / 128 + 3) / 4;
    d.grid[1] = ntok;
    d.tg[0] = 128;
    push(ds, d);
}

// the hyper-connection read (gr.metal, 3 dispatches): the previous sublayer's write folded in when `apply`
void Window::gr_read(std::vector<mtl::Dispatch>& ds, const std::string& pre, bool apply, const Act& out, bool final_,
                     int ntok) {
    const gguf::Tensor& tn = T(pre + "_norm.weight");
    const gguf::Tensor& tdn = T(pre + "_down.weight");
    const gguf::Tensor& tup = T(pre + "_up.weight");
    const gguf::Tensor& tin = final_ ? tdn : T(pre + "_inject.weight");
    GrArgs a{N, HC, LR, (uint32_t) ntok, apply ? 1u : 0u, eps_};
    mtl::Dispatch d1;
    d1.p = P(lib_, k_norm(), {}, k_norm());
    d1.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_),
               mtl::Arg::V(a)};
    d1.grid[0] = HC;
    d1.grid[1] = ntok;
    d1.tg[0] = 256;
    push(ds, d1);
    // each matrix: its load-time Q8_0 copy (q8off_), else the file's own tensor (Unsloth's are Q8_0 already, their
    // inject rows F32)
    auto src = [&](const gguf::Tensor& t) -> std::pair<const mtl::Buffer*, size_t> {
        auto it = q8off_.find(t.name);
        return it != q8off_.end() ? std::make_pair(&Q8_, it->second) : std::make_pair(&W_, (size_t) t.offset);
    };
    auto is_q8 = [&](const gguf::Tensor& t) { return q8off_.count(t.name) || t.type == ref::Q8_0; };
    const auto [bd, od] = src(tdn);
    const auto [bi, oi] = src(tin);
    const auto [bu, ou] = src(tup);
    // down / inject and up each take the kernel of their own type (UD-Q8_K_XL: Q8_0 down and inject, BF16 up; one test for both ran the BF16 down kernel on Q8_0 weights: NaN)
    const bool q8 = is_q8(tdn), q8u = is_q8(tup);
    const bool injf = !final_ && !q8off_.count(tin.name) && tin.type == ref::F32;
    mtl::Dispatch d2;
    static const bool hcld = std::getenv("STRATA_METAL_HCLD") && std::string(std::getenv("STRATA_METAL_HCLD")) == "1";   // OFF (measured -10.9%, 4 of 4 rounds, M5 Max UD-Q4_K_XL): the HC kernels' units loaded two or three at a time, bitwise the same; registers and occupancy, as the earlier gemvu / moeu unrolls
    static const bool hc16_off = std::getenv("STRATA_METAL_HC16") && std::string(std::getenv("STRATA_METAL_HC16")) == "0";
    static const bool grd16_on = std::getenv("STRATA_METAL_GRD16") != nullptr && std::string(std::getenv("STRATA_METAL_GRD16")) != "0";
    static const bool mma_hc = !(std::getenv("STRATA_METAL_MMA_DENSE") && std::string(std::getenv("STRATA_METAL_MMA_DENSE")) == "0");
    const bool wide = kqp_metal_on_ && ntok > 8;
    const auto fq_dn_it = (kqp_metal_on_ && mma_hc && !f16_enc_ && q8 && !injf) ? fq8_.find(tdn.name + "+" + tin.name) : fq8_.end();
    const auto fq_up_it = (kqp_metal_on_ && mma_hc && !f16_enc_ && q8u) ? fq8_.find(tup.name) : fq8_.end();
    const bool use_grd_fq8 = fq_dn_it != fq8_.end();
    const bool use_gru_fq8 = fq_up_it != fq8_.end();
    const bool use_grd_mma = false;
    const bool use_gru_mma = false;
    const bool use_grd_sg = !use_grd_fq8 && !use_grd_mma && kqp_metal_on_ && ntok > 8 && q8 && !injf;
    const bool use_gru_sg = !use_gru_fq8 && !use_gru_mma && kqp_metal_on_ && ntok > 8 && q8u;
    if (use_grd_fq8) {
        d2.p = P(lib_, "gr_down_fq8", mtl::Constants().i(1, ntok), "gr_down_fq8#" + std::to_string(ntok));
        d2.args = {mtl::Arg::B(FQ8_, fq_dn_it->second.q_off), mtl::Arg::B(FQ8_, fq_dn_it->second.s_off),
                   mtl::Arg::B(xn_), mtl::Arg::B(lo_), mtl::Arg::B(inj_[1 - cur_inj_]), mtl::Arg::V(a)};
        d2.grid[0] = (uint32_t) ((LR + HC + 7) / 8);
        d2.grid[1] = (uint32_t) ((ntok + 15) / 16);
        d2.tg[0] = 256;
    } else if (use_grd_mma) {
        const char* dn = injf ? "gr_down_mma_q8f" : "gr_down_mma_q8";
        d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), std::string(dn) + "#" + std::to_string(ntok));
        d2.args = {mtl::Arg::B(*bd, od), mtl::Arg::B(*bi, oi), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
                   mtl::Arg::B(inj_[1 - cur_inj_]), mtl::Arg::V(a)};
        d2.grid[0] = (uint32_t) ((LR + HC + 7) / 8);
        d2.grid[1] = (uint32_t) ((ntok + 15) / 16);
        d2.tg[0] = 256;
    } else if (!wide && f16_enc_ && q8 && !hc16_off && grd16_on) {
        static int gsg = 4, gks = 2;
        static const bool g_init = [] {
            if (const char* e = std::getenv("STRATA_METAL_GRD16")) std::sscanf(e, "%d_%d", &gsg, &gks);
            return true;
        }();
        (void) g_init;
        const std::string dn = std::string(injf ? "gr_down16_q8f_" : "gr_down16_q8_") + std::to_string(gsg) + "_" + std::to_string(gks);
        d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), dn + "#" + std::to_string(ntok));
        d2.args = {mtl::Arg::B(*bd, od), mtl::Arg::B(*bi, oi), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
                   mtl::Arg::B(inj_[1 - cur_inj_]), mtl::Arg::V(a)};
        const int rs = gsg / gks;
        d2.grid[0] = (LR + HC + rs - 1) / rs;
        d2.tg[0] = gsg * 32;
    } else {
        const char* dn = use_grd_sg ? "gr_down_sg_q8"
                                    : (wide ? (q8 ? (injf ? "gr_downw_q8f_8_8" : "gr_downw_q8_8_8") : (injf ? "gr_downw_bf16f_8_8" : "gr_downw_8_8"))
                                            : (q8 ? (injf ? (hcld ? "gr_downp_q8f_8_8" : "gr_down_q8f_8_8") : (hcld ? "gr_downp_q8_8_8" : "gr_down_q8_8_8"))
                                                  : (injf ? (hcld ? "gr_downp_bf16f_8_8" : "gr_down_bf16f_8_8") : "gr_down_8_8")));
        d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), std::string(dn) + "#" + std::to_string(ntok));
        d2.args = {mtl::Arg::B(*bd, od), mtl::Arg::B(*bi, oi), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
                   mtl::Arg::B(inj_[1 - cur_inj_]), mtl::Arg::V(a)};
        d2.grid[0] = use_grd_sg ? (LR + HC + 7) / 8 : (LR + HC);
        d2.grid[1] = use_grd_sg ? (uint32_t) ((ntok + 15) / 16) : 1u;
        d2.tg[0] = use_grd_sg ? 128 : 256;
    }
    push(ds, d2);
    mtl::Dispatch d3;
    const bool use_up16 = !wide && !use_gru_fq8 && !use_gru_mma && f16_enc_ && q8u && !hc16_off;
    const char* up = use_gru_fq8 ? "gr_up_fq8" : (use_gru_mma ? "gr_up_mma_q8" : (use_gru_sg ? "gr_up_sg_q8" : (wide ? (q8u ? "gr_upw_q8" : "gr_upw") : (use_up16 ? "gr_up16_q8" : (q8u ? (hcld ? "gr_upp_q8" : "gr_up_q8") : "gr_up")))));
    mtl::Constants upc = x16c(mtl::Constants().i(1, ntok));
    std::string upk = x16k(std::string(up) + "#" + std::to_string(ntok));
    if (use_up16 && raw_x16_only_) { upc.b(26, true); upk += "#r"; }
    d3.p = P(lib_, up, upc, upk);
    GrArgs au = a;
    au.n_tok = MAXT;   // the plane stride of the prepared activation
    if (use_gru_fq8) {
        d3.args = {mtl::Arg::B(FQ8_, fq_up_it->second.q_off), mtl::Arg::B(FQ8_, fq_up_it->second.s_off),
                   mtl::Arg::B(lo_), mtl::Arg::B(xn_), mtl::Arg::B(out.b), mtl::Arg::V(au)};
    } else {
        d3.args = {mtl::Arg::B(*bu, ou), mtl::Arg::B(lo_), mtl::Arg::B(xn_), mtl::Arg::B(out.b), mtl::Arg::V(au)};
    }
    d3.grid[0] = N / 16;
    d3.tg[0] = 256;
    push(ds, d3);
    cur_inj_ = 1 - cur_inj_;
}

namespace {
struct HadArgs { uint32_t width, x_stride, y_stride; float scale; uint32_t has_signs, pad; };   // quant.metal
}
// y = H (s * x) per block of 128 values of `rows` rows of `width` (x_off / y_off: byte offsets; f16: half rows, no signs)
void Window::had_rows(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& x, size_t x_off,
                      const mtl::Buffer& y, size_t y_off, int rows, int width, const mtl::Buffer* signs, bool f16) {
    HadArgs a{(uint32_t) width, (uint32_t) width, (uint32_t) width, 1.0f / std::sqrt((float) had_block_), signs ? 1u : 0u, 0u};
    const char* fn = f16 ? "had128_f16" : "had128_f32";
    mtl::Dispatch d;
    d.p = P(lib, fn, {}, pfx + fn);
    d.args = {mtl::Arg::B(x, x_off), mtl::Arg::B(y, y_off), mtl::Arg::B(signs ? *signs : x), mtl::Arg::V(a)};
    d.grid[0] = width / 128;
    d.grid[1] = rows;
    d.tg[0] = 128;
    push(ds, d);
}

void Window::had_rows_ind(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, const mtl::Buffer& h,
                          const mtl::Buffer& meta) {
    HadArgs a{(uint32_t) NFF, (uint32_t) NFF, (uint32_t) NFF, 1.0f / std::sqrt((float) had_block_), hsh_.handle ? 1u : 0u, 0u};
    mtl::Dispatch d;
    d.p = P(lib, "had128_f16_rows", {}, pfx + "had128_f16_rows");
    d.args = {mtl::Arg::B(h), mtl::Arg::B(h), mtl::Arg::B(hsh_.handle ? hsh_ : h), mtl::Arg::V(a)};
    d.tg[0] = 128;
    d.indirect = &meta;
    d.ind_off = 8 * 4;   // (rows, 1, 1): the padded rows of the tiles
    push(ds, d);
}

void Window::layer(std::vector<mtl::Dispatch>& ds, int l, int ntok, int64_t pos0) {
    const std::string b = "blk." + std::to_string(l) + ".";
    // ---- the mixer: layer 1's read after the PLE is not applied again (its pending write was applied before it)
    gr_read(ds, b + "hc_attn", l > 0 && !(l == 1 && ple_on_) && !r_live_, XA_, false, ntok);
    if (taps_on_ && tap_block_input_ && tap_slot_[l] >= 0 && loop_tap_here(l))
        tap_block_dispatch(ds, l, XA_.b, N, tap_dec_, ntok);   // DFlash2: --draft-tap block-input (unrotated post-HC-mix input)
    act_rot(ds, XA_, N, ntok);
    r_live_ = false;
    if (l % G_QI != G_QI - 1) {
        const int gi = loop_gi(l);
        // A one-token window commits in place. A longer one preserves the
        // input state for replay, optionally retaining its completed state.
        const bool self_commit = ntok == 1;
        const bool snapshot = !rows_ && ntok > 1 && !gst_spec_.empty();
        const uint32_t cm = self_commit || snapshot ? 1u : 0u;
        const size_t o_qkv = (size_t) gi * MAXT * G_CONV * 4, o_ab = (size_t) gi * MAXT * G_HV * 4, o_z = (size_t) gi * MAXT * G_ZV * 4;
        gemv(ds, T(b + "attn_qkv.weight"), XA_, qkvL_, G_CONV, ntok, o_qkv);
        nb_ = true;
        gemv(ds, T(b + "attn_gate.weight"), XA_, zL_, G_ZV, ntok, o_z);
        nb_ = true;
        gemv(ds, T(b + "ssm_alpha.weight"), XA_, alL_, G_HV, ntok, o_ab);
        nb_ = true;
        gemv(ds, T(b + "ssm_beta.weight"), XA_, beL_, G_HV, ntok, o_ab);
        loop_lora(ds, l, kGdnQkv, XA_.b, N, qkvL_, o_qkv, G_CONV, ntok);   // (the looped core's LoRAs: none when stock)
        loop_lora(ds, l, kGdnZ, XA_.b, N, zL_, o_z, G_ZV, ntok);
        loop_lora(ds, l, kGdnA, XA_.b, N, alL_, o_ab, G_HV, ntok);
        loop_lora(ds, l, kGdnB, XA_.b, N, beL_, o_ab, G_HV, ntok);
        GdnArgs a{G_HK, G_HV, G_CONV, cm, eps_, fuse_ ? (uint32_t) (MAXT * G_ZV) : 0u};
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", x16c(mtl::Constants().i(2, ntok)), x16k("gdn_step#" + std::to_string(ntok)));
        const int hp = hp_;
        if (rows_) {   // batch slots: single-row-per-slot (self-commit) OR grouped multi-row-per-slot (verify, commit=0)
            const bool grp = rows_multi_;
            d.p = grp ? P(lgdn_, "gdn_step", mtl::Constants().i(2, 1).b(31, true).b(34, true), "gdn_step#grp")
                      : P(lgdn_, "gdn_step", mtl::Constants().i(2, 1).b(31, true), "gdn_step#rows");
            GdnArgs ar{G_HK, G_HV, G_CONV, grp ? 0u : 1u, eps_, fuse_ ? (uint32_t) (MAXT * G_ZV) : 0u};
            d.args = {mtl::Arg::B(gstBig_[(size_t) gi]), mtl::Arg::B(hbBig_[(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                      mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                      mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset),
                      mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(b + "ssm_a").offset),
                      mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset), mtl::Arg::B(fuse_ ? XY_.b : yg_), mtl::Arg::V(ar),
                      mtl::Arg::B(hbBig_[(size_t) gi]), mtl::Arg::B(rinfo_)};
            if (grp) d.args.push_back(mtl::Arg::B(ginfo_));
            d.grid[0] = G_HV;
            d.grid[1] = (uint32_t) (grp ? rows_ng_ : rows_n_);
            d.tg[0] = 512;
            push(ds, d);
            if (!fuse_) xprep(ds, yg_, XY_, G_ZV);
            act_rot(ds, XY_, G_ZV, ntok);
            gemv(ds, T(b + "ssm_out.weight"), XY_, bo_, N, ntok);
        } else {
        d.args = {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset),
                  mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, T(b + "ssm_a").offset),
                  mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset), mtl::Arg::B(fuse_ ? XY_.b : yg_), mtl::Arg::V(a),
                  mtl::Arg::B(ghist_[1 - hp][(size_t) gi])};
        if (snapshot) {
            d.p = P(lgdn_, "gdn_step", x16c(mtl::Constants().i(2, ntok).b(35, true)), x16k("gdn_step#snapshot#" + std::to_string(ntok)));
            // Buffer indices 13 and 14 are inactive batch arguments in this specialization.
            d.args.push_back(mtl::Arg::B(gst_[(size_t) gi]));
            d.args.push_back(mtl::Arg::B(gst_[(size_t) gi]));
            d.args.push_back(mtl::Arg::B(gst_spec_[(size_t) gi]));
        }
        d.grid[0] = G_HV;
        d.tg[0] = 512;
        push(ds, d);
        (void) self_commit;   // the history ping-pong turns after the window (run) or at commit
        if (!fuse_) xprep(ds, yg_, XY_, G_ZV);
        act_rot(ds, XY_, G_ZV, ntok);
        gemv(ds, T(b + "ssm_out.weight"), XY_, bo_, N, ntok);
        loop_lora(ds, l, kGdnOut, XY_.b, G_ZV, bo_, 0, N, ntok);
        loop_lora(ds, l, kAttn, XA_.b, N, bo_, 0, N, ntok);   // (strata_dual_coda_loop_v1: the block input to the block output)
        }
    } else {
        const int qi = loop_qi(l);
        gemv(ds, T(b + "attn_q.weight"), XA_, qfull_, G_QFULL, ntok);
        nb_ = true;
        gemv(ds, T(b + "attn_k.weight"), XA_, kcur_, G_KV, ntok);
        nb_ = true;
        gemv(ds, T(b + "attn_v.weight"), XA_, vcur_, G_KV, ntok);
        nb_ = true;
        gemv(ds, T(b + "indexer.q_proj.weight"), XA_, iqr_, G_IQR, ntok);
        nb_ = true;
        const bool save_ikr = ((rows_ && rows_multi_) || (!rows_ && ntok > 1)) && ikrL_.handle != nullptr;
        const size_t o_ikr = save_ikr ? (size_t) qi * MAXT * G_ID * 4 : 0;
        gemv(ds, T(b + "indexer.k_proj.weight"), XA_, save_ikr ? ikrL_ : ikr_, G_ID, ntok, o_ikr);
        loop_lora(ds, l, kQsaQ, XA_.b, N, qfull_, 0, G_QFULL, ntok);
        loop_lora(ds, l, kQsaK, XA_.b, N, kcur_, 0, G_KV, ntok);
        loop_lora(ds, l, kQsaV, XA_.b, N, vcur_, 0, G_KV, ntok);
        QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) ntok, eps_};
        mtl::Dispatch d;
        const bool rw = rows_;   // (batch slots: pos0 is the highest row's cell, the rows have their own in rinfo_)
        const mtl::Constants rc = mtl::Constants().b(30, true);
        const mtl::Buffer& KQ = rw ? kqBig_[(size_t) qi] : kq_[(size_t) qi];
        const mtl::Buffer& VQ = rw ? vqBig_[(size_t) qi] : vq_[(size_t) qi];
        const mtl::Buffer& KS = rw ? kscBig_[(size_t) qi] : ksc_[(size_t) qi];
        const mtl::Buffer& VS = rw ? vscBig_[(size_t) qi] : vsc_[(size_t) qi];
        const mtl::Buffer& TL = rw ? tailBig_[(size_t) qi] : tail_[(size_t) qi];
        const mtl::Buffer& DD = rw ? deadBig_[(size_t) qi] : dead_[(size_t) qi];
        const mtl::Buffer& PL = rw ? pooledBig_[(size_t) qi] : pooled_[(size_t) qi];
        // (pictures in batch slots: each row reads its own slot's M-RoPE table in mropeBig_)
        const mtl::Constants rcm = mrope_on() ? mtl::Constants().b(30, true).b(24, true) : rc;
        d.p = rw ? P(lqsa_, "qsa_prep", rcm, mrope_on() ? "qsa_prep#rows#mrope" : "qsa_prep#rows")
                 : P(lqsa_, "qsa_prep", qsa_c(), qsa_k());
        d.args = {mtl::Arg::B(qfull_), mtl::Arg::B(kcur_), mtl::Arg::B(vcur_), mtl::Arg::B(iqr_),
                  save_ikr ? mtl::Arg::B(ikrL_, o_ikr) : mtl::Arg::B(ikr_),
                  mtl::Arg::B(W_, T(b + "attn_q_norm.weight").offset), mtl::Arg::B(W_, T(b + "attn_k_norm.weight").offset),
                  mtl::Arg::B(W_, T(b + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, T(b + "indexer.k_norm.weight").offset),
                  mtl::Arg::B(cs_), mtl::Arg::B(qcur_), mtl::Arg::B(qidx_), mtl::Arg::B(KQ),
                  mtl::Arg::B(VQ), mtl::Arg::B(KS), mtl::Arg::B(VS),
                  mtl::Arg::B(TL), mtl::Arg::B(DD), mtl::Arg::B(PL),
                  mtl::Arg::V(a), mtl::Arg::B(rw && mrope_on() ? mropeBig_ : mrope_)};
        if (rw) d.args.push_back(mtl::Arg::B(rinfo_));
        d.grid[0] = G_QPREP;
        d.grid[1] = ntok;
        d.tg[0] = 256;
        push(ds, d);
        if (rec_) rec_->push_back({(int) ds.size() - 1, 0});
        mtl::Dispatch s;
        // qsa_score_t: the key read once for all the window's rows (bitwise qsa_score's scores);
        // STRATA_METAL_QSA_SCORE_T=0 keeps qsa_score (a grid row per token)
        static const bool score_t = !(std::getenv("STRATA_METAL_QSA_SCORE_T") && std::string(std::getenv("STRATA_METAL_QSA_SCORE_T")) == "0");
        const bool st1 = score_t && !rw && ntok >= 2;   // (one row: qsa_score is as fast)
        s.p = rw ? P(lqsa_, "qsa_score", rc, "qsa_score#rows") : st1 ? P(lqsa_, "qsa_score_t", {}, "qsa_score_t") : P(lqsa_, "qsa_score", {}, "qsa_score");
        s.args = {mtl::Arg::B(qidx_), mtl::Arg::B(PL), mtl::Arg::B(DD), mtl::Arg::B(scores_),
                  mtl::Arg::V(a)};
        if (rw) s.args.push_back(mtl::Arg::B(rinfo_));
        s.grid[0] = (uint32_t) (((pos0 + ntok) / 4 + 1 + 7) / 8);
        s.grid[1] = st1 ? 1 : ntok;
        s.tg[0] = 256;
        const bool sel = !(fuse_ && pos0 + ntok <= G_BUD);
        if (sel) {
            push(ds, s);
            if (rec_) rec_->push_back({(int) ds.size() - 1, 2});
        }
        mtl::Dispatch k;
        k.p = rw ? P(lqsa_, "qsa_topk2", rc, "qsa_topk#rows") : P(lqsa_, "qsa_topk2", {}, "qsa_topk");
        k.args = {mtl::Arg::B(scores_), mtl::Arg::B(qids_), mtl::Arg::V(a)};
        if (rw) k.args.push_back(mtl::Arg::B(rinfo_));
        k.grid[0] = ntok;
        k.tg[0] = 1024;
        // the selection split over the context (qsa2.metal qsa_topk_part + qsa_topk_merge, bitwise qsa_topk2's ids):
        // STRATA_METAL_TOPK_SPLIT=0 keeps qsa_topk2 (one threadgroup a row)
        if (sel && tk_split_now_ && !rw) {
            mtl::Dispatch k1, k2;
            k1.p = P(lqsa_, "qsa_topk_part", {}, "qsa_topk_part");
            k1.args = {mtl::Arg::B(scores_), mtl::Arg::B(tkcand_), mtl::Arg::B(tkcnt_), mtl::Arg::V(a)};
            k1.grid[0] = kTopkSplit;
            k1.grid[1] = ntok;
            k1.tg[0] = 1024;
            push(ds, k1);
            if (rec_) rec_->push_back({(int) ds.size() - 1, 0});
            k2.p = P(lqsa_, "qsa_topk_merge", {}, "qsa_topk_merge");
            k2.args = {mtl::Arg::B(scores_), mtl::Arg::B(tkcand_), mtl::Arg::B(tkcnt_), mtl::Arg::B(qids_), mtl::Arg::V(a)};
            k2.grid[0] = ntok;
            k2.tg[0] = 1024;
            push(ds, k2);
            if (rec_) rec_->push_back({(int) ds.size() - 1, 0});
        } else if (sel) {
            push(ds, k);
            if (rec_) rec_->push_back({(int) ds.size() - 1, 0});
        }
        mtl::Dispatch at;
        at.p = rw ? P(lqsa_, "qsa_attn", rc, "qsa_attn#rows") : P(lqsa_, "qsa_attn", {}, "qsa_attn");
        at.args = {mtl::Arg::B(qcur_), mtl::Arg::B(KQ), mtl::Arg::B(VQ), mtl::Arg::B(KS),
                   mtl::Arg::B(VS), mtl::Arg::B(qids_), mtl::Arg::B(part_), mtl::Arg::V(a)};
        if (rw) at.args.push_back(mtl::Arg::B(rinfo_));
        at.grid[0] = G_QCHUNKS;
        at.grid[1] = G_QKV;
        at.grid[2] = ntok;
        at.tg[0] = 256;
        push(ds, at);
        if (rec_) rec_->push_back({(int) ds.size() - 1, 0});
        mtl::Dispatch m;
        m.p = rw ? P(lqsa_, "qsa_merge", rc, "qsa_merge#rows") : P(lqsa_, "qsa_merge", x16c(), x16k("qsa_merge"));
        QsaArgs am = a;
        am.n_tok = MAXT;   // the plane stride
        m.args = {mtl::Arg::B(part_), mtl::Arg::B(qfull_), mtl::Arg::B(XQ_.b), mtl::Arg::V(am)};
        if (rw) m.args.push_back(mtl::Arg::B(rinfo_));
        m.grid[0] = G_QH;
        m.grid[1] = ntok;
        m.tg[0] = 256;
        push(ds, m);
        if (rec_) rec_->push_back({(int) ds.size() - 1, 1});
        act_rot(ds, XQ_, G_QOUT, ntok);
        gemv(ds, T(b + "attn_output.weight"), XQ_, bo_, N, ntok);
        loop_lora(ds, l, kQsaO, XQ_.b, G_QOUT, bo_, 0, N, ntok);
        loop_lora(ds, l, kAttn, XA_.b, N, bo_, 0, N, ntok);
    }
    // ---- the MoE
    gr_read(ds, b + "hc_ffn", true, XF_, false, ntok);
    act_rot(ds, XF_, N, ntok);
    const gguf::Tensor& trt = T(b + "ffn_gate_inp.weight");
    gemv(ds, trt, XF_, logits_, 512, ntok);
    nb_ = true;
    if (loop_has(l, kMoeGate)) loop_lora(ds, l, kMoeGate, XF_.b, N, logits_, 0, 512, ntok);   // before the top-k reads the logits
    if (stream_ && st_pred_ && l + 1 < G_NL) {   // the next layer's routing guessed from this layer's FFN input
        nb_ = true;   // beside the router GEMV
        gemv(ds, T("blk." + std::to_string(l + 1) + ".ffn_gate_inp.weight"), XF_, predL_, 512, ntok,
             (size_t) l * MAXT * 512 * 4);
        if (predL2_.ptr && l + 2 < G_NL) {
            nb_ = true;
            gemv(ds, T("blk." + std::to_string(l + 2) + ".ffn_gate_inp.weight"), XF_, predL2_, 512, ntok,
                 (size_t) l * MAXT * 512 * 4);
        }
        nb_ = true;
    }
    gemv(ds, T(b + "ffn_gate_shexp.weight"), XF_, gsh_, NFF, ntok);
    nb_ = true;
    gemv(ds, T(b + "ffn_up_shexp.weight"), XF_, ush_, NFF, ntok);
    nb_ = true;
    gemv(ds, T(b + "ffn_gate_inp_shexp.weight"), XF_, sg_, 1, ntok);
    loop_lora(ds, l, kShGate, XF_.b, N, gsh_, 0, NFF, ntok);
    loop_lora(ds, l, kShUp, XF_.b, N, ush_, 0, NFF, ntok);
    if (sx_on_) {
        // Qwen4 .strata routed experts: the router (moe_route: ids_ / wts_), the shared expert as in the GGUF path, then q4m_moe.metal
        MoeArgs a{};
        a.n_embd = N;
        a.n_ff = NFF;
        a.n_tok = ntok;
        a.topk = TOPK;
        a.n_expert = nexp_;
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        push(ds, r);
#if defined(STRATA_Q4_LITE)
        if (sx_stream_ && cuts_) {
            cuts_->push_back((int) ds.size());
            if (cut_l_) cut_l_->push_back(l);
        }
#endif
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            if (rot_) {   // swiglu_prep and the rotation in one dispatch (q4m_moe.metal)
                const uint32_t nn = NFF, nt = MAXT;
                d.p = P(lsx_, "q4m_swiglu_rot", {}, "q4m_swiglu_rot");
                d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(nn), mtl::Arg::V(nt)};
                d.grid[0] = (NFF / 128 + 3) / 4;
                d.grid[1] = ntok;
                d.tg[0] = 128;
            } else {
                d.p = P(lib_, "swiglu_prep", x16c(), x16k("swiglu_prep"));
                d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
                d.grid[0] = NFF / 16;
                d.grid[1] = ntok;
                d.tg[0] = 16;
            }
            push(ds, d);
        }
        gemv(ds, T(b + "ffn_down_shexp.weight"), XH_, ysh_, N, ntok);
        struct SxArgs { int32_t layer_base, topk, n_embd, n_ff, n_tok, sxd; } sa{l * nexp_, TOPK, N, NFF, ntok, 1};
        const int P_ = ntok * TOPK;
        mtl::Dispatch fw;
        const int nn = N;
        fw.p = P(lsx_, "q4m_fwht128", {}, "q4m_fwht128");
        fw.args = {mtl::Arg::B(XF_.b), mtl::Arg::B(sxr_), mtl::Arg::V(nn)};   // plane 0 of the prepared activation: the raw float x, row t at t * N
        fw.grid[0] = (N / 128 + 3) / 4;
        fw.grid[1] = ntok;
        fw.tg[0] = 128;
        if (!rot_) push(ds, fw);   // (rot_: plane 0 of XF_ is already FWHT128(x), the experts' input)
        const mtl::Buffer& xrb = rot_ ? XF_.b : sxr_;
        static const int sx_tiled_env = [] {
            const char* e = std::getenv("Q4M_DECODE_TILED");
            if (!e) return -1;
            if (!e[0]) return 1;
            return std::atoi(e) != 0 ? 1 : 0;
        }();
        const bool sx_tiled = sx_tiled_env >= 0 ? (sx_tiled_env != 0) : (strata::core::q4_arch_enabled() && ntok > 1);   // multi-token verify windows group routed experts under STRATA_Q4_ARCH=1 (Q4M_DECODE_TILED=0/1 overrides)
        static const bool sx_pair_on = std::getenv("Q4M_DECODE_PAIR") && std::atoi(std::getenv("Q4M_DECODE_PAIR")) != 0;
        const bool sx_pair = sx_pair_on && ntok > 1;
        if (sx_pair) {
            mtl::Dispatch plan;
            plan.p = P(lsx_, "q4m_pair_plan", {}, "q4m_pair_plan");
            plan.args = {mtl::Arg::B(ids_), mtl::Arg::B(sxg_), mtl::Arg::V(sa)};
            plan.grid[0] = (P_ + 127) / 128;
            plan.tg[0] = 128;
            push(ds, plan);
        } else if (sx_tiled) {
            auto one = [&](const char* name, std::initializer_list<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
                mtl::Dispatch d;
                d.p = P(lsx_, name, {}, name);
                d.args = args;
                d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = tg;
                push(ds, d);
            };
            one("q4m_g_clear", {mtl::Arg::B(sxg_)}, 4, 1, 256);
            one("q4m_g_hist", {mtl::Arg::B(ids_), mtl::Arg::B(sxg_), mtl::Arg::V(sa)}, (P_ + 255) / 256, 1, 256);
            one("q4m_g_scan", {mtl::Arg::B(sxg_)}, 1, 1, 256);
            one("q4m_g_scatter", {mtl::Arg::B(ids_), mtl::Arg::B(sxg_), mtl::Arg::V(sa)}, (P_ + 255) / 256, 1, 256);
            one("q4m_moe_gu_t", {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxg_), mtl::Arg::B(xrb), mtl::Arg::B(sgu_), mtl::Arg::V(sa)}, (2 * NFF + 3) / 4, (uint32_t) nexp_, 128);
        }
        if (sx_pair || !sx_tiled) {
        mtl::Dispatch gu;
        const char* name = sx_pair ? "q4m_moe_gu_pair" : "q4m_moe_gu";
        gu.p = P(lsx_, name, {}, name);
        gu.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(ids_), mtl::Arg::B(xrb), mtl::Arg::B(sgu_), mtl::Arg::V(sa)};
        if (sx_pair) gu.args.push_back(mtl::Arg::B(sxg_));
        gu.grid[0] = (2 * NFF + 3) / 4;
        gu.grid[1] = P_;
        gu.tg[0] = 128;
        push(ds, gu);
        }
        mtl::Dispatch ac;
        ac.p = P(lsx_, "q4m_moe_act", {}, "q4m_moe_act");
        ac.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(ids_), mtl::Arg::B(sgu_), mtl::Arg::B(h_), mtl::Arg::V(sa)};
        ac.grid[0] = P_;
        ac.tg[0] = 32 * (NFF / 128);
        push(ds, ac);
        if (sx_tiled && !sx_pair) {
            auto one = [&](const char* name, std::initializer_list<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
                mtl::Dispatch d;
                d.p = P(lsx_, name, {}, name);
                d.args = args;
                d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = tg;
                push(ds, d);
            };
            one("q4m_moe_dn_t", {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(sxg_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::V(sa)}, (N + 3) / 4, (uint32_t) nexp_, 128);
        } else {
        mtl::Dispatch dn;
        const char* name = sx_pair ? "q4m_moe_dn_pair" : "q4m_moe_dn";
        dn.p = P(lsx_, name, {}, name);
        dn.args = {mtl::Arg::B(sx4_), mtl::Arg::B(sxd_), mtl::Arg::B(ids_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::V(sa)};
        if (sx_pair) dn.args.push_back(mtl::Arg::B(sxg_));
        dn.grid[0] = (N + 3) / 4;
        dn.grid[1] = P_;
        dn.tg[0] = 128;
        push(ds, dn);
        }
        mtl::Dispatch cb;
        cb.p = P(lsx_, "q4m_combine", {}, "q4m_combine");
        cb.args = {mtl::Arg::B(ye_), mtl::Arg::B(wts_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(bo_), mtl::Arg::V(sa)};
        cb.grid[0] = (ntok * N + 255) / 256;
        cb.tg[0] = 256;
        push(ds, cb);
    }
    if (!sx_on_) {
        MoeArgs a{};
        const gguf::Tensor &tg_ = T(b + "ffn_gate_exps.weight"), &tu = T(b + "ffn_up_exps.weight"),
                           &td = T(b + "ffn_down_exps.weight");
        a.gate_off = tg_.offset;
        a.up_off = tu.offset;
        a.down_off = td.offset;
        if (stream_) {   // offsets inside the expert's arena slot
            a.gate_off = 0;
            a.up_off = st_->up_in_slot(l);
            a.down_off = st_->down_in_slot(l);
        }
        const size_t ebase = moe_rebase(a.gate_off, a.up_off, a.down_off);
        a.gu_row = (uint32_t) ref::row_bytes(tg_.type, N);
        a.d_row = (uint32_t) ref::row_bytes(td.type, NFF);
        a.gu_stride = (uint64_t) a.gu_row * NFF;
        a.d_stride = (uint64_t) a.d_row * N;
        a.n_embd = N;
        a.n_ff = NFF;
        a.n_tok = ntok;
        a.topk = TOPK;
        a.n_expert = nexp_;
        const bool dq2 = td.type == ref::Q2_0;
        // the trellis gate/up: 16 lanes a row, 2 rows a lane (expert_parity --bench --sweep, M4, TQK6, 10 experts: 166.6 us a layer
        // against 174.5 for 32,2,4 and 196.8 for 32,1,4; also the fastest at 2 and 3 tokens)
        const bool tq_ = tg_.type >= 144;
        int gl = tq_ ? 16 : 32, gr = tq_ ? 2 : 1, gs = 4, ds_ = 4;
        // the down tile: Q2_0 8,1; else 4,2 - but on the M4 (no M5 layout) Q5_1 4,1 and Q8_0 8,1 (4,2 spills there:
        // 24-36 GB/s, mac-kern 513fc615)
        const bool m4 = !m5_layout();
        if (m4 && tg_.type == ref::Q6_K) { gl = 16; gr = 1; gs = 4; }
        int dl = dq2 || (m4 && td.type == ref::Q8_0) ? 8 : 4,
            dr = dq2 || (m4 && (td.type == ref::Q8_0 || td.type == ref::Q5_1 || td.type == ref::Q5_0 || td.type == ref::Q6_K)) ? 1 : 2;
        if (g_apple7 && !stream_ && !tq_) {
            if (tg_.type == ref::IQ3_S || tg_.type == ref::IQ4_XS || tg_.type == ref::IQ2_XS || tg_.type == ref::IQ2_S ||
                tg_.type == ref::IQ3_XXS || tg_.type == ref::IQ2_XXS) { gl = 8; gr = 1; gs = 4; }
            if (td.type == ref::IQ4_XS || td.type == ref::Q4_K || td.type == ref::IQ3_S ||
                td.type == ref::IQ2_S || td.type == ref::IQ3_XXS || td.type == ref::IQ2_XS || td.type == ref::IQ2_XXS) { dl = 4; dr = 2; ds_ = 4; }
        }
        bool gu_user_ov = false, dn_user_ov = false;
        {   // STRATA_METAL_MOE_GU=L,R,S / STRATA_METAL_MOE_DN=L,R,S (tile screens: lanes per row, rows per lane, simdgroups; an instantiated moe_gu_ / moe_down_ combination)
            static const auto parse = [](const char* name, int* o) {
                const char* e = std::getenv(name);
                return e && std::sscanf(e, "%d,%d,%d", &o[0], &o[1], &o[2]) == 3;
            };
            static int gu_o[3], dn_o[3];
            static const bool gu_e = parse("STRATA_METAL_MOE_GU", gu_o), dn_e = parse("STRATA_METAL_MOE_DN", dn_o);
            gu_user_ov = gu_e;
            dn_user_ov = dn_e;
            if (gu_e && !tq_) { gl = gu_o[0]; gr = gu_o[1]; gs = gu_o[2]; }
            if (dn_e && !dq2) { dl = dn_o[0]; dr = dn_o[1]; ds_ = dn_o[2]; }
        }
        const bool mq6 = f16_enc_ && !stream_ && tg_.type == ref::Q6_K && td.type == ref::Q6_K && !had_gu(l) && !had_dn(l);
#if defined(STRATA_Q4_LITE)
        static const bool moe16_stream_en = [] {
            const char* e = std::getenv("STRATA_METAL_MOE16_STREAM");
            return e && std::atoi(e) != 0;
        }();
        static const int moe16_res_mode = [] {
            const char* e = std::getenv("STRATA_METAL_MOE16");
            return (!e || *e == '\0') ? -1 : (std::string(e) == "0" ? 0 : 1);
        }();
        const bool moe16_res_en = moe16_res_mode == 1 || (moe16_res_mode < 0 && g_apple7);
        const bool miq_gu_ty = (tg_.type == ref::IQ2_XXS || tg_.type == ref::IQ2_XS || tg_.type == ref::IQ2_S ||
                                tg_.type == ref::IQ3_XXS || tg_.type == ref::IQ3_S || tg_.type == ref::IQ4_XS);
        const bool miq_gu_ok = (gl == 32 || gl == 16 || gl == 8) && (gr == 1 || gr == 2) && gs == 4;
        const bool miq_dn_tile_ok = (dl == 4 || dl == 8 || dl == 16) && (dr == 1 || dr == 2) && ds_ == 4;
        const bool miq_dn_stream_ok = dq2 || (td.type == ref::IQ4_NL && (dl == 4 || dl == 8) && (dr == 1 || dr == 2) && ds_ == 4);
        const bool miq_dn_res_ok = dq2 || ((td.type == ref::IQ4_NL || td.type == ref::IQ4_XS || td.type == ref::Q4_K ||
                                            td.type == ref::IQ3_S || td.type == ref::IQ3_XXS || td.type == ref::IQ2_XXS ||
                                            td.type == ref::IQ2_XS || td.type == ref::IQ2_S) && miq_dn_tile_ok);
        const bool miq_stream = f16_enc_ && stream_ && moe16_stream_en && !had_gu(l) && !had_dn(l) &&
                                miq_gu_ty && tg_.type != ref::IQ4_XS && (gl == 32 || gl == 16) && miq_gu_ok && miq_dn_stream_ok;
        const bool miq_res = f16_enc_ && !stream_ && moe16_res_en && !had_gu(l) && !had_dn(l) &&
                             miq_gu_ty && miq_gu_ok && miq_dn_res_ok;
        const bool miq = miq_stream || miq_res;
        const bool m16 = (f16_enc_ && !stream_ && tg_.type == ref::Q2_0 && dq2 && !had_gu(l) && !had_dn(l)) || mq6 || miq;
#else
        constexpr bool miq = false;
        const bool m16 = (f16_enc_ && !stream_ && tg_.type == ref::Q2_0 && dq2 && !had_gu(l) && !had_dn(l)) || mq6;
#endif
        const bool kqp_dn_k = td.type == ref::Q2_K || td.type == ref::Q3_K || td.type == ref::Q4_K || td.type == ref::Q5_K || td.type == ref::Q6_K;
        static const bool kqp_hprep_en = [] {
            const char* e = std::getenv("STRATA_KQP_METAL_HPREP");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        const bool use_hprep = kqp_metal_on_ && !m16 && kqp_hprep_en && kqp_dn_k &&
                               ((dl == 8 || dl == 4) && (dr == 1 || dr == 2 || dr == 4) && ds_ == 4);
        auto moe_sg_ty = [](int ty) {
            return ty == ref::IQ4_XS || ty == ref::Q4_K || ty == ref::Q3_K || ty == ref::Q2_K ||
                   ty == ref::Q5_K || ty == ref::Q6_K || ty == ref::Q8_0;
        };
        const bool use_gu_sg = kqp_metal_on_ && !m16 && !gu_user_ov && ntok >= 8 && gl == 32 && gr == 1 && gs == 4 &&
                               moe_sg_ty(tg_.type) && (NFF % 8 == 0);
        const bool use_dn_sg = kqp_metal_on_ && !m16 && !dn_user_ov && ntok >= 8 && dl == 4 && dr == 2 && ds_ == 4 &&
                               (td.type == ref::IQ4_XS || td.type == ref::Q8_0 || (use_hprep && kqp_dn_k)) && (N % 64 == 0);
        a.gx_gu = NFF / (gs * (32 / gl) * gr);
        a.gx_dn = N / (ds_ * (32 / dl) * dr);
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        if (build_split_moe_ && cuts_ && waits_ && cut_l_ && cut_gx_gu_ && cut_gx_dn_) {
            if ((int) cut_gx_gu_->size() <= l) cut_gx_gu_->resize((size_t) l + 1, 0);
            if ((int) cut_gx_dn_->size() <= l) cut_gx_dn_->resize((size_t) l + 1, 0);
            (*cut_gx_gu_)[(size_t) l] = (int) a.gx_gu;
            (*cut_gx_dn_)[(size_t) l] = (int) a.gx_dn;
            push(ds, r);
            cuts_->push_back((int) ds.size());
            cut_l_->push_back(l * 2);
            {
                GlueArgs ga{NFF, MAXT, N, TOPK};
                mtl::Dispatch d;
                d.p = P(lib_, "swiglu_prep", x16c(), x16k("swiglu_prep"));
                d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
                d.grid[0] = NFF / 16;
                d.grid[1] = ntok;
                d.tg[0] = 16;
                nb_ = true;
                push(ds, d);
            }
            gemv(ds, T(b + "ffn_down_shexp.weight"), XH_, ysh_, N, ntok);
            loop_lora(ds, l, kShDown, XH_.b, NFF, ysh_, 0, N, ntok);
            waits_->push_back((int) ds.size());
            cuts_->push_back((int) ds.size());
            cut_l_->push_back(l * 2 + 1);
            const std::string gun = std::string("moe_gu_") + std::to_string(tg_.type) + "_" + std::to_string(gl) +
                                    "_" + std::to_string(gr) + "_" + std::to_string(gs);
            const std::string dnn = std::string("moe_down_") + std::to_string(dq2 ? 142 : td.type) + "_" +
                                    std::to_string(dl) + "_" + std::to_string(dr) + "_" + std::to_string(ds_);
            const mtl::Buffer& EW = st_->chunk(0);
            const bool ct = metal_ctab();
            mtl::Constants ac = mtl::Constants().b(20, true).b(23, ct);
            const std::string ak = std::string("#arena") + (ct ? "#ct" : "");
            auto make_gu = [&](const mtl::Buffer& pbuf, bool is_miss) {
                mtl::Dispatch g;
                g.p = P(lib_, gun, ac, gun + ak);
                g.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tg_.type)), mtl::Arg::B(h_),
                          mtl::Arg::B(pbuf), mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
                for (int c = -1; c < 3; ++c)
                    g.args.push_back(c < 0 ? (is_miss ? mtl::Arg::B(smap_miss_, 0) : mtl::Arg::B(st_->smap(), (size_t) l * 512 * 4))
                                           : mtl::Arg::B(st_->table()));
                g.tg[0] = 32 * gs;
                g.indirect = &pbuf;
                g.ind_off = P_IGU * 4;
                return g;
            };
            auto make_dn = [&](const mtl::Buffer& pbuf, bool is_miss) {
                mtl::Dispatch dd;
                dd.p = P(lib_, dnn, ac, dnn + ak);
                dd.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::B(pbuf), mtl::Arg::V(a), mtl::Arg::B(h_)};
                for (int c = -1; c < 3; ++c)
                    dd.args.push_back(c < 0 ? (is_miss ? mtl::Arg::B(smap_miss_, 0) : mtl::Arg::B(st_->smap(), (size_t) l * 512 * 4))
                                           : mtl::Arg::B(st_->table()));
                dd.tg[0] = 32 * ds_;
                dd.indirect = &pbuf;
                dd.ind_off = P_IDN * 4;
                return dd;
            };
            push(ds, make_gu(plan_, false));
            push(ds, make_dn(plan_, false));
            waits_->push_back((int) ds.size());
            push(ds, make_gu(plan_miss_, true));
            push(ds, make_dn(plan_miss_, true));
        } else {
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", x16c(), x16k("swiglu_prep"));
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16;
            d.grid[1] = ntok;
            d.tg[0] = 16;
            nb_ = true;
            push(ds, d);
        }
        const std::string gun = use_gu_sg ? ("moe_gu_cold_" + std::to_string(tg_.type))
                                          : (std::string(m16 ? "moe_gu16_" : "moe_gu_") + std::to_string(tg_.type) + "_" +
                                             std::to_string(gl) + "_" + std::to_string(gr) + "_" + std::to_string(gs));
        const std::string dnn = use_dn_sg ? ("moe_down_cold_" + std::to_string(td.type))
                                          : (std::string(m16 ? "moe_down16_" : (use_hprep ? "moe_down_p_" : "moe_down_")) + std::to_string(dq2 ? 142 : td.type) + "_" +
                                             std::to_string(dl) + "_" + std::to_string(dr) + "_" + std::to_string(ds_));
        mtl::Dispatch g;
        const mtl::Buffer& EW = stream_ ? st_->chunk(0) : W_;
        const bool ct = metal_ctab();
        mtl::Constants ac = stream_ ? mtl::Constants().b(20, true) : mtl::Constants();
        ac.b(23, ct);
        const std::string ak = std::string(stream_ ? "#arena" : "") + (ct ? "#ct" : "");
        g.p = (m16 && !stream_) ? P(lib_, gun, {}, gun) : P(lib_, gun, ac, gun + ak);
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, lib_, "d:", XF_.b, 0, XR_, 0, ntok, N, hsx_.handle ? &hsx_ : nullptr, false);
        g.args = {mtl::Arg::B(EW, ebase), hg ? mtl::Arg::B(XR_) : mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tg_.type)), mtl::Arg::B(h_),
                  mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
        if (m16) {   // Q2_0: half plane x * 4^-(i % 4); Q6_K / IQ2 / IQ3: raw half plane 0; h also as half
            g.args[1] = mtl::Arg::B(XF_.b, XF_.x16_bytes() + ((mq6 || miq) ? 0 : (size_t) 2 * MAXT * N));
            g.args.push_back(mtl::Arg::B(h16_));
        }
        if (stream_)
            for (int c = -1; c < 3; ++c)
                g.args.push_back(c < 0 ? mtl::Arg::B(st_->smap(), (size_t) l * 512 * 4) : mtl::Arg::B(st_->table()));
        g.tg[0] = 32 * gs;
        g.indirect = &plan_;
        g.ind_off = (use_gu_sg ? P_ICOLD_GU : P_IGU) * 4;
        if (cuts_) cuts_->push_back((int) ds.size());   // the host's turn: this layer's experts put in place
        if (cut_l_) cut_l_->push_back(l);
        push(ds, g);
        if (use_gu_sg) {
            mtl::Dispatch gh = g;
            const std::string gun_hot = "moe_gu_sg_" + std::to_string(tg_.type);
            gh.p = P(lib_, gun_hot, ac, gun_hot + ak);
            gh.tg[0] = 128;
            gh.ind_off = P_IHOT_GU * 4;
            nb_ = true;
            push(ds, gh);
        }
        nb_ = true;
        gemv(ds, T(b + "ffn_down_shexp.weight"), XH_, ysh_, N, ntok);
        loop_lora(ds, l, kShDown, XH_.b, NFF, ysh_, 0, N, ntok);
        if (hd) had_rows(ds, lib_, "d:", h_, 0, h_, 0, ntok * TOPK, NFF, hsh_.handle ? &hsh_ : nullptr, false);   // H h, in place
        if (use_hprep) {
            const uint32_t hp_nff = NFF, hp_ent = (uint32_t) (ntok * TOPK),
                           hp_kind = (td.type == ref::Q4_K || td.type == ref::Q5_K) ? 4u : 2u;
            mtl::Dispatch hp;
            hp.p = P(lib_, "moe_hprep", {}, "moe_hprep");
            hp.args = {mtl::Arg::B(h_), mtl::Arg::B(hprep_), mtl::Arg::B(hs16_),
                       mtl::Arg::V(hp_nff), mtl::Arg::V(hp_ent), mtl::Arg::V(hp_kind)};
            hp.tg[0] = 256;
            hp.grid[0] = ((NFF / 16) * hp_ent + 255) / 256;
            push(ds, hp);
        }
        mtl::Dispatch dd;
        dd.p = (m16 && !stream_) ? P(lib_, dnn, {}, dnn) : P(lib_, dnn, ac, dnn + ak);
        dd.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(use_hprep ? hprep_ : h_), mtl::Arg::B(ye_),
                   mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(use_hprep ? hs16_ : h_)};
        if (m16) dd.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(h16_), mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        if (stream_)
            for (int c = -1; c < 3; ++c)
                dd.args.push_back(c < 0 ? mtl::Arg::B(st_->smap(), (size_t) l * 512 * 4) : mtl::Arg::B(st_->table()));
        dd.tg[0] = 32 * ds_;
        dd.indirect = &plan_;
        dd.ind_off = (use_dn_sg ? P_ICOLD_DN : P_IDN) * 4;
        push(ds, dd);
        if (use_dn_sg) {
            mtl::Dispatch dh = dd;
            const std::string dnn_hot = "moe_down_sg_" + std::to_string(td.type);
            dh.p = P(lib_, dnn_hot, ac, dnn_hot + ak);
            dh.tg[0] = 128;
            dh.ind_off = P_IHOT_DN * 4;
            nb_ = true;
            push(ds, dh);
        }
        }
    }
    if (!sx_on_) {
        GlueArgs a{N, (uint32_t) ntok, N, TOPK};
        mtl::Dispatch d;
        d.p = P(lib_, k_comb(), {}, k_comb());
        d.args = {mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(bo_), mtl::Arg::V(a)};
        d.grid[0] = (ntok * N + 255) / 256;
        d.tg[0] = 256;
        push(ds, d);
    }
    loop_lora(ds, l, kMlp, XF_.b, N, bo_, 0, N, ntok);   // (strata_dual_coda_loop_v1: the MoE input to the MoE output)
    if (taps_on_ && !tap_block_input_ && tap_slot_[l] >= 0 && loop_tap_here(l)) tap_dispatch(ds, l, R_, bo_, inj_[cur_inj_], tap_dec_, ntok);   // DFlash2: the layers completed output (dflash2.inc)
#if defined(STRATA_Q4_LITE)
    if (strata::kernels::cvec().covers(l)) {
        cvec_dispatch(ds, lib_, "", l, R_, bo_, inj_[cur_inj_], ntok, true);
        r_live_ = true;
    }
#endif
}

namespace {
float bf16f(uint16_t h) { uint32_t i = (uint32_t) h << 16; float f; std::memcpy(&f, &i, 4); return f; }
// ple.cu's gnorm_kernel: per stream, the squares rounded in f32, summed in double
void gnorm(const float* x, const float* w, float* y, int n_embd, int hc, float eps) {
    for (int c = 0; c < hc; ++c) {
        const float* xc = x + (size_t) c * n_embd;
        double acc = 0.0;
        for (int d = 0; d < n_embd; ++d) { const float sq = xc[d] * xc[d]; acc += (double) sq; }
        const float mean = (float) (acc / (double) n_embd);
        const float scale = 1.0f / std::sqrt(mean + eps);
        for (int d = 0; d < n_embd; ++d) y[(size_t) c * n_embd + d] = xc[d] * scale * w[(size_t) c * n_embd + d];
    }
}
}  // namespace

// The PLE block (ple.hpp) for the window's T rows on the CPU, after layer 0 (its pending write applied to R): R +=
// gated + silu(conv); the normalized rows go to last_norm_ (the history advances at commit).
void Window::ple_cpu(int Tn) {
    using namespace strata::kernels;
    const int hc_dim = NG_HC_DIM;
    const float* nkey = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_key.weight").offset);
    const float* nqry = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_query.weight").offset);
    const float* nconv = (const float*) ((const uint8_t*) W_.ptr + T("blk.1.ple_norm_conv.weight").offset);
    const uint16_t* kw = kw_host();
    std::vector<float> key(hc_dim), query(hc_dim), gated(hc_dim), norm(hc_dim), hist = ple_hist_;
    for (int t = 0; t < Tn; ++t) {
        float* hidden = R_.as<float>() + (size_t) t * HC * N;
        gnorm(pkey_.as<float>() + (size_t) t * hc_dim, nkey, key.data(), N, HC, NG_RMS_EPS);
        gnorm(hidden, nqry, query.data(), N, HC, NG_RMS_EPS);
        const float* value = pval_.as<float>() + (size_t) t * N;
        float gate[HC];
        const float inv_sqrt_n = 1.0f / std::sqrt((float) N);
        for (int c = 0; c < HC; ++c) {
            double acc = 0.0;
            for (int d = 0; d < N; ++d) acc += (double) (key[(size_t) c * N + d] * query[(size_t) c * N + d]);
            const float s = (float) acc * inv_sqrt_n;
            const float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            const float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            gate[c] = 1.0f / (1.0f + std::exp(-(sgn * mag)));
        }
        for (int i = 0; i < hc_dim; ++i) gated[(size_t) i] = value[i % N] * gate[i / N];
        gnorm(gated.data(), nconv, norm.data(), N, HC, NG_RMS_EPS);
        for (int c = 0; c < hc_dim; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < PLE_CONV_KERNEL; ++k) {
                const int row = NG_HIST - (PLE_CONV_KERNEL - 1 - k) * NGRAM_SIZE;
                const float v = row == NG_HIST ? norm[(size_t) c] : hist[(size_t) row + (size_t) NG_HIST * c];
                acc += ref::f16_to_f32(kw[k + PLE_CONV_KERNEL * c]) * v;
            }
            const float conv = acc / (1.0f + std::exp(-acc));
            hidden[c] = hidden[c] + gated[(size_t) c] + conv;
        }
        std::memcpy(last_norm_.data() + (size_t) t * hc_dim, norm.data(), (size_t) hc_dim * 4);
        // the next row of this window sees this one in its history
        for (int c = 0; c < hc_dim; ++c) {
            float* col = hist.data() + (size_t) c * NG_HIST;
            for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
            col[NG_HIST - 1] = norm[(size_t) c];
        }
    }
}

bool Window::run(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err) {
    mtp_src_ = nullptr;
    g_ran_at = now_ms();
    // a token boundary (the last window waited for its command buffer): a grow read beside the decode lands here, then
    // the serve loop's arena rules run (generate.cpp, set_token_hook)
    if (stream_ && st_ && st_->ready()) {
        const bool grew = st_->grow_commit() > 0;
        if (g_token_hook) g_token_hook(grew);
    }
    if (Tn < 1 || Tn > MAXT || (head && Tn > max_t_)) { err = "metal window: window size out of range"; return false; }
    if (pos0 < 0 || pos0 >= max_cells_ - Tn - 1) { err = "metal window: the window runs past the context"; return false; }
    loop_flags(tokens, Tn, pos0);   // (the dual-coda loop: the rows' after-</think> flags; nothing otherwise)
    const double t0 = now_ms();
    // ---- the embeddings (CPU dequant of the token rows straight into the shared buffer), broadcast to the streams
#if defined(STRATA_Q4_LITE)
    for (int t = 0; t < Tn; ++t) {
        float* r = R_.as<float>() + (size_t) t * HC * N;
        if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
        else dequant_embd_row(tokens[t], r);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
#else
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    for (int t = 0; t < Tn; ++t) {
        float* r = R_.as<float>() + (size_t) t * HC * N;
        if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
        else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
        for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
    }
#endif
    // ---- the PLE rows (the table read is the shared host code's), projected on the GPU
    if (ple_on_) {
        strata::core::SessionState& ss = *ss_;
        uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < Tn; ++t) {
            if (rows_) {
                if (t == 0 || rows_set_[t] != rows_set_[t - 1]) {
                    prev[0] = rows_ss_[t]->ple_prev[0];
                    prev[1] = rows_ss_[t]->ple_prev[1];
                }
            }
            strata::kernels::ngram_rows(&tokens[t], prev, 1, main_ss_->ple.consts, rows + t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!main_ss_->ple.table->gather_batch(rows, (size_t) Tn, emb_.as<float>(), err)) return false;
    }
    tp_pre_ = now_ms();
    const bool sel = !(fuse_ && pos0 + Tn <= G_BUD);
    {   // the split selection pays past ~256K cells (qsa_select_bench: 116K 0.041 -> 0.10 ms, 915K 0.25 -> 0.18 a row);
        // STRATA_METAL_TOPK_SPLIT=0 never, STRATA_METAL_TOPK_SPLIT_MIN=cells the threshold.  Part of the cached window's key.
        static const bool on = !(std::getenv("STRATA_METAL_TOPK_SPLIT") && std::string(std::getenv("STRATA_METAL_TOPK_SPLIT")) == "0");
        static const int64_t min_cells = std::getenv("STRATA_METAL_TOPK_SPLIT_MIN") ? std::atoll(std::getenv("STRATA_METAL_TOPK_SPLIT_MIN")) : 262144;
        tk_split_now_ = on && sel && !rows_ && pos0 + Tn > min_cells;
    }
    if (sel) qdirty_ = true;
    else if (qdirty_) {
        for (int t = 0; t < MAXT; ++t)
            for (int c = 0; c < G_BUD; ++c) qids_.as<int>()[t * G_BUD + c] = c;
        qdirty_ = false;
    }
    static const bool nfc_env = std::getenv("STRATA_METAL_NFCHECK") != nullptr;
    static const bool trace_env = std::getenv("STRATA_METAL_TRACE") != nullptr;
#if defined(STRATA_Q4_LITE)
    samp_done_in_cb_ = false;
    static const bool same_cb_samp_env = !(std::getenv("STRATA_METAL_SAME_CB_SAMP") && std::string(std::getenv("STRATA_METAL_SAME_CB_SAMP")) == "0");
    const bool same_cb_samp = same_cb_samp_env && head && !rows_ && samp_on_ && token_mask == nullptr && (int64_t) n_vocab_ <= 64 * 4096;
    SampArgs sa{};
    if (same_cb_samp && !samp_prepare(Tn, samp_, samp_hist_, samp_hist_len_, sa, err)) return false;
#endif
    const bool use_vhead = head && vhead_on_ && Tn >= 3 && !(rows_ ? rows_need_logits_ : samp_on_) &&
                           token_mask == nullptr && !nfc_env && !trace_env && logpos_ == nullptr;
    last_vhead_ = use_vhead;
#if defined(STRATA_Q4_LITE)
    const int key = (rows_ ? 1000000 + (((Tn * 2 + (head ? 1 : 0)) * 2 + (sel ? 1 : 0)) * 2 + (rows_multi_ ? 1 : 0)) * 65
                                + (rows_multi_ ? rows_ng_ : 0) + (int) (pend_fold_ * 100000)
                           : (((((((Tn * 2 + (head ? 1 : 0)) * 2 + hp_) * (MAXT + 1)) + pend_fold_) * 2 + (sel ? 1 : 0)) * 2 +
                                 (mrope_on() ? 1 : 0)) * 2 + (tk_split_now_ ? 1 : 0)) * 2 + (same_cb_samp ? 1 : 0))
                    + (use_vhead ? 50000000 : 0);
#else
    const int key = (rows_ ? 1000000 + (((Tn * 2 + (head ? 1 : 0)) * 2 + (sel ? 1 : 0)) * 2 + (rows_multi_ ? 1 : 0)) * 65
                                + (rows_multi_ ? rows_ng_ : 0) + (int) (pend_fold_ * 100000)
                           : ((((((Tn * 2 + (head ? 1 : 0)) * 2 + hp_) * (MAXT + 1)) + pend_fold_) * 2 + (sel ? 1 : 0)) * 2 +
                                 (mrope_on() ? 1 : 0)) * 2 + (tk_split_now_ ? 1 : 0))
                    + (use_vhead ? 50000000 : 0);
#endif
    mrope_sync(pos0, Tn);
    const int fold_n = pend_fold_;
    pend_fold_ = 0;
    win_head_ = head;
#if defined(STRATA_Q4_LITE)
    if (strata::kernels::cvec().loaded() && !cvec_sync(err)) return false;
#endif
    auto hit = wcache_.find(key);
    if (hit != wcache_.end()) {
        // the same window shape: only the positions change (QSA's cells, the score grid)
        Cached& c = hit->second;
        for (const auto& [i, kind] : c.qsa) {
            mtl::Dispatch& d = c.ds[(size_t) i];
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) (kind == 1 ? MAXT : Tn), eps_};
            // the QsaArgs: the dispatch's last inline argument (qsa_prep has the M-RoPE table bound after it)
            mtl::Arg* qa = nullptr;
            for (auto& g : d.args)
                if (!g.bytes.empty()) qa = &g;
            std::memcpy(qa->bytes.data(), &a, sizeof a);
            if (kind == 2) d.grid[0] = (uint32_t) (((pos0 + Tn) / 4 + 1 + 7) / 8);
        }
#if defined(STRATA_Q4_LITE)
        if (same_cb_samp && c.samp_idx >= 0) {
            mtl::Dispatch& d1 = c.ds[(size_t) c.samp_idx];
            mtl::Dispatch& d2 = c.ds[(size_t) c.samp_idx + 1];
            d1.args[1] = mtl::Arg::B(sbias_);
            d1.args[2] = mtl::Arg::B(shist_);
            std::memcpy(d1.args[5].bytes.data(), &sa, sizeof sa);
            std::memcpy(d2.args[3].bytes.data(), &sa, sizeof sa);
        }
#endif
        seg_T_ = Tn;
        if (!rows_ && Tn > 1) {
        solo_pos0_ = pos0;
        const size_t nq = tail_.size();
        const size_t tail_floats = TAIL_B / sizeof(float);
        solo_tail_snap_.resize(nq * tail_floats);
        for (size_t qi = 0; qi < nq; ++qi)
            std::memcpy(solo_tail_snap_.data() + qi * tail_floats, tail_[qi].ptr, TAIL_B);
    } else if (!rows_) {
        solo_tail_snap_.clear();
    }
    const double r0 = now_ms();
        last_gpu_ms_ = 1000.0 * run_ds(c);
#if defined(STRATA_Q4_LITE)
        if (same_cb_samp) { samp_done_in_cb_ = true; ++samp_windows_; ++same_cb_samp_hits_; }
#endif
        {
            static const int kt = std::getenv("STRATA_METAL_KPROF") ? std::atoi(std::getenv("STRATA_METAL_KPROF")) : 0;
            static int seen = 0;
            if (kt == Tn && head && ++seen == 20 && !stream_) kprof(c.ds, Tn);
            static const int st = std::getenv("STRATA_METAL_STEPPROF") ? std::atoi(std::getenv("STRATA_METAL_STEPPROF")) : 0;
            static int seen2 = 0;
            static const int st_at = std::getenv("STRATA_METAL_STEPPROF_AT") ? std::atoi(std::getenv("STRATA_METAL_STEPPROF_AT")) : 20;
            if (st == Tn && head && ++seen2 == st_at && !stream_) stepprof(c.ds, Tn);
#ifdef STRATA_METAL_DEV_TOOLS
            static const int ns = std::getenv("STRATA_METAL_NANSCAN") ? std::atoi(std::getenv("STRATA_METAL_NANSCAN")) : 0;
            static int seen3 = 0;
            if (ns == Tn && ++seen3 == 1 && !stream_) nanscan(c.ds, Tn, tokens);
#endif
        }
        tp_rg_ = now_ms() - r0;
        last_n_disp_ = (int) c.ds.size();
        return rows_ ? finish_rows(Tn, tokens, head, out, t0) : finish(Tn, tokens, pos0, head, out, t0);
    }
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;
    if (!stream_) resident_purge();
    Cached& cw = wcache_[key];
    rec_ = &cw.qsa;
    f16_enc_ = metal_f16() && head && !rows_;   // decode head windows only; stream MoE kernels keep their FP32 path
#if defined(STRATA_Q4_LITE)
    static const int split_env = [] {
        const char* e = std::getenv("STRATA_METAL_MOE_SPLIT");
        if (!e || !*e) return -1;
        return std::atoi(e) != 0 ? 1 : 0;
    }();
    const bool use_split = stream_ && !sx_on_ && !lp_ && !had_on_ &&
                           ((split_env == 1 && (!kqp_metal_on_ || Tn < 8)) || (split_env < 0 && !kqp_metal_on_));
#else
    static const bool split_env = [] {
        const char* e = std::getenv("STRATA_METAL_MOE_SPLIT");
        return !(e && std::string(e) == "0");
    }();
    const bool use_split = stream_ && split_env && !kqp_metal_on_ && !sx_on_ && !lp_ && !had_on_;
#endif
    cw.split_moe = use_split;
    build_split_moe_ = use_split;
#if defined(STRATA_Q4_LITE)
    cuts_ = (stream_ || sx_stream_) ? &cw.cuts : nullptr;
    waits_ = use_split ? &cw.waits : nullptr;
    cut_l_ = ((stream_ && (lp_ || use_split)) || (sx_stream_ && lp_)) ? &cw.cut_l : nullptr;
#else
    cuts_ = stream_ ? &cw.cuts : nullptr;
    waits_ = use_split ? &cw.waits : nullptr;
    cut_l_ = stream_ && (lp_ || use_split) ? &cw.cut_l : nullptr;
#endif
    cut_gx_gu_ = use_split ? &cw.cut_gx_gu : nullptr;
    cut_gx_dn_ = use_split ? &cw.cut_gx_dn : nullptr;
    std::vector<mtl::Dispatch>& ds = cw.ds;
    nb_ = false;
    if (fold_n > 0) fold(ds, fold_n, 1 - hp_);   // the last window's commit (hp_ already turned)
    if (ple_on_) {
        xprep(ds, emb_, XE_, N);
        gemv(ds, T("blk.1.ple_key.weight"), XE_, pkey_, G_HCD, Tn);
        nb_ = true;
        gemv(ds, T("blk.1.ple_value.weight"), XE_, pval_, N, Tn);
    }
    cur_inj_ = 0;
    layer(ds, 0, Tn, pos0);
    if (ple_on_) {
        // layer 0's FFN write applied to R (gr_norm with apply writes R back; its xn is not used)
        const gguf::Tensor& tn = T("blk.1.hc_attn_norm.weight");
        GrArgs a{N, HC, LR, (uint32_t) Tn, 1u, eps_};
        mtl::Dispatch d1;
        d1.p = P(lib_, k_norm(), {}, k_norm());
        d1.args = {mtl::Arg::B(R_), mtl::Arg::B(bo_), mtl::Arg::B(inj_[cur_inj_]), mtl::Arg::B(W_, tn.offset), mtl::Arg::B(xn_),
                   mtl::Arg::V(a)};
        d1.grid[0] = HC;
        d1.grid[1] = Tn;
        d1.tg[0] = 256;
        push(ds, d1);
        // the PLE block on the GPU (msl/ple.metal): norms, gate, conv, the residual update
        struct PleArgs { uint32_t n_embd, hc; float eps; } pa{N, HC, strata::kernels::NG_RMS_EPS};
        auto off = [&](const char* n) { return T(n).offset; };
        mtl::Dispatch g1, g2, g3, g4;
        g1.p = P(lple_, "ple_gnorm", {}, "ple_gnorm");
        g1.args = {mtl::Arg::B(pkey_), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")), mtl::Arg::B(keyn_), mtl::Arg::V(pa)};
        g1.grid[0] = HC; g1.grid[1] = Tn; g1.tg[0] = 256;
        push(ds, g1);
        g2.p = g1.p;
        g2.args = {mtl::Arg::B(R_), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")), mtl::Arg::B(qn_), mtl::Arg::V(pa)};
        g2.grid[0] = HC; g2.grid[1] = Tn; g2.tg[0] = 256;
        nb_ = true;   // beside the key norm
        push(ds, g2);
        g3.p = P(lple_, "ple_gate_norm", {}, "ple_gate_norm");
        g3.args = {mtl::Arg::B(keyn_), mtl::Arg::B(qn_), mtl::Arg::B(pval_), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
                   mtl::Arg::B(gated_), mtl::Arg::B(normW_), mtl::Arg::V(pa)};
        g3.grid[0] = HC; g3.grid[1] = Tn; g3.tg[0] = 256;
        push(ds, g3);
        const bool ple_gpu_shift = rows_ && kqp_metal_on_ && !rows_multi_;
        g4.p = rows_ ? (ple_gpu_shift ? P(lple_, "ple_conv_add", mtl::Constants().b(32, true).b(33, true), "ple_conv_add#rows#shift")
                                      : P(lple_, "ple_conv_add", mtl::Constants().b(32, true), "ple_conv_add#rows"))
                     : P(lple_, "ple_conv_add", {}, "ple_conv_add");
        g4.args = {mtl::Arg::B(rows_ ? pleBig_ : pleHist_), mtl::Arg::B(normW_), kw_arg(),
                   mtl::Arg::B(gated_), mtl::Arg::B(R_), mtl::Arg::V(pa)};
        if (rows_) g4.args.push_back(mtl::Arg::B(rinfo_));
        g4.grid[0] = HC * N / 256; g4.grid[1] = Tn; g4.tg[0] = 256;
        push(ds, g4);
    }
    loop_layers(ds, Tn, pos0);   // layers 1..NL-1 (the looped core visited T times when --loop-adapter)
    // ---- the final mixer and the head
#if defined(STRATA_Q4_LITE)
    gr_read(ds, "output_hc", !r_live_, XA_, true, Tn);
    r_live_ = false;
#else
    gr_read(ds, "output_hc", true, XA_, true, Tn);
#endif
    if (head && use_vhead) {
        vhead_encode(ds, Tn);
    } else if (head) {
        gemv(ds, T("output.weight"), XA_, lm_, (size_t) n_vocab_, Tn);
#if defined(STRATA_Q4_LITE)
        if (same_cb_samp) {
            cw.samp_idx = (int) ds.size();
            mtl::Dispatch d1, d2;
            d1.p = P(lsmp_, "samp_part", {}, "samp_part");
            d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(sbias_), mtl::Arg::B(shist_), mtl::Arg::B(scv_), mtl::Arg::B(sci_), mtl::Arg::V(sa)};
            d1.grid[0] = 64u;
            d1.grid[1] = (uint32_t) Tn;
            d1.tg[0] = 256;
            push(ds, d1);
            d2.p = P(lsmp_, "samp_pick", {}, "samp_pick");
            d2.args = {mtl::Arg::B(scv_), mtl::Arg::B(sci_), mtl::Arg::B(tokout_), mtl::Arg::V(sa)};
            d2.grid[0] = (uint32_t) Tn;
            d2.tg[0] = 256;
            push(ds, d2);
        } else {
            ArgArgs a{(uint32_t) n_vocab_, 120};
            mtl::Dispatch d1, d2;
            d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
            d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
            d1.grid[0] = 120;
            d1.grid[1] = Tn;
            d1.tg[0] = 256;
            push(ds, d1);
            d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
            d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
            d2.grid[0] = Tn;
            d2.tg[0] = 256;
            push(ds, d2);
        }
#else
        ArgArgs a{(uint32_t) n_vocab_, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120;
        d1.grid[1] = Tn;
        d1.tg[0] = 256;
        push(ds, d1);
        d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.grid[0] = Tn;
        d2.tg[0] = 256;
        push(ds, d2);
#endif
    }
    rec_ = nullptr;
    f16_enc_ = false;
    cuts_ = nullptr;
    waits_ = nullptr;
    cut_l_ = nullptr;
    cut_gx_gu_ = nullptr;
    cut_gx_dn_ = nullptr;
    build_split_moe_ = false;
    seg_T_ = Tn;
    if (!rows_ && Tn > 1) {
        solo_pos0_ = pos0;
        const size_t nq = tail_.size();
        const size_t tail_floats = TAIL_B / sizeof(float);
        solo_tail_snap_.resize(nq * tail_floats);
        for (size_t qi = 0; qi < nq; ++qi)
            std::memcpy(solo_tail_snap_.data() + qi * tail_floats, tail_[qi].ptr, TAIL_B);
    } else if (!rows_) {
        solo_tail_snap_.clear();
    }
    const double r0 = now_ms();
    last_gpu_ms_ = 1000.0 * run_ds(cw);
#if defined(STRATA_Q4_LITE)
    if (same_cb_samp) {
        samp_done_in_cb_ = true;
        ++samp_windows_;
        if (++same_cb_samp_hits_ == 1)
            std::fprintf(stderr, "strata metal: SAME_CB_SAMP fused decode+sample CB active (#10795)\n");
    }
#endif
    tp_rg_ = now_ms() - r0;
    last_n_disp_ = (int) ds.size();
    return rows_ ? finish_rows(Tn, tokens, head, out, t0) : finish(Tn, tokens, pos0, head, out, t0);
}

bool Window::run_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool head) {
    if (S < 1 || S > MAXT || S > max_t_) { err = "metal window: batch window size out of range"; return false; }
    if (mrope_on() && mropeBig_.bytes == 0) { err = "metal window: batch rows without the slots' M-RoPE tables"; return false; }
    if (active_ != 0) activate(0);
    uint32_t* ri = rinfo_.as<uint32_t>() + 8;
    int64_t maxpos = 0;
    bool multi = false;
    int ng = 0;
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots()) { err = "metal window: a batch row names a slot that does not exist"; return false; }
        if (pos[t] < 0 || pos[t] >= max_cells_ - 2) { err = "metal window: batch row position out of range"; return false; }
        if (t > 0 && rows[t] == rows[t - 1]) {
            if (!kqp_metal_on_) { err = "metal window: two rows of one batch window are the same slot"; return false; }
            if (pos[t] != pos[t - 1] + 1) { err = "metal window: repeated slot positions must be consecutive"; return false; }
            multi = true;
            ++rows_grp_[ng - 1].n_rows;
        } else {
            for (int u = 0; u < t; ++u)
                if (rows[u] == rows[t]) { err = "metal window: non-contiguous duplicate slot in batch window"; return false; }
            rows_grp_[ng++] = {rows[t], rows[t] + 1, t, 1, pos[t]};
        }
        const int set = rows[t] + 1;
        const int loc = t - rows_grp_[ng - 1].row0;
        rows_ss_[t] = sets_[(size_t) set]->ss;
        rows_set_[t] = set;
        ri[4 * t] = (uint32_t) set;
        ri[4 * t + 1] = (uint32_t) pos[t];
        ri[4 * t + 2] = (uint32_t) sets_[(size_t) set]->hp | ((uint32_t) loc << 8);
        ri[4 * t + 3] = mrope_on() ? (uint32_t) ((size_t) set * st_mrope_ / 4) : 0;   // its own M-RoPE table, in ints
        maxpos = std::max<int64_t>(maxpos, pos[t]);
    }
    rows_multi_ = multi;
    rows_ng_ = ng;
    if (multi) {
        uint32_t* gi = ginfo_.as<uint32_t>();
        for (int g = 0; g < ng; ++g) {
            gi[4 * g + 0] = (uint32_t) rows_grp_[g].set;
            gi[4 * g + 1] = (uint32_t) rows_grp_[g].row0;
            gi[4 * g + 2] = (uint32_t) sets_[(size_t) rows_grp_[g].set]->hp;
            gi[4 * g + 3] = (uint32_t) rows_grp_[g].n_rows;
        }
        // Snapshot QSA indexer raw tails for any multi-row group so rejected drafts can never corrupt pre-window cells
        const size_t nq = tail_.size();
        const size_t tail_floats = TAIL_B / sizeof(float);
        rows_tail_snap_.resize((size_t) ng * nq * tail_floats);
        for (int g = 0; g < ng; ++g) {
            if (rows_grp_[g].n_rows <= 1) continue;
            SeqSet& s = *sets_[(size_t) rows_grp_[g].set];
            for (size_t qi = 0; qi < nq; ++qi)
                std::memcpy(rows_tail_snap_.data() + ((size_t) g * nq + qi) * tail_floats, s.tail[qi].ptr, TAIL_B);
        }
    }
    rows_ = true;
    rows_n_ = S;
    const bool ok = run(S, tokens, maxpos, head, out, err);
    rows_ = false;
    return ok;
}

// the end of a window of batch slots: the picks, and each slot's commit (a one-token step committed its row: the other history
// parity is the committed one; the PLE history takes the row's normalized values; the session's token pair advances).
// Multi-row batch windows (rows_multi_) defer state commits to commit_slot_prefixes().
bool Window::finish_rows(int Tn, const int32_t* tokens, bool head, int32_t* out, double t0) {
    ++win_n_[Tn];
    const double t1_pre = now_ms();
    win_gpu_[Tn] += last_gpu_ms_;
    if (out != nullptr)
        for (int t = 0; t < Tn; ++t) out[t] = head ? tokout_.as<int32_t>()[t] : -1;
    last_head_T_ = head ? Tn : 0;
    lm_valid_ = head && !last_vhead_;
    lm_rows_ = lm_valid_ ? Tn : 0;
    head_rows_ = lm_valid_ ? Tn : 0;   // the batch window's head wrote Tn logits rows (the #879 scan reads them)
    if (head && last_vhead_) {
        const uint32_t* xb = vh_xbad_.as<uint32_t>();
        bool any_bad = false;
        for (int t = 0; t < Tn; ++t) if (xb[t]) { any_bad = true; break; }
        if (any_bad) materialize_lm(Tn);
    }
    if (rows_multi_) {
        for (int t = 0; t < Tn; ++t) rows_tok_[t] = tokens[t];
    } else {
        const bool ple_shifted_gpu = kqp_metal_on_;
        for (int t = 0; t < Tn; ++t) {
            SeqSet& s = *sets_[(size_t) rows_set_[t]];
            s.hp = 1 - s.hp;
            if (ple_on_ && !ple_shifted_gpu) {
                const float* norm = normW_.as<float>() + (size_t) t * strata::kernels::NG_HC_DIM;
                for (int c = 0; c < strata::kernels::NG_HC_DIM; ++c) {
                    float* col = s.pleHist.as<float>() + (size_t) c * strata::kernels::NG_HIST;
                    for (int r = 0; r + 1 < strata::kernels::NG_HIST; ++r) col[r] = col[r + 1];
                    col[strata::kernels::NG_HIST - 1] = norm[c];
                }
            }
            s.ss->ple_prev[0] = s.ss->ple_prev[1];
            s.ss->ple_prev[1] = tokens[t];
        }
    }
    const double t_end = now_ms();
    win_ms_[Tn] += t_end - t0;
    static const bool prof = std::getenv("STRATA_METAL_PROFILE") != nullptr;
    if (prof) {
        Prof& x = prof_[Tn * 2 + (head ? 1 : 0)];
        ++x.n; x.pre += tp_pre_ - t0; x.rg += tp_rg_; x.gpu += last_gpu_ms_; x.fin += t_end - t1_pre;
        x.all += t_end - t0;
        static int nprof = 0;
        if (++nprof % 100 == 0) print_prof(true);
    }
    return true;
}

bool Window::commit_slot_prefixes(const int* keep, std::string& err) {
    if (!rows_multi_) return true;   // single-row batch window already self-committed
    if (active_ != 0) activate(0);
    const int ng = rows_ng_;
    uint32_t* gi_buf = ginfo_.as<uint32_t>();
    const size_t nq = tail_.size();
    for (int g = 0; g < ng; ++g) {
        const RowGrp& rg = rows_grp_[g];
        const int kp = keep[rg.slot];
        if (kp < 1 || kp > rg.n_rows) { err = "metal window: commit_slot_prefixes keep out of range"; return false; }
        gi_buf[4 * g + 0] = (uint32_t) rg.set;
        gi_buf[4 * g + 1] = (uint32_t) rg.row0;
        gi_buf[4 * g + 2] = (uint32_t) sets_[(size_t) rg.set]->hp;
        gi_buf[4 * g + 3] = (uint32_t) kp;
        if (rg.n_rows > 1 && kp < rg.n_rows) {
            SeqSet& s = *sets_[(size_t) rg.set];
            const size_t tail_floats = TAIL_B / sizeof(float);
            for (size_t qi = 0; qi < nq; ++qi) {
                float* dst = s.tail[qi].as<float>();
                std::memcpy(dst, rows_tail_snap_.data() + ((size_t) g * nq + qi) * tail_floats, TAIL_B);
                const float* ik = ikrL_.as<float>() + qi * MAXT * G_ID;
                for (int r = 0; r < kp; ++r) {
                    const uint32_t cell = (uint32_t) (rg.pos0 + r);
                    std::memcpy(dst + (size_t) (cell & 31u) * G_ID, ik + (size_t) (rg.row0 + r) * G_ID, (size_t) G_ID * 4);
                }
            }
        }
    }
    std::vector<mtl::Dispatch> ds;
    nb_ = false;
    for (const auto& [gi, l] : gdn_slots()) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const size_t o_qkv = (size_t) gi * MAXT * G_CONV * 4, o_ab = (size_t) gi * MAXT * G_HV * 4,
                     o_z = (size_t) gi * MAXT * G_ZV * 4;
        GdnArgs ar{G_HK, G_HV, G_CONV, 1u, eps_, 0u};
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, 1).b(31, true).b(34, true), "gdn_step#grp");
        d.args = {mtl::Arg::B(gstBig_[(size_t) gi]), mtl::Arg::B(hbBig_[(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                  mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                  mtl::Arg::B(ydump_), mtl::Arg::V(ar), mtl::Arg::B(hbBig_[(size_t) gi]),
                  mtl::Arg::B(rinfo_), mtl::Arg::B(ginfo_)};
        d.grid[0] = G_HV;
        d.grid[1] = (uint32_t) ng;
        d.tg[0] = 512;
        push(ds, d);
        nb_ = true;   // all GDN layers are independent: run concurrently in one command buffer
    }
    if (ple_on_) {
        struct PleArgs { uint32_t n_embd, hc; float eps; } pa{N, HC, strata::kernels::NG_RMS_EPS};
        mtl::Dispatch p;
        p.p = P(lple_, "ple_commit_grp", {}, "ple_commit_grp");
        p.args = {mtl::Arg::B(pleBig_), mtl::Arg::B(normW_), mtl::Arg::B(rinfo_), mtl::Arg::B(ginfo_), mtl::Arg::V(pa)};
        p.grid[0] = HC * N / 256;
        p.grid[1] = (uint32_t) ng;
        p.tg[0] = 256;
        push(ds, p);
    }
    cx_->run_graph(ds);
    for (int g = 0; g < ng; ++g) {
        const RowGrp& rg = rows_grp_[g];
        const int kp = keep[rg.slot];
        SeqSet& s = *sets_[(size_t) rg.set];
        s.hp = 1 - s.hp;
        for (int r = 0; r < kp; ++r) {
            s.ss->ple_prev[0] = s.ss->ple_prev[1];
            s.ss->ple_prev[1] = rows_tok_[rg.row0 + r];
        }
    }
    rows_multi_ = false;
    return true;
}

double Window::run_ds(Cached& c) {
#if defined(STRATA_Q4_LITE)
    if (!stream_ && !sx_stream_) return cx_->run_graph(c.ds);
    if (st_ && st_->complete()) {
        st_->note_window();
        if (++zero_cut_windows_ == 1)
            std::fprintf(stderr, "strata metal: stream complete(): single-CB zero-cut decode active (#10795)\n");
        return cx_->run_graph(c.ds);
    }
    run_cut_l_ = c.cut_l.empty() ? nullptr : &c.cut_l;
    run_split_moe_ = c.split_moe;
    run_cut_gx_gu_ = c.split_moe ? &c.cut_gx_gu : nullptr;
    run_cut_gx_dn_ = c.split_moe ? &c.cut_gx_dn : nullptr;
    double r = 0.0;
    if (st_ && st_->holding()) {
        st_->hold();
        turn_cuts_.clear();
        turn_waits_.clear();
        turn_layer_.clear();
        for (size_t s = 0; s < c.cuts.size(); ++s) {
            const int l = c.split_moe ? (c.cut_l[s] >> 1)
                                      : (c.cut_l.empty() ? (int) s : c.cut_l[s]);
            if (!st_->skip(l)) {
                turn_cuts_.push_back(c.cuts[s]);
                if (c.split_moe) turn_waits_.push_back(c.waits[s]);
                turn_layer_.push_back((int) s);
            }
        }
        if (st_->skip(0)) st_->note_window();
        if (turn_cuts_.size() < c.cuts.size()) {
            if (turn_cuts_.empty()) {
                r = cx_->run_graph(c.ds);
            } else if (c.split_moe) {
                r = cx_->run_graph_seg(c.ds, turn_cuts_, turn_waits_, [](void* u, int s) {
                    Window* w = (Window*) u;
                    w->at_cut(w->turn_layer_[(size_t) s]);
                }, this);
            } else {
                r = cx_->run_graph_seg(c.ds, turn_cuts_, [](void* u, int s) {
                    Window* w = (Window*) u;
                    w->at_cut(w->turn_layer_[(size_t) s]);
                }, this);
            }
        } else {
            r = c.split_moe
                ? cx_->run_graph_seg(c.ds, c.cuts, c.waits, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this)
                : cx_->run_graph_seg(c.ds, c.cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
        }
    } else {
        r = c.split_moe
            ? cx_->run_graph_seg(c.ds, c.cuts, c.waits, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this)
            : cx_->run_graph_seg(c.ds, c.cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
    }
    run_cut_l_ = nullptr;
    run_split_moe_ = false;
    run_cut_gx_gu_ = nullptr;
    run_cut_gx_dn_ = nullptr;
    return r;
#else
    if (!stream_) return cx_->run_graph(c.ds);
    run_cut_l_ = c.cut_l.empty() ? nullptr : &c.cut_l;
    run_split_moe_ = c.split_moe;
    run_cut_gx_gu_ = c.split_moe ? &c.cut_gx_gu : nullptr;
    run_cut_gx_dn_ = c.split_moe ? &c.cut_gx_dn : nullptr;
    const double r = c.split_moe
        ? cx_->run_graph_seg(c.ds, c.cuts, c.waits, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this)
        : cx_->run_graph_seg(c.ds, c.cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
    run_cut_l_ = nullptr;
    run_split_moe_ = false;
    run_cut_gx_gu_ = nullptr;
    run_cut_gx_dn_ = nullptr;
    return r;
    return run_segs(c.ds, c.cuts);
#endif
}

// every expert in the arena (complete()): no host turn; otherwise a host turn only at the layers not held whole (cut s
// is layer s's turn)
double Window::run_segs(const std::vector<mtl::Dispatch>& ds, const std::vector<int>& cuts) {
    if (st_ && st_->complete()) return cx_->run_graph(ds);
    if (st_ && st_->holding()) {
        st_->hold();
        turn_cuts_.clear();
        turn_layer_.clear();
        for (size_t s = 0; s < cuts.size(); ++s)
            if (!st_->skip((int) s)) { turn_cuts_.push_back(cuts[s]); turn_layer_.push_back((int) s); }
        if (turn_cuts_.size() < cuts.size()) {
            if (turn_cuts_.empty()) return cx_->run_graph(ds);
            return cx_->run_graph_seg(ds, turn_cuts_, [](void* u, int s) {
                Window* w = (Window*) u;
                w->at_cut(w->turn_layer_[(size_t) s]);
            }, this);
        }
    }
    return cx_->run_graph_seg(ds, cuts, [](void* u, int s) { ((Window*) u)->at_cut(s); }, this);
}

namespace {
Window* g_stream_window = nullptr;
std::string g_expert_profile;
std::string g_expert_profile_save;
int g_vram_reserve_mib = 0;
bool g_vram_reserve_given = false;
// What the process holds now, all of it (task_info TASK_VM_INFO): phys_footprint is its anonymous + wired + compressed memory
// (not the clean file pages it only maps), resident_size is the RSS (those pages too).  Bytes; 0 when the call fails.
struct ProcMem {
    double footprint = 0, rss = 0;
};
ProcMem proc_mem() {
    task_vm_info_data_t ti;
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    ProcMem r;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &ti, &cnt) == KERN_SUCCESS) {
        r.footprint = (double) ti.phys_footprint;
        r.rss = (double) ti.resident_size;
    }
    return r;
}
void stream_atexit() {
    if (g_stream_window) {
        g_stream_window->stream_save_profile();
        g_stream_window->stream_report(stderr);
    }
}
}  // namespace

// The arena, once the rest is allocated (the MTP layer loads after init): what the GPU working set and the RAM leave
// with STRATA_METAL_KEEP_FREE_GB kept for macOS (default: 7 GB, or 15% of the RAM when that is more - the M5 Max
// froze with an 89 GB arena and 7 GB left beside a 50 GB n-gram table read through the file cache; arena_budget.h);
// STRATA_METAL_ARENA_GB sets it.
bool Window::stream_arena(std::string& err) {
    uint64_t phys = 0;
    size_t len = sizeof phys;
    sysctlbyname("hw.memsize", &phys, &len, nullptr, 0);
    // STRATA_METAL_PHYS_GB=N (measuring a small Mac on a big one): the arena plan sees N GB of RAM (x1.0737, as a 32 GB Mac reports 34.4) and 0.78 of it as the GPU working set
    double phys_f = (double) phys, ws_cap = 1e30;
    if (const char* e = std::getenv("STRATA_METAL_PHYS_GB")) { phys_f = std::atof(e) * 1.0737418e9; ws_cap = 0.78 * phys_f; phys = (uint64_t) phys_f; }
    const double gb = 1e9;
    double unreleased = 0;   // of the purged copies, what the footprint still counts
    if (!(std::getenv("STRATA_METAL_KEEP_HOST_WEIGHTS") && std::string(std::getenv("STRATA_METAL_KEEP_HOST_WEIGHTS")) == "1")) {
        const double fp0 = proc_mem().footprint, t0 = now_ms();
        const uint64_t g = strata::gpu::purge_device_allocations(32u << 20);
        // macOS takes purged pages back asynchronously; planned before it had, the arena counted them as held (20.4 GB
        // instead of 10.8 on some starts) and the start's fill stopped short
        while (proc_mem().footprint > fp0 - 0.9 * (double) g && now_ms() - t0 < 5000)
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        unreleased = std::max(0.0, proc_mem().footprint - (fp0 - (double) g));
        std::fprintf(stderr, "strata metal stream: %.2f GB of the host code's device weight copies given back (unused by the "
                             "Metal window); the footprint dropped by %.2f GB in %.0f ms\n", g / 1e9,
                     (fp0 - proc_mem().footprint) / 1e9, now_ms() - t0);
    }
    const double used = (double) cx_->allocated();
    // what macOS gives now without paging anything out (arena_avail: free, purgeable, the clean file cache; not other
    // programs' inactive memory, freed only by compressing or swapping it)
    auto avail_now = [&]() -> double {
        vm_statistics64_data_t vs;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &cnt) == KERN_SUCCESS) {
            const double pg = (double) vm_page_size;
#if defined(STRATA_Q4_LITE)
            return (double) mac_available_pages(vs.free_count, vs.purgeable_count, vs.inactive_count,
                                                vs.speculative_count, vs.external_page_count) * pg;
#else
            return arena_avail(vs.free_count * pg, vs.purgeable_count * pg, vs.inactive_count * pg, vs.speculative_count * pg,
                               vs.external_page_count * pg);
#endif
        }
        return (double) phys - (double) cx_->allocated();
    };
    ArenaMem am;   // arena_budget.h: the rule, testable
    am.phys = (double) phys;
    am.working_set = std::min((double) cx_->recommended_working_set(), ws_cap);
    am.allocated = used;
    const ProcMem pm0 = proc_mem();   // everything the process holds, not only the Metal buffers (the old 67% rule missed it)
    am.proc_footprint = pm0.footprint - unreleased;   // purged pages still counted are on their way out
    {   // the file cache macOS keeps before it compresses anonymous memory (a 4-byte count of pages, read into a zeroed 8)
        unsigned long long pages = 0;
        size_t pl = sizeof pages;
        if (sysctlbyname("vm.vm_page_filecache_min", &pages, &pl, nullptr, 0) == 0) am.filecache_min = (double) pages * (double) vm_page_size;
    }
    am.available = avail_now();
    if (main_ss_ && main_ss_->ple.table && main_ss_->ple.table->mode() == strata::kernels::PleIo::Mmap)
        // 192 bytes a row covers IQ4_NL / Q5_1 / Q8_0 (the figure every earlier engine used); a BF16 table has two bytes a value (Qwen4: 256 B a row),
        // so the table's own size counts when it is larger (a 41 GB BF16 table would otherwise be counted as 30.7 GB)
        am.ple_mapped = std::max((double) ss_->ple.table->rows() * 192.0, (double) ss_->ple.table->table_bytes());
    if (const char* e = std::getenv("STRATA_METAL_KEEP_FREE_GB")) am.keep_gb = std::atof(e);
    if (const char* e = std::getenv("STRATA_METAL_ARENA_GB")) am.arena_gb = std::atof(e);
    const bool addback = !(std::getenv("STRATA_METAL_ARENA_ADDBACK") && std::atoi(std::getenv("STRATA_METAL_ARENA_ADDBACK")) == 0);   // 0: the fill counts its own chunk buffers as pressure (the old behaviour; for measuring)
    am.from_avail = std::getenv("STRATA_METAL_ARENA_FROM_AVAIL") && std::atoi(std::getenv("STRATA_METAL_ARENA_FROM_AVAIL")) != 0;   // the old plan for a Mac under 64 GB (arena_budget.h)
    if (const char* e = std::getenv("STRATA_METAL_LEAVE_SHARE")) am.leave_share = std::atof(e);   // for measuring; the default is kLeaveShare
    am.elastic = arena_elastic_on();
    // #11259: honor --vram-reserve-mib (and keep 2 GiB default WindowServer/compositor accelerator headroom on
    // <= 32 GiB unified memory Macs unless --vram-reserve-mib 0 was explicitly requested) so total system IOGPU
    // allocations never hit recommendedMaxWorkingSetSize and trigger WindowServer OOM / screen flicker.
    if (g_vram_reserve_given) {
        am.gpu_reserve = (double) std::max(0, g_vram_reserve_mib) * 1048576.0;
    } else if ((double) phys < kBigMac) {
        am.gpu_reserve = 2.0 * 1073741824.0;
    } else if (g_vram_reserve_mib > 0) {
        am.gpu_reserve = (double) g_vram_reserve_mib * 1048576.0;
    }
    arena_mem_ = am;
    arena_mem_valid_ = true;
    const double keep = arena_keep(am);
    const double avail = am.available;
    double budget = arena_budget(am);
    if (budget < 2 * gb) {
        std::fprintf(stderr, "strata metal stream: only %.1f GB left for the expert arena (the GPU working set %.1f GB, RAM %.1f GB, "
                             "%.1f GB allocated): expect a low hit rate\n", budget / gb, cx_->recommended_working_set() / gb,
                     phys / gb, used / gb);
        budget = std::max(budget, 1.0 * gb);
    }
    std::string prof;
    if (const char* e = std::getenv("STRATA_METAL_EXPERT_PROFILE"); e && *e) prof = e;
    else if (!g_expert_profile.empty()) prof = g_expert_profile;
#if defined(STRATA_Q4_LITE)
    else {
        const char* no_strp = std::getenv("STRATA_NO_STRP_PROFILE");
        const bool strp_ok = !(no_strp && no_strp[0] != '\0' && no_strp[0] != '0');
        const std::string data_dir = strata_metal::resource(nullptr, "data", STRATA_METAL_DATA_DEFAULT);
        const std::string q4_strp = data_dir + "/qwen4_strp_ranks.bin";
        if (strp_ok) {
            if (std::FILE* tf = std::fopen(q4_strp.c_str(), "rb")) {
                std::fclose(tf);
                prof = q4_strp;
            }
        }
        if (prof.empty()) {
            prof = data_dir + "/expert-profile.bin";
        }
    }
#else
    else prof = strata_metal::resource(nullptr, "data", STRATA_METAL_DATA_DEFAULT) + "/expert-profile.bin";
#endif
    if (const char* e = std::getenv("STRATA_METAL_PROFILE_SAVE"); e && *e) profile_save_path_ = e;
    else if (!g_expert_profile_save.empty()) profile_save_path_ = g_expert_profile_save;
    if (const char* e = std::getenv("STRATA_METAL_PROFILE_REPLACE"); e && std::atoi(e) != 0) profile_save_replace_ = true;
    std::fprintf(stderr, "strata metal stream: %.2f GB allocated before the arena (the process holds %.2f GB, %.2f GB resident); "
                         "RAM %.1f GB (%.1f GB available, %.1f GB kept for macOS), GPU working set %.1f GB\n", used / gb,
                 pm0.footprint / gb, pm0.rss / gb, phys / gb, avail / gb, keep / gb, cx_->recommended_working_set() / gb);
    {   // the planned total: arena + the Metal buffers (or the process's own count when it is more) + the n-gram table's
        // reserve, against the cap (arena_budget.h: footprint_cap)
        const FootprintPlan fp = footprint_plan(am, budget);
        std::fprintf(stderr, "strata metal stream: planned resident footprint %.1f GB = arena %.1f + %.1f held before it + %.1f "
                             "reserved for the n-gram table; cap %.1f GB = the lesser of the GPU working set %.1f GB (less %.1f GB reserve) and the RAM "
                             "%.1f GB less %.1f GB left to macOS and its file cache%s\n",
                     fp.total / gb, fp.arena / gb, fp.base / gb, fp.ple / gb, fp.cap / gb, cx_->recommended_working_set() / gb,
                     am.gpu_reserve / gb, phys / gb, (am.phys - fp.cap) / gb,
                     am.arena_gb >= 0 && fp.over() ? " - STRATA_METAL_ARENA_GB is above the cap: kept as set (your choice), but "
                                                     "a Mac that runs short of memory can freeze (watchdog panics seen at 90+ GB "
                                                     "resident of 128)" : "");
    }
    const char* epg = std::getenv("STRATA_METAL_PROMPT_GEMM");
    const bool pg_on = !(epg && std::string(epg) == "0") && !sx_on_;   // (a native pack's prompt takes the resident chain: prompt_run_rows)
    bool minimal = false;   // the arena's least layout (the min slots) is not shrunk further: it goes ahead, filled in steps
    for (int tries = 0;; ++tries) {
        const double planned = budget;
        std::function<uint64_t()> recheck = [&]() -> uint64_t { return (uint64_t) arena_shrink(am, planned, avail_now()); };
        if (st_->make_arena(*cx_, (uint64_t) budget, prof, pg_on ? (nexp_ + 64) : 64, err, minimal ? std::function<uint64_t()>() : recheck,
                            [&](uint64_t step) { return arena_grow(am, avail_now(), (double) step, addback ? (double) st_->arena_unfilled() : 0.0); }))
            break;
        if (st_->shrink_to() == 0 || tries == 4) return false;
        if ((double) st_->shrink_to() + 64.0 * (1 << 20) >= budget) minimal = true;   // no smaller layout than this one
        std::fprintf(stderr, "strata metal stream: less memory is free than when the arena was planned: %.1f -> %.1f GB\n",
                     budget / gb, st_->shrink_to() / gb);
        budget = (double) st_->shrink_to();
    }
    if (pg_on && !prompt_gemm_init(err)) return false;
    {   // what the process really holds now, against the plan and the cap (a number that disagrees is a bug in the count)
        const ProcMem pm1 = proc_mem();
        const double cap = footprint_cap(am);
        std::fprintf(stderr, "strata metal stream: resident footprint after the fill: the process holds %.1f GB (%.1f GB resident), "
                             "planned %.1f GB, cap %.1f GB%s\n", pm1.footprint / gb, pm1.rss / gb,
                     footprint_plan(am, (double) st_->arena_used_bytes()).total / gb, cap / gb,
                     pm1.footprint > cap ? " - OVER THE CAP" : "");
    }
    g_stream_window = this;
    std::atexit(stream_atexit);
    return true;
}

bool Window::stream_refill() {
    if (!st_) {
        const bool ok = resident_refill();
        if (ok && cx_) cx_->set_keepalive_paused(false);
        return ok;
    }
    if (!arena_mem_valid_) {
        const bool ok = st_->refill();
        if (ok && cx_) cx_->set_keepalive_paused(false);
        return ok;
    }
    const ArenaMem am = arena_mem_;
    const bool addback = !(std::getenv("STRATA_METAL_ARENA_ADDBACK") && std::atoi(std::getenv("STRATA_METAL_ARENA_ADDBACK")) == 0);
    auto avail_now = [&]() -> double {
        vm_statistics64_data_t vs;
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &cnt) == KERN_SUCCESS) {
            const double pg = (double) vm_page_size;
#if defined(STRATA_Q4_LITE)
            return (double) mac_available_pages(vs.free_count, vs.purgeable_count, vs.inactive_count,
                                                vs.speculative_count, vs.external_page_count) * pg;
#else
            return arena_avail(vs.free_count * pg, vs.purgeable_count * pg, vs.inactive_count * pg, vs.speculative_count * pg,
                               vs.external_page_count * pg);
#endif
        }
        return am.phys - (double) cx_->allocated();
    };
    const bool ok = st_->refill([&](uint64_t step) {
        return arena_grow(am, avail_now(), (double) step, addback ? (double) st_->arena_unfilled() : 0.0);
    });
    if (ok && cx_) cx_->set_keepalive_paused(false);
    return ok;
}

void Window::logpos(int Tn, const int32_t* tokens, int64_t pos0, bool head) {
    static const char* path = std::getenv("STRATA_METAL_LOGPOS");
    if (path == nullptr || !head) return;
    if (logpos_ == nullptr) logpos_ = std::fopen(path, "ab");
    if (logpos_ == nullptr) return;
    if (lp_pend_ && Tn >= 1 && pos0 == lp_pos_ + 1) {
        const int32_t tgt = tokens[0];
        std::fprintf(logpos_, "%lld\t%d\t%.6f\t%d\t0\t0\t0\t0", (long long) (lp_pos_ - lp_first_), tgt,
                     (double) lp_row_[(size_t) tgt] - lp_lse_, lp_arg_);
        for (const auto& [v, id] : lp_top_) std::fprintf(logpos_, "\t%d:%.6f", id, (double) v - lp_lse_);
        std::fputc('\n', logpos_);
        std::fflush(logpos_);
    }
    lp_pend_ = false;
    if (Tn != 1) return;
    if (lp_first_ < 0) lp_first_ = pos0;
    const float* lg = lm_.as<float>();
    lp_row_.assign(lg, lg + n_vocab_);
    float mx = lg[0];
    int32_t am = 0;
    for (int64_t i = 1; i < n_vocab_; ++i) if (lg[i] > mx) { mx = lg[i]; am = (int32_t) i; }
    double s = 0.0;
    for (int64_t i = 0; i < n_vocab_; ++i) s += std::exp((double) (lg[i] - mx));
    lp_lse_ = (double) mx + std::log(s);
    lp_arg_ = am;
    lp_top_.clear();
    for (int64_t i = 0; i < n_vocab_; ++i) lp_top_.push_back({lg[i], (int32_t) i});
    std::partial_sort(lp_top_.begin(), lp_top_.begin() + 64, lp_top_.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    lp_top_.resize(64);
    lp_pos_ = pos0;
    lp_pend_ = true;
}

#ifdef STRATA_METAL_DEV_TOOLS
#include "../../tools/nanscan.inc"
#endif

void Window::kprof(const std::vector<mtl::Dispatch>& ds, int Tn) {
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, std::string> tname;
    for (const auto& [k, v] : f_.tensors) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        tname[v.offset] = n;
    }
    std::map<size_t, std::string> q8name;
    for (const auto& [k, v] : q8off_) {
        std::string n = k;
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        q8name[v] = n;
    }
    std::map<size_t, std::string> fq8name;
    for (const auto& [k, v] : fq8_) {
        std::string n = k;
        auto p = n.find('+');
        if (p != std::string::npos) n = n.substr(0, p);
        if (n.rfind("blk.", 0) == 0) n = n.substr(n.find('.', 4) + 1);
        fq8name[v.q_off] = n;
    }
    std::map<std::string, std::vector<mtl::Dispatch>> by;
    for (const auto& d : ds) {
        std::string c = pname.count(d.p) ? pname[d.p] : "?";
        if (!d.args.empty() && d.args[0].buf == &W_ && tname.count(d.args[0].off) && c.rfind("moe_", 0) != 0)
            c += " " + tname[d.args[0].off];
        else if (!d.args.empty() && d.args[0].buf == &Q8_) c += " " + (q8name.count(d.args[0].off) ? q8name[d.args[0].off] : std::string("Q8"));
        else if (!d.args.empty() && d.args[0].buf == &FQ8_) c += " " + (fq8name.count(d.args[0].off) ? fq8name[d.args[0].off] : std::string("FQ8"));
        mtl::Dispatch x = d;
        x.barrier = true;
        by[c].push_back(x);
    }
    auto med = [&](const std::vector<mtl::Dispatch>& v) {
        std::vector<double> t;
        for (int i = 0; i < 7; ++i) t.push_back(1000.0 * cx_->run_graph(v));
        std::sort(t.begin(), t.end());
        return t[3];
    };
    const double all = med(ds);
    std::vector<std::pair<double, std::string>> rows;
    double sum = 0;
    for (const auto& [c, v] : by) {
        const double m = med(v);
        sum += m;
        rows.push_back({m, c + " x" + std::to_string(v.size())});
    }
    std::sort(rows.rbegin(), rows.rend());
    std::fprintf(stderr, "strata metal kprof: window T%d, %zu dispatches, GPU %.3f ms; classes alone (serialized) sum %.3f ms:\n",
                 Tn, ds.size(), all, sum);
    for (const auto& [m, c] : rows) std::fprintf(stderr, "strata metal kprof: %8.3f ms %5.1f%%  %s\n", m, 100.0 * m / sum, c.c_str());
}

void Window::stepprof(const std::vector<mtl::Dispatch>& ds, int Tn) {
    std::map<const mtl::Pipeline*, std::string> pname;
    for (const auto& [k, v] : pcache_) pname[&v] = k.substr(0, k.find('#'));
    std::map<uint64_t, const gguf::Tensor*> wt;       // W_ offset -> tensor
    for (const auto& [k, v] : f_.tensors) wt[v.offset] = &v;
    std::map<size_t, const gguf::Tensor*> qt;         // Q8_ offset -> tensor (the load-time Q8_0 copies)
    for (const auto& [k, v] : q8off_) { auto it = f_.tensors.find(k); if (it != f_.tensors.end()) qt[v] = &it->second; }
    auto role = [](const std::string& n) { return n.rfind("blk.", 0) == 0 ? n.substr(n.find('.', 4) + 1) : n; };
    const size_t n = ds.size();
    struct Info { std::string part; double wbytes = 0; };
    std::vector<Info> info(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& d = ds[i];
        const std::string c = pname.count(d.p) ? pname[d.p] : "?";
        std::string part = "other", tn;
        double wb = 0;
        auto wbuf = [&](size_t a) -> const gguf::Tensor* {
            if (a >= d.args.size() || !d.args[a].buf) return nullptr;
            if (d.args[a].buf == &W_) { auto it = wt.find(d.args[a].off); return it == wt.end() ? nullptr : it->second; }
            if (d.args[a].buf == &Q8_) { auto it = qt.find(d.args[a].off); return it == qt.end() ? nullptr : it->second; }
            return nullptr;
        };
        const gguf::Tensor* t0 = wbuf(0);
        if (t0) tn = role(t0->name);
        auto tsize = [&](size_t a) -> double {
            const gguf::Tensor* t = wbuf(a);
            if (!t) return 0;
            if (d.args[a].buf == &Q8_) return (double) (t->shape[0] / 32 * 34) * (t->shape.size() > 1 ? (double) t->shape[1] : 1.0);
            return (double) t->bytes;
        };
        if (c.rfind("moe_gu", 0) == 0) part = "experts gate+up";
        else if (c.rfind("moe_down", 0) == 0) part = "experts down";
        else if (c.rfind("moe_route", 0) == 0) part = "router";
        else if (c.rfind("moe_combine", 0) == 0) part = "combine";
        else if (c.rfind("q4m_moe_gu", 0) == 0) part = "experts gate+up";       // the .strata experts (q4m_moe.metal)
        else if (c.rfind("q4m_moe_act", 0) == 0) part = "experts act";
        else if (c.rfind("q4m_moe_dn", 0) == 0) part = "experts down";
        else if (c.rfind("q4m_fwht128", 0) == 0) part = "xprep";
        else if (c.rfind("q4m_combine", 0) == 0) part = "combine";
        else if (c.rfind("gr_", 0) == 0) { part = "hc"; wb = c.rfind("gr_down", 0) == 0 ? tsize(0) + tsize(1) : c.rfind("gr_up", 0) == 0 ? tsize(0) : 0; }
        else if (c.rfind("gdn_", 0) == 0) part = "gdn other";
        else if (c.rfind("qsa_", 0) == 0) part = "qsa other";
        else if (c.rfind("ple_", 0) == 0) part = "ple";
        else if (c.rfind("vhead_", 0) == 0) { part = "lm head (vhead)"; if (c.rfind("vhead_stage1", 0) == 0) wb = (double) (vh_hi_.bytes + vh_d_.bytes + vh_rho_.bytes + vh_wnorm_.bytes); }
        else if (c.rfind("argmax", 0) == 0) part = "lm head (argmax)";
        else if (c.rfind("swiglu_prep", 0) == 0) part = "shared";
        else if (c.rfind("xprep", 0) == 0) part = "xprep";
        else if (c.rfind("gemv", 0) == 0 && t0) {
            wb = tsize(0);
            if (tn == "attn_qkv.weight" || tn == "attn_gate.weight" || tn == "ssm_alpha.weight" || tn == "ssm_beta.weight" || tn == "ssm_out.weight") part = "gdn dense";
            else if (tn == "attn_q.weight" || tn == "attn_k.weight" || tn == "attn_v.weight" || tn == "attn_output.weight" || tn.rfind("indexer.", 0) == 0) part = "qsa dense";
            else if (tn == "ffn_gate_inp.weight") part = "router";
            else if (tn.find("shexp") != std::string::npos) part = "shared";
            else if (tn == "output.weight" || t0->name == "output.weight") part = "lm head";
            else if (tn.find("ple_") != std::string::npos) part = "ple";
            else part = "gemv other " + tn;
        }
        info[i] = {part, wb};
    }
    // barrier groups
    std::vector<size_t> gs;
    for (size_t i = 0; i < n; ++i) if (i == 0 || ds[i].barrier) gs.push_back(i);
    gs.push_back(n);
    const size_t m = gs.size() - 1;
    // the route dispatches (one per layer): the prefix that ends right after one holds that layer's routed ids
    std::vector<size_t> routes;
    for (size_t i = 0; i < n; ++i)
        if (pname.count(ds[i].p) && pname[ds[i].p].rfind("moe_route", 0) == 0) routes.push_back(i);
    const int reps = std::getenv("STRATA_METAL_STEPPROF_REPS") ? std::max(1, std::atoi(std::getenv("STRATA_METAL_STEPPROF_REPS"))) : 5;
    std::fprintf(stderr, "strata metal stepprof: T%d, %zu dispatches in %zu barrier groups, %zu layers routed, %d reps per prefix\n", Tn, n, m, routes.size(), reps);
    for (int i = 0; i < 40; ++i) cx_->run_graph(ds);   // clocks up
    const double full = [&] { std::vector<double> t; for (int i = 0; i < 15; ++i) t.push_back(1000.0 * cx_->run_graph(ds)); std::sort(t.begin(), t.end()); return t[7]; }();
    std::vector<std::vector<double>> tp(m + 1);
    // the GPU heats up during the hundreds of runs: every pass is scaled by (the cool whole-window time / the whole window run at the start of that pass)
    for (int r = 0; r < reps; ++r) {
        double fr = 0;
        { std::vector<double> q; for (int i = 0; i < 5; ++i) q.push_back(1000.0 * cx_->run_graph(ds)); std::sort(q.begin(), q.end()); fr = q[2]; }
        const double sc = full / fr;
        tp[0].push_back(sc * 1000.0 * cx_->run_graph(ds, 0));
        for (size_t j = 1; j <= m; ++j) tp[j].push_back(sc * 1000.0 * cx_->run_graph(ds, gs[j]));
        std::fprintf(stderr, "strata metal stepprof: pass %d: whole window %.3f ms (cool %.3f, scale %.3f)\n", r, fr, full, sc);
    }
    std::vector<double> t(m + 1);
    for (size_t j = 0; j <= m; ++j) { std::sort(tp[j].begin(), tp[j].end()); t[j] = tp[j][tp[j].size() / 2]; }
    // distinct experts per layer
    std::vector<int> distinct;
    double expert_total = 0;
    for (size_t li = 0; li < routes.size(); ++li) {
        cx_->run_graph(ds, routes[li] + 1);
        std::set<int> u;
        for (int k = 0; k < Tn * TOPK; ++k) { const int v = ids_.as<int32_t>()[k]; if (v >= 0) u.insert(v); }
        distinct.push_back((int) u.size());
    }
    auto expert_bytes = [&](size_t layer, bool gu, bool dn) {
        const std::string L = "blk." + std::to_string(layer) + ".";
        auto eb = [&](const char* nm) { const gguf::Tensor* tt = f_.find(L + nm); return tt ? (double) tt->bytes / std::max(1, nexp_) : 0.0; };
        double b = 0;
        if (gu) b += eb("ffn_gate_exps.weight") + eb("ffn_up_exps.weight");
        if (dn) b += eb("ffn_down_exps.weight");
        return b * (layer < distinct.size() ? distinct[layer] : 0);
    };
    for (size_t li = 0; li < distinct.size(); ++li) expert_total += expert_bytes(li, true, true);
    // per group: time, part (the experts if the group has any, else the dispatch with the most weight bytes, else the first), bytes
    struct Row { double ms = 0, bytes = 0; int groups = 0, disp = 0; };
    std::map<std::string, Row> by;
    FILE* of = std::getenv("STRATA_METAL_STEPPROF_OUT") ? std::fopen(std::getenv("STRATA_METAL_STEPPROF_OUT"), "w") : nullptr;
    size_t layer_gu = 0, layer_dn = 0;
    for (size_t j = 0; j < m; ++j) {
        const double ms = t[j + 1] - t[j];
        size_t best = gs[j];
        double bw = -1;
        for (size_t i = gs[j]; i < gs[j + 1]; ++i) if (info[i].wbytes > bw) { bw = info[i].wbytes; best = i; }
        std::string part = bw > 0 ? info[best].part : info[gs[j]].part;
        double bytes = 0;
        bool has_gu = false, has_dn = false;
        for (size_t i = gs[j]; i < gs[j + 1]; ++i) {
            bytes += info[i].wbytes;
            if (info[i].part == "experts gate+up") has_gu = true;
            if (info[i].part == "experts down") has_dn = true;
        }
        if (has_gu) { part = "experts gate+up"; bytes += expert_bytes(layer_gu++, true, false); }
        if (has_dn) { part = has_gu ? part : "experts down"; bytes += expert_bytes(layer_dn++, false, true); }
        Row& r = by[part];
        r.ms += ms; r.bytes += bytes; r.groups += 1; r.disp += (int) (gs[j + 1] - gs[j]);
        if (of) std::fprintf(of, "%zu\t%zu\t%s\t%.4f\t%.0f\t%s\n", j, gs[j + 1] - gs[j], part.c_str(), ms, bytes, pname.count(ds[gs[j]].p) ? pname[ds[gs[j]].p].c_str() : "?");
    }
    if (of) std::fclose(of);
    double sum = 0, sumb = 0;
    for (auto& [k, r] : by) { sum += r.ms; sumb += r.bytes; }
    std::fprintf(stderr, "strata metal stepprof: window T%d: whole-window GPU %.3f ms (median of 15), prefix chain %.3f ms (empty-list base %.3f ms), weight bytes %.1f MiB (experts %.1f MiB, distinct per layer avg %.2f)\n",
                 Tn, full, t[m] - t[0], t[0], sumb / 1048576.0, expert_total / 1048576.0,
                 distinct.empty() ? 0.0 : std::accumulate(distinct.begin(), distinct.end(), 0.0) / (double) distinct.size());
    std::vector<std::pair<double, std::string>> rows;
    for (auto& [k, r] : by) rows.push_back({r.ms, k});
    std::sort(rows.rbegin(), rows.rend());
    for (const auto& [ms, k] : rows) {
        const Row& r = by[k];
        std::fprintf(stderr, "strata metal stepprof: %-22s %8.3f ms %5.1f%%  %5d disp %5d groups  %9.1f MiB  %7.1f GB/s\n", k.c_str(), ms, 100.0 * ms / sum, r.disp, r.groups,
                     r.bytes / 1048576.0, r.bytes > 0 && ms > 0 ? r.bytes / 1e9 / (ms / 1000.0) : 0.0);
    }
    std::string ds_str;
    for (size_t i = 0; i < distinct.size(); ++i) ds_str += std::to_string(distinct[i]) + (i + 1 < distinct.size() ? "," : "");
    std::fprintf(stderr, "strata metal stepprof: distinct experts per layer: %s\n", ds_str.c_str());
    std::fflush(stderr);
}

#if defined(STRATA_Q4_LITE)
bool Window::cvec_sync(std::string& err) {
    const uint64_t g = metal_cvec_gen();
    if (g == cvec_gen_ && cvec_on_.handle) return true;
    const auto& cv = strata::kernels::cvec();
    if (cv.n_embd != N || cv.hc != HC) {
        err = "metal control vector: geometry mismatch";
        std::fprintf(stderr, "strata metal: %s (expected n_embd=%d hc=%d, got %lld/%lld)\n",
                     err.c_str(), N, HC, (long long) cv.n_embd, (long long) cv.hc);
        return false;
    }
    std::vector<float> dir, s;
    int on = 0;
    metal_cvec_copy_tables(dir, s, on);
    if (dir.empty() || s.empty()) return true;
    if (cvec_on_.handle || cvec_s_.handle) metal_cvec_bind(nullptr, nullptr);
    if (cvec_dir_.handle) cx_->free(cvec_dir_);
    if (cvec_s_.handle) cx_->free(cvec_s_);
    if (cvec_on_.handle) cx_->free(cvec_on_);
    cvec_dir_ = cx_->alloc(dir.size() * sizeof(float));
    cvec_s_ = cx_->alloc(s.size() * sizeof(float));
    cvec_on_ = cx_->alloc(sizeof(int));
    if (!cvec_dir_.ptr || !cvec_s_.ptr || !cvec_on_.ptr) {
        err = "metal control vector: buffer allocation failed";
        return false;
    }
    std::memcpy(cvec_dir_.ptr, dir.data(), dir.size() * sizeof(float));
    std::memcpy(cvec_s_.ptr, s.data(), s.size() * sizeof(float));
    *cvec_on_.as<int>() = on;
    metal_cvec_bind(cvec_on_.as<int>(), cvec_s_.as<float>());
    cvec_gen_ = g;
    wcache_.clear();
    return true;
}

void Window::cvec_dispatch(std::vector<mtl::Dispatch>& ds, int lib, const std::string& pfx, int l, const mtl::Buffer& R,
                           const mtl::Buffer& bo, const mtl::Buffer& inj, int ntok, bool write) {
    struct CvecArgs { uint32_t n_embd, hc, layer, mode, write; };
    CvecArgs a{(uint32_t) N, (uint32_t) HC, (uint32_t) l, (uint32_t) strata::kernels::cvec().mode, write ? 1u : 0u};
    mtl::Dispatch d;
    d.p = P(lib, "cvec_apply", {}, pfx + "cvec_apply");
    d.args = {mtl::Arg::B(R), mtl::Arg::B(bo), mtl::Arg::B(inj), mtl::Arg::B(cvec_dir_), mtl::Arg::B(cvec_s_),
              mtl::Arg::B(cvec_on_), mtl::Arg::V(a)};
    d.grid[0] = HC;
    d.grid[1] = (uint32_t) ntok;
    d.tg[0] = 256;
    nb_ = false;
    push(ds, d);
}
#endif

Window::~Window() {
#if defined(STRATA_Q4_LITE)
    metal_cvec_bind(nullptr, nullptr);
    strata::gpu::set_oom_reclaimer(nullptr, nullptr);
    if (cx_) cx_->set_oom_reclaimer(nullptr, nullptr);
    if (sx_st_) sx_st_->report(stderr);
#endif
    df2_free();
    if (logpos_) std::fclose(logpos_);
    print_prof();
}

// STRATA_METAL_PROFILE=1: the per-window time split.  Printed once: at the window's destruction, or at process exit
// (the serve loop leaves through exit() without destroying the window)
void Window::print_prof(bool periodic) {
    if ((prof_printed_ && !periodic) || std::getenv("STRATA_METAL_PROFILE") == nullptr) return;
    prof_printed_ = !periodic;
    auto line = [](const char* what, const Prof& x) {
        if (x.n == 0) return;
        std::fprintf(stderr, "strata metal profile: %-10s %6lld x  %.3f ms: host before %.3f, run_graph %.3f (GPU %.3f, so "
                             "encode/submit/wait %.3f), patch+finish %.3f\n", what, (long long) x.n, x.all / x.n, x.pre / x.n,
                     x.rg / x.n, x.gpu / x.n, (x.rg - x.gpu) / x.n, x.fin / x.n);
    };
    for (const auto& [k, x] : prof_) {
        const std::string w = "window T" + std::to_string(k / 2) + (k % 2 ? "" : " nohead");
        line(w.c_str(), x);
    }
    line("commit", cprof_);
    line("draft", dprof_);
    if (!gst_spec_.empty()) std::fprintf(stderr, "strata metal profile: GDN full windows reused %lld\n", gdn_full_reuses_);
}

bool Window::finish(int Tn, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, double t0) {
    ++win_n_[Tn];
    win_ms_[Tn] += now_ms() - t0;
    win_gpu_[Tn] += last_gpu_ms_;
    static const bool prof = std::getenv("STRATA_METAL_PROFILE") != nullptr;
    if (prof) {
        Prof& x = prof_[Tn * 2 + (head ? 1 : 0)];
        const double t1 = now_ms();
        ++x.n; x.pre += tp_pre_ - t0; x.rg += tp_rg_; x.gpu += last_gpu_ms_; x.fin += t1 - tp_pre_ - tp_rg_;
        x.all += t1 - t0;
        static int nprof = 0;
        if (++nprof % 100 == 0) print_prof(true);   // cumulative; the serve loop may leave without a destructor
    }
    {   // STRATA_METAL_NFCHECK=1 (test tooling): every head window's logits scanned for non-finite values and the largest |logit| kept;
        // a line for the first five bad windows, and a count every 500 head windows and at the 5000th (the numeric health of STRATA_METAL_F16 and the like)
        static const bool nfc = std::getenv("STRATA_METAL_NFCHECK") != nullptr;
        if (nfc && head) {
            static long long nwin = 0, nbad_win = 0, nbad_val = 0;
            static float maxabs = 0.0f;
            long long bad = 0;
            for (int t = 0; t < Tn; ++t) {
                const float* row = lm_.as<float>() + (size_t) t * n_vocab_;
                for (int64_t i = 0; i < n_vocab_; ++i) {
                    if (!std::isfinite(row[i])) ++bad;
                    else maxabs = std::max(maxabs, std::fabs(row[i]));
                }
            }
            ++nwin;
            if (bad) {
                ++nbad_win; nbad_val += bad;
                if (nbad_win <= 5)
                    std::fprintf(stderr, "strata metal: NFCHECK non-finite logits: %lld values in a %d-token window at position %lld\n", bad, Tn, (long long) pos0);
            }
            if (nwin % 500 == 0 || nwin == 5000)
                std::fprintf(stderr, "strata metal: NFCHECK %lld head windows, %lld with non-finite logits (%lld values), largest |logit| %.2f\n",
                             nwin, nbad_win, nbad_val, (double) maxabs);
        }
    }
    logpos(Tn, tokens, pos0, head);
    if (Tn == 1) hp_ = 1 - hp_;   // the window committed its first row in the step
    last_head_ = head;
    for (int t = 0; t < Tn; ++t) out[t] = head ? tokout_.as<int32_t>()[t] : -1;
    last_T_ = Tn;
    last_head_T_ = head ? Tn : 0;
    lm_valid_ = head && !last_vhead_;
    lm_rows_ = lm_valid_ ? Tn : 0;
    head_rows_ = lm_valid_ ? Tn : 0;
    if (head && last_vhead_) {
        const uint32_t* xb = vh_xbad_.as<uint32_t>();
        bool any_bad = false;
        for (int t = 0; t < Tn; ++t) if (xb[t]) { any_bad = true; break; }
        if (any_bad) materialize_lm(Tn);
    }
    for (int t = 0; t < Tn; ++t) last_tokens_[t] = tokens[t];
    static const bool trace = std::getenv("STRATA_METAL_TRACE") != nullptr;
    if (trace && head) {
        // the pick and its margin over the runner-up (a near tie says a backend difference may flip it)
        const float* lg = lm_.as<float>();
        int i1 = -1, i2 = -1;
        for (int i = 0; i < n_vocab_; ++i) {
            if (i1 < 0 || lg[i] > lg[i1]) { i2 = i1; i1 = i; }
            else if (i2 < 0 || lg[i] > lg[i2]) i2 = i;
        }
        std::fprintf(stderr, "strata metal: window pos %lld token %d -> %d (top %d %.4f, 2nd %d %.4f, margin %.4f) %.2f ms (GPU %.2f ms, %d dispatches)\n",
                     (long long) pos0, tokens[0], out[0], i1, lg[i1], i2, lg[i2], lg[i1] - lg[i2], now_ms() - t0, last_gpu_ms_, last_n_disp_);
    }
    return true;
}

void Window::fold(std::vector<mtl::Dispatch>& ds, int n_keep, int hp) {
    const size_t off = 0;
    for (const auto& [gi, l] : gdn_slots()) {   // (the looped core's extra-pass slots run their layer's weights)
        const std::string b = "blk." + std::to_string(l) + ".";
        const size_t o_qkv = ((size_t) gi * MAXT + off) * G_CONV * 4, o_ab = ((size_t) gi * MAXT + off) * G_HV * 4,
                     o_z = ((size_t) gi * MAXT + off) * G_ZV * 4;
        GdnArgs a{G_HK, G_HV, G_CONV, 1u, eps_, 0};
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, n_keep), "gdn_step#" + std::to_string(n_keep));
        d.args = {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                  mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                  mtl::Arg::B(ydump_), mtl::Arg::V(a), mtl::Arg::B(ghist_[1 - hp][(size_t) gi])};
        d.grid[0] = G_HV;
        d.tg[0] = 512;
        push(ds, d);
        // The first fold must barrier against whatever the caller last wrote into qkvL_/alL_/beL_/zL_ (the window's
        // own projections): setting nb_ before the push cleared the caller's `nb_ = false` and let the fold read the
        // previous chunk's projections, committing them into the recurrent state.  Folds after the first are
        // independent of each other, so they keep the barrier off.
        nb_ = true;
    }
    nb_ = false;   // what follows reads the folded state: a barrier
}

void Window::swap_state(SeqSet& o) {
    auto sw = [](std::vector<mtl::Buffer>& a, std::vector<mtl::Buffer>& b) {
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) std::swap(a[i], b[i]);
    };
    sw(gst_, o.gst); sw(ghist_[0], o.gh0); sw(ghist_[1], o.gh1); sw(kq_, o.kq); sw(vq_, o.vq); sw(ksc_, o.ksc); sw(vsc_, o.vsc);
    sw(tail_, o.tail); sw(dead_, o.dead); sw(pooled_, o.pooled);
    std::swap(pleHist_, o.pleHist);
    ple_hist_.swap(o.ple_hist);
    last_norm_.swap(o.last_norm);
    std::swap(hp_, o.hp); std::swap(pend_fold_, o.pend_fold); std::swap(last_T_, o.last_T); std::swap(last_head_, o.last_head);
    for (int t = 0; t < MAXT; ++t) std::swap(last_tokens_[t], o.last_tokens[t]);
    std::swap(ss_, o.ss);
}

// the buffers of one sequence's running state, shaped like the live ones (real: allocated and zero; else empty placeholders)
void Window::alloc_set(SeqSet& o, bool real, int idx) {
    const size_t MAXC = (size_t) max_cells_, MB = MAXC / 4 + 2;
    if (real && mrope_on()) {   // the identity until a request is copied in (slot_copy)
        o.mrope = mropeBig_.bytes > 0 && idx <= g_slot_cap ? view_of(mropeBig_, (size_t) idx * st_mrope_, 12 * (MAXC + 16))
                                                         : cx_->alloc(12 * (MAXC + 16));
        int32_t* m = o.mrope.as<int32_t>();
        for (size_t c = 0; c < MAXC + 16; ++c) m[c * 3] = m[c * 3 + 1] = m[c * 3 + 2] = (int32_t) c;
    }
    if (real && bigs_ok_) {   // set idx's part of the big buffers
        for (size_t i = 0; i < gst_.size(); ++i) {
            o.gst.push_back(view_of(gstBig_[i], (size_t) idx * st_gst_, GST_B));
            o.gh0.push_back(view_of(hbBig_[i], ((size_t) idx * 2 + 0) * st_hist_, HIST_B));
            o.gh1.push_back(view_of(hbBig_[i], ((size_t) idx * 2 + 1) * st_hist_, HIST_B));
        }
        for (size_t j = 0; j < kq_.size(); ++j) {
            o.kq.push_back(view_of(kqBig_[j], (size_t) idx * st_kq_, MAXC * G_QKV * G_QD));
            o.vq.push_back(view_of(vqBig_[j], (size_t) idx * st_kq_, MAXC * G_QKV * G_QD));
            o.ksc.push_back(view_of(kscBig_[j], (size_t) idx * st_sc_, 2 * MAXC * G_QKV * 4));
            o.vsc.push_back(view_of(vscBig_[j], (size_t) idx * st_sc_, 2 * MAXC * G_QKV * 4));
            o.tail.push_back(view_of(tailBig_[j], (size_t) idx * st_tail_, TAIL_B));
            o.dead.push_back(view_of(deadBig_[j], (size_t) idx * st_dead_, DEAD_B));
            o.pooled.push_back(view_of(pooledBig_[j], (size_t) idx * st_pooled_, 2 * MB * G_ID));
        }
        o.pleHist = view_of(pleBig_, (size_t) idx * st_ple_, PLEH_B);
        o.ple_hist.assign(ple_hist_.size(), 0.0f);
        return;
    }
    auto A = [&](size_t bytes) { return real ? cx_->alloc(bytes) : mtl::Buffer(); };
    for (size_t i = 0; i < gst_.size(); ++i) {
        o.gst.push_back(A(GST_B));
        o.gh0.push_back(A(HIST_B));
        o.gh1.push_back(A(HIST_B));
    }
    for (size_t j = 0; j < kq_.size(); ++j) {
        o.kq.push_back(A(MAXC * G_QKV * G_QD));
        o.vq.push_back(A(MAXC * G_QKV * G_QD));
        o.ksc.push_back(A(2 * MAXC * 2 * 4));
        o.vsc.push_back(A(2 * MAXC * 2 * 4));
        o.tail.push_back(A(TAIL_B));
        o.dead.push_back(A(DEAD_B));
        o.pooled.push_back(A(2 * MB * G_ID));
    }
    o.pleHist = A(PLEH_B);
    if (real) o.ple_hist.assign(ple_hist_.size(), 0.0f);
}

bool Window::slots_init(const std::vector<strata::core::SessionState*>& slots, std::string& err) {
    if (!sets_.empty()) return true;   // (asked once)
    if (cx_ == nullptr) { err = "metal window: slots before the window is up"; return false; }
    if (lp_) { err = "metal window: --loop-adapter does not run batch slots (--batch) yet"; return false; }
#if defined(STRATA_Q4_LITE)
    if (fq8_.empty()) fq8_init(true);
#endif
    if (mrope_on() && bigs_ok_) mropeBig_ = cx_->alloc(st_mrope_ * (1 + (size_t) std::max(0, g_slot_cap)));
    std::vector<std::unique_ptr<SeqSet>> v;
    v.push_back(std::make_unique<SeqSet>());
    alloc_set(*v[0], false);
    v[0]->ss = ss_;
    set_of_ss_[ss_] = 0;
    uint64_t bytes = 0;
    for (size_t b = 0; b < slots.size(); ++b) {
        if ((int) b >= g_slot_cap) bigs_ok_ = false;   // more slots than the window was sized for: serial windows only
        auto x = std::make_unique<SeqSet>();
        alloc_set(*x, true, (int) b + 1);
        x->ss = slots[b];
        for (auto* vec : {&x->gst, &x->gh0, &x->gh1, &x->kq, &x->vq, &x->ksc, &x->vsc, &x->tail, &x->dead, &x->pooled})
            for (const auto& bf : *vec) bytes += bf.bytes;
        set_of_ss_[slots[b]] = (int) b + 1;
        v.push_back(std::move(x));
    }
    sets_ = std::move(v);
    active_ = 0;
    if (bigs_ok_) {   // the strides the row kernels need (elements of each array's type)
        uint32_t* h = rinfo_.as<uint32_t>();
        h[0] = (uint32_t) st_kq_; h[1] = (uint32_t) (st_sc_ / 2); h[2] = (uint32_t) (st_tail_ / 4); h[3] = (uint32_t) (st_dead_ / 4);
        h[4] = (uint32_t) (st_pooled_ / 2); h[5] = (uint32_t) (st_gst_ / 4); h[6] = (uint32_t) (st_hist_ / 4); h[7] = (uint32_t) (st_ple_ / 4);
    }
    std::fprintf(stderr, "strata metal: %zu batch slots, each with its own running state and K/V (%.2f GB each, %.2f GB in all)\n",
                 slots.size(), slots.empty() ? 0.0 : (double) bytes / (double) slots.size() / 1e9, (double) bytes / 1e9);
    return true;
}

// Makes `set` the live state.  The live members and the stashes exchange contents (two swaps through the active set's own stash).
void Window::activate(int set) {
    if (set == active_ || set < 0 || set >= (int) sets_.size()) return;
    swap_state(*sets_[(size_t) active_]);   // the stash of the active one now holds its state, the live members the spare
    swap_state(*sets_[(size_t) set]);       // ... and now the wanted one
    active_ = set;
}

bool Window::run_slots(const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool head, bool need_logits) {
    if (sets_.empty()) { err = "metal window: no batch slots"; return false; }
    static const bool one_window = !(std::getenv("STRATA_METAL_BATCH_ROWS") && std::string(std::getenv("STRATA_METAL_BATCH_ROWS")) == "0");
    if (one_window && bigs_ok_) {
        activate(0);
        rows_need_logits_ = need_logits;
        const bool ok = run_rows(rows, S, tokens, pos, out, err, head);
        rows_need_logits_ = false;
        return ok;
    }
    bool ok = true;
    std::vector<float> row0_lm;
    for (int t = 0; t < S && ok; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots()) { err = "metal window: a batch row names a slot that does not exist"; ok = false; break; }
        activate(rows[t] + 1);
        // a one-token window commits its row in its own step; commit(1) adds the PLE history and the session's token pair,
        // which read buffers the next window rewrites
        ok = run(1, tokens + t, pos[t], head, out ? (out + t) : nullptr, err) && commit(1, err);
        if (ok && head && S > 1) {
            if (!lm_valid_) materialize_lm(1);
            float* lm_p = lm_.as<float>();
            if (t == 0) row0_lm.assign(lm_p, lm_p + n_vocab_);
            else std::memcpy(lm_p + (size_t) t * (size_t) n_vocab_, lm_p, (size_t) n_vocab_ * sizeof(float));
        }
    }
    activate(0);
    if (ok && head && S > 1 && !row0_lm.empty()) {
        std::memcpy(lm_.as<float>(), row0_lm.data(), (size_t) n_vocab_ * sizeof(float));
    }
    if (ok) {
        last_head_T_ = head ? S : 0;
        lm_valid_ = head;
        lm_rows_ = head ? S : 0;
        head_rows_ = head ? S : 0;
    }
    return ok;
}

void Window::zero_slot(int b) {
    if (b < 0 || b >= n_slots()) return;
    activate(0);
    SeqSet& o = *sets_[(size_t) b + 1];
    auto z = [](const mtl::Buffer& bf) { if (bf.ptr && bf.bytes) std::memset(bf.ptr, 0, bf.bytes); };
    for (const auto& bf : o.gst) z(bf);
    for (const auto& bf : o.gh0) z(bf);
    for (const auto& bf : o.gh1) z(bf);
    for (const auto& bf : o.tail) z(bf);
    for (const auto& bf : o.dead) z(bf);
    z(o.pleHist);
    std::fill(o.ple_hist.begin(), o.ple_hist.end(), 0.0f);
    o.hp = 0;
    o.pend_fold = 0;
    o.last_T = 0;
    o.last_head = false;
    if (o.ss) { o.ss->ple_prev[0] = -1; o.ss->ple_prev[1] = -1; }
    mtp_reset_slot(b);
}

bool Window::slot_copy(bool into_slot, int b, int64_t upto, bool kv_only, std::string& err) {
    if (b < 0 || b >= n_slots()) { err = "metal window: no such batch slot"; return false; }
    if (into_slot) mtp_reset_slot(b);
    activate(0);
    SeqSet& o = *sets_[(size_t) b + 1];
    if (pend_fold_ > 0 || o.pend_fold > 0) { err = "metal window: a slot copy with a fold pending"; return false; }
    if (into_slot && mrope_on() && o.mrope.bytes > 0) {
        // the slot's positions from the request's table: its cells [0, upto) as they are (the K/V rows hold them rotated
        // already), then the text after them, one position a cell on from the last one (a prompt never ends in an image,
        // so its t, h and w are one position)
        const int64_t n = std::min<int64_t>(upto, max_cells_);
        if (n < 1) { err = "metal window: a slot copy of an empty conversation with the M-RoPE table set"; return false; }
        const int32_t* last = g_mrope_host + (n - 1) * 3;
        if (last[0] != last[1] || last[0] != last[2]) { err = "metal window: a slot copy that ends in an image"; return false; }
        int32_t* m = o.mrope.as<int32_t>();
        std::memcpy(m, g_mrope_host, (size_t) n * 12);
        for (int64_t c = n; c < max_cells_ + 16; ++c) m[c * 3] = m[c * 3 + 1] = m[c * 3 + 2] = (int32_t) (last[0] + (c - n + 1));
    }
    const size_t cells = (size_t) std::max<int64_t>(0, std::min<int64_t>(upto, max_cells_));
    auto cp = [&](const mtl::Buffer& live, const mtl::Buffer& stash, size_t n) {
        n = std::min({n, live.bytes, stash.bytes});
        if (into_slot) std::memcpy(stash.ptr, live.ptr, n); else std::memcpy(live.ptr, stash.ptr, n);
    };
    const int hs = into_slot ? hp_ : o.hp;   // the committed history parity of the source
    if (!kv_only) {
    if (into_slot) o.hp = hp_; else hp_ = o.hp;
    for (size_t i = 0; i < gst_.size(); ++i) {
        cp(gst_[i], o.gst[i], gst_[i].bytes);
        cp(ghist_[hs][i], hs ? o.gh1[i] : o.gh0[i], ghist_[hs][i].bytes);
    }
    }
    for (size_t j = 0; j < kq_.size(); ++j) {
        cp(kq_[j], o.kq[j], cells * G_QKV * G_QD);
        cp(vq_[j], o.vq[j], cells * G_QKV * G_QD);
        cp(ksc_[j], o.ksc[j], cells * G_QKV * 8);
        cp(vsc_[j], o.vsc[j], cells * G_QKV * 8);
        cp(pooled_[j], o.pooled[j], ((cells + 3) / 4 + 2) * G_ID * 2);
        if (kv_only) continue;
        cp(tail_[j], o.tail[j], tail_[j].bytes);
        cp(dead_[j], o.dead[j], dead_[j].bytes);
    }
    if (kv_only) return true;
    cp(pleHist_, o.pleHist, pleHist_.bytes);
    if (into_slot) { o.ple_hist = ple_hist_; o.ss->ple_prev[0] = ss_->ple_prev[0]; o.ss->ple_prev[1] = ss_->ple_prev[1]; }
    else { ple_hist_ = o.ple_hist; ss_->ple_prev[0] = o.ss->ple_prev[0]; ss_->ple_prev[1] = o.ss->ple_prev[1]; }
    return true;
}

namespace { strata::core::QsaState* g_draft_state = nullptr; }   // the drafter's QsaState (MtpDrafter::kv_state), bound once the window has the draft layer

static void bind_qsa(strata::core::QsaState& st, const mtl::Buffer& kq, const mtl::Buffer& vq, const mtl::Buffer& ksc,
                     const mtl::Buffer& vsc, const mtl::Buffer* pooled, const mtl::Buffer* tail, const mtl::Buffer* dead,
                     int64_t cells) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    st.kv_int8 = true; st.kv_q4 = false; st.kv_hybrid = false; st.kv_rot = false;
    st.k_q = (int8_t*) kq.ptr; st.v_q = (int8_t*) vq.ptr;
    st.k_scale = (uint16_t*) ksc.ptr; st.v_scale = (uint16_t*) vsc.ptr;
    st.k_pool = nullptr; st.v_pool = nullptr;
    st.kv_mode = 0;
    st.n_pages = cells / page; st.n_slots = st.n_pages;
    st.max_cells = std::min<int64_t>(st.max_cells > 0 ? st.max_cells : cells, st.n_pages * page);
    if (pooled) { st.idx_pooled = (float*) pooled->ptr; st.idx_pooled_rows = (int64_t) (pooled->bytes / (G_ID * 2)); st.idx_pooled_f16 = true; }
    if (tail) st.idx_tail = (float*) tail->ptr;
    if (dead) st.idx_dead = (float*) dead->ptr;
}

void Window::bind_session(strata::core::SessionState& ss) {
    if (!ss.qsa_states) return;
    const int64_t n = ss.qsa_alloc, o = ss.qsa_ord0;
    if (n != (int64_t) (G_NL / G_QI) || o != 0) return;   // a carved session: not this window's whole model (the looped core's extra slots stay the window's own)
    for (int64_t j = 0; j < n; ++j)
        bind_qsa(ss.qsa_states[(size_t) (o + j)], kq_[(size_t) j], vq_[(size_t) j], ksc_[(size_t) j], vsc_[(size_t) j],
                 &pooled_[(size_t) j], &tail_[(size_t) j], &dead_[(size_t) j], max_cells_);
}

void Window::bind_draft(strata::core::QsaState& st) {
    if (mkq_.empty()) return;
    // the draft layer has no indexer (the snapshot saves no pooled rows for it); its tail/dead ring is not part of the image
    bind_qsa(st, mkq_[0], mvq_[0], mksc_[0], mvsc_[0], nullptr, nullptr, nullptr, max_cells_);
    if (mtp_ring_mask_) {
        const int64_t ring = (int64_t) mtp_ring_mask_ + 1;
        st.kv_ring_cells = ring;
        st.kv_ring_pos = mtp_ring_pos_.empty() ? nullptr : mtp_ring_pos_.data();
        st.n_slots = ring / strata::kernels::qsa_real_shapes().page_size;
    } else {
        st.kv_ring_cells = 0;
        st.kv_ring_pos = nullptr;
    }
}

bool Window::checkpoint_save(strata::core::ConversationCheckpoint& c, std::string& err) {
    (void) err;
    if (pend_fold_ > 0) {   // the last commit's fold first: the checkpoint is the state after it
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        fold(ds, pend_fold_, 1 - hp_);
        cx_->run_graph(ds);
        pend_fold_ = 0;
    }
    // The checkpoint is the shared contract (core/conversation_state.cpp's conversation_state_sizes), the one the CUDA indexer
    // keeps: the raw tail is idx_block - 1 = 3 rows a layer and block_pos is a scratch int32 a layer.  This window's ring has
    // 4 rows (slot = cell % 4), but row 3 is written by the cell that completes the block before it is read, so it never
    // has to survive a checkpoint: rows 0..2 are the whole state (the means are identical, qsa.metal qsa_prep).
    const size_t gs = GST_B, hs = HIST_B, ts = 3 * 4 * G_ID, dsz = DEAD_B;
    c.gdn.resize(gst_.size() * (gs + hs));
    size_t sbad = 0;
    for (size_t i = 0; i < gst_.size(); ++i) {
        uint8_t* d8 = c.gdn.data() + i * (gs + hs);
        std::memcpy(d8, gst_[i].ptr, gs);
        std::memcpy(d8 + gs, ghist_[hp_][i].ptr, hs);
        // Never persist a non-finite word.  The record is restored wholesale - by this session's recovery path and
        // by the next session's cold start - so one saved NaN re-poisons every later run from a state that looks
        // clean.  Zero is the neutral value for both the scan state and the conv history.
        uint32_t* w = (uint32_t*) d8;
        for (size_t k = 0; k < (gs + hs) / 4; ++k)
            if ((w[k] & 0x7F800000u) == 0x7F800000u) { w[k] = 0u; ++sbad; }
    }
    if (sbad)
        std::fprintf(stderr, "strata metal: #879 save, %zu tokens: dropped %zu non-finite words instead of persisting them\n",
                     c.ids.size(), sbad);
    c.ple.assign((const uint8_t*) pleHist_.ptr, (const uint8_t*) pleHist_.ptr + PLEH_B);
    c.tails.resize(tail_.size() * ts);
    c.dead.resize(dead_.size() * dsz);
    const size_t b0 = c.ids.size() & 28u;   // active 4-cell block base inside the 32-row ring
    for (size_t j = 0; j < tail_.size(); ++j) {
        std::memcpy(c.tails.data() + j * ts, (const uint8_t*) tail_[j].ptr + b0 * 4 * G_ID, ts);   // rows b0..b0+2
        std::memcpy(c.dead.data() + j * dsz, dead_[j].ptr, dsz);
    }
    c.block_pos.assign(tail_.size() * sizeof(int32_t), 0);   // scratch on every backend: written before it is read
    return true;
}

void Window::reset() {
    pend_fold_ = 0;
    last_T_ = 0;
    last_head_T_ = 0;
    lm_valid_ = false;
    lm_rows_ = 0;
    head_rows_ = 0;
    auto zero = [](const mtl::Buffer& b, size_t n) { std::memset(b.ptr, 0, n); };
    for (size_t i = 0; i < gst_.size(); ++i) {
        zero(gst_[i], GST_B);
        zero(ghist_[0][i], HIST_B);
        zero(ghist_[1][i], HIST_B);
    }
    zero(pleHist_, PLEH_B);
    for (size_t j = 0; j < tail_.size(); ++j) {
        zero(tail_[j], TAIL_B);
        zero(dead_[j], DEAD_B);
    }
    for (size_t j = 0; j < mtail_.size(); ++j) {
        zero(mtail_[j], TAIL_B);
        zero(mdead_[j], DEAD_B);
    }
    std::fill(mtp_ring_pos_.begin(), mtp_ring_pos_.end(), (int64_t) -1);
}

bool Window::checkpoint_restore(const strata::core::ConversationCheckpoint& c, std::string& err) {
    const size_t gs = GST_B, hs = HIST_B, ts = 3 * 4 * G_ID, ts4 = 4 * 4 * G_ID, tsw = TAIL_B, dsz = DEAD_B;
    if (c.gdn.size() != gst_.size() * (gs + hs) || c.ple.size() != (size_t) PLEH_B ||
        (c.tails.size() != tail_.size() * ts && c.tails.size() != tail_.size() * ts4) || c.dead.size() != dead_.size() * dsz) {
        err = "metal window: the checkpoint is not this engine's (sizes differ)";
        return false;
    }
    pend_fold_ = 0;   // the restored state replaces whatever was pending
    last_T_ = 0;
    last_head_T_ = 0;
    lm_valid_ = false;
    lm_rows_ = 0;
    head_rows_ = 0;
    // The blob being restored is UNTRUSTED.  A layer of NaN cannot come out of the contractive GDN scan (every
    // ssm_a is negative, so the decay is <= 1 and the delta rule is bounded), so if it is already in the record it
    // arrived through the checkpoint - and the #879 recovery restores this very buffer, which is what made one bad
    // value permanent: it was saved, restored, and re-propagated on every retry.  Zero is the neutral value for both
    // parts (the state is a memory of v, the conv history is three boundary tokens), so clearing them costs a
    // three-token warm-up in the affected layer and nothing else.  inf is cleared with NaN: both poison the
    // recurrence and neither is reachable from a healthy state.  Restore only, so it is off the hot path.
    const size_t sw = gs / 4, hwc = hs / 4;
    size_t bad = 0, badl = 0;
    for (size_t i = 0; i < gst_.size(); ++i) {
        const uint8_t* s8 = c.gdn.data() + i * (gs + hs);
        std::memcpy(gst_[i].ptr, s8, gs);
        std::memcpy(ghist_[hp_][i].ptr, s8 + gs, hs);
        uint32_t* st = (uint32_t*) gst_[i].ptr;
        uint32_t* hw = (uint32_t*) ghist_[hp_][i].ptr;
        size_t here = 0;
        for (size_t k = 0; k < sw; ++k)
            if ((((const uint32_t*) s8)[k] & 0x7F800000u) == 0x7F800000u) { st[k] = 0u; ++here; }
        for (size_t k = 0; k < hwc; ++k)
            if ((((const uint32_t*) (s8 + gs))[k] & 0x7F800000u) == 0x7F800000u) { hw[k] = 0u; ++here; }
        if (here) { bad += here; ++badl; }
    }
    if (bad)
        std::fprintf(stderr, "strata metal: #879 restore, %zu tokens: cleared %zu non-finite words from the state and "
                             "conv history of %zu layer(s) - the checkpoint was already poisoned\n", c.ids.size(), bad, badl);
    std::memcpy(pleHist_.ptr, c.ple.data(), c.ple.size());
    const size_t b0 = c.ids.size() & 28u;   // active 4-cell block base inside the 32-row ring
    const size_t cts = c.tails.size() / std::max<size_t>(tail_.size(), 1);   // 3 rows (the shared contract) or 4 (an older image)
    for (size_t j = 0; j < tail_.size(); ++j) {
        std::memset(tail_[j].ptr, 0, tsw);
        std::memcpy((uint8_t*) tail_[j].ptr + b0 * 4 * G_ID, c.tails.data() + j * cts, cts);
        std::memcpy(dead_[j].ptr, c.dead.data() + j * dsz, dsz);
    }
    return true;
}

bool Window::commit(int n_keep, std::string& err) {
    if (n_keep < 1 || n_keep > last_T_) { err = "metal window: commit count out of range"; return false; }
    using namespace strata::kernels;
    if (last_T_ > 1) {
        if (!rows_ && n_keep < last_T_ && !solo_tail_snap_.empty() && ikrL_.handle != nullptr) {
            const size_t nq = tail_.size();
            const size_t tail_floats = TAIL_B / sizeof(float);
            for (size_t qi = 0; qi < nq; ++qi) {
                float* dst = tail_[qi].as<float>();
                std::memcpy(dst, solo_tail_snap_.data() + qi * tail_floats, TAIL_B);
                const float* ik = ikrL_.as<float>() + qi * MAXT * G_ID;
                for (int r = 0; r < n_keep; ++r) {
                    const uint32_t cell = (uint32_t) (solo_pos0_ + r);
                    std::memcpy(dst + (size_t) (cell & 31u) * G_ID, ik + (size_t) r * G_ID, (size_t) G_ID * 4);
                }
            }
        }
        // the GDN layers: the kept prefix folded into the state (gdn_step over n_keep tokens from the window's own
        // inputs, with commit; bitwise the window's trajectory).  K/V and indexer cells past the prefix are rewritten
        // when those positions run again, before anything reads them.
        static const bool lazy = !(std::getenv("STRATA_METAL_LAZY_FOLD") && std::string(std::getenv("STRATA_METAL_LAZY_FOLD")) == "0");
        int nf = n_keep;
        if (nf > 0) {
            if (!gst_spec_.empty() && !rows_ && nf == last_T_) {
                // The graph is finished. Its cached dispatch arguments point
                // to these Buffer objects, so exchanging their values retains
                // the original bindings and avoids another recurrence or copy.
                for (size_t gi = 0; gi < gst_.size(); ++gi) std::swap(gst_[gi], gst_spec_[gi]);
                ++gdn_full_reuses_;
            } else if (lazy) {
                pend_fold_ = nf;   // folded at the start of the next window (from the history parity before the turn)
            } else {
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                fold(ds, nf, hp_);
                cx_->run_graph(ds);
            }
            hp_ = 1 - hp_;
        }
    }
    strata::core::SessionState& ss = *ss_;
    for (int t = 0; t < n_keep; ++t) {
        if (ple_on_) {
            const float* norm = normW_.as<float>() + (size_t) t * NG_HC_DIM;
            for (int c = 0; c < NG_HC_DIM; ++c) {
                float* col = pleHist_.as<float>() + (size_t) c * NG_HIST;
                for (int r = 0; r + 1 < NG_HIST; ++r) col[r] = col[r + 1];
                col[NG_HIST - 1] = norm[c];
            }
        }
        ss.ple_prev[0] = ss.ple_prev[1];
        ss.ple_prev[1] = last_tokens_[t];
    }
    return true;
}


// ================================================================================================ the MTP draft layer
bool Window::mtp_load(const std::string& gguf_path, int max_t, std::string& err) {
    (void) max_t;
    if (!fm_.open(gguf_path, err)) return false;
    if (const auto it = fm_.meta_str.find("qwen4exp.strata_experts"); it != fm_.meta_str.end()) {   // MTP.strata: its experts are read from the .strata
        if (lsx_ < 0) lsx_ = cx_->compile({"sk_codes.metal", "q4m_moe.metal"}, "");
        if (!sxr_.handle) { sxr_ = cx_->alloc(4 * (size_t) MAXT * N); sgu_ = cx_->alloc(4 * (size_t) MAXT * TOPK * 2 * NFF); }
        if (!sxg_.handle) { sxg_ = cx_->alloc(4 * (776 + (size_t) MAXT * TOPK)); }
        if (!sx_open(it->second, 1, sxm4_, sxmd_, sxm_map_, sxm_len_, err)) return false;
        mtp_sx_ = true;
    }
    // Warm the draft file for its Q5_K experts; Q8-converted dense source pages are dropped after conversion below.
    (void) madvise(fm_.map, fm_.map_bytes, MADV_WILLNEED);
    Wm_ = cx_->wrap(fm_.map, fm_.map_bytes);
    if (Wm_.handle == nullptr) { err = "metal mtp: cannot wrap " + gguf_path; return false; }
    // vLLM's GemmaRMSNorm scales by (1 + w): the F32 norms folded once (tools/mtp_rt.py does the same for CUDA)
    size_t tot = 0;
    for (const auto& kv : fm_.tensors)
        if (kv.second.type == 0) { mnorm_off_[kv.first] = tot; tot += (kv.second.bytes + 255) / 256 * 256; }
    mnorm_ = cx_->alloc(tot + 256);
    for (const auto& kv : mnorm_off_) {
        const gguf::Tensor& x = fm_.tensors.at(kv.first);
        const float* src = (const float*) ((const uint8_t*) fm_.map + x.offset);
        float* dst = (float*) (mnorm_.as<uint8_t>() + kv.second);
        for (uint64_t i = 0; i < x.bytes / 4; ++i) dst[i] = src[i] + 1.0f;
    }
    {
        const strata_metal::MslLib L = strata_metal::lib_mtp(engine_msl_dir());
        lmtp_ = cx_->compile(L.files, L.prelude);
    }
    {
        const char* e = std::getenv("STRATA_METAL_MTP_Q8");
        if (!(e && std::string(e) == "0")) {
            size_t tot = 0;
            std::vector<std::string> names;
            for (const auto& kv : fm_.tensors) {
                const gguf::Tensor& x = kv.second;
                uint64_t ne = 1;
                for (uint64_t d : x.shape) ne *= d;
                if (x.type != ref::BF16 || x.shape.size() < 2 || x.shape[0] % 32 != 0) continue;
                gguf::Tensor q = x;
                q.type = ref::Q8_0;
                q.offset = tot;
                q.bytes = ne / 32 * 34;
                mq8t_[x.name] = q;
                names.push_back(x.name);
                tot += (q.bytes + 255) / 256 * 256;
            }
            mq8_ = cx_->alloc(tot + 4096);
            std::vector<std::thread> th;
            const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            for (unsigned k = 0; k < nth; ++k)
                th.emplace_back([&, k] {
                    std::vector<float> tmp;
                    for (size_t i = k; i < names.size(); i += nth) {
                        const gguf::Tensor& x = fm_.tensors.at(names[i]);
                        const uint64_t ne = x.bytes / 2;
                        tmp.resize(ne);
                        ref::dequant(ref::BF16, (const uint8_t*) fm_.map + x.offset, tmp.data(), ne);
                        ref::quantize_q8_0(tmp.data(), ne, mq8_.as<uint8_t>() + mq8t_[names[i]].offset);
                    }
                });
            for (auto& x : th) x.join();
            // The converted dense tensors are read from mq8_ from now on. Drop their clean mmap pages when a page
            // contains no other MTP tensor; this keeps Q5_K expert pages available to the file tier.
            const long pg0 = sysconf(_SC_PAGESIZE);
            if (pg0 > 0 && fm_.map != nullptr && fm_.map_bytes > 0) {
                const size_t pg = (size_t) pg0, np = (fm_.map_bytes + pg - 1) / pg;
                std::vector<uint8_t> use(np, 0);
                auto mark = [&](const gguf::Tensor& t, uint8_t bit) {
                    const size_t first = (size_t) t.offset / pg;
                    const size_t last = std::min(np, ((size_t) t.offset + (size_t) t.bytes + pg - 1) / pg);
                    for (size_t p = first; p < last; ++p) use[p] |= bit;
                };
                for (const auto& name : names) mark(fm_.tensors.at(name), 1);
                for (const auto& kv : fm_.tensors)
                    if (!mq8t_.count(kv.first)) mark(kv.second, 2);
                for (size_t p = 0; p < np;) {
                    if (use[p] != 1) { ++p; continue; }
                    const size_t first = p;
                    while (p < np && use[p] == 1) ++p;
                    const size_t off = first * pg;
                    const size_t len = std::min((p - first) * pg, fm_.map_bytes - off);
                    (void) madvise((uint8_t*) fm_.map + off, len, MADV_DONTNEED);
                }
            }
        }
    }
    auto A = [&](size_t bytes) { return cx_->alloc(bytes); };
    constexpr int MTP_RING = 4096;
    const int MAXC = (int) max_cells_;
    const int MMAXC = MAXC > MTP_RING ? MTP_RING : MAXC;
    mtp_ring_mask_ = MAXC > MTP_RING ? (uint32_t) (MTP_RING - 1) : 0u;
    mtp_ring_pos_.assign(mtp_ring_mask_ ? (size_t) MTP_RING : 0, (int64_t) -1);
    mR_ = A(4 * MAXT * HC * N); memb_ = A(4 * MAXT * N); men_ = A(4 * MAXT * N); me2_ = A(4 * MAXT * N);
    mhn_ = A(4 * MAXT * HC * N); mh2_ = A(4 * HC * MAXT * N); midx_ = A(4 * MAXT * (G_IQR + G_ID)); mbo_ = A(4 * MAXT * N);
    minj_[0] = A(4 * MAXT * HC); minj_[1] = A(4 * MAXT * HC); mqids_ = A(4 * MAXT * G_BUD); mlm_ = A(4 * (size_t) n_vocab_);
    auto act = [&](int n) {
        Act x;
        x.n = n;
        x.b = A(4 * ((size_t) 4 * MAXT * n + (size_t) MAXT * n / 16) + (metal_f16() ? (size_t) 2 * 3 * MAXT * n : 0));
        return x;
    };
    XEn_ = act(N); XHn_ = act(N);
    auto KA = [&](size_t bytes) { return kv_elastic_ ? kv_pool(bytes) : A(bytes); };
    mkq_.push_back(KA((size_t) MMAXC * G_QKV * G_QD)); mvq_.push_back(KA((size_t) MMAXC * G_QKV * G_QD));
    mksc_.push_back(KA(2 * (size_t) MMAXC * G_QKV * 4)); mvsc_.push_back(KA(2 * (size_t) MMAXC * G_QKV * 4));
    mtail_.push_back(A(TAIL_B)); mdead_.push_back(A(DEAD_B)); mpooled_.push_back(A(4096));
    {
        std::string vp;
        // the subset setup put beside the draft layer (--draft-vocab: <mtp>/rt/draft_vocab.bin, as CUDA reads it),
        // else the repository's default
        const std::string beside = gguf_path.substr(0, gguf_path.find_last_of('/') + 1) + "rt/draft_vocab.bin";
        if (const char* e = std::getenv("STRATA_METAL_DRAFT_VOCAB")) vp = e;
        else if (FILE* t = std::fopen(beside.c_str(), "rb")) { std::fclose(t); vp = beside; }
        else vp = strata_metal::resource(nullptr, "data", STRATA_METAL_DATA_DEFAULT) + "/draft_vocab.bin";
        FILE* f = vp == "full" ? nullptr : std::fopen(vp.c_str(), "rb");
        if (f) {
            int32_t id;
            while (std::fread(&id, 4, 1, f) == 1) if (id >= 0 && id < n_vocab_) dvocab_.push_back(id);
            std::fclose(f);
        }
        if (!dvocab_.empty()) {
            const gguf::Tensor& h = T("output.weight");
            const size_t src_rb = ref::row_bytes(h.type, N);
            static const bool head_q4 = [] { const char* e = std::getenv("STRATA_METAL_MTP_HEAD_Q4"); return e && std::string(e) == "1"; }();
            const bool use_q4 = head_q4 && h.type == ref::Q6_K && N % 32 == 0;
            const int head_type = use_q4 ? ref::Q4_0 : h.type;
            const size_t rb = ref::row_bytes(head_type, N);
            mhead_ = A(dvocab_.size() * rb + 4096);
            if (use_q4) {
                const unsigned nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
                std::vector<std::thread> th;
                for (unsigned k = 0; k < nth; ++k)
                    th.emplace_back([&, k] {
                        std::vector<float> row((size_t) N);
                        for (size_t i = k; i < dvocab_.size(); i += nth) {
                            const uint8_t* src = (const uint8_t*) W_.ptr + h.offset + (size_t) dvocab_[i] * src_rb;
                            ref::dequant(h.type, src, row.data(), (size_t) N);
                            mtp_q4_0_row(row.data(), mhead_.as<uint8_t>() + i * rb, N);
                        }
                    });
                for (auto& t : th) t.join();
            } else {
                for (size_t i = 0; i < dvocab_.size(); ++i)
                    std::memcpy(mhead_.as<uint8_t>() + i * rb, (const uint8_t*) W_.ptr + h.offset + (size_t) dvocab_[i] * src_rb, rb);
            }
            mhead_t_ = h;
            mhead_t_.type = head_type;
            mhead_t_.offset = 0;
            mhead_t_.shape = {(uint64_t) N, (uint64_t) dvocab_.size()};
            mhead_t_.bytes = dvocab_.size() * rb;
        }
    }
    mtp_on_ = true;
    if (g_draft_state) bind_draft(*g_draft_state);
    {
#if defined(STRATA_Q4_LITE)
        const int ty = te_stream_ ? te_type_ : T("token_embd.weight").type;
#else
        const int ty = T("token_embd.weight").type;
#endif
        const int ok_types[] = {30, 8, 2, 6, 20, 23, 42, 21, 11, 12, 13, 14, 18};
        const char* e = std::getenv("STRATA_METAL_MTP_CHAIN");
        chain_ = !(e && std::string(e) == "0") && std::find(std::begin(ok_types), std::end(ok_types), ty) != std::end(ok_types);
#if defined(STRATA_Q4_LITE)
        if (te_stream_ && !dvocab_.empty()) {
            const double t_eb = now_ms();
            memb_tab_ = A(dvocab_.size() * te_rb_ + 4096);
            dvocab_inv_.assign((size_t) n_vocab_, -1);
            for (size_t i = 0; i < dvocab_.size(); ++i) dvocab_inv_[(size_t) dvocab_[i]] = (int32_t) i;
            const unsigned nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
            std::atomic<bool> ok{true};
            std::vector<std::thread> th;
            for (unsigned k = 0; k < nth; ++k)
                th.emplace_back([&, k] {
                    uint8_t* dst_base = memb_tab_.as<uint8_t>();
                    for (size_t i = k; i < dvocab_.size(); i += nth) {
                        if (!st_->read(dst_base + i * te_rb_, te_rb_, te_off_ + (uint64_t) dvocab_[i] * te_rb_)) ok = false;
                    }
                });
            for (auto& t : th) t.join();
            if (!ok) { err = "metal mtp: failed reading compact token_embd subset"; return false; }
            std::fprintf(stderr, "strata metal: compact token_embd subset loaded (%.1f MB for %zu draft tokens in %.0f ms; saved %.1f MB vs full table)\n",
                         (dvocab_.size() * te_rb_) / 1e6, dvocab_.size(), now_ms() - t_eb,
                         ((double) ((size_t) n_vocab_ - dvocab_.size()) * te_rb_) / 1e6);
        } else if (te_stream_ && dvocab_.empty()) {
            chain_ = false;
        }
#endif
        if (chain_) {
            {
                const strata_metal::MslLib L = strata_metal::lib_mtp_chain(engine_msl_dir());
                lchain_ = cx_->compile(L.files, L.prelude);
            }
#if defined(STRATA_Q4_LITE)
            dout_ = A(4 * 2 * (size_t) MAXT); dprob_ = A(4 * MAXT); posv_ = A(4 * N);
#else
            dout_ = A(4 * MAXT); dprob_ = A(4 * MAXT); posv_ = A(4 * N);
#endif
            for (int i = 0; i < N; ++i) posv_.as<float>()[i] = (float) i;
            dmap_ = A(4 * std::max<size_t>(1, dvocab_.size()));
            if (!dvocab_.empty()) std::memcpy(dmap_.as<int32_t>(), dvocab_.data(), 4 * dvocab_.size());
            // parity: a few tokens' embeddings, GPU vs the host's dequant (the per-step path's)
#if defined(STRATA_Q4_LITE)
            const size_t rb = te_stream_ ? te_rb_ : ref::row_bytes(ty, N);
            const bool use_compact = te_stream_ && memb_tab_.handle != nullptr;
            constexpr int kProbeN = 8;
            const int32_t probe_full[kProbeN] = {0, 1, 271, 760, 6511, 11751, 100000, (int32_t) n_vocab_ - 1};
            double worst = 0.0;
            std::vector<float> ref_row(N);
            for (int k = 0; k < kProbeN; ++k) {
                const int32_t idx = use_compact ? (int32_t) ((size_t) k * (dvocab_.size() - 1) / (kProbeN - 1)) : probe_full[k];
                const int32_t tok_id = use_compact ? dvocab_[(size_t) idx] : idx;
                dout_.as<int32_t>()[use_compact ? MAXT : 0] = idx;
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                mtl::Dispatch d;
                d.p = P(lchain_, "mtp_embed_" + std::to_string(ty), {}, "mtp_embed_" + std::to_string(ty));
                struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) rb, 0};
                if (use_compact) d.args = {mtl::Arg::B(memb_tab_, 0), mtl::Arg::B(dout_, (size_t) MAXT * 4), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
                else d.args = {mtl::Arg::B(W_, T("token_embd.weight").offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
                d.tg[0] = 256;
                push(ds, d);
                cx_->run_graph(ds);
                dequant_embd_row(tok_id, ref_row.data());
                for (int i = 0; i < N; ++i) worst = std::max(worst, (double) std::fabs(ref_row[i] - memb_.as<float>()[i]));
            }
            std::fprintf(stderr, "strata metal: MTP draft round in one command buffer (embedding type %d on the GPU%s: max "
                                 "|GPU - host| %.3g over %d rows)\n", ty, use_compact ? " [compact]" : "", worst, kProbeN);
#else
            const gguf::Tensor& te = T("token_embd.weight");
            const size_t rb = ref::row_bytes(te.type, N);
            constexpr int kProbeN = 8;
            const int32_t probe[kProbeN] = {0, 1, 271, 760, 6511, 11751, 100000, (int32_t) n_vocab_ - 1};
            double worst = 0.0;
            std::vector<float> ref_row(N);
            for (int k = 0; k < kProbeN; ++k) {
                dout_.as<int32_t>()[0] = probe[k];
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                mtl::Dispatch d;
                d.p = P(lchain_, "mtp_embed_" + std::to_string(ty), {}, "mtp_embed_" + std::to_string(ty));
                struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) rb, 0};
                d.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
                d.tg[0] = 256;
                push(ds, d);
                cx_->run_graph(ds);
                ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) probe[k] * rb, ref_row.data(), N);
                for (int i = 0; i < N; ++i) worst = std::max(worst, (double) std::fabs(ref_row[i] - memb_.as<float>()[i]));
            }
            std::fprintf(stderr, "strata metal: MTP draft round in one command buffer (embedding type %d on the GPU: max "
                                 "|GPU - host| %.3g over %d rows)\n", ty, worst, kProbeN);
#endif
            if (worst > 1e-6) {
                std::fprintf(stderr, "strata metal: the GPU embedding differs from the host's: a command buffer per step\n");
                chain_ = false;
            }
        }
    }
    const int draft_head_type = dvocab_.empty() ? T("output.weight").type : mhead_t_.type;
    std::fprintf(stderr, "strata metal: MTP draft layer from %s (%.2f GB, %zu norms folded), draft head over %s tokens (%s)\n",
                 gguf_path.c_str(), fm_.file_bytes / 1e9, mnorm_off_.size(),
                 dvocab_.empty() ? "all" : std::to_string(dvocab_.size()).c_str(), ref::type_name(draft_head_type));
    return true;
}

void Window::gr_read_m(std::vector<mtl::Dispatch>& ds, const std::string& pre, mtl::Buffer& Rb, const mtl::Buffer& bo,
                       const mtl::Buffer& inj_in, const mtl::Buffer& inj_out, bool apply, const Act& out, bool final_,
                       int ntok) {
    const gguf::Tensor& tdn = TQ(pre + ".input_mix_weight_down.weight");
    const gguf::Tensor& tup = TQ(pre + ".input_mix_weight_up.weight");
    const gguf::Tensor& tin = final_ ? tdn : TQ(pre + ".block_inject_weight.weight");
    const bool q8 = tdn.type == ref::Q8_0 && tup.type == ref::Q8_0 && tin.type == ref::Q8_0;
    const mtl::Buffer& WB = mq8t_.count(pre + ".input_mix_weight_down.weight") ? mq8_ : Wm_;
    GrArgs a{N, HC, LR, (uint32_t) ntok, apply ? 1u : 0u, eps_};
    mtl::Dispatch d1;
    d1.p = P(lib_, k_norm(), {}, k_norm());
    d1.args = {mtl::Arg::B(Rb), mtl::Arg::B(bo), mtl::Arg::B(inj_in), mtl::Arg::B(mnorm_, NM(pre + ".hc_norm.weight")),
               mtl::Arg::B(xn_), mtl::Arg::V(a)};
    d1.grid[0] = HC; d1.grid[1] = ntok; d1.tg[0] = 256;
    push(ds, d1);
    mtl::Dispatch d2;
    const bool wide = kqp_metal_on_ && ntok > 8;
    const bool use_grd_sg = kqp_metal_on_ && ntok > 8 && q8;
    const bool use_gru_sg = kqp_metal_on_ && ntok > 8 && q8;
    const char* dn = use_grd_sg ? "gr_down_sg_q8"
                                : (wide ? (q8 ? "gr_downw_q8_8_8" : "gr_downw_8_8") : (q8 ? "gr_down_q8_8_8" : "gr_down_8_8"));
    d2.p = P(lib_, dn, mtl::Constants().i(1, ntok), std::string(dn) + "#" + std::to_string(ntok));
    d2.args = {mtl::Arg::B(WB, tdn.offset), mtl::Arg::B(WB, tin.offset), mtl::Arg::B(xn_), mtl::Arg::B(lo_),
               mtl::Arg::B(inj_out), mtl::Arg::V(a)};
    d2.grid[0] = use_grd_sg ? (LR + HC + 7) / 8 : (LR + HC);
    d2.grid[1] = use_grd_sg ? (uint32_t) ((ntok + 15) / 16) : 1u;
    d2.tg[0] = use_grd_sg ? 128 : 256;
    push(ds, d2);
    mtl::Dispatch d3;
    const char* up = use_gru_sg ? "gr_up_sg_q8" : (wide ? (q8 ? "gr_upw_q8" : "gr_upw") : (q8 ? "gr_up_q8" : "gr_up"));
    const std::string upkey = std::string(up) + "#" + std::to_string(ntok);
    const bool up_mtp_h = !wide && !use_gru_sg;
    d3.p = P(lib_, up, up_mtp_h ? mtp_x16c(mtl::Constants().i(1, ntok)) : mtl::Constants().i(1, ntok),
             up_mtp_h ? mtp_x16k(upkey) : upkey);
    GrArgs au = a;
    au.n_tok = MAXT;
    d3.args = {mtl::Arg::B(WB, tup.offset), mtl::Arg::B(lo_), mtl::Arg::B(xn_), mtl::Arg::B(out.b), mtl::Arg::V(au)};
    d3.grid[0] = N / 16; d3.tg[0] = 256;
    push(ds, d3);
}

void Window::mtp_encode(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, size_t src_off, int n, const int32_t* tokens,
                        int64_t cell0, bool full, int erow, int slot) {
    struct RmsArgs { uint32_t n; float eps; };
    struct XpArgs { uint32_t n, n_tok, plane_tok, stride, kind; int32_t k16; };
    struct CombArgs { uint32_t n, hc, n_tok, h_stride; };
    // ---- the embedding rows (host tokens: dequantized on the CPU into the shared buffer)
#if defined(STRATA_Q4_LITE)
    if (tokens)
        for (int i = 0; i < n; ++i)
            dequant_embd_row(tokens[i], (membp_ ? *membp_ : memb_).as<float>() + (size_t) (erow + i) * N);
#else
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    if (tokens)
        for (int i = 0; i < n; ++i)
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[i] * rb,
                         (membp_ ? *membp_ : memb_).as<float>() + (size_t) (erow + i) * N, N);
#endif
    const std::string L = "mtp.layers.0.";
    auto rms = [&](const mtl::Buffer& x, size_t xo, const std::string& w, mtl::Buffer& y, int width, int rows) {
        mtl::Dispatch d;
        const int nj = width % 256 == 0 ? width / 256 : 0;
        const bool rms_batched = ldb_ && (nj == 8 || nj == 10 || nj == 32 || nj == 40);
        const std::string rk = rms_batched ? "mtp_rms_b" + std::to_string(nj) : "mtp_rms";   // (loads batched: same values)
        d.p = P(lmtp_, rk, {}, rk);
        RmsArgs a{(uint32_t) width, eps_};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(mnorm_, NM(w)), mtl::Arg::B(y), mtl::Arg::V(a)};
        d.grid[0] = rows; d.tg[0] = 256;
        push(ds, d);
    };
    auto xp = [&](const mtl::Buffer& x, size_t xo, const Act& out, int width, int rows, int stride, int ty) {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_xprep", {}, "mtp_xprep");
        XpArgs a{(uint32_t) width, (uint32_t) rows, MAXT, (uint32_t) stride, (uint32_t) xkind(ty),
                 mtp_f16() ? x16_kind(ty) : -1};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(out.b), mtl::Arg::V(a)};
        d.grid[0] = (width / 16 * rows + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    };
    auto gm = [&](const std::string& name, const Act& x, const mtl::Buffer& y, size_t y_stride, int rows, size_t y_off = 0) {
        // a GEMV on the MTP model's tensor (the window's gemv() reads the main model's buffer)
        const gguf::Tensor& tt = TQ(name);
        const int n_in = (int) tt.shape[0], n_out = tt.shape.size() > 1 ? (int) tt.shape[1] : 1, ty = tt.type;
        int Lq = 16, Rr = 1, S = 4, K = 1;
        if (n_in >= 6144) { Lq = 32; Rr = 1; S = 8; K = 2; }
        else if (n_in == 640) { Lq = 8; Rr = 1; S = 4; K = 1; }
        else if (n_out <= 640 || ty == ref::Q2_0 || ty == ref::BF16) { Lq = 32; Rr = 1; S = 4; K = 1; }
        const bool wide_g = kqp_metal_on_ && rows > 8;
        const int k16 = (!wide_g && mtp_f16() && x.n == n_in) ? x16_kind(ty) : -1;
        const bool f16 = k16 >= 0 && gemv16_tile(Lq, Rr, S, K);
        const std::string fn = std::string(wide_g ? "gemvw_" : (f16 ? "gemv16_" : "gemv_")) + std::to_string(ty) + "_" + std::to_string(Lq) + "_" +
                               std::to_string(Rr) + "_" + std::to_string(S) + "_" + std::to_string(K);
        GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows, (uint32_t) ref::row_bytes(ty, n_in), (uint32_t) n_in,
                   (uint32_t) y_stride};
        mtl::Dispatch d;
        d.p = P(lib_, fn, mtl::Constants().i(0, rows), fn + "#" + std::to_string(rows));
        const mtl::Arg xa = f16 ? mtl::Arg::B(x.b, x.x16_bytes() + (size_t) k16 * 2 * MAXT * n_in)
                                : mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty));
        d.args = {mtl::Arg::B(MB(name), tt.offset), xa, mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        const int rpt = (S / K) * (32 / Lq) * Rr;
        d.grid[0] = (n_out + rpt - 1) / rpt; d.tg[0] = S * 32;
        push(ds, d);
    };
    // ---- e = fc_embedding(rms(embed(tok)) * (1 + w)),  h = fc_hidden per stream (rms_10240(R) * (1 + w)),  R = h + e
    rms(membp_ ? *membp_ : memb_, (size_t) erow * N * 4, "mtp.pre_fc_norm_embedding.weight", men_, N, n);
    xp(men_, 0, XEn_, N, n, N, TQ("mtp.fc_embedding.weight").type);
    gm("mtp.fc_embedding.weight", XEn_, me2_, N, n);
    rms(srcR, src_off, "mtp.pre_fc_norm_hidden.weight", mhn_, HC * N, n);
    const bool batch_hidden = HC > 1 && HC <= MAXT && n * HC <= (kqp_metal_on_ ? MAXT : 8);
    if (batch_hidden) {
        // The GEMV decodes each weight unit once for every row in the batch. Flatten [token][stream] in mhn_ and
        // keep that order through mh2_; mtp_combine recognizes the zero stride and scatters it back to [token][stream].
        xp(mhn_, 0, XHn_, N, n * HC, N, TQ("mtp.fc_hidden.weight").type);
        gm("mtp.fc_hidden.weight", XHn_, mh2_, N, n * HC);
    } else {
        for (int c = 0; c < HC; ++c) {
            xp(mhn_, (size_t) c * N * 4, XHn_, N, n, HC * N, TQ("mtp.fc_hidden.weight").type);
            gm("mtp.fc_hidden.weight", XHn_, mh2_, (size_t) N, n, (size_t) c * MAXT * N * 4);
        }
    }
    {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_combine", {}, "mtp_combine");
        CombArgs a{N, HC, (uint32_t) n, batch_hidden ? 0u : (uint32_t) (MAXT * N)};
        d.args = {mtl::Arg::B(mh2_), mtl::Arg::B(me2_), mtl::Arg::B(mR_), mtl::Arg::V(a)};
        d.grid[0] = (n * HC * N + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    }
    // ---- the attention hyper-connection, K/V (and the indexer keys) into the layer's own cache
    gr_read_m(ds, L + "attn_hyper_connection", mR_, mbo_, minj_[1], minj_[0], false, XA_, false, n);
    gm(L + "self_attn.k_proj.weight", XA_, kcur_, G_KV, n);
    nb_ = true;
    gm(L + "self_attn.v_proj.weight", XA_, vcur_, G_KV, n);
    nb_ = true;
    gm(L + "self_attn.indexer.index_qk_proj.weight", XA_, midx_, G_IQR + G_ID, n);
    if (full) {
        nb_ = true;
        gm(L + "self_attn.q_proj.weight", XA_, qfull_, G_QFULL, n);
    }
    QsaArgs qa{(uint32_t) cell0, 0, (uint32_t) max_cells_, (uint32_t) n, eps_};
    {
        mtl::Dispatch d;
        mtl::Constants mq_c = qsa_c();
        std::string mq_k = qsa_k();
        if (mtp_ring_mask_) { mq_c.u(31, mtp_ring_mask_); mq_k += "#ring"; }
        d.p = P(lqsa_, "qsa_prep", mq_c, mq_k);
        d.args = {mtl::Arg::B(qfull_), mtl::Arg::B(kcur_), mtl::Arg::B(vcur_), mtl::Arg::B(midx_), mtl::Arg::B(midx_, G_IQR * 4),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.q_norm.weight")), mtl::Arg::B(mnorm_, NM(L + "self_attn.k_norm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.q_layernorm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.k_layernorm.weight")),
                  mtl::Arg::B(cs_), mtl::Arg::B(qcur_), mtl::Arg::B(qidx_), mtl::Arg::B(mkq_[0]), mtl::Arg::B(mvq_[0]),
                  mtl::Arg::B(mksc_[0]), mtl::Arg::B(mvsc_[0]), mtl::Arg::B(mtail_[0]), mtl::Arg::B(mdead_[0]),
                  mtl::Arg::B(mpooled_[0]), mtl::Arg::V(qa), mtl::Arg::B(mrope_)};
        d.grid[0] = G_QPREP - 1; d.grid[1] = n; d.tg[0] = 256;   // MTP has no indexer: skip QSA_KEYS_ROW / mpooled_
        push(ds, d);
        if (mtp_ring_mask_ && !mtp_ring_pos_.empty()) {
            for (int i = 0; i < n; ++i)
                mtp_ring_pos_[(size_t) ((cell0 + i) & (int64_t) mtp_ring_mask_)] = cell0 + i;
        }
    }
    if (!full) return;
    // ---- dense attention over the window of cells up to this one (the draft layer's rule), the output gate, o_proj
    {
        int* ids = mqids_.as<int>() + (size_t) slot * G_BUD;
        int64_t first = std::max<int64_t>(0, cell0 - 2050);
        if (mtp_ring_mask_ && !mtp_ring_pos_.empty()) {
            int64_t valid_first = cell0;
            while (valid_first > first &&
                   mtp_ring_pos_[(size_t) ((valid_first - 1) & (int64_t) mtp_ring_mask_)] == valid_first - 1)
                --valid_first;
            first = valid_first;
        }
        for (int64_t c = first; c <= cell0; ++c)
            ids[c - first] = mtp_ring_mask_ ? (int) (c & (int64_t) mtp_ring_mask_) : (int) c;
        const int64_t attn_cells = cell0 - first + 1;
        QsaArgs qat = qa;
        qat.pos0 = (uint32_t) (attn_cells - 1);
        mtl::Dispatch at;
        at.p = P(lqsa_, "qsa_attn", {}, "qsa_attn");
        at.args = {mtl::Arg::B(qcur_), mtl::Arg::B(mkq_[0]), mtl::Arg::B(mvq_[0]), mtl::Arg::B(mksc_[0]), mtl::Arg::B(mvsc_[0]),
                   mtl::Arg::B(mqids_, (size_t) slot * G_BUD * 4), mtl::Arg::B(part_), mtl::Arg::V(qat)};
        // qsa_merge derives this same runtime chunk count from attn_cells and reads only these partial slots.
        at.grid[0] = (uint32_t) ((attn_cells + geo::QCH - 1) / geo::QCH);
        at.grid[1] = G_QKV; at.grid[2] = 1; at.tg[0] = 256;
        push(ds, at);
        mtl::Dispatch m;
        m.p = P(lqsa_, "qsa_merge", mtp_x16c(), mtp_x16k("qsa_merge"));
        QsaArgs am = qat;
        am.n_tok = MAXT;
        m.args = {mtl::Arg::B(part_), mtl::Arg::B(qfull_), mtl::Arg::B(XQ_.b), mtl::Arg::V(am)};
        m.grid[0] = G_QH; m.grid[1] = 1; m.tg[0] = 256;
        push(ds, m);
        gm(L + "self_attn.o_proj.weight", XQ_, mbo_, N, 1);
    }
    // ---- the MLP hyper-connection (the attention write folded in), the MoE, the write + final mixer, the head
    gr_read_m(ds, L + "mlp_hyper_connection", mR_, mbo_, minj_[0], minj_[1], true, XF_, false, 1);
    gm(L + "mlp.gate.weight", XF_, logits_, 512, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert.gate_proj.weight", XF_, gsh_, NFF, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert.up_proj.weight", XF_, ush_, NFF, 1);
    nb_ = true;
    gm(L + "mlp.shared_expert_gate.weight", XF_, sg_, 1, 1);
    if (mtp_sx_) {
        // MTP.strata: the draft layer's routed experts through q4m_moe.metal on the sidecar's own Section 4 (layer 0), the rest as the GGUF path
        MoeArgs a{};
        a.n_embd = N; a.n_ff = NFF; a.n_tok = 1; a.topk = TOPK; a.n_expert = NEXP_SX;
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", mtp_x16c(), mtp_x16k("swiglu_prep"));
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16; d.grid[1] = 1; d.tg[0] = 16;
            push(ds, d);
        }
        gm(L + "mlp.shared_expert.down_proj.weight", XH_, ysh_, N, 1);
        struct SxArgs { int32_t layer_base, topk, n_embd, n_ff, n_tok, sxd; } sa{0, TOPK, N, NFF, 1, 0};   // MTP.strata expert bodies carry no S_xd
        auto one = [&](const char* name, std::initializer_list<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
            mtl::Dispatch d;
            d.p = P(lsx_, name, {}, name);
            d.args = args;
            d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = tg;
            push(ds, d);
        };
        const int nn = N;
        one("q4m_fwht128", {mtl::Arg::B(XF_.b), mtl::Arg::B(sxr_), mtl::Arg::V(nn)}, (N / 128 + 3) / 4, 1, 128);
        one("q4m_moe_gu", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(sxr_), mtl::Arg::B(sgu_), mtl::Arg::V(sa)}, (2 * NFF + 3) / 4, TOPK, 128);
        one("q4m_moe_act", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(sgu_), mtl::Arg::B(h_), mtl::Arg::V(sa)}, TOPK, 1, 32 * (NFF / 128));
        one("q4m_moe_dn", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::V(sa)}, (N + 3) / 4, TOPK, 128);
        one("q4m_combine", {mtl::Arg::B(ye_), mtl::Arg::B(wts_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(mbo_), mtl::Arg::V(sa)}, (N + 255) / 256, 1, 256);
    }
    if (!mtp_sx_) {
        MoeArgs a{};
        const gguf::Tensor &tgu = TM(L + "mlp.experts.gate_up_proj"), &td = TM(L + "mlp.experts.down_proj");
        a.gu_row = (uint32_t) ref::row_bytes(tgu.type, N);
        a.d_row = (uint32_t) ref::row_bytes(td.type, NFF);
        a.gate_off = tgu.offset;
        a.up_off = tgu.offset + (uint64_t) NFF * a.gu_row;   // [gate rows | up rows] per expert
        a.down_off = td.offset;
        a.gu_stride = (uint64_t) a.gu_row * 2 * NFF;
        a.d_stride = (uint64_t) a.d_row * N;
        a.n_embd = N; a.n_ff = NFF; a.n_tok = 1; a.topk = TOPK; a.n_expert = NEXP;   // (the draft layer: its own 512 experts)
        const bool dq2 = td.type == ref::Q2_0;
        const int gl = 32, gr = 1, gs = 4, ds_ = 4;
        // the down tile: Q2_0 8,1; else 4,2 - but on the M4 (no M5 layout) Q5_1 4,1 and Q8_0 8,1 (4,2 spills there:
        // 24-36 GB/s, mac-kern 513fc615)
        const bool m4 = !m5_layout();
        int dl = dq2 || (m4 && td.type == ref::Q8_0) ? 8 : 4;
        int dr = dq2 || (m4 && (td.type == ref::Q8_0 || td.type == ref::Q5_1 || td.type == ref::Q5_0)) ? 1 : 2;
        if (m4 && td.type == ref::Q5_K) {
            const char* e = std::getenv("STRATA_METAL_MTP_Q5K_DN_TILE");
            const std::string tile = e ? e : "4,1";
            if (tile == "8,1") { dl = 8; dr = 1; }
            else if (tile == "4,2") { dl = 4; dr = 2; }
            else { dl = 4; dr = 1; }
        }
        a.gx_gu = NFF / (gs * (32 / gl) * gr);
        a.gx_dn = N / (ds_ * (32 / dl) * dr);
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", mtp_x16c(), mtp_x16k("swiglu_prep"));
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16; d.grid[1] = 1; d.tg[0] = 16;
            push(ds, d);
        }
        const std::string gun = "moe_gu_" + std::to_string(tgu.type) + "_" + std::to_string(gl) + "_" + std::to_string(gr) +
                                "_" + std::to_string(gs);
        const std::string dnn = "moe_down_" + std::to_string(dq2 ? 142 : td.type) + "_" + std::to_string(dl) + "_" +
                                std::to_string(dr) + "_" + std::to_string(ds_);
        mtl::Dispatch g;
        g.p = P(lib_, gun, mtl::Constants().b(23, metal_ctab()), gun + (metal_ctab() ? "#ct" : ""));
        g.args = {mtl::Arg::B(Wm_), mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tgu.type)), mtl::Arg::B(h_), mtl::Arg::B(plan_),
                  mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
        g.tg[0] = 32 * gs;
        g.indirect = &plan_;
        g.ind_off = P_IGU * 4;
        push(ds, g);
        nb_ = true;
        gm(L + "mlp.shared_expert.down_proj.weight", XH_, ysh_, N, 1);
        mtl::Dispatch dd;
        dd.p = P(lib_, dnn, {}, dnn);
        dd.args = {mtl::Arg::B(Wm_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(h_)};
        dd.tg[0] = 32 * ds_;
        dd.indirect = &plan_;
        dd.ind_off = P_IDN * 4;
        push(ds, dd);
        GlueArgs ca{N, 1, N, TOPK};
        mtl::Dispatch cb;
        cb.p = P(lib_, k_comb(), {}, k_comb());
        cb.args = {mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(mbo_), mtl::Arg::V(ca)};
        cb.grid[0] = (N + 255) / 256; cb.tg[0] = 256;
        push(ds, cb);
    }
    // the layer's write (R updated in place: the next draft step's input residual) and the final mixer
    gr_read_m(ds, "mtp.hyper_connection_mixer", mR_, mbo_, minj_[1], minj_[0], true, XA_, true, 1);
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    if (dvocab_.empty()) gemv(ds, T("output.weight"), XA_, mlm_, (size_t) n_vocab_, 1, 0, nullptr, true);
    else gemv(ds, mhead_t_, XA_, mlm_, (size_t) nv, 1, 0, &mhead_, true);
    {
        ArgArgs a{(uint32_t) nv, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(mlm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120; d1.grid[1] = 1; d1.tg[0] = 256;
        push(ds, d1);
        if (!chain_) {
            d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
            d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
            d2.grid[0] = 1; d2.tg[0] = 256;
            push(ds, d2);
        }
    }
}

// the prompt's K/V: cell cell0 + i pairs the main window's final residual row i with the token at cell0 + i + 1.
// Only the rows from first_needed on are computed (MtpDrafter::first_needed_for, #6415): the draft attention never reads earlier cells.
bool Window::mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t first_needed, std::string& err) {
    if (!mtp_on_) { err = "metal mtp: not loaded"; return false; }
    const int64_t start = std::max<int64_t>(0, first_needed - cell0);
    if (start >= n) return true;
    mtp_wait();   // (the previous chunk's rows share the cache, the scratch and the embedding rows)
    const int64_t count = n - start;
    mrope_sync(cell0 + start, count);
    // every group of kMtpChunk rows in one command buffer: the embedding rows of all of them in mpemb_ (row c - start + i)
    if ((int64_t) mpemb_rows_ < count) {
        if (mpemb_rows_ > 0) cx_->free(mpemb_);
        mpemb_rows_ = (size_t) std::max<int64_t>(count, 64);
        mpemb_ = cx_->alloc(4 * mpemb_rows_ * N);
    }
    membp_ = &mpemb_;
    std::vector<mtl::Dispatch> ds;
    nb_ = false;
    constexpr int64_t kMtpChunk = 8;   // gr_read_m / gm() use the 1..8-token kernels
    for (int64_t c = start; c < n; c += kMtpChunk) {
        const int k = (int) std::min<int64_t>(kMtpChunk, n - c);
        mtp_encode(ds, mpsrc_ ? *mpsrc_ : mtp_src_ ? *mtp_src_ : R_, (size_t) c * HC * N * 4, k, next_tokens + c,
                   cell0 + c, false, (int) (c - start), 0);
    }
    membp_ = nullptr;
    if (mtp_ovl_ && mpsrc_ == &pb_.R && pb_.R2.handle != nullptr && !mrope_on()) mtp_async_ = cx_->run_graph_async(ds);
    else cx_->run_graph(ds);
    return true;
}

void Window::mtp_pick(std::vector<mtl::Dispatch>& ds, int j, bool embed) {
    struct PickArgs { uint32_t nv, j, use_map, parts, raw_off; };
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    mtl::Dispatch d;
    d.p = P(lchain_, "mtp_pick", {}, "mtp_pick");
#if defined(STRATA_Q4_LITE)
    PickArgs pa{(uint32_t) nv, (uint32_t) j, dvocab_.empty() ? 0u : 1u, 120,
                (te_stream_ && memb_tab_.handle != nullptr) ? (uint32_t) MAXT : 0u};
#else
    PickArgs pa{(uint32_t) nv, (uint32_t) j, dvocab_.empty() ? 0u : 1u, 120, 0u};
#endif
    d.args = {mtl::Arg::B(mlm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(dmap_), mtl::Arg::B(dout_),
              mtl::Arg::B(dprob_), mtl::Arg::V(pa)};
    d.tg[0] = 1024;
    push(ds, d);
    if (!embed) return;
#if defined(STRATA_Q4_LITE)
    const int ty = te_stream_ ? te_type_ : T("token_embd.weight").type;
    const size_t rb = te_stream_ ? te_rb_ : ref::row_bytes(ty, N);
    struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) rb, (uint32_t) j};
    mtl::Dispatch e;
    const std::string fn = "mtp_embed_" + std::to_string(ty);
    e.p = P(lchain_, fn, {}, fn);
    if (te_stream_ && memb_tab_.handle != nullptr)
        e.args = {mtl::Arg::B(memb_tab_, 0), mtl::Arg::B(dout_, (size_t) MAXT * 4), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
    else
        e.args = {mtl::Arg::B(W_, T("token_embd.weight").offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
#else
    const gguf::Tensor& te = T("token_embd.weight");
    struct EmbArgs { uint32_t n, row_bytes, j; } ea{(uint32_t) N, (uint32_t) ref::row_bytes(te.type, N), (uint32_t) j};
    mtl::Dispatch e;
    const std::string fn = "mtp_embed_" + std::to_string(te.type);
    e.p = P(lchain_, fn, {}, fn);
    e.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(dout_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
#endif
    e.tg[0] = 256;
    push(ds, e);
}

// One round (mtp.hpp's draft()): the window's rows 0..a-1 caught up (K/V), then the full layer on row a (draft 0) and
// on its own output for the next drafts.  By default the whole round is one command buffer (the pick, its
// probability and the next step's embedding on the GPU); STRATA_METAL_MTP_CHAIN=0: a command buffer per step, the
// host picking and dequantizing.  The embedding rows: the catch-up's at memb_ rows 0..a-1, draft 0's at row a.
bool Window::mtp_draft(int Tn, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs,
                       float min_p, int* n_drafts, std::string& err) {
    if (!mtp_on_) { err = "metal mtp: not loaded"; return false; }
    (void) Tn;
    mrope_sync(p, a + max_steps + 1);
    int n = 0;
    int32_t tok = tokens[a];
#if defined(STRATA_Q4_LITE)
    auto first_step = [&](std::vector<mtl::Dispatch>& ds) {
        // #12415 (#12372, #12423): as in mtp_prefill, gr_read_m / gm use at most eight rows. Keep
        // each chunk's embeddings distinct until the command buffer runs.
        constexpr int chunk = strata::kernels::kVerifyNarrowT;
        for (int c = 0; c < a; c += chunk) {
            mtp_encode(ds, R_, (size_t) c * HC * N * 4, std::min(chunk, a - c),
                       tokens + c, p + c, false, c);
        }
        mtp_encode(ds, R_, (size_t) a * HC * N * 4, 1, &tok, p + a, true, a, 0);
    };
#endif
    if (chain_ && max_steps > 0) {
        auto add_step = [&](std::vector<mtl::Dispatch>& ds, int j) {
            if (j == 0) {
#if defined(STRATA_Q4_LITE)
                first_step(ds);
#else
                if (a > 0) mtp_encode(ds, R_, 0, a, tokens, p, false);
                mtp_encode(ds, R_, (size_t) a * HC * N * 4, 1, &tok, p + a, true, a, 0);
#endif
            } else {
                mtp_encode(ds, mR_, 0, 1, nullptr, p + a + j, true, 0, j);
            }
            mtp_pick(ds, j, j + 1 < max_steps);
        };
        if (min_p <= 0.0f) {
            // The common path stays one command buffer: each next embedding remains on the GPU.
            std::vector<mtl::Dispatch> ds;
            nb_ = false;
            for (int j = 0; j < max_steps; ++j) add_step(ds, j);
            cx_->run_graph(ds);
            n = max_steps;
        } else {
            // With a probability floor, finish and inspect each pick before building the next full draft step.
            // This keeps the old prefix rule while avoiding GPU work for steps that cannot enter the verify window.
            for (int j = 0; j < max_steps; ++j) {
                std::vector<mtl::Dispatch> ds;
                nb_ = false;
                add_step(ds, j);
                cx_->run_graph(ds);
                const float pj = dprob_.as<float>()[j];
                drafts[j] = dout_.as<int32_t>()[j];
                if (probs) probs[j] = pj;
                ++n;
                if (pj < min_p) break;
            }
        }
        for (int j = 0; j < n; ++j) {
            const float pj = dprob_.as<float>()[j];
            drafts[j] = dout_.as<int32_t>()[j];
            if (probs) probs[j] = pj;
        }
        if (n_drafts) *n_drafts = n;
        return true;
    }
    for (int j = 0; j < max_steps; ++j) {
        std::vector<mtl::Dispatch> ds;
        nb_ = false;
        if (j == 0) {
#if defined(STRATA_Q4_LITE)
            first_step(ds);
#else
            if (a > 0) mtp_encode(ds, R_, 0, a, tokens, p, false);
            mtp_encode(ds, R_, (size_t) a * HC * N * 4, 1, &tok, p + a, true, a, 0);
#endif
        } else {
            mtp_encode(ds, mR_, 0, 1, &tok, p + a + j, true);
        }
        cx_->run_graph(ds);
        const int32_t di = tokout_.as<int32_t>()[0];
        const int32_t d = dvocab_.empty() ? di : dvocab_[(size_t) di];
        // the draft's probability: softmax of the draft head's logits at the pick
        const float* lg = mlm_.as<float>();
        const float mx = lg[di];
        const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
        double s = 0.0;
        for (int64_t i = 0; i < nv; ++i) s += std::exp((double) (lg[i] - mx));
        const float pj = (float) (1.0 / s);
        drafts[j] = d;
        if (probs) probs[j] = pj;
        tok = d;
        ++n;
        if (min_p > 0.0f && pj < min_p) break;
    }
    if (n_drafts) *n_drafts = n;
    return true;
}

void Window::mtp_reset_slot(int b) {
    if (b >= 0 && (size_t) b < mtp_slot_floor_.size()) mtp_slot_floor_[(size_t) b] = -1;
}

bool Window::ensure_mtp_ring(std::string& err) {
    if (mtp_ring_init_) return true;
    if (!mtp_on_ || !kqp_metal_on_ || !bigs_ok_ || sets_.size() <= 1) {
        err = "metal batch mtp: prerequisites not ready";
        return false;
    }
    const size_t NSET = 1 + (size_t) std::max(0, g_slot_cap);
    auto R256 = [](size_t b) { return (b + 255) / 256 * 256; };
    st_mkq_ = R256((size_t) kMtpRingCells * G_QKV * G_QD);
    st_msc_ = R256(2 * (size_t) kMtpRingCells * G_QKV * 4);
    auto A = [&](size_t bytes) { return cx_->alloc(bytes); };
    mkqBig_ = A(st_mkq_ * NSET);
    mvqBig_ = A(st_mkq_ * NSET);
    mkscBig_ = A(st_msc_ * NSET);
    mvscBig_ = A(st_msc_ * NSET);
    const size_t rinfo_slice = 4 * (size_t) (8 + 4 * MAXT);
    const size_t n_slices = (size_t) (kMtpBatchMaxSteps + 1);   // slice 0 = catch-up, slices 1..kMtpBatchMaxSteps = drafts
    mrinfo_ = A(rinfo_slice * n_slices);
    mrinfo_attn_ = A(rinfo_slice * n_slices);
    mqids_b_ = A(4 * (size_t) MAXT * G_BUD * (size_t) kMtpBatchMaxSteps);
    mR_in_ = A(4 * (size_t) MAXT * HC * N);
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    mlm_b_ = A(4 * (size_t) MAXT * (size_t) nv);
#if defined(STRATA_Q4_LITE)
    dout_b_ = A(4 * 2 * (size_t) kMtpBatchMaxSteps * MAXT);
#else
    dout_b_ = A(4 * (size_t) kMtpBatchMaxSteps * MAXT);
#endif
    dprob_b_ = A(4 * (size_t) kMtpBatchMaxSteps * MAXT);
    mtp_slot_floor_.assign(sets_.size(), -1);
    mtp_ring_init_ = true;
    std::fprintf(stderr, "strata metal: batched sliding-ring MTP active (%d cells/slot, %.1f MiB total for %zu slots, head %lld)\n",
                 kMtpRingCells, (double) (2 * st_mkq_ + 2 * st_msc_) * (double) NSET / 1048576.0, sets_.size() - 1, (long long) nv);
    return true;
}

void Window::mtp_encode_batch(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& srcR, int n, const int32_t* tokens,
                              int slice, bool full) {
    struct RmsArgs { uint32_t n; float eps; };
    struct XpArgs { uint32_t n, n_tok, plane_tok, stride; };
    struct CombArgs { uint32_t n, hc, n_tok, h_stride; };
#if defined(STRATA_Q4_LITE)
    if (tokens)
        for (int i = 0; i < n; ++i)
            dequant_embd_row(tokens[i], memb_.as<float>() + (size_t) i * N);
#else
    const gguf::Tensor& te = T("token_embd.weight");
    const size_t rb = ref::row_bytes(te.type, N);
    if (tokens)
        for (int i = 0; i < n; ++i)
            ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[i] * rb,
                         memb_.as<float>() + (size_t) i * N, N);
#endif
    const std::string L = "mtp.layers.0.";
    auto rms = [&](const mtl::Buffer& x, size_t xo, const std::string& w, mtl::Buffer& y, int width, int rows) {
        mtl::Dispatch d;
        const char* rk = ldb_ && width == geo::N && geo::N == 2560 ? "mtp_rms_b10" : ldb_ && width == geo::HCD && geo::HCD == 10240 ? "mtp_rms_b40" : "mtp_rms";
        d.p = P(lmtp_, rk, {}, rk);
        RmsArgs a{(uint32_t) width, eps_};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(mnorm_, NM(w)), mtl::Arg::B(y), mtl::Arg::V(a)};
        d.grid[0] = rows; d.tg[0] = 256;
        push(ds, d);
    };
    auto xp = [&](const mtl::Buffer& x, size_t xo, const Act& out, int width, int rows, int stride) {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_xprep", {}, "mtp_xprep");
        XpArgs a{(uint32_t) width, (uint32_t) rows, MAXT, (uint32_t) stride};
        d.args = {mtl::Arg::B(x, xo), mtl::Arg::B(out.b), mtl::Arg::V(a)};
        d.grid[0] = (width / 16 * rows + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    };
    auto gm = [&](const std::string& name, const Act& x, const mtl::Buffer& y, size_t y_stride, int rows, size_t y_off = 0) {
        const gguf::Tensor& tt = TQ(name);
        const int n_in = (int) tt.shape[0], n_out = tt.shape.size() > 1 ? (int) tt.shape[1] : 1, ty = tt.type;
        if (kqp_metal_on_ && rows >= 8 && (ty == ref::Q8_0 || ty == ref::F32 || ty == ref::BF16)) {
            if (n_out <= 640 && n_in % 32 == 0) {
                const std::string fn = "gemvsg_sm_" + std::to_string(ty);
                GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows, (uint32_t) ref::row_bytes(ty, n_in), (uint32_t) n_in,
                           (uint32_t) y_stride};
                mtl::Dispatch d;
                d.p = P(lib_, fn, mtl::Constants().i(0, rows), fn + "#" + std::to_string(rows));
                d.args = {mtl::Arg::B(MB(name), tt.offset), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
                          mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
                d.grid[0] = (n_out + 7) / 8;
                d.grid[1] = (uint32_t) ((rows + 15) / 16);
                d.tg[0] = 128;
                push(ds, d);
                return;
            }
            if (ty == ref::Q8_0 && n_in % 32 == 0) {
                const std::string fn = "gemvsg_8_16_1_2";
                GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows, (uint32_t) ref::row_bytes(ty, n_in), (uint32_t) n_in,
                           (uint32_t) y_stride};
                mtl::Dispatch d;
                d.p = P(lib_, fn, mtl::Constants().i(0, rows), fn + "#" + std::to_string(rows));
                d.args = {mtl::Arg::B(MB(name), tt.offset), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
                          mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
                d.grid[0] = (n_out + 15) / 16;
                d.grid[1] = (uint32_t) ((rows + 31) / 32);
                d.tg[0] = 256;
                push(ds, d);
                return;
            }
        }
        int Lq = 16, Rr = 1, S = 4, K = 1;
        if (n_in >= 6144) { Lq = 32; Rr = 1; S = 8; K = 2; }
        else if (n_in == 640) { Lq = 8; Rr = 1; S = 4; K = 1; }
        else if (n_out <= 640 || ty == ref::Q2_0 || ty == ref::BF16) { Lq = 32; Rr = 1; S = 4; K = 1; }
        const bool wide_g = rows > 8;
        const std::string fn = (wide_g ? "gemvw_" : "gemv_") + std::to_string(ty) + "_" + std::to_string(Lq) + "_" + std::to_string(Rr) + "_" +
                               std::to_string(S) + "_" + std::to_string(K);
        GemvArgs a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) rows, (uint32_t) ref::row_bytes(ty, n_in), (uint32_t) n_in,
                   (uint32_t) y_stride};
        mtl::Dispatch d;
        d.p = P(lib_, fn, mtl::Constants().i(0, rows), fn + "#" + std::to_string(rows));
        d.args = {mtl::Arg::B(MB(name), tt.offset), mtl::Arg::B(x.b, x.plane_bytes() * xkind(ty)),
                  mtl::Arg::B(x.b, x.plane_bytes() * 4), mtl::Arg::B(y, y_off), mtl::Arg::V(a)};
        const int rpt = (S / K) * (32 / Lq) * Rr;
        d.grid[0] = (n_out + rpt - 1) / rpt; d.tg[0] = S * 32;
        push(ds, d);
    };
    const size_t ri_off = (size_t) slice * 4 * (size_t) (8 + 4 * MAXT);
    rms(memb_, 0, "mtp.pre_fc_norm_embedding.weight", men_, N, n);
    xp(men_, 0, XEn_, N, n, N);
    gm("mtp.fc_embedding.weight", XEn_, me2_, N, n);
    rms(srcR, 0, "mtp.pre_fc_norm_hidden.weight", mhn_, HC * N, n);
    for (int c = 0; c < HC; ++c) {
        xp(mhn_, (size_t) c * N * 4, XHn_, N, n, HC * N);
        gm("mtp.fc_hidden.weight", XHn_, mh2_, N, n, (size_t) c * MAXT * N * 4);
    }
    {
        mtl::Dispatch d;
        d.p = P(lmtp_, "mtp_combine", {}, "mtp_combine");
        CombArgs a{N, HC, (uint32_t) n, (uint32_t) (MAXT * N)};
        d.args = {mtl::Arg::B(mh2_), mtl::Arg::B(me2_), mtl::Arg::B(mR_), mtl::Arg::V(a)};
        d.grid[0] = (n * HC * N + 255) / 256; d.tg[0] = 256;
        push(ds, d);
    }
    gr_read_m(ds, L + "attn_hyper_connection", mR_, mbo_, minj_[1], minj_[0], false, XA_, false, n);
    gm(L + "self_attn.k_proj.weight", XA_, kcur_, G_KV, n);
    nb_ = true;
    gm(L + "self_attn.v_proj.weight", XA_, vcur_, G_KV, n);
    nb_ = true;
    gm(L + "self_attn.indexer.index_qk_proj.weight", XA_, midx_, G_IQR + G_ID, n);
    if (full) {
        nb_ = true;
        gm(L + "self_attn.q_proj.weight", XA_, qfull_, G_QFULL, n);
    }
    const mtl::Constants rc = mtl::Constants().b(30, true);
    QsaArgs qa{0, 0, (uint32_t) kMtpRingCells, (uint32_t) n, eps_};
    {
        mtl::Dispatch d;
        d.p = P(lqsa_, "qsa_prep", rc, "qsa_prep#rows");
        d.args = {mtl::Arg::B(qfull_), mtl::Arg::B(kcur_), mtl::Arg::B(vcur_), mtl::Arg::B(midx_), mtl::Arg::B(midx_, G_IQR * 4),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.q_norm.weight")), mtl::Arg::B(mnorm_, NM(L + "self_attn.k_norm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.q_layernorm.weight")),
                  mtl::Arg::B(mnorm_, NM(L + "self_attn.indexer.k_layernorm.weight")),
                  mtl::Arg::B(cs_), mtl::Arg::B(qcur_), mtl::Arg::B(qidx_), mtl::Arg::B(mkqBig_), mtl::Arg::B(mvqBig_),
                  mtl::Arg::B(mkscBig_), mtl::Arg::B(mvscBig_), mtl::Arg::B(mtail_[0]), mtl::Arg::B(mdead_[0]),
                  mtl::Arg::B(mpooled_[0]), mtl::Arg::V(qa), mtl::Arg::B(mrope_), mtl::Arg::B(mrinfo_, ri_off)};
        d.grid[0] = G_QPREP; d.grid[1] = n; d.tg[0] = 256;
        push(ds, d);
    }
    if (!full) return;
    {
        const size_t qids_off = (size_t) (slice - 1) * MAXT * G_BUD * 4;
        mtl::Dispatch at;
        at.p = P(lqsa_, "qsa_attn", rc, "qsa_attn#rows");
        at.args = {mtl::Arg::B(qcur_), mtl::Arg::B(mkqBig_), mtl::Arg::B(mvqBig_), mtl::Arg::B(mkscBig_), mtl::Arg::B(mvscBig_),
                   mtl::Arg::B(mqids_b_, qids_off), mtl::Arg::B(part_), mtl::Arg::V(qa), mtl::Arg::B(mrinfo_attn_, ri_off)};
        at.grid[0] = (uint32_t) ((kMtpRingCells + 63) / 64); at.grid[1] = G_QKV; at.grid[2] = n; at.tg[0] = 256;
        push(ds, at);
        mtl::Dispatch m;
        m.p = P(lqsa_, "qsa_merge", rc, "qsa_merge#rows");
        QsaArgs am = qa;
        am.n_tok = MAXT;
        m.args = {mtl::Arg::B(part_), mtl::Arg::B(qfull_), mtl::Arg::B(XQ_.b), mtl::Arg::V(am), mtl::Arg::B(mrinfo_attn_, ri_off)};
        m.grid[0] = G_QH; m.grid[1] = n; m.tg[0] = 256;
        push(ds, m);
        gm(L + "self_attn.o_proj.weight", XQ_, mbo_, N, n);
    }
    gr_read_m(ds, L + "mlp_hyper_connection", mR_, mbo_, minj_[0], minj_[1], true, XF_, false, n);
    gm(L + "mlp.gate.weight", XF_, logits_, 512, n);
    nb_ = true;
    gm(L + "mlp.shared_expert.gate_proj.weight", XF_, gsh_, NFF, n);
    nb_ = true;
    gm(L + "mlp.shared_expert.up_proj.weight", XF_, ush_, NFF, n);
    nb_ = true;
    gm(L + "mlp.shared_expert_gate.weight", XF_, sg_, 1, n);
    if (mtp_sx_) {
        MoeArgs a{};
        a.n_embd = N; a.n_ff = NFF; a.n_tok = n; a.topk = TOPK; a.n_expert = NEXP_SX;
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", {}, "swiglu_prep");
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16; d.grid[1] = n; d.tg[0] = 16;
            push(ds, d);
        }
        gm(L + "mlp.shared_expert.down_proj.weight", XH_, ysh_, N, n);
        struct SxArgs { int32_t layer_base, topk, n_embd, n_ff, n_tok, sxd; } sa{0, TOPK, N, NFF, n, 0};
        const int P_ = n * TOPK;
        auto one = [&](const char* name, std::initializer_list<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
            mtl::Dispatch d;
            d.p = P(lsx_, name, {}, name);
            d.args = args;
            d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = tg;
            push(ds, d);
        };
        const int nn = N;
        one("q4m_fwht128", {mtl::Arg::B(XF_.b), mtl::Arg::B(sxr_), mtl::Arg::V(nn)}, (N / 128 + 3) / 4, (uint32_t) n, 128);
        if (n > 1 && sxg_.handle) {
            one("q4m_g_clear", {mtl::Arg::B(sxg_)}, 4, 1, 256);
            one("q4m_g_hist", {mtl::Arg::B(ids_), mtl::Arg::B(sxg_), mtl::Arg::V(sa)}, (uint32_t) ((P_ + 255) / 256), 1, 256);
            one("q4m_g_scan", {mtl::Arg::B(sxg_)}, 1, 1, 256);
            one("q4m_g_scatter", {mtl::Arg::B(ids_), mtl::Arg::B(sxg_), mtl::Arg::V(sa)}, (uint32_t) ((P_ + 255) / 256), 1, 256);
            one("q4m_moe_gu_t", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(sxg_), mtl::Arg::B(sxr_), mtl::Arg::B(sgu_), mtl::Arg::V(sa)}, (2 * NFF + 3) / 4, (uint32_t) NEXP_SX, 128);
            one("q4m_moe_act", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(sgu_), mtl::Arg::B(h_), mtl::Arg::V(sa)}, (uint32_t) P_, 1, 32 * (NFF / 128));
            one("q4m_moe_dn_t", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(sxg_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::V(sa)}, (N + 3) / 4, (uint32_t) NEXP_SX, 128);
        } else {
            one("q4m_moe_gu", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(sxr_), mtl::Arg::B(sgu_), mtl::Arg::V(sa)}, (2 * NFF + 3) / 4, (uint32_t) P_, 128);
            one("q4m_moe_act", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(sgu_), mtl::Arg::B(h_), mtl::Arg::V(sa)}, (uint32_t) P_, 1, 32 * (NFF / 128));
            one("q4m_moe_dn", {mtl::Arg::B(sxm4_), mtl::Arg::B(sxmd_), mtl::Arg::B(ids_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::V(sa)}, (N + 3) / 4, (uint32_t) P_, 128);
        }
        one("q4m_combine", {mtl::Arg::B(ye_), mtl::Arg::B(wts_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(mbo_), mtl::Arg::V(sa)}, (uint32_t) ((n * N + 255) / 256), 1, 256);
    } else {
        MoeArgs a{};
        const gguf::Tensor &tgu = TM(L + "mlp.experts.gate_up_proj"), &td = TM(L + "mlp.experts.down_proj");
        a.gu_row = (uint32_t) ref::row_bytes(tgu.type, N);
        a.d_row = (uint32_t) ref::row_bytes(td.type, NFF);
        a.gate_off = tgu.offset;
        a.up_off = tgu.offset + (uint64_t) NFF * a.gu_row;
        a.down_off = td.offset;
        a.gu_stride = (uint64_t) a.gu_row * 2 * NFF;
        a.d_stride = (uint64_t) a.d_row * N;
        a.n_embd = N; a.n_ff = NFF; a.n_tok = n; a.topk = TOPK; a.n_expert = NEXP;
        const bool dq2 = td.type == ref::Q2_0;
        const int gl = 32, gr = 1, gs = 4, ds_ = 4;
        const bool m4 = !m5_layout();
        const int dl = dq2 || (m4 && td.type == ref::Q8_0) ? 8 : 4,
                  dr = dq2 || (m4 && (td.type == ref::Q8_0 || td.type == ref::Q5_1 || td.type == ref::Q5_0)) ? 1 : 2;
        a.gx_gu = NFF / (gs * (32 / gl) * gr);
        a.gx_dn = N / (ds_ * (32 / dl) * dr);
        mtl::Dispatch r;
        r.p = P(lib_, "moe_route", {}, "moe_route");
        r.args = {mtl::Arg::B(logits_), mtl::Arg::B(ids_), mtl::Arg::B(wts_), mtl::Arg::B(plan_), mtl::Arg::V(a)};
        r.tg[0] = 512;
        push(ds, r);
        {
            GlueArgs ga{NFF, MAXT, N, TOPK};
            mtl::Dispatch d;
            d.p = P(lib_, "swiglu_prep", {}, "swiglu_prep");
            d.args = {mtl::Arg::B(gsh_), mtl::Arg::B(ush_), mtl::Arg::B(XH_.b), mtl::Arg::V(ga)};
            d.grid[0] = NFF / 16; d.grid[1] = n; d.tg[0] = 16;
            nb_ = true;
            push(ds, d);
        }
        const std::string gun = "moe_gu_" + std::to_string(tgu.type) + "_" + std::to_string(gl) + "_" + std::to_string(gr) +
                                "_" + std::to_string(gs);
        const std::string dnn = "moe_down_" + std::to_string(dq2 ? 142 : td.type) + "_" + std::to_string(dl) + "_" +
                                std::to_string(dr) + "_" + std::to_string(ds_);
        mtl::Dispatch g;
        g.p = P(lib_, gun, mtl::Constants().b(23, metal_ctab()), gun + (metal_ctab() ? "#ct" : ""));
        g.args = {mtl::Arg::B(Wm_), mtl::Arg::B(XF_.b, XF_.plane_bytes() * xkind(tgu.type)), mtl::Arg::B(h_), mtl::Arg::B(plan_),
                  mtl::Arg::V(a), mtl::Arg::B(XF_.b, XF_.plane_bytes() * 4)};
        g.tg[0] = 32 * gs;
        g.indirect = &plan_;
        g.ind_off = P_IGU * 4;
        push(ds, g);
        nb_ = true;
        gm(L + "mlp.shared_expert.down_proj.weight", XH_, ysh_, N, n);
        mtl::Dispatch dd;
        dd.p = P(lib_, dnn, {}, dnn);
        dd.args = {mtl::Arg::B(Wm_), mtl::Arg::B(h_), mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::V(a), mtl::Arg::B(h_)};
        dd.tg[0] = 32 * ds_;
        dd.indirect = &plan_;
        dd.ind_off = P_IDN * 4;
        push(ds, dd);
        GlueArgs ca{N, (uint32_t) n, N, TOPK};
        mtl::Dispatch cb;
        cb.p = P(lib_, k_comb(), {}, k_comb());
        cb.args = {mtl::Arg::B(ye_), mtl::Arg::B(plan_), mtl::Arg::B(ysh_), mtl::Arg::B(sg_), mtl::Arg::B(mbo_), mtl::Arg::V(ca)};
        cb.grid[0] = (uint32_t) ((n * N + 255) / 256); cb.tg[0] = 256;
        push(ds, cb);
    }
    gr_read_m(ds, "mtp.hyper_connection_mixer", mR_, mbo_, minj_[1], minj_[0], true, XA_, true, n);
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
    if (dvocab_.empty()) gemv(ds, T("output.weight"), XA_, mlm_b_, (size_t) n_vocab_, n);
    else gemv(ds, mhead_t_, XA_, mlm_b_, (size_t) nv, n, 0, &mhead_);
    {
        ArgArgs a{(uint32_t) nv, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", {}, "argmax_part");
        d1.args = {mtl::Arg::B(mlm_b_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.grid[0] = 120; d1.grid[1] = n; d1.tg[0] = 256;
        push(ds, d1);
        d2.p = P(lsmp_, "argmax_final", {}, "argmax_final");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.grid[0] = n; d2.tg[0] = 256;
        push(ds, d2);
    }
}

bool Window::mtp_draft_slots(int A, const int* slots, const int* first_row, const int* keep, const int32_t* tok_rows,
                             const int64_t* pos0, int max_steps, int32_t* out_drafts, float* out_probs, float min_p,
                             int* out_n, std::string& err) {
    if (A < 1 || A > MAXT || max_steps < 1) { err = "metal batch mtp: invalid batch size or steps"; return false; }
    if (!chain_) { err = "metal batch mtp: requires GPU chain embedding"; return false; }
    if (!ensure_mtp_ring(err)) return false;
    const int steps = std::min(max_steps, kMtpBatchMaxSteps);
    const size_t ri_words = (size_t) (8 + 4 * MAXT);
    auto init_ri_hdr = [&](uint32_t* h) {
        h[0] = (uint32_t) st_mkq_; h[1] = (uint32_t) (st_msc_ / 2);
        h[2] = 0; h[3] = 0; h[4] = 0; h[5] = 0; h[6] = 0; h[7] = 0;
    };
    // Initialize floor on first draft for a slot
    for (int i = 0; i < A; ++i) {
        const int b = slots[i];
        if (b < 0 || (size_t) b >= mtp_slot_floor_.size()) { err = "metal batch mtp: slot out of range"; return false; }
        if (mtp_slot_floor_[(size_t) b] < 0 || mtp_slot_floor_[(size_t) b] > pos0[i])
            mtp_slot_floor_[(size_t) b] = pos0[i];
    }
    const size_t r_row_bytes = (size_t) HC * N * 4;
    // Slice 0: optional catch-up rows (keep[i] - 1 rows per slot where keep[i] > 1)
    int n_cu = 0;
    int32_t cu_tok[MAXT];
    uint32_t* ri0 = mrinfo_.as<uint32_t>();
    init_ri_hdr(ri0);
    for (int i = 0; i < A; ++i) {
        const int set = slots[i] + 1;
        for (int r = 0; r + 1 < keep[i]; ++r) {
            if (n_cu >= MAXT) break;
            std::memcpy(mR_in_.as<uint8_t>() + (size_t) n_cu * r_row_bytes,
                        R_.as<uint8_t>() + (size_t) (first_row[i] + r) * r_row_bytes, r_row_bytes);
            cu_tok[n_cu] = tok_rows[first_row[i] + r];
            ri0[8 + 4 * n_cu + 0] = (uint32_t) set;
            ri0[8 + 4 * n_cu + 1] = (uint32_t) (pos0[i] + r);
            ri0[8 + 4 * n_cu + 2] = 0;
            ri0[8 + 4 * n_cu + 3] = 0;
            ++n_cu;
        }
    }
    std::vector<mtl::Dispatch> ds;
    nb_ = false;
    if (n_cu > 0) {
        mtp_encode_batch(ds, mR_in_, n_cu, cu_tok, 0, false);
    }
    // Prepare slices 1..steps for all A frontier slots
    int32_t fr_tok[MAXT];
    for (int j = 0; j < steps; ++j) {
        uint32_t* rip = mrinfo_.as<uint32_t>() + (size_t) (j + 1) * ri_words;
        uint32_t* ria = mrinfo_attn_.as<uint32_t>() + (size_t) (j + 1) * ri_words;
        init_ri_hdr(rip);
        init_ri_hdr(ria);
        int* qids = mqids_b_.as<int>() + (size_t) j * MAXT * G_BUD;
        for (int i = 0; i < A; ++i) {
            const int b = slots[i];
            const int set = b + 1;
            const int64_t cell = pos0[i] + (keep[i] - 1) + j;
            const int64_t fl = mtp_slot_floor_[(size_t) b];
            const int L = (int) std::min<int64_t>((int64_t) kMtpRingCells, std::max<int64_t>(1, cell - fl + 1));
            const int64_t c0 = cell - L + 1;
            rip[8 + 4 * i + 0] = (uint32_t) set;
            rip[8 + 4 * i + 1] = (uint32_t) cell;
            rip[8 + 4 * i + 2] = 0;
            rip[8 + 4 * i + 3] = 0;
            ria[8 + 4 * i + 0] = (uint32_t) set;
            ria[8 + 4 * i + 1] = (uint32_t) (L - 1);
            ria[8 + 4 * i + 2] = 0;
            ria[8 + 4 * i + 3] = 0;
            int* row_q = qids + (size_t) i * G_BUD;
            for (int c = 0; c < L; ++c) row_q[c] = (int) ((c0 + c) % kMtpRingCells);
            if (j == 0) fr_tok[i] = tok_rows[first_row[i] + keep[i] - 1];
        }
    }
    // Wait: if n_cu > 0, mR_in_ is read by slice 0 inside the SAME command buffer!
    // So if n_cu > 0 we run slice 0 first, then overwrite mR_in_ with frontier rows and run slices 1..steps in 1 command buffer!
    if (n_cu > 0) {
        cx_->run_graph(ds);
        ds.clear();
        nb_ = false;
    }
    for (int i = 0; i < A; ++i)
        std::memcpy(mR_in_.as<uint8_t>() + (size_t) i * r_row_bytes,
                    R_.as<uint8_t>() + (size_t) (first_row[i] + keep[i] - 1) * r_row_bytes, r_row_bytes);
    const int64_t nv = dvocab_.empty() ? n_vocab_ : (int64_t) dvocab_.size();
#if defined(STRATA_Q4_LITE)
    const int te_ty = te_stream_ ? te_type_ : T("token_embd.weight").type;
    const uint32_t rb = (uint32_t) (te_stream_ ? te_rb_ : ref::row_bytes(te_ty, N));
    const std::string emb_fn = "mtp_embed_batch_" + std::to_string(te_ty);
    const bool use_compact_b = te_stream_ && memb_tab_.handle != nullptr;
#else
    const gguf::Tensor& te = T("token_embd.weight");
    const uint32_t rb = (uint32_t) ref::row_bytes(te.type, N);
    const std::string emb_fn = "mtp_embed_batch_" + std::to_string(te.type);
#endif
    struct PickBatchArgs { uint32_t nv, j, use_map, stride, raw_steps; };
    struct EmbBatchArgs { uint32_t n, row_bytes, j, stride; };
    for (int j = 0; j < steps; ++j) {
        mtp_encode_batch(ds, j == 0 ? mR_in_ : mR_, A, j == 0 ? fr_tok : nullptr, j + 1, true);
        mtl::Dispatch pk;
        pk.p = P(lchain_, "mtp_pick_batch", {}, "mtp_pick_batch");
#if defined(STRATA_Q4_LITE)
        PickBatchArgs pa{(uint32_t) nv, (uint32_t) j, dvocab_.empty() ? 0u : 1u, (uint32_t) MAXT,
                         use_compact_b ? (uint32_t) kMtpBatchMaxSteps : 0u};
#else
        PickBatchArgs pa{(uint32_t) nv, (uint32_t) j, dvocab_.empty() ? 0u : 1u, (uint32_t) MAXT, 0u};
#endif
        pk.args = {mtl::Arg::B(mlm_b_), mtl::Arg::B(tokout_), mtl::Arg::B(dmap_), mtl::Arg::B(dout_b_), mtl::Arg::B(dprob_b_),
                   mtl::Arg::V(pa)};
        pk.grid[0] = (uint32_t) A;
        pk.tg[0] = 1024;
        push(ds, pk);
        if (j + 1 < steps) {
            mtl::Dispatch em;
            em.p = P(lchain_, emb_fn, {}, emb_fn);
            EmbBatchArgs ea{(uint32_t) N, rb, (uint32_t) j, (uint32_t) MAXT};
#if defined(STRATA_Q4_LITE)
            if (use_compact_b)
                em.args = {mtl::Arg::B(memb_tab_, 0), mtl::Arg::B(dout_b_, (size_t) kMtpBatchMaxSteps * MAXT * 4), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
            else
                em.args = {mtl::Arg::B(W_, T("token_embd.weight").offset), mtl::Arg::B(dout_b_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
#else
            em.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(dout_b_), mtl::Arg::B(posv_), mtl::Arg::B(memb_), mtl::Arg::V(ea)};
#endif
            em.grid[0] = (uint32_t) A;
            em.tg[0] = 256;
            push(ds, em);
        }
    }
    cx_->run_graph(ds);
    const int32_t* do_p = dout_b_.as<int32_t>();
    const float* dp_p = dprob_b_.as<float>();
    for (int i = 0; i < A; ++i) {
        int cnt = 0;
        for (int j = 0; j < steps; ++j) {
            const float pj = dp_p[j * MAXT + i];
            out_drafts[i * max_steps + j] = do_p[j * MAXT + i];
            if (out_probs) out_probs[i * max_steps + j] = pj;
            ++cnt;
            if (min_p > 0.0f && pj < min_p) break;
        }
        if (out_n) out_n[i] = cnt;
    }
    return true;
}

bool Window::copy_logits(int t, float* host) const {
    if (t < 0 || t >= last_head_T_) return false;
    if (!lm_valid_ || lm_rows_ <= t) materialize_lm(last_head_T_);
    std::memcpy(host, lm_.as<float>() + (size_t) t * n_vocab_, (size_t) n_vocab_ * 4);
    return true;
}


// ================================================================================== prompts through the matrix units
// A prompt chunk of T rows (mac-kern's tests/prompt_chain.cpp, on the engine's state): every dense matrix dequantized
// to fp16 once a chunk and multiplied on the matrix units (MPP), the GDN scan, QSA over the chunk, the routed experts
// as grouped GEMMs (v2 on the M4, v3 on the M5).  The GDN state, the conv history, the K/V and indexer cells and the
// PLE history are the decode window's own, so decoding goes on from them.  With SSD streaming the experts of a layer
// are put in place at the layer's handshake (the arena's misses) and the next layer's are streamed in behind it.
// STRATA_METAL_PROMPT_GEMM=0: prompts through the decode window (8 rows at a time).  Its numerics differ from the
// window's (fp16 operands): STRATA_METAL_PROMPT_GEMM_MIN (default 64) keeps shorter prompts on the window path.
namespace {
struct PgDq { uint32_t n_in, n_out, row_bytes, perm; };
struct PgGemm { int M, N, K, pad; };
struct PgQmm { int M, N, K, ldc; uint32_t row_bytes; int col_off; };
struct PgEpi { uint32_t n_tok, n_embd, hc, hc_lr; };
struct PgGdnP { uint32_t n_tok, h_k, h_v, channels; float eps; uint32_t f32; };
struct PgPlan { uint32_t n_ent, topk, n_expert, tm, n_blocks, gu_gx, dn_gx; };   // moe_mm.metal's MmPlanArgs
struct PgMm { uint64_t gate_off, up_off, down_off, gu_stride, d_stride; uint32_t gu_row, d_row, n_embd, n_ff; };
int pg_unit(int t) { return t == ref::Q2_0 || t == ref::IQ3_S || t == ref::BF16 || t == ref::F32 ? 16 : 32; }
}  // namespace

struct Window::PromptGemm {
    int MT = 0, QS = 128, TM = 16, maxrows = 0, nblk_max = 0;
    int lib = -1, lgdn = -1, lqsa = -1;
    bool k4 = false, gu_v3 = false, dn_v3 = false, flash = false, gdn_fused = false;
    mtl::Buffer slab;   // single backing MTLBuffer when region != nullptr (views use .bias to avoid illegal cross-MTLBuffer aliasing)
    mtl::Buffer R, bo, inj[2], xnh, V, loh, mixed, mixh, qkv, z, al, be, yf, ygh, gqn, gkn, gvc, ggb, gkq, go, yg, qfull, kcur, vcur,
        iqr, ikr, qcur, qcurh, qidx, scores, qids, part, XQ, xqh, logits, ids, wts, bcnt, boff, eoff, tiles, meta, stok, sw, pos,
        XS, HS, YE, yr, gsh, ush, hh, ys, sgv, emb, embh, pkey, pval, keyn, qn, gated, normW;
    mtl::Buffer WD, WU, Wqkv, Wz, Wal, Wbe, Wcat, Wout, Wq, Wk, Wv, Wiq, Wik, Wr, Wsg, Wshg, Wshu, Wshd, Wpk, Wpv;
    mtl::Buffer mixr;   // Gyro: the rotated gate/up input rows [MT][N]
};

int Window::prompt_chunk_rows() const { return pg_ ? pg_->MT : 0; }

bool Window::prompt_gemm_on(int64_t n) const {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_GEMM");
        return e ? std::string(e) != "0" : true;
    }();
    static const int64_t mn = [] {
        const char* e = std::getenv("STRATA_METAL_PROMPT_GEMM_MIN");
        return e ? (int64_t) std::atoll(e) : (int64_t) 64;
    }();
    return on && n >= mn && pg_ != nullptr;
}

// the prompt GEMMs' chunk (PromptGemm::MT)
int Window::prompt_gemm_rows() const {
    const char* ec = std::getenv("STRATA_METAL_PROMPT_CHUNK");
    // Streaming: every chunk makes one pass over the layer's experts that are not in the arena, so a longer chunk
    // streams each expert fewer times. M5 Max, UD-Q5, warm: 1024 -> 700 tok/s at 4K, 2048 -> 920, 4096 -> 1,100 (32K the
    // same). The longer chunk's buffers (4.3 GB) come out of the arena only while a prompt runs, so it is the default on a
    // big Mac; a small one keeps 1024 (the buffers would cost it cache).
    const uint64_t phys = metal_phys_bytes();
    const int stream_chunk = phys >= (96ull << 30) ? 4096 : (phys >= (22ull << 30) && max_cells_ <= 32768) ? 2048 : 1024;
    return std::max(64, ec ? std::atoi(ec) : (stream_ ? stream_chunk : 2048)) / 64 * 64;
}

bool Window::prompt_gemm_init(std::string& err) {
    if (pg_) return true;
    if (stream_ && !st_->ready()) return stream_arena(err);   // it makes the prompt buffers after the arena
    const int C = prompt_gemm_rows();
    auto pg = std::make_unique<PromptGemm>();
    PromptGemm& p = *pg;
    p.MT = C;
    p.QS = std::min(C, 128);
    {
        using namespace strata_metal;
        auto cc = [&](const MslLib& L) { return cx_->compile(L.files, L.prelude); };
        p.lib = cc(lib_prompt(kq_down_prelude(f_)));
        p.lgdn = cc(lib_prompt_gdn());
        p.lqsa = cc(lib_prompt_qsa());
    }
    p.k4 = ::coop_k4(*cx_);
    p.gdn_fused = gdn_fused_inputs(cx_->device_name());
    const char* eg = std::getenv("STRATA_METAL_PROMPT_EXPERTS");   // v2 | v3 (default: v3 with the M5's layout)
    p.gu_v3 = p.dn_v3 = eg ? std::string(eg) == "v3" : p.k4;
    if (T("blk.0.ffn_gate_exps.weight").type >= 144) p.gu_v3 = p.dn_v3 = false;   // the trellis experts have the v2 kernels only
    const char* eq = std::getenv("STRATA_METAL_PROMPT_QSA");       // v1 | flash (default: flash with the M5's layout)
    p.flash = eq ? std::string(eq) == "flash" : p.k4;
    const size_t MT = (size_t) C;
    p.maxrows = C * TOPK + nexp_ * p.TM;
    p.nblk_max = (C * TOPK + 1023) / 1024;
    const int MB = (int) max_cells_ / 4 + 2;
    // the buffers: measured first, then placed - on a streaming Mac inside the expert arena (a region of its slots
    // reserved only while a prompt runs: the prompt's scratch costs no decode memory), else allocated.
    // Non-overlapping phases (sequential W* buffers; GDN vs QSA vs MoE vs PLE-epilogue) share offsets within a single
    // backing slab so a 1024-row chunk borrows ~0.48 GB instead of ~1.24 GB.
    uint64_t need = 0;
    uint8_t* region = nullptr;
    bool measure = true;
    uint64_t cur = 0;
    auto AB = [&](size_t bytes) -> mtl::Buffer {
        const size_t b = (bytes + 16383) / 16384 * 16384;
        if (measure) {
            cur += b;
            if (cur > need) need = cur;
            return mtl::Buffer{};
        }
        if (region == nullptr) return cx_->alloc(bytes);
        mtl::Buffer r;
        r.handle = p.slab.handle;
        r.ptr = region + cur;
        r.bytes = b;
        r.bias = (size_t) cur;
        cur += b;
        return r;
    };
    auto F32 = [&](size_t n) { return AB(4 * n); };
    auto F16 = [&](size_t n) { return AB(2 * n); };
    auto make = [&] {
        cur = 0;
        const size_t mr = (size_t) p.maxrows;
        // Group 0: persistent across the chunk (p.meta first at bias==0 because indirect dispatch uses B(*d.indirect))
        p.meta = AB(64);
        p.R = F32(MT * HC * N); p.bo = F32(MT * N); p.inj[0] = F32(MT * HC); p.inj[1] = F32(MT * HC); p.xnh = F16(MT * HC * N);
        p.V = F32(MT * (LR + HC)); p.loh = F16(MT * LR); p.mixed = F32(MT * N); p.mixh = F16(MT * N);
        p.ids = AB(4 * MT * TOPK);
        if (had_on_) p.mixr = F32(MT * N);
        p.WD = F16((size_t) (LR + HC) * HC * N); p.WU = F16((size_t) HC * N * LR); p.Wsg = F16((size_t) N);
        if (ple_on_) {
            p.emb = F32(MT * N); p.embh = F16(MT * N); p.pkey = F32(MT * G_HCD); p.pval = F32(MT * N);
            p.normW = F32(MT * G_HCD);   // read on host after chunk to update pleHist_
        }
        // Group 1: sequential FP16 weight scratch (only one W* buffer is live at a time)
        const uint64_t w_base = cur;
        uint64_t w_end = w_base;
        auto W16 = [&](size_t n) {
            cur = w_base;
            mtl::Buffer r = F16(n);
            if (cur > w_end) w_end = cur;
            return r;
        };
        if (p.gdn_fused) p.Wcat = W16((size_t) G_GDNF * N);
        else { p.Wqkv = W16((size_t) G_CONV * N); p.Wz = W16((size_t) G_ZV * N); p.Wal = W16((size_t) G_HV * N); p.Wbe = W16((size_t) G_HV * N); }
        p.Wout = W16((size_t) N * G_QOUT);
        p.Wq = W16((size_t) G_QFULL * N); p.Wk = W16((size_t) G_KV * N); p.Wv = W16((size_t) G_KV * N); p.Wiq = W16((size_t) G_IQR * N);
        p.Wik = W16((size_t) G_ID * N); p.Wr = W16((size_t) nexp_ * N);
        p.Wshg = W16((size_t) NFF * N); p.Wshu = W16((size_t) NFF * N); p.Wshd = W16((size_t) N * NFF);
        if (ple_on_) { p.Wpk = W16((size_t) G_HCD * N); p.Wpv = W16((size_t) N * N); }
        cur = w_end;
        // Group 2: mutually exclusive sub-layer scratch phases (GDN vs QSA vs MoE vs PLE-epilogue)
        const uint64_t ph_base = cur;
        uint64_t ph_end = ph_base;
        // Phase A: GDN attention (l % 4 != 3)
        cur = ph_base;
        if (p.gdn_fused) p.yf = F32(MT * G_GDNF);
        else { p.qkv = F32(MT * G_CONV); p.z = F32(MT * G_ZV); p.al = F32(MT * G_HV); p.be = F32(MT * G_HV); }
        p.yg = F32(MT * G_ZV);
        p.ygh = F16(MT * G_ZV); p.gqn = F32(MT * G_HK * G_SS); p.gkn = F32(MT * G_HK * G_SS); p.gvc = F32(MT * G_ZV);
        p.ggb = F32(MT * G_HV * 2); p.gkq = F32(MT * G_HK); p.go = F32(MT * G_ZV);
        if (cur > ph_end) ph_end = cur;
        // Phase B: QSA attention (l % 4 == 3)
        cur = ph_base;
        p.qfull = F32(MT * G_QFULL); p.kcur = F32(MT * G_KV); p.vcur = F32(MT * G_KV); p.iqr = F32(MT * G_IQR); p.ikr = F32(MT * G_ID);
        p.qcur = F32(MT * G_QOUT); p.qcurh = F16(MT * G_QOUT); p.qidx = F32(MT * G_IH * G_ID); p.scores = F32((size_t) p.QS * (size_t) MB);
        p.qids = AB(4 * MT * G_BUD);
        p.part = p.flash ? F32(16) : F32((size_t) p.QS * G_QCHUNKS * G_QH * (G_QD + 2));
        p.XQ = F32(4 * MT * G_QOUT + 3 * (size_t) p.QS * G_QOUT + MT * G_QOUT / 16); p.xqh = F16(MT * G_QOUT);
        if (cur > ph_end) ph_end = cur;
        // Phase C: MoE FFN (and final gr_norm into p.YE after all layers)
        cur = ph_base;
        p.logits = F32(MT * nexp_); p.wts = F32(MT * TOPK);
        p.bcnt = AB(4 * (size_t) p.nblk_max * nexp_); p.boff = AB(4 * (size_t) p.nblk_max * nexp_);
        p.eoff = AB(4 * nexp_); p.tiles = AB(8 * (mr / p.TM + 1));
        p.stok = AB(4 * mr); p.sw = F32(mr); p.pos = AB(4 * MT * TOPK); p.XS = F16(mr * N); p.HS = F16(mr * NFF);
        p.YE = F32(mr * N); p.yr = F32(MT * N); p.gsh = F32(MT * NFF); p.ush = F32(MT * NFF); p.hh = F16(MT * NFF);
        p.ys = F32(MT * N); p.sgv = F32(MT);
        if (cur > ph_end) ph_end = cur;
        // Phase D: PLE layer-0 epilogue scratch (runs after layer 0 MoE finishes, before layer 1 starts)
        if (ple_on_) {
            cur = ph_base;
            p.keyn = F32(MT * G_HCD); p.qn = F32(MT * G_HCD); p.gated = F32(MT * G_HCD);
            if (cur > ph_end) ph_end = cur;
        }
        cur = ph_end;
    };
    make();
    measure = false;
    if (stream_) {
        region = st_->region(need);
        if (region == nullptr) { err = "metal prompt: no arena region for the prompt buffers"; return false; }
        p.slab = cx_->wrap(region, (size_t) need);
    }
    make();
    pg_ = pg.release();
    static const bool pg_v6_log = !(std::getenv("STRATA_METAL_PG_V6") && std::string(std::getenv("STRATA_METAL_PG_V6")) == "0");
    const char* exp_mode = p.gu_v3 ? "v3" : (pg_v6_log && (N % 64 == 0) && (NFF % 64 == 0) ? "v6-m3" : "v2");
    std::fprintf(stderr, "strata metal: prompts on the matrix units in chunks of %d (experts %s, QSA %s, matmul2d layout %s; "
                         "%.2f GB of buffers%s)\n", C, exp_mode, p.flash ? "flash" : "v1", p.k4 ? "K4" : "other",
                 need / 1e9, stream_ ? ", in the expert arena while a prompt runs" : "");
    (void) err;
    return true;
}

bool Window::prompt_chunk(const int32_t* tokens, int Tn, int64_t pos0, std::string& err) {
    PromptGemm& p = *pg_;
    // p.meta's indirect grids are mm_scan's to write, one layer's worth per layer (it knows the tile count, and the
    // plan carries the grid x of that layer's tiles): the gate/up grid is not one number for the whole chunk, since
    // the tile is chosen from the layer's quant type and the K-quants take TN 16 where the rest take 64.
    auto TN = [this](const std::string& n) -> const gguf::Tensor& { return this->T(n); };
    if (Tn < 1 || Tn > p.MT) { err = "metal prompt: chunk size out of range"; return false; }
    if (pos0 + Tn + 1 >= max_cells_) { err = "metal prompt: the chunk runs past the context"; return false; }
    if (stream_ && !st_->ready() && !stream_arena(err)) return false;
    if (!stream_) resident_purge();
    if (pend_fold_ > 0) {   // the last decode window's commit, still pending
        std::vector<mtl::Dispatch> fd;
        nb_ = false;
        fold(fd, pend_fold_, 1 - hp_);
        cx_->run_graph(fd);
        pend_fold_ = 0;
    }
    const int T = Tn;
    // ---- the embeddings into every stream, the PLE rows
    {
#if defined(STRATA_Q4_LITE)
        mrope_sync(pos0, T);
        for (int t = 0; t < T; ++t) {
            float* r = p.R.as<float>() + (size_t) t * HC * N;
            if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
            else dequant_embd_row(tokens[t], r);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
#else
        const gguf::Tensor& te = TN("token_embd.weight");
        const size_t rb = ref::row_bytes(te.type, N);
        mrope_sync(pos0, T);
        for (int t = 0; t < T; ++t) {
            float* r = p.R.as<float>() + (size_t) t * HC * N;
            if (const float* img = img_row(pos0 + t)) std::memcpy(r, img, (size_t) N * 4);
            else ref::dequant(te.type, (const uint8_t*) W_.ptr + te.offset + (size_t) tokens[t] * rb, r, N);
            for (int c = 1; c < HC; ++c) std::memcpy(r + (size_t) c * N, r, (size_t) N * 4);
        }
#endif
    }
    strata::core::SessionState& ss = *ss_;
    if (ple_on_) {
        std::vector<uint32_t> rows((size_t) T * strata::kernels::PLE_N_HEADS);
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            strata::kernels::ngram_rows(&tokens[t], prev, 1, ss.ple.consts, rows.data() + (size_t) t * strata::kernels::PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        if (!ss.ple.table->gather_batch(rows.data(), (size_t) T, p.emb.as<float>(), err)) return false;
    }
    std::vector<mtl::Dispatch> ds;
    std::vector<int> cuts;
    nb_ = false;
    auto D = [&](const mtl::Pipeline* pp, std::vector<mtl::Arg> a, uint32_t gx, uint32_t gy, uint32_t tg, uint32_t gz = 1) {
        mtl::Dispatch d;
        d.p = pp;
        d.args = std::move(a);
        d.grid[0] = gx; d.grid[1] = gy; d.grid[2] = gz;
        d.tg[0] = tg;
        push(ds, d);
    };
    auto PP = [&](int lib, const std::string& fn, const mtl::Constants& c = {}, const std::string& key = "") {
        return P(lib, fn, c, "pg:" + (key.empty() ? fn : key));
    };
    auto gemm = [&](const mtl::Buffer& A, const mtl::Buffer& B, const mtl::Buffer& Y, int M, int Nn, int K) {
        const int tm = 64, tn = Nn <= 64 ? 32 : 64;
        const std::string fn = "gemm_f16_" + std::to_string(tm) + "_" + std::to_string(tn) + "_4";
        PgGemm g{M, Nn, K, 0};
        D(PP(p.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)}, (Nn + tn - 1) / tn, (M + tm - 1) / tm, 128);
    };
    auto dqb = [&](const mtl::Buffer& src, size_t off, int type, int n_in, int n_out, const mtl::Buffer& out, size_t out_off = 0,
                   uint32_t perm = 0) {
        PgDq a{(uint32_t) n_in, (uint32_t) n_out, (uint32_t) ref::row_bytes(type, n_in), perm};
        D(PP(p.lib, "dq_f16_" + std::to_string(type)), {mtl::Arg::B(src, off), mtl::Arg::B(out, out_off), mtl::Arg::V(a)},
          (n_in / pg_unit(type) + 63) / 64, n_out, 64);
    };
    auto dq = [&](const gguf::Tensor& t, const mtl::Buffer& out, size_t out_off = 0, uint32_t perm = 0) {
        const int n_in = (int) t.shape[0], n_out = t.shape.size() > 1 ? (int) t.shape[1] : 1;
        if (hc_q8_ && q8off_.count(t.name)) dqb(Q8_, q8off_.at(t.name), ref::Q8_0, n_in, n_out, out, out_off, perm);
        else dqb(W_, t.offset, t.type, n_in, n_out, out, out_off, perm);
    };
    static const bool qmm_on = !(std::getenv("STRATA_METAL_PG_QMM") && std::string(std::getenv("STRATA_METAL_PG_QMM")) == "0");
    auto qmm_ok = [&](const gguf::Tensor& t, int M, int Nn, int K) -> bool {
        if (!qmm_on || p.k4 || M < 64 || (M & 63) != 0 || (K & 31) != 0) return false;
        const int ty = (hc_q8_ && q8off_.count(t.name)) ? ref::Q8_0 : t.type;
        if (ty == ref::Q8_0 || ty == ref::BF16) return (Nn >= 64 && (Nn & 63) == 0) || Nn == 32;
        return false;
    };
    auto qmm_dispatch = [&](const mtl::Buffer& A, const gguf::Tensor& t, const mtl::Buffer& Y, int M, int Nn, int K,
                            int ldc = 0, int col_off = 0) {
        const bool is_hc_q8 = hc_q8_ && q8off_.count(t.name);
        const int ty = is_hc_q8 ? ref::Q8_0 : t.type;
        const mtl::Buffer& wb = is_hc_q8 ? Q8_ : W_;
        const size_t woff = is_hc_q8 ? q8off_.at(t.name) : (size_t) t.offset;
        const int tn = (Nn == 32) ? 32 : 64;
        const int sg = (tn == 32) ? 2 : 4;
        const std::string fn = (tn == 64)
                                   ? ("qmm_f16_" + std::to_string(ty) + "_64_64_4_k32")
                                   : ("qmm_f16_" + std::to_string(ty) + "_64_" + std::to_string(tn) + "_" + std::to_string(sg));
        PgQmm qa{M, Nn, K, ldc > 0 ? ldc : Nn, (uint32_t) ref::row_bytes(ty, K), col_off};
        D(PP(p.lib, fn), {mtl::Arg::B(A), mtl::Arg::B(wb, woff), mtl::Arg::B(Y), mtl::Arg::V(qa)},
          (uint32_t) (Nn / tn), (uint32_t) (M / 64), (uint32_t) (sg * 32));
    };
    auto dense_proj = [&](const mtl::Buffer& A, const gguf::Tensor& t, const mtl::Buffer& Wtmp, const mtl::Buffer& Y, int M, int Nn, int K) {
        if (qmm_ok(t, M, Nn, K)) { qmm_dispatch(A, t, Y, M, Nn, K); return; }
        dq(t, Wtmp);
        gemm(A, Wtmp, Y, M, Nn, K);
    };
    auto act16 = [&](const mtl::Buffer& x, const mtl::Buffer& xh, size_t n) {
        const uint32_t nn = (uint32_t) n;
        const uint32_t nitems = (nn >> 2) + (nn & 3u);
        D(PP(p.lib, "act_f16"), {mtl::Arg::B(x), mtl::Arg::B(xh), mtl::Arg::V(nn)}, (nitems + 255) / 256, 1, 256);
    };
    int ci = 0;
    auto hc_read = [&](const std::string& pre, bool apply) {
        const gguf::Tensor &tn = TN(pre + "_norm.weight"), &tdn = TN(pre + "_down.weight"), &tin = TN(pre + "_inject.weight"),
                           &tup = TN(pre + "_up.weight");
        const bool tdn_q8 = (hc_q8_ && q8off_.count(tdn.name)) || tdn.type == ref::Q8_0;
        const bool tin_q8 = (hc_q8_ && q8off_.count(tin.name)) || tin.type == ref::Q8_0;
        const bool tup_q8 = (hc_q8_ && q8off_.count(tup.name)) || tup.type == ref::Q8_0;
        const bool hc_qmm = qmm_on && !p.k4 && tdn_q8 && T >= 64 && (T & 63) == 0 && (LR & 63) == 0 && HC > 0 && HC < 8 && ((HC * N) & 31) == 0;
        const bool hc_dn_k32 = hc_qmm && tin_q8;
        const bool hc_up_qmm = qmm_on && !p.k4 && tup_q8 && T >= 64 && (T & 63) == 0 && (LR & 31) == 0 && ((HC * N) & 63) == 0;
        if (hc_dn_k32) {
            // Both down and inject read Q8_0 directly: zero dq_f16_8 calls.
        } else if (hc_qmm) {
            dq(tin, p.WD);
        } else {
            dq(tdn, p.WD);
            dq(tin, p.WD, (size_t) 2 * LR * HC * N);
        }
        if (!hc_up_qmm) dq(tup, p.WU, 0, HC);
        GrArgs a{N, HC, LR, (uint32_t) T, apply ? 1u : 0u, eps_};
        PgEpi ea{(uint32_t) T, N, HC, LR};
        D(PP(p.lib, "gr_norm_h"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                   mtl::Arg::B(p.xnh), mtl::Arg::V(a)}, HC, T, 256);
        if (hc_dn_k32) {
            const bool is_dn_q8 = hc_q8_ && q8off_.count(tdn.name);
            const bool is_in_q8 = hc_q8_ && q8off_.count(tin.name);
            const mtl::Buffer& wdn_b = is_dn_q8 ? Q8_ : W_;
            const size_t wdn_off = is_dn_q8 ? q8off_.at(tdn.name) : (size_t) tdn.offset;
            const mtl::Buffer& win_b = is_in_q8 ? Q8_ : W_;
            const size_t win_off = is_in_q8 ? q8off_.at(tin.name) : (size_t) tin.offset;
            PgQmm qa{T, LR, HC * N, LR + HC, (uint32_t) ref::row_bytes(ref::Q8_0, HC * N), 0};
            D(PP(p.lib, "qmm_hc_down_epi_q8_k32_64_64_4"),
              {mtl::Arg::B(p.xnh), mtl::Arg::B(wdn_b, wdn_off), mtl::Arg::B(win_b, win_off), mtl::Arg::B(p.loh),
               mtl::Arg::B(p.inj[1 - ci]), mtl::Arg::V(qa)},
              (uint32_t) (LR / 64 + 1), (uint32_t) (T / 64), 128u);
        } else if (hc_qmm) {
            const bool is_hc_q8 = hc_q8_ && q8off_.count(tdn.name);
            const mtl::Buffer& wb = is_hc_q8 ? Q8_ : W_;
            const size_t woff = is_hc_q8 ? q8off_.at(tdn.name) : (size_t) tdn.offset;
            PgQmm qa{T, LR, HC * N, LR + HC, (uint32_t) ref::row_bytes(ref::Q8_0, HC * N), 0};
            D(PP(p.lib, "qmm_hc_down_q8_64_64_4"),
              {mtl::Arg::B(p.xnh), mtl::Arg::B(wb, woff), mtl::Arg::B(p.WD), mtl::Arg::B(p.V), mtl::Arg::V(qa)},
              (uint32_t) (LR / 64 + 1), (uint32_t) (T / 64), 128u);
        } else {
            gemm(p.xnh, p.WD, p.V, T, LR + HC, HC * N);
        }
        if (!hc_dn_k32)
            D(PP(p.lib, "gr_epi_down"), {mtl::Arg::B(p.V), mtl::Arg::B(p.loh), mtl::Arg::B(p.inj[1 - ci]), mtl::Arg::V(ea)},
              (T * (LR + HC) + 255) / 256, 1, 256);
        if (hc_up_qmm) {
            const bool is_up_q8 = hc_q8_ && q8off_.count(tup.name);
            const mtl::Buffer& wb = is_up_q8 ? Q8_ : W_;
            const size_t woff = is_up_q8 ? q8off_.at(tup.name) : (size_t) tup.offset;
            PgQmm qa{T, HC * N, LR, HC * N, (uint32_t) ref::row_bytes(ref::Q8_0, LR), 0};
            D(PP(p.lib, "qmm_hc_up_q8_64_64_4"),
              {mtl::Arg::B(p.loh), mtl::Arg::B(wb, woff), mtl::Arg::B(p.xnh), mtl::Arg::B(p.mixed),
               mtl::Arg::B(p.mixh), mtl::Arg::V(qa), mtl::Arg::V(ea)}, HC * N / 64, (uint32_t) (T / 64), 128u);
        } else {
            PgGemm g{T, HC * N, LR, 0};
            D(PP(p.lib, "gemm_hc_up_64_64_4"), {mtl::Arg::B(p.loh), mtl::Arg::B(p.WU), mtl::Arg::B(p.xnh), mtl::Arg::B(p.mixed),
                                                mtl::Arg::B(p.mixh), mtl::Arg::V(g), mtl::Arg::V(ea)}, HC * N / 64, (T + 63) / 64, 128);
        }
        ci = 1 - ci;
    };
    // the PLE projections (the window's gemv pair as GEMMs)
    if (ple_on_) {
        act16(p.emb, p.embh, (size_t) T * N);
        dense_proj(p.embh, TN("blk.1.ple_key.weight"), p.Wpk, p.pkey, T, G_HCD, N);
        dense_proj(p.embh, TN("blk.1.ple_value.weight"), p.Wpv, p.pval, T, N, N);
    }
    const int MB = (int) max_cells_ / 4 + 2;
    (void) MB;
#if defined(STRATA_Q4_LITE)
    if (strata::kernels::cvec().loaded() && !cvec_sync(err)) return false;
    bool p_r_live = false;
#endif
    for (int l = 0; l < G_NL; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
#if defined(STRATA_Q4_LITE)
        hc_read(b + "hc_attn", l > 0 && !(l == 1 && ple_on_) && !p_r_live);
        p_r_live = false;
#else
        hc_read(b + "hc_attn", l > 0 && !(l == 1 && ple_on_));
#endif
        if (taps_on_ && tap_block_input_ && tap_slot_[l] >= 0) tap_block_dispatch(ds, l, p.mixed, N, tap_pro_buf(std::max(p.MT, T) + MAXT), T);   // DFlash2 block-input
        if (l % 4 != 3) {
            const int gi = l - l / 4;
            const gguf::Tensor &tqkv = TN(b + "attn_qkv.weight"), &tgate = TN(b + "attn_gate.weight"),
                               &tal = TN(b + "ssm_alpha.weight"), &tbe = TN(b + "ssm_beta.weight"),
                               &tout = TN(b + "ssm_out.weight");
            PgGdnP ga{(uint32_t) T, G_HK, G_HV, G_CONV, eps_, 0};
            if (p.gdn_fused) {
                if (qmm_ok(tqkv, T, G_CONV, N) && qmm_ok(tgate, T, G_ZV, N) &&
                    qmm_ok(tal, T, G_HV, N) && qmm_ok(tbe, T, G_HV, N)) {
                    qmm_dispatch(p.mixh, tqkv, p.yf, T, G_CONV, N, G_GDNF, 0);
                    qmm_dispatch(p.mixh, tgate, p.yf, T, G_ZV, N, G_GDNF, G_CONV);
                    if (G_HV == 32 && tal.type == ref::BF16 && tbe.type == ref::BF16) {
                        PgQmm qa{T, 64, N, G_GDNF, (uint32_t) ref::row_bytes(ref::BF16, N), G_CONV + G_ZV};
                        D(PP(p.lib, "qmm_f16_30_pair_64_64_4_k32"),
                          {mtl::Arg::B(p.mixh), mtl::Arg::B(W_, tal.offset), mtl::Arg::B(W_, tbe.offset),
                           mtl::Arg::B(p.yf), mtl::Arg::V(qa)},
                          1u, (uint32_t) (T / 64), 128u);
                    } else {
                        qmm_dispatch(p.mixh, tal, p.yf, T, G_HV, N, G_GDNF, G_CONV + G_ZV);
                        qmm_dispatch(p.mixh, tbe, p.yf, T, G_HV, N, G_GDNF, G_CONV + G_ZV + G_HV);
                    }
                } else {
                    dq(tqkv, p.Wcat, 0);
                    dq(tgate, p.Wcat, (size_t) 2 * G_CONV * N);
                    dq(tal, p.Wcat, (size_t) 2 * (G_CONV + G_ZV) * N);
                    dq(tbe, p.Wcat, (size_t) 2 * (G_CONV + G_ZV + G_HV) * N);
                    gemm(p.mixh, p.Wcat, p.yf, T, G_GDNF, N);
                }
                D(PP(p.lgdn, "gdn_pre", mtl::Constants().i(7, G_GDNF), "gdn_pre_f"),
                  {mtl::Arg::B(p.yf), mtl::Arg::B(ghist_[hp_][(size_t) gi]), mtl::Arg::B(W_, TN(b + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(p.yf, (size_t) 4 * (G_CONV + G_ZV)), mtl::Arg::B(p.yf, (size_t) 4 * (G_CONV + G_ZV + G_HV)),
                   mtl::Arg::B(W_, TN(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, TN(b + "ssm_a").offset),
                   mtl::Arg::B(p.gqn), mtl::Arg::B(p.gkn), mtl::Arg::B(p.gvc), mtl::Arg::B(p.ggb), mtl::Arg::B(p.gkq),
                   mtl::Arg::B(ghist_[1 - hp_][(size_t) gi]), mtl::Arg::V(ga)}, G_HK + G_HV / 2, T, 256);
            } else {
                dense_proj(p.mixh, tqkv, p.Wqkv, p.qkv, T, G_CONV, N);
                dense_proj(p.mixh, tgate, p.Wz, p.z, T, G_ZV, N);
                dense_proj(p.mixh, tal, p.Wal, p.al, T, G_HV, N);
                dense_proj(p.mixh, tbe, p.Wbe, p.be, T, G_HV, N);
                D(PP(p.lgdn, "gdn_pre"),
                  {mtl::Arg::B(p.qkv), mtl::Arg::B(ghist_[hp_][(size_t) gi]), mtl::Arg::B(W_, TN(b + "ssm_conv1d.weight").offset),
                   mtl::Arg::B(p.al), mtl::Arg::B(p.be), mtl::Arg::B(W_, TN(b + "ssm_dt.bias").offset), mtl::Arg::B(W_, TN(b + "ssm_a").offset),
                   mtl::Arg::B(p.gqn), mtl::Arg::B(p.gkn), mtl::Arg::B(p.gvc), mtl::Arg::B(p.ggb), mtl::Arg::B(p.gkq),
                   mtl::Arg::B(ghist_[1 - hp_][(size_t) gi]), mtl::Arg::V(ga)}, G_HK + G_HV / 2, T, 256);
            }
            D(PP(p.lgdn, gdn_scan_name(cx_->device_name(), T), mtl::Constants().i(6, 0), gdn_scan_name(cx_->device_name(), T)),
              {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(p.gqn), mtl::Arg::B(p.gkn), mtl::Arg::B(p.gvc), mtl::Arg::B(p.ggb),
               mtl::Arg::B(p.gkq), mtl::Arg::B(p.go), mtl::Arg::V(ga)}, G_HV * 4, 1, 32 * 4);
            if (p.gdn_fused)
                D(PP(p.lgdn, "gdn_post", mtl::Constants().i(7, G_GDNF), "gdn_post_f"),
                  {mtl::Arg::B(p.go), mtl::Arg::B(p.yf, (size_t) 4 * G_CONV), mtl::Arg::B(W_, TN(b + "ssm_norm.weight").offset),
                   mtl::Arg::B(p.ygh), mtl::Arg::B(p.yg), mtl::Arg::V(ga)}, G_HV, T, 128);
            else
                D(PP(p.lgdn, "gdn_post"), {mtl::Arg::B(p.go), mtl::Arg::B(p.z), mtl::Arg::B(W_, TN(b + "ssm_norm.weight").offset),
                                           mtl::Arg::B(p.ygh), mtl::Arg::B(p.yg), mtl::Arg::V(ga)}, G_HV, T, 128);
            dense_proj(p.ygh, tout, p.Wout, p.bo, T, N, G_ZV);
        } else {
            const int qi = l / 4;
            dense_proj(p.mixh, TN(b + "attn_q.weight"), p.Wq, p.qfull, T, G_QFULL, N);
            dense_proj(p.mixh, TN(b + "attn_k.weight"), p.Wk, p.kcur, T, 512, N);
            dense_proj(p.mixh, TN(b + "attn_v.weight"), p.Wv, p.vcur, T, 512, N);
            dense_proj(p.mixh, TN(b + "indexer.q_proj.weight"), p.Wiq, p.iqr, T, 512, N);
            dense_proj(p.mixh, TN(b + "indexer.k_proj.weight"), p.Wik, p.ikr, T, 128, N);
            QsaArgs a{(uint32_t) pos0, 0, (uint32_t) max_cells_, (uint32_t) T, eps_};
            D(PP(p.lqsa, "qsa_prep", qsa_c(), qsa_k()),
              {mtl::Arg::B(p.qfull), mtl::Arg::B(p.kcur), mtl::Arg::B(p.vcur), mtl::Arg::B(p.iqr), mtl::Arg::B(p.ikr),
               mtl::Arg::B(W_, TN(b + "attn_q_norm.weight").offset), mtl::Arg::B(W_, TN(b + "attn_k_norm.weight").offset),
               mtl::Arg::B(W_, TN(b + "indexer.q_norm.weight").offset), mtl::Arg::B(W_, TN(b + "indexer.k_norm.weight").offset),
               mtl::Arg::B(cs_), mtl::Arg::B(p.qcur), mtl::Arg::B(p.qidx), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]),
               mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(tail_[(size_t) qi]),
               mtl::Arg::B(dead_[(size_t) qi]), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::V(a), mtl::Arg::B(mrope_)}, G_QPREP, T, 256);
            for (int t0 = 0; t0 < T; t0 += p.QS) {
                const int ns = std::min(p.QS, T - t0);
                QsaArgs as{(uint32_t) (pos0 + t0), 0, (uint32_t) max_cells_, (uint32_t) ns, eps_};
                if (pos0 + t0 + ns > G_BUD)
                    D(PP(p.lqsa, "qsa_score_mm"), {mtl::Arg::B(p.qidx, (size_t) t0 * G_IH * G_ID * 4), mtl::Arg::B(pooled_[(size_t) qi]), mtl::Arg::B(dead_[(size_t) qi]),
                                                   mtl::Arg::B(p.scores), mtl::Arg::V(as)},
                      (uint32_t) (((pos0 + t0 + ns) / 4 + 1 + 63) / 64), (ns + 15) / 16, 128);
                D(PP(p.lqsa, "qsa_topk"), {mtl::Arg::B(p.scores), mtl::Arg::B(p.qids, (size_t) t0 * G_BUD * 4), mtl::Arg::V(as)}, ns, 1, 1024);
            }
            if (p.flash) {
                const uint32_t nq = (uint32_t) T * G_QOUT;
                D(PP(p.lqsa, "qsa_q_f16"), {mtl::Arg::B(p.qcur), mtl::Arg::B(p.qcurh), mtl::Arg::V(nq)}, (nq + 255) / 256, 1, 256);
                D(PP(p.lqsa, "qsa_flash", mtl::Constants().b(7, p.k4), "qsa_flash"),
                  {mtl::Arg::B(p.qcurh), mtl::Arg::B(kq_[(size_t) qi]), mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]),
                   mtl::Arg::B(vsc_[(size_t) qi]), mtl::Arg::B(p.qids), mtl::Arg::B(p.qfull), mtl::Arg::B(p.xqh), mtl::Arg::V(a)},
                  2, T, 128);
            } else {
                // v1 attention + merge in slices of QS rows (the partials of a slice only)
                for (int t0 = 0; t0 < T; t0 += p.QS) {
                    const int ns = std::min(p.QS, T - t0);
                    QsaArgs as{(uint32_t) (pos0 + t0), 0, (uint32_t) max_cells_, (uint32_t) ns, eps_};
                    const uint32_t max_w = std::min<uint32_t>((uint32_t) (pos0 + t0 + ns), (uint32_t) G_BUD);
                    const uint32_t nch = std::max<uint32_t>(1u, (max_w + geo::QCH - 1) / geo::QCH);
                    D(PP(p.lqsa, "qsa_attn"), {mtl::Arg::B(p.qcur, (size_t) t0 * G_QOUT * 4), mtl::Arg::B(kq_[(size_t) qi]),
                                               mtl::Arg::B(vq_[(size_t) qi]), mtl::Arg::B(ksc_[(size_t) qi]), mtl::Arg::B(vsc_[(size_t) qi]),
                                               mtl::Arg::B(p.qids, (size_t) t0 * G_BUD * 4), mtl::Arg::B(p.part), mtl::Arg::V(as)},
                      nch, G_QKV, 256, (uint32_t) ns);
                    D(PP(p.lqsa, "qsa_merge"), {mtl::Arg::B(p.part), mtl::Arg::B(p.qfull, (size_t) t0 * G_QFULL * 4),
                                                mtl::Arg::B(p.XQ, (size_t) t0 * G_QOUT * 4), mtl::Arg::V(as)}, G_QH, ns, 256);
                }
                act16(p.XQ, p.xqh, (size_t) T * G_QOUT);
            }
            dense_proj(p.xqh, TN(b + "attn_output.weight"), p.Wout, p.bo, T, N, G_QOUT);
        }
        if (l == 0 && ple_on_) {
            // layer 0's attention write applied to R happens in the FFN read below; the PLE block comes after the FFN
        }
        // ---- the MoE
        hc_read(b + "hc_ffn", true);
        const gguf::Tensor &tr = TN(b + "ffn_gate_inp.weight"), &tsg = TN(b + "ffn_gate_inp_shexp.weight"),
                           &tg_ = TN(b + "ffn_gate_shexp.weight"), &tu_ = TN(b + "ffn_up_shexp.weight"),
                           &td_ = TN(b + "ffn_down_shexp.weight"), &eg = TN(b + "ffn_gate_exps.weight"),
                           &ed = TN(b + "ffn_down_exps.weight");
        const bool sh_gate_direct = tsg.type == ref::BF16 && (N & 3) == 0;
        if (!sh_gate_direct) dq(tsg, p.Wsg);
        dense_proj(p.mixh, tr, p.Wr, p.logits, T, nexp_, N);
        const uint32_t nt = (uint32_t) T;
        D(PP(p.lib, "route_topk"), {mtl::Arg::B(p.logits), mtl::Arg::B(p.ids), mtl::Arg::B(p.wts), mtl::Arg::V(nt), mtl::Arg::V((uint32_t) nexp_)}, (T + 7) / 8, 1, 256);
        const int nent = T * TOPK, nblk = (nent + 1023) / 1024;
        // this layer's tiles and the grid x each one is dispatched over, computed together (src/moe_tiles.h): the
        // tile is the layer's own quant type's, so a K-quant layer's gate/up grid is 640 / 16 and not 640 / 64.
        // On M1-M4 (!gu_v3 && !dn_v3), use ragged-tile weight-reuse v6 (mm_scan6 + mm_gu6_m3 / mm_down6_m3) when
        // both gate/up and down formats are supported.
        static const bool pg_v6_on = !(std::getenv("STRATA_METAL_PG_V6") && std::string(std::getenv("STRATA_METAL_PG_V6")) == "0");
        const bool use_v6 = pg_v6_on && !p.gu_v3 && !p.dn_v3 && (N % 64 == 0) && (NFF % 64 == 0) &&
                            gu6_m3_ok(eg.type) && dn6_m3_ok(ed.type);
        const MoeTile gu_t = p.gu_v3 ? MoeTile{"_16_32_32_4", GU3_TN} : (use_v6 ? MoeTile{"_4_32_64_4", 32} : gu2_tile(eg.type));
        const MoeTile dn_t = p.dn_v3 ? MoeTile{"_16_64_32_2", DN3_TN} : (use_v6 ? MoeTile{"_4_64_64_4", 64} : dn2_tile(ed.type));
        PgPlan pa{(uint32_t) nent, TOPK, (uint32_t) nexp_, (uint32_t) (use_v6 ? 4 : p.TM), (uint32_t) nblk,
                  (uint32_t) moe_grid_x(NFF, gu_t.tn, p.gu_v3 ? GU3_SG : 1),
                  (uint32_t) moe_grid_x(N, dn_t.tn, p.dn_v3 ? DN3_SG : 1)};
        const uint32_t nclr = (uint32_t) p.maxrows;
        D(PP(p.lib, "mm_clear"), {mtl::Arg::B(p.stok), mtl::Arg::V(nclr)}, (p.maxrows + 255) / 256, 1, 256);
        D(PP(p.lib, "mm_hist"), {mtl::Arg::B(p.ids), mtl::Arg::B(p.bcnt), mtl::Arg::V(pa)}, nblk, 1, 1024);
        D(PP(p.lib, use_v6 ? "mm_scan6" : "mm_scan"), {mtl::Arg::B(p.bcnt), mtl::Arg::B(p.boff), mtl::Arg::B(p.eoff), mtl::Arg::B(p.tiles),
                                 mtl::Arg::B(p.meta), mtl::Arg::V(pa)}, 1, 1, nexp_);
        D(PP(p.lib, "mm_place"), {mtl::Arg::B(p.ids), mtl::Arg::B(p.wts), mtl::Arg::B(p.boff), mtl::Arg::B(p.eoff),
                                  mtl::Arg::B(p.stok), mtl::Arg::B(p.sw), mtl::Arg::B(p.pos), mtl::Arg::V(pa)}, nblk, 1, 1024);
        PgMm ma{eg.offset, TN(b + "ffn_up_exps.weight").offset, ed.offset, 0, 0, (uint32_t) ref::row_bytes(eg.type, N),
                (uint32_t) ref::row_bytes(ed.type, NFF), N, NFF};
        ma.gu_stride = (uint64_t) ma.gu_row * NFF;
        ma.d_stride = (uint64_t) ma.d_row * N;
        if (stream_) { ma.gate_off = 0; ma.up_off = st_->up_in_slot(l); ma.down_off = st_->down_in_slot(l); }
        const size_t ebase = moe_rebase(ma.gate_off, ma.up_off, ma.down_off);
        const uint32_t ne_ = N;
        const bool hg = had_gu(l), hd = had_dn(l);
        if (hg) had_rows(ds, p.lib, "pg:", p.mixed, 0, p.mixr, 0, T, N, hsx_.handle ? &hsx_ : nullptr, false);
        {
            mtl::Dispatch g;
            g.p = PP(p.lib, "mm_gather");
            g.args = {mtl::Arg::B(hg ? p.mixr : p.mixed), mtl::Arg::B(p.stok), mtl::Arg::B(p.XS), mtl::Arg::V(ne_)};
            g.tg[0] = 256;
            g.indirect = &p.meta;
            g.ind_off = 8 * 4;
            push(ds, g);
        }
        const mtl::Buffer& EW = stream_ ? st_->chunk(0) : W_;
        auto arena_args = [&](mtl::Dispatch& d) {
            if (!stream_) return;
            d.args.push_back(mtl::Arg::B(st_->smap(), (size_t) l * 512 * 4));
            for (int c = 1; c < 4; ++c) d.args.push_back(mtl::Arg::B(st_->table()));
        };
        const std::string ak = stream_ ? "#arena" : "";
        mtl::Dispatch gu;
        {
            const std::string fn = (use_v6 ? "mm_gu6_m3_" : (p.gu_v3 ? "mm_gu3_" : "mm_gu2_")) + std::to_string(eg.type) + gu_t.name;
            mtl::Constants c = p.gu_v3 ? mtl::Constants().b(7, p.k4) : mtl::Constants().i(5, 0);
            if (stream_) c.b(20, true);
            gu.p = PP(p.lib, fn, c, fn + ak);
            gu.tg[0] = use_v6 ? 128 : (p.gu_v3 ? 32 * GU3_SG : 64);
        }
        gu.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(p.XS), mtl::Arg::B(p.HS), mtl::Arg::B(p.tiles), mtl::Arg::V(ma)};
        arena_args(gu);
        gu.indirect = &p.meta;
        gu.ind_off = 2 * 4;
        if (stream_) cuts.push_back((int) ds.size());   // the host's turn: this layer's experts put in place
        push(ds, gu);
        if (hd) had_rows_ind(ds, p.lib, "pg:", p.HS, p.meta);
        mtl::Dispatch dn;
        {
            const std::string fn = (use_v6 ? "mm_down6_m3_" : (p.dn_v3 ? "mm_down3_" : "mm_down2_")) + std::to_string(ed.type) + dn_t.name;
            mtl::Constants c = p.dn_v3 ? mtl::Constants().b(7, p.k4) : mtl::Constants();
            if (stream_) c.b(20, true);
            dn.p = PP(p.lib, fn, c, fn + ak);
            dn.tg[0] = use_v6 ? 128 : (p.dn_v3 ? 32 * DN3_SG : 64);
        }
        dn.args = {mtl::Arg::B(EW, ebase), mtl::Arg::B(p.HS), mtl::Arg::B(p.YE), mtl::Arg::B(p.tiles), mtl::Arg::V(ma)};
        arena_args(dn);
        dn.indirect = &p.meta;
        dn.ind_off = 5 * 4;
        push(ds, dn);
        dense_proj(p.mixh, tg_, p.Wshg, p.gsh, T, NFF, N);
        dense_proj(p.mixh, tu_, p.Wshu, p.ush, T, NFF, N);
        const uint32_t nh = (uint32_t) T * NFF;
        const uint32_t nh_items = (nh >> 2) + (nh & 3u);
        D(PP(p.lib, "swiglu_h"), {mtl::Arg::B(p.gsh), mtl::Arg::B(p.ush), mtl::Arg::B(p.hh), mtl::Arg::V(nh)}, (nh_items + 255) / 256, 1, 256);
        dense_proj(p.hh, td_, p.Wshd, p.ys, T, N, NFF);
        if (sh_gate_direct) {
            const uint32_t sga[2] = {(uint32_t) T, N};
            D(PP(p.lib, "sh_gate_bf16"), {mtl::Arg::B(p.mixh), mtl::Arg::B(W_, tsg.offset), mtl::Arg::B(p.sgv), mtl::Arg::V(sga)},
              (uint32_t) ((T + 3) / 4), 1, 128);
        } else {
            gemm(p.mixh, p.Wsg, p.sgv, T, 1, N);
        }
        if ((N & 3) == 0 && TOPK <= 16) {
            const uint32_t ca[4] = {(uint32_t) T, N, TOPK, 0};
            D(PP(p.lib, "mm_combine_moe_out"),
              {mtl::Arg::B(p.YE), mtl::Arg::B(p.pos), mtl::Arg::B(p.sw), mtl::Arg::B(p.ys), mtl::Arg::B(p.sgv),
               mtl::Arg::B(p.bo), mtl::Arg::V(ca)},
              (uint32_t) (((N >> 2) + 255) / 256), (uint32_t) T, 256);
        } else {
            const uint32_t ca[4] = {(uint32_t) T, N, TOPK, 0};
            D(PP(p.lib, "mm_combine"), {mtl::Arg::B(p.YE), mtl::Arg::B(p.pos), mtl::Arg::B(p.sw), mtl::Arg::B(p.yr), mtl::Arg::V(ca)},
              (T * N + 255) / 256, 1, 256);
            const uint32_t oa[2] = {(uint32_t) T, N};
            D(PP(p.lib, "moe_out"), {mtl::Arg::B(p.yr), mtl::Arg::B(p.ys), mtl::Arg::B(p.sgv), mtl::Arg::B(p.bo), mtl::Arg::V(oa)},
              (T * N + 255) / 256, 1, 256);
        }
        if (taps_on_ && !tap_block_input_ && tap_slot_[l] >= 0) tap_dispatch(ds, l, p.R, p.bo, p.inj[ci], tap_pro_buf(std::max(p.MT, T) + MAXT), T);   // DFlash2
#if defined(STRATA_Q4_LITE)
        if (strata::kernels::cvec().covers(l)) {
            cvec_dispatch(ds, lib_, "", l, p.R, p.bo, p.inj[ci], T, true);
            p_r_live = true;
        }
#endif
        if (l == 0 && ple_on_) {
            // layer 0's FFN write applied to R, then the PLE block (as the window, for T rows)
            const gguf::Tensor& tn = TN("blk.1.hc_attn_norm.weight");
            GrArgs a{N, HC, LR, (uint32_t) T, 1u, eps_};
            D(P(lib_, "gr_norm", {}, "gr_norm"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                                  mtl::Arg::B(p.YE), mtl::Arg::V(a)}, HC, T, 256);
            struct PleArgs { uint32_t n_embd, hc; float eps; } pl{N, HC, strata::kernels::NG_RMS_EPS};
            auto off = [&](const char* n) { return TN(n).offset; };
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(p.pkey), mtl::Arg::B(W_, off("blk.1.ple_norm_key.weight")),
                                                      mtl::Arg::B(p.keyn), mtl::Arg::V(pl)}, HC, T, 256);
            nb_ = true;
            D(P(lple_, "ple_gnorm", {}, "ple_gnorm"), {mtl::Arg::B(p.R), mtl::Arg::B(W_, off("blk.1.ple_norm_query.weight")),
                                                      mtl::Arg::B(p.qn), mtl::Arg::V(pl)}, HC, T, 256);
            D(P(lple_, "ple_gate_norm", {}, "ple_gate_norm"),
              {mtl::Arg::B(p.keyn), mtl::Arg::B(p.qn), mtl::Arg::B(p.pval), mtl::Arg::B(W_, off("blk.1.ple_norm_conv.weight")),
               mtl::Arg::B(p.gated), mtl::Arg::B(p.normW), mtl::Arg::V(pl)}, HC, T, 256);
            D(P(lple_, "ple_conv_add", {}, "ple_conv_add"),
              {mtl::Arg::B(pleHist_), mtl::Arg::B(p.normW), kw_arg(), mtl::Arg::B(p.gated),
               mtl::Arg::B(p.R), mtl::Arg::V(pl)}, HC * N / 256, T, 256);
        }
    }
    // the last layer's write applied to R (the draft layer's K/V read the final residual rows)
    {
        const gguf::Tensor& tn = TN("output_hc_norm.weight");
#if defined(STRATA_Q4_LITE)
        GrArgs a{N, HC, LR, (uint32_t) T, p_r_live ? 0u : 1u, eps_};
#else
        GrArgs a{N, HC, LR, (uint32_t) T, 1u, eps_};
#endif
        D(P(lib_, "gr_norm", {}, "gr_norm"), {mtl::Arg::B(p.R), mtl::Arg::B(p.bo), mtl::Arg::B(p.inj[ci]), mtl::Arg::B(W_, tn.offset),
                                              mtl::Arg::B(p.YE), mtl::Arg::V(a)}, HC, T, 256);
    }
    // No non-finite value may cross a chunk boundary.  The scan state and the conv history are the only two carriers
    // that outlive a chunk (and, through the conversation cache and the checkpoint, outlive the request), so this pass
    // makes a poisoned state self-healing instead of permanent.  It is unconditional on purpose: containment has to
    // hold in production, not only while diagnosing.  Zero is the neutral value for both - the state is a memory of v
    // and the history is three boundary tokens - so a bad word costs one layer a three-token warm-up instead of
    // poisoning every later chunk.  ~19 MB of host reads against ~14 s of prefill: 0.005%.
    {
        size_t sbad = 0;
        for (size_t i = 0; i < gst_.size(); ++i) {
            uint32_t* st = (uint32_t*) gst_[i].ptr;
            for (size_t k = 0; k < GST_B / 4; ++k)
                if ((st[k] & 0x7F800000u) == 0x7F800000u) { st[k] = 0u; ++sbad; }
            uint32_t* hw = (uint32_t*) ghist_[hp_][i].ptr;
            for (size_t k = 0; k < HIST_B / 4; ++k)
                if ((hw[k] & 0x7F800000u) == 0x7F800000u) { hw[k] = 0u; ++sbad; }
        }
        if (sbad)
            std::fprintf(stderr, "strata metal: #879 chunk start: cleared %zu non-finite words from the running GDN state\n", sbad);
    }
    const double t0 = now_ms();
    if (stream_) {
        seg_T_ = T;
        cut_ids_ = p.ids.as<int32_t>();
        run_segs(ds, cuts);
        cut_ids_ = nullptr;
    } else {
        cx_->run_graph(ds);
    }
    pg_ms_ += now_ms() - t0;
    pg_tok_ += T;
    static const bool trace = std::getenv("STRATA_METAL_TRACE") != nullptr;
    if (trace) std::fprintf(stderr, "strata metal: prompt chunk pos %lld, %d rows: %.0f ms\n", (long long) pos0, T, now_ms() - t0);
    // the window's state after the chunk: the conv history turned, the PLE history and token window advanced
    hp_ = 1 - hp_;
    if (ple_on_) {
        using namespace strata::kernels;
        float* hist = pleHist_.as<float>();
        const float* nw = p.normW.as<float>();
        for (int c = 0; c < NG_HC_DIM; ++c) {
            float col[NG_HIST];
            for (int r = 0; r < NG_HIST; ++r) {
                const int src = T - NG_HIST + r;   // row r of the new history: chunk row src, or the old history
                col[r] = src >= 0 ? nw[(size_t) src * NG_HC_DIM + c] : hist[(size_t) c * NG_HIST + (size_t) (r + T)];
            }
            std::memcpy(hist + (size_t) c * NG_HIST, col, sizeof col);
        }
    }
    if (T >= 2) { ss.ple_prev[0] = tokens[T - 2]; ss.ple_prev[1] = tokens[T - 1]; }
    else { ss.ple_prev[0] = ss.ple_prev[1]; ss.ple_prev[1] = tokens[0]; }
    mtp_src_ = &p.R;   // the draft layer's prompt K/V read this chunk's final rows
    if (taps_on_ && !tap_deliver(tap_pro_, T, pos0, err)) return false;   // DFlash2: the prompt rows the drafter looks at
    return true;
}

// ---- the request's sampling (sample.metal): the chain over the window's head rows, after run() has left the logits in lm_
void Window::set_sampling(const strata::kernels::SamplerParams* sp, const int32_t* hist, int hist_len) {
    samp_on_ = sp != nullptr;
    if (sp) samp_ = *sp;
    samp_hist_ = hist;
    samp_hist_len_ = hist_len;
}

bool Window::sample_rows(int Tn, int32_t* out, std::string& err) {
#if defined(STRATA_Q4_LITE)
    if (samp_done_in_cb_) {
        samp_done_in_cb_ = false;
        for (int t = 0; t < Tn; ++t) out[t] = tokout_.as<int32_t>()[t];
        return true;
    }
#endif
    if (!samp_on_ || Tn < 1 || Tn > MAXT) return true;
    if (!sample_run(0, Tn, samp_, samp_hist_, samp_hist_len_, err)) return false;
    for (int t = 0; t < Tn; ++t) out[t] = tokout_.as<int32_t>()[t];
    return true;
}

bool Window::mask_head_rows(int Tn, int32_t* out, bool after_sampling, std::string& err) {
    if (!token_mask) return true;
    if (!lm_valid_) materialize_lm(Tn);
    const int rows = std::min(token_mask_rows, Tn);
    if (rows < 1 || token_mask_words < (n_vocab_ + 31) / 32) {
        err = "metal token mask: invalid row count or vocabulary width";
        return false;
    }
    for (int t = 0; t < rows; ++t) {
        float* logits = lm_.as<float>() + (size_t) t * n_vocab_;
        const uint32_t* words = token_mask + (int64_t) t * token_mask_words;
        if (!after_sampling && strata::core::mask_apply_row(logits, n_vocab_, words, token_mask_words) == 0) {
            err = "metal token mask: no allowed token";
            return false;
        }
        // Greedy picks made inside run() predate the mask. Sampled picks are checked after the GPU sampler.
        if ((!after_sampling && !samp_on_) ||
            (after_sampling && !strata::core::mask_allows(words, token_mask_words, out[t]))) {
            out[t] = strata::core::mask_argmax(logits, n_vocab_, words, token_mask_words);
            tokout_.as<int32_t>()[t] = out[t];
        }
    }
    return true;
}

bool Window::sample_slot_row(int row, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err) {
    if (row < 0 || row >= MAXT) return true;
    if (!sample_run(row, 1, sp, hist, hist_len, err)) return false;
    *tok = tokout_.as<int32_t>()[row];
    return true;
}

#if defined(STRATA_Q4_LITE)
bool Window::samp_prepare(int n, const strata::kernels::SamplerParams& sp, const int32_t* hist_in, int hl, SampArgs& a, std::string& err) {
    const int Tn = n;
    const int64_t V = n_vocab_;
    constexpr uint32_t PARTS = 64;
    if (V > (int64_t) PARTS * 4096) { err = "metal sampler: the vocabulary is wider than 64 parts of 4096"; return false; }
    if (!scv_.handle) {
        scv_ = cx_->alloc(4 * (size_t) MAXT * PARTS * 64);
        sci_ = cx_->alloc(4 * (size_t) MAXT * PARTS * 64);
    }
    const bool greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
    uint32_t flags = greedy ? 2u : 0u;
    if (sp.logit_bias != nullptr) {
        if (sbias_cap_ < 4 * (size_t) V) {
            if (sbias_.handle) cx_->free(sbias_);
            sbias_ = cx_->alloc(4 * (size_t) V);
            sbias_cap_ = 4 * (size_t) V;
        }
        std::memcpy(sbias_.ptr, strata::gpu::host_view(sp.logit_bias), 4 * (size_t) V);
        flags |= 1u;
    } else if (!sbias_.handle) {
        sbias_ = cx_->alloc(16);
        sbias_cap_ = 16;
    }
    uint32_t pen_n = 0;
    if (hist_in != nullptr && hl > 0 && sp.penalty_last_n > 0) {
        pen_n = (uint32_t) std::min(sp.penalty_last_n, hl);
        const size_t need_h = 4 * (size_t) MAXT * (size_t) hl;
        if (shist_cap_ < need_h) { if (shist_.handle) cx_->free(shist_); shist_ = cx_->alloc(need_h); shist_cap_ = need_h; }
        std::memcpy(shist_.ptr, strata::gpu::host_view(hist_in), 4 * (size_t) Tn * (size_t) hl);
        flags |= 4u;
    } else if (!shist_.handle) {
        shist_ = cx_->alloc(16); shist_cap_ = 16;
    }
    a = SampArgs{};
    a.n_vocab = (uint32_t) V;
    a.parts = PARTS;
    a.k = greedy ? 1u : (uint32_t) ((sp.top_k > 0 && sp.top_k < 64) ? sp.top_k : 64);
    a.hist_len = (flags & 4u) ? (uint32_t) hl : 0u;
    a.pen_n = pen_n;
    a.min_keep = (uint32_t) std::max(1, sp.min_keep);
    a.flags = flags;
    a.top_p = sp.top_p;
    a.min_p = sp.min_p;
    a.inv_t = greedy ? 1.0f : 1.0f / sp.temperature;
    a.rep = sp.penalty_repeat;
    a.freq = sp.penalty_freq;
    a.pres = sp.penalty_present;
    a.seed_lo = (uint32_t) sp.seed; a.seed_hi = (uint32_t) (sp.seed >> 32);
    a.ctr_lo = (uint32_t) sp.counter; a.ctr_hi = (uint32_t) (sp.counter >> 32);
    return true;
}
#endif

// the chain over logits rows [row0, row0 + n) of lm_, written to tokout_[row0 ..]; row r's draw is Philox(seed, counter + r - row0)
bool Window::sample_run(int row0, int n, const strata::kernels::SamplerParams& sp, const int32_t* hist_in, int hl, std::string& err) {
    const int need = std::min(MAXT, std::max(last_head_T_, row0 + n));
    if ((!lm_valid_ || lm_rows_ < row0 + n) && need > 0) materialize_lm(need);
    const int Tn = n;
    const int64_t V = n_vocab_;
    constexpr uint32_t PARTS = 64;
#if defined(STRATA_Q4_LITE)
    SampArgs a{};
    if (!samp_prepare(n, sp, hist_in, hl, a, err)) return false;
#else
    if (V > (int64_t) PARTS * 4096) { err = "metal sampler: the vocabulary is wider than 64 parts of 4096"; return false; }
    if (!scv_.handle) {
        scv_ = cx_->alloc(4 * (size_t) MAXT * PARTS * 64);
        sci_ = cx_->alloc(4 * (size_t) MAXT * PARTS * 64);
    }
    const bool greedy = sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature);
    uint32_t flags = greedy ? 2u : 0u;
    // the logit bias: a device array of n_vocab floats (unified memory: read as it is, copied into the sampler's own buffer)
    if (sp.logit_bias != nullptr) {
        if (sbias_cap_ < 4 * (size_t) V) {   // (an earlier request without a bias left the 16-byte stand-in)
            if (sbias_.handle) cx_->free(sbias_);
            sbias_ = cx_->alloc(4 * (size_t) V);
            sbias_cap_ = 4 * (size_t) V;
        }
        std::memcpy(sbias_.ptr, strata::gpu::host_view(sp.logit_bias), 4 * (size_t) V);   // (a cudaMalloc'd array: the runtime's CPU view)
        flags |= 1u;
    } else if (!sbias_.handle) {
        sbias_ = cx_->alloc(16);
        sbias_cap_ = 16;
    }
    uint32_t pen_n = 0;
    if (hist_in != nullptr && hl > 0 && sp.penalty_last_n > 0) {
        pen_n = (uint32_t) std::min(sp.penalty_last_n, hl);
        const size_t need = 4 * (size_t) MAXT * (size_t) hl;
        if (shist_cap_ < need) { if (shist_.handle) cx_->free(shist_); shist_ = cx_->alloc(need); shist_cap_ = need; }
        std::memcpy(shist_.ptr, strata::gpu::host_view(hist_in), 4 * (size_t) Tn * (size_t) hl);
        flags |= 4u;
    } else if (!shist_.handle) {
        shist_ = cx_->alloc(16); shist_cap_ = 16;
    }
    struct SampArgs {
        uint32_t n_vocab, parts, k, hist_len, pen_n, min_keep, flags;
        float top_p, min_p, inv_t, rep, freq, pres;
        uint32_t seed_lo, seed_hi, ctr_lo, ctr_hi;
    } a{};
    a.n_vocab = (uint32_t) V;
    a.parts = PARTS;
    a.k = greedy ? 1u : (uint32_t) ((sp.top_k > 0 && sp.top_k < 64) ? sp.top_k : 64);
    a.hist_len = (flags & 4u) ? (uint32_t) hl : 0u;
    a.pen_n = pen_n;
    a.min_keep = (uint32_t) std::max(1, sp.min_keep);
    a.flags = flags;
    a.top_p = sp.top_p;
    a.min_p = sp.min_p;
    a.inv_t = greedy ? 1.0f : 1.0f / sp.temperature;
    a.rep = sp.penalty_repeat;
    a.freq = sp.penalty_freq;
    a.pres = sp.penalty_present;
    a.seed_lo = (uint32_t) sp.seed; a.seed_hi = (uint32_t) (sp.seed >> 32);
    a.ctr_lo = (uint32_t) sp.counter; a.ctr_hi = (uint32_t) (sp.counter >> 32);
#endif
    mtl::Dispatch d1, d2;
    d1.p = P(lsmp_, "samp_part", {}, "samp_part");
    const size_t cand_off = 4 * (size_t) row0 * PARTS * 64;
    d1.args = {mtl::Arg::B(lm_, 4 * (size_t) row0 * (size_t) V), mtl::Arg::B(sbias_), mtl::Arg::B(shist_), mtl::Arg::B(scv_, cand_off), mtl::Arg::B(sci_, cand_off), mtl::Arg::V(a)};
    d1.grid[0] = PARTS; d1.grid[1] = (uint32_t) Tn; d1.tg[0] = 256;
    d2.p = P(lsmp_, "samp_pick", {}, "samp_pick");
    d2.args = {mtl::Arg::B(scv_, cand_off), mtl::Arg::B(sci_, cand_off), mtl::Arg::B(tokout_, 4 * (size_t) row0), mtl::Arg::V(a)};
    d2.grid[0] = (uint32_t) Tn; d2.tg[0] = 256;
    const double t0 = now_ms();
    cx_->run_graph({d1, d2});
    ++samp_windows_;
    static const bool st = std::getenv("STRATA_METAL_SAMPLE_STATS") != nullptr;
    if (st && samp_windows_ % 200 == 0)
        std::fprintf(stderr, "strata metal: sampler %llu windows, last %d rows in %.2f ms\n", (unsigned long long) samp_windows_, Tn, now_ms() - t0);
    return true;
}

// ---------------------------------------------------------------------------------------------- the hook's entry points
namespace {
std::string g_shard1;
}
void window_register(void* w);
bool mtp_load_pending(Window* w, std::string& err);
void set_model_shard(const char* shard1) { g_shard1 = shard1 ? shard1 : ""; }
void set_expert_profile(const char* path) { g_expert_profile = path ? path : ""; }
void set_expert_profile_save(const char* path) { g_expert_profile_save = path ? path : ""; }
void set_vram_reserve_mib(int mib, bool given) {
    g_vram_reserve_mib = mib > 0 ? mib : 0;
    g_vram_reserve_given = given;
}
void save_expert_profile();
void flush_stream_exit();
void set_batch_slots(int n) {
    const int cap = strata::core::kqp_metal_enabled() ? 64 : 8;
    g_slot_cap = n > 0 ? std::min(n, cap) : 0;
}

// The draft vocabulary the build ships (data/draft_vocab.bin beside the build, else the compiled-in data folder): what a DFlash2-alone start without <mtp>/draft_vocab.bin
// uses (generate.cpp), and what Window::df2_bind falls back to.  STRATA_METAL_DRAFT_VOCAB names another file, or "full" for the whole head.
std::string draft_vocab_default() {
    const char* e = std::getenv("STRATA_METAL_DRAFT_VOCAB");
    if (e != nullptr && e[0] != 0 && std::string(e) != "full") return e;
    return strata_metal::resource(nullptr, "data", STRATA_METAL_DATA_DEFAULT) + "/draft_vocab.bin";
}
bool draft_vocab_whole_head() {
    const char* e = std::getenv("STRATA_METAL_DRAFT_VOCAB");
    return e != nullptr && std::string(e) == "full";
}

// One decode window per process: the prompt path (Prefill::init) may bring it up before the Verifier does.
namespace {
Window* g_the_window = nullptr;
}
// The serve loop's idle hooks for an arena that is not elastic, and for a resident model (generate.cpp next_line,
// STRATA_METAL_IDLE_RELEASE_MS)
bool idle_release() { return g_the_window != nullptr && g_the_window->stream_release(); }
bool idle_refill() { return g_the_window != nullptr && g_the_window->stream_refill(); }
// Another process needs memory: macOS reports critical pressure (level >= 4), or STRATA_METAL_PRESSURE_RELEASE_GB
// is explicitly set > 0 and system wired memory grew by more than that over its idle low.  Default is 0 (off) per
// Q4-08 (#11396 / #11806): Strata's own GPU wired allocations fluctuate by 1-2.4 GB while idle, which falsely
// evicted models at normal/warn pressure while critical-pressure (level >= 4) release stays active.
bool idle_pressure(uint64_t& wired_low) {
    static const double grow = [] {
        const char* e = std::getenv("STRATA_METAL_PRESSURE_RELEASE_GB");
        return (e && *e) ? std::atof(e) : 0.0;
    }();
    int level = 0;
    size_t len = sizeof level;
    sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0);
    vm_statistics64_data_t v;
    mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &c);
    const uint64_t wired = (uint64_t) v.wire_count * vm_page_size;
    wired_low = std::min(wired_low, wired);
    const bool hit = idle_pressure_hit(level, wired, wired_low, grow);
    if (hit) std::fprintf(stderr, "strata metal: memory wanted elsewhere (pressure level %d, wired %.1f GB, %.1f GB over its low)\n",
                          level, wired / 1e9, ((double) wired - (double) wired_low) / 1e9);
    return hit;
}
// The streamed arena follows memory (generate.cpp's serve loop and token hook call these)
bool arena_dynamic() { return arena_elastic_on() && g_the_window != nullptr && g_the_window->arena() != nullptr; }
void dense_offer() { if (g_the_window) g_the_window->dense_offer(); }
void dense_take_back() { if (g_the_window) g_the_window->dense_take_back(); }
// macOS's free count shows a shed chunk 1-2 s late, so each 100 ms tick read the same shortfall and shed again
// (45.7 -> 9 GB in a second at free 2.9 GB). What was shed in the last 2 s counts as free (linearly less as it ages)
// until macOS's count has it
namespace {
std::mutex g_shed_mu;
double g_shed_at = 0;
uint64_t g_shed_recent = 0;
uint64_t pending_shed_locked() {
    const double age = now_ms() - g_shed_at;
    return age >= 2000.0 ? 0 : (uint64_t) ((double) g_shed_recent * (1.0 - age / 2000.0));
}
uint64_t pending_shed() {
    std::lock_guard<std::mutex> g(g_shed_mu);
    return pending_shed_locked();
}
}  // namespace
uint64_t arena_shrink(uint64_t b) {
    const uint64_t f = arena_dynamic() ? g_the_window->arena()->shrink(b) : 0;
    if (f) {
        std::lock_guard<std::mutex> g(g_shed_mu);
        g_shed_recent = pending_shed_locked() + f;
        g_shed_at = now_ms();
    }
    return f;
}
uint64_t arena_grow(uint64_t b) { return arena_dynamic() ? g_the_window->arena()->grow(b) : 0; }
uint64_t arena_shed_prompt_band() { return arena_dynamic() ? g_the_window->arena()->shed_prompt_band() : 0; }
uint64_t arena_prompt_band_back() { return arena_dynamic() ? g_the_window->arena()->prompt_band_back() : 0; }
bool arena_grow_start(uint64_t b) { return arena_dynamic() && g_the_window->arena()->grow_start(b); }
bool arena_growing() { return arena_dynamic() && g_the_window->arena()->growing(); }
uint64_t arena_commit() { return arena_dynamic() ? g_the_window->arena()->grow_commit() : 0; }
void set_token_hook(std::function<void(bool)> f) { g_token_hook = std::move(f); }
uint64_t arena_shed() { return arena_dynamic() ? g_the_window->arena()->shed_bytes() : 0; }
// Free memory over the headroom (negative: short of it). Free = free and speculative pages, the file cache above
// vm_page_filecache_min and purgeable pages (macOS drops those at once), plus the shed arena pages macOS has not taken
// yet. Not kern.memorystatus_level: it counts every unwired page as available, so an image model's 18 GB (unwired
// between steps) looked free and the Mac swapped.
int64_t mem_spare() {
    vm_statistics64_data_t v;
    mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &c);
    // The headroom follows other programs' demand: 1.5 GB, plus 2 s of the rate their memory grows (taken at once,
    // halving every 2 s), so a quiet Mac lends the arena its slack and a loading model gets memory back within a tick
    // or two. Their memory is the sum of every other process's footprint (resident + compressed + swapped + wired GPU
    // buffers; ~1 ms for ~600 processes; root's are not readable and not counted): pages macOS moves between those
    // states, ours included, leave it flat, and only a program claiming more memory raises it. Not the system page
    // totals less our footprint: macOS updates our wired arena in the one and the other at different moments, and
    // every lag read as gigabytes of someone else's demand. Swap-ins also count: a program taking back pages macOS
    // displaced. Swap-outs do not: writing idle pages to disk is what the idle credit below allows
    double head = 1.5e9, demand = 0, back = 0, dt_s = 0;   // since the last call, in dt_s: demand, other programs' bytes
                                                           // claimed; back, bytes swapped in
    {
        static std::mutex mu;
        static double rate = 0, last_others = 0, last_swap = -1, level = 0;   // last_swap: swap-ins
        static auto at = std::chrono::steady_clock::time_point{};
        static std::vector<pid_t> pids(4096);
        std::lock_guard<std::mutex> g(mu);
        const auto t = std::chrono::steady_clock::now();
        double others = 0;
        const int n = proc_listallpids(pids.data(), (int) (pids.size() * sizeof(pid_t)));
        for (int i = 0; i < n; ++i) {
            rusage_info_v0 r;
            if (pids[(size_t) i] != getpid() && proc_pid_rusage(pids[(size_t) i], RUSAGE_INFO_V0, (rusage_info_t*) &r) == 0)
                others += (double) r.ri_phys_footprint;
        }
        const double swapped = (double) v.swapins * vm_page_size;
        const double dt = std::chrono::duration<double>(t - at).count();
        if (last_swap < 0) { last_others = level = others; last_swap = swapped; at = t; }
        else if (dt >= 0.05) {
            // the headroom counts every rise (noise only widens it); the credit only growth above the most they held in
            // about the last 10 s, so background ups and downs cancel (summing each tick's rise drained 70 GB of credit
            // in 80 s) while a model loading, even one that left a minute ago, counts in full
            const double theirs = std::max(0.0, others - last_others) + (swapped - last_swap);
            level = last_others + std::max(0.0, level - last_others) * std::exp(-dt / 10.0);
            demand = std::max(0.0, others - level) + (swapped - last_swap);
            back = swapped - last_swap;
            dt_s = dt;
            rate = std::max(theirs / dt, rate * std::pow(0.5, dt / 2.0));
            level = std::max(level, others);
            last_others = others;
            last_swap = swapped;
            at = t;
        }
        head += std::min(2.0 * rate, 24e9);
    }
    static const uint64_t fc_min = [] {   // the file cache macOS keeps: below it, it swaps other programs out instead
        unsigned long long n = 0;         // (a 4-byte count of pages, read into a zeroed 8)
        size_t l = sizeof n;
        return sysctlbyname("vm.vm_page_filecache_min", &n, &l, nullptr, 0) == 0 ? (uint64_t) n : 0;
    }();
    const uint64_t file = v.external_page_count > fc_min ? v.external_page_count - fc_min : 0;
    const uint64_t pg = (uint64_t) v.free_count + v.speculative_count + file + v.purgeable_count;
    const uint64_t shed = arena_dynamic() ? g_the_window->arena()->shed_resident() : 0;
    const int64_t pending = (int64_t) pending_shed();   // only ever cancels a shortfall, never makes room
    int pressure = 0;
    size_t len = sizeof pressure;
    sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &len, nullptr, 0);
    // the dense weights offered to macOS count as purgeable but are not room for the arena; only as much of them as
    // macOS counts as purgeable: what it has not taken back is still resident and in no other term
    const double offered = g_the_window ? std::min((double) g_the_window->dense_offered(), (double) v.purgeable_count * vm_page_size) : 0.0;
    // Other programs' memory (their anonymous pages and the compressor's) counts as room only up to a credit the LLM
    // earns by being used: an idle or lightly used engine takes no one's memory, so it never makes macOS compress into
    // swap (SSD writes). Taking it costs its owner a read back if it returns, which pays off only while the LLM keeps
    // working; so the credit is what the use so far has paid for (the rent-or-buy rule, never worse than twice the best
    // choice in hindsight). It grows by the whole arena per 12 min of forward passes (a long agent run reaches the
    // resident speed in about that; occasional requests earn a few percent), halves every 5 min without one, and loses
    // whatever other programs newly claim. Another model starting (1 GB claimed within ~2 s; models load at 1-30 GB/s,
    // apps claim far less) or a program reading its memory back from swap (0.1 GB within ~2 s; stray page touches run
    // ~0.003 GB/s, a model coming back 0.25 GB/s) means the bet is lost: the credit goes, and the arena gives back all it
    // took at once (taken off in proportion, an image model came back in 69 s instead of 30, or swapped out 6 GB).
    // STRATA_METAL_ARENA_CREDIT_CLOCK speeds its clock (tests only)
    const double clock = 1.0;
    const ExpertStream* a = arena_dynamic() ? g_the_window->arena() : nullptr;
    double credit = 0;
    if (a) {
        static std::mutex cmu;
        static double earned = 0, returning = 0, claimed = 0;
        std::lock_guard<std::mutex> g(cmu);
        const double t = dt_s * clock;
        returning = returning * std::exp(-dt_s / 2.0) + back;
        claimed = claimed * std::exp(-dt_s / 2.0) + demand;
        if (returning > 0.1e9 || claimed > 1e9) earned = 0;
        const double whole = (double) (a->arena_used_bytes() + a->shed_bytes());
        if (now_ms() - g_ran_at.load() < 1000.0) earned += whole / 720.0 * t;
        else earned *= std::pow(0.5, t / 300.0);
        earned = std::clamp(earned - demand, 0.0, whole);
        // their anonymous memory: macOS's anonymous and compressed pages less ours (resident, less the wired arena)
        const double theirs = std::max(0.0, (double) ((uint64_t) v.internal_page_count + v.compressor_page_count) * vm_page_size
                                                - ((double) proc_mem().rss - (double) a->wired_bytes()) - (double) shed);
        credit = std::min(earned, theirs);
    }
    const int64_t spare = (int64_t) ((double) (pg * vm_page_size + shed) + credit - offered - head);
    // warn clears seconds after the memory it asked for came back: at most one warn shrink a second (a full arena near the
    // limit otherwise shrank 4 GB every 100 ms through one warn)
    static auto warned = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    // at warn or worse with free memory under the headroom, the shortfall is free memory's alone: file cache and
    // purgeable pages macOS has not given up yet (an image model's weight files) are not room
    const int64_t strict = (int64_t) ((double) (((uint64_t) v.free_count + v.speculative_count) * vm_page_size + shed) + credit - head);
    auto settle = [&](int64_t x) { return x < 0 ? std::min<int64_t>(0, x + pending) : x; };
    if (pressure >= 2 && strict < 0) return settle(std::min<int64_t>(spare, strict));
    if (pressure < 2 || spare >= (int64_t) head) return settle(spare);   // warn counts only with free memory low too: a model
                                                                         // wiring most of RAM keeps macOS at warn by itself
    if (now - warned < std::chrono::seconds(1)) return std::min<int64_t>(spare, 0);   // neither shrink nor grow
    if (spare >= 0) warned = now;
    return settle(std::min<int64_t>(spare, -(int64_t) 1e9));
}
void* window_create() {
    if (g_the_window == nullptr) {
        g_the_window = new Window();
        if (std::getenv("STRATA_METAL_PROFILE")) std::atexit([] { if (g_the_window) g_the_window->print_prof(); });
    }
    return g_the_window;
}
void save_expert_profile() {
    if (g_the_window) g_the_window->stream_save_profile(true);
}
void flush_stream_exit() {
    if (g_the_window) {
        g_the_window->stream_save_profile(false);
        if (g_stream_window == g_the_window) {
            g_the_window->stream_report(stderr);
            g_stream_window = nullptr;
        }
        if (std::getenv("STRATA_METAL_PROFILE")) g_the_window->print_prof();
    }
}
void window_destroy(void* w) {
    if (w != nullptr && w == g_the_window) {
        if (g_stream_window == g_the_window) {
            g_the_window->stream_save_profile();
            g_the_window->stream_report(stderr);
            g_stream_window = nullptr;
        }
        delete g_the_window;
        g_the_window = nullptr;
        window_register(nullptr);
    }
}
bool window_init(void* w, const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err) {
    Window* x = (Window*) w;
    if (!x->ready()) {
        if (g_shard1.empty()) { err = "metal window: the model shard is not set (--native SHARD1)"; return false; }
        if (!x->init(g, ss, g_shard1, MAXT, max_cells, err)) return false;
        window_register(w);
        if (!mtp_load_pending(x, err)) return false;
        // Give the host code's unused device weight copies back now, not at the first window: until then a resident Mac
        // held them (~13.5 GB) beside the window's own, and a 32 GB M1 Pro with --batch slots and the picture reader swapped
        // 4-11 GB before its first request.  --batch: after window_init_slots (the slots bind their states there).
        if (!x->streaming() && g_slot_cap == 0) resident_purge();
    }
    x->set_max_t(max_t);
    *n_vocab = x->vocab();
    return true;
}
bool window_ensure(const strata::core::ModelGeometry& g, strata::core::SessionState& ss, int64_t max_cells, std::string& err) {
    int64_t nv = 0;
    return window_init(window_create(), g, ss, MAXT, max_cells, &nv, err);
}
bool window_sample_slot_row(void* w, int row, const strata::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err) {
    return ((Window*) w)->sample_slot_row(row, sp, hist, hist_len, tok, err);
}
void window_set_sampling(void* w, const strata::kernels::SamplerParams* sp, const int32_t* hist, int hist_len) {
    ((Window*) w)->set_sampling(sp, hist, hist_len);
}
void window_set_token_mask(void* w, const uint32_t* words, int64_t n_words, int rows) {
    Window* win = (Window*) w;
    win->token_mask = words;
    win->token_mask_words = n_words;
    win->token_mask_rows = rows;
}
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err) {
    // STRATA_LOGPOS (the quant yardstick, the KL harness): every window's head logits are read, also the prompt's
    // windows that sample nothing (head_sampling off)
    static const bool logpos = std::getenv("STRATA_LOGPOS") != nullptr;
    Window* win = (Window*) w;
    if (!win->run(T, tokens, pos0, head || logpos, out, err)) return false;
    if (!head) return true;
    // run() waits for the GPU. lm_ is shared memory: mask before the next sampler dispatch, then check its picks.
    return win->mask_head_rows(T, out, false, err) && win->sample_rows(T, out, err) &&
           win->mask_head_rows(T, out, true, err);
}
void window_flush_archives() {
    if (g_the_window) g_the_window->flush_archives();
}
}  // namespace strata::metal_engine
void strata_metal_window_flush_archives() { strata::metal_engine::window_flush_archives(); }
namespace strata::metal_engine {
#if defined(STRATA_Q4_LITE)
void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr);
uint64_t metal_cvec_gen();
void metal_cvec_copy_tables(std::vector<float>& dir, std::vector<float>& s, int& on);
#endif
void window_reset(const strata::core::SessionState* ss) {
    if (g_the_window == nullptr || !g_the_window->ready()) return;
    g_the_window->activate(g_the_window->set_of(ss));
    g_the_window->reset();
    g_the_window->activate(0);
}
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    g_the_window->activate(g_the_window->set_of(ss));   // a batch slot's session: that slot's running state
    const bool ok = g_the_window->checkpoint_save(c, err);
    g_the_window->activate(0);
    return ok;
}
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    g_the_window->activate(g_the_window->set_of(ss));
    const bool ok = g_the_window->checkpoint_restore(c, err);
    g_the_window->activate(0);
    return ok;
}
bool window_init_slots(void* w, const std::vector<strata::core::SessionState*>& slots, std::string& err) {
    if (!((Window*) w)->slots_init(slots, err)) return false;
    if (!((Window*) w)->streaming()) resident_purge();   // the last step of a --batch start (window_init's note)
    return true;
}
bool window_run_slots(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err, bool need_logits) {
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->run_slots(rows, S, tokens, pos, out, err, true, need_logits);
    ((Window*) w)->prof_add(true, now_ms() - t0);
    return ok;
}
bool window_run_slots_nohead(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->run_slots(rows, S, tokens, pos, nullptr, err, false);
    ((Window*) w)->prof_add(true, now_ms() - t0);
    return ok;
}
void window_zero_slot(void* w, int b) {
    if (w != nullptr) ((Window*) w)->zero_slot(b);
}
bool window_slot_copy_main(bool into_slot, int slot, int64_t upto, bool kv_only, std::string& err) {
    if (g_the_window == nullptr || !g_the_window->ready()) { err = "metal window: not up"; return false; }
    return g_the_window->slot_copy(into_slot, slot, upto, kv_only, err);
}
bool window_commit(void* w, int n_keep, std::string& err) {
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->commit(n_keep, err);
    ((Window*) w)->prof_add(false, now_ms() - t0);
    return ok;
}
bool window_commit_slot_prefixes(void* w, const int* keep, std::string& err) {
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->commit_slot_prefixes(keep, err);
    ((Window*) w)->prof_add(false, now_ms() - t0);
    return ok;
}
bool window_mtp_draft_slots(void* w, int A, const int* slots, const int* first_row, const int* keep,
                            const int32_t* tok_rows, const int64_t* pos0, int max_steps, int32_t* out_drafts,
                            float* out_probs, float min_p, int* out_n, std::string& err) {
    const double t0 = now_ms();
    const bool ok = ((Window*) w)->mtp_draft_slots(A, slots, first_row, keep, tok_rows, pos0, max_steps,
                                                   out_drafts, out_probs, min_p, out_n, err);
    ((Window*) w)->prof_add(true, now_ms() - t0);
    return ok;
}
void window_mtp_reset_slot(void* w, int b) {
    if (w) ((Window*) w)->mtp_reset_slot(b);
}
bool window_mtp_ready(void* w) {
    return w != nullptr && ((Window*) w)->mtp_ready();
}
bool window_copy_logits(void* w, int t, float* host) { return ((Window*) w)->copy_logits(t, host); }
const float* window_logits(void* w, int t) { return ((Window*) w)->logits_row(t); }

// the MTP hook (src/core/mtp.cpp under STRATA_GPU_METAL): the drafter lives beside the decode window it reads
namespace {
Window* g_window = nullptr;
}
void window_register(void* w) { g_window = (Window*) w; }
// the engine loads the drafter before the decode window exists: the path is kept and the window loads it at its init
std::string g_mtp_path;
int g_mtp_max_t = 0;
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err) {
    (void) err;
    // the MTP model in GGUF form (tools/mtp_pack.py) beside the rt directory: STRATA_METAL_MTP_GGUF, else
    // <rt>/../mtp-q2_0.gguf
    std::string path;
    if (const char* e = std::getenv("STRATA_METAL_MTP_GGUF")) path = e;
    else {
        std::string d = rt_dir;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
        path = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
    }
    g_mtp_path = path;
    g_mtp_max_t = max_t;
    return true;
}
void mtp_bind_state(strata::core::QsaState& st) {
    g_draft_state = &st;
    if (g_the_window && g_the_window->mtp_ready()) g_the_window->bind_draft(st);
}
bool mtp_load_pending(Window* w, std::string& err) {
    return g_mtp_path.empty() || w->mtp_load(g_mtp_path, g_mtp_max_t, err);
}
// Prefill::run's Metal side: the prompt read through the window, MAXT rows at a time (no head), each window
// committed; on_chunk (the MTP's K/V) after each, with the window's final residual rows in place.
bool prompt_run_rows(const int64_t* tokens, int64_t n, int64_t pos0,
                     const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err);
bool prompt_run(const int64_t* tokens, int64_t n, int64_t pos0, const float* const* embd_rows,
                const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    struct Rows {
        explicit Rows(const float* const* r) { g_embd_rows = r; }
        ~Rows() { g_embd_rows = nullptr; }
    } rows(embd_rows);
    return prompt_run_rows(tokens, n, pos0, on_chunk, err);
}
bool prompt_run_rows(const int64_t* tokens, int64_t n, int64_t pos0,
                     const std::function<bool(const float*, int64_t, int64_t, std::string&)>& on_chunk, std::string& err) {
    if (g_window == nullptr) { err = "metal prompt: the decode window is not up yet"; return false; }
    static const bool windows_env = std::getenv("STRATA_METAL_PROMPT") && std::string(std::getenv("STRATA_METAL_PROMPT")) == "window";
    // shortcut: a looped core (--loop-adapter) reads its prompt in decode windows (MAXT rows each, slower); the prompt
    // chain and the prompt GEMMs have no extra passes yet - port prompt_chain.inc when long prompts matter
    const bool windows = windows_env || g_window->looped();
    static const int64_t min_rows = std::getenv("STRATA_METAL_PROMPT_MIN") ? std::atoll(std::getenv("STRATA_METAL_PROMPT_MIN")) : 32;
    // #8838 / #11473: a native .strata pack's routed experts are never in the stream's arena (sx_open maps them; the GGUF holds zero
    // placeholders), and prompt_chunk reads the arena: its prompt takes the resident chain, which reads sx4_ / sxd_
    const bool chain = !g_window->streaming() || g_window->native_experts();
    if (!windows && chain && n >= min_rows) return g_window->prompt(tokens, n, pos0, on_chunk, err);
    if (!windows && !chain) {
        const char* e = std::getenv("STRATA_METAL_PROMPT_GEMM");
        const char* em = std::getenv("STRATA_METAL_PROMPT_GEMM_MIN");
        const int64_t mn = em ? std::atoll(em) : 64;
        if (!(e && std::string(e) == "0") && n >= mn) {
            if (!g_window->prompt_gemm_init(err)) return false;
            const int C = g_window->prompt_chunk_rows();
            std::vector<int32_t> tk32((size_t) C);
            g_window->prompt_region(true);
            bool ok = true;
            for (int64_t c = 0; c < n && ok; c += C) {
                const int k = (int) std::min<int64_t>(C, n - c);
                for (int i = 0; i < k; ++i) tk32[(size_t) i] = (int32_t) tokens[c + i];
                ok = g_window->prompt_chunk(tk32.data(), k, pos0 + c, err) && (!on_chunk || on_chunk(nullptr, k, pos0 + c, err));
            }
            g_window->prompt_region(false);
            return ok;
        }
    }
    constexpr int64_t kWinPromptChunk = 8;
    int32_t tk[8], out[8];
    for (int64_t c = 0; c < n; c += kWinPromptChunk) {
        const int k = (int) std::min<int64_t>(kWinPromptChunk, n - c);
        for (int i = 0; i < k; ++i) tk[i] = (int32_t) tokens[c + i];
        if (!g_window->run(k, tk, pos0 + c, false, out, err) || !g_window->commit(k, err)) return false;
        if (!g_window->tap_deliver_dec(k, pos0 + c, err)) return false;   // DFlash2
        if (on_chunk && !on_chunk(nullptr, k, pos0 + c, err)) return false;
    }
    return true;
}
struct MetalPromptSeg {
    const int64_t* tokens = nullptr;
    int64_t n = 0;
    int64_t pos0 = 0;
    strata::core::SessionState* ss = nullptr;
};
bool prompt_run_multi(const std::vector<MetalPromptSeg>& segs, std::string& err) {
    if (g_window == nullptr) { err = "prefill: multi-prompt read declined (metal window not up)"; return false; }
    if (!g_window->kqp_metal_on()) { err = "prefill: multi-prompt read declined (STRATA_KQP_METAL off)"; return false; }
    if (g_window->streaming() || g_window->looped()) { err = "prefill: multi-prompt read declined (streaming/looped)"; return false; }
    static const bool windows_env = std::getenv("STRATA_METAL_PROMPT") && std::string(std::getenv("STRATA_METAL_PROMPT")) == "window";
    if (windows_env) { err = "prefill: multi-prompt read declined (STRATA_METAL_PROMPT=window)"; return false; }
    static const int64_t min_rows = std::getenv("STRATA_METAL_PROMPT_MIN") ? std::atoll(std::getenv("STRATA_METAL_PROMPT_MIN")) : 32;
    std::vector<Window::MultiSeg> msegs;
    msegs.reserve(segs.size());
    for (const auto& sg : segs) {
        if (sg.n < min_rows || sg.tokens == nullptr || sg.ss == nullptr) {
            err = "prefill: multi-prompt read declined (segment shorter than min_rows)";
            return false;
        }
        Window::MultiSeg ms;
        ms.tokens = sg.tokens;
        ms.n = sg.n;
        ms.pos0 = sg.pos0;
        ms.ss = sg.ss;
        ms.set = g_window->set_of(sg.ss);
        msegs.push_back(ms);
    }
    return g_window->prompt_multi(msegs, err);
}
int64_t mtp_attn_cells() { return G_BUD; }   // mtp_encode: the draft attention reads [max(0, cell0 - (G_BUD - 1)), cell0]
// the most rows one on_chunk call of prompt_run_rows reports: the prompt chain's chunk, the prompt GEMMs' (streaming), a decode
// window's (MtpDrafter::prompt_chunk_max: no chunk is longer, so a tail checkpoint leaves at most this many rows)
static int prompt_chain_rows();   // prompt_chain.inc
int64_t prompt_chunk_max() {
    int64_t m = std::max<int64_t>(MAXT, prompt_chain_rows());
    if (g_window != nullptr) m = std::max<int64_t>(m, g_window->prompt_gemm_rows());
    return m;
}
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, int64_t first_needed, std::string& err) {
    if (g_window == nullptr) { err = "metal mtp: no decode window"; return false; }
    return g_window->mtp_prefill(next_tokens, n, cell0, first_needed, err);
}
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err) {
    if (g_window == nullptr) { err = "metal mtp: no decode window"; return false; }
    const double t0 = now_ms();
    const bool ok = g_window->mtp_draft(T, tokens, p, a, max_steps, drafts, probs, min_p, n_drafts, err);
    g_window->prof_add(true, now_ms() - t0);
    return ok;
}

#include "prompt_chain.inc"
#include "loop.inc"
#include "dflash2.inc"

}  // namespace strata::metal_engine
namespace strata::gpu { void* host_view(const void* device_pointer); }
namespace strata::kernels {
void mrope_table_set(const int32_t* device_table) {
    strata::metal_engine::g_mrope_dev = device_table;
    strata::metal_engine::g_mrope_host =
        device_table ? (const int32_t*) strata::gpu::host_view(device_table) : nullptr;
}
const int32_t* mrope_table() { return strata::metal_engine::g_mrope_dev; }
}  // namespace strata::kernels
namespace strata::metal_engine {
#if defined(STRATA_Q4_LITE)
void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr);
uint64_t metal_cvec_gen();
void metal_cvec_copy_tables(std::vector<float>& dir, std::vector<float>& s, int& on);
#endif

}  // namespace strata::metal_engine
