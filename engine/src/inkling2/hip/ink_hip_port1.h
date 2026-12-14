// engine/src/inkling2/hip/ink_hip_port1.h
// Pure host/device logic of the ink-port1 switches (no HIP calls, no globals): host unit test tests/core/ink_hip_port1_test.cpp.
//
//   STRATA_INK_SYNC_H2D=1      synchronous copies for the tiny pageable batch descriptors (default off)
//   STRATA_INK_DEC_SPLITS=N    N KV splits (8, 16 or 32; 4 = shipped) for the one-token decode attention of the GLOBAL visits (default off)
//   STRATA_INK_DEC_SPLITS_MIN_CTX=P   the split count applies from position P on (default 8192)
//   STRATA_INK_DEC_FUSE=<0..31> bit set of exact decode launch-reduction fusions (ink-fuse; default 0 = shipped path)
//   STRATA_INK_GFX11_FAST=1    the Strix Halo "fast set" (fused SWA prefill attention, fused loop controllers, chunk 2048) on gfx1100..gfx1103
//
// Idea from the community forks: tsampazk/Strata 0a4f4c609 (sync H2D), maakiopus/Strata 25184b85a + pengin0503/Strata 085f72582 (decode splits),
// pengin0503/Strata 83d04b4e3 (gfx1101 gate).  Forks share the upstream licence; the LICENSE of each fork was not opened.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

namespace strata::inkling2::port1 {

// "1" switches a flag on; unset, empty, or anything else leaves it off.
inline bool flag_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

// ---- decode attention splits -------------------------------------------------------------------------------------------------------------
inline constexpr int kDecSplitsBase = 4;            // the shipped split count of k3_flash_splitkv_part / _reduce
inline constexpr int kDecSplitsMinCtxDefault = 8192;
inline constexpr int kDecSplitsMax = 32;            // the partials buffer is sized for this many splits per head

// STRATA_INK_DEC_SPLITS value -> split count: 8, 16 and 32 are taken, everything else (unset, 0, 4, 5, -3, text) is the shipped 4.
inline int dec_splits_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsBase;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 1000) return kDecSplitsBase;
        n = n * 10 + (*p - '0');
    }
    return (n == 8 || n == 16 || n == 32) ? n : kDecSplitsBase;
}

inline int dec_splits_min_ctx_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kDecSplitsMinCtxDefault;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 100000000) return kDecSplitsMinCtxDefault;
        n = n * 10 + (*p - '0');
    }
    return n;
}

// Splits used by ONE row: a function of the row's own position only (never of the batch), so a row walks its keys the same way in a
// decode step and in a verify batch.  A sliding-window visit (swa_window > 0) always keeps the shipped 4.
constexpr int dec_splits_eff(int n_cfg, int swa_window, int cur_pos, int min_ctx) noexcept {
    return (n_cfg > kDecSplitsBase && swa_window <= 0 && cur_pos >= min_ctx) ? n_cfg : kDecSplitsBase;
}

// The key range [beg, end) of split `sp` of `n` splits for a row at position cur_pos (the shipped formula of k3_flash_splitkv_part).
struct SplitRange { int beg; int end; };
constexpr SplitRange dec_split_range(int n, int sp, int swa_window, int cur_pos) noexcept {
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    const int total = cur_pos - k_start + 1;
    const int chunk = (total + n - 1) / n;
    const int beg = k_start + sp * chunk;
    const int e = beg + chunk;
    return SplitRange{beg, (cur_pos + 1 < e) ? (cur_pos + 1) : e};
}

// ---- gfx11 fast set gate -------------------------------------------------------------------------------------------------------------------
// The device architectures the Strix Halo fast set is enabled on by STRATA_INK_GFX11_FAST=1.  `arch` is hipDeviceProp_t::gcnArchName
// ("gfx1100", or "gfx1100:sramecc-:xnack-" with feature suffixes).  gfx1103 is always an iGPU (780M / 760M), the others are discrete cards.
inline bool gfx11_fast_arch(const char* arch) noexcept {
    if (arch == nullptr) return false;
    static constexpr const char* kArch[] = {"gfx1100", "gfx1101", "gfx1102", "gfx1103"};
    for (const char* a : kArch) {
        const size_t n = std::strlen(a);
        if (std::strncmp(arch, a, n) == 0 && (arch[n] == '\0' || arch[n] == ':')) return true;
    }
    return false;
}

// env_on: STRATA_INK_GFX11_FAST is "1".  ep2: two-GPU expert split (never specialised).  integrated: hipDeviceProp_t::integrated.
inline bool gfx11_fast_applies(const char* arch, bool integrated, bool ep2, bool env_on) noexcept {
    if (!env_on || ep2 || !gfx11_fast_arch(arch)) return false;
    const bool is_1103 = std::strncmp(arch, "gfx1103", 7) == 0;
    return is_1103 || !integrated;
}

// chunk: STRATA_INK_GFX11_CHUNK text -> rows per prefill step (2048 default; 64..16384 else the default).
inline int gfx11_fast_chunk(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 2048;
    int n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9' || n > 100000) return 2048;
        n = n * 10 + (*p - '0');
    }
    return (n >= 64 && n <= 16384) ? n : 2048;
}

// ---- STRATA_INK_FAST_<NAME> (ink-fast): STRATA_INK_GFX11_FAST taken apart, five default-off sub-switches ----------------------------------------
// STRATA_INK_GFX11_FAST=1 is the bundle = all five bits together (kFastAll).  Each STRATA_INK_FAST_<NAME>=1 turns on ONE part of it (same gfx1100..gfx1103 gate, same
// fp16/f32 kernels, no kernel was changed to make them separable: only the host conditions that chose the bundle's paths were split).
//   1  kFastChunk       CHUNK        prefill chunk (STRATA_INK_GFX11_CHUNK, default 2048 rows) and the dispatch-guard cap set to it.  No kernel changes; every row is computed by the shipped
//                                    kernels, in batches of a different size.  Class: UNVERIFIED (expected reduction-order only; the shipped kernels pick tiles by batch size).
//   2  kFastAttnSwa     ATTN_SWA     sliding-window visits (40 of 48) of a contiguous single-slot prefill batch of >= 64 rows: fp16 WMMA flash kernel (Q, K, V, P in fp16, fp32 accumulate,
//                                    rel-pos table in fp16) + fused Q/R/K/V norm-clip + fixed SWA ring (window + 64) with the tail store.  Class: PRECISION (fp16 operands).
//   4  kFastAttnGlobal  ATTN_GLOBAL  global visits (8 of 48) of the same batches through the same fp16 kernel (K/V of the pool).  Class: PRECISION (fp16 operands).
//   8  kFastLoopCtrl    LOOPCTRL     the 3 attention loop controllers (RMS + down + up) and the post-norm of a visit in ONE launch (k1_loop_ctrl_fused_norm_halo) for batches of <= 16 rows
//                                    (decode step, verify window; never the prefill chunk).  Class: REDUCTION-ORDER (own RMS/dot reduction trees; same operands in fp32).
//   16 kFastFlush       FLUSH        the periodic stream flush every guard stride visits of a batch of >= 32 rows is an event record + query instead of hipStreamSynchronize.
//                                    Class: EXACT (host scheduling only, no arithmetic).
inline constexpr unsigned kFastChunk = 1u, kFastAttnSwa = 2u, kFastAttnGlobal = 4u, kFastLoopCtrl = 8u, kFastFlush = 16u, kFastAll = 31u;
enum class FastClass { Exact, ReductionOrder, Precision, Unverified };
inline constexpr unsigned kFastBitOf[5] = {kFastChunk, kFastAttnSwa, kFastAttnGlobal, kFastLoopCtrl, kFastFlush};
inline constexpr const char* kFastEnv[5] = {"STRATA_INK_FAST_CHUNK", "STRATA_INK_FAST_ATTN_SWA", "STRATA_INK_FAST_ATTN_GLOBAL", "STRATA_INK_FAST_LOOPCTRL", "STRATA_INK_FAST_FLUSH"};
inline constexpr const char* kFastNameOf[5] = {"CHUNK", "ATTN_SWA", "ATTN_GLOBAL", "LOOPCTRL", "FLUSH"};
inline constexpr FastClass kFastClassOf[5] = {FastClass::Unverified, FastClass::Precision, FastClass::Precision, FastClass::ReductionOrder, FastClass::Exact};
inline const char* fast_class_name(FastClass c) noexcept {
    switch (c) {
        case FastClass::Exact: return "exact";
        case FastClass::ReductionOrder: return "reduction-order only";
        case FastClass::Precision: return "precision-changing (fp16 operands)";
        default: return "unverified (not proven bit-exact)";
    }
}
inline FastClass fast_class(unsigned bit) noexcept {
    for (int i = 0; i < 5; ++i) if (kFastBitOf[i] == bit) return kFastClassOf[i];
    return FastClass::Unverified;
}
// The bit set requested: the bundle ("1" on STRATA_INK_GFX11_FAST) is all five bits; each STRATA_INK_FAST_<NAME>="1" adds its own.  `get` reads one environment variable
// (std::getenv in the engine, a table in the host test).
using EnvGetter = const char* (*)(const char*);
inline unsigned fast_bits_requested(EnvGetter get) noexcept {
    if (get == nullptr) return 0u;
    if (flag_on(get("STRATA_INK_GFX11_FAST"))) return kFastAll;
    unsigned b = 0u;
    for (int i = 0; i < 5; ++i) if (flag_on(get(kFastEnv[i]))) b |= kFastBitOf[i];
    return b;
}
// true when the bundle switch is the one that is on (the sub-switches then add nothing)
inline bool fast_bundle_requested(EnvGetter get) noexcept { return get != nullptr && flag_on(get("STRATA_INK_GFX11_FAST")); }
// An active set is bit-exact against the stock build only when every bit in it is (FLUSH alone).
constexpr bool fast_bits_exact(unsigned bits) noexcept { return (bits & ~kFastFlush) == 0u; }
// The sub-switch bits and the attention gate of the visit kinds, as the backend asks them.  bundle=false: sub-switch mode; the two attention bits select the visit kind.
constexpr bool fast_attn_visit(unsigned bits, bool is_swa) noexcept { return (bits & (is_swa ? kFastAttnSwa : kFastAttnGlobal)) != 0u; }
// Prefill rows per step of kFastChunk (STRATA_INK_GFX11_CHUNK) when the bit is on, else 0 = keep the shipped chunk.
inline int fast_chunk_rows(unsigned bits, const char* chunk_env) noexcept { return (bits & kFastChunk) ? gfx11_fast_chunk(chunk_env) : 0; }

// What a bit set means for the engine's Strix Halo state on a gfx110x card (StrixHaloCfg of ink_hip_strixhalo_cfg.hpp is filled from this): swa_fused = the ring / SWA-visit
// side of the fused attention, attn_global = its global-visit side, ctrl = fused loop controllers, flush = non-blocking flush, chunk = rows per prefill step (0 = shipped).
// The bundle (kFastAll) is the set the engine had before the split: swa_fused, global attention, controllers, non-blocking flush, chunk gfx11_fast_chunk().
struct FastPlan { bool swa_fused; bool attn_global; bool ctrl; bool flush; int chunk; };
inline FastPlan fast_plan(unsigned bits, const char* chunk_env) noexcept {
    return FastPlan{(bits & kFastAttnSwa) != 0u, (bits & kFastAttnGlobal) != 0u, (bits & kFastLoopCtrl) != 0u, (bits & kFastFlush) != 0u, fast_chunk_rows(bits, chunk_env)};
}

// ---- STRATA_INK_DEC_FUSE (ink-fuse): exact launch-reduction fusions of the one-token decode, a bit set ----------------------------------------
// Default 0 = the shipped path, byte for byte.  Every bit keeps the arithmetic order of every reduction of the kernels it replaces (see ink_hip_decfuse.hip.h).
//   1  kFuseQkv         one launch for the QKV projection of the visits whose Q, K and V inputs differ (global visits and visits with loop messages):
//                       qrg + sink + k + v (+ the two ShortConv weight projections of a global visit) -> k_bf16_gemv1_qkvrg_mi          (-72 launches per token)
//   2  kFuseKvSconv     ShortConv of K and V folded into the K/V head blocks of the Q/R/K/V norm + KV store + rel-pos kernel               (-48)
//   4  kFuseAttn        split-KV decode attention part + reduce in one kernel (the last block of a head merges the 4 partials)           (-48)
//   8  kFuseRouter      router gemv + top-8 + the f16 copy of the MLP input in one kernel (the last block of a row does the top-8)        (-48)
//   16 kFuseRouterMix   the pre-MLP AttnRes mix + RMSNorm of a visit without loop messages is recomputed inside the router blocks         (-24)
//   32 kFuseMoeTail     (ink-r2) expert down-projection w2 + the weighted reduce + MLP ShortConv + residual add in one launch: the last of the
//                       top_k expert blocks of a column tile does the reduce/ShortConv/add of its 8 columns                                (-48)
inline constexpr unsigned kFuseQkv = 1u, kFuseKvSconv = 2u, kFuseAttn = 4u, kFuseRouter = 8u, kFuseRouterMix = 16u, kFuseMoeTail = 32u, kFuseAll = 63u;

// "0".."63" (decimal digits only) is the bit set; unset, empty, text, a sign, a value above 63 or a leading-garbage string is 0 (off).
inline unsigned dec_fuse_parse(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0u;
    unsigned n = 0;
    for (const char* p = v; *p; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        n = n * 10u + static_cast<unsigned>(*p - '0');
        if (n > kFuseAll) return 0u;
    }
    return n;
}

// Tickets per launch family (device counters, zero between launches: the last block resets its own counter).  Attention: m * n_head + head
// (m < kFuseMaxRows); router: kFuseMaxRows * n_head + m.
inline constexpr int kFuseMaxRows = 64;
constexpr int fuse_attn_ticket(int m, int head, int n_head) noexcept { return m * n_head + head; }
constexpr int fuse_router_ticket(int m, int n_head) noexcept { return kFuseMaxRows * n_head + m; }
constexpr int fuse_ticket_count(int n_head) noexcept { return kFuseMaxRows * (n_head + 1); }
// ink-r2 bit 32 (MoE tail): one ticket per (row, 8-column tile) after the attention and router tickets; the counter reaches top_k (arrivals) then resets.
inline constexpr int kFuseMoeRows = 16, kFuseMoeTiles = 512;        // rows <= 16 (decode is B <= 12), tiles <= 512 (D <= 4096)
constexpr int fuse_moe_ticket(int n_head, int row, int tile) noexcept { return fuse_ticket_count(n_head) + row * kFuseMoeTiles + tile; }
constexpr int fuse_ticket_total(int n_head) noexcept { return fuse_ticket_count(n_head) + kFuseMoeRows * kFuseMoeTiles; }
// Where bit 32 can run: the generic one-token path (the caller adds the path conditions); D a multiple of 8 so every 8-row tile is whole.
constexpr bool fuse_moe_tail_ok(int B, int D, int top_k) noexcept { return B >= 1 && B <= 12 && D >= 8 && D <= 4096 && (D & 7) == 0 && top_k >= 1 && top_k <= 8; }
constexpr bool fuse_is_last(int ticket, int n_arrivals) noexcept { return ticket == n_arrivals - 1; }

// Multi-input QKV gemv: the rows of the concatenated weight [q | r | gate | k | v] followed by the n_sink sink rows; a block is 8 waves = 8 rows.
// Which activation a block reads follows from its first row, so every segment boundary must be a multiple of 8 (qkv_layout_ok).
enum QkvSeg : int { kSegQ = 0, kSegR = 1, kSegG = 2, kSegK = 3, kSegV = 4, kSegSink = 5 };
struct QkvRow { int seg; int idx; };   // idx: the index in the output array of the segment (sink: the sink index)
constexpr QkvRow qkv_row_map(int row, int q_dim, int r_dim, int kv_dim) noexcept {
    return row < q_dim                      ? QkvRow{kSegQ, row}
         : row < q_dim + r_dim              ? QkvRow{kSegR, row - q_dim}
         : row < 2 * q_dim + r_dim          ? QkvRow{kSegG, row - q_dim - r_dim}
         : row < 2 * q_dim + r_dim + kv_dim ? QkvRow{kSegK, row - (2 * q_dim + r_dim)}
         : row < 2 * q_dim + r_dim + 2 * kv_dim ? QkvRow{kSegV, row - (2 * q_dim + r_dim + kv_dim)}
                                            : QkvRow{kSegSink, row - (2 * q_dim + r_dim + 2 * kv_dim)};
}
// Activation selector of a block (0 = Q input, 1 = K input, 2 = V input); the sink rows read the Q input (the shipped k_bf16_gemv1_qkvrg does).
constexpr int qkv_block_input(int block, int q_dim, int r_dim, int kv_dim) noexcept {
    const QkvRow r = qkv_row_map(block * 8, q_dim, r_dim, kv_dim);
    return r.seg == kSegK ? 1 : (r.seg == kSegV ? 2 : 0);
}
constexpr int qkv_gemv_blocks(int q_dim, int r_dim, int kv_dim, int n_sink) noexcept { return (2 * q_dim + r_dim + 2 * kv_dim + n_sink + 7) / 8; }
// Every segment starts on a block boundary: a block never mixes two activations.
constexpr bool qkv_layout_ok(int q_dim, int r_dim, int kv_dim) noexcept {
    return (q_dim & 7) == 0 && (r_dim & 7) == 0 && (kv_dim & 7) == 0;
}

// ---- STRATA_INK_ROUTE_TRACE (ink-r2): expert routing trace of the decode / small-window forward, default off -------------------------------------
// The device keeps int16 ids [row][visit][8] (-1 = not written / dropped); the host appends one text line per row per forward call:
//   "R <seq> <kind> <B> <row> <pos> <tok> <ids of visit 0>|<ids of visit 1>|..."   ids comma separated, top_k per visit.
// <kind> is dec (B == 1) or win (2..16 rows).  The header line (once per file) gives the visit -> layer map so loops can be told apart.
inline constexpr int kRouteTraceMaxRows = 16, kRouteTraceTopK = 8;
constexpr size_t route_trace_index(int row, int visit, int n_visits, int k) noexcept {
    return (static_cast<size_t>(row) * static_cast<size_t>(n_visits) + static_cast<size_t>(visit)) * kRouteTraceTopK + static_cast<size_t>(k);
}
inline bool route_trace_on(const char* path) noexcept { return path != nullptr && path[0] != '\0'; }
inline std::string route_trace_header(int n_visits, int top_k, int n_experts, const int* visit_layer) {
    std::string s = "# ink-route-trace v1 n_visits=" + std::to_string(n_visits) + " top_k=" + std::to_string(top_k) + " n_experts=" + std::to_string(n_experts) + " visit_layer=";
    for (int v = 0; v < n_visits; ++v) { if (v) s += ','; s += std::to_string(visit_layer ? visit_layer[v] : -1); }
    s += '\n';
    return s;
}
inline std::string route_trace_line(long seq, const char* kind, int B, int row, int pos, int tok, const int16_t* ids, int n_visits, int top_k) {
    std::string s = "R " + std::to_string(seq) + " " + kind + " " + std::to_string(B) + " " + std::to_string(row) + " " + std::to_string(pos) + " " + std::to_string(tok) + " ";
    for (int v = 0; v < n_visits; ++v) {
        if (v) s += '|';
        for (int k = 0; k < top_k; ++k) { if (k) s += ','; s += std::to_string(ids[route_trace_index(row, v, n_visits, k)]); }
    }
    s += '\n';
    return s;
}

}  // namespace strata::inkling2::port1
