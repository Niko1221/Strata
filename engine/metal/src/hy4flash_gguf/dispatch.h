// engine/metal/src/hy4flash_gguf/dispatch.h - the hy4-flash engine's own dispatch rules.
//
// WHY THE QWEN ENGINE'S HELPERS ARE NOT REUSED: `metal/src/engine/window.cpp` chooses its GEMV tiles from the
// token count and from environment variables, has a half-activation / half-accumulation path
// (STRATA_METAL_F16) and a timing path that produces WRONG results (STRATA_METAL_SKIP).  hy4-flash's numerics are
// frozen on f32 activations and on T invariance - the same position must give bit-identical output for any
// DECODE window size T = 1..8 - so the tile strategy here is fixed and those switches are REFUSED rather than
// honoured.  (T invariance covers DECODE only: a chunk of more than 8 positions runs the fp32 MMA below, a
// trailing chunk of 8 or fewer runs the GEMV, and the two order their sums differently, so prefill is judged by
// tolerance against decode rather than bitwise.  Every DECODE path is bitwise.)  Refusing beats a silent
// downgrade: a run that quietly used half activations would pass nothing and look like a numerics bug in the
// kernels.
//
// The tile choice itself is in msl/hy4_flash_kernels.h, shared with the kernel parity tests so the two cannot drift.
// `DenseGemvF32` and the MoE helpers below are shared the same way - the kernel tests' own gemv / moe headers
// forward to this one, so there is a single copy.
#pragma once

#include "hy4_flash_kernels.h"
#include "mtl_rt.h"
#include "resident_uma_v2.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace strata::hy4_flash {

/// "" when the environment is one this engine may run in, else the variable that forbids it and why.
///
/// The list itself lives in `mtl::deterministic_env_violation` (mtl_rt.h), because `Context::lock_safe_math`
/// has to end the process on the same set at compile time: STRATA_METAL_MATH=fast is in it because `mtl_rt.mm`
/// lets that variable override the `fast_math=false` a caller passes to `Context::compile`, so passing the
/// argument is not enough to get safe math.  This is the host-side face of the same check, run before the engine
/// has a device.
std::string rejected_env();

// ---- the dense GEMV, f32 activations -------------------------------------------------------------------------------
// mirrors GemvArgs in metal/kernels/gemv.metal
struct GemvArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};

/// Clears the memory barrier of every dispatch in `ds` after index `at`, i.e. says "these may overlap".
///
/// `mtl::Context::run_graph` puts a device memory barrier before every dispatch whose `barrier` is set, and a
/// barrier on this hardware costs about as much as a small dispatch, so serialising a large group of small
/// dispatches can be most of a prefill chunk's GPU time.  Use this ONLY for a group of dispatches that write
/// disjoint memory and read nothing the group writes - the splits of one `DenseGemvF32::append` (disjoint token
/// rows), the arena chunks of one MoE sub-batch (disjoint entry ranges).  It is a SCHEDULING change: bitwise
/// identical, and `--prefill-consistency` is the evidence.
/// `HY4_FLASH_OVERLAP` is a bit mask over the groups below, so one of them can be turned off on its own when a
/// bisection needs it.  Default: all of them.
/// (kOverlapHeads, bit 2, now selects nothing: the per-head GEMVs it covered are one dispatch per 8 tokens, so
/// their splits fall under kOverlapGemvSplit.  It stays reserved so an existing mask keeps its meaning.)
enum { kOverlapGemvSplit = 1, kOverlapHeads = 2, kOverlapMoeGu = 4, kOverlapMoeDown = 8, kOverlapAll = 15 };
inline int overlap_mask() {
    static const int m = [] {
        if (const char* e = std::getenv("HY4_FLASH_OVERLAP")) return std::atoi(e);
        return (int) kOverlapAll;
    }();
    return m;
}
inline void relax_after(std::vector<mtl::Dispatch>& ds, size_t at, int group) {
    if ((overlap_mask() & group) == 0) return;
    for (size_t i = at + 1; i < ds.size(); ++i) ds[i].barrier = false;
}

/// mirrors Hy4FlashDenseMmArgs in msl/hy4_flash_mm.metal (the name carries "Dense" because hy4_flash_moe_mm.metal - the prefill
/// MoE grouped GEMM, compiled into the SAME library - has its own Hy4FlashMmArgs with different fields)
struct MmArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};

/// Prefill's dense GEMMs on the matrix units (msl/hy4_flash_mm.metal): a window of more than kHy4FlashGemvMaxTok rows runs as
/// ONE fp32 MMA dispatch instead of ceil(T / 8) GEMVs.  OPT-IN PER SHAPE (`allow_mm`), because "more than 8 rows"
/// alone does NOT mean prefill: Mtp::catch_up builds the draft block's cache 1024 rows at a time (mtp.cpp
/// encode_rows), and that feeds drafting, which is decode.  Forward's dense shapes opt in (its only windows above
/// kMaxWindow are prefill chunks); Mtp's do not, so every MTP value stays bitwise what it was.
///
/// The result is NOT bitwise the GEMV's (the sums are ordered differently; no operand is rounded, see the .metal),
/// which prefill tolerates rather than requires to match.  HY4_FLASH_PREFILL_DENSE_MM=0 keeps the GEMV path (an A/B, and
/// the bitwise behaviour).
/// (tests flip it with set_prefill_mm to compare against the GEMV split; the engine only reads the environment)
inline bool& prefill_mm_flag() {
    static bool on = [] {
        const char* e = std::getenv("HY4_FLASH_PREFILL_DENSE_MM");
        if (e == nullptr || *e == 0) return true;
        return std::string(e) == "half" || std::string(e) == "f16" || std::string(e) == "f32" || std::atoi(e) != 0;
    }();
    return on;
}
inline bool prefill_mm_enabled() { return prefill_mm_flag(); }
/// HY4_FLASH_PREFILL_DENSE_MM=half (opt-in): rounds both dense MMA operands to fp16 when staging (Metal 3
/// hy4_flash_mmh), still accumulating in fp32. Default OFF (`f32`) because M5 Max silicon A/B showed Metal 3
/// hy4_flash_mmh was 3.3-7.2% slower than f32 dense MMA AND degraded KLD +39% (0.0447 -> 0.0621, top-1 95.00% ->
/// 93.85%); Metal 4 MPP dense FP16 lands in Stage 2.
inline bool prefill_mm_half() {
    static const bool h = [] {
        const char* e = std::getenv("HY4_FLASH_PREFILL_DENSE_MM");
        if (e == nullptr || *e == 0) return false;
        return std::string(e) == "half" || std::string(e) == "f16";
    }();
    return h;
}
inline void set_prefill_mm(bool on) { prefill_mm_flag() = on; }

/// Runtime Metal 4 MPP cooperative-tensor K4 layout probe (distinguishes Apple M5+ from M1-M4 Macs).
/// Returns true ONLY when the device supports Metal 4 AND cooperative tensors have M5's 4-consecutive-k layout.
/// Honors COOP_K4=0|1 override for testing M1-M4 simdgroup_matrix fallback on M5 silicon.
inline bool probe_moe_mpp(mtl::Context& cx) {
    if (const char* e = std::getenv("COOP_K4"); e != nullptr && *e != '\0') {
        if (std::atoi(e) == 0) return false;
    }
    if (!cx.supports_metal4()) return false;
    const std::string probe_file = strata_hy4_flash_metal::kernel_dir() + "/hy4_flash_coop_probe.metal";
    std::string why;
    const int plib = cx.compile_try({probe_file}, strata_hy4_flash_metal::hy4_flash_prelude(), false, &why);
    if (plib < 0) return false;
    mtl::Pipeline p = cx.pipeline(plib, "hy4_flash_coop_layout_16_64_32");
    mtl::Buffer out = cx.alloc(32 * 128 * 4 * sizeof(int));
    mtl::Dispatch d;
    d.p = &p;
    d.args = {mtl::Arg::B(out)};
    d.tg[0] = 32;
    cx.run({d});
    const int* o = out.as<int>();
    bool k4 = true;
    for (int l = 0; l < 32 && k4; ++l) {
        const int* q = o + l * 128 * 4;
        const int cap = q[2];
        if (cap < 4) { k4 = false; break; }
        for (int i = 0; i + 3 < cap && k4; i += 4)
            for (int j = 1; j < 4; ++j)
                if (q[(i + j) * 4] != q[i * 4] + j || q[(i + j) * 4 + 1] != q[i * 4 + 1]) { k4 = false; break; }
    }
    cx.free(out);
    return k4;
}

/// Zero-env dense MMA dispatch counters for Rule-2 HY4_FLASH_DISPATCH_STATS telemetry.
struct DenseMmCounters {
    static std::atomic<uint64_t>& total() { static std::atomic<uint64_t> c{0}; return c; }
    static std::atomic<uint64_t>& half() { static std::atomic<uint64_t> c{0}; return c; }
};

/// HY4_FLASH_MM_RANGE=1: every prefill MMA shape records max |w| and max |x| over all its dispatches (msl/hy4_flash_mm.metal's
/// range probe), printed to stderr at exit - whether each operand would fit fp16 (max 65504).  The slots live in
/// host memory this owns, so the report does not depend on the Metal context still existing.  A DIAGNOSTIC: it
/// takes a slot per shape while shapes are built (single-threaded, like every other pipeline here), never frees its
/// 16 KiB, and is off unless the variable is set.
class MmRange {
public:
    static MmRange& get() {
        static MmRange r;
        return r;
    }
    bool on() const { return on_; }
    /// A slot for one shape; -1 when the probe is off or full.
    int slot(mtl::Context& cx, const std::string& name) {
        if (!on_) return -1;
        if (!buf_.ptr) {
            void* p = nullptr;
            if (posix_memalign(&p, 16384, kBytes) != 0) return -1;
            std::memset(p, 0, kBytes);
            host_ = (uint32_t*) p;
            buf_ = cx.wrap(p, kBytes);
            std::atexit([] { MmRange::get().report(); });
        }
        if (names_.size() >= kSlots) return -1;
        names_.push_back(name);
        return (int) names_.size() - 1;
    }
    const mtl::Buffer& buffer() const { return buf_; }
    void report() const {
        if (!host_) return;
        for (size_t i = 0; i < names_.size(); ++i) {
            float w, x;
            std::memcpy(&w, &host_[2 * i], 4);
            std::memcpy(&x, &host_[2 * i + 1], 4);
            if (w == 0.0f && x == 0.0f) continue;   // never ran (decode-only shape)
            std::fprintf(stderr, "hy4_flash mm range  %-34s max|w| %.6g  max|x| %.6g%s\n", names_[i].c_str(), w, x,
                         (w > 65504.0f || x > 65504.0f) ? "  EXCEEDS FP16" : "");
        }
    }

private:
    MmRange() {
        const char* e = std::getenv("HY4_FLASH_MM_RANGE");
        on_ = e != nullptr && e[0] == '1';
    }
    static constexpr size_t kSlots = 2048, kBytes = 16384;   // 2 uints a slot
    bool on_ = false;
    mtl::Buffer buf_;
    uint32_t* host_ = nullptr;
    std::vector<std::string> names_;
};

/// The strides between the heads of a per-head weight read in ONE dispatch (gemv.metal function constants 10-12):
/// head h's matrix starts `w` bytes after head h - 1's, its x slice `x` floats after, its y slice `y` floats after.
struct GemvHeads {
    uint32_t w = 0, x = 0, y = 0;
    /// Is this a per-head shape at all?  One predicate, because it decides both which tile is chosen and whether
    /// the head function constants are bound, and two copies of it could drift apart.
    bool any() const { return w != 0 || x != 0 || y != 0; }
};

/// Minimum token count for v2 quantized matrix verify (A2.5): > 8 for prefill chunks;
/// HY4_FLASH_V2_QMM_MIN_T=5 enables tall-matrix MPP/qmm verify at T = 5..8 (A/B gated on M5 silicon).
inline uint32_t v2_qmm_min_tok() {
    static const uint32_t v = [] {
        if (const char* e = std::getenv("HY4_FLASH_V2_QMM_MIN_T"); e != nullptr && *e != '\0')
            return (uint32_t) std::max(1, std::atoi(e));
        return (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok + 1u;
    }();
    return v;
}

/// Shared v2 dense scratch & runtime profile passed from Forward into DenseGemvF32.
struct V2DenseScratch {
    const mtl::Buffer* xh = nullptr;    // FP16 activation scratch [max_tok * max_in]
    const mtl::Buffer* wh = nullptr;    // FP16 dequantized weight scratch for 2-pass M5 MPP gemm_f16
    const mtl::Pipeline* p_act = nullptr;
    v2::V2DispatchStats* stats = nullptr;
    bool use_mpp = false;               // true on Apple M5 Metal 4 MPP, false on M1-M4 pure Metal 3
    bool enable_v2_prefill = false;     // M5 MPP gemm_f16/qmm_mpp or M1-M4 double-buffered qmm_f16
    bool enable_gemv16 = false;         // FP16 decode hy4_v2_gemv16
    bool decode_once = false;           // Apple7/8 M1/M2 FC 70 HY4_V2_DECODE_ONCE
};

struct V2DqArgs {
    uint32_t n_in, n_out, row_bytes, out_stride;
};
struct V2GemmArgs {
    int32_t M, N, K, ldc;
};
struct V2QmmArgs {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};
struct V2Gemv16Args {
    uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride;
};

/// One weight shape's GEMV.  gemv.metal holds acc[NR][8], so a dispatch covers at most 8 tokens: a window of T rows
/// runs as ceil(T / 8) dispatches of the SAME frozen tile, which is arithmetically what decode does for each of
/// those positions.  Q8_0 / F32 / BF16 read units.metal's RAW x plane, so there is no xprep pass and no activation
/// quantization anywhere on this path.
///
/// With `heads`, the shape is ONE head of a per-head weight (wk_b / wv_b) and `append_heads` covers H heads
/// in one dispatch, grid = {row groups, H}.  The tile is gemv_head_tile(type, n_in, n_out) of one head, and thread
/// group (x, h) runs exactly what thread group x of a per-head dispatch bound at head h's offsets ran (gemv.metal's
/// note on function constants 10-12): the same unit sequence per lane, the same lane_sum tree and K-split merge.
/// So it is bitwise the per-head dispatches; the change is that 32 or 64 dispatches of 16-32 thread groups each -
/// too few to fill the GPU - become one.
///
/// What the bitwise argument rests on is the per-ROW correspondence - each row's unit sequence, its reduction tree
/// and its lack of a K merge - NOT a per-thread-group one: a shape whose head tile differs from gemv_tile's gets 32
/// rows a thread group instead of 16, so the rows are grouped differently.
class DenseGemvF32 {
public:
    DenseGemvF32() = default;
    DenseGemvF32(mtl::Context& cx, int lib, int gguf_type, uint32_t n_in, uint32_t n_out, uint32_t row_bytes,
                 GemvHeads heads = {}, bool allow_mm = false, const V2DenseScratch* v2 = nullptr,
                 bool allow_v2_f16 = false)
        : type_(gguf_type),
          // a per-head weight (append_heads, grid = {row groups, H}) takes gemv_head_tile, which gives the narrow
          // band NR 2 for the one geometry its guard admits.  Same tile for every T.  NOTE for anyone reading a
          // kernel timeline: this decides the PIPELINE NAME of the affected shape, so attn_k_b appears as
          // gemv_30_8_2_4_1 rather than gemv_30_8_1_4_1.
          tile_(heads.any() ? strata_hy4_flash_metal::gemv_head_tile(gguf_type, n_in, n_out)
                            : strata_hy4_flash_metal::gemv_tile(gguf_type, n_in, n_out)),
          n_in_(n_in), n_out_(n_out), row_bytes_(row_bytes), heads_(heads),
          need_xprep_(strata_hy4_flash_metal::xprep_needed(gguf_type)), v2_(v2) {
        const bool h = heads.any();
        // Raw-x formats run all heads in one dispatch via function constants 10-12; non-raw formats (Q3_K/Q4_K/Q6_K)
        // prepare x via xprep_strided and dispatch per head cleanly when h is true.
        const bool fused_heads = h && !need_xprep_;
        for (int t = 0; t < strata_hy4_flash_metal::kHy4FlashGemvMaxTok; ++t) {
            mtl::Constants c;
            c.i(0, t + 1);
            if (fused_heads) c.u(10, heads.w).u(11, heads.x).u(12, heads.y);
            p_[t] = cx.pipeline(lib, tile_.engine_name(gguf_type), c);
        }
        if (need_xprep_) {
            p_xprep_ = cx.pipeline(lib, "xprep_strided");
            xp_ = cx.alloc(4 * strata_hy4_flash_metal::xprep_floats(
                                   n_in, (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok));
        }
        // prefill's MMA (hy4_flash_mm.metal): all 17 decoded formats via Hy4Deq16<F>, K in steps of 32, and x rows /
        // head slices that start on a float4 (reads raw x directly for all formats, zero xprep needed).
        mm_ok_ = allow_mm && strata_hy4_flash_metal::dense_mm_supports(gguf_type) && n_in % 32 == 0 &&
                 heads.x % 4 == 0;
        if (mm_ok_ && prefill_mm_enabled()) {   // =0 does not even compile them
            mtl::Constants c;
            if (h) c.u(10, heads.w).u(11, heads.x).u(12, heads.y);
            MmRange& rg = MmRange::get();
            mm_slot_ = rg.slot(cx, "type " + std::to_string(gguf_type) + " " + std::to_string(n_in) + "x" +
                                       std::to_string(n_out) + (h ? " (per head)" : ""));
            if (mm_slot_ >= 0) c.b(13, true).u(14, (uint32_t) mm_slot_);
            pm_ = cx.pipeline(lib, (prefill_mm_half() ? "hy4_flash_mmh_" : "hy4_flash_mm_") + std::to_string(gguf_type), c);
        } else {
            mm_ok_ = false;
        }
        // v2 Prefill / Tall-Verify Dense (M5 Metal 4 MPP gemm_f16 / qmm_mpp; M1-M4 pure Metal 3 double-buffered qmm_f16)
        if (v2_ != nullptr && v2_->enable_v2_prefill && allow_v2_f16 && (mm_ok_ || (n_in % 32 == 0 && heads.x % 4 == 0)) &&
            strata_hy4_flash_metal::dense_mm_supports(gguf_type)) {
            mtl::Constants hc;
            if (h) hc.u(10, heads.w).u(11, heads.x).u(12, heads.y);
            if (v2_->use_mpp) {
                v2_pf_ok_ = true;
                if (!h) {
                    p_v2_dq_ = cx.pipeline(lib, "hy4_v2_dq_f16_" + std::to_string(gguf_type));
                    v2_gemm_tm_ = 64;
                    v2_gemm_tn_ = (n_out >= 1024) ? 128 : 64;
                    p_v2_gemm_ = cx.pipeline(lib, v2_gemm_tn_ == 128 ? "hy4_v2_gemm_f16_64_128_4"
                                                                     : "hy4_v2_gemm_f16_64_64_4");
                    v2_has_2pass_ = true;
                }
                v2_qmm_ms_ = 4;
                v2_qmm_tn_ = (!h && n_out >= 1024) ? 128 : 64;
                p_v2_qmm_ = cx.pipeline(lib, "hy4_v2_qmm_mpp_" + std::to_string(gguf_type) + "_" +
                                                 std::to_string(v2_qmm_ms_) + "_" + std::to_string(v2_qmm_tn_),
                                        hc);
            } else {
                v2_pf_ok_ = true;
                v2_qmm_ms_ = 4;
                v2_qmm_tn_ = 64;
                if (!h && gguf_type == 8) {
                    p_v2_qmm_ = cx.pipeline(lib, "hy4_v2_qmm_f16_q8_k32");
                } else {
                    p_v2_qmm_ = cx.pipeline(lib, "hy4_v2_qmm_f16_" + std::to_string(gguf_type) + "_64_64_4", hc);
                }
            }
        }
        // v2 FP16 Decode GEMV (hy4_v2_gemv16: M1-M5, exact T-invariance across NTOK=1..8)
        if (v2_ != nullptr && v2_->enable_gemv16 && allow_v2_f16 && n_in % 32 == 0 &&
            strata_hy4_flash_metal::dense_mm_supports(gguf_type)) {
            if (n_in >= 6144) {
                gv16_tile_ = {32, n_out >= 1024 ? 2 : 1, 8, 2};
            } else if (n_in <= 640) {
                const int nr = (h && n_out >= 512 && n_in <= 192) ? 2 : 1;
                gv16_tile_ = {8, nr, 4, 1};
            } else {
                gv16_tile_ = {16, n_out >= 6144 ? 2 : 1, 4, 1};
            }
            const std::string fn = "hy4_v2_gemv16_" + std::to_string(gguf_type) + "_" +
                                   std::to_string(gv16_tile_.lpr) + "_" + std::to_string(gv16_tile_.nr) + "_" +
                                   std::to_string(gv16_tile_.sg) + "_" + std::to_string(gv16_tile_.ks);
            for (int t = 0; t < strata_hy4_flash_metal::kHy4FlashGemvMaxTok; ++t) {
                mtl::Constants c;
                c.i(0, t + 1);
                c.b(70, v2_->decode_once);
                if (h) c.u(10, heads.w).u(11, heads.x).u(12, heads.y);
                p_gv16_[t] = cx.pipeline(lib, fn, c);
            }
            v2_gv16_ok_ = true;
        }
    }

    const strata_hy4_flash_metal::GemvTile& tile() const { return tile_; }
    std::string tile_name() const { return tile_.engine_name(type_); }
    uint32_t n_in() const { return n_in_; }
    uint32_t n_out() const { return n_out_; }
    bool has_v2_prefill() const { return v2_pf_ok_; }
    bool has_v2_gemv16() const { return v2_gv16_ok_; }

    /// Appends using a caller-supplied pre-converted FP16 activation buffer `xh` (avoids redundant act_f16
    /// conversions and lets sibling projections reading `xh` overlap concurrently!).
    void append_f16x(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& W, size_t w_off, const mtl::Buffer& xh,
                     uint32_t x_stride, const mtl::Buffer& y, uint32_t y_stride, uint32_t t0, uint32_t n_tok,
                     uint32_t n_heads = 1, size_t x_base = 0, size_t y_base = 0) const {
        const size_t xho = 2 * ((size_t) t0 * x_stride + x_base);
        const size_t yo = 4 * ((size_t) t0 * y_stride + y_base);
        const bool use_v2_matrix =
            v2_pf_ok_ && (n_tok > (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok ||
                          (n_tok >= v2_qmm_min_tok() && !heads_.any() && n_heads == 1 && n_out_ >= 4096u));
        if (use_v2_matrix) {
            if (v2_->use_mpp) {
                if (n_tok > (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok && v2_has_2pass_ && !heads_.any() &&
                    n_heads == 1 && x_stride == n_in_ && v2_->wh != nullptr && v2_->wh->handle != nullptr &&
                    (size_t) n_out_ * (size_t) n_in_ * 2ull <= v2_->wh->bytes) {
                    mtl::Dispatch dq;
                    dq.p = &p_v2_dq_;
                    V2DqArgs da{n_in_, n_out_, row_bytes_, n_in_};
                    dq.args = {mtl::Arg::B(W, w_off), mtl::Arg::B(*v2_->wh), mtl::Arg::V(da)};
                    dq.grid[0] = (((n_in_ / 32u) * 4u) + 63u) / 64u;
                    dq.grid[1] = n_out_;
                    dq.tg[0] = 64;
                    mtl::require_fit(dq, "hy4_v2_dq_f16");
                    ds.push_back(dq);

                    mtl::Dispatch gm;
                    gm.p = &p_v2_gemm_;
                    V2GemmArgs ga{(int32_t) n_tok, (int32_t) n_out_, (int32_t) n_in_, (int32_t) y_stride};
                    gm.args = {mtl::Arg::B(xh, xho), mtl::Arg::B(*v2_->wh), mtl::Arg::B(y, yo), mtl::Arg::V(ga)};
                    gm.grid[0] = (n_out_ + (uint32_t) v2_gemm_tn_ - 1u) / (uint32_t) v2_gemm_tn_;
                    gm.grid[1] = (n_tok + (uint32_t) v2_gemm_tm_ - 1u) / (uint32_t) v2_gemm_tm_;
                    gm.grid[2] = 1;
                    gm.tg[0] = 128;
                    mtl::require_fit(gm, "hy4_v2_gemm_f16");
                    ds.push_back(gm);
                } else {
                    mtl::Dispatch qm;
                    qm.p = &p_v2_qmm_;
                    V2QmmArgs qa{n_in_, n_out_, n_tok, row_bytes_, x_stride, y_stride};
                    qm.args = {mtl::Arg::B(xh, xho), mtl::Arg::B(W, w_off), mtl::Arg::B(y, yo), mtl::Arg::V(qa)};
                    qm.grid[0] = (n_out_ + (uint32_t) v2_qmm_tn_ - 1u) / (uint32_t) v2_qmm_tn_;
                    qm.grid[1] = (n_tok + (uint32_t) (v2_qmm_ms_ * 16) - 1u) / (uint32_t) (v2_qmm_ms_ * 16);
                    qm.grid[2] = n_heads;
                    qm.tg[0] = (uint32_t) v2_qmm_ms_ * 32u;
                    mtl::require_fit(qm, "hy4_v2_qmm_mpp");
                    ds.push_back(qm);
                }
                if (v2_->stats) v2_->stats->mpp_dense_hits.fetch_add(1, std::memory_order_relaxed);
                DenseMmCounters::total().fetch_add(1, std::memory_order_relaxed);
                return;
            }
            mtl::Dispatch qm;
            qm.p = &p_v2_qmm_;
            V2QmmArgs qa{n_in_, n_out_, n_tok, row_bytes_, x_stride, y_stride};
            qm.args = {mtl::Arg::B(xh, xho), mtl::Arg::B(W, w_off), mtl::Arg::B(y, yo), mtl::Arg::V(qa)};
            qm.grid[0] = (n_out_ + 63u) / 64u;
            qm.grid[1] = (n_tok + 63u) / 64u;
            qm.grid[2] = n_heads;
            qm.tg[0] = 128;
            mtl::require_fit(qm, "hy4_v2_qmm_f16");
            ds.push_back(qm);
            if (v2_->stats) v2_->stats->m3_qmm_hits.fetch_add(1, std::memory_order_relaxed);
            DenseMmCounters::total().fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (n_tok <= (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok && v2_gv16_ok_) {
            mtl::Dispatch d;
            d.p = &p_gv16_[n_tok - 1];
            V2Gemv16Args ga{n_in_, n_out_, n_tok, row_bytes_, x_stride, y_stride};
            d.args = {mtl::Arg::B(W, w_off), mtl::Arg::B(xh, xho), mtl::Arg::B(y, yo), mtl::Arg::V(ga)};
            d.grid[0] = (n_out_ + (uint32_t) gv16_tile_.rows_per_tg() - 1u) / (uint32_t) gv16_tile_.rows_per_tg();
            d.grid[1] = n_heads;
            d.tg[0] = (uint32_t) gv16_tile_.sg * 32u;
            mtl::require_fit(d, "hy4_v2_gemv16");
            ds.push_back(d);
            if (v2_->stats) v2_->stats->gemv16_hits.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        std::fprintf(stderr, "hy4_flash dense append_f16x called without v2 support\n");
        std::abort();
    }

    /// Appends the dispatches that write y[t0 .. t0 + n_tok) from x[t0 .. t0 + n_tok).  `x_base` / `y_base` are
    /// extra element offsets into the row (a slice of a packed row).  For a shape built with `heads`, this is head
    /// 0 alone (grid.y = 1); use append_heads for all of them.
    void append(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& W, size_t w_off, const mtl::Buffer& x,
                uint32_t x_stride, const mtl::Buffer& y, uint32_t y_stride, uint32_t t0, uint32_t n_tok,
                size_t x_base = 0, size_t y_base = 0) const {
        append_heads(ds, W, w_off, x, x_stride, y, y_stride, t0, n_tok, 1, x_base, y_base);
    }

    /// `append` for `n_heads` heads of a per-head weight in one dispatch per 8 tokens: head h is the matrix at
    /// w_off + h * heads.w bytes applied to x's elements [x_base + h * heads.x, + n_in) of each token row, into
    /// y's [y_base + h * heads.y, + n_out).
    void append_heads(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& W, size_t w_off, const mtl::Buffer& x,
                      uint32_t x_stride, const mtl::Buffer& y, uint32_t y_stride, uint32_t t0, uint32_t n_tok,
                      uint32_t n_heads, size_t x_base = 0, size_t y_base = 0) const {
        if (n_heads > 1 && heads_.w == 0 && heads_.x == 0 && heads_.y == 0) {
            std::fprintf(stderr, "hy4_flash dense gemv: %u heads asked of a shape built without head strides\n", n_heads);
            std::abort();
        }
        const bool can_conv_x = v2_ != nullptr && v2_->xh != nullptr && v2_->xh->handle != nullptr &&
                                v2_->p_act != nullptr && x_base == 0 &&
                                (size_t) n_tok * (size_t) x_stride * 2ull <= v2_->xh->bytes;
        const bool use_v2_matrix_h =
            v2_pf_ok_ && (n_tok > (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok ||
                          (n_tok >= v2_qmm_min_tok() && !heads_.any() && n_heads == 1 && n_out_ >= 4096u));
        if (use_v2_matrix_h && can_conv_x) {
            const uint32_t nx = n_tok * x_stride;
            const size_t xo = 4 * ((size_t) t0 * x_stride + x_base);
            mtl::Dispatch ac;
            ac.p = v2_->p_act;
            ac.args = {mtl::Arg::B(x, xo), mtl::Arg::B(*v2_->xh), mtl::Arg::V(nx)};
            ac.grid[0] = (((nx >> 2) + (nx & 3u)) + 255u) / 256u;
            ac.tg[0] = 256;
            mtl::require_fit(ac, "hy4_v2_act_f16");
            ds.push_back(ac);
            append_f16x(ds, W, w_off, *v2_->xh, x_stride, y, y_stride, 0, n_tok, n_heads, 0,
                        (size_t) t0 * y_stride + y_base);
            return;
        }
        if (n_tok <= (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok && v2_gv16_ok_ && can_conv_x) {
            const uint32_t nx = n_tok * x_stride;
            const size_t xo = 4 * ((size_t) t0 * x_stride + x_base);
            mtl::Dispatch ac;
            ac.p = v2_->p_act;
            ac.args = {mtl::Arg::B(x, xo), mtl::Arg::B(*v2_->xh), mtl::Arg::V(nx)};
            ac.grid[0] = (((nx >> 2) + (nx & 3u)) + 255u) / 256u;
            ac.tg[0] = 256;
            mtl::require_fit(ac, "hy4_v2_act_f16 (decode)");
            ds.push_back(ac);
            append_f16x(ds, W, w_off, *v2_->xh, x_stride, y, y_stride, 0, n_tok, n_heads, 0,
                        (size_t) t0 * y_stride + y_base);
            return;
        }
        if (n_tok > (uint32_t) strata_hy4_flash_metal::kHy4FlashGemvMaxTok && mm_ok_ && prefill_mm_enabled()) {
            // a prefill chunk: ONE fp32 MMA dispatch for all n_tok rows (decode and MTP verify never get here -
            // their windows are at most kHy4FlashGemvMaxTok rows; MTP's own 1024-row cache rows do not either, because
            // Mtp's shapes are built without allow_mm)
            if ((x_base % 4) != 0 || (x_stride % 4) != 0) {
                std::fprintf(stderr, "hy4_flash dense mm: x is not float4-aligned (base %zu, stride %u)\n", x_base,
                             x_stride);
                std::abort();
            }
            mtl::Dispatch d;
            d.p = &pm_;
            MmArgs a{n_in_, n_out_, n_tok, row_bytes_, x_stride, y_stride};
            const size_t xo = 4 * ((size_t) t0 * x_stride + x_base), yo = 4 * ((size_t) t0 * y_stride + y_base);
            d.args = {mtl::Arg::B(W, w_off), mtl::Arg::B(x, xo), mtl::Arg::B(y, yo), mtl::Arg::V(a)};
            if (mm_slot_ >= 0) d.args.push_back(mtl::Arg::B(MmRange::get().buffer()));
            d.grid[0] = (n_out_ + 63) / 64;
            d.grid[1] = (n_tok + 31) / 32;
            d.grid[2] = n_heads;
            d.tg[0] = 128;
            mtl::require_fit(d, "hy4_flash dense mm");
            ds.push_back(d);
            DenseMmCounters::total().fetch_add(1, std::memory_order_relaxed);
            if (prefill_mm_half()) DenseMmCounters::half().fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const strata_hy4_flash_metal::GemvTile run = tile_.engine_tile(type_);
        const size_t at = ds.size();
        for (uint32_t done = 0; done < n_tok; done += strata_hy4_flash_metal::kHy4FlashGemvMaxTok) {
            const uint32_t nt = std::min<uint32_t>(strata_hy4_flash_metal::kHy4FlashGemvMaxTok, n_tok - done);
            const uint32_t t = t0 + done;
            if (need_xprep_) {
                const uint32_t plane = nt * n_in_;
                const size_t xp_off = 4 * (size_t) strata_hy4_flash_metal::xprep_kind(type_) * plane;
                const size_t s16_off = 4 * 4 * (size_t) plane;
                for (uint32_t hd = 0; hd < n_heads; ++hd) {
                    const size_t wo = w_off + (size_t) hd * heads_.w;
                    const size_t xo = 4 * ((size_t) t * x_stride + x_base + (size_t) hd * heads_.x);
                    const size_t yo = 4 * ((size_t) t * y_stride + y_base + (size_t) hd * heads_.y);
                    {
                        mtl::Dispatch px;
                        px.p = &p_xprep_;
                        px.args = {mtl::Arg::B(x, xo), mtl::Arg::B(xp_), mtl::Arg::V(n_in_), mtl::Arg::V(nt),
                                   mtl::Arg::V(x_stride)};
                        px.tg[0] = 256;
                        px.grid[0] = (uint32_t) (((size_t) nt * (n_in_ / 16) + 255) / 256);
                        mtl::require_fit(px, "hy4_flash dense xprep");
                        ds.push_back(px);
                    }
                    {
                        mtl::Dispatch d;
                        d.p = &p_[nt - 1];
                        GemvArgs a{n_in_, n_out_, nt, row_bytes_, n_in_, y_stride};
                        d.args = {mtl::Arg::B(W, wo), mtl::Arg::B(xp_, xp_off), mtl::Arg::B(xp_, s16_off),
                                  mtl::Arg::B(y, yo), mtl::Arg::V(a)};
                        d.grid[0] = (n_out_ + run.rows_per_tg() - 1) / run.rows_per_tg();
                        d.grid[1] = 1;
                        d.tg[0] = run.sg * 32;
                        mtl::require_fit(d, "hy4_flash dense gemv (xprep)");
                        ds.push_back(d);
                    }
                }
            } else {
                mtl::Dispatch d;
                d.p = &p_[nt - 1];
                GemvArgs a{n_in_, n_out_, nt, row_bytes_, x_stride, y_stride};
                const size_t xo = 4 * ((size_t) t * x_stride + x_base), yo = 4 * ((size_t) t * y_stride + y_base);
                // buffer 2 is the S16 plane: the RAW formats never read it (units.metal X<F>::load leaves xsum at 0),
                // so x is bound again rather than allocating a plane that would only be zeroed.
                d.args = {mtl::Arg::B(W, w_off), mtl::Arg::B(x, xo), mtl::Arg::B(x, xo), mtl::Arg::B(y, yo),
                          mtl::Arg::V(a)};
                // (the engine's thread group shape, GemvTile::engine_tile; tile_ is the logical tile the bits follow)
                d.grid[0] = (n_out_ + run.rows_per_tg() - 1) / run.rows_per_tg();
                d.grid[1] = n_heads;
                d.tg[0] = run.sg * 32;
                mtl::require_fit(d, "hy4_flash dense gemv");
                ds.push_back(d);
            }
        }
        // Raw-x splits write disjoint token rows of y and read disjoint rows of x, so they may overlap;
        // xprep splits reuse xp_ so they keep their barriers.
        if (!need_xprep_) relax_after(ds, at, kOverlapGemvSplit);
    }

private:
    int type_ = 0;
    strata_hy4_flash_metal::GemvTile tile_{1, 1, 2, 1};
    uint32_t n_in_ = 0, n_out_ = 0, row_bytes_ = 0;
    GemvHeads heads_;
    bool need_xprep_ = false;
    mtl::Pipeline p_[strata_hy4_flash_metal::kHy4FlashGemvMaxTok];
    mtl::Pipeline p_xprep_;
    mtl::Buffer xp_;
    bool mm_ok_ = false;
    int mm_slot_ = -1;
    mtl::Pipeline pm_;
    const V2DenseScratch* v2_ = nullptr;
    bool v2_pf_ok_ = false;
    bool v2_has_2pass_ = false;
    bool v2_gv16_ok_ = false;
    int v2_gemm_tm_ = 64, v2_gemm_tn_ = 128;
    int v2_qmm_ms_ = 4, v2_qmm_tn_ = 64;
    mtl::Pipeline p_v2_dq_, p_v2_gemm_, p_v2_qmm_;
    strata_hy4_flash_metal::GemvTile gv16_tile_{16, 1, 4, 1};
    mtl::Pipeline p_gv16_[strata_hy4_flash_metal::kHy4FlashGemvMaxTok];
};

// ---- the routed experts -------------------------------------------------------------------------------------------
// mirrors Hy4FlashMoeArgs in engine/metal/src/hy4flash_gguf/msl/hy4_flash_moe.metal
struct MoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_latent, n_ff, n_tok, topk, n_group;
    uint32_t off_gexp, off_gstart, off_etok, off_ew, off_tokent;
    float limit;
};

/// The int buffer the three MoE kernels read, laid out back to back:
///   gexp [n_group] / gstart [n_group + 1] / etok [n_entry] / ew [n_entry] / tokent [n_tok * topk]
///
/// `ids` / `w` are the router's outputs for the window's tokens, [n_tok][topk].  This is the simple layout, built
/// once per window from a known routing - what the kernel parity tests use.  The engine needs a layout whose
/// section offsets are known BEFORE the routing is (its dispatches are encoded before the GPU has run the router),
/// which is `MoeSlots` below.
struct MoePlan {
    std::vector<int32_t> buf;
    uint32_t n_group = 0, n_entry = 0;
    uint32_t off_gexp = 0, off_gstart = 0, off_etok = 0, off_ew = 0, off_tokent = 0;

    void build(const int32_t* ids, const float* w, uint32_t n_tok, uint32_t topk) {
        std::map<int32_t, std::vector<uint32_t>> by_expert;   // expert id -> selection indices, both ascending
        for (uint32_t i = 0; i < n_tok * topk; ++i) by_expert[ids[i]].push_back(i);
        n_group = (uint32_t) by_expert.size();
        n_entry = n_tok * topk;
        off_gexp = 0;
        off_gstart = n_group;
        off_etok = off_gstart + n_group + 1;
        off_ew = off_etok + n_entry;
        off_tokent = off_ew + n_entry;
        buf.assign(off_tokent + n_tok * topk, 0);
        uint32_t g = 0, c = 0;
        for (const auto& kv : by_expert) {
            buf[off_gexp + g] = kv.first;
            buf[off_gstart + g] = (int32_t) c;
            for (uint32_t sel : kv.second) {
                buf[off_etok + c] = (int32_t) (sel / topk);
                std::memcpy(&buf[off_ew + c], &w[sel], 4);
                buf[off_tokent + sel] = (int32_t) c;
                ++c;
            }
            ++g;
        }
        buf[off_gstart + n_group] = (int32_t) c;
    }
};

/// The engine's plan: the SAME sections, but every offset and every group count is a function of the window size
/// alone, so the dispatches can be encoded before the router has run (the host's turn happens inside an
/// already-committed command buffer).
///
/// Each arena chunk gets a fixed section of `g_max` group slots - the most groups one dispatch can have - and the
/// ones a window does not use are left EMPTY (gstart[g] == gstart[g + 1]), which the kernels' entry loop skips.
/// The streaming arena is up to four MTLBuffers (stream.h) and a kernel takes one `W`, so a chunk's section is
/// what one dispatch covers.
///
/// TWO THINGS A PREFILL CHUNK NEEDS, both of them here rather than in a second plan type:
///
///   * `n_experts` CAPS g_max.  A window's groups cannot outnumber either its selections (n_tok * topk) or the
///     layer's experts, and for 1024 positions the second bound is 32 times smaller - 512 against 16384.  Without
///     the cap every MoE dispatch would launch 16384 group threadgroups per arena chunk to do 512 groups' work.
///     For a decode window of 8 the cap never binds (128 < 512), so the layout is unchanged.
///   * SUB-BATCHES.  `sub` positions of the chunk are one plan, and a chunk of 1024 holds ceil(1024 / sub) of them
///     back to back in the same buffer.  The entry-indexed scratch (h, its prepared plane and ye) is then
///     `sub * topk` rows instead of `n_tok * topk`: 1536-wide rows at 1024 x 16 entries are 635 MB, at 256 x 16
///     they are 152 MB.  The price is that the experts are re-read from the ARENA once per sub-batch - never from
///     the SSD, which `ExpertStream::at_layer` does once per chunk - so this trades GPU bandwidth for footprint
///     and changes no number: an entry's arithmetic does not know which sub-batch it is in (hy4_flash_moe.metal's
///     T-invariance note), and the combine still adds a token's top-k in slot order.
///
/// Sub-batch s owns tokens [s * sub, min(T, (s + 1) * sub)) and numbers its tokens and entries from 0, so the
/// caller offsets x / y by `s * sub` rows and the kernels need no further change.
struct MoeSlots {
    uint32_t n_chunk = 1, g_max = 0, n_entry = 0;      ///< n_entry is per sub-batch
    uint32_t sub = 1, cap_tok = 0, topk = 0;           ///< positions per sub-batch, and what layout() was given
    uint32_t plan_stride = 0;                          ///< ints between sub-batch plans
    uint32_t off_gexp = 0, off_gstart = 0, off_etok = 0, off_ew = 0, off_tokent = 0;
    std::vector<int32_t> buf;

    /// `n_experts` = the layer's routed expert count (0: no cap).  `positions_per_sub` = 0 or >= n_tok: one plan.
    void layout(uint32_t n_tok, uint32_t topk_, uint32_t chunks, uint32_t n_experts = 0,
                uint32_t positions_per_sub = 0) {
        n_chunk = chunks > 0 ? chunks : 1;
        cap_tok = n_tok;
        topk = topk_;
        sub = positions_per_sub > 0 && positions_per_sub < n_tok ? positions_per_sub : n_tok;
        g_max = sub * topk_;
        if (n_experts > 0 && n_experts < g_max) g_max = n_experts;
        n_entry = sub * topk_;
        off_gexp = 0;
        off_gstart = off_gexp + n_chunk * g_max;
        off_etok = off_gstart + n_chunk * (g_max + 1);
        off_ew = off_etok + n_entry;
        off_tokent = off_ew + n_entry;
        plan_stride = off_tokent + n_entry;
        buf.assign((size_t) plan_stride * subs_for(n_tok), 0);
    }

    /// The sub-batches a run of T positions takes, and the positions of sub-batch s.  Pure functions of T, so the
    /// encoder (which runs before the router) and `fill` (which runs after it) cannot disagree.
    uint32_t subs_for(uint32_t T) const { return sub == 0 ? 1 : (T + sub - 1) / sub; }
    uint32_t sub_first(uint32_t s) const { return s * sub; }
    uint32_t sub_tokens(uint32_t T, uint32_t s) const { return std::min(sub, T - s * sub); }

    /// `where(e)` gives the value the kernel multiplies by gu_stride / d_stride (an expert's index in a contiguous
    /// blob, or its slot's 16 KiB page in the arena) and the chunk it lives in.  Returns "" or the problem.
    struct Place {
        int32_t ex = 0;
        int chunk = 0;
    };
    /// `late(e)` (optional): expert e's bytes are not in the arena yet.  Each chunk's groups are
    /// then ordered resident-first, and `n_res[s * n_chunk + ch]` says how many of sub-batch s / chunk ch's groups are
    /// resident - split_plans() cuts the plan there.  Without it the order is (chunk, expert) as it always was.
    /// The order of the groups decides only which h / ye rows an entry uses, never a value: every group is one
    /// expert's entries, computed alone, and the combine adds them back in SLOT order through tokent.
    std::vector<uint32_t> n_res;
    // Persistent O(E + N) flat scratch buffers for fill(): eliminates 2.69M RB-tree ops/4K prefill chunk.
    std::vector<uint8_t> seen_scratch_;
    std::vector<Place> place_scratch_;
    std::vector<uint8_t> late_scratch_;
    std::vector<int32_t> head_scratch_, tail_scratch_, next_sel_scratch_, order_scratch_;
    std::vector<uint32_t> bucket_cnt_, bucket_off_, g_scratch_, cend_scratch_;

    std::string fill(const int32_t* ids, const float* w, uint32_t n_tok, uint32_t topk_,
                     const std::function<Place(int32_t)>& where,
                     const std::function<bool(int32_t)>& late = {}) {
        if (n_tok > cap_tok || topk_ != topk)
            return "the plan was laid out for " + std::to_string(cap_tok) + " x " + std::to_string(topk) +
                   " but was filled with " + std::to_string(n_tok) + " x " + std::to_string(topk_);
        std::fill(buf.begin(), buf.end(), 0);
        const uint32_t n_subs = subs_for(n_tok);
        n_res.assign((size_t) n_subs * n_chunk, 0);
        const uint64_t total_sels = (uint64_t) n_tok * (uint64_t) topk_;
        if (total_sels == 0) return {};

        int32_t min_e = ids[0], max_e = ids[0];
        for (uint64_t i = 1; i < total_sels; ++i) {
            const int32_t e = ids[i];
            if (e < min_e) min_e = e;
            if (e > max_e) max_e = e;
        }
        if (min_e >= 0 && max_e < 65536) {
            const uint32_t E = (uint32_t) max_e + 1u;
            if (seen_scratch_.size() < E) {
                seen_scratch_.resize(E);
                place_scratch_.resize(E);
                late_scratch_.resize(E);
                head_scratch_.resize(E);
                tail_scratch_.resize(E);
                order_scratch_.resize(E);
            }
            if (next_sel_scratch_.size() < n_entry) next_sel_scratch_.resize(n_entry);
            if (bucket_cnt_.size() < (size_t) n_chunk * 2) {
                bucket_cnt_.resize((size_t) n_chunk * 2);
                bucket_off_.resize((size_t) n_chunk * 2);
            }
            if (g_scratch_.size() < n_chunk) {
                g_scratch_.resize(n_chunk);
                cend_scratch_.resize(n_chunk);
            }
            std::memset(seen_scratch_.data(), 0, E);

            for (uint32_t s = 0; s < n_subs; ++s) {
                const uint32_t t0 = sub_first(s), nt = sub_tokens(n_tok, s);
                const uint32_t N = nt * topk_;
                int32_t* b = buf.data() + (size_t) s * plan_stride;
                std::memset(head_scratch_.data(), 0xFF, (size_t) E * sizeof(int32_t));
                std::fill_n(bucket_cnt_.begin(), (size_t) n_chunk * 2, 0u);
                uint32_t e_lo = E, e_hi = 0;
                for (uint32_t i = 0; i < N; ++i) {
                    const uint32_t e = (uint32_t) ids[(size_t) t0 * topk_ + i];
                    if (!seen_scratch_[e]) {
                        const Place pl = where((int32_t) e);
                        if (pl.chunk < 0 || (uint32_t) pl.chunk >= n_chunk)
                            return "expert " + std::to_string(e) + " is in arena chunk " +
                                   std::to_string(pl.chunk) + ", outside the " + std::to_string(n_chunk) +
                                   " the plan was laid out for";
                        place_scratch_[e] = pl;
                        late_scratch_[e] = late ? (late((int32_t) e) ? 1u : 0u) : 0u;
                        seen_scratch_[e] = 1;
                    }
                    if (head_scratch_[e] < 0) {
                        head_scratch_[e] = (int32_t) i;
                        tail_scratch_[e] = (int32_t) i;
                        next_sel_scratch_[i] = -1;
                        ++bucket_cnt_[(size_t) place_scratch_[e].chunk * 2 + late_scratch_[e]];
                        if (e < e_lo) e_lo = e;
                        if (e > e_hi) e_hi = e;
                    } else {
                        next_sel_scratch_[(size_t) tail_scratch_[e]] = (int32_t) i;
                        tail_scratch_[e] = (int32_t) i;
                        next_sel_scratch_[i] = -1;
                    }
                }
                uint32_t tot_groups = 0;
                for (uint32_t bi = 0; bi < n_chunk * 2; ++bi) {
                    bucket_off_[bi] = tot_groups;
                    tot_groups += bucket_cnt_[bi];
                }
                if (tot_groups > 0) {
                    for (uint32_t e = e_lo; e <= e_hi; ++e) {
                        if (head_scratch_[e] >= 0) {
                            const uint32_t bi = (uint32_t) place_scratch_[e].chunk * 2u + late_scratch_[e];
                            order_scratch_[bucket_off_[bi]++] = (int32_t) e;
                        }
                    }
                }
                uint32_t c = 0;
                std::fill_n(g_scratch_.begin(), (size_t) n_chunk, 0u);
                std::fill_n(cend_scratch_.begin(), (size_t) n_chunk, 0u);
                for (uint32_t gi = 0; gi < tot_groups; ++gi) {
                    const uint32_t e = (uint32_t) order_scratch_[gi];
                    const uint32_t ch = (uint32_t) place_scratch_[e].chunk;
                    if (g_scratch_[ch] >= g_max) return "more groups in one chunk than the sub-batch can have";
                    b[off_gexp + ch * g_max + g_scratch_[ch]] = place_scratch_[e].ex;
                    if (late_scratch_[e] == 0) n_res[(size_t) s * n_chunk + ch] = g_scratch_[ch] + 1;
                    b[off_gstart + ch * (g_max + 1) + g_scratch_[ch]] = (int32_t) c;
                    for (int32_t sel = head_scratch_[e]; sel >= 0; sel = next_sel_scratch_[(size_t) sel]) {
                        const uint32_t u = (uint32_t) sel;
                        b[off_etok + c] = (int32_t) (u / topk_);
                        std::memcpy(&b[off_ew + c], &w[(size_t) t0 * topk_ + u], 4);
                        b[off_tokent + u] = (int32_t) c;
                        ++c;
                    }
                    ++g_scratch_[ch];
                    cend_scratch_[ch] = c;
                }
                for (uint32_t ch = 0; ch < n_chunk; ++ch)
                    for (uint32_t k = g_scratch_[ch]; k <= g_max; ++k)
                        b[off_gstart + ch * (g_max + 1) + k] = (int32_t) cend_scratch_[ch];
            }
            return {};
        }

        // Generic fallback for out-of-range synthetic IDs (negative or >= 65536).
        std::map<int32_t, Place> place;
        std::map<int32_t, bool> is_late;
        for (uint32_t s = 0; s < n_subs; ++s) {
            const uint32_t t0 = sub_first(s), nt = sub_tokens(n_tok, s);
            int32_t* b = buf.data() + (size_t) s * plan_stride;
            std::map<std::tuple<int, int, int32_t>, std::vector<uint32_t>> by;
            for (uint32_t i = 0; i < nt * topk_; ++i) {
                const int32_t e = ids[(size_t) t0 * topk_ + i];
                auto it = place.find(e);
                if (it == place.end()) it = place.emplace(e, where(e)).first;
                if (it->second.chunk < 0 || (uint32_t) it->second.chunk >= n_chunk)
                    return "expert " + std::to_string(e) + " is in arena chunk " +
                           std::to_string(it->second.chunk) + ", outside the " + std::to_string(n_chunk) +
                           " the plan was laid out for";
                int lt = 0;
                if (late) {
                    auto jt = is_late.find(e);
                    if (jt == is_late.end()) jt = is_late.emplace(e, late(e)).first;
                    lt = jt->second ? 1 : 0;
                }
                by[{it->second.chunk, lt, e}].push_back(i);
            }
            uint32_t c = 0;
            std::vector<uint32_t> g(n_chunk, 0), cend(n_chunk, 0);
            for (const auto& kv : by) {
                const uint32_t ch = (uint32_t) std::get<0>(kv.first);
                if (g[ch] >= g_max) return "more groups in one chunk than the sub-batch can have";
                b[off_gexp + ch * g_max + g[ch]] = place[std::get<2>(kv.first)].ex;
                if (std::get<1>(kv.first) == 0) n_res[(size_t) s * n_chunk + ch] = g[ch] + 1;
                b[off_gstart + ch * (g_max + 1) + g[ch]] = (int32_t) c;
                for (uint32_t sel : kv.second) {
                    b[off_etok + c] = (int32_t) (sel / topk_);
                    std::memcpy(&b[off_ew + c], &w[(size_t) t0 * topk_ + sel], 4);
                    b[off_tokent + sel] = (int32_t) c;
                    ++c;
                }
                ++g[ch];
                cend[ch] = c;
            }
            for (uint32_t ch = 0; ch < n_chunk; ++ch)
                for (uint32_t k = g[ch]; k <= g_max; ++k)
                    b[off_gstart + ch * (g_max + 1) + k] = (int32_t) cend[ch];
        }
        return {};
    }

    /// The plan cut in two at n_res (after a fill with `late`): `a` runs every chunk's resident groups, `b` its late
    /// ones, each with the other's group slots empty (an empty range: the kernels run zero entries there).  etok,
    /// ew and tokent are the full plan's in both, so the entries keep their rows and the combine reads either.
    void split_plans(std::vector<int32_t>& a, std::vector<int32_t>& b) const {
        a = buf;
        b = buf;
        for (uint32_t s = 0; s < (uint32_t) (n_res.size() / n_chunk); ++s) {
            const size_t at = (size_t) s * plan_stride;
            for (uint32_t ch = 0; ch < n_chunk; ++ch) {
                const uint32_t nr = n_res[(size_t) s * n_chunk + ch];
                const int32_t* gx = buf.data() + at + off_gexp + ch * g_max;
                const int32_t* gs = buf.data() + at + off_gstart + ch * (g_max + 1);
                int32_t* ax = a.data() + at + off_gexp + ch * g_max;
                int32_t* as = a.data() + at + off_gstart + ch * (g_max + 1);
                int32_t* bx = b.data() + at + off_gexp + ch * g_max;
                int32_t* bs = b.data() + at + off_gstart + ch * (g_max + 1);
                for (uint32_t k = nr; k <= g_max; ++k) as[k] = gs[nr];          // a: groups [0, nr)
                for (uint32_t k = nr; k < g_max; ++k) ax[k] = 0;
                for (uint32_t k = 0; k + nr <= g_max; ++k) bs[k] = gs[k + nr];  // b: groups [nr, g_max), shifted
                for (uint32_t k = 0; k < g_max; ++k) bx[k] = k + nr < g_max ? gx[k + nr] : 0;
                for (uint32_t k = g_max - nr + 1; k <= g_max && nr > 0; ++k) bs[k] = gs[g_max];
            }
        }
    }

    /// `a` addressed at sub-batch `s`, arena chunk `ch`.  n_group is always g_max: the empty slots cost one
    /// entry-count read.  The caller has already put the sub-batch's token count in `a.n_tok`.
    MoeArgs for_chunk(const MoeArgs& a, uint32_t ch, uint32_t s = 0) const {
        const uint32_t at = s * plan_stride;
        MoeArgs r = a;
        r.n_group = g_max;
        r.off_gexp = at + off_gexp + ch * g_max;
        r.off_gstart = at + off_gstart + ch * (g_max + 1);
        r.off_etok = at + off_etok;
        r.off_ew = at + off_ew;
        r.off_tokent = at + off_tokent;
        return r;
    }
};

/// One ordinal's expert GEMVs for one window.  The dispatch order:
///
///   xprep(x)                -> the prepared activation plane the gate/up format needs (skipped for a raw format)
///   hy4_flash_moe_gu              -> h[entry][n_ff], the clamped SwiGLU
///   xprep(h)                -> the plane the down format needs
///   hy4_flash_moe_down            -> ye[entry][n_latent], already multiplied by the routing weight
///   hy4_flash_moe_combine_latent  -> y[token][n_latent], the top-k added in SLOT order
class MoeF32 {
public:
    MoeF32() = default;
    /// Heterogeneous (gate_type, up_type, d_type) constructor: uses fused hy4_flash_moe_gu when gate_type == up_type,
    /// or bit-exact split hy4_flash_moe_gate + hy4_flash_moe_up_glu when gate_type != up_type.
    MoeF32(mtl::Context& cx, int lib, int gate_type, int up_type, int d_type, uint32_t n_latent, uint32_t n_ff,
           const mtl::Constants& probe = {}, const strata_hy4_flash_metal::GemvTile* down_tile = nullptr)
        : gate_type_(gate_type), up_type_(up_type), d_type_(d_type), n_latent_(n_latent), n_ff_(n_ff),
          tile_(strata_hy4_flash_metal::moe_tile(gate_type, n_latent)),
          dn_tile_(down_tile ? *down_tile : strata_hy4_flash_metal::moe_down_tile(d_type, n_ff)) {
        p_xprep_ = cx.pipeline(lib, "xprep");
        if (gate_type == up_type) {
            p_gu_ = cx.pipeline(lib, strata_hy4_flash_metal::moe_gu_name(gate_type, n_latent), probe);
        } else {
            p_gate_ = cx.pipeline(lib, strata_hy4_flash_metal::moe_gate_name(gate_type, n_latent), probe);
            p_up_glu_ = cx.pipeline(lib, strata_hy4_flash_metal::moe_up_glu_name(up_type, n_latent), probe);
        }
        p_dn_ = cx.pipeline(lib, down_name(), probe);
        p_comb_ = cx.pipeline(lib, "hy4_flash_moe_combine_latent");
    }
    /// Homogeneous (gate_type == up_type == gu_type) constructor.
    MoeF32(mtl::Context& cx, int lib, int gu_type, int d_type, uint32_t n_latent, uint32_t n_ff,
           const mtl::Constants& probe = {}, const strata_hy4_flash_metal::GemvTile* down_tile = nullptr)
        : MoeF32(cx, lib, gu_type, gu_type, d_type, n_latent, n_ff, probe, down_tile) {}

    bool split_gu() const { return gate_type_ != up_type_; }
    std::string gu_name() const { return strata_hy4_flash_metal::moe_gu_name(gate_type_, n_latent_); }
    std::string gate_name() const { return strata_hy4_flash_metal::moe_gate_name(gate_type_, n_latent_); }
    std::string up_glu_name() const { return strata_hy4_flash_metal::moe_up_glu_name(up_type_, n_latent_); }
    std::string down_name() const { return strata_hy4_flash_metal::moe_name("down", d_type_, dn_tile_); }
    int rows_per_tg() const { return tile_.rows_per_tg(); }        ///< the gate/up's
    int down_rows_per_tg() const { return dn_tile_.rows_per_tg(); }
    bool gate_prep() const { return strata_hy4_flash_metal::xprep_needed(gate_type_); }
    bool up_prep() const { return strata_hy4_flash_metal::xprep_needed(up_type_); }
    bool gu_prep() const { return gate_prep() || up_prep(); }
    bool d_prep() const { return strata_hy4_flash_metal::xprep_needed(d_type_); }

    // Scratch sizes in floats, for a window of n_tok tokens with topk slots each.
    size_t xp_floats(uint32_t n_tok) const { return strata_hy4_flash_metal::xprep_floats(n_latent_, n_tok); }
    size_t hp_floats(uint32_t n_entry) const { return strata_hy4_flash_metal::xprep_floats(n_ff_, n_entry); }

    void append_xprep_x(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& x, size_t x_off, const mtl::Buffer& xp,
                        uint32_t n_tok) const {
        if (!gu_prep()) return;
        append_xprep(ds, x, x_off, xp, n_latent_, n_tok, "xprep (gate/up)");
    }
    void append_xprep_h(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& h, const mtl::Buffer& hp,
                        uint32_t n_entry) const {
        if (!d_prep()) return;
        append_xprep(ds, h, 0, hp, n_ff_, n_entry, "xprep (down)");
    }

    void append_gu(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                   const mtl::Buffer& x, size_t x_off, const mtl::Buffer& xp, const mtl::Buffer& h) const {
        if (a.n_group == 0) return;
        const size_t plane = (size_t) a.n_tok * n_latent_;
        const bool gp = gate_prep();
        const mtl::Buffer& gb = gp ? xp : x;
        const size_t gx = gp ? 4 * (size_t) strata_hy4_flash_metal::xprep_kind(gate_type_) * plane : x_off;
        const size_t gs = gp ? 4 * 4 * plane : x_off;   // S16 follows the four planes
        mtl::Dispatch d;
        d.p = &p_gu_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(gb, gx), mtl::Arg::B(h), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(gb, gs)};
        d.grid[0] = (n_ff_ + tile_.rows_per_tg() - 1) / tile_.rows_per_tg();
        d.grid[1] = launch_groups(a);
        d.tg[0] = tile_.sg * 32;
        mtl::require_fit(d, "hy4_flash_moe_gu");
        ds.push_back(d);
    }

    void append_gate(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                     const mtl::Buffer& x, size_t x_off, const mtl::Buffer& xp, const mtl::Buffer& h) const {
        if (a.n_group == 0) return;
        const size_t plane = (size_t) a.n_tok * n_latent_;
        const bool gp = gate_prep();
        const mtl::Buffer& gb = gp ? xp : x;
        const size_t gx = gp ? 4 * (size_t) strata_hy4_flash_metal::xprep_kind(gate_type_) * plane : x_off;
        const size_t gs = gp ? 4 * 4 * plane : x_off;
        mtl::Dispatch d;
        d.p = &p_gate_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(gb, gx), mtl::Arg::B(h), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(gb, gs)};
        d.grid[0] = (n_ff_ + tile_.rows_per_tg() - 1) / tile_.rows_per_tg();
        d.grid[1] = launch_groups(a);
        d.tg[0] = tile_.sg * 32;
        mtl::require_fit(d, "hy4_flash_moe_gate");
        ds.push_back(d);
    }

    void append_up_glu(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                       const mtl::Buffer& x, size_t x_off, const mtl::Buffer& xp, const mtl::Buffer& h) const {
        if (a.n_group == 0) return;
        const size_t plane = (size_t) a.n_tok * n_latent_;
        const bool up = up_prep();
        const mtl::Buffer& ub = up ? xp : x;
        const size_t ux = up ? 4 * (size_t) strata_hy4_flash_metal::xprep_kind(up_type_) * plane : x_off;
        const size_t us = up ? 4 * 4 * plane : x_off;
        mtl::Dispatch d;
        d.p = &p_up_glu_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(ub, ux), mtl::Arg::B(h), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(ub, us)};
        d.grid[0] = (n_ff_ + tile_.rows_per_tg() - 1) / tile_.rows_per_tg();
        d.grid[1] = launch_groups(a);
        d.tg[0] = tile_.sg * 32;
        mtl::require_fit(d, "hy4_flash_moe_up_glu");
        ds.push_back(d);
    }

    void append_down(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                     const mtl::Buffer& h, const mtl::Buffer& hp, const mtl::Buffer& ye) const {
        if (a.n_group == 0) return;
        const uint32_t ne = a.n_tok * a.topk;
        const size_t plane = (size_t) ne * n_ff_;
        const mtl::Buffer& db = d_prep() ? hp : h;
        const size_t dx = d_prep() ? 4 * (size_t) strata_hy4_flash_metal::xprep_kind(d_type_) * plane : 0;
        const size_t dsum = d_prep() ? 4 * 4 * plane : 0;
        mtl::Dispatch d;
        d.p = &p_dn_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(db, dx), mtl::Arg::B(ye), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(db, dsum)};
        d.grid[0] = (n_latent_ + dn_tile_.rows_per_tg() - 1) / dn_tile_.rows_per_tg();   // the DOWN's tile
        d.grid[1] = launch_groups(a);
        d.tg[0] = dn_tile_.sg * 32;
        mtl::require_fit(d, "hy4_flash_moe_down");
        ds.push_back(d);
    }

    void append_combine(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& ye,
                        const mtl::Buffer& plan, const mtl::Buffer& y, size_t y_off) const {
        mtl::Dispatch d;
        d.p = &p_comb_;
        d.args = {mtl::Arg::B(ye), mtl::Arg::B(y, y_off), mtl::Arg::B(plan), mtl::Arg::V(a)};
        d.tg[0] = 256;
        d.grid[0] = (n_latent_ + 255) / 256;
        d.grid[1] = a.n_tok;
        mtl::require_fit(d, "hy4_flash_moe_combine_latent");
        ds.push_back(d);
    }

    /// The whole chain for one sub-window on a single-buffer expert blob (what the kernel parity tests use).
    void append(std::vector<mtl::Dispatch>& ds, const MoeArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                const mtl::Buffer& x, size_t x_off, const mtl::Buffer& xp, const mtl::Buffer& h,
                const mtl::Buffer& hp, const mtl::Buffer& ye, const mtl::Buffer& y, size_t y_off) const {
        append_xprep_x(ds, x, x_off, xp, a.n_tok);
        if (split_gu()) {
            append_gate(ds, a, W, plan, x, x_off, xp, h);
            append_up_glu(ds, a, W, plan, x, x_off, xp, h);
        } else {
            append_gu(ds, a, W, plan, x, x_off, xp, h);
        }
        append_xprep_h(ds, h, hp, a.n_tok * a.topk);
        append_down(ds, a, W, plan, h, hp, ye);
        append_combine(ds, a, ye, plan, y, y_off);
    }

    /// Heterogeneous chain where gate and up have distinct row byte strides (`a_gate.gu_row` vs `a_up.gu_row`).
    void append_split(std::vector<mtl::Dispatch>& ds, const MoeArgs& a_gate, const MoeArgs& a_up,
                      const mtl::Buffer& W, const mtl::Buffer& plan, const mtl::Buffer& x, size_t x_off,
                      const mtl::Buffer& xp, const mtl::Buffer& h, const mtl::Buffer& hp, const mtl::Buffer& ye,
                      const mtl::Buffer& y, size_t y_off) const {
        append_xprep_x(ds, x, x_off, xp, a_gate.n_tok);
        append_gate(ds, a_gate, W, plan, x, x_off, xp, h);
        append_up_glu(ds, a_up, W, plan, x, x_off, xp, h);
        append_xprep_h(ds, h, hp, a_gate.n_tok * a_gate.topk);
        append_down(ds, a_gate, W, plan, h, hp, ye);
        append_combine(ds, a_gate, ye, plan, y, y_off);
    }

    static uint32_t n_entry_of(const MoeArgs& a) { return a.n_tok * a.topk; }

    /// THE LAUNCH BOUND.  A plan's section holds `n_group` slots, but its groups are PACKED from slot 0
    /// (MoeSlots::fill numbers a chunk's groups 0, 1, ...; MoePlan::build has exactly as many as it uses) and there
    /// cannot be more of them than the window's selections, n_tok x topk.  The decode plan is laid out for the
    /// widest window (8 x 16 = 128 slots a chunk) whatever T is, so without this bound a T = 1 window would launch
    /// 128 group rows a chunk to fill at most 16.  The slots past n_tok x topk are empty in every plan, so not
    /// launching them moves no value; the kernels also leave an empty group before their table load
    /// (hy4_flash_moe.metal).
    static uint32_t launch_groups(const MoeArgs& a) {
        const uint32_t ne = a.n_tok * a.topk;
        return HY4_FLASH_MOE_FULL_GRID() || ne == 0 ? a.n_group : std::min(a.n_group, ne);
    }
    /// HY4_FLASH_MOE_FULL_GRID=1: the unbounded grid (every slot), for an A/B.
    static bool HY4_FLASH_MOE_FULL_GRID() {
        static const bool on = [] { const char* e = std::getenv("HY4_FLASH_MOE_FULL_GRID"); return e != nullptr && std::atoi(e) != 0; }();
        return on;
    }

private:
    void append_xprep(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& src, size_t off, const mtl::Buffer& dst,
                      uint32_t n, uint32_t rows, const char* where) const {
        mtl::Dispatch d;
        d.p = &p_xprep_;
        d.args = {mtl::Arg::B(src, off), mtl::Arg::B(dst), mtl::Arg::V(n), mtl::Arg::V(rows)};
        d.tg[0] = 256;
        d.grid[0] = (uint32_t) (((size_t) rows * (n / 16) + 255) / 256);
        mtl::require_fit(d, where);
        ds.push_back(d);
    }

    int gate_type_ = 0, up_type_ = 0, d_type_ = 0;
    uint32_t n_latent_ = 0, n_ff_ = 0;
    strata_hy4_flash_metal::GemvTile tile_{8, 1, 4, 1};      ///< gate/up
    strata_hy4_flash_metal::GemvTile dn_tile_{8, 1, 4, 1};   ///< down (moe_down_tile)
    mtl::Pipeline p_xprep_, p_gu_, p_gate_, p_up_glu_, p_dn_, p_comb_;
};

/// The routed experts of a PREFILL chunk as a grouped GEMM on the simdgroup matrix units, fp32 throughout
/// (hy4_flash_moe_mm.metal).  It reads the same plan as MoeF32 (groups of one expert's entries) plus a TILE LIST - one
/// (group, first entry) per TM entries of a group - and writes the same h / ye, so MoeF32::append_combine adds the
/// top-k in slot order exactly as for decode.  Not bitwise with decode (the summation order differs); the values
/// multiplied are the same fp32 weights and activations.  IQ2_XXS gate/up, Q4_K down.
struct Hy4FlashMmArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_latent, n_ff, n_tile;
    uint32_t off_gexp, off_gstart, off_etok, off_ew;
    float limit;
};

/// TM entries x TN outputs a threadgroup, split over SGM x SGN simdgroups; half: f16 operands, f32 sums.
/// mpp: Metal 4 matmul2d (hy4_flash_mm2_*, SGM * SGN simdgroups as its execution scope) instead of simdgroup_matrix.
struct MoeMmTile { int tm = 64, tn = 32, sgm = 4, sgn = 1; bool half = true; bool mpp = false; int tk = 32; };

class MoeMmF32 {
public:
    using Tile = MoeMmTile;
    static bool supports_fmt(int t) {
        switch (t) {
            case 10: case 11: case 12: case 13: case 14:
            case 16: case 17: case 18: case 20: case 21: case 22: case 23:
            case 41: return true;
            default: return false;
        }
    }
    static bool supports(int gu_type, int d_type) {
        return supports_fmt(gu_type) && supports_fmt(d_type);
    }
    MoeMmF32() = default;
    MoeMmF32(mtl::Context& cx, int lib, uint32_t n_latent, uint32_t n_ff, Tile gu = {}, Tile dn = {},
             const mtl::Constants& probe = {}, int gu_type = 16, int d_type = 12)
        : n_latent_(n_latent), n_ff_(n_ff), gu_(gu), dn_(dn) {
        if (gu.tm != dn.tm) throw std::runtime_error("MoeMmF32: gate/up and down share one tile list, so one TM");
        // The K loop steps by TK and mm_stage_x reads whole float4s / whole quant blocks, so a width that is not a
        // multiple of TK would read past a row.  1536 over TK 32 / 64 is fine; a future width or tile is not
        // silently wrong.
        if (n_latent % (uint32_t) gu.tk != 0 || n_ff % (uint32_t) dn.tk != 0)
            throw std::runtime_error("MoeMmF32: TK must divide n_latent and n_ff");
        auto nm = [](const char* k, int fmt, int legacy_fmt, const Tile& t) {
            const std::string ty = t.half ? "_half" : "_float";
            const std::string fs = fmt == legacy_fmt ? std::string() : ("_f" + std::to_string(fmt));
            if (t.mpp)
                return std::string("hy4_flash_mm2_") + k + fs + "_" + std::to_string(t.tm) + "_" +
                       std::to_string(t.tn) + "_" + std::to_string(t.sgm * t.sgn) + ty +
                       (t.tk == 32 ? "" : "_k" + std::to_string(t.tk));
            return std::string("hy4_flash_mm_") + k + fs + "_" + std::to_string(t.tm) + "_" + std::to_string(t.tn) +
                   "_" + std::to_string(t.sgm) + "_" + std::to_string(t.sgn) + ty;
        };
        p_gu_ = cx.pipeline(lib, nm("gu", gu_type, 16, gu), probe);
        p_dn_ = cx.pipeline(lib, nm("down", d_type, 12, dn), probe);
    }
    int tm() const { return gu_.tm; }
    const std::string& gu_name() const { return p_gu_.name; }
    const std::string& down_name() const { return p_dn_.name; }

    /// The tile list of a plan section: for each group g with ne entries, ceil(ne / TM) tiles (g, m0).  Appended
    /// to `out`; returns the count.  At most n_group + n_entry / TM tiles.
    static uint32_t tiles(const int32_t* gstart, uint32_t n_group, int tm, std::vector<int32_t>& out) {
        uint32_t n = 0;
        for (uint32_t g = 0; g < n_group; ++g)
            for (int32_t m0 = 0; m0 < gstart[g + 1] - gstart[g]; m0 += tm, ++n) {
                out.push_back((int32_t) g);
                out.push_back(m0);
            }
        return n;
    }

    /// The same list written straight into `out` (room for `cap` tiles), the tail filled with the padding entry
    /// (-1, 0) the kernels skip - so a grid longer than the real tile count cannot read a stale tile.  Returns the
    /// real count, or `cap + 1` if the section needs more than `cap` (the caller's size is then wrong).
    static uint32_t tiles_into(const int32_t* gstart, uint32_t n_group, int tm, int32_t* out, uint32_t cap) {
        uint32_t n = 0;
        for (uint32_t g = 0; g < n_group; ++g)
            for (int32_t m0 = 0; m0 < gstart[g + 1] - gstart[g]; m0 += tm, ++n) {
                if (n >= cap) return cap + 1;
                out[2 * n] = (int32_t) g;
                out[2 * n + 1] = m0;
            }
        for (uint32_t i = n; i < cap; ++i) {
            out[2 * i] = -1;
            out[2 * i + 1] = 0;
        }
        return n;
    }

    /// The worst case for one plan section: every group contributes a partial tile.
    static uint32_t tile_cap(uint32_t g_max, uint32_t n_entry, int tm) {
        return g_max + (n_entry + (uint32_t) tm - 1) / (uint32_t) tm;
    }

    /// x: the window's gate/up input [n_tok][n_latent] (raw f32, IQ2_XXS reads no prepared plane); h: [entry][n_ff].
    void append_gu(std::vector<mtl::Dispatch>& ds, const Hy4FlashMmArgs& a, const mtl::Buffer& W, const mtl::Buffer& plan,
                   const mtl::Buffer& tiles, const mtl::Buffer& x, size_t x_off, const mtl::Buffer& h,
                   size_t tiles_off = 0) const {
        if (a.n_tile == 0) return;
        mtl::Dispatch d;
        d.p = &p_gu_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(x, x_off), mtl::Arg::B(h), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(tiles, tiles_off)};
        d.grid[0] = (n_ff_ + (uint32_t) gu_.tn - 1) / (uint32_t) gu_.tn;
        d.grid[1] = a.n_tile;
        d.tg[0] = (uint32_t) (gu_.sgm * gu_.sgn) * 32;
        mtl::require_fit(d, "hy4_flash_mm_gu");
        ds.push_back(d);
    }
    /// h: [entry][n_ff] f32; ye: [entry][n_latent], multiplied by the entry's routing weight.
    void append_down(std::vector<mtl::Dispatch>& ds, const Hy4FlashMmArgs& a, const mtl::Buffer& W,
                     const mtl::Buffer& plan, const mtl::Buffer& tiles, const mtl::Buffer& h,
                     const mtl::Buffer& ye, size_t tiles_off = 0) const {
        if (a.n_tile == 0) return;
        mtl::Dispatch d;
        d.p = &p_dn_;
        d.args = {mtl::Arg::B(W), mtl::Arg::B(h), mtl::Arg::B(ye), mtl::Arg::B(plan), mtl::Arg::V(a),
                  mtl::Arg::B(tiles, tiles_off)};
        d.grid[0] = (n_latent_ + (uint32_t) dn_.tn - 1) / (uint32_t) dn_.tn;
        d.grid[1] = a.n_tile;
        d.tg[0] = (uint32_t) (dn_.sgm * dn_.sgn) * 32;
        mtl::require_fit(d, "hy4_flash_mm_down");
        ds.push_back(d);
    }

private:
    uint32_t n_latent_ = 0, n_ff_ = 0;
    Tile gu_, dn_;
    mtl::Pipeline p_gu_, p_dn_;
};

}  // namespace strata::hy4_flash
