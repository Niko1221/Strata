// engine/src/glimmer/metal/glimmer_metal_engine.mm
// Cleanroom Apple Silicon Metal 3/4 engine for Muse-Glimmer 1.5 (30B) + DFlash-2 + SuffixDrafter + Vision + C1-C64.
// Supports all 25 GGUF quant formats (GSQ-RCO 2.5..3.25, Unsloth UD-Q4_K_XL..Q8_0, NVFP4, DFlash-2),
// elastic global KV pools, MTLBinaryArchive pipeline caching, and zero-env-var out-of-the-box defaults.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "glimmer_engine.hpp"
#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_suffix.hpp"
#include "glimmer_vision.hpp"
#include "glimmer_metal_ctx.h"
#include "glimmer_metal_sampling.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

using namespace strata::glimmer::metal;

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// Mirrors shader structs byte-for-byte
struct MatArgs {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_tok;
    uint32_t row_bytes;
    uint32_t x_stride;
    uint32_t y_stride;
    float scale;
    uint32_t pad;
};

struct SwigluMatArgs {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t n_tok;
    uint32_t rb_gate;
    uint32_t rb_up;
    uint32_t x_stride;
    uint32_t y_stride;
    float scale_gate;
    float scale_up;
    uint32_t pad;
};

struct F32ToF16Args {
    uint32_t n_in;
    uint32_t n_tok;
    uint32_t n_tok_pad;
    uint32_t x_stride;
};

struct DeqF16Args {
    uint32_t n_in;
    uint32_t n_rows;
    uint32_t row_offset;
    uint32_t row_bytes;
    float scale;
    uint32_t pad;
};

struct TileRepackArgs {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t src_row_bytes;
    float scale;
};

struct SplitKReduceArgs {
    uint32_t total;
    uint32_t n_splits;
    uint32_t n_out;
    uint32_t y_stride;
};

inline size_t tg_iq_bytes(int qt) noexcept {
    switch (qt) {
    case 16: return 2176u; // IQ2_XXS: iq2xxs_grid(2048) + ksigns(128)
    case 17: return 4224u; // IQ2_XS:  iq2xs_grid(4096) + ksigns(128)
    case 18: return 1152u; // IQ3_XXS: iq3xxs_grid(1024) + ksigns(128)
    case 21: return 2048u; // IQ3_S:   iq3s_grid(2048)
    case 20: case 23: case 39: case 40: return 16u;
    default: return 16u;
    }
}

struct EmbedArgs {
    uint32_t n_embd;
    uint32_t vocab_size;
    uint32_t row_bytes;
    uint32_t rms_norm;
    float eps;
    float nvfp4_scale;
};

struct RmsNormArgs {
    uint32_t n_embd;
    float eps;
};

struct ResRmsNormArgs {
    uint32_t n_embd;
    float post_eps;
    float pre_eps;
    uint32_t do_next_norm;
};

struct QkRopeArgs {
    int32_t pos0;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
    float eps;
    float rope_base;
    uint32_t use_rope;
    int32_t kv_cap;
    uint32_t interleaved;
    uint32_t has_q;
    uint32_t kv_is_q8;
    uint32_t slot_stride_tok;
};

struct AttnArgs {
    int32_t pos0;
    uint32_t T;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
    int32_t sw_win;
    int32_t kv_cap;
    uint32_t causal;
    float scale;
    uint32_t kv_is_q8;
    uint32_t n_splits;
    uint32_t pad;
};

struct BatchedAttnArgs {
    uint32_t B;
    uint32_t n_head;
    uint32_t n_kv;
    uint32_t head_dim;
    int32_t sw_win;
    int32_t kv_cap;
    float scale;
    uint32_t kv_is_q8;
    uint32_t slot_stride_tok;
    uint32_t apply_gate;
};

struct SoftcapArgs {
    uint32_t total;
    float scale;
    float softcap;
};

struct ArgmaxArgs {
    uint32_t vocab;
    float scale;
    float softcap;
    uint32_t apply_epilogue;
};

struct TapCopyArgs {
    uint32_t T;
    uint32_t H;
    uint32_t n_taps;
    uint32_t tap_idx;
};

struct FillMaskArgs {
    uint32_t M;
    uint32_t H;
};

struct DfConvArgs {
    uint32_t rows;
    uint32_t H;
    uint32_t side;
    float eps;
    uint32_t norm_row_start;
    uint32_t do_norm;
};

struct DraftCand {
    float score;
    int32_t id;
};

struct Topk16Args {
    uint32_t vocab;
    uint32_t n_rows;
    float scale;
    float softcap;
    uint32_t n_splits;
};

struct SelectorArgs {
    uint32_t rank;
    uint32_t vocab;
    uint32_t n_steps;
    int32_t anchor_id;
};

struct MetalMat {
    MetalBuf buf;
    int qtype = 0;
    int n_in = 0;
    int n_out = 0;
    uint32_t row_bytes = 0;
    float nvfp4_scale = 1.0f;
};

inline int metal_repack_target_qtype(int src_qt, bool fd) noexcept {
    switch (src_qt) {
        case 11: return fd ? 55 : 0; // RP_Q3K (112 B/256), only for the T=1 field-denormal kernels
        case 19: case 29: return 50; // RP_Q2 (80 B/256)
        case 16: case 17: case 22: return 51; // RP_Q3 (108 B/256)
        case 21: return 52; // RP_Q4_IQ3S (136 B/256)
        case 18: return 53; // RP_Q4_IQ3XXS (136 B/256)
        default: return 0;
    }
}

inline uint32_t metal_repack_row_bytes(int qt, int n_in) noexcept {
    if (n_in <= 0 || (n_in & 255) != 0) return 0u;
    const uint32_t nsb = static_cast<uint32_t>(n_in >> 8);
    switch (qt) {
        case 50: return nsb * 80u;
        case 51: return nsb * 108u;
        case 52: return nsb * 136u;
        case 53: return nsb * 136u;
        case 55: return nsb * 112u;
        default: return 0u;
    }
}

// T=1 field-denormal kernels (k_gemv_fd, k_gemv_swiglu_fd): two simdgroups per threadgroup.
constexpr int kFdSimdgroups = 2;
constexpr int kFdPairRows = 2; // rows per simdgroup of k_gemv_swiglu_fd

// Rows per simdgroup of k_gemv_fd, chosen by timing 2, 4 and 8 on M1 Pro, M2 Max, and M5 Max. 0: matrix not covered.
inline int metal_fd_rows(int qt, int n_in, int n_out) noexcept {
    int rows = 0;
    switch (qt) {
        case 10: case 12: case 52: case 55: rows = 8; break;
        case 8: case 13: case 14: case 40: case 51: case 53: rows = 4; break;
        case 23: rows = 2; break;
        default: return 0;
    }
    if (n_out <= 512) rows = 2; // narrow matrices: enough threadgroups for every GPU core
    return (n_in > 0 && (n_in & 255) == 0 && n_out % rows == 0) ? rows : 0;
}

inline bool metal_supports_tile_q4k16(int src_qt) noexcept {
    return src_qt == 12 || src_qt == 13; // Q4_K -> 56 (640 B/16x64), Q5_K -> 57 (768 B/16x64)
}

inline uint32_t metal_tile_q4k16_row_bytes(int dst_qt, int n_in) noexcept {
    if (n_in <= 0 || (n_in & 63) != 0) return 0u;
    // 16 rows x 64 cols = 640 B (40 B/row) for TILE_Q4K_16, 768 B (48 B/row) for TILE_Q5K_16
    return static_cast<uint32_t>(n_in >> 6) * ((dst_qt == 57) ? 48u : 40u);
}

inline bool metal_supports_tile_q816(int src_qt) noexcept {
    switch (src_qt) {
        case 2: case 8: case 11: case 14:
        case 16: case 17: case 18: case 19:
        case 20: case 21: case 22: case 23:
        case 29: case 40: case 42:
            return true;
        default:
            return false;
    }
}

inline uint32_t metal_tile_q816_row_bytes(int n_in) noexcept {
    if (n_in <= 0 || (n_in & 63) != 0) return 0u;
    // 16 rows x 64 cols = 1280 B -> 80 B/row per 64 cols (exact total = row_bytes * n_out when n_out % 16 == 0)
    return static_cast<uint32_t>(n_in >> 6) * 80u;
}

inline int metal_iq_repack_prio(int qt) noexcept {
    switch (qt) {
        case 29: return 70; // IQ1_M
        case 16: return 60; // IQ2_XXS
        case 19: return 55; // IQ1_S
        case 17: return 45; // IQ2_XS
        case 18: return 40; // IQ3_XXS
        case 22: return 30; // IQ2_S
        case 21: return 20; // IQ3_S
        case 42: return 15; // Q2_0
        case 11: return 14; // Q3_K
        case 40: return 13; // NVFP4 (alpha-folded lossless TILE_Q8_16!)
        case 14: return 12; // Q6_K
        case 23: return 11; // IQ4_XS
        case 20: return 10; // IQ4_NL
        case 8:  return 8;  // Q8_0 (wk/wv Split-K!)
        case 2:  return 5;  // Q4_0
        default: return 0;
    }
}

struct MetalLayerWeights {
    MetalBuf attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    MetalBuf q_norm, k_norm;
    MetalMat wq, wk, wv, wgate, wo;
    MetalMat wffn_gate, wffn_up, wffn_down;
};

struct MetalDFlashLayerWeights {
    MetalBuf attn_norm, ffn_norm, q_norm, k_norm;
    MetalMat wq, wk, wv, wo;
    MetalMat wffn_gate, wffn_up, wffn_down;
    MetalBuf attn_conv_base, ffn_conv_base;
    MetalMat attn_conv_proj, ffn_conv_proj;
};

inline size_t kv_token_bytes(int n_kv, int head_dim, bool is_q8) noexcept {
    const size_t nv = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    return is_q8 ? (nv + (nv >> 5) * 2u) : (nv * 2u);
}

uint64_t fnv1a_file_hash(const std::string& path, bool& ok) {
    ok = false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    uint64_t h = 14695981039346656037ULL;
    char buf[65536];
    while (f) {
        f.read(buf, sizeof(buf));
        std::streamsize n = f.gcount();
        for (std::streamsize i = 0; i < n; ++i) {
            h ^= static_cast<uint8_t>(buf[i]);
            h *= 1099511628211ULL;
        }
    }
    ok = true;
    return h;
}

float probe_nvfp4_scale_gguf(const GgufReader& gm, const std::string& weight_name) {
    std::vector<std::string> candidates;
    candidates.push_back(weight_name + ".scale");
    candidates.push_back(weight_name + "_scale");
    const std::string wsuf = ".weight";
    if (weight_name.size() > wsuf.size() &&
        weight_name.compare(weight_name.size() - wsuf.size(), wsuf.size(), wsuf) == 0) {
        const std::string base = weight_name.substr(0, weight_name.size() - wsuf.size());
        candidates.push_back(base + ".scale");
        candidates.push_back(base + ".weight_scale_2");
        candidates.push_back(base + ".weight_scale_inv");
    }
    for (const auto& cand : candidates) {
        const auto* ti = gm.find_tensor(cand);
        if (!ti) continue;
        uint64_t n = 1;
        for (uint64_t d : ti->dims) n *= d;
        if (n != 1) continue;
        std::vector<uint8_t> sraw;
        gm.read_tensor_bytes(cand, sraw);
        float val = 1.0f;
        if (dequant_row(ti->qtype, sraw.data(), &val, 1) && std::isfinite(val) && val > 0.0f) {
            return val;
        }
    }
    return 1.0f;
}

MetalBuf load_vec_metal(MetalCtx& ctx, const GgufReader& gm, const std::string& name) {
    std::vector<uint8_t> raw;
    const GgufTensorInfo* ti = nullptr;
    gm.read_tensor_bytes(name, raw, &ti);
    int64_t count = 1;
    for (uint64_t d : ti->dims) count *= static_cast<int64_t>(d);
    std::vector<float> f32(static_cast<size_t>(count));
    if (!dequant_row(ti->qtype, raw.data(), f32.data(), static_cast<int>(count))) {
        throw std::runtime_error("Cannot dequantize vector tensor " + name + " qtype=" + std::to_string(ti->qtype));
    }
    return ctx.upload_shared(f32.data(), f32.size() * sizeof(float));
}

MetalMat load_mat_metal(MetalCtx& ctx, const GgufReader& gm, const std::string& name,
                        int expected_in = 0, int expected_out = 0) {
    size_t shard_idx = 0;
    const GgufTensorInfo* ti = gm.find_tensor(name, &shard_idx);
    if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
    if (ti->dims.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
    const int n_in = static_cast<int>(ti->dims[0]);
    const int n_out = static_cast<int>(ti->dims[1]);
    if ((expected_in && n_in != expected_in) || (expected_out && n_out != expected_out)) {
        throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                 std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
    }
    if (!is_supported_weight_qtype(ti->qtype)) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ti->qtype) + " for " + name);
    }
    const size_t rb = qtype_row_bytes(ti->qtype, n_in);
    const size_t total_bytes = rb * static_cast<size_t>(n_out);
    MetalMat m;
    m.qtype = ti->qtype;
    m.n_in = n_in;
    m.n_out = n_out;
    m.row_bytes = static_cast<uint32_t>(rb);
    if (ti->qtype == 40) m.nvfp4_scale = probe_nvfp4_scale_gguf(gm, name);
    m.buf = ctx.alloc_shared(total_bytes, false);
    gm.read_tensor_slice(shard_idx, *ti, 0, m.buf.cpu_ptr, total_bytes);
    return m;
}

MetalBuf load_selector_bf16_metal(MetalCtx& ctx, const GgufReader& gm, const std::string& name,
                                  int expected_in, int expected_out) {
    size_t shard_idx = 0;
    const GgufTensorInfo* ti = gm.find_tensor(name, &shard_idx);
    if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
    if (ti->dims.size() != 2 || static_cast<int>(ti->dims[0]) != expected_in ||
        static_cast<int>(ti->dims[1]) != expected_out) {
        throw std::runtime_error("Unexpected selector shape for " + name);
    }
    const size_t bf16_bytes = static_cast<size_t>(expected_in) * static_cast<size_t>(expected_out) * sizeof(uint16_t);
    MetalBuf out = ctx.alloc_shared(bf16_bytes, false);
    if (ti->qtype == 30) {
        gm.read_tensor_slice(shard_idx, *ti, 0, out.cpu_ptr, bf16_bytes);
        return out;
    }
    std::vector<uint8_t> raw;
    gm.read_tensor_bytes(name, raw);
    const size_t rb = qtype_row_bytes(ti->qtype, expected_in);
    std::vector<float> row_f32(static_cast<size_t>(expected_in));
    uint16_t* dst = static_cast<uint16_t*>(out.cpu_ptr);
    for (int r = 0; r < expected_out; ++r) {
        dequant_row(ti->qtype, raw.data() + static_cast<size_t>(r) * rb, row_f32.data(), expected_in);
        for (int c = 0; c < expected_in; ++c) {
            dst[static_cast<size_t>(r) * expected_in + c] = f32_to_bf16_rne(row_f32[c]);
        }
    }
    return out;
}

enum class LogitMode {
    None = 0,
    LastRaw = 1,
    LastGreedyArgmax = 2,
    AllRaw = 3,
    AllGreedyArgmax = 4,
};

struct ActiveBatchSlot {
    bool active = false;
    int max_tokens = 0;
    int generated = 0;
    int pos = 0;
    int32_t last_token = 0;
    SampleOptions opts;
    std::mt19937_64 rng{42ULL};
    std::vector<int32_t> pen_hist;
    double start_t = 0.0;
};

struct CachedImageEmb {
    int tokens = 0;
    std::vector<uint16_t> bf16;
};

} // namespace

struct GlimmerEngine::Impl {
    MetalCtx ctx;
    GlimmerConfig cfg;
    DFlashConfig df_cfg;
    EngineRuntimeInfo rt_info;

    // Weights (all resident in Apple UMA shared Metal buffers)
    MetalMat tok_embd;
    std::vector<MetalLayerWeights> layers;
    MetalBuf output_norm;
    MetalMat output_weight;

    // DFlash-2 weights
    MetalMat df_fc;
    MetalBuf df_hidden_norm;
    MetalBuf df_output_norm;
    MetalMat df_sel_hidden;
    MetalBuf df_sel_pred;
    MetalBuf df_sel_succ;
    MetalBuf df_mask_emb;
    std::vector<MetalDFlashLayerWeights> df_layers;

    // Runtime sizing
    int max_ctx = 131072;
    int prefill_chunk = 512;
    int n_batch_slots = 1;
    int swa_ring_cap = 4096;
    int draft_ring_cap = 2064;
    int draft_offer_k = 15;
    bool global_kv_q8 = false;
    bool swa_kv_q8 = false;
    bool elastic = false;
    int kv_init_tokens = 4096;
    int global_kv_alloc_cap = 0; // current allocated tokens per slot for global layers

    // KV caches (per layer: [n_slots * cap] tokens; SWA layers fixed at swa_ring_cap, global layers elastic up to max_ctx)
    std::vector<MetalBuf> cache_k;
    std::vector<MetalBuf> cache_v;
    std::vector<MetalBuf> df_cache_k;
    std::vector<MetalBuf> df_cache_v;

    // Activation workspaces (sized for max_work_T = max(prefill_chunk, 64))
    int max_work_T = 512;
    int max_logit_rows = 64;
    static constexpr int kMaxSplits = 32;
    MetalBuf tok_ids_buf;
    MetalBuf res_buf;
    MetalBuf x_norm_buf;
    MetalBuf q_buf, k_buf, v_buf, attn_gate_buf, attn_out_buf, branch_buf;
    MetalBuf ffn_g_buf, ffn_u_buf;
    MetalBuf x_f16_buf;     // [(max_work_T + 32), max_in_dim] half scratch for k_mm_sg & MPS
    MetalBuf w_f16_buf;     // Reusable FP16 weight scratch (~254 MiB on >=24 GiB UMA) for MPS prefill
    MetalBuf splitk_buf;    // Reusable Split-K partial sums (~41 MiB on >=24 GiB UMA) for TILE_Q8_16
    size_t splitk_floats = 0;
    size_t max_w_f16_elems = 0;
    bool use_mps_prefill = false;
    bool use_fd_gemv = false; // T=1 field-denormal kernels, see probe_fd_gemv
    std::unordered_map<uint64_t, MPSMatrixMultiplication*> mps_mm_cache;
    MetalBuf kv_part_o, kv_part_m, kv_part_l;
    MetalBuf logits_buf;
    MetalBuf argmax_buf;

    // DFlash-2 scratch buffers
    MetalBuf taps_buf;      // [max_work_T, 5 * H]
    MetalBuf df_ctx_buf;    // [max_work_T, H]
    MetalBuf df_x_buf;      // [16, H]
    MetalBuf df_norm_buf;   // [16, H]
    MetalBuf df_prep_buf;   // [16, H]
    MetalBuf df_delta_buf;  // [16, 1664]
    MetalBuf df_gate_buf;   // [15, 256]
    MetalBuf df_part_cands; // [15, n_splits, 16]
    MetalBuf df_cands;      // [15, 16]
    MetalBuf df_cand_cnt;   // [15]
    MetalBuf df_ids_buf;    // [16]
    uint32_t topk_splits = 64;

    // Batch metadata buffers
    MetalBuf batch_slots_buf;
    MetalBuf batch_pos_buf;
    std::vector<ActiveBatchSlot> slots;

    // Prefix cache & suffix drafter
    std::vector<int32_t> cached_prompt;
    int kv_valid_end = 0;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;
    bool kv_corrupted = false;
    bool use_suffix = true;
    SuffixDrafter suffix;

    // Vision
    std::string mmproj_path;
    std::unique_ptr<GlimmerVision> vision;
    std::unordered_map<uint64_t, CachedImageEmb> ram_img_cache;

    bool prof_rounds = false;
    bool prof_ops = false;
    bool prof_ops_done = false;
    struct ProfStat { double ms = 0.0; double gb = 0.0; int calls = 0; };
    std::unordered_map<std::string, ProfStat> prof_cat;
    std::unordered_map<int, ProfStat> prof_qt;

    // Zero-env dispatch telemetry counters (printed on engine teardown)
    uint64_t tel_tile_q4k16 = 0;
    uint64_t tel_tile_q5k16 = 0;
    uint64_t tel_tile_q816 = 0;
    uint64_t tel_tile_q816_nvfp4 = 0;
    uint64_t tel_raw_splitk = 0;
    uint64_t tel_fd_gemv = 0;
    uint64_t tel_swiglu_tile = 0;
    uint64_t tel_mps_prefill = 0;
    uint64_t tel_fast_sample = 0;

    // Priority-ordered lossless UMA-headroom IQ*/K-quant/NVFP4 -> tiled/zero-LUT repacking registry (with dynamic KV-growth eviction)
    std::string target_gguf_path;
    struct MetalRepackEntry {
        MetalMat* mat = nullptr;
        std::string tensor_name;
        int orig_qtype = 0;
        uint32_t orig_row_bytes = 0;
        float orig_nvfp4_scale = 1.0f;
        size_t orig_bytes = 0;
        size_t repacked_bytes = 0;
        int priority = 0;
    };
    std::vector<MetalRepackEntry> repacked_entries;

    ~Impl() {
        if (tel_tile_q4k16 || tel_tile_q5k16 || tel_tile_q816 || tel_raw_splitk ||
            tel_fd_gemv || tel_swiglu_tile || tel_mps_prefill || tel_fast_sample) {
            std::fprintf(stderr,
                         "[glimmer-metal] telemetry: tile_q4k16=%llu tile_q5k16=%llu tile_q816=%llu "
                         "nvfp4_tiled=%llu raw_splitk=%llu fd_gemv=%llu swiglu_tile=%llu mps_prefill=%llu fast_sample=%llu\n",
                         static_cast<unsigned long long>(tel_tile_q4k16),
                         static_cast<unsigned long long>(tel_tile_q5k16),
                         static_cast<unsigned long long>(tel_tile_q816),
                         static_cast<unsigned long long>(tel_tile_q816_nvfp4),
                         static_cast<unsigned long long>(tel_raw_splitk),
                         static_cast<unsigned long long>(tel_fd_gemv),
                         static_cast<unsigned long long>(tel_swiglu_tile),
                         static_cast<unsigned long long>(tel_mps_prefill),
                         static_cast<unsigned long long>(tel_fast_sample));
        }
    }

    explicit Impl(const GlimmerEngineOptions& opt) {
        max_ctx = std::max(512, opt.max_context);
        n_batch_slots = std::max(1, std::min(64, opt.parallel_slots));
        draft_offer_k = opt.draft_offer_k;
        elastic = opt.elastic;
        kv_init_tokens = std::max(512, opt.kv_init_tokens);
        prof_rounds = opt.profile_rounds;
        prof_ops = opt.profile_ops;

        // 1. Load target GGUF metadata & weights directly into Apple UMA Metal buffers
        auto gm = GgufReader::open(opt.target_gguf);
        const std::string arch = gm.get_str("general.architecture");
        if (arch != "muse-glimmer") {
            throw std::runtime_error("Expected GGUF general.architecture='muse-glimmer', got '" + arch + "'");
        }

        cfg.n_layers       = gm.get_i32("muse-glimmer.block_count", 52);
        cfg.n_embd         = gm.get_i32("muse-glimmer.embedding_length", 6656);
        cfg.n_ff           = gm.get_i32("muse-glimmer.feed_forward_length", 19968);
        cfg.n_head         = gm.get_i32("muse-glimmer.attention.head_count", 32);
        cfg.n_kv           = gm.get_i32("muse-glimmer.attention.head_count_kv", 2);
        cfg.head_dim       = gm.get_i32("muse-glimmer.attention.key_length", 128);
        cfg.sliding_window = gm.get_i32("muse-glimmer.attention.sliding_window", 2048);
        cfg.rms_eps        = gm.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f);
        cfg.post_norm_eps  = gm.get_f32("muse-glimmer.attention.post_norm_eps", 1e-8f);
        cfg.rope_base      = gm.get_f32("muse-glimmer.rope.freq_base", 500000.0f);
        cfg.logit_softcap  = gm.get_f32("muse-glimmer.final_logit_softcapping", 20.0f);
        cfg.logit_scale    = gm.get_f32("muse-glimmer.logit_scale", 1.0f);
        cfg.bos_id         = gm.get_i32("tokenizer.ggml.bos_token_id", 200000);
        cfg.eos_id         = gm.get_i32("tokenizer.ggml.eos_token_id", 200001);
        cfg.eot_id         = gm.get_i32("tokenizer.ggml.eot_token_id", 200008);

        cfg.sw_pattern.resize(static_cast<size_t>(cfg.n_layers), 1);
        const auto pat = gm.get_bool_array("muse-glimmer.attention.sliding_window_pattern");
        if (static_cast<int>(pat.size()) == cfg.n_layers) {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = pat[i] ? 1 : 0;
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        // Load embeddings directly into UMA Metal buffer (supports GPU gather with 0 CPU stall!)
        tok_embd = load_mat_metal(ctx, gm, "token_embd.weight", cfg.n_embd, 0);
        cfg.vocab_size = tok_embd.n_out;

        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        layers.resize(static_cast<size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = load_vec_metal(ctx, gm, p + "attn_norm.weight");
            lw.post_attn_norm = load_vec_metal(ctx, gm, p + "post_attention_norm.weight");
            lw.ffn_norm       = load_vec_metal(ctx, gm, p + "ffn_norm.weight");
            lw.post_ffw_norm  = load_vec_metal(ctx, gm, p + "post_ffw_norm.weight");
            lw.q_norm         = load_vec_metal(ctx, gm, p + "attn_q_norm.weight");
            lw.k_norm         = load_vec_metal(ctx, gm, p + "attn_k_norm.weight");
            lw.wq             = load_mat_metal(ctx, gm, p + "attn_q.weight", cfg.n_embd, q_dim);
            lw.wk             = load_mat_metal(ctx, gm, p + "attn_k.weight", cfg.n_embd, kv_dim);
            lw.wv             = load_mat_metal(ctx, gm, p + "attn_v.weight", cfg.n_embd, kv_dim);
            lw.wgate          = load_mat_metal(ctx, gm, p + "attn_gate.weight", cfg.n_embd, q_dim);
            lw.wo             = load_mat_metal(ctx, gm, p + "attn_output.weight", q_dim, cfg.n_embd);
            lw.wffn_gate      = load_mat_metal(ctx, gm, p + "ffn_gate.weight", cfg.n_embd, cfg.n_ff);
            lw.wffn_up        = load_mat_metal(ctx, gm, p + "ffn_up.weight", cfg.n_embd, cfg.n_ff);
            lw.wffn_down      = load_mat_metal(ctx, gm, p + "ffn_down.weight", cfg.n_ff, cfg.n_embd);
        }

        output_norm = load_vec_metal(ctx, gm, "output_norm.weight");
        const char* out_name = gm.find_tensor("output.weight") ? "output.weight" : "token_embd.weight";
        output_weight = load_mat_metal(ctx, gm, out_name, cfg.n_embd, cfg.vocab_size);

        // 2. Optional DFlash-2 drafter
        if (!opt.draft_gguf.empty()) {
            load_draft(opt.draft_gguf);
        }

        // 3. Out-of-the-box whole-Mac defaults (ZERO env vars required!)
        const uint64_t phys_gib = ctx.caps().phys_mem_bytes >> 30;
        if (opt.prefill_chunk > 0) {
            prefill_chunk = std::max(64, std::min(2048, opt.prefill_chunk));
        } else {
            prefill_chunk = (phys_gib >= 32) ? 512 : 256;
        }
        max_work_T = std::max(prefill_chunk, std::max(64, n_batch_slots));

        if (opt.kv_mode == KvMode::Auto) {
            // FP16 global KV on ample UMA (>=48 GiB and C<=8), Q8_0 on tighter Macs or high concurrency
            global_kv_q8 = (phys_gib < 48 || n_batch_slots >= 16);
        } else {
            global_kv_q8 = (opt.kv_mode != KvMode::Fp16);
        }
        if (opt.swa_kv_mode == KvMode::Auto) {
            swa_kv_q8 = (phys_gib < 24 && n_batch_slots >= 8);
        } else {
            swa_kv_q8 = (opt.swa_kv_mode != KvMode::Fp16);
        }

        use_suffix = (opt.suffix_mode != 0); // ON by default (both standalone & chained!)

        // SWA ring cap: must exceed sliding_window + max verify/prefill chunk
        swa_ring_cap = std::max(cfg.sliding_window + std::max(prefill_chunk, 64), 4096);
        if (df_cfg.enabled) {
            const int min_df_ring = df_cfg.sliding_window + df_cfg.block_size; // 2064
            draft_ring_cap = (phys_gib >= 24 && n_batch_slots == 1)
                                 ? std::max(min_df_ring, std::min(max_ctx, swa_ring_cap))
                                 : min_df_ring;
        }

        // Elastic KV sizing: start compact and grow dynamically on demand up to max_ctx!
        const int init_cap = std::min(max_ctx, std::max(kv_init_tokens, (n_batch_slots > 1 ? 2048 : 4096)));
        global_kv_alloc_cap = (elastic || max_ctx > 8192) ? init_cap : max_ctx;

        alloc_kv_caches();
        alloc_workspaces();

        // 3b. Priority-ordered lossless UMA-headroom IQ* -> zero-LUT block repacking (< 0.1s on GPU, 0 quality loss).
        target_gguf_path = opt.target_gguf;
        use_fd_gemv = probe_fd_gemv();
        repack_iq_weights_on_gpu();

        slots.resize(static_cast<size_t>(n_batch_slots));

        // 4. Optional Vision mmproj (Universal ALL-GPU Dynamic Elastic Metal Vision by default; --vision-mode cpu fallback)
        if (!opt.mmproj_path.empty()) {
            mmproj_path = opt.mmproj_path;
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj " + mmproj_path + ": " + verr);
            }
            vision->set_use_gpu(opt.vision_mode != VisionDeviceMode::Cpu);
        }

        // Populate runtime info
        rt_info.arch_class = ctx.caps().has_metal4 ? "AppleMetal4" : ("AppleFamily" + std::to_string(ctx.caps().apple_family));
        rt_info.global_kv_name = global_kv_q8 ? "q8_0" : "fp16";
        rt_info.swa_kv_name = swa_kv_q8 ? "q8_0" : "fp16";
        rt_info.batch_slots = n_batch_slots;
        rt_info.max_context = max_ctx;
        rt_info.swa_ring_cap = swa_ring_cap;
        rt_info.draft_ring_cap = df_cfg.enabled ? draft_ring_cap : 0;
        rt_info.dflash_loaded = df_cfg.enabled;
        rt_info.suffix_enabled = use_suffix;
        rt_info.paged_batch_active = (n_batch_slots > 1);
        rt_info.vram_bytes[0] = ctx.total_allocated_bytes();
        rt_info.vram_bytes[1] = 0;

        // Pre-warm core pipelines and flush MTLBinaryArchive on first run
        prewarm_pipelines();
        ctx.flush_binary_archive();

        std::fprintf(stderr,
                     "[glimmer-metal] ready: arch=%s layers=%d kv_global=%s(init=%d/max=%d) kv_swa=%s(ring=%d) "
                     "dflash=%d suffix=%d slots=%d chunk=%d mem=%.2fGiB\n",
                     rt_info.arch_class.c_str(), cfg.n_layers,
                     rt_info.global_kv_name.c_str(), global_kv_alloc_cap, max_ctx,
                     rt_info.swa_kv_name.c_str(), swa_ring_cap,
                     df_cfg.enabled ? 1 : 0, use_suffix ? 1 : 0, n_batch_slots, prefill_chunk,
                     ctx.total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0));
    }

    void load_draft(const std::string& path) {
        auto dm = GgufReader::open(path);
        const std::string arch = dm.get_str("general.architecture");
        if (arch != "dflash") {
            throw std::runtime_error("Expected draft GGUF general.architecture='dflash'");
        }
        df_cfg.enabled        = true;
        df_cfg.n_layers       = dm.get_i32("dflash.block_count", 5);
        df_cfg.n_embd         = dm.get_i32("dflash.embedding_length", cfg.n_embd);
        df_cfg.n_ff           = dm.get_i32("dflash.feed_forward_length", cfg.n_ff);
        df_cfg.n_head         = dm.get_i32("dflash.attention.head_count", 32);
        df_cfg.n_kv           = dm.get_i32("dflash.attention.head_count_kv", 8);
        df_cfg.head_dim       = dm.get_i32("dflash.attention.key_length", 128);
        df_cfg.sliding_window = dm.get_i32("dflash.attention.sliding_window", 2048);
        df_cfg.block_size     = dm.get_i32("dflash.block_size", 16);
        df_cfg.conv_kernel    = dm.get_i32("dflash.conv_kernel_size", 2);
        df_cfg.conv_groups    = dm.get_i32("dflash.conv_group_size", 16);
        df_cfg.selector_rank  = dm.get_i32("dflash.selector_rank", 256);
        df_cfg.selector_topk  = dm.get_i32("dflash.selector_top_k", 16);
        df_cfg.mask_id        = dm.get_i32("tokenizer.ggml.mask_token_id", 201818);
        df_cfg.rms_eps        = dm.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        df_cfg.rope_base      = dm.get_f32("dflash.rope.freq_base", 500000.0f);
        df_cfg.logit_scale    = dm.get_f32("dflash.logit_scale", 1.0f);
        df_cfg.logit_softcap  = dm.get_f32("dflash.final_logit_softcapping", 0.0f);

        df_cfg.target_layers.clear();
        const auto tl_arr = dm.get_u32_array("dflash.target_layers");
        for (uint32_t v : tl_arr) df_cfg.target_layers.push_back(static_cast<int>(v));
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        const int n_taps = static_cast<int>(df_cfg.target_layers.size());
        df_fc          = load_mat_metal(ctx, dm, "fc.weight", n_taps * df_cfg.n_embd, df_cfg.n_embd);
        df_hidden_norm = load_vec_metal(ctx, dm, "enc.output_norm.weight");
        df_output_norm = load_vec_metal(ctx, dm, "output_norm.weight");
        df_sel_hidden  = load_mat_metal(ctx, dm, "selector_hidden.weight", df_cfg.n_embd, df_cfg.selector_rank);
        df_sel_pred    = load_selector_bf16_metal(ctx, dm, "selector_predecessor.weight", df_cfg.selector_rank, cfg.vocab_size);
        df_sel_succ    = load_selector_bf16_metal(ctx, dm, "selector_successor.weight", df_cfg.selector_rank, cfg.vocab_size);

        // Precompute mask token embedding (NO RMSNorm for DFlash-2!)
        df_mask_emb = ctx.alloc_shared(static_cast<size_t>(df_cfg.n_embd) * sizeof(float), false);
        const int mid = (df_cfg.mask_id >= 0 && df_cfg.mask_id < cfg.vocab_size) ? df_cfg.mask_id : 0;
        const uint8_t* mrow = static_cast<const uint8_t*>(tok_embd.buf.cpu_ptr) + static_cast<size_t>(mid) * tok_embd.row_bytes;
        dequant_row(tok_embd.qtype, mrow, static_cast<float*>(df_mask_emb.cpu_ptr), df_cfg.n_embd);

        const int dq_dim = df_cfg.n_head * df_cfg.head_dim;
        const int dkv_dim = df_cfg.n_kv * df_cfg.head_dim;
        df_layers.resize(static_cast<size_t>(df_cfg.n_layers));
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_vec_metal(ctx, dm, p + "attn_norm.weight");
            dl.ffn_norm       = load_vec_metal(ctx, dm, p + "ffn_norm.weight");
            dl.q_norm         = load_vec_metal(ctx, dm, p + "attn_q_norm.weight");
            dl.k_norm         = load_vec_metal(ctx, dm, p + "attn_k_norm.weight");
            dl.wq             = load_mat_metal(ctx, dm, p + "attn_q.weight", df_cfg.n_embd, dq_dim);
            dl.wk             = load_mat_metal(ctx, dm, p + "attn_k.weight", df_cfg.n_embd, dkv_dim);
            dl.wv             = load_mat_metal(ctx, dm, p + "attn_v.weight", df_cfg.n_embd, dkv_dim);
            dl.wo             = load_mat_metal(ctx, dm, p + "attn_output.weight", dq_dim, df_cfg.n_embd);
            dl.wffn_gate      = load_mat_metal(ctx, dm, p + "ffn_gate.weight", df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_up        = load_mat_metal(ctx, dm, p + "ffn_up.weight", df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_down      = load_mat_metal(ctx, dm, p + "ffn_down.weight", df_cfg.n_ff, df_cfg.n_embd);
            dl.attn_conv_base = load_vec_metal(ctx, dm, p + "attn_conv_base");
            dl.attn_conv_proj = load_mat_metal(ctx, dm, p + "attn_conv_proj.weight", df_cfg.n_embd, 1664);
            dl.ffn_conv_base  = load_vec_metal(ctx, dm, p + "ffn_conv_base");
            dl.ffn_conv_proj  = load_mat_metal(ctx, dm, p + "ffn_conv_proj.weight", df_cfg.n_embd, 1664);
        }
    }

    void alloc_kv_caches() {
        cache_k.resize(static_cast<size_t>(cfg.n_layers));
        cache_v.resize(static_cast<size_t>(cfg.n_layers));
        for (int l = 0; l < cfg.n_layers; ++l) {
            const bool is_swa = (cfg.sw_pattern[static_cast<size_t>(l)] != 0);
            const size_t t_bytes = kv_token_bytes(cfg.n_kv, cfg.head_dim, is_swa ? swa_kv_q8 : global_kv_q8);
            const size_t cap = static_cast<size_t>(is_swa ? swa_ring_cap : global_kv_alloc_cap);
            const size_t total = static_cast<size_t>(n_batch_slots) * cap * t_bytes;
            cache_k[static_cast<size_t>(l)] = ctx.alloc_shared(total, false);
            cache_v[static_cast<size_t>(l)] = ctx.alloc_shared(total, false);
        }
        if (df_cfg.enabled) {
            df_cache_k.resize(static_cast<size_t>(df_cfg.n_layers));
            df_cache_v.resize(static_cast<size_t>(df_cfg.n_layers));
            const size_t dt_bytes = kv_token_bytes(df_cfg.n_kv, df_cfg.head_dim, false);
            const size_t total = static_cast<size_t>(draft_ring_cap) * dt_bytes;
            for (int l = 0; l < df_cfg.n_layers; ++l) {
                df_cache_k[static_cast<size_t>(l)] = ctx.alloc_shared(total, false);
                df_cache_v[static_cast<size_t>(l)] = ctx.alloc_shared(total, false);
            }
        }
    }

    // Elastic global KV pool growth: dynamically doubles global KV capacity up to max_ctx when needed!
    void ensure_global_kv_capacity(int needed_tokens) {
        if (needed_tokens <= global_kv_alloc_cap) return;
        if (needed_tokens > max_ctx) {
            throw std::runtime_error("Requested KV length " + std::to_string(needed_tokens) +
                                     " exceeds max_context=" + std::to_string(max_ctx));
        }
        ctx.wait_idle();
        int new_cap = std::max(global_kv_alloc_cap, 2048);
        while (new_cap < needed_tokens) new_cap = std::min(max_ctx, new_cap * 2);

        const size_t t_bytes = kv_token_bytes(cfg.n_kv, cfg.head_dim, global_kv_q8);
        const size_t old_slot_bytes = static_cast<size_t>(global_kv_alloc_cap) * t_bytes;
        const size_t new_slot_bytes = static_cast<size_t>(new_cap) * t_bytes;
        const size_t new_total = static_cast<size_t>(n_batch_slots) * new_slot_bytes;
        const size_t n_global = static_cast<size_t>(std::count(cfg.sw_pattern.begin(), cfg.sw_pattern.end(), uint8_t(0)));
        const size_t add_total = n_global * 2u * ((new_total > static_cast<size_t>(n_batch_slots) * old_slot_bytes)
                                                   ? (new_total - static_cast<size_t>(n_batch_slots) * old_slot_bytes) : 0u);
        const size_t soft_cap = static_cast<size_t>(static_cast<double>(ctx.caps().rec_working_set_bytes) * 0.85);
        if (!repacked_entries.empty() && soft_cap > 0 && ctx.total_allocated_bytes() + add_total > soft_cap) {
            evict_repacked_for_uma(ctx.total_allocated_bytes() + add_total - soft_cap);
        }

        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[static_cast<size_t>(l)] != 0) continue; // SWA layers use fixed ring
            MetalBuf nk = ctx.alloc_shared(new_total, false);
            MetalBuf nv = ctx.alloc_shared(new_total, false);
            for (int s = 0; s < n_batch_slots; ++s) {
                if (old_slot_bytes > 0) {
                    std::memcpy(static_cast<uint8_t*>(nk.cpu_ptr) + static_cast<size_t>(s) * new_slot_bytes,
                                static_cast<const uint8_t*>(cache_k[static_cast<size_t>(l)].cpu_ptr) + static_cast<size_t>(s) * old_slot_bytes,
                                old_slot_bytes);
                    std::memcpy(static_cast<uint8_t*>(nv.cpu_ptr) + static_cast<size_t>(s) * new_slot_bytes,
                                static_cast<const uint8_t*>(cache_v[static_cast<size_t>(l)].cpu_ptr) + static_cast<size_t>(s) * old_slot_bytes,
                                old_slot_bytes);
                }
            }
            ctx.free_buf(cache_k[static_cast<size_t>(l)]);
            ctx.free_buf(cache_v[static_cast<size_t>(l)]);
            cache_k[static_cast<size_t>(l)] = nk;
            cache_v[static_cast<size_t>(l)] = nv;
        }
        global_kv_alloc_cap = new_cap;
        rt_info.vram_bytes[0] = ctx.total_allocated_bytes();
    }

    void alloc_workspaces() {
        const size_t T = static_cast<size_t>(max_work_T);
        const size_t H = static_cast<size_t>(cfg.n_embd);
        const size_t I = static_cast<size_t>(cfg.n_ff);
        const size_t Q = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
        const size_t KV = static_cast<size_t>(std::max(cfg.n_kv, df_cfg.enabled ? df_cfg.n_kv : cfg.n_kv)) *
                          static_cast<size_t>(cfg.head_dim);

        tok_ids_buf   = ctx.alloc_shared(T * sizeof(int32_t));
        res_buf       = ctx.alloc_shared(T * H * sizeof(float));
        x_norm_buf    = ctx.alloc_shared(T * H * sizeof(float));
        q_buf         = ctx.alloc_shared(T * Q * sizeof(float));
        k_buf         = ctx.alloc_shared(T * KV * sizeof(float));
        v_buf         = ctx.alloc_shared(T * KV * sizeof(float));
        attn_gate_buf = ctx.alloc_shared(T * Q * sizeof(float));
        attn_out_buf  = ctx.alloc_shared(T * Q * sizeof(float));
        branch_buf    = ctx.alloc_shared(T * H * sizeof(float));
        ffn_g_buf     = ctx.alloc_shared(T * I * sizeof(float));
        ffn_u_buf     = ctx.alloc_shared(T * I * sizeof(float));

        const size_t max_in_dim = std::max(I, df_cfg.enabled ? (df_cfg.target_layers.size() * H) : H);
        x_f16_buf = ctx.alloc_shared((T + 32u) * max_in_dim * sizeof(uint16_t));

        // Gate 254 MiB FP16 weight dequant scratch + 41 MiB Split-K scratch on >= 24 GiB UMA Macs
        if (ctx.caps().phys_mem_bytes >= (24ULL << 30)) {
            max_w_f16_elems = H * I; // 6656 * 19968 = 132,907,008 halves (~253.5 MiB)
            w_f16_buf = ctx.alloc_shared(max_w_f16_elems * sizeof(uint16_t));
            use_mps_prefill = w_f16_buf.valid();
            splitk_floats = 8u * 16u * std::max(I, H) * 2u; // covers 8x16x19968 (~20 MiB) & 4x32x19968
            splitk_buf = ctx.alloc_shared(splitk_floats * sizeof(float));
            if (!splitk_buf.valid()) splitk_floats = 0;
        }

        const size_t sp_rows = static_cast<size_t>(std::max(64, n_batch_slots));
        kv_part_o = ctx.alloc_shared(sp_rows * static_cast<size_t>(cfg.n_head) * kMaxSplits * cfg.head_dim * sizeof(float));
        kv_part_m = ctx.alloc_shared(sp_rows * static_cast<size_t>(cfg.n_head) * kMaxSplits * sizeof(float));
        kv_part_l = ctx.alloc_shared(sp_rows * static_cast<size_t>(cfg.n_head) * kMaxSplits * sizeof(float));

        max_logit_rows = std::max(64, n_batch_slots);
        // +1 row padding guarantees offset + MPSMatrixDescriptor.matrixBytes <= buffer.length on all chunked r0 > 0 writes.
        logits_buf = ctx.alloc_shared((static_cast<size_t>(max_logit_rows) + 1u) * static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        argmax_buf = ctx.alloc_shared(static_cast<size_t>(max_logit_rows) * sizeof(int32_t));

        batch_slots_buf = ctx.alloc_shared(64u * sizeof(int32_t));
        batch_pos_buf   = ctx.alloc_shared(64u * sizeof(int32_t));

        if (df_cfg.enabled) {
            const size_t n_taps = df_cfg.target_layers.size();
            taps_buf     = ctx.alloc_shared(T * n_taps * H * sizeof(float));
            df_ctx_buf   = ctx.alloc_shared((T + 1u) * H * sizeof(float));
            df_x_buf     = ctx.alloc_shared(16u * H * sizeof(float));
            df_norm_buf  = ctx.alloc_shared(16u * H * sizeof(float));
            df_prep_buf  = ctx.alloc_shared(16u * H * sizeof(float));
            df_delta_buf = ctx.alloc_shared(16u * 1664u * sizeof(float));
            df_gate_buf  = ctx.alloc_shared(15u * static_cast<size_t>(df_cfg.selector_rank) * sizeof(float));
            topk_splits  = std::max<uint32_t>(64u, static_cast<uint32_t>((cfg.vocab_size + 4095) / 4096));
            df_part_cands = ctx.alloc_shared(15u * static_cast<size_t>(topk_splits) * 16u * sizeof(DraftCand));
            df_cands      = ctx.alloc_shared(15u * 16u * sizeof(DraftCand));
            df_cand_cnt   = ctx.alloc_shared(16u);
            df_ids_buf    = ctx.alloc_shared(16u * sizeof(int32_t));
        }
    }

    // T=1 field-denormal kernels (#12084 + Q5_K/Q6_K/Q8_0/NVFP4): default-ON on ALL Apple Silicon (M1..M5)
    // verified by load-time hardware probe k_fd_probe (+26%..+44% on M5 Max, +58%..+67% on M1/M2, 0 env vars!).
    // GLIMMER_METAL_FD=0 disables.
    bool probe_fd_gemv() {
        const char* env = std::getenv("GLIMMER_METAL_FD");
        if (env && env[0] == '0') return false;
        constexpr int kN = 1040;
        MetalBuf bits = ctx.alloc_shared(kN * sizeof(uint16_t));
        MetalBuf out = ctx.alloc_shared(kN * sizeof(float), true);
        for (int i = 0; i < kN; ++i) static_cast<uint16_t*>(bits.cpu_ptr)[i] = static_cast<uint16_t>(i);
        ctx.begin_cmd();
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso("k_fd_probe"))];
        [enc setBuffer:MetalCtx::as_buf(bits) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(out) offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(kN, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        ctx.commit_and_wait();
        const float* v = static_cast<const float*>(out.cpu_ptr);
        bool ok = true;
        for (int i = 0; i < kN; ++i) ok &= v[i] == static_cast<float>(i < 1024 ? i : nemochonk::iq::kvalues_iq4nl[i & 15]);
        ctx.free_buf(bits);
        ctx.free_buf(out);
        std::fprintf(stderr, "[glimmer-metal] T=1 field-denormal kernels (apple_family=%d): %s\n",
                     ctx.caps().apple_family, ok ? "on" : "off (GPU probe failed)");
        return ok;
    }

    void repack_iq_weights_on_gpu() {
        const char* env_off = std::getenv("GLIMMER_IQ_REPACK");
        if (env_off && env_off[0] == '0') return;
        if (ctx.caps().phys_mem_bytes < (24ULL << 30)) return;

        // Compact Split-K (RP_* + TILE_Q4K_16/TILE_Q5K_16 + Split-K k_mm_16xN_sb256) beats 2x-bloated TILE_Q8_16
        // on 2/3/4-bit quants while saving 9..19 GiB UMA! For wide 6/8-bit quants (Q6_K/Q8_0, where 2B-aligned
        // superblocks gain more from coalesced 16x64 tiles than the modest +18..52% size delta) on >=64 GiB Macs,
        // and for high-concurrency C>=8 batching on >=48 GiB Macs, use TILE_Q8_16; STRATA_METAL_FQ8=0 disables it (Gate #2).
        const char* fq8_env = std::getenv("STRATA_METAL_FQ8");
        const bool allow_tile_q816 = !(fq8_env && fq8_env[0] == '0');
        const bool prefer_tile_q816_all = allow_tile_q816 &&
                                          (ctx.caps().phys_mem_bytes >= (48ULL << 30)) &&
                                          ((fq8_env && fq8_env[0] == '1') || n_batch_slots >= 8);
        const bool prefer_tile_q816_wide = allow_tile_q816 &&
                                           (ctx.caps().phys_mem_bytes >= (64ULL << 30)) &&
                                           (df_cfg.enabled || n_batch_slots > 1);
        const bool prefer_tile_q4k16 = (df_cfg.enabled || n_batch_slots > 1);

        struct Cand {
            MetalMat* mat = nullptr;
            std::string name;
            int dst_qt = 0;
            uint32_t new_rb = 0;
            size_t new_bytes = 0;
            size_t delta_bytes = 0;
            int priority = 0;
            int kind = 0; // 0 = RP_*, 1 = TILE_Q8_16 (54), 2 = TILE_Q4K_16/TILE_Q5K_16 (56/57)
            bool is_draft = false;
        };
        std::vector<Cand> cands;
        auto consider = [&](MetalMat& m, const std::string& name, int cat_prio, bool is_draft = false) {
            if (!m.buf.valid() || m.n_in <= 0 || m.n_out <= 0) return;
            const size_t orig_b = static_cast<size_t>(m.row_bytes) * static_cast<size_t>(m.n_out);
            if (prefer_tile_q4k16 && metal_supports_tile_q4k16(m.qtype) &&
                (m.n_in & 63) == 0 && (m.n_out & 15) == 0) {
                const int dst_qt = (m.qtype == 13) ? 57 : 56;
                const uint32_t rb = metal_tile_q4k16_row_bytes(dst_qt, m.n_in);
                const size_t nb = static_cast<size_t>(rb) * static_cast<size_t>(m.n_out);
                const size_t delta = (nb > orig_b) ? (nb - orig_b) : 0u;
                cands.push_back(Cand{&m, name, dst_qt, rb, nb, delta, cat_prio + 16, 2, is_draft});
                return;
            }
            const bool want_tile_q8 = prefer_tile_q816_all ||
                                      (prefer_tile_q816_wide && (m.qtype == 8 || m.qtype == 14));
            if (want_tile_q8 && metal_supports_tile_q816(m.qtype) &&
                (m.n_in & 63) == 0 && (m.n_out & 15) == 0) {
                const uint32_t rb = metal_tile_q816_row_bytes(m.n_in);
                const size_t nb = static_cast<size_t>(rb) * static_cast<size_t>(m.n_out);
                const size_t delta = (nb > orig_b) ? (nb - orig_b) : 0u;
                cands.push_back(Cand{&m, name, 54, rb, nb, delta, cat_prio + metal_iq_repack_prio(m.qtype), 1, is_draft});
                return;
            }
            if ((m.n_in & 255) != 0) return;
            const int dst_qt = metal_repack_target_qtype(m.qtype, use_fd_gemv);
            if (dst_qt == 0) return;
            const uint32_t rb = metal_repack_row_bytes(dst_qt, m.n_in);
            if (rb == 0) return;
            const size_t nb = static_cast<size_t>(rb) * static_cast<size_t>(m.n_out);
            const size_t delta = (nb > orig_b) ? (nb - orig_b) : 0u;
            cands.push_back(Cand{&m, name, dst_qt, rb, nb, delta, cat_prio + metal_iq_repack_prio(m.qtype), 0, is_draft});
        };

        for (int l = 0; l < cfg.n_layers; ++l) {
            auto& lw = layers[static_cast<size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            consider(lw.wffn_down, p + "ffn_down.weight", 1100);
            consider(lw.wffn_gate, p + "ffn_gate.weight", 1000);
            consider(lw.wffn_up,   p + "ffn_up.weight",   1000);
            consider(lw.wq,        p + "attn_q.weight",   250);
            consider(lw.wgate,     p + "attn_gate.weight", 250);
            consider(lw.wo,        p + "attn_output.weight", 250);
            consider(lw.wk,        p + "attn_k.weight",   220);
            consider(lw.wv,        p + "attn_v.weight",   220);
        }
        consider(output_weight, "output.weight", 100);
        if (df_cfg.enabled) {
            consider(df_fc, "df.fc.weight", 900, true);
            consider(df_sel_hidden, "df.sel_hidden.weight", 300, true);
            for (int l = 0; l < df_cfg.n_layers; ++l) {
                auto& dl = df_layers[static_cast<size_t>(l)];
                const std::string dp = "df.blk." + std::to_string(l) + ".";
                consider(dl.wffn_down,      dp + "ffn_down.weight",      950, true);
                consider(dl.wffn_gate,      dp + "ffn_gate.weight",      920, true);
                consider(dl.wffn_up,        dp + "ffn_up.weight",        920, true);
                consider(dl.wq,             dp + "attn_q.weight",        400, true);
                consider(dl.wo,             dp + "attn_output.weight",   400, true);
                consider(dl.wk,             dp + "attn_k.weight",        350, true);
                consider(dl.wv,             dp + "attn_v.weight",        350, true);
                consider(dl.attn_conv_proj, dp + "attn_conv_proj.weight", 350, true);
                consider(dl.ffn_conv_proj,  dp + "ffn_conv_proj.weight",  350, true);
            }
        }
        if (cands.empty()) return;

        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.priority > b.priority;
        });

        const size_t max_ws = static_cast<size_t>(static_cast<double>(ctx.caps().rec_working_set_bytes) * 0.78);
        size_t budget = (max_ws > ctx.total_allocated_bytes()) ? (max_ws - ctx.total_allocated_bytes()) : 0u;
        const double t0 = now_sec();

        struct PendingSwap {
            Cand* c;
            MetalBuf dst;
            int old_qt;
            uint32_t old_rb;
            float old_nvfp4_scale;
            size_t old_bytes;
        };
        std::vector<PendingSwap> batch;
        batch.reserve(16);
        int total_repacked = 0;
        int total_tiled_q8 = 0;
        int total_tiled_q4k = 0;
        int total_nvfp4_tiled = 0;
        size_t total_delta = 0;

        auto flush_batch = [&]() {
            if (batch.empty()) return;
            ctx.commit_and_wait();
            for (auto& ps : batch) {
                ctx.free_buf(ps.c->mat->buf);
                ps.c->mat->buf = ps.dst;
                ps.c->mat->qtype = ps.c->dst_qt;
                ps.c->mat->row_bytes = ps.c->new_rb;
                if (ps.old_qt == 40 && ps.c->kind == 1) {
                    ps.c->mat->nvfp4_scale = 1.0f; // already folded into TILE_Q8_16 float2 scales
                    ++total_nvfp4_tiled;
                    ++tel_tile_q816_nvfp4;
                }
                if (!ps.c->is_draft && ps.c->dst_qt != 55) { // evicting RP_Q3K frees next to nothing; draft mats not in target GGUF
                    repacked_entries.push_back(MetalRepackEntry{
                        ps.c->mat, ps.c->name, ps.old_qt, ps.old_rb, ps.old_nvfp4_scale,
                        ps.old_bytes, ps.c->new_bytes, ps.c->priority});
                }
                ++total_repacked;
                if (ps.c->kind == 1) ++total_tiled_q8;
                else if (ps.c->kind == 2) ++total_tiled_q4k;
                total_delta += ps.c->delta_bytes;
            }
            batch.clear();
        };

        for (auto& c : cands) {
            // If TILE_Q8_16 exceeds budget on a medium-RAM Mac, try falling back to compact RP_* for IQ*
            if (c.delta_bytes > budget && c.kind == 1 && (c.mat->n_in & 255) == 0) {
                const int rp_qt = metal_repack_target_qtype(c.mat->qtype, use_fd_gemv);
                if (rp_qt != 0) {
                    const uint32_t rb = metal_repack_row_bytes(rp_qt, c.mat->n_in);
                    const size_t nb = static_cast<size_t>(rb) * static_cast<size_t>(c.mat->n_out);
                    const size_t orig_b = static_cast<size_t>(c.mat->row_bytes) * static_cast<size_t>(c.mat->n_out);
                    const size_t delta = (nb > orig_b) ? (nb - orig_b) : 0u;
                    if (delta <= budget) {
                        c.dst_qt = rp_qt;
                        c.new_rb = rb;
                        c.new_bytes = nb;
                        c.delta_bytes = delta;
                        c.kind = 0;
                    }
                }
            }
            if (c.delta_bytes > budget) continue;
            if (batch.empty()) ctx.begin_cmd();
            MetalBuf dst = ctx.alloc_shared(c.new_bytes, false);
            if (!dst.valid()) {
                flush_batch();
                break;
            }
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            if (c.kind == 2) {
                TileRepackArgs ta{static_cast<uint32_t>(c.mat->n_in), static_cast<uint32_t>(c.mat->n_out),
                                  c.mat->row_bytes, 1.0f};
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_to_tile_q4k16", c.mat->qtype));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(c.mat->buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(dst) offset:0 atIndex:1];
                [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(c.mat->n_out >> 4),
                                                      static_cast<NSUInteger>(c.mat->n_in >> 6), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else if (c.kind == 1) {
                TileRepackArgs ta{static_cast<uint32_t>(c.mat->n_in), static_cast<uint32_t>(c.mat->n_out),
                                  c.mat->row_bytes, c.mat->nvfp4_scale};
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_to_tile_q816", c.mat->qtype));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(c.mat->buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(dst) offset:0 atIndex:1];
                [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(c.mat->n_out >> 4),
                                                      static_cast<NSUInteger>(c.mat->n_in >> 6), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            } else {
                const uint32_t nsb = static_cast<uint32_t>(c.mat->n_out) * static_cast<uint32_t>(c.mat->n_in >> 8);
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_repack_iq_to_rp", c.mat->qtype));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(c.mat->buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(dst) offset:0 atIndex:1];
                [enc setBytes:&nsb length:sizeof(nsb) atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(nsb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            const size_t old_bytes = static_cast<size_t>(c.mat->row_bytes) * static_cast<size_t>(c.mat->n_out);
            batch.push_back(PendingSwap{&c, dst, c.mat->qtype, c.mat->row_bytes, c.mat->nvfp4_scale, old_bytes});
            budget = (budget >= c.delta_bytes) ? (budget - c.delta_bytes) : 0u;
            if (batch.size() >= 16u) flush_batch();
        }
        flush_batch();

        const double dt = now_sec() - t0;
        std::fprintf(stderr,
                     "[glimmer-metal] iq_repack: repacked=%d/%zu mats (tile_q816=%d tile_q4k16=%d nvfp4=%d fq8=%d, +%.2fGiB, %.3fs, mem=%.2fGiB)\n",
                     total_repacked, cands.size(), total_tiled_q8, total_tiled_q4k, total_nvfp4_tiled,
                     allow_tile_q816 ? 1 : 0,
                     static_cast<double>(total_delta) / (1024.0 * 1024.0 * 1024.0),
                     dt,
                     static_cast<double>(ctx.total_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }

    void evict_repacked_for_uma(size_t need_bytes) {
        if (repacked_entries.empty() || target_gguf_path.empty()) return;
        size_t freed = 0u;
        int evicted = 0;
        try {
            auto gm = GgufReader::open(target_gguf_path);
            for (auto it = repacked_entries.end(); it != repacked_entries.begin() && freed < need_bytes; ) {
                --it;
                size_t shard_idx = 0;
                const GgufTensorInfo* ti = gm.find_tensor(it->tensor_name, &shard_idx);
                if (!ti) continue;
                MetalBuf compact = ctx.alloc_shared(it->orig_bytes, false);
                if (!compact.valid()) break;
                gm.read_tensor_slice(shard_idx, *ti, 0, compact.cpu_ptr, it->orig_bytes);
                ctx.free_buf(it->mat->buf);
                it->mat->buf = compact;
                it->mat->qtype = it->orig_qtype;
                it->mat->row_bytes = it->orig_row_bytes;
                it->mat->nvfp4_scale = it->orig_nvfp4_scale;
                if (it->repacked_bytes > it->orig_bytes) freed += (it->repacked_bytes - it->orig_bytes);
                ++evicted;
                it = repacked_entries.erase(it);
            }
        } catch (...) {}
        if (evicted > 0) {
            std::fprintf(stderr, "[glimmer-metal] iq_repack: evicted %d mats (freed %.1fMiB for KV)\n",
                         evicted, static_cast<double>(freed) / (1024.0 * 1024.0));
        }
    }

    void prewarm_pipelines() {
        // Warm standard non-quantized ops
        for (const char* name : {
                 "k_f32_to_f16", "k_rmsnorm", "k_residual_rmsnorm", "k_qk_norm_rope_kv",
                 "k_gqa_splitk_s1", "k_gqa_splitk_s2", "k_flash_attn_prefill",
                 "k_gqa_batched_decode", "k_attn_gate_mul", "k_swiglu_mul",
                 "k_softcap_scale", "k_argmax_rows"}) {
            ctx.get_pso(name);
        }
        ctx.get_pso_fc1("k_gather_embed", tok_embd.qtype);

        // Warm all unique weight qtypes present in loaded model
        std::vector<int> qts;
        auto add_qt = [&](int qt) {
            if (std::find(qts.begin(), qts.end(), qt) == qts.end()) qts.push_back(qt);
        };
        add_qt(output_weight.qtype);
        for (const auto& lw : layers) {
            add_qt(lw.wq.qtype); add_qt(lw.wk.qtype); add_qt(lw.wv.qtype);
            add_qt(lw.wgate.qtype); add_qt(lw.wo.qtype);
            add_qt(lw.wffn_gate.qtype); add_qt(lw.wffn_up.qtype); add_qt(lw.wffn_down.qtype);
            if (lw.wffn_gate.qtype == 54 && lw.wffn_up.qtype == 54) {
                ctx.get_pso_fc3("k_gemv_swiglu_tile_q816", 54, 54, 1);
            } else if ((lw.wffn_gate.qtype == 56 || lw.wffn_gate.qtype == 57) &&
                       (lw.wffn_up.qtype == 56 || lw.wffn_up.qtype == 57)) {
                ctx.get_pso_fc3("k_gemv_swiglu_tile_q4k16", lw.wffn_gate.qtype, lw.wffn_up.qtype, 1);
            } else if (lw.wffn_gate.qtype < 54 && lw.wffn_up.qtype < 54) {
                ctx.get_pso_fc3("k_gemv_swiglu_pair", lw.wffn_gate.qtype, lw.wffn_up.qtype, 1);
            }
            if (!use_fd_gemv) continue;
            for (const MetalMat* m : std::initializer_list<const MetalMat*>{
                     &lw.wq, &lw.wk, &lw.wv, &lw.wgate, &lw.wo, &lw.wffn_down, &output_weight}) {
                const int rows = metal_fd_rows(m->qtype, m->n_in, m->n_out);
                if (rows > 0) ctx.get_pso_fc3("k_gemv_fd", m->qtype, 0, rows);
            }
            if (fd_pair(lw.wffn_gate, lw.wffn_up)) ctx.get_pso_fc3("k_gemv_swiglu_fd", lw.wffn_gate.qtype, lw.wffn_up.qtype, kFdPairRows);
        }
        if (splitk_buf.valid()) ctx.get_pso("k_splitk_reduce");
        if (df_cfg.enabled) {
            for (const char* name : {
                     "k_copy_tap", "k_fill_mask_rows", "k_dflash_conv",
                     "k_dflash_conv_add_rmsnorm", "k_topk16_s1", "k_topk16_s2",
                     "k_dflash_selector_chain15"}) {
                ctx.get_pso(name);
            }
            add_qt(df_fc.qtype);
            add_qt(df_sel_hidden.qtype);
            for (const auto& dl : df_layers) {
                add_qt(dl.wq.qtype); add_qt(dl.wk.qtype); add_qt(dl.wv.qtype); add_qt(dl.wo.qtype);
                add_qt(dl.wffn_gate.qtype); add_qt(dl.wffn_up.qtype); add_qt(dl.wffn_down.qtype);
                add_qt(dl.attn_conv_proj.qtype); add_qt(dl.ffn_conv_proj.qtype);
            }
        }
        for (int qt : qts) {
            if (qt == 54) {
                ctx.get_pso_fc3("k_gemv_tile_q816", 54, 0, 1);
                ctx.get_pso_fc2("k_mm_tile_q816", 54, 8);
                ctx.get_pso_fc2("k_mm_tile_q816", 54, 16);
                ctx.get_pso("k_splitk_reduce");
                if (use_mps_prefill) ctx.get_pso("k_dequant_tile_q816_to_f16");
                continue;
            }
            if (qt == 56 || qt == 57) {
                ctx.get_pso_fc3("k_gemv_tile_q4k16", qt, 0, 1);
                ctx.get_pso_fc2("k_mm_tile_q4k16", qt, 8);
                ctx.get_pso_fc2("k_mm_tile_q4k16", qt, 16);
                ctx.get_pso("k_splitk_reduce");
                if (use_mps_prefill) ctx.get_pso_fc1("k_dequant_tile_q4k16_to_f16", qt);
                continue;
            }
            ctx.get_pso_fc3("k_gemv_quant", qt, 0, 1);
            ctx.get_pso_fc3("k_gemv_quant_nr1", qt, 0, 1);
            ctx.get_pso_fc2("k_mm_16xN_sb256", qt, 8);
            ctx.get_pso_fc2("k_mm_16xN_sb256", qt, 16);
            ctx.get_pso_fc2("k_mm_16xN_sb256", qt, 32);
            ctx.get_pso_fc2("k_mm_8xN_bs", qt, 16);
            if (use_mps_prefill) {
                ctx.get_pso_fc1("k_dequant_to_f16", qt);
            }
        }
    }

    // ---- Low-level Metal Kernel Encoders ----

    MPSMatrixMultiplication* get_mps_mm(int T, int N, int K) {
        const uint64_t key = (static_cast<uint64_t>(T) << 42) |
                             (static_cast<uint64_t>(N) << 21) |
                             static_cast<uint64_t>(K);
        auto it = mps_mm_cache.find(key);
        if (it != mps_mm_cache.end()) return it->second;
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:ctx.device()
            transposeLeft:NO
            transposeRight:YES
            resultRows:static_cast<NSUInteger>(T)
            resultColumns:static_cast<NSUInteger>(N)
            interiorColumns:static_cast<NSUInteger>(K)
            alpha:1.0
            beta:0.0];
        mps_mm_cache[key] = mm;
        return mm;
    }

    void enc_x_to_f16(const MetalBuf& X, size_t x_byte_off, int n_in, int T, int T_pad) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_f32_to_f16"));
        F32ToF16Args fa{static_cast<uint32_t>(n_in), static_cast<uint32_t>(T),
                        static_cast<uint32_t>(T_pad), static_cast<uint32_t>(n_in)};
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 atIndex:1];
        [enc setBytes:&fa length:sizeof(fa) atIndex:2];
        const NSUInteger total4 = static_cast<NSUInteger>(T_pad) * static_cast<NSUInteger>(n_in >> 2);
        [enc dispatchThreads:MTLSizeMake(total4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_project(const MetalMat& W, const MetalBuf& X, size_t x_byte_off,
                     const MetalBuf& Y, size_t y_byte_off, int T,
                     bool force_mm = false, bool reuse_x_f16 = false, const char* prof_tag = nullptr) {
        const bool do_prof = prof_ops && !prof_ops_done && prof_tag != nullptr && T >= 8 && T <= 64;
        double prof_t0 = 0.0;
        if (do_prof) {
            ctx.commit_and_wait();
            ctx.begin_cmd();
            prof_t0 = now_sec();
        }
        auto prof_finish = [&]() {
            if (!do_prof) return;
            ctx.commit_and_wait();
            const double dt_ms = (now_sec() - prof_t0) * 1000.0;
            const double gb = (static_cast<double>(W.row_bytes) * static_cast<double>(W.n_out)) / 1e9;
            auto& c = prof_cat[prof_tag]; c.ms += dt_ms; c.gb += gb; c.calls += 1;
            auto& q = prof_qt[W.qtype];   q.ms += dt_ms; q.gb += gb; q.calls += 1;
            ctx.begin_cmd();
        };
        MatArgs a{};
        a.n_in = static_cast<uint32_t>(W.n_in);
        a.n_out = static_cast<uint32_t>(W.n_out);
        a.n_tok = static_cast<uint32_t>(T);
        a.row_bytes = W.row_bytes;
        a.x_stride = static_cast<uint32_t>(W.n_in);
        a.y_stride = static_cast<uint32_t>(W.n_out);
        a.scale = W.nvfp4_scale;
        a.pad = 0;

        if (W.qtype == 54) {
            ++tel_tile_q816;
            if (!force_mm && T >= 1 && T <= 4) {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_tile_q816", 54, 0, T));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W.n_out >> 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                prof_finish();
                return;
            }
            const int T_pad = (T + 31) & ~31;
            if (!reuse_x_f16) {
                enc_x_to_f16(X, x_byte_off, W.n_in, T, T_pad);
            }
            if (use_mps_prefill && T >= 48 && W.n_out >= 1024) {
                ++tel_mps_prefill;
                const int max_chunk_rows = std::max<int>(64, static_cast<int>((max_w_f16_elems / static_cast<size_t>(W.n_in)) & ~size_t(63u)));
                id<MTLComputePipelineState> deq_pso = MetalCtx::as_pso(ctx.get_pso("k_dequant_tile_q816_to_f16"));
                MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                                columns:static_cast<NSUInteger>(W.n_in)
                                                                               rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 descriptor:dX];
                for (int r0 = 0; r0 < W.n_out; r0 += max_chunk_rows) {
                    const int cn = std::min(max_chunk_rows, W.n_out - r0);
                    id<MTLComputeCommandEncoder> enc = ctx.encoder();
                    DeqF16Args da{static_cast<uint32_t>(W.n_in), static_cast<uint32_t>(cn),
                                  static_cast<uint32_t>(r0), W.row_bytes, W.nvfp4_scale, 0u};
                    [enc setComputePipelineState:deq_pso];
                    [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                    [enc setBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 atIndex:1];
                    [enc setBytes:&da length:sizeof(da) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cn >> 4),
                                                          static_cast<NSUInteger>(W.n_in >> 6), 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    ctx.end_encoder();
                    MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(cn)
                                                                                    columns:static_cast<NSUInteger>(W.n_in)
                                                                                   rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                                   dataType:MPSDataTypeFloat16];
                    MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 descriptor:dW];
                    MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                                    columns:static_cast<NSUInteger>(cn)
                                                                                   rowBytes:static_cast<NSUInteger>(W.n_out) * 4u
                                                                                   dataType:MPSDataTypeFloat32];
                    MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(Y)
                                                               offset:y_byte_off + static_cast<size_t>(r0) * sizeof(float)
                                                           descriptor:dY];
                    MPSMatrixMultiplication* mm = get_mps_mm(T, cn, W.n_in);
                    [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
                }
                prof_finish();
                return;
            }
            const int bn = (T <= 8) ? 8 : 16;
            uint32_t n_splits = 1u;
            const uint32_t n_kt = static_cast<uint32_t>(W.n_in >> 6);
            if (splitk_buf.valid() && splitk_floats > 0u) {
                if (T <= 16) {
                    if (W.n_out <= 512) n_splits = 8u;
                    else if (W.n_out <= 8192) n_splits = 4u;
                    else if (W.n_out <= 24576) n_splits = 2u;
                } else if (T <= 32) {
                    if (W.n_out <= 512) n_splits = 4u;
                    else if (W.n_out <= 8192) n_splits = 2u;
                } else {
                    if (W.n_out <= 512) n_splits = 2u;
                }
                const size_t total_out = static_cast<size_t>(T) * static_cast<size_t>(W.n_out);
                while (n_splits > 1u &&
                       (n_kt < n_splits * 4u || static_cast<size_t>(n_splits) * total_out > splitk_floats)) {
                    n_splits >>= 1;
                }
            }
            a.pad = n_splits;
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_tile_q816", 54, bn));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(n_splits > 1u ? splitk_buf : Y)
                    offset:(n_splits > 1u ? 0u : y_byte_off) atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            const NSUInteger tg_bytes = static_cast<NSUInteger>(16 + bn) * 72u * sizeof(uint16_t);
            [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
            const NSUInteger gx = static_cast<NSUInteger>(W.n_out >> 4);
            const NSUInteger gy = static_cast<NSUInteger>((T + bn - 1) / bn);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (n_splits > 1u) {
                const uint32_t total_out = static_cast<uint32_t>(T) * static_cast<uint32_t>(W.n_out);
                SplitKReduceArgs ra{total_out, n_splits, static_cast<uint32_t>(W.n_out), static_cast<uint32_t>(W.n_out)};
                id<MTLComputePipelineState> rpso = MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"));
                [enc setComputePipelineState:rpso];
                [enc setBuffer:MetalCtx::as_buf(splitk_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:1];
                [enc setBytes:&ra length:sizeof(ra) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_out + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            prof_finish();
            return;
        }

        if (W.qtype == 56 || W.qtype == 57) {
            if (W.qtype == 56) ++tel_tile_q4k16; else ++tel_tile_q5k16;
            if (!force_mm && T >= 1 && T <= 4) {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_tile_q4k16", W.qtype, 0, T));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(W.n_out >> 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                prof_finish();
                return;
            }
            const int T_pad = (T + 31) & ~31;
            if (!reuse_x_f16) {
                enc_x_to_f16(X, x_byte_off, W.n_in, T, T_pad);
            }
            if (use_mps_prefill && T >= 48 && W.n_out >= 1024) {
                ++tel_mps_prefill;
                const int max_chunk_rows = std::max<int>(64, static_cast<int>((max_w_f16_elems / static_cast<size_t>(W.n_in)) & ~size_t(63u)));
                id<MTLComputePipelineState> deq_pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_tile_q4k16_to_f16", W.qtype));
                MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                                columns:static_cast<NSUInteger>(W.n_in)
                                                                               rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 descriptor:dX];
                for (int r0 = 0; r0 < W.n_out; r0 += max_chunk_rows) {
                    const int cn = std::min(max_chunk_rows, W.n_out - r0);
                    id<MTLComputeCommandEncoder> enc = ctx.encoder();
                    DeqF16Args da{static_cast<uint32_t>(W.n_in), static_cast<uint32_t>(cn),
                                  static_cast<uint32_t>(r0), W.row_bytes, 1.0f, 0u};
                    [enc setComputePipelineState:deq_pso];
                    [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                    [enc setBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 atIndex:1];
                    [enc setBytes:&da length:sizeof(da) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cn >> 4),
                                                          static_cast<NSUInteger>(W.n_in >> 6), 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    ctx.end_encoder();
                    MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(cn)
                                                                                    columns:static_cast<NSUInteger>(W.n_in)
                                                                                   rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                                   dataType:MPSDataTypeFloat16];
                    MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 descriptor:dW];
                    MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                                    columns:static_cast<NSUInteger>(cn)
                                                                                   rowBytes:static_cast<NSUInteger>(W.n_out) * 4u
                                                                                   dataType:MPSDataTypeFloat32];
                    MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(Y)
                                                               offset:y_byte_off + static_cast<size_t>(r0) * sizeof(float)
                                                           descriptor:dY];
                    MPSMatrixMultiplication* mm = get_mps_mm(T, cn, W.n_in);
                    [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
                }
                prof_finish();
                return;
            }
            const int bn = (T <= 8) ? 8 : 16;
            uint32_t n_splits = 1u;
            const uint32_t n_kt = static_cast<uint32_t>(W.n_in >> 6);
            if (splitk_buf.valid() && splitk_floats > 0u) {
                if (T <= 16) {
                    if (W.n_out <= 512) n_splits = 8u;
                    else if (W.n_out <= 8192) n_splits = 4u;
                    else if (W.n_out <= 24576) n_splits = 2u;
                } else if (T <= 32) {
                    if (W.n_out <= 512) n_splits = 4u;
                    else if (W.n_out <= 8192) n_splits = 2u;
                } else {
                    if (W.n_out <= 512) n_splits = 2u;
                }
                const size_t total_out = static_cast<size_t>(T) * static_cast<size_t>(W.n_out);
                while (n_splits > 1u &&
                       (n_kt < n_splits * 4u || static_cast<size_t>(n_splits) * total_out > splitk_floats)) {
                    n_splits >>= 1;
                }
            }
            a.pad = n_splits;
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_tile_q4k16", W.qtype, bn));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(n_splits > 1u ? splitk_buf : Y)
                    offset:(n_splits > 1u ? 0u : y_byte_off) atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            const NSUInteger tg_bytes = static_cast<NSUInteger>(16 + bn) * 72u * sizeof(uint16_t);
            [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
            const NSUInteger gx = static_cast<NSUInteger>(W.n_out >> 4);
            const NSUInteger gy = static_cast<NSUInteger>((T + bn - 1) / bn);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (n_splits > 1u) {
                const uint32_t total_out = static_cast<uint32_t>(T) * static_cast<uint32_t>(W.n_out);
                SplitKReduceArgs ra{total_out, n_splits, static_cast<uint32_t>(W.n_out), static_cast<uint32_t>(W.n_out)};
                id<MTLComputePipelineState> rpso = MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"));
                [enc setComputePipelineState:rpso];
                [enc setBuffer:MetalCtx::as_buf(splitk_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:1];
                [enc setBytes:&ra length:sizeof(ra) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_out + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            prof_finish();
            return;
        }

        const int fd_rows = (use_fd_gemv && !force_mm && T == 1) ? metal_fd_rows(W.qtype, W.n_in, W.n_out) : 0;
        if (fd_rows > 0) {
            ++tel_fd_gemv;
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            [enc setComputePipelineState:MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_fd", W.qtype, 0, fd_rows))];
            [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            dispatch_fd(enc, W.n_out, fd_rows);
            return;
        }

        if (!force_mm && T >= 1 && T <= 4) {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            const size_t tgiq = tg_iq_bytes(W.qtype);
            if (W.n_out <= 512) {
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_quant_nr1", W.qtype, 0, T));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
                [enc setThreadgroupMemoryLength:tgiq atIndex:0];
                const NSUInteger gx = static_cast<NSUInteger>((W.n_out + 1) / 2);
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc3("k_gemv_quant", W.qtype, 0, T));
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(X) offset:x_byte_off atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
                [enc setThreadgroupMemoryLength:tgiq atIndex:0];
                const NSUInteger gx = static_cast<NSUInteger>((W.n_out + 7) / 8);
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }

        // Convert X -> zero-padded FP16 once (reusable across Q/K/V/Gate and FFN Gate/Up!)
        const int T_pad = (T + 31) & ~31;
        if (!reuse_x_f16) {
            enc_x_to_f16(X, x_byte_off, W.n_in, T, T_pad);
        }

        // High-T Prefill & Wide-64 / C64 (T >= 48): 455+ GB/s dequant_to_f16 + 58 TFLOPS MPSMatrixMultiplication!
        if (use_mps_prefill && T >= 48 && W.n_out >= 1024) {
            ++tel_mps_prefill;
            const int max_chunk_rows = std::max<int>(64, static_cast<int>((max_w_f16_elems / static_cast<size_t>(W.n_in)) & ~size_t(63u)));
            id<MTLComputePipelineState> deq_pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_dequant_to_f16", W.qtype));
            const size_t tgiq = tg_iq_bytes(W.qtype);

            MPSMatrixDescriptor* dX = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                            columns:static_cast<NSUInteger>(W.n_in)
                                                                           rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrix* mX = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 descriptor:dX];

            for (int r0 = 0; r0 < W.n_out; r0 += max_chunk_rows) {
                const int cn = std::min(max_chunk_rows, W.n_out - r0);
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                DeqF16Args da{static_cast<uint32_t>(W.n_in), static_cast<uint32_t>(cn),
                              static_cast<uint32_t>(r0), W.row_bytes, W.nvfp4_scale, 0u};
                [enc setComputePipelineState:deq_pso];
                [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 atIndex:1];
                [enc setBytes:&da length:sizeof(da) atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:3];
                [enc setThreadgroupMemoryLength:tgiq atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((cn + 7) / 8), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                ctx.end_encoder();
                MPSMatrixDescriptor* dW = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(cn)
                                                                                columns:static_cast<NSUInteger>(W.n_in)
                                                                               rowBytes:static_cast<NSUInteger>(W.n_in) * 2u
                                                                               dataType:MPSDataTypeFloat16];
                MPSMatrix* mW = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(w_f16_buf) offset:0 descriptor:dW];
                MPSMatrixDescriptor* dY = [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(T)
                                                                                columns:static_cast<NSUInteger>(cn)
                                                                               rowBytes:static_cast<NSUInteger>(W.n_out) * 4u
                                                                               dataType:MPSDataTypeFloat32];
                MPSMatrix* mY = [[MPSMatrix alloc] initWithBuffer:MetalCtx::as_buf(Y)
                                                           offset:y_byte_off + static_cast<size_t>(r0) * sizeof(float)
                                                       descriptor:dY];
                MPSMatrixMultiplication* mm = get_mps_mm(T, cn, W.n_in);
                [mm encodeToCommandBuffer:ctx.command_buffer() leftMatrix:mX rightMatrix:mW resultMatrix:mY];
            }
            return;
        }

        // 1-SG Zero-TG-Barrier Split-K FP16-Magic MMA (k_mm_16xN_sb256 / k_mm_8xN_bs) for T=1..47!
        const int bn = (T <= 8) ? 8 : ((T <= 16) ? 16 : 32);
        const bool narrow = (W.n_out <= 512);
        uint32_t n_splits = 1u;
        const uint32_t n_kb = static_cast<uint32_t>(narrow ? (W.n_in >> 6) : (W.n_in >> 5));
        const uint32_t min_kb_per_split = narrow ? 2u : 4u;
        if (splitk_buf.valid() && splitk_floats > 0u) {
            if (T <= 16) {
                if (W.n_out <= 512) n_splits = 8u;
                else if (W.n_out <= 8192) n_splits = 4u;
                else if (W.n_out <= 24576) n_splits = 2u;
            } else if (T <= 32) {
                if (W.n_out <= 512) n_splits = 4u;
                else if (W.n_out <= 8192) n_splits = 2u;
            } else {
                if (W.n_out <= 512) n_splits = 2u;
            }
            const size_t total_out = static_cast<size_t>(T) * static_cast<size_t>(W.n_out);
            while (n_splits > 1u &&
                   (n_kb < n_splits * min_kb_per_split || static_cast<size_t>(n_splits) * total_out > splitk_floats)) {
                n_splits >>= 1;
            }
        }
        a.pad = n_splits;
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        if (narrow) {
            const int bm = 8;
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_8xN_bs", W.qtype, bn));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(n_splits > 1u ? splitk_buf : Y)
                    offset:(n_splits > 1u ? 0u : y_byte_off) atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bm + bn) * 72u * sizeof(uint16_t) atIndex:0];
            const NSUInteger gx = static_cast<NSUInteger>((W.n_out + bm - 1) / bm);
            const NSUInteger gy = static_cast<NSUInteger>((T + bn - 1) / bn);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            const int bm = 16;
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc2("k_mm_16xN_sb256", W.qtype, bn));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(W.buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(x_f16_buf) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(n_splits > 1u ? splitk_buf : Y)
                    offset:(n_splits > 1u ? 0u : y_byte_off) atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
            const NSUInteger tg_bytes = static_cast<NSUInteger>(bm + bn) * 40u * sizeof(uint16_t);
            [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
            const NSUInteger gx = static_cast<NSUInteger>((W.n_out + bm - 1) / bm);
            const NSUInteger gy = static_cast<NSUInteger>((T + bn - 1) / bn);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, n_splits) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        if (n_splits > 1u) {
            ++tel_raw_splitk;
            const uint32_t total_out = static_cast<uint32_t>(T) * static_cast<uint32_t>(W.n_out);
            SplitKReduceArgs ra{total_out, n_splits, static_cast<uint32_t>(W.n_out), static_cast<uint32_t>(W.n_out)};
            id<MTLComputePipelineState> rpso = MetalCtx::as_pso(ctx.get_pso("k_splitk_reduce"));
            [enc setComputePipelineState:rpso];
            [enc setBuffer:MetalCtx::as_buf(splitk_buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(Y) offset:y_byte_off atIndex:1];
            [enc setBytes:&ra length:sizeof(ra) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((total_out + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        prof_finish();
    }

    static void dispatch_fd(id<MTLComputeCommandEncoder> enc, int n_out, int rows) {
        const int tg_rows = rows * kFdSimdgroups;
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>((n_out + tg_rows - 1) / tg_rows), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kFdSimdgroups * 32, 1, 1)];
    }

    bool fd_pair(const MetalMat& Wg, const MetalMat& Wu) const {
        return use_fd_gemv && metal_fd_rows(Wg.qtype, Wg.n_in, Wg.n_out) > 0 && metal_fd_rows(Wu.qtype, Wu.n_in, Wu.n_out) > 0;
    }

    void enc_swiglu_tile_gemv(const MetalMat& Wg, const MetalMat& Wu,
                              const MetalBuf& X, const MetalBuf& Y, int T) {
        ++tel_swiglu_tile;
        const bool is_q8 = (Wg.qtype == 54 && Wu.qtype == 54);
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(
            ctx.get_pso_fc3(is_q8 ? "k_gemv_swiglu_tile_q816" : "k_gemv_swiglu_tile_q4k16", Wg.qtype, Wu.qtype, T));
        SwigluMatArgs a{};
        a.n_in = static_cast<uint32_t>(Wg.n_in);
        a.n_out = static_cast<uint32_t>(Wg.n_out);
        a.n_tok = static_cast<uint32_t>(T);
        a.rb_gate = Wg.row_bytes;
        a.rb_up = Wu.row_bytes;
        a.x_stride = static_cast<uint32_t>(Wg.n_in);
        a.y_stride = static_cast<uint32_t>(Wg.n_out);
        a.scale_gate = Wg.nvfp4_scale;
        a.scale_up = Wu.nvfp4_scale;
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(Wg.buf) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(Wu.buf) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(X) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(Y) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(Wg.n_out >> 4), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    void enc_swiglu_pair_gemv(const MetalMat& Wg, const MetalMat& Wu,
                              const MetalBuf& X, const MetalBuf& Y, int T) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        const bool fd = T == 1 && fd_pair(Wg, Wu);
        if (fd) ++tel_fd_gemv;
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(
            fd ? ctx.get_pso_fc3("k_gemv_swiglu_fd", Wg.qtype, Wu.qtype, kFdPairRows)
               : ctx.get_pso_fc3("k_gemv_swiglu_pair", Wg.qtype, Wu.qtype, T));
        SwigluMatArgs a{};
        a.n_in = static_cast<uint32_t>(Wg.n_in);
        a.n_out = static_cast<uint32_t>(Wg.n_out);
        a.n_tok = static_cast<uint32_t>(T);
        a.rb_gate = Wg.row_bytes;
        a.rb_up = Wu.row_bytes;
        a.x_stride = static_cast<uint32_t>(Wg.n_in);
        a.y_stride = static_cast<uint32_t>(Wg.n_out);
        a.scale_gate = Wg.nvfp4_scale;
        a.scale_up = Wu.nvfp4_scale;
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(Wg.buf) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(Wu.buf) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(X) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(Y) offset:0 atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        if (fd) {
            dispatch_fd(enc, Wg.n_out, kFdPairRows);
            return;
        }
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:5];
        [enc setThreadgroupMemoryLength:tg_iq_bytes(Wg.qtype) atIndex:0];
        const NSUInteger gx = static_cast<NSUInteger>((Wg.n_out + 3) / 4);
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void enc_gather_embed(const MetalBuf& ids, const MetalBuf& dst, int T, bool rms_norm, float eps) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso_fc1("k_gather_embed", tok_embd.qtype));
        EmbedArgs a{};
        a.n_embd = static_cast<uint32_t>(cfg.n_embd);
        a.vocab_size = static_cast<uint32_t>(cfg.vocab_size);
        a.row_bytes = tok_embd.row_bytes;
        a.rms_norm = rms_norm ? 1u : 0u;
        a.eps = eps;
        a.nvfp4_scale = tok_embd.nvfp4_scale;
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(tok_embd.buf) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(ids) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(dst) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(ctx.iq_tables_buf()) offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_rmsnorm(const MetalBuf& x, const MetalBuf& w, const MetalBuf& y, int T, int H, float eps) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_rmsnorm"));
        RmsNormArgs a{static_cast<uint32_t>(H), eps};
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(x) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(w) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(y) offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_residual_rmsnorm(const MetalBuf& res, const MetalBuf& branch,
                              const MetalBuf& post_w, const MetalBuf& next_w,
                              const MetalBuf& out_norm, int T, int H,
                              float post_eps, float pre_eps, bool do_next_norm) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_residual_rmsnorm"));
        ResRmsNormArgs a{static_cast<uint32_t>(H), post_eps, pre_eps, do_next_norm ? 1u : 0u};
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(res) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(branch) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(post_w) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(next_w) offset:0 atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(out_norm) offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof(a) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(T), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_qk_norm_rope_kv(const MetalBuf& q, const MetalBuf& k, const MetalBuf& v,
                             const MetalBuf& q_norm, const MetalBuf& k_norm,
                             const MetalBuf& ck, const MetalBuf& cv,
                             int pos0, int T, int n_head, int n_kv, int head_dim,
                             float eps, float rope_base, bool use_rope, int kv_cap,
                             bool interleaved, bool has_q, bool kv_is_q8,
                             uint32_t slot_stride_tok = 0) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_qk_norm_rope_kv"));
        QkRopeArgs a{};
        a.pos0 = pos0;
        a.n_head = static_cast<uint32_t>(n_head);
        a.n_kv = static_cast<uint32_t>(n_kv);
        a.head_dim = static_cast<uint32_t>(head_dim);
        a.eps = eps;
        a.rope_base = rope_base;
        a.use_rope = use_rope ? 1u : 0u;
        a.kv_cap = kv_cap;
        a.interleaved = interleaved ? 1u : 0u;
        a.has_q = has_q ? 1u : 0u;
        a.kv_is_q8 = kv_is_q8 ? 1u : 0u;
        a.slot_stride_tok = slot_stride_tok;

        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(q) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(k) offset:0 atIndex:1];
        [enc setBuffer:MetalCtx::as_buf(v) offset:0 atIndex:2];
        [enc setBuffer:MetalCtx::as_buf(q_norm) offset:0 atIndex:3];
        [enc setBuffer:MetalCtx::as_buf(k_norm) offset:0 atIndex:4];
        [enc setBuffer:MetalCtx::as_buf(ck) offset:0 atIndex:5];
        [enc setBuffer:MetalCtx::as_buf(cv) offset:0 atIndex:6];
        [enc setBuffer:MetalCtx::as_buf(batch_slots_buf) offset:0 atIndex:7];
        [enc setBuffer:MetalCtx::as_buf(batch_pos_buf) offset:0 atIndex:8];
        [enc setBytes:&a length:sizeof(a) atIndex:9];
        const NSUInteger gx = static_cast<NSUInteger>(has_q ? (n_head + n_kv) : n_kv);
        [enc dispatchThreadgroups:MTLSizeMake(gx, static_cast<NSUInteger>(T), 1)
            threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(head_dim / 2), 1, 1)];
    }

    void enc_attention(const MetalBuf& q, const MetalBuf& ck, const MetalBuf& cv,
                       const MetalBuf& out, int pos0, int T, int n_head, int n_kv,
                       int head_dim, int sw_win, int kv_cap, bool causal,
                       float scale, bool kv_is_q8, size_t ck_off = 0, size_t cv_off = 0) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        AttnArgs a{};
        a.pos0 = pos0;
        a.T = static_cast<uint32_t>(T);
        a.n_head = static_cast<uint32_t>(n_head);
        a.n_kv = static_cast<uint32_t>(n_kv);
        a.head_dim = static_cast<uint32_t>(head_dim);
        a.sw_win = sw_win;
        a.kv_cap = kv_cap;
        a.causal = causal ? 1u : 0u;
        a.scale = scale;
        a.kv_is_q8 = kv_is_q8 ? 1u : 0u;

        // Tiled FlashAttention for prefill (T >= 32) or short-context T >= 16;
        // Split-K FlashDecoding for T < 16 or long-context DFlash-2 verify (saturates all 40 cores even at 128K!)
        const int kv_len = causal ? (pos0 + T) : pos0;
        const int eff_kv = (sw_win > 0) ? std::min(kv_len, sw_win) : kv_len;
        if ((T >= 32 || (T >= 16 && eff_kv <= 2048)) && (n_head % 4) == 0) {
            a.n_splits = 1;
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_flash_attn_prefill"));
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(q) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(ck) offset:ck_off atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(cv) offset:cv_off atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(out) offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            const NSUInteger gx = static_cast<NSUInteger>(n_head / 4);
            const NSUInteger gy = static_cast<NSUInteger>((T + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            uint32_t n_sp = 1;
            if (eff_kv >= 8192)      n_sp = (T == 1) ? 32 : std::max<uint32_t>(4u, std::min<uint32_t>(16u, 64u / static_cast<uint32_t>(T)));
            else if (eff_kv >= 2048) n_sp = (T == 1) ? 16 : std::max<uint32_t>(2u, std::min<uint32_t>(8u, 32u / static_cast<uint32_t>(T)));
            else if (eff_kv >= 512)  n_sp = (T == 1) ? 8 : 2;
            else if (eff_kv >= 128)  n_sp = (T == 1) ? 4 : 1;
            a.n_splits = std::min<uint32_t>(n_sp, kMaxSplits);

            id<MTLComputePipelineState> pso1 = MetalCtx::as_pso(ctx.get_pso("k_gqa_splitk_s1"));
            [enc setComputePipelineState:pso1];
            [enc setBuffer:MetalCtx::as_buf(q) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(ck) offset:ck_off atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(cv) offset:cv_off atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(kv_part_o) offset:0 atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(kv_part_m) offset:0 atIndex:4];
            [enc setBuffer:MetalCtx::as_buf(kv_part_l) offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head), static_cast<NSUInteger>(T), a.n_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            id<MTLComputePipelineState> pso2 = MetalCtx::as_pso(ctx.get_pso("k_gqa_splitk_s2"));
            [enc setComputePipelineState:pso2];
            [enc setBuffer:MetalCtx::as_buf(kv_part_o) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(kv_part_m) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(kv_part_l) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(out) offset:0 atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_head), static_cast<NSUInteger>(T), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }

    void enc_attn_gate_mul(const MetalBuf& out, const MetalBuf& gate, int total) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_attn_gate_mul"));
        const uint32_t n4 = static_cast<uint32_t>(total >> 2);
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(out) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(gate) offset:0 atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_swiglu_mul(const MetalBuf& gate_io, const MetalBuf& up, int total) {
        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_swiglu_mul"));
        const uint32_t n4 = static_cast<uint32_t>(total >> 2);
        [enc setComputePipelineState:pso];
        [enc setBuffer:MetalCtx::as_buf(gate_io) offset:0 atIndex:0];
        [enc setBuffer:MetalCtx::as_buf(up) offset:0 atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void enc_emit_target_logits(int T, LogitMode mode, bool force_mm = false) {
        if (mode == LogitMode::None) return;
        const bool last_only = (mode == LogitMode::LastRaw || mode == LogitMode::LastGreedyArgmax);
        const bool greedy_only = (mode == LogitMode::LastGreedyArgmax || mode == LogitMode::AllGreedyArgmax);
        const int rows = last_only ? 1 : T;
        const size_t x_off = last_only ? (static_cast<size_t>(T - 1) * static_cast<size_t>(cfg.n_embd) * sizeof(float)) : 0u;

        enc_project(output_weight, x_norm_buf, x_off, logits_buf, 0, rows, force_mm, false, "lm_head");

        id<MTLComputeCommandEncoder> enc = ctx.encoder();
        if (greedy_only) {
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_argmax_rows"));
            ArgmaxArgs a{static_cast<uint32_t>(cfg.vocab_size), cfg.logit_scale, cfg.logit_softcap, 1u};
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(logits_buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(argmax_buf) offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_softcap_scale"));
            const uint32_t total = static_cast<uint32_t>(rows) * static_cast<uint32_t>(cfg.vocab_size);
            SoftcapArgs a{total, cfg.logit_scale, cfg.logit_softcap};
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(logits_buf) offset:0 atIndex:0];
            [enc setBytes:&a length:sizeof(a) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((total + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // ---- Target Forward Pass (Solo Slot `slot_id`, T = 1..prefill_chunk) ----

    void forward_target_body_slot(int slot_id, int T, int pos0, LogitMode logit_mode,
                                  bool capture_taps, bool force_mm = false) {
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool compute_logits = (logit_mode != LogitMode::None);

        enc_rmsnorm(res_buf, layers[0].attn_norm, x_norm_buf, T, H, cfg.rms_eps);

        int tap_idx = 0;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            const bool use_rope = (cfg.sw_pattern[static_cast<size_t>(l)] != 0);
            const int sw_win = use_rope ? cfg.sliding_window : 0;
            const int kv_cap = use_rope ? swa_ring_cap : 0;
            const bool kv_q8 = use_rope ? swa_kv_q8 : global_kv_q8;
            const size_t slot_stride_tok = static_cast<size_t>(use_rope ? swa_ring_cap : global_kv_alloc_cap);
            const size_t slot_byte_off = static_cast<size_t>(slot_id) * slot_stride_tok *
                                         kv_token_bytes(cfg.n_kv, cfg.head_dim, kv_q8);

            const bool last_layer = (l == cfg.n_layers - 1);
            const bool is_tap_layer = capture_taps && df_cfg.enabled &&
                                      tap_idx < static_cast<int>(df_cfg.target_layers.size()) &&
                                      (l + 1) == df_cfg.target_layers[static_cast<size_t>(tap_idx)];

            // Skip unread final-layer attention output & FFN on non-final prefill chunks
            if (last_layer && !compute_logits && !is_tap_layer) {
                enc_project(lw.wk, x_norm_buf, 0, k_buf, 0, T, force_mm);
                enc_project(lw.wv, x_norm_buf, 0, v_buf, 0, T, force_mm);
                {
                    id<MTLComputeCommandEncoder> enc = ctx.encoder();
                    id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_qk_norm_rope_kv"));
                    QkRopeArgs a{};
                    a.pos0 = pos0;
                    a.n_head = static_cast<uint32_t>(cfg.n_head);
                    a.n_kv = static_cast<uint32_t>(cfg.n_kv);
                    a.head_dim = static_cast<uint32_t>(cfg.head_dim);
                    a.eps = cfg.rms_eps;
                    a.rope_base = cfg.rope_base;
                    a.use_rope = use_rope ? 1u : 0u;
                    a.kv_cap = kv_cap;
                    a.interleaved = 1u;
                    a.has_q = 0u;
                    a.kv_is_q8 = kv_q8 ? 1u : 0u;
                    a.slot_stride_tok = 0u;
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:MetalCtx::as_buf(q_buf) offset:0 atIndex:0];
                    [enc setBuffer:MetalCtx::as_buf(k_buf) offset:0 atIndex:1];
                    [enc setBuffer:MetalCtx::as_buf(v_buf) offset:0 atIndex:2];
                    [enc setBuffer:MetalCtx::as_buf(lw.q_norm) offset:0 atIndex:3];
                    [enc setBuffer:MetalCtx::as_buf(lw.k_norm) offset:0 atIndex:4];
                    [enc setBuffer:MetalCtx::as_buf(cache_k[static_cast<size_t>(l)]) offset:slot_byte_off atIndex:5];
                    [enc setBuffer:MetalCtx::as_buf(cache_v[static_cast<size_t>(l)]) offset:slot_byte_off atIndex:6];
                    [enc setBuffer:MetalCtx::as_buf(batch_slots_buf) offset:0 atIndex:7];
                    [enc setBuffer:MetalCtx::as_buf(batch_pos_buf) offset:0 atIndex:8];
                    [enc setBytes:&a length:sizeof(a) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cfg.n_kv), static_cast<NSUInteger>(T), 1)
                        threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(cfg.head_dim / 2), 1, 1)];
                }
                break;
            }

            // Q, K, V, Attention Gate projections (convert x_norm_buf -> x_f16_buf once!)
            enc_project(lw.wq, x_norm_buf, 0, q_buf, 0, T, force_mm, false, "wq");
            enc_project(lw.wk, x_norm_buf, 0, k_buf, 0, T, force_mm, true, "wk");
            enc_project(lw.wv, x_norm_buf, 0, v_buf, 0, T, force_mm, true, "wv");
            enc_project(lw.wgate, x_norm_buf, 0, attn_gate_buf, 0, T, force_mm, true, "wgate");

            // QK-Norm + Interleaved RoPE + KV Cache Write (note: for slot_id > 0, offset cache buffers!)
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_qk_norm_rope_kv"));
                QkRopeArgs a{};
                a.pos0 = pos0;
                a.n_head = static_cast<uint32_t>(cfg.n_head);
                a.n_kv = static_cast<uint32_t>(cfg.n_kv);
                a.head_dim = static_cast<uint32_t>(cfg.head_dim);
                a.eps = cfg.rms_eps;
                a.rope_base = cfg.rope_base;
                a.use_rope = use_rope ? 1u : 0u;
                a.kv_cap = kv_cap;
                a.interleaved = 1u;
                a.has_q = 1u;
                a.kv_is_q8 = kv_q8 ? 1u : 0u;
                a.slot_stride_tok = 0u;
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(q_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(k_buf) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(v_buf) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(lw.q_norm) offset:0 atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(lw.k_norm) offset:0 atIndex:4];
                [enc setBuffer:MetalCtx::as_buf(cache_k[static_cast<size_t>(l)]) offset:slot_byte_off atIndex:5];
                [enc setBuffer:MetalCtx::as_buf(cache_v[static_cast<size_t>(l)]) offset:slot_byte_off atIndex:6];
                [enc setBuffer:MetalCtx::as_buf(batch_slots_buf) offset:0 atIndex:7];
                [enc setBuffer:MetalCtx::as_buf(batch_pos_buf) offset:0 atIndex:8];
                [enc setBytes:&a length:sizeof(a) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cfg.n_head + cfg.n_kv), static_cast<NSUInteger>(T), 1)
                    threadsPerThreadgroup:MTLSizeMake(static_cast<NSUInteger>(cfg.head_dim / 2), 1, 1)];
            }

            // Causal GQA Attention (SWA-2048 or Global NoPE) + Sigmoid Attention Output Gate
            enc_attention(q_buf, cache_k[static_cast<size_t>(l)], cache_v[static_cast<size_t>(l)],
                          attn_out_buf, pos0, T, cfg.n_head, cfg.n_kv, cfg.head_dim,
                          sw_win, kv_cap, true, attn_scale, kv_q8, slot_byte_off, slot_byte_off);
            enc_attn_gate_mul(attn_out_buf, attn_gate_buf, T * q_dim);

            // Output projection + fused post_attn_norm (1e-8) + residual add + ffn_norm (1e-5)
            enc_project(lw.wo, attn_out_buf, 0, branch_buf, 0, T, force_mm, false, "wo");
            enc_residual_rmsnorm(res_buf, branch_buf, lw.post_attn_norm, lw.ffn_norm, x_norm_buf,
                                 T, H, cfg.post_norm_eps, cfg.rms_eps, true);

            // FFN (Fused tiled/mixed-type SwiGLU GEMV for T <= 4, or Split-K/MPS MM + SwiGLU for T >= 5)
            const bool ffn_both_q8 = (lw.wffn_gate.qtype == 54 && lw.wffn_up.qtype == 54);
            const bool ffn_both_q4k = ((lw.wffn_gate.qtype == 56 || lw.wffn_gate.qtype == 57) &&
                                       (lw.wffn_up.qtype == 56 || lw.wffn_up.qtype == 57));
            const bool ffn_either_tiled = (lw.wffn_gate.qtype == 54 || lw.wffn_gate.qtype == 56 || lw.wffn_gate.qtype == 57 ||
                                           lw.wffn_up.qtype == 54 || lw.wffn_up.qtype == 56 || lw.wffn_up.qtype == 57);
            if (!force_mm && T >= 1 && T <= 4 && (ffn_both_q8 || ffn_both_q4k)) {
                enc_swiglu_tile_gemv(lw.wffn_gate, lw.wffn_up, x_norm_buf, ffn_g_buf, T);
            } else if (!force_mm && T >= 1 && T <= 4 && !ffn_either_tiled) {
                enc_swiglu_pair_gemv(lw.wffn_gate, lw.wffn_up, x_norm_buf, ffn_g_buf, T);
            } else {
                enc_project(lw.wffn_gate, x_norm_buf, 0, ffn_g_buf, 0, T, force_mm, false, "ffn_gate");
                enc_project(lw.wffn_up, x_norm_buf, 0, ffn_u_buf, 0, T, force_mm, true, "ffn_up");
                enc_swiglu_mul(ffn_g_buf, ffn_u_buf, T * I);
            }
            enc_project(lw.wffn_down, ffn_g_buf, 0, branch_buf, 0, T, force_mm, false, "ffn_down");

            // Fused post_ffw_norm (1e-8) + residual add + next layer attn_norm / final output_norm (1e-5)
            const MetalBuf& next_w = last_layer ? output_norm : layers[static_cast<size_t>(l + 1)].attn_norm;
            const bool do_next = (!last_layer) || compute_logits;
            enc_residual_rmsnorm(res_buf, branch_buf, lw.post_ffw_norm, next_w, x_norm_buf,
                                 T, H, cfg.post_norm_eps, cfg.rms_eps, do_next);

            // DFlash-2 tap capture
            if (is_tap_layer) {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_copy_tap"));
                TapCopyArgs ta{static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                               static_cast<uint32_t>(df_cfg.target_layers.size()),
                               static_cast<uint32_t>(tap_idx)};
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(res_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(taps_buf) offset:0 atIndex:1];
                [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                const NSUInteger h4 = static_cast<NSUInteger>(H >> 2);
                [enc dispatchThreads:MTLSizeMake(h4, static_cast<NSUInteger>(T), 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                ++tap_idx;
            }
        }

        if (compute_logits) {
            enc_emit_target_logits(T, logit_mode, force_mm);
        }
        if (prof_ops && !prof_ops_done && !prof_cat.empty()) {
            prof_ops_done = true;
            double tot_ms = 0.0, tot_gb = 0.0;
            std::fprintf(stderr, "\n[METAL-PROFILE-OPS T=%d] === BY CATEGORY ===\n", T);
            for (const auto& kv : prof_cat) {
                tot_ms += kv.second.ms; tot_gb += kv.second.gb;
                std::fprintf(stderr, "  %-10s: %6.2f ms (%3d calls, %5.2f GB, %5.1f GB/s)\n",
                             kv.first.c_str(), kv.second.ms, kv.second.calls, kv.second.gb,
                             kv.second.ms > 0 ? (kv.second.gb / (kv.second.ms * 1e-3)) : 0.0);
            }
            std::fprintf(stderr, "  TOTAL_PROJ: %6.2f ms (%5.2f GB, %5.1f GB/s)\n",
                         tot_ms, tot_gb, tot_ms > 0 ? (tot_gb / (tot_ms * 1e-3)) : 0.0);
            std::fprintf(stderr, "[METAL-PROFILE-OPS T=%d] === BY QTYPE ===\n", T);
            for (const auto& kv : prof_qt) {
                std::fprintf(stderr, "  qt=%2d: %6.2f ms (%3d calls, %5.2f GB, %5.1f GB/s)\n",
                             kv.first, kv.second.ms, kv.second.calls, kv.second.gb,
                             kv.second.ms > 0 ? (kv.second.gb / (kv.second.ms * 1e-3)) : 0.0);
            }
        }
    }

    void note_target_kv_write(int pos0, int T) {
        if (swa_ring_cap > 0 && T > 0) {
            const int64_t end_pos = static_cast<int64_t>(pos0) + T;
            if (end_pos > swa_ring_cap) {
                target_swa_oldest = std::max(target_swa_oldest, end_pos - swa_ring_cap);
            }
        }
    }

    void note_draft_kv_write(int pos0, int T) {
        if (draft_ring_cap > 0 && T > 0) {
            const int64_t end_pos = static_cast<int64_t>(pos0) + T;
            if (end_pos > draft_ring_cap) {
                draft_kv_oldest = std::max(draft_kv_oldest, end_pos - draft_ring_cap);
            }
        }
    }

    void forward_target_tokens(int slot_id, const int32_t* token_ids, int T, int pos0,
                               LogitMode logit_mode, bool capture_taps, bool sync_after = true,
                               bool force_mm = false) {
        @autoreleasepool {
            ctx.wait_idle();
            std::memcpy(tok_ids_buf.cpu_ptr, token_ids, static_cast<size_t>(T) * sizeof(int32_t));
            if (slot_id == 0) note_target_kv_write(pos0, T);
            ctx.begin_cmd();
            enc_gather_embed(tok_ids_buf, res_buf, T, true, cfg.rms_eps);
            forward_target_body_slot(slot_id, T, pos0, logit_mode, capture_taps, force_mm);
            if (sync_after) ctx.commit_and_wait();
            else ctx.commit_async();
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0,
                                   LogitMode logit_mode, bool capture_taps) {
        @autoreleasepool {
            ctx.wait_idle();
            std::memcpy(res_buf.cpu_ptr, emb_f32, static_cast<size_t>(T) * static_cast<size_t>(cfg.n_embd) * sizeof(float));
            note_target_kv_write(pos0, T);
            ctx.begin_cmd();
            forward_target_body_slot(0, T, pos0, logit_mode, capture_taps, false);
            ctx.commit_and_wait();
        }
    }

    // ---- DFlash-2 Tap Ingest & Proposal (100% GPU, 1 Command Buffer!) ----

    void ingest_draft_taps(int T, int df_pos0, bool sync_after = false) {
        if (!df_cfg.enabled || T <= 0) return;
        @autoreleasepool {
            note_draft_kv_write(df_pos0, T);
            ctx.begin_cmd();
            enc_project(df_fc, taps_buf, 0, df_ctx_buf, 0, T, false);
            enc_rmsnorm(df_ctx_buf, df_hidden_norm, df_ctx_buf, T, df_cfg.n_embd, df_cfg.rms_eps);
            for (int l = 0; l < df_cfg.n_layers; ++l) {
                const auto& dl = df_layers[static_cast<size_t>(l)];
                enc_project(dl.wk, df_ctx_buf, 0, k_buf, 0, T, false, false);
                enc_project(dl.wv, df_ctx_buf, 0, v_buf, 0, T, false, true);
                enc_qk_norm_rope_kv(q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm,
                                    df_cache_k[static_cast<size_t>(l)], df_cache_v[static_cast<size_t>(l)],
                                    df_pos0, T, df_cfg.n_head, df_cfg.n_kv, df_cfg.head_dim,
                                    df_cfg.rms_eps, df_cfg.rope_base, true, draft_ring_cap,
                                    /*interleaved=*/false, /*has_q=*/false, /*kv_is_q8=*/false, 0);
            }
            if (sync_after) ctx.commit_and_wait();
            else ctx.commit_async();
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        @autoreleasepool {
        const int M = df_cfg.block_size; // 16
        const int H = df_cfg.n_embd;
        const int I = df_cfg.n_ff;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(df_cfg.head_dim));

        ctx.wait_idle();
        static_cast<int32_t*>(tok_ids_buf.cpu_ptr)[0] = anchor_id;
        note_draft_kv_write(df_pos, M);

        ctx.begin_cmd();
        // Row 0: anchor embedding (NO RMSNorm!); Rows 1..15: mask_emb
        enc_gather_embed(tok_ids_buf, df_x_buf, 1, false, df_cfg.rms_eps);
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_fill_mask_rows"));
            FillMaskArgs fa{static_cast<uint32_t>(M), static_cast<uint32_t>(H)};
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(df_x_buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(df_mask_emb) offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            const NSUInteger h4 = static_cast<NSUInteger>(H >> 2);
            [enc dispatchThreadgroups:MTLSizeMake((h4 + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_rmsnorm(df_x_buf, df_layers[0].attn_norm, df_norm_buf, M, H, df_cfg.rms_eps);

        for (int l = 0; l < df_cfg.n_layers; ++l) {
            const auto& dl = df_layers[static_cast<size_t>(l)];

            // Pre-attention dynamic conv (side=0)
            enc_project(dl.attn_conv_proj, df_norm_buf, 0, df_delta_buf, 0, M, false);
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_conv"));
                DfConvArgs ca{static_cast<uint32_t>(M), static_cast<uint32_t>(H), 0u, df_cfg.rms_eps, 0u, 0u};
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(df_norm_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(df_delta_buf) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(dl.attn_conv_base) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(df_prep_buf) offset:0 atIndex:3];
                [enc setBytes:&ca length:sizeof(ca) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // QKV + NeoX RoPE + Non-causal GQA-4 Attention over [max(0, df_pos+M-sw), df_pos+M)
            enc_project(dl.wq, df_prep_buf, 0, q_buf, 0, M, false, false);
            enc_project(dl.wk, df_prep_buf, 0, k_buf, 0, M, false, true);
            enc_project(dl.wv, df_prep_buf, 0, v_buf, 0, M, false, true);
            enc_qk_norm_rope_kv(q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm,
                                df_cache_k[static_cast<size_t>(l)], df_cache_v[static_cast<size_t>(l)],
                                df_pos, M, df_cfg.n_head, df_cfg.n_kv, df_cfg.head_dim,
                                df_cfg.rms_eps, df_cfg.rope_base, true, draft_ring_cap,
                                /*interleaved=*/false, /*has_q=*/true, /*kv_is_q8=*/false, 0);
            const int df_kv_end = df_pos + M;
            const int df_min_pos = static_cast<int>(std::max<int64_t>(
                0, std::max(draft_kv_oldest, draft_kv_valid_from)));
            const int eff_dsw = (df_cfg.sliding_window > 0 && df_min_pos > 0 && df_kv_end > df_min_pos)
                                    ? std::min(df_cfg.sliding_window, df_kv_end - df_min_pos)
                                    : df_cfg.sliding_window;
            enc_attention(q_buf, df_cache_k[static_cast<size_t>(l)], df_cache_v[static_cast<size_t>(l)],
                          attn_out_buf, df_kv_end, M, df_cfg.n_head, df_cfg.n_kv, df_cfg.head_dim,
                          eff_dsw, draft_ring_cap, /*causal=*/false, attn_scale, false);

            // Output proj + Post-attn conv (side=1) + residual add + FFN RMSNorm
            enc_project(dl.wo, attn_out_buf, 0, branch_buf, 0, M, false);
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_conv_add_rmsnorm"));
                DfConvArgs ca{static_cast<uint32_t>(M), static_cast<uint32_t>(H), 1u, df_cfg.rms_eps, 0u, 1u};
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(df_x_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(branch_buf) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(df_delta_buf) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(dl.attn_conv_base) offset:0 atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(dl.ffn_norm) offset:0 atIndex:4];
                [enc setBuffer:MetalCtx::as_buf(df_norm_buf) offset:0 atIndex:5];
                [enc setBytes:&ca length:sizeof(ca) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // Pre-FFN dynamic conv (side=0) + SwiGLU FFN
            enc_project(dl.ffn_conv_proj, df_norm_buf, 0, df_delta_buf, 0, M, false);
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_conv"));
                DfConvArgs ca{static_cast<uint32_t>(M), static_cast<uint32_t>(H), 0u, df_cfg.rms_eps, 0u, 0u};
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(df_norm_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(df_delta_buf) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(dl.ffn_conv_base) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(df_prep_buf) offset:0 atIndex:3];
                [enc setBytes:&ca length:sizeof(ca) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_project(dl.wffn_gate, df_prep_buf, 0, ffn_g_buf, 0, M, false, false);
            enc_project(dl.wffn_up, df_prep_buf, 0, ffn_u_buf, 0, M, false, true);
            enc_swiglu_mul(ffn_g_buf, ffn_u_buf, M * I);
            enc_project(dl.wffn_down, ffn_g_buf, 0, branch_buf, 0, M, false);

            // Post-FFN conv (side=1) + residual add + next attn_norm (or output_norm rows 1..15)
            const bool last_df = (l == df_cfg.n_layers - 1);
            const MetalBuf& next_nw = last_df ? df_output_norm : df_layers[static_cast<size_t>(l + 1)].attn_norm;
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_conv_add_rmsnorm"));
                DfConvArgs ca{static_cast<uint32_t>(M), static_cast<uint32_t>(H), 1u, df_cfg.rms_eps,
                              last_df ? 1u : 0u, 1u};
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(df_x_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(branch_buf) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(df_delta_buf) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(dl.ffn_conv_base) offset:0 atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(next_nw) offset:0 atIndex:4];
                [enc setBuffer:MetalCtx::as_buf(df_norm_buf) offset:0 atIndex:5];
                [enc setBytes:&ca length:sizeof(ca) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Score 15 draft rows against target LM head -> TopK-16 -> Rank-256 Bilinear Chain Selector!
        const int n_draft = M - 1; // 15
        enc_project(output_weight, df_norm_buf, 0, logits_buf, 0, n_draft, false);
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            Topk16Args ta{static_cast<uint32_t>(cfg.vocab_size), static_cast<uint32_t>(n_draft),
                          df_cfg.logit_scale, df_cfg.logit_softcap, topk_splits};
            id<MTLComputePipelineState> pso1 = MetalCtx::as_pso(ctx.get_pso("k_topk16_s1"));
            [enc setComputePipelineState:pso1];
            [enc setBuffer:MetalCtx::as_buf(logits_buf) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(df_part_cands) offset:0 atIndex:1];
            [enc setBytes:&ta length:sizeof(ta) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(topk_splits, static_cast<NSUInteger>(n_draft), 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            id<MTLComputePipelineState> pso2 = MetalCtx::as_pso(ctx.get_pso("k_topk16_s2"));
            [enc setComputePipelineState:pso2];
            [enc setBuffer:MetalCtx::as_buf(df_part_cands) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(df_cands) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(df_cand_cnt) offset:0 atIndex:2];
            [enc setBytes:&ta length:sizeof(ta) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(n_draft), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        enc_project(df_sel_hidden, df_norm_buf, 0, df_gate_buf, 0, n_draft, false);
        {
            id<MTLComputeCommandEncoder> enc = ctx.encoder();
            id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_dflash_selector_chain15"));
            SelectorArgs sa{static_cast<uint32_t>(df_cfg.selector_rank),
                            static_cast<uint32_t>(cfg.vocab_size),
                            static_cast<uint32_t>(n_draft), anchor_id};
            [enc setComputePipelineState:pso];
            [enc setBuffer:MetalCtx::as_buf(df_sel_pred) offset:0 atIndex:0];
            [enc setBuffer:MetalCtx::as_buf(df_sel_succ) offset:0 atIndex:1];
            [enc setBuffer:MetalCtx::as_buf(df_cands) offset:0 atIndex:2];
            [enc setBuffer:MetalCtx::as_buf(df_gate_buf) offset:0 atIndex:3];
            [enc setBuffer:MetalCtx::as_buf(df_cand_cnt) offset:0 atIndex:4];
            [enc setBuffer:MetalCtx::as_buf(df_ids_buf) offset:0 atIndex:5];
            [enc setBytes:&sa length:sizeof(sa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }

        ctx.commit_and_wait();
        const int32_t* out_p = static_cast<const int32_t*>(df_ids_buf.cpu_ptr);
        return std::vector<int32_t>(out_p, out_p + M);
        }
    }

    // ---- Sampling & Penalties (Zero-Copy on Apple UMA shared logits_buf!) ----

    static void apply_penalties_cpu(float* logits, int vocab, const std::vector<int32_t>& hist,
                                    const SampleOptions& opts) {
        if (!opts.penalties_active() || hist.empty()) return;
        const int n = static_cast<int>(hist.size());
        const int start = (opts.penalty_last_n > 0 && opts.penalty_last_n < n) ? (n - opts.penalty_last_n) : 0;
        std::unordered_map<int32_t, int> counts;
        counts.reserve(static_cast<size_t>(n - start));
        for (int i = start; i < n; ++i) {
            const int32_t id = hist[static_cast<size_t>(i)];
            if (id >= 0 && id < vocab) counts[id] += 1;
        }
        for (const auto& [id, cnt] : counts) {
            float v = logits[id];
            if (opts.penalty_repeat != 1.0f) {
                v = (v > 0.0f) ? (v / opts.penalty_repeat) : (v * opts.penalty_repeat);
            }
            v -= static_cast<float>(cnt) * opts.penalty_freq + opts.penalty_present;
            logits[id] = v;
        }
    }

    int32_t sample_row_cpu(int row, const SampleOptions& opts, std::mt19937_64& rng,
                           const std::vector<int32_t>* pen_hist = nullptr,
                           bool use_exp_race = false, uint64_t ze_seed = 42ULL, uint64_t abs_pos = 0) {
        ++tel_fast_sample;
        float* lg = static_cast<float*>(logits_buf.cpu_ptr) + static_cast<size_t>(row) * static_cast<size_t>(cfg.vocab_size);
        const int V = cfg.vocab_size;
        if (pen_hist && opts.penalties_active()) {
            apply_penalties_cpu(lg, V, *pen_hist, opts);
        }
        const float max_v = logit_row_max(lg, V);
        if (opts.temperature <= 0.0f) {
            if (max_v == -std::numeric_limits<float>::infinity()) return 0;
            return static_cast<int32_t>(std::find(lg, lg + V, max_v) - lg); // lowest id on a tie
        }

        const float inv_t = 1.0f / std::max(1e-5f, opts.temperature);
        if (!std::isfinite(max_v)) return 0;

        // Gather candidates above min_p / top_k / top_p without O(V log V) full-vocab sorting.
        const float min_thresh = (opts.min_p > 0.0f && opts.min_p < 1.0f)
                                     ? (max_v + std::log(opts.min_p) / inv_t)
                                     : -std::numeric_limits<float>::infinity();
        const bool has_top_k = (opts.top_k > 0 && opts.top_k < V);
        const bool has_top_p = (opts.top_p > 0.0f && opts.top_p < 1.0f);

        // Fast zero-sort O(V) path when neither top_k nor top_p truncation is requested.
        if (!has_top_k && !has_top_p) {
            if (use_exp_race) return exp_race_draw_row(lg, V, max_v, inv_t, min_thresh, ze_seed, abs_pos);
            double sum = 0.0;
            int32_t first_id = 0;
            bool any = false;
            for (int v = 0; v < V; ++v) {
                const float x = lg[v];
                if (!std::isnan(x) && x >= min_thresh) {
                    if (!any) { first_id = v; any = true; }
                    sum += static_cast<double>(std::exp((x - max_v) * inv_t));
                }
            }
            if (!any || sum <= 0.0) return first_id;
            const double inv_sum = 1.0 / sum;
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            double r = uni(rng);
            int32_t last_id = first_id;
            for (int v = 0; v < V; ++v) {
                const float x = lg[v];
                if (std::isnan(x) || x < min_thresh) continue;
                last_id = v;
                r -= static_cast<double>(std::exp((x - max_v) * inv_t)) * inv_sum;
                if (r <= 0.0) return v;
            }
            return last_id;
        }

        std::vector<std::pair<float, int32_t>> cands; // sorted: largest logit first, lower id first on a tie
        double total_sum = 0.0;
        bool used_exact_total_sum = false;
        if (has_top_k) {
            logit_row_top_k(lg, V, opts.top_k, min_thresh, cands);
        } else {
            // Exact two-tier pre-filter: collect tokens within 12.0 scaled logits of max_v (~exp(-12) = 6.1e-6).
            // Because every excluded token has strictly smaller logit than every included token, sorting the
            // small head set yields the bit-exact same top_p prefix whenever mass >= top_p.
            const float fast_thresh = std::max(min_thresh, max_v - 12.0f / inv_t);
            cands.reserve(256);
            double fast_sum = 0.0;
            for (int v = 0; v < V; ++v) {
                const float x = lg[v];
                if (std::isnan(x) || x < min_thresh) continue;
                const double pv = static_cast<double>(std::exp((x - max_v) * inv_t));
                total_sum += pv;
                if (x >= fast_thresh) {
                    cands.emplace_back(x, v);
                    fast_sum += pv;
                }
            }
            used_exact_total_sum = total_sum > 0.0 &&
                                   fast_sum >= std::min(1.0, static_cast<double>(opts.top_p) + 1e-6) * total_sum;
            if (!used_exact_total_sum) {
                cands.clear();
                cands.reserve(static_cast<size_t>(V));
                for (int v = 0; v < V; ++v) {
                    const float x = lg[v];
                    if (!std::isnan(x) && x >= min_thresh) cands.emplace_back(x, v);
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            });
        }
        if (cands.empty()) return 0;

        double sum = 0.0;
        std::vector<std::pair<int32_t, float>> dist;
        dist.reserve(cands.size());
        for (const auto& [val, id] : cands) {
            const float p = std::exp((val - max_v) * inv_t);
            dist.emplace_back(id, p);
            sum += static_cast<double>(p);
        }
        const double denom = used_exact_total_sum ? total_sum : sum;
        if (denom <= 0.0) return dist[0].first;
        const float inv_sum = static_cast<float>(1.0 / denom);
        for (auto& [id, p] : dist) p *= inv_sum;

        if (has_top_p) {
            float cum = 0.0f;
            size_t keep = 0;
            for (; keep < dist.size(); ++keep) {
                cum += dist[keep].second;
                if (cum >= opts.top_p) { ++keep; break; }
            }
            if (keep < dist.size() && keep > 0) {
                dist.resize(keep);
            }
            float renorm = 0.0f;
            for (const auto& [id, p] : dist) renorm += p;
            if (renorm > 0.0f) {
                for (auto& [id, p] : dist) p /= renorm;
            }
        }

        if (use_exp_race) {
            return exp_race_draw(dist, ze_seed, abs_pos);
        }
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        float r = uni(rng);
        for (const auto& [id, p] : dist) {
            r -= p;
            if (r <= 0.0f) return id;
        }
        return dist.back().first;
    }

    // ---- Batched C1..C64 Single-Dispatch Decode Step ----

    void forward_batched_decode(const std::vector<int32_t>& active_slots,
                                const std::vector<int32_t>& slot_tokens,
                                const std::vector<int32_t>& slot_positions,
                                bool greedy_all) {
        const int B = static_cast<int>(active_slots.size());
        if (B <= 0) return;

        int max_pos_needed = 0;
        for (int p : slot_positions) max_pos_needed = std::max(max_pos_needed, p + 1);
        ensure_global_kv_capacity(max_pos_needed);

        ctx.wait_idle();
        std::memcpy(tok_ids_buf.cpu_ptr, slot_tokens.data(), static_cast<size_t>(B) * sizeof(int32_t));
        std::memcpy(batch_slots_buf.cpu_ptr, active_slots.data(), static_cast<size_t>(B) * sizeof(int32_t));
        std::memcpy(batch_pos_buf.cpu_ptr, slot_positions.data(), static_cast<size_t>(B) * sizeof(int32_t));

        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        // Use unified simdgroup_float8x8 MM across all B >= 1 in batch mode so C1 == C8 == C16 == C32 is 100% BIT-EXACT!
        const bool force_mm = (n_batch_slots > 1);

        ctx.begin_cmd();
        @autoreleasepool {
        enc_gather_embed(tok_ids_buf, res_buf, B, true, cfg.rms_eps);
        enc_rmsnorm(res_buf, layers[0].attn_norm, x_norm_buf, B, H, cfg.rms_eps);

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            const bool use_rope = (cfg.sw_pattern[static_cast<size_t>(l)] != 0);
            const int sw_win = use_rope ? cfg.sliding_window : 0;
            const int kv_cap = use_rope ? swa_ring_cap : 0;
            const bool kv_q8 = use_rope ? swa_kv_q8 : global_kv_q8;
            const uint32_t slot_stride_tok = static_cast<uint32_t>(use_rope ? swa_ring_cap : global_kv_alloc_cap);
            const bool last_layer = (l == cfg.n_layers - 1);

            enc_project(lw.wq, x_norm_buf, 0, q_buf, 0, B, force_mm, false);
            enc_project(lw.wk, x_norm_buf, 0, k_buf, 0, B, force_mm, true);
            enc_project(lw.wv, x_norm_buf, 0, v_buf, 0, B, force_mm, true);
            enc_project(lw.wgate, x_norm_buf, 0, attn_gate_buf, 0, B, force_mm, true);

            enc_qk_norm_rope_kv(q_buf, k_buf, v_buf, lw.q_norm, lw.k_norm,
                                cache_k[static_cast<size_t>(l)], cache_v[static_cast<size_t>(l)],
                                0, B, cfg.n_head, cfg.n_kv, cfg.head_dim,
                                cfg.rms_eps, cfg.rope_base, use_rope, kv_cap,
                                true, true, kv_q8, slot_stride_tok);

            // Single-dispatch batched decode attention + fused sigmoid attention gate!
            {
                id<MTLComputeCommandEncoder> enc = ctx.encoder();
                id<MTLComputePipelineState> pso = MetalCtx::as_pso(ctx.get_pso("k_gqa_batched_decode"));
                BatchedAttnArgs ba{};
                ba.B = static_cast<uint32_t>(B);
                ba.n_head = static_cast<uint32_t>(cfg.n_head);
                ba.n_kv = static_cast<uint32_t>(cfg.n_kv);
                ba.head_dim = static_cast<uint32_t>(cfg.head_dim);
                ba.sw_win = sw_win;
                ba.kv_cap = kv_cap;
                ba.scale = attn_scale;
                ba.kv_is_q8 = kv_q8 ? 1u : 0u;
                ba.slot_stride_tok = slot_stride_tok;
                ba.apply_gate = 1u;
                [enc setComputePipelineState:pso];
                [enc setBuffer:MetalCtx::as_buf(q_buf) offset:0 atIndex:0];
                [enc setBuffer:MetalCtx::as_buf(cache_k[static_cast<size_t>(l)]) offset:0 atIndex:1];
                [enc setBuffer:MetalCtx::as_buf(cache_v[static_cast<size_t>(l)]) offset:0 atIndex:2];
                [enc setBuffer:MetalCtx::as_buf(attn_gate_buf) offset:0 atIndex:3];
                [enc setBuffer:MetalCtx::as_buf(attn_out_buf) offset:0 atIndex:4];
                [enc setBuffer:MetalCtx::as_buf(batch_slots_buf) offset:0 atIndex:5];
                [enc setBuffer:MetalCtx::as_buf(batch_pos_buf) offset:0 atIndex:6];
                [enc setBytes:&ba length:sizeof(ba) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(cfg.n_head), static_cast<NSUInteger>(B), 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            enc_project(lw.wo, attn_out_buf, 0, branch_buf, 0, B, force_mm);
            enc_residual_rmsnorm(res_buf, branch_buf, lw.post_attn_norm, lw.ffn_norm, x_norm_buf,
                                 B, H, cfg.post_norm_eps, cfg.rms_eps, true);

            const bool b_both_q8 = (lw.wffn_gate.qtype == 54 && lw.wffn_up.qtype == 54);
            const bool b_both_q4k = ((lw.wffn_gate.qtype == 56 || lw.wffn_gate.qtype == 57) &&
                                     (lw.wffn_up.qtype == 56 || lw.wffn_up.qtype == 57));
            const bool b_either_tiled = (lw.wffn_gate.qtype == 54 || lw.wffn_gate.qtype == 56 || lw.wffn_gate.qtype == 57 ||
                                         lw.wffn_up.qtype == 54 || lw.wffn_up.qtype == 56 || lw.wffn_up.qtype == 57);
            if (!force_mm && B >= 1 && B <= 4 && (b_both_q8 || b_both_q4k)) {
                enc_swiglu_tile_gemv(lw.wffn_gate, lw.wffn_up, x_norm_buf, ffn_g_buf, B);
            } else if (!force_mm && B >= 1 && B <= 4 && !b_either_tiled) {
                enc_swiglu_pair_gemv(lw.wffn_gate, lw.wffn_up, x_norm_buf, ffn_g_buf, B);
            } else {
                enc_project(lw.wffn_gate, x_norm_buf, 0, ffn_g_buf, 0, B, force_mm, false);
                enc_project(lw.wffn_up, x_norm_buf, 0, ffn_u_buf, 0, B, force_mm, true);
                enc_swiglu_mul(ffn_g_buf, ffn_u_buf, B * I);
            }
            enc_project(lw.wffn_down, ffn_g_buf, 0, branch_buf, 0, B, force_mm);

            const MetalBuf& next_w = last_layer ? output_norm : layers[static_cast<size_t>(l + 1)].attn_norm;
            enc_residual_rmsnorm(res_buf, branch_buf, lw.post_ffw_norm, next_w, x_norm_buf,
                                 B, H, cfg.post_norm_eps, cfg.rms_eps, true);
        }

        enc_emit_target_logits(B, greedy_all ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw, force_mm);
        ctx.commit_and_wait();
        }
    }

    int active_slot_count() const {
        int c = 0;
        for (const auto& s : slots) if (s.active) ++c;
        return c;
    }

    void invalidate_cache() {
        cached_prompt.clear();
        kv_valid_end = 0;
        target_swa_oldest = 0;
        draft_kv_oldest = 0;
        draft_kv_valid_from = 0;
        kv_corrupted = true;
    }
};

// ---- Public GlimmerEngine Methods ----

GlimmerEngine::GlimmerEngine(const GlimmerEngineOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days,
                             int split_layer) {
    GlimmerEngineOptions opt;
    opt.target_gguf = target_gguf;
    opt.draft_gguf = draft_gguf;
    opt.gpus = gpus;
    opt.max_context = max_context;
    opt.kv_mode = kv_mode;
    opt.elastic = elastic;
    opt.kv_init_tokens = kv_init_tokens;
    opt.mmproj_path = mmproj_path;
    opt.mmproj_keep_ram = mmproj_keep_ram;
    opt.image_cache_mib = image_cache_mib;
    opt.image_cache_dir = image_cache_dir;
    opt.image_cache_disk_mib = image_cache_disk_mib;
    opt.image_cache_disk_days = image_cache_disk_days;
    opt.split_layer = split_layer;
    impl_ = std::make_unique<Impl>(opt);
}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->df_cfg; }
const EngineRuntimeInfo& GlimmerEngine::runtime_info() const { return impl_->rt_info; }
size_t GlimmerEngine::device_bytes(int dev) const { return (dev == 0) ? impl_->ctx.total_allocated_bytes() : 0u; }
int GlimmerEngine::batch_slots() const { return impl_->n_batch_slots; }
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }
void GlimmerEngine::invalidate_cache() { impl_->invalidate_cache(); }

int GlimmerEngine::match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                       const std::function<int(int)>& clamp_fn) const {
    if (batch_active_count() > 0) return 0;
    return match_target_prefix_ids(
        impl_->cached_prompt, expanded_ids,
        !impl_->kv_corrupted && reuse_prefix, clamp_fn,
        impl_->cfg.sliding_window, impl_->swa_ring_cap, impl_->target_swa_oldest);
}

int GlimmerEngine::prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                                         const std::function<int(int)>& clamp_fn) {
    return match_cached_prefix(expanded_ids, reuse_prefix, clamp_fn);
}

bool GlimmerEngine::prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                                  std::vector<uint16_t>* out_bf16, std::string& err,
                                  const std::function<bool()>& should_cancel) {
    out_hash = 0;
    out_tokens = 0;
    if (out_bf16) out_bf16->clear();
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    std::vector<uint8_t> file_bytes;
    if (!read_file_bytes(image_path, file_bytes, err)) return false;
    const uint64_t raw_hash = hash_image_bytes(file_bytes.data(), file_bytes.size());
    const uint64_t cfg_hash = mix_vision_config_hash(
        raw_hash, impl_->vision->image_size(), impl_->vision->patch_size(),
        impl_->vision->merge_size(), impl_->vision->proj_dim());
    const int dim = impl_->vision->proj_dim();
    auto it = impl_->ram_img_cache.find(raw_hash);
    if (it != impl_->ram_img_cache.end() && dim == impl_->cfg.n_embd && it->second.tokens > 0 &&
        it->second.bf16.size() == static_cast<size_t>(it->second.tokens) * static_cast<size_t>(dim)) {
        std::fprintf(stderr, "[glimmer-metal] image cache hit (ram): hash=%016llx tokens=%d\n",
                     static_cast<unsigned long long>(raw_hash), it->second.tokens);
        out_hash = cfg_hash;
        out_tokens = it->second.tokens;
        if (out_bf16) *out_bf16 = it->second.bf16;
        return true;
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_bytes(file_bytes.data(), file_bytes.size(), res, err, should_cancel)) return false;
    if (res.proj_dim != impl_->cfg.n_embd) {
        err = "mmproj proj_dim mismatch";
        return false;
    }
    if (res.n_tokens <= 0 || res.emb.size() != static_cast<size_t>(res.n_tokens) * static_cast<size_t>(res.proj_dim)) {
        err = "vision encoder produced empty embeddings";
        return false;
    }
    std::vector<uint16_t> bf16 = pack_f32_to_bf16_rne(res.emb);
    CachedImageEmb ce;
    ce.tokens = res.n_tokens;
    ce.bf16 = bf16;
    impl_->ram_img_cache[raw_hash] = std::move(ce);
    out_hash = cfg_hash;
    out_tokens = res.n_tokens;
    if (out_bf16) *out_bf16 = std::move(bf16);
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0,
                                   const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !token_ids) return;
    if (const char* ce = validate_explicit_continuation(
            pos0, static_cast<int64_t>(pos0) + static_cast<int64_t>(T), impl_->max_ctx,
            impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->cfg.sliding_window, impl_->swa_ring_cap, impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (batch_active_count() > 0) {
        throw std::runtime_error("Cannot run solo prefill_tokens while batch slots are active");
    }
    impl_->ensure_global_kv_capacity(pos0 + T);
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
        impl_->kv_corrupted = false;
    } else if (impl_->df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    const bool use_df = impl_->df_cfg.enabled;
    const int chunk_cap = impl_->prefill_chunk;
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_tokens(0, token_ids + off, chunk, pos0 + off, LogitMode::None, use_df, true);
        if (use_df) impl_->ingest_draft_taps(chunk, pos0 + off, true);
        if (on_chunk && !on_chunk(off + chunk, T)) {
            impl_->invalidate_cache();
            return;
        }
    }
    impl_->kv_valid_end = pos0 + T;
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0,
                                      const std::function<bool(int done, int total)>& on_chunk) {
    if (T <= 0 || !emb_f32) return;
    if (const char* ce = validate_explicit_continuation(
            pos0, static_cast<int64_t>(pos0) + static_cast<int64_t>(T), impl_->max_ctx,
            impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->cfg.sliding_window, impl_->swa_ring_cap, impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    if (batch_active_count() > 0) {
        throw std::runtime_error("Cannot run solo ingest_embeddings while batch slots are active");
    }
    impl_->ensure_global_kv_capacity(pos0 + T);
    impl_->cached_prompt.clear();
    if (pos0 == 0) {
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
        impl_->kv_corrupted = false;
    } else if (impl_->df_cfg.enabled) {
        const int64_t df_resume = compute_draft_resume_floor(pos0, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
        impl_->draft_kv_oldest = df_resume;
        impl_->draft_kv_valid_from = df_resume;
    }
    const bool use_df = impl_->df_cfg.enabled;
    const int chunk_cap = impl_->prefill_chunk;
    const size_t H = static_cast<size_t>(impl_->cfg.n_embd);
    for (int off = 0; off < T; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, T - off);
        impl_->forward_target_embeddings(emb_f32 + static_cast<size_t>(off) * H, chunk, pos0 + off,
                                         LogitMode::None, use_df);
        if (use_df) impl_->ingest_draft_taps(chunk, pos0 + off, true);
        if (on_chunk && !on_chunk(off + chunk, T)) {
            impl_->invalidate_cache();
            return;
        }
    }
    impl_->kv_valid_end = pos0 + T;
}

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err,
                                            const std::function<bool(int done, int total)>& on_chunk,
                                            const std::function<bool()>& should_cancel) {
    if (const char* ce = validate_explicit_continuation(
            pos0, pos0, impl_->max_ctx, impl_->kv_corrupted, impl_->kv_valid_end,
            impl_->cfg.sliding_window, impl_->swa_ring_cap, impl_->target_swa_oldest)) {
        throw std::runtime_error(ce);
    }
    uint64_t hash = 0;
    std::vector<uint16_t> bf16;
    if (!prepare_image(image_path, hash, out_tokens, &bf16, err, should_cancel)) return false;
    std::vector<float> emb = unpack_bf16_to_f32(bf16);
    ingest_embeddings(emb.data(), out_tokens, pos0, on_chunk);
    return true;
}

bool GlimmerEngine::eval_teacher_forced(const std::vector<int32_t>& prompt_ids,
                                        const std::vector<int32_t>& cont_ids,
                                        int tf_count, int top_k,
                                        std::vector<int32_t>& out_top_ids,
                                        std::vector<float>& out_top_logits,
                                        std::vector<float>& out_lse) {
    out_top_ids.clear();
    out_top_logits.clear();
    out_lse.clear();

    const int vocab = impl_->cfg.vocab_size;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || tf_count <= 0 || top_k <= 0) return false;
    if (static_cast<int>(cont_ids.size()) < tf_count) return false;
    if (n_prompt + tf_count > impl_->max_ctx) return false;
    const int K = std::min(top_k, vocab);

    for (int32_t id : prompt_ids) if (id < 0 || id >= vocab) return false;
    for (int i = 0; i < tf_count; ++i) if (cont_ids[static_cast<size_t>(i)] < 0 || cont_ids[static_cast<size_t>(i)] >= vocab) return false;

    out_top_ids.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0);
    out_top_logits.assign(static_cast<size_t>(tf_count) * static_cast<size_t>(K), 0.0f);
    out_lse.assign(static_cast<size_t>(tf_count), 0.0f);

    impl_->invalidate_cache();
    impl_->ensure_global_kv_capacity(n_prompt + tf_count);

    struct TopCand { float val; int32_t id; };
    auto worse_cmp = [](const TopCand& a, const TopCand& b) {
        return (a.val > b.val) || (a.val == b.val && a.id < b.id);
    };
    std::vector<TopCand> heap;
    heap.reserve(static_cast<size_t>(K) + 1u);

    auto record_pos = [&](int p_idx) {
        const float* lg = static_cast<const float*>(impl_->logits_buf.cpu_ptr);
        bool any_nf = false;
        double max_v = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            if (!std::isfinite(x)) { any_nf = true; break; }
            if (static_cast<double>(x) > max_v) max_v = static_cast<double>(x);
        }
        if (any_nf) {
            out_lse[static_cast<size_t>(p_idx)] = std::numeric_limits<float>::quiet_NaN();
            for (int k = 0; k < K; ++k) {
                out_top_ids[static_cast<size_t>(p_idx) * K + k] = k;
                out_top_logits[static_cast<size_t>(p_idx) * K + k] = std::numeric_limits<float>::quiet_NaN();
            }
            return;
        }
        double sum_exp = 0.0;
        heap.clear();
        for (int v = 0; v < vocab; ++v) {
            const float x = lg[v];
            sum_exp += std::exp(static_cast<double>(x) - max_v);
            if (static_cast<int>(heap.size()) < K) {
                heap.push_back({x, v});
                if (static_cast<int>(heap.size()) == K) std::make_heap(heap.begin(), heap.end(), worse_cmp);
            } else if (x > heap.front().val || (x == heap.front().val && v < heap.front().id)) {
                std::pop_heap(heap.begin(), heap.end(), worse_cmp);
                heap.back() = {x, v};
                std::push_heap(heap.begin(), heap.end(), worse_cmp);
            }
        }
        out_lse[static_cast<size_t>(p_idx)] = static_cast<float>(max_v + std::log(sum_exp));
        std::sort(heap.begin(), heap.end(), [](const TopCand& a, const TopCand& b) {
            return (a.val > b.val) || (a.val == b.val && a.id < b.id);
        });
        const size_t base = static_cast<size_t>(p_idx) * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k) {
            out_top_ids[base + k] = heap[static_cast<size_t>(k)].id;
            out_top_logits[base + k] = heap[static_cast<size_t>(k)].val;
        }
    };

    const int chunk_cap = impl_->prefill_chunk;
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        impl_->forward_target_tokens(0, prompt_ids.data() + off, chunk, off,
                                     is_last ? LogitMode::LastRaw : LogitMode::None, false, true);
    }
    record_pos(0);

    int pos = n_prompt;
    for (int p = 1; p < tf_count; ++p) {
        const int32_t tok = cont_ids[static_cast<size_t>(p - 1)];
        impl_->forward_target_tokens(0, &tok, 1, pos, LogitMode::LastRaw, false, true);
        ++pos;
        record_pos(p);
    }
    impl_->invalidate_cache();
    return true;
}

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override) {
    return generate_with_prefix_cache(
        prompt_ids, max_tokens, opts, reuse_prefix, stats, on_delta,
        pos0_override, on_prefill, penalty_prompt_override, nullptr);
}

std::vector<int32_t> GlimmerEngine::generate_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override,
    const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
    const std::vector<int32_t>* penalty_prompt_override,
    const std::vector<int32_t>* cache_prefix_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 ||
        static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_prompt) + static_cast<int64_t>(max_tokens) > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    if (pos0_override > 0) {
        if (const char* ce = validate_explicit_continuation(
                pos0_override, static_cast<int64_t>(pos0_override) + n_prompt, impl_->max_ctx,
                impl_->kv_corrupted, impl_->kv_valid_end,
                impl_->cfg.sliding_window, impl_->swa_ring_cap, impl_->target_swa_oldest)) {
            throw std::runtime_error(ce);
        }
    }
    if (batch_active_count() > 0) {
        throw std::runtime_error("Cannot run solo generate while batch slots are active");
    }

    const bool use_dflash = impl_->df_cfg.enabled;
    const bool pen_on = opts.penalties_active();
    const bool greedy_fast = (opts.temperature <= 0.0f && !pen_on);
    // Keep unified simdgroup_float8x8 reduction across speculative verify & T=1 when speculative decoding is active
    // OR let's use force_mm=false by default and verify parity; wait: check env or unified policy!
    const bool force_mm_spec = false;

    impl_->ensure_global_kv_capacity(
        std::min(impl_->max_ctx, start_pos + n_prompt + max_tokens + (use_dflash ? impl_->df_cfg.block_size : 0)));

    int cached = 0;
    if (pos0_override < 0 && reuse_prefix) {
        cached = match_cached_prefix(prompt_ids, true);
    }
    if (cached == 0 && start_pos == 0) {
        impl_->target_swa_oldest = 0;
        impl_->draft_kv_oldest = 0;
        impl_->draft_kv_valid_from = 0;
        impl_->kv_valid_end = 0;
    } else if (use_dflash) {
        const int resume_pos = (pos0_override >= 0) ? pos0_override : cached;
        if (resume_pos > 0) {
            const int64_t df_resume = compute_draft_resume_floor(
                resume_pos, impl_->draft_kv_oldest, impl_->draft_kv_valid_from);
            impl_->draft_kv_oldest = df_resume;
            impl_->draft_kv_valid_from = df_resume;
        }
    }

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    int pos = (pos0_override >= 0) ? pos0_override : cached;
    const int tap_start_pos = (use_dflash && impl_->df_cfg.sliding_window > 0)
        ? std::max(0, start_pos + n_prompt - impl_->df_cfg.sliding_window)
        : 0;

    const int chunk_cap = impl_->prefill_chunk;
    for (int off = (pos0_override >= 0 ? 0 : cached); off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const bool need_taps = use_dflash && (pos + chunk > tap_start_pos);
        if (use_dflash && !need_taps) {
            impl_->draft_kv_valid_from = std::max(impl_->draft_kv_valid_from, static_cast<int64_t>(pos) + chunk);
        }
        const LogitMode lm = is_last ? (greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        impl_->forward_target_tokens(0, prompt_ids.data() + off, chunk, pos, lm, need_taps, true);
        if (need_taps) impl_->ingest_draft_taps(chunk, pos, true);
        pos += chunk;
        if (on_prefill) {
            const double elapsed_ms = (now_sec() - t_setup_done) * 1000.0;
            if (!on_prefill(off + chunk, n_prompt, elapsed_ms)) {
                impl_->invalidate_cache();
                stats.pp_s = now_sec() - t_setup_done;
                stats.wall_s = now_sec() - t_start;
                return {};
            }
        }
    }
    if (cached == 0 && start_pos == 0) impl_->kv_corrupted = false;

    std::vector<int32_t> pen_hist;
    if (pen_on) {
        if (penalty_prompt_override && !penalty_prompt_override->empty()) pen_hist = *penalty_prompt_override;
        else if (!prompt_ids.empty()) pen_hist.push_back(prompt_ids.back());
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const uint64_t ze_seed = opts.seed ? opts.seed : 42ULL;
    const bool use_ze = (opts.temperature > 0.0f);

    int32_t tok = 0;
    if (greedy_fast) {
        tok = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr)[0];
    } else {
        tok = impl_->sample_row_cpu(0, opts, rng, pen_on ? &pen_hist : nullptr, use_ze, ze_seed, static_cast<uint64_t>(pos - 1));
    }
    if (pen_on) pen_hist.push_back(tok);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_tokens));
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (cache_prefix_override != nullptr) {
            impl_->cached_prompt = *cache_prefix_override;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
        } else {
            impl_->invalidate_cache();
        }
        stats.generated_tokens = 1;
        stats.wall_s = now_sec() - t_start;
        return generated;
    }

    const double t_dec_start = now_sec();
    const bool suffix_active = impl_->use_suffix;
    if (suffix_active) {
        const auto& suf_seed = (penalty_prompt_override != nullptr && !penalty_prompt_override->empty())
                                   ? *penalty_prompt_override
                                   : prompt_ids;
        impl_->suffix.reset(suf_seed, tok);
    }

    auto emit_one_width1 = [&](bool capture_taps) -> bool {
        impl_->ensure_global_kv_capacity(pos + 1);
        impl_->forward_target_tokens(0, &tok, 1, pos,
                                     greedy_fast ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw,
                                     capture_taps, true, force_mm_spec);
        if (capture_taps) impl_->ingest_draft_taps(1, pos, false);
        int32_t next_tok = 0;
        if (greedy_fast) {
            next_tok = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr)[0];
        } else {
            next_tok = impl_->sample_row_cpu(0, opts, rng, pen_on ? &pen_hist : nullptr, use_ze, ze_seed, static_cast<uint64_t>(pos));
        }
        ++pos;
        tok = next_tok;
        generated.push_back(tok);
        if (pen_on) pen_hist.push_back(tok);
        if (suffix_active) impl_->suffix.commit(1, &tok, -1);
        ++stats.rounds;
        if (on_delta && !on_delta({tok})) return false;
        return true;
    };

    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0;

    if (use_dflash) {
        const int df_verify_w = std::min(impl_->draft_offer_k + 1, impl_->df_cfg.block_size);
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            if (rem_ctx < df_verify_w || rem_gen <= 1) {
                if (!emit_one_width1(true)) break;
                continue;
            }

            const double t0 = impl_->prof_rounds ? now_sec() : 0.0;
            std::vector<int32_t> draft_ids;
            bool from_suffix = false;
            SuffixPeekResult sp{};
            const int max_allowed_w = std::min(rem_ctx, impl_->max_logit_rows);
            if (suffix_active && max_allowed_w >= 4) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_w));
            }
            if (sp.can_wide64() && rem_gen >= 32 && max_allowed_w >= 64) {
                draft_ids.resize(64u);
                draft_ids[0] = tok;
                const int cn = std::min(63, sp.draft_len);
                for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                for (int i = cn; i < 63; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(cn - 1)];
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.can_wide32() && rem_gen >= 16 && max_allowed_w >= 32) {
                draft_ids.resize(32u);
                draft_ids[0] = tok;
                const int cn = std::min(31, sp.draft_len);
                for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
                for (int i = cn; i < 31; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(cn - 1)];
                from_suffix = true;
                ++stats.suffix_rounds;
            } else if (sp.has_draft()) {
                const int w_suf = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(rem_ctx, impl_->df_cfg.block_size));
                if (w_suf >= 4) {
                    draft_ids.resize(static_cast<size_t>(w_suf));
                    draft_ids[0] = tok;
                    for (int i = 1; i < w_suf; ++i) draft_ids[static_cast<size_t>(i)] = sp.draft_tokens[static_cast<size_t>(i - 1)];
                    from_suffix = true;
                    ++stats.suffix_rounds;
                }
            }
            if (!from_suffix) {
                draft_ids = impl_->draft_propose(tok, pos);
                if (static_cast<int>(draft_ids.size()) > df_verify_w) {
                    draft_ids.resize(static_cast<size_t>(df_verify_w));
                }
            }
            const int W = static_cast<int>(draft_ids.size());
            const double t1 = impl_->prof_rounds ? now_sec() : 0.0;

            impl_->ensure_global_kv_capacity(pos + W);
            impl_->forward_target_tokens(0, draft_ids.data(), W, pos,
                                         greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                         true, true, force_mm_spec);

            int accepted = 0;
            std::vector<int32_t> verified(static_cast<size_t>(W));
            if (greedy_fast) {
                const int32_t* ids_p = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr);
                for (int i = 0; i < W; ++i) verified[static_cast<size_t>(i)] = ids_p[i];
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                std::vector<int32_t> tmp_hist = pen_hist;
                for (int i = 0; i < W; ++i) {
                    if (i > 0 && pen_on) tmp_hist.push_back(draft_ids[static_cast<size_t>(i)]);
                    verified[static_cast<size_t>(i)] = impl_->sample_row_cpu(
                        i, opts, rng, pen_on ? &tmp_hist : nullptr, use_ze, ze_seed, static_cast<uint64_t>(pos + i));
                    if (i < W - 1 && verified[static_cast<size_t>(i)] == draft_ids[static_cast<size_t>(i + 1)]) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
            }
            if (from_suffix) stats.suffix_accepted += accepted;

            const double t2 = impl_->prof_rounds ? now_sec() : 0.0;
            const int commit_n = accepted + 1;
            impl_->ingest_draft_taps(commit_n, pos, impl_->prof_rounds);
            const double t3 = impl_->prof_rounds ? now_sec() : 0.0;
            if (impl_->prof_rounds) {
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
            }
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_acc = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_acc;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_acc;
            if (suffix_active && !step_tokens.empty()) {
                const int next_cur = (from_suffix && accepted >= 1 && sp.tentative_cursor >= 0)
                                         ? (sp.tentative_cursor + commit_n)
                                         : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else if (suffix_active) {
        // Standalone Adaptive Suffix Lookahead (0 extra weights, W in {2,4,8,16,32,64}!)
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            const int rem_ctx = impl_->max_ctx - pos;
            const int rem_gen = max_tokens - static_cast<int>(generated.size());
            const int max_allowed_w = std::min(rem_ctx, impl_->max_logit_rows);
            SuffixPeekResult sp{};
            if (max_allowed_w >= 2 && rem_gen >= 2) {
                sp = impl_->suffix.peek_result(tok, std::min(64, max_allowed_w));
            }
            int W = 0;
            if (sp.can_wide64() && rem_gen >= 32 && max_allowed_w >= 64) W = 64;
            else if (sp.can_wide32() && rem_gen >= 16 && max_allowed_w >= 32) W = 32;
            else if (sp.has_draft()) W = SuffixDrafter::adaptive_width(1 + sp.draft_len, std::min(max_allowed_w, 16));
            if (W < 2) {
                if (!emit_one_width1(false)) break;
                continue;
            }

            std::vector<int32_t> draft_ids(static_cast<size_t>(W));
            draft_ids[0] = tok;
            const int cn = std::min(W - 1, sp.draft_len);
            for (int i = 0; i < cn; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(i)];
            for (int i = cn; i < W - 1; ++i) draft_ids[static_cast<size_t>(1 + i)] = sp.draft_tokens[static_cast<size_t>(cn - 1)];

            ++stats.suffix_rounds;
            impl_->ensure_global_kv_capacity(pos + W);
            impl_->forward_target_tokens(0, draft_ids.data(), W, pos,
                                         greedy_fast ? LogitMode::AllGreedyArgmax : LogitMode::AllRaw,
                                         false, true, force_mm_spec);

            int accepted = 0;
            std::vector<int32_t> verified(static_cast<size_t>(W));
            if (greedy_fast) {
                const int32_t* ids_p = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr);
                for (int i = 0; i < W; ++i) verified[static_cast<size_t>(i)] = ids_p[i];
                while (accepted < W - 1 && verified[static_cast<size_t>(accepted)] == draft_ids[static_cast<size_t>(accepted + 1)]) {
                    ++accepted;
                }
            } else {
                std::vector<int32_t> tmp_hist = pen_hist;
                for (int i = 0; i < W; ++i) {
                    if (i > 0 && pen_on) tmp_hist.push_back(draft_ids[static_cast<size_t>(i)]);
                    verified[static_cast<size_t>(i)] = impl_->sample_row_cpu(
                        i, opts, rng, pen_on ? &tmp_hist : nullptr, use_ze, ze_seed, static_cast<uint64_t>(pos + i));
                    if (i < W - 1 && verified[static_cast<size_t>(i)] == draft_ids[static_cast<size_t>(i + 1)]) {
                        ++accepted;
                    } else {
                        break;
                    }
                }
            }
            stats.suffix_accepted += accepted;
            const int commit_n = accepted + 1;
            pos += commit_n;

            const int prev_gen = static_cast<int>(generated.size());
            const int offer_cap = std::min(W - 1, std::max(0, max_tokens - prev_gen));
            int retained_acc = 0;
            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                const int32_t t = (i < accepted) ? draft_ids[static_cast<size_t>(i + 1)]
                                                 : verified[static_cast<size_t>(accepted)];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                    if (i < accepted) ++retained_acc;
                    if (pen_on) pen_hist.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            stats.drafts_offered += offer_cap;
            stats.drafts_accepted += retained_acc;
            if (!step_tokens.empty()) {
                const int next_cur = (accepted >= 1 && sp.tentative_cursor >= 0) ? (sp.tentative_cursor + commit_n) : -1;
                impl_->suffix.commit(static_cast<int>(step_tokens.size()), step_tokens.data(), next_cur);
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos < impl_->max_ctx) {
            if (!emit_one_width1(false)) break;
        }
    }

    impl_->ctx.wait_idle();
    const double t_end = now_sec();
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (impl_->prof_rounds && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        std::fprintf(stderr, "[PROFILE] rounds=%d avg_draft=%.2fms avg_target=%.2fms avg_taps=%.2fms suffix=%d/%d\n",
                     r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r,
                     stats.suffix_rounds, stats.suffix_accepted);
    }

    if (cache_prefix_override != nullptr) {
        impl_->cached_prompt = *cache_prefix_override;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        impl_->kv_valid_end = static_cast<int>(impl_->cached_prompt.size());
    } else {
        impl_->invalidate_cache();
    }
    return generated;
}

// ---- Multi-Request C1..C64 Continuous Batching API ----

bool GlimmerEngine::batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                                const SampleOptions& opts, int32_t& out_first_token,
                                bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                                std::string& out_err,
                                const std::function<void(int done, int total)>& on_prefill_chunk) {
    (void)on_prefill_chunk;
    out_reused_tokens = 0;
    if (slot < 0 || slot >= impl_->n_batch_slots) {
        out_err = "slot out of range";
        return false;
    }
    auto& st = impl_->slots[static_cast<size_t>(slot)];
    if (st.active) {
        out_err = "slot already active";
        return false;
    }
    if (slot == 0) impl_->invalidate_cache();
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || n_prompt + max_tokens > impl_->max_ctx) {
        out_err = "prompt + max_tokens exceeds max_context";
        return false;
    }
    impl_->ensure_global_kv_capacity(n_prompt + max_tokens);

    const double t0 = now_sec();
    const bool greedy = (opts.temperature <= 0.0f && !opts.penalties_active());
    const bool force_mm = (impl_->n_batch_slots > 1);
    const int chunk_cap = impl_->prefill_chunk;
    for (int off = 0; off < n_prompt; off += chunk_cap) {
        const int chunk = std::min(chunk_cap, n_prompt - off);
        const bool is_last = (off + chunk == n_prompt);
        const LogitMode lm = is_last ? (greedy ? LogitMode::LastGreedyArgmax : LogitMode::LastRaw)
                                     : LogitMode::None;
        impl_->forward_target_tokens(slot, prompt_ids.data() + off, chunk, off, lm, false, true, force_mm);
    }

    st = ActiveBatchSlot{};
    st.opts = opts;
    st.rng = std::mt19937_64(opts.seed ? opts.seed : 42ULL);
    if (opts.penalties_active() && !prompt_ids.empty()) st.pen_hist.push_back(prompt_ids.back());

    int32_t first_tok = 0;
    if (greedy) {
        first_tok = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr)[0];
    } else {
        first_tok = impl_->sample_row_cpu(0, opts, st.rng, opts.penalties_active() ? &st.pen_hist : nullptr);
    }
    if (opts.penalties_active()) st.pen_hist.push_back(first_tok);

    out_prompt_ms = (now_sec() - t0) * 1000.0;
    out_first_token = first_tok;

    const bool hit_eos = (first_tok == impl_->cfg.eos_id || first_tok == impl_->cfg.eot_id);
    out_done = (max_tokens <= 1 || hit_eos);
    if (!out_done) {
        st.active = true;
        st.max_tokens = max_tokens;
        st.generated = 1;
        st.pos = n_prompt;
        st.last_token = first_tok;
        st.start_t = now_sec();
    }
    return true;
}

bool GlimmerEngine::batch_step(std::vector<BatchSlotStep>& out_steps) {
    out_steps.clear();
    std::vector<int32_t> active_slots;
    std::vector<int32_t> slot_tokens;
    std::vector<int32_t> slot_positions;
    bool all_greedy = true;

    for (int s = 0; s < impl_->n_batch_slots; ++s) {
        const auto& st = impl_->slots[static_cast<size_t>(s)];
        if (!st.active) continue;
        active_slots.push_back(s);
        slot_tokens.push_back(st.last_token);
        slot_positions.push_back(st.pos);
        if (st.opts.temperature > 0.0f || st.opts.penalties_active()) all_greedy = false;
    }
    if (active_slots.empty()) return false;

    impl_->forward_batched_decode(active_slots, slot_tokens, slot_positions, all_greedy);

    const int32_t* argmax_p = static_cast<const int32_t*>(impl_->argmax_buf.cpu_ptr);
    for (size_t i = 0; i < active_slots.size(); ++i) {
        const int s = active_slots[i];
        auto& st = impl_->slots[static_cast<size_t>(s)];
        int32_t next_tok = 0;
        if (all_greedy) {
            next_tok = argmax_p[i];
        } else {
            next_tok = impl_->sample_row_cpu(static_cast<int>(i), st.opts, st.rng,
                                             st.opts.penalties_active() ? &st.pen_hist : nullptr);
        }
        st.pos += 1;
        st.generated += 1;
        st.last_token = next_tok;
        if (st.opts.penalties_active()) st.pen_hist.push_back(next_tok);

        const bool is_eos = (next_tok == impl_->cfg.eos_id || next_tok == impl_->cfg.eot_id);
        const bool hit_len = (st.generated >= st.max_tokens || st.pos >= impl_->max_ctx);

        BatchSlotStep bs{};
        bs.slot = s;
        bs.token_id = next_tok;
        bs.generated = st.generated;
        bs.finished = (is_eos || hit_len);
        if (bs.finished) {
            bs.finish_reason = is_eos ? "stop" : "length";
            bs.decode_ms = (now_sec() - st.start_t) * 1000.0;
            st.active = false;
        }
        out_steps.push_back(std::move(bs));
    }
    return true;
}

void GlimmerEngine::batch_cancel(int slot) {
    if (slot >= 0 && slot < impl_->n_batch_slots) {
        impl_->slots[static_cast<size_t>(slot)].active = false;
    }
}

int GlimmerEngine::batch_active_count() const {
    return impl_->active_slot_count();
}

bool GlimmerEngine::run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                                        const SampleOptions& opts,
                                        std::vector<std::vector<int32_t>>& out_generations,
                                        double& out_prefill_s, double& out_decode_s,
                                        double& out_agg_tok_s, double& out_p95_step_ms) {
    const int C = static_cast<int>(prompts.size());
    if (C <= 0 || C > impl_->n_batch_slots || max_tokens <= 0) return false;
    for (int s = 0; s < impl_->n_batch_slots; ++s) batch_cancel(s);

    out_generations.assign(static_cast<size_t>(C), {});
    const double tp0 = now_sec();
    for (int s = 0; s < C; ++s) {
        int32_t first_tok = 0;
        bool done = false;
        double pms = 0.0;
        int reused = 0;
        std::string err;
        if (!batch_admit(s, prompts[static_cast<size_t>(s)], max_tokens, opts, first_tok, done, pms, reused, err)) {
            return false;
        }
        out_generations[static_cast<size_t>(s)].push_back(first_tok);
    }
    const double tp1 = now_sec();
    out_prefill_s = tp1 - tp0;

    std::vector<double> step_ms;
    int total_step_tokens = 0;
    const double td0 = now_sec();
    std::vector<BatchSlotStep> steps;
    while (batch_active_count() > 0) {
        const double s0 = now_sec();
        if (!batch_step(steps)) break;
        step_ms.push_back((now_sec() - s0) * 1000.0);
        for (const auto& st : steps) {
            out_generations[static_cast<size_t>(st.slot)].push_back(st.token_id);
            ++total_step_tokens;
        }
    }
    const double td1 = now_sec();
    out_decode_s = td1 - td0;
    out_agg_tok_s = (out_decode_s > 0.0) ? (static_cast<double>(total_step_tokens) / out_decode_s) : 0.0;
    if (!step_ms.empty()) {
        std::sort(step_ms.begin(), step_ms.end());
        const size_t idx = std::min(step_ms.size() - 1, static_cast<size_t>(std::ceil(0.95 * step_ms.size())) - 1);
        out_p95_step_ms = step_ms[idx];
    } else {
        out_p95_step_ms = 0.0;
    }
    return true;
}

} // namespace strata::glimmer
