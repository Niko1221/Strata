// Clean-room CUDA Selective Non-Sensitive Dense Prefill (ARCH-19b) for Hy4.1-Flash GGUF:
//   - Strict allowlist classifier (DenseProjSensitivity) protecting sensitive projections & blk.0 / blk.42
//   - Blackwell sm_120a: block-32 MXFP8 (E4M3 + UE8M0) via cublasLt VEC32_UE8M0 + native mxf8f6f4 PTX
//   - Ada sm_89: selective block-32 FP8 E4M3 128x128x64 cp.async TC (reused <= 96 MiB scratch, 0 extra VRAM)
//   - Ampere sm_86: selective exact block-32 Q8_0 x Q8_1 & Q8_0_Packed x Q8_1 INT8 TC (#10804-safe, W8A8=OFF)
//   - Shared pre-quantized activation reuse across sibling projections (quantize X ONCE per layer!)
//   - Optional Unabsorbed Flash-MLA Prefill helper for SWA-64h win-512 (2.1x-2.4x fewer attention FLOPs)
//
// Hard Per-Arch Invariants:
//   - sm_86 (RTX 3090 / 3060): per-row W8A8 is STRICTLY OFF (#10804 128K needle-recall invariant).
//   - sm_121 / integrated UMA (DGX Spark GB10): W8A8 / I8_KQUANTS / MXFP8 are STRICTLY OFF.
//   - sm_60 (Pascal GP100): ZERO IDP4A instructions; all low-precision prefill paths disabled.
//   - M < 128 (decode / verify): ALWAYS exact FP16/BF16/FP32 (0-ULP decode/verify invariance).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::hy4_flash::selective_dense_pp {

/// Quantization type IDs matching GGUF tensor metadata & internal dense packed layouts.
constexpr int kTypeF32         = 0;
constexpr int kTypeF16         = 1;
constexpr int kTypeQ8_0        = 8;
constexpr int kTypeBF16        = 30;
constexpr int kTypeQ8_0_Packed = 108;  ///< 16B-aligned DenseQ8Block256 (256 B qs + 16 B fp16 scales = 272 B)

/// KV cache storage format IDs matching Hy4.1 attention contracts.
constexpr int kKvFormatF32 = 0;
constexpr int kKvFormatF16 = 1;

/// Strict selective eligibility thresholds (Rule-2 & ARCH-19b).
constexpr int kMinSelectiveM     = 128;   ///< M < 128 stays 0-ULP exact (protects decode & verify)
constexpr int kMinSelectiveDim   = 1536;  ///< N >= 1536 and K >= 1536 (eliminates small-matrix overhead)
constexpr int kMinSelectiveLayer = 1;     ///< blk.0.* (first dense layer) ALWAYS stays exact
constexpr int kMaxSelectiveLayer = 41;    ///< blk.42.* (MTP draft block) ALWAYS stays exact

/// Ada sm_89 reused FP8 scratch ceiling (prevents 4090 mla_output VRAM duplication).
constexpr std::size_t kAdaReusedFp8ScratchCapBytes = 96u * 1024u * 1024u;

/// Quality gates (per-projection KLD <= 0.001, full-model Golden-36 KLD <= 0.005).
constexpr double kMaxPerProjKld  = 0.0010;
constexpr double kMaxGolden36Kld = 0.0050;

/// MatSite bit positions mirroring strata::hy4_flash::MatSite (mat.hpp) without pulling private headers.
constexpr unsigned kMatSiteQA       = 1u << 0;
constexpr unsigned kMatSiteQB       = 1u << 1;
constexpr unsigned kMatSiteKVA      = 1u << 2;
constexpr unsigned kMatSiteAttnGate = 1u << 3;
constexpr unsigned kMatSiteWO       = 1u << 4;
constexpr unsigned kMatSiteMixes    = 1u << 5;
constexpr unsigned kMatSiteEngramKV = 1u << 6;
constexpr unsigned kMatSiteFFNGU    = 1u << 7;
constexpr unsigned kMatSiteFFNDown  = 1u << 8;
constexpr unsigned kMatSiteRoutedDn = 1u << 9;
constexpr unsigned kMatSiteRoutedUp = 1u << 10;
constexpr unsigned kMatSiteShexpGU  = 1u << 11;
constexpr unsigned kMatSiteShexpDn  = 1u << 12;

/// Exhaustive dense projection taxonomy for strict allowlist classification.
enum class DenseProjKind : int {
    Unknown      = 0,
    // Strictly allowlisted giant low-sensitivity projections (layers 1..41, M>=128, N>=1536, K>=1536):
    AttnGate     = 1,   ///< attn_gate.weight (3072 -> 16384 / 8192)
    AttnOutput   = 2,   ///< attn_output.weight / o_proj (16384 / 8192 -> 3072)
    ShexpGate    = 3,   ///< ffn_gate_shexp.weight (3072 -> 1536)
    ShexpUp      = 4,   ///< ffn_up_shexp.weight (3072 -> 1536)
    ShexpDown    = 5,   ///< ffn_down_shexp.weight (1536 -> 3072)
    AttnQB       = 6,   ///< attn_q_b.weight (1536 -> 12288 / 6144)
    // Optional A/B KLD-gated projection (OFF by default):
    AttnKVA      = 7,   ///< attn_kv_a_mqa.weight (3072 -> 576)
    // Always-exact sensitive projections (NEVER quantized in low-precision prefill):
    FirstLayer   = 10,  ///< blk.0.*
    HcFn         = 11,  ///< hc_attn_fn / hc_ffn_fn / output_hc_fn
    Router       = 12,  ///< ffn_gate_inp
    AttnQA       = 13,  ///< attn_q_a
    Indexer      = 14,  ///< indexer.* / indexer_compressor_*
    Engram       = 15,  ///< engram_*
    LmHead       = 16,  ///< output.weight
    RoutedLatent = 17,  ///< ffn_routed_down / ffn_routed_up
    DenseFfn     = 18,  ///< ffn_gate / ffn_up / ffn_down (blk.0)
    MtpLayer     = 19,  ///< blk.42.*
    AttnKB       = 20,  ///< attn_k_b
    AttnVB       = 21,  ///< attn_v_b
};

/// Sensitivity classification outcome.
enum class DenseProjSensitivity : int {
    SensitiveExact   = 0,  ///< MUST stay exact FP16/BF16/FP32
    LowSensFast      = 1,  ///< Eligible for selective fast low-precision TC prefill
    OptionalKldGated = 2,  ///< Opt-in A/B KLD-gated projection (attn_kv_a)
};

/// Per-architecture fast dense prefill backend (strict per-generation separation).
enum class ArchFastPath : int {
    Disabled             = 0,  ///< sm_60 (0 IDP4A), sm_61..sm_75, sm_121 (GB10), or UMA
    AmpereSm86Block32Int8 = 1, ///< sm_86 / sm_87: exact block-32 Q8_0 x Q8_1 INT8 TC (#10804-safe!)
    AdaSm89Block32Fp8    = 2,  ///< sm_89: selective block-32 FP8 E4M3 128x128x64 TC
    BlackwellSm120Mxfp8  = 3,  ///< sm_120 discrete: selective block-32 MXFP8 (E4M3 + UE8M0) TC
};

/// Activation quantization format for zero-requantization sharing across sibling projections.
enum class ActFormat : int {
    None          = 0,
    Mxfp8Swizzled = 1,  ///< E4M3 [M, K] + 128x4 swizzled UE8M0 scales (cublasLt VEC32_UE8M0)
    Mxfp8Linear   = 2,  ///< E4M3 [M, K] + row-major [M, K/32] UE8M0 scales (native sm_120a mxf8f6f4)
    Fp8Block32    = 3,  ///< E4M3 [M, K] + row-major [M, K/32] FP32 scales (Ada sm_89 128x128x64)
    Q8_1Block32   = 4,  ///< int8 [M, K] + row-major [M, K/32] FP32 scales (Ampere sm_86 block-32)
};

/// Ada sm_89 FP8 E4M3 Tensor-Core accumulator mode.
enum class Sm89AccumMode : int {
    Fp32Accum = 0,  ///< mma.sync.m16n8k32.f32.e4m3.e4m3.f32 (default: highest KLD precision)
    Fp16Block = 1,  ///< mma.sync.m16n8k32.f16.e4m3.e4m3.f16 per k=32 -> FP32 outer accum (opt-in)
};

/// Query descriptor for strict allowlist sensitivity classification.
struct DenseProjQuery {
    DenseProjKind kind = DenseProjKind::Unknown;
    int layer_idx      = -1;                  ///< 0..42 (-1 for top-level tensors like output.weight)
    int M              = 0;                   ///< token count
    int N              = 0;                   ///< output dimension (weight rows)
    int K              = 0;                   ///< input dimension (weight cols)
    int weight_type    = kTypeBF16;           ///< kTypeBF16, kTypeQ8_0, kTypeQ8_0_Packed, kTypeF16, kTypeF32
    bool allow_kv_a    = false;               ///< opt-in A/B KLD gate for attn_kv_a_mqa
    int min_layer      = kMinSelectiveLayer;  ///< inclusive lower layer bound (1 => protects blk.0)
    int max_layer      = kMaxSelectiveLayer;  ///< inclusive upper layer bound (41 => protects blk.42 MTP)
};

/// Pure constexpr per-architecture backend selector enforcing ALL safety invariants:
///   - sm_121 / integrated UMA (GB10): STRICTLY Disabled (W8A8/I8_KQUANTS/MXFP8=OFF).
///   - sm_60..sm_75: STRICTLY Disabled (0 IDP4A on sm_60).
///   - sm_86 / sm_87: AmpereSm86Block32Int8 (NEVER per-row W8A8, #10804-safe).
///   - sm_89: AdaSm89Block32Fp8.
///   - sm_120 discrete (!integrated): BlackwellSm120Mxfp8.
constexpr ArchFastPath select_arch_fast_path(int cc, bool integrated, int weight_type = kTypeQ8_0) noexcept {
    if (integrated) return ArchFastPath::Disabled;
    if (cc == 121) return ArchFastPath::Disabled;
    if (weight_type != kTypeBF16 && weight_type != kTypeF16 &&
        weight_type != kTypeQ8_0 && weight_type != kTypeQ8_0_Packed) {
        return ArchFastPath::Disabled;
    }
    if (cc == 120) return ArchFastPath::BlackwellSm120Mxfp8;
    if (cc == 89)  return ArchFastPath::AdaSm89Block32Fp8;
    if (cc == 86 || cc == 87) return ArchFastPath::AmpereSm86Block32Int8;
    return ArchFastPath::Disabled;
}

/// Pure constexpr check whether a weight type can enter selective low-precision prefill.
constexpr bool weight_type_supported(int weight_type) noexcept {
    return weight_type == kTypeBF16 || weight_type == kTypeF16 ||
           weight_type == kTypeQ8_0 || weight_type == kTypeQ8_0_Packed;
}

/// Pure constexpr check whether a projection kind is in the strict 5-family allowlist.
constexpr bool is_allowlisted_proj_kind(DenseProjKind kind, bool allow_kv_a = false) noexcept {
    switch (kind) {
        case DenseProjKind::AttnGate:
        case DenseProjKind::AttnOutput:
        case DenseProjKind::ShexpGate:
        case DenseProjKind::ShexpUp:
        case DenseProjKind::ShexpDown:
        case DenseProjKind::AttnQB:
            return true;
        case DenseProjKind::AttnKVA:
            return allow_kv_a;
        default:
            return false;
    }
}

/// Map `MatSite` bitmask (from mat.hpp) + layer index directly to `DenseProjKind` for zero-friction Stage-2 wiring.
constexpr DenseProjKind proj_kind_from_mat_site(unsigned mat_site_bit, int layer_idx) noexcept {
    if (layer_idx == 0) return DenseProjKind::FirstLayer;
    if (layer_idx > kMaxSelectiveLayer) return DenseProjKind::MtpLayer;
    switch (mat_site_bit) {
        case kMatSiteAttnGate: return DenseProjKind::AttnGate;
        case kMatSiteWO:       return DenseProjKind::AttnOutput;
        case kMatSiteShexpGU:  return DenseProjKind::ShexpGate;  // Gate & Up share identical eligibility & X!
        case kMatSiteShexpDn:  return DenseProjKind::ShexpDown;
        case kMatSiteQB:       return DenseProjKind::AttnQB;
        case kMatSiteKVA:      return DenseProjKind::AttnKVA;
        case kMatSiteQA:       return DenseProjKind::AttnQA;
        case kMatSiteMixes:    return DenseProjKind::HcFn;
        case kMatSiteEngramKV: return DenseProjKind::Engram;
        case kMatSiteFFNGU:
        case kMatSiteFFNDown:  return DenseProjKind::DenseFfn;
        case kMatSiteRoutedDn:
        case kMatSiteRoutedUp: return DenseProjKind::RoutedLatent;
        default:               return DenseProjKind::Unknown;
    }
}

/// Parse a GGUF tensor name (e.g. "blk.14.attn_gate.weight", "output.weight", "blk.0.attn_gate.weight")
/// into `DenseProjKind` and optional parsed `out_layer` (-1 if non-block tensor).
DenseProjKind classify_tensor_name(const char* name, int* out_layer = nullptr) noexcept;

/// Strict allowlist sensitivity classifier. Returns `LowSensFast` ONLY when ALL safety conditions pass:
///   - layer_idx in [min_layer, max_layer] (default [1, 41]: protects blk.0 and blk.42 MTP!)
///   - M >= 128 (protects decode & verify)
///   - K >= 1536, K % 64 == 0
///   - N >= 1536 (or N >= 512 ONLY for optional A/B KLD-gated AttnKVA when allow_kv_a == true)
///   - weight_type in {BF16, F16, Q8_0, Q8_0_Packed} (F32 NEVER quantized)
///   - kind in strict 5-family allowlist {AttnGate, AttnOutput, ShexpGate, ShexpUp, ShexpDown, AttnQB}
constexpr DenseProjSensitivity classify_projection(const DenseProjQuery& q) noexcept {
    if (q.layer_idx < q.min_layer || q.layer_idx > q.max_layer) {
        return DenseProjSensitivity::SensitiveExact;
    }
    if (q.M < kMinSelectiveM || q.K < kMinSelectiveDim || (q.K & 63) != 0 || q.N <= 0) {
        return DenseProjSensitivity::SensitiveExact;
    }
    if (!weight_type_supported(q.weight_type)) {
        return DenseProjSensitivity::SensitiveExact;
    }
    if (q.kind == DenseProjKind::AttnKVA) {
        if (q.allow_kv_a && q.N >= 512) return DenseProjSensitivity::OptionalKldGated;
        return DenseProjSensitivity::SensitiveExact;
    }
    if (q.N < kMinSelectiveDim) {
        return DenseProjSensitivity::SensitiveExact;
    }
    if (is_allowlisted_proj_kind(q.kind, false)) {
        return DenseProjSensitivity::LowSensFast;
    }
    return DenseProjSensitivity::SensitiveExact;
}

constexpr bool is_eligible_for_fast_pp(const DenseProjQuery& q) noexcept {
    const DenseProjSensitivity s = classify_projection(q);
    return s == DenseProjSensitivity::LowSensFast || s == DenseProjSensitivity::OptionalKldGated;
}

/// Device capability & safety invariant snapshot.
struct DeviceProfile {
    int cc = 0;
    int sm_count = 0;
    bool integrated = false;
    double vram_gib = 0.0;
    ArchFastPath default_path = ArchFastPath::Disabled;
    bool allow_per_row_w8a8 = false;        ///< Strictly false on sm_86 (#10804) & sm_121 (GB10)
    bool cublaslt_mxfp8_available = false;  ///< CUDA 12.8+ discrete sm_120 VEC32_UE8M0
    bool native_mxfp8_available = false;    ///< Discrete sm_120 native mxf8f6f4 PTX kernel
    bool sm89_fp8_available = false;        ///< sm_89+ block-32 FP8 E4M3 TC kernel
    bool sm86_int8_available = false;       ///< sm_80+ exact block-32 Q8_0 x Q8_1 INT8 TC kernel
};

/// Shared pre-quantized activation view (quantize X ONCE per layer, reuse across sibling projections!).
struct QuantizedAct {
    ActFormat format = ActFormat::None;
    void* data       = nullptr;   ///< [M, K] E4M3 or int8 bytes (16B aligned)
    void* scales     = nullptr;   ///< UE8M0 (swizzled or linear) or FP32 block-32 scales
    int M            = 0;
    int K            = 0;
    int s_tiles      = 0;         ///< ceil((K/32) / 4) for 128x4 swizzled UE8M0
    std::uint64_t stamp = 0;      ///< Activation generation stamp (matches MatIn::stamp)
    Sm89AccumMode accum_mode = Sm89AccumMode::Fp32Accum;
};

/// KLD & cosine-similarity quality gate report.
struct KldReport {
    double mean_kld        = 0.0;
    double max_kld         = 0.0;
    double cosine_sim      = 0.0;
    double max_abs_diff    = 0.0;
    double top1_match_rate = 0.0;
    bool pass_per_proj     = false;  ///< mean_kld <= kMaxPerProjKld (0.001)
    bool pass_golden36     = false;  ///< mean_kld <= kMaxGolden36Kld (0.005)
};

/// Zero-env dispatch & VRAM telemetry counters (Rule-2 sign-off evidence).
struct Stats {
    std::uint64_t classified_fast_calls    = 0;
    std::uint64_t classified_exact_calls   = 0;
    std::uint64_t sm120_mxfp8_lt_calls     = 0;
    std::uint64_t sm120_mxfp8_native_calls = 0;
    std::uint64_t sm120_weight_cache_hits  = 0;
    std::uint64_t sm120_transient_packs    = 0;
    std::uint64_t sm89_fp8_calls           = 0;
    std::uint64_t sm89_transient_packs     = 0;
    std::uint64_t sm86_block32_i8_calls    = 0;
    std::uint64_t sm86_w8a8_blocked        = 0;
    std::uint64_t gb10_blocked             = 0;
    std::uint64_t act_quant_calls          = 0;
    std::uint64_t act_quant_reused         = 0;
    std::uint64_t unabsorbed_swa_calls     = 0;
    std::uint64_t persistent_cache_bytes   = 0;
};

/// Device & buffer sizing queries.
DeviceProfile query_device_profile(int dev = -1) noexcept;
std::size_t act_quant_bytes(ActFormat fmt, int M, int K) noexcept;
std::size_t weight_pack_bytes(ActFormat fmt, int N, int K) noexcept;

/// Quantize FP32 activation matrix X[M, K] ONCE into `dst_buf` for zero-requantization reuse across siblings.
bool quantize_activation(const float* x_f32, int M, int K, ActFormat fmt,
                         void* dst_buf, std::size_t dst_bytes,
                         QuantizedAct& out_act, void* stream,
                         std::uint64_t stamp = 0,
                         Sm89AccumMode mode = Sm89AccumMode::Fp32Accum);

/// Host KLD / cosine / top-1 evaluator (FP64 log-sum-exp softmax over n_rows x cols).
KldReport evaluate_kld(const float* ref_out, const float* test_out, int n_rows, int cols,
                       double per_proj_limit = kMaxPerProjKld,
                       double golden36_limit = kMaxGolden36Kld) noexcept;

/// Unified drop-in selective dense prefill executor sharing caller's `wscratch` & `cublas_workspace`
/// (strictly 0 B extra persistent VRAM by default!).
class SelectiveDensePrefill {
public:
    SelectiveDensePrefill();
    ~SelectiveDensePrefill();
    SelectiveDensePrefill(const SelectiveDensePrefill&) = delete;
    SelectiveDensePrefill& operator=(const SelectiveDensePrefill&) = delete;

    /// Initialize with caller-owned stream, weight scratch (reused from MatCtx::wscratch -> 0 B extra VRAM!),
    /// and cuBLAS workspace. Does NOT allocate persistent caches unless `set_weight_cache_budget` is > 0.
    bool init_external(void* stream, void* wscratch, std::size_t wscratch_bytes,
                       void* cublas_workspace, std::size_t cublas_ws_bytes, std::string& err);

    /// Rebind stream without destroying handles or caches.
    bool set_stream(void* stream);

    /// Reset per-block / per-pass activation reuse cache (call once at `mat_pass_begin`).
    void begin_pass() noexcept;

    /// Configure optional bounded weight cache for multi-chunk prompts on surplus-VRAM GPUs.
    /// Default is `0` bytes (strictly 0 extra persistent VRAM; transient pack into `wscratch`).
    void set_weight_cache_budget(std::size_t budget_bytes, std::size_t vram_reserve_bytes = (4ull << 30));
    void clear_weight_cache();
    std::size_t weight_cache_bytes() const noexcept;

    /// Optional policy knobs (defaults are Rule-2 zero-env safe).
    void set_allow_kv_a(bool allow) noexcept;
    void set_sm89_accum_mode(Sm89AccumMode mode) noexcept;
    void set_force_arch_path(ArchFastPath forced) noexcept;  ///< For cross-arch testing; Disabled = auto
    void set_force_native_sm120(bool force_native) noexcept; ///< Test native mxf8f6f4 PTX vs cublasLt

    /// True if `q` passes BOTH the strict sensitivity allowlist AND the active device architecture gate.
    bool can_run(const DenseProjQuery& q) const noexcept;

    /// Execute `Y[M, N] = X[M, K] * W[N, K]^T` on the active architecture's fast path if `q` is eligible.
    /// Returns `false` (launching nothing) when `q` is SensitiveExact or unsupported so caller stays on exact FP16/BF16!
    /// If `act_scratch == nullptr`, carves quantized activation from `wscratch` and row-slabs `N` automatically.
    bool gemm(const DenseProjQuery& q, const float* x_f32, const void* weights, float* y_f32,
              void* act_scratch = nullptr, std::size_t act_scratch_bytes = 0, std::uint64_t act_stamp = 0);

    /// Execute with a caller-owned pre-quantized activation `x_q` (zero re-quantization across siblings!).
    bool gemm_prequant(const DenseProjQuery& q, const QuantizedAct& x_q, const void* weights, float* y_f32);

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

// ---------------------------------------------------------------------------------------------------------------
// Direct Low-Level Per-Arch Kernels (for explicit cross-arch silicon testing & Stage-2 direct calls)
// ---------------------------------------------------------------------------------------------------------------

/// Blackwell sm_120a native `kind::mxf8f6f4` block-32 MXFP8 128x128x64 GEMM (plain linear UE8M0 scales).
bool run_sm120_mxfp8_native_packed(const QuantizedAct& x_mxfp8_lin,
                                   const std::uint8_t* w_fp8, const std::uint8_t* w_ue8m0,
                                   float* y_f32, int N_slab, int ldy, void* stream);

/// Ada sm_89 native FP8 E4M3 128x128x64 cp.async GEMM (reused scratch, row-slab aware via ldy).
bool run_sm89_fp8_packed(const QuantizedAct& x_fp8,
                         const std::uint8_t* w_fp8, const float* w_sc,
                         float* y_f32, int N_slab, int ldy, void* stream);

/// Ampere sm_86 exact block-32 Q8_0 (type=8) or Q8_0_Packed (type=108) x Q8_1 INT8 TC 128x128x64 GEMM (#10804-safe).
bool run_sm86_block32_q8(const QuantizedAct& x_q8, const void* weights, int weight_type,
                         float* y_f32, int N_slab, int ldy, void* stream);

/// Pack weights [row0, row0 + N_slab) of BF16 / F16 / Q8_0 / Q8_0_Packed into target `ActFormat` (or Q8_0_Packed).
bool pack_weights_to_fp8_or_mxfp8(const void* src_weights, int weight_type,
                                  int row0, int N_slab, int K,
                                  ActFormat dst_fmt, void* dst_buf, std::size_t dst_bytes,
                                  void*& out_q, void*& out_sc, void* stream,
                                  Sm89AccumMode mode = Sm89AccumMode::Fp32Accum);

/// Pack BF16 / F16 weights [row0, row0 + N_slab) into 16B-aligned DenseQ8Block256 (type=108) for sm_86 INT8 TC.
bool pack_weights_to_q8_packed(const void* src_weights, int weight_type,
                               int row0, int N_slab, int K,
                               void* dst_q8_packed, void* stream);

// ---------------------------------------------------------------------------------------------------------------
// Optional Unabsorbed Flash-MLA Prefill Helper (SWA-64h win-512: 2.1x-2.4x Fewer Attention FLOPs!)
// ---------------------------------------------------------------------------------------------------------------

/// Parameters for Unabsorbed Sliding-Window Flash-MLA Prefill (`attention.cu` currently runs absorbed MLA
/// at 576/512 dims during prefill; unabsorbed runs at 192/256 dims -> 2.1x-2.4x fewer attention FLOPs!).
/// Computes mathematically identical output to `mla_absorb(q, wk_b) + mla_attention(q_abs, q_pe, kv_cmpr, k_pe, wv_b)`.
struct UnabsorbedSwaParams {
    const float* q       = nullptr;  ///< [n_tok, n_head, qk_head] FP32 (first `nope` channels = q_nope)
    const float* q_pe    = nullptr;  ///< [n_tok, n_head, n_rot] FP32 (already RoPE-rotated!)
    const void* kv_cmpr  = nullptr;  ///< [n_kv, kv_lora] (FP32 if kv_format==0, FP16 if kv_format==1)
    const void* k_pe     = nullptr;  ///< [n_kv, n_rot]   (same dtype as kv_cmpr, shared across heads)
    int kv_format        = kKvFormatF16;
    const void* wk_b     = nullptr;  ///< [n_head, kv_lora, nope] (BF16, F16, F32, or Q8_0)
    int wk_b_type        = kTypeBF16;
    const void* wv_b     = nullptr;  ///< [n_head, v_head, kv_lora] (BF16, F16, F32, or Q8_0)
    int wv_b_type        = kTypeBF16;
    const float* sinks   = nullptr;  ///< optional [n_head] FP32 attention sink logits
    const std::int32_t* q_pos  = nullptr; ///< [n_tok] int32 query positions
    const std::int32_t* kv_pos = nullptr; ///< [n_kv] int32 key positions
    int n_tok            = 0;
    int n_kv             = 0;
    int n_head           = 64;
    int kv_lora          = 512;
    int qk_head          = 192;      ///< nope + n_rot (<= 256)
    int nope             = 128;      ///< 128 (or 192)
    int n_rot            = 64;       ///< 64
    int v_head           = 256;      ///< 256 (or 128)
    int causal_window    = 512;      ///< SWA window (e.g. 512)
    float kq_scale       = 0.0f;     ///< 1 / sqrt(qk_head)
    float* out           = nullptr;  ///< [n_tok, n_head, v_head] FP32 token-major output
    void* scratch        = nullptr;  ///< caller-owned transient scratch (0 B extra persistent VRAM!)
    std::size_t scratch_bytes = 0;
    int max_kv_tile      = 1024;     ///< query-chunk KV tile cap bounding transient scratch (e.g. <= 96 MiB)
};

/// Required transient scratch bytes for `run_unabsorbed_swa_prefill`.
std::size_t unabsorbed_swa_scratch_bytes(int n_head, int kv_lora, int nope, int v_head,
                                         int max_kv_tile = 1024) noexcept;

/// True if parameters & device support Unabsorbed Flash-MLA SWA Prefill (recommends n_tok >= 128 & sliding window).
bool can_run_unabsorbed_swa(const UnabsorbedSwaParams& p) noexcept;

/// Execute Unabsorbed Flash-MLA SWA Prefill using caller's transient scratch (0 B persistent VRAM!).
bool run_unabsorbed_swa_prefill(const UnabsorbedSwaParams& p, void* cublas_handle, void* stream);

/// Telemetry accessors.
Stats stats() noexcept;
void reset_stats() noexcept;

}  // namespace strata::hy4_flash::selective_dense_pp
