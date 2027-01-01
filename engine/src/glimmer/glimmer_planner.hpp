#pragma once
// engine/src/glimmer/glimmer_planner.hpp - Whole-PC placement solver & per-arch tuning table.
//
// Pure-CPU, deterministic planner for Muse-Glimmer 1.5 (52 layers: 39 SWA + 13 global,
// 78 FFN groups/layer, hidden=6656, n_ff=19968, n_head=32, n_kv=2, head_dim=128).
//
// Guarantees:
//   - Separate entries for BW_BIG (SM120 >= 160 SMs), BW_SMALL (SM120 < 160 SMs),
//     GB10 (SM121 UMA — strictly separate from SM120!), HOPPER, ADA, AMPERE, TURING,
//     VOLTA, plus RDNA4/RDNA3/RDNA35/RDNA2/ARC_B70 placeholders.
//   - Never silently shrinks requested context or parallel slots: spills FFN groups
//     to CPU or global KV pages to Tier-1 RAM / Tier-2 NVMe instead.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::glimmer {

inline constexpr int kGlimmerLayers = 52;
inline constexpr int kGlimmerGlobalLayers = 13;
inline constexpr int kGlimmerMaxGpus = 8;
inline constexpr int kGlimmerSwaLayers = 39;
inline constexpr int kGlimmerFfnGroups = 78;
inline constexpr int kGlimmerKvHeads = 2;
inline constexpr int kGlimmerHeadDim = 128;
inline constexpr int kGlimmerSwaWindow = 2048;
inline constexpr int kGlimmerSlotPiece = 1024;   // largest prompt piece with 2..15 concurrent slots (#11809)
inline constexpr int kGlimmerGlobalPageTokens = 64;

inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kBitplaneHeadBytes = 768ull * kMiB; // ~725 MiB exact 2-stage bit-plane LM head

enum class GlimmerArchClass : int {
    BwBig = 0,     // SM120 >= 160 SMs (RTX 5090 / RTX PRO 6000)
    BwSmall,       // SM120 < 160 SMs (RTX 5070 / 5060 Ti / 5060)
    Gb10,          // SM121 DGX Spark UMA (strictly separate from SM120)
    Hopper,        // SM90 (H100 / H200)
    Ada,           // SM89 (RTX 4090 / 4080 / 4070 / 4060)
    Ampere,        // SM80 / SM86 (A100 / RTX 3090 / 3080 / 3060)
    Turing,        // SM75 (RTX 20 series)
    Volta,         // SM70 (V100)
    Pascal,        // SM61 (GTX 1080 Ti / 1070 / Tesla P40)
    Rdna4,         // AMD RDNA4 placeholder
    Rdna3,         // AMD RDNA3 placeholder
    Rdna35,        // AMD RDNA3.5 placeholder
    Rdna2,         // AMD RDNA2 placeholder
    ArcB70,        // Intel Arc B-Series placeholder
    Unknown,
};

enum class GlimmerKvFormat : int {
    Auto = 0,
    Fp16,
    Q8_0,
    Q5_0,
    Q4_1,
    Nvfp4,
    Q4_0,
};

enum class GlimmerDraftPolicy : int {
    Auto = 0,
    On,
    Off,
};

enum class GlimmerVisionPolicy : int {
    Auto = 0,
    Cpu,
    Gpu,
};

enum class GlimmerVisionMode : int {
    Disabled = 0,
    Cpu,
    GpuLazy,
};

struct GlimmerArchTuning {
    GlimmerArchClass arch = GlimmerArchClass::Unknown;
    const char* name = "unknown";
    bool supports_native_nvfp4_kv = false;
    bool supports_fp8_tc = false;
    bool prefers_layer_outer_prefill = false;
    bool prefers_selective_cpu_split = false;
    int default_prefill_chunk = 256;
    int max_draft_block = 16;
    int preferred_batch_chunk = 16;
    uint64_t uma_os_reserve_bytes = 6ull * kGiB;
    uint64_t pinned_soft_reserve_bytes = 640ull * kMiB;
    uint64_t pinned_hard_reserve_bytes = 160ull * kMiB;
};

inline const char* glimmer_arch_name(GlimmerArchClass a) noexcept {
    switch (a) {
        case GlimmerArchClass::BwBig:   return "bw_big";
        case GlimmerArchClass::BwSmall: return "bw_small";
        case GlimmerArchClass::Gb10:    return "gb10_uma";
        case GlimmerArchClass::Hopper:  return "hopper";
        case GlimmerArchClass::Ada:     return "ada";
        case GlimmerArchClass::Ampere:  return "ampere";
        case GlimmerArchClass::Turing:  return "turing";
        case GlimmerArchClass::Volta:   return "volta";
        case GlimmerArchClass::Pascal:  return "pascal";
        case GlimmerArchClass::Rdna4:   return "rdna4";
        case GlimmerArchClass::Rdna3:   return "rdna3";
        case GlimmerArchClass::Rdna35:  return "rdna35";
        case GlimmerArchClass::Rdna2:   return "rdna2";
        case GlimmerArchClass::ArcB70:  return "arc_b70";
        default:                        return "unknown";
    }
}

inline const char* glimmer_kv_format_name(GlimmerKvFormat fmt) noexcept {
    switch (fmt) {
        case GlimmerKvFormat::Fp16:  return "fp16";
        case GlimmerKvFormat::Q8_0:  return "q8_0";
        case GlimmerKvFormat::Q5_0:  return "q5_0";
        case GlimmerKvFormat::Q4_1:  return "q4_1";
        case GlimmerKvFormat::Nvfp4: return "nvfp4";
        case GlimmerKvFormat::Q4_0:  return "q4_0";
        default:                     return "auto";
    }
}

inline bool glimmer_arch_is_ampere_plus(GlimmerArchClass a) noexcept {
    switch (a) {
        case GlimmerArchClass::BwBig:
        case GlimmerArchClass::BwSmall:
        case GlimmerArchClass::Gb10:
        case GlimmerArchClass::Hopper:
        case GlimmerArchClass::Ada:
        case GlimmerArchClass::Ampere:
            return true;
        default:
            return false;
    }
}

inline bool glimmer_arch_is_blackwell(GlimmerArchClass a) noexcept {
    switch (a) {
        case GlimmerArchClass::BwBig:
        case GlimmerArchClass::BwSmall:
        case GlimmerArchClass::Gb10:
            return true;
        default:
            return false;
    }
}

inline bool glimmer_arch_is_hip(GlimmerArchClass a) noexcept {
    switch (a) {
        case GlimmerArchClass::Rdna4:
        case GlimmerArchClass::Rdna3:
        case GlimmerArchClass::Rdna35:
        case GlimmerArchClass::Rdna2:
            return true;
        default:
            return false;
    }
}

inline bool glimmer_arch_is_hip_wmma(GlimmerArchClass a) noexcept {
    switch (a) {
        case GlimmerArchClass::Rdna4:
        case GlimmerArchClass::Rdna3:
        case GlimmerArchClass::Rdna35:
            return true;
        default:
            return false;
    }
}

// Returns true ONLY when the native LM head exceeds the ~4.5 bpw footprint of the
// 4-bit bit-plane LM head (Q5_0, Q5_1, Q8_0, Q5_K, Q6_K).
// Mirrors strata::glimmer::bphead::is_beneficial_for_qtype().
inline bool glimmer_qtype_benefits_from_bitplane_head(int qtype) noexcept {
    switch (qtype) {
        case 6:  // Q5_0 (5.5 bpw)
        case 7:  // Q5_1 (6.0 bpw)
        case 8:  // Q8_0 (8.5 bpw)
        case 13: // Q5_K (5.5 bpw)
        case 14: // Q6_K (6.56 bpw)
            return true;
        default:
            return false;
    }
}

// Compute workspace / activation scratch budget calibrated to actual engine allocations
// (~110 MiB fixed + ~360 KiB/tok activation buffers + safety cushion; GL-04).
inline uint64_t estimate_prefill_scratch_bytes(int prefill_chunk) noexcept {
    if (prefill_chunk <= 64)   return 160ull * kMiB;
    if (prefill_chunk <= 128)  return 192ull * kMiB;
    if (prefill_chunk <= 256)  return 256ull * kMiB;
    if (prefill_chunk <= 512)  return 352ull * kMiB;
    if (prefill_chunk <= 1024) return 544ull * kMiB;
    if (prefill_chunk <= 2048) return 928ull * kMiB;
    return 1664ull * kMiB; // 4096-token chunk
}

// Per-GPU-generation tuning table (strictly separates SM120 BW_BIG/BW_SMALL and SM121 GB10).
inline GlimmerArchTuning glimmer_arch_tuning(GlimmerArchClass arch) noexcept {
    switch (arch) {
        case GlimmerArchClass::BwBig:
            return {arch, "bw_big", true,  true,  false, false, 256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::BwSmall:
            return {arch, "bw_small", true,  true,  true,  true,  256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Gb10:
            return {arch, "gb10_uma", true,  true,  true,  false, 256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Hopper:
            return {arch, "hopper",   false, true,  false, false, 256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Ada:
            return {arch, "ada",      false, true,  true,  true,  256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Ampere:
            return {arch, "ampere",   false, false, true,  true,  256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Turing:
            return {arch, "turing",   false, false, true,  true,  256,  8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Volta:
            return {arch, "volta",    false, false, true,  true,  256,  8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Pascal:
            return {arch, "pascal",   false, false, true,  true,  256,  8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Rdna4:
            return {arch, "rdna4",    false, true,  false, true,  256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Rdna3:
            return {arch, "rdna3",    false, false, true,  true,  256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Rdna35:
            return {arch, "rdna35",   false, false, true,  false, 256, 16, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::Rdna2:
            return {arch, "rdna2",    false, false, true,  true,  256,  8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        case GlimmerArchClass::ArcB70:
            return {arch, "arc_b70",  false, false, true,  true,  256,  8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
        default:
            return {GlimmerArchClass::Unknown, "unknown", false, false, true, true, 256, 8, 16, 6ull * kGiB, 640ull * kMiB, 160ull * kMiB};
    }
}

inline GlimmerArchClass classify_cuda_arch(int sm_major, int sm_minor, int sm_count, bool is_uma) noexcept {
    const int sm = sm_major * 10 + sm_minor;
    if (sm == 121 || (sm >= 120 && is_uma)) return GlimmerArchClass::Gb10;
    if (sm >= 120) return (sm_count >= 160) ? GlimmerArchClass::BwBig : GlimmerArchClass::BwSmall;
    if (sm >= 90)  return GlimmerArchClass::Hopper;
    if (sm >= 89)  return GlimmerArchClass::Ada;
    if (sm >= 80)  return GlimmerArchClass::Ampere;
    if (sm >= 75)  return GlimmerArchClass::Turing;
    if (sm >= 70)  return GlimmerArchClass::Volta;
    if (sm >= 60)  return GlimmerArchClass::Pascal;
    return GlimmerArchClass::Unknown;
}

inline GlimmerArchClass classify_hip_arch(const char* gcn_arch, bool is_uma) noexcept {
    if (!gcn_arch) return GlimmerArchClass::Unknown;
    auto is_prefix = [&](const char* p) {
        const size_t n = std::strlen(p);
        return std::strncmp(gcn_arch, p, n) == 0;
    };
    if (is_prefix("gfx120")) return GlimmerArchClass::Rdna4;
    if (is_prefix("gfx115")) return GlimmerArchClass::Rdna35;
    if (is_prefix("gfx110")) return is_uma ? GlimmerArchClass::Rdna35 : GlimmerArchClass::Rdna3;
    if (is_prefix("gfx103")) return GlimmerArchClass::Rdna2;
    return GlimmerArchClass::Unknown;
}

// Per-token KV byte footprint across both K and V for one layer (2 KV heads * 128 dim).
inline double kv_bytes_per_token_per_layer(GlimmerKvFormat fmt) noexcept {
    const double elems = static_cast<double>(2 * kGlimmerKvHeads * kGlimmerHeadDim); // 512 elems
    switch (fmt) {
        case GlimmerKvFormat::Fp16:  return elems * 2.0;                   // 1024 B
        case GlimmerKvFormat::Q8_0:  return (elems / 32.0) * 34.0;         // 544 B
        case GlimmerKvFormat::Q5_0:  return (elems / 32.0) * 22.0;         // 352 B
        case GlimmerKvFormat::Q4_1:  return (elems / 32.0) * 20.0;         // 320 B
        case GlimmerKvFormat::Nvfp4: return (elems / 64.0) * 36.0;         // 288 B
        case GlimmerKvFormat::Q4_0:  return (elems / 32.0) * 18.0;         // 288 B
        default:                     return elems * 2.0;
    }
}

// WDDM / Linux driver safety reserve for discrete GPUs.
inline uint64_t glimmer_vram_safety_reserve(uint64_t vram_bytes, bool is_uma, bool is_windows = false) noexcept {
    if (is_uma) return 6ull * kGiB; // UMA uses MemAvailable - 6 GiB
    // #11621: Optional GLIMMER_VRAM_RESERVE_MIB (>= 64, strict digits) overrides fixed reserve for headless cards.
    if (const char* e = std::getenv("GLIMMER_VRAM_RESERVE_MIB"); e && *e) {
        char* end = nullptr;
        const long mib = std::strtol(e, &end, 10);
        if (end != e && *end == '\0' && mib >= 64 && mib <= 131072) {
            return static_cast<uint64_t>(mib) * kMiB;
        }
    }
    const double gib = static_cast<double>(vram_bytes) / static_cast<double>(kGiB);
    if (is_windows) {
        // Windows WDDM reserves DWM + VidMm + cuBLASLt/graph overhead; keeping extra headroom on
        // 8-12 GB cards prevents 4+ GiB Shared GPU Memory spillover and VidMm stalls (#11509).
        if (gib <= 8.5)  return 960ull * kMiB;
        if (gib <= 10.5) return 1280ull * kMiB;
        if (gib <= 12.5) return 1536ull * kMiB;
        return 1280ull * kMiB; // 16-32 GB+
    }
    if (gib <= 8.5)  return 640ull * kMiB;
    if (gib <= 10.5) return 920ull * kMiB;
    if (gib <= 12.5) return 960ull * kMiB;
    return 1024ull * kMiB; // 16-32 GB+
}

// Effective VRAM reserve combining OS safety reserve with optional CLI work reserve (#12760)
// or explicit headless override (#11621).
inline uint64_t glimmer_effective_vram_reserve(uint64_t vram_bytes, bool is_uma, bool is_windows,
                                               uint64_t override_bytes, bool is_floor = true) noexcept {
    const uint64_t base = glimmer_vram_safety_reserve(vram_bytes, is_uma, is_windows);
    if (override_bytes == 0ull) return base;
    if (is_uma) return std::max(base, override_bytes);
    return is_floor ? std::max(base, override_bytes) : override_bytes;
}

// --layer-split A,B,...: one positive count per card, summing to kGlimmerLayers. Fills out[l] = card of layer l.
// Returns an empty string on success, else the reason (checked before anything is allocated).
// Parses "A,B,..." for --layer-split: every field must be a plain non-negative decimal number, consumed completely
// (rejects "18x", "16.5", "+3", empty fields and a trailing comma). Range and sum are checked by glimmer_layer_split_from_counts.
inline std::string glimmer_parse_layer_counts(const std::string& text, std::vector<int>& out) {
    out.clear();
    size_t start = 0;
    while (true) {
        const size_t comma = text.find(',', start);
        const std::string f = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (f.empty()) return "--layer-split: empty field in '" + text + "'";
        if (f.size() > 3) return "--layer-split: '" + f + "' is not a layer count";
        int v = 0;
        for (char ch : f) {
            if (ch < '0' || ch > '9') return "--layer-split: '" + f + "' is not a whole number";
            v = v * 10 + (ch - '0');
        }
        out.push_back(v);
        if (comma == std::string::npos) return {};
        start = comma + 1;
    }
}

inline std::string glimmer_layer_split_from_counts(const std::vector<int>& counts, int n_gpus, std::vector<int>& out) {
    out.clear();
    if (static_cast<int>(counts.size()) != n_gpus)
        return "--layer-split needs one layer count per card (" + std::to_string(counts.size()) + " given for " +
               std::to_string(n_gpus) + " cards)";
    int total = 0;
    for (int d = 0; d < n_gpus; ++d) {
        const int c = counts[static_cast<size_t>(d)];
        if (c < 1) return "--layer-split: every card needs at least one layer (card " + std::to_string(d) + " has " + std::to_string(c) + ")";
        if (c > kGlimmerLayers - total) return "--layer-split adds up to more than " + std::to_string(kGlimmerLayers) + " layers";
        total += c;
    }
    if (total != kGlimmerLayers)
        return "--layer-split adds up to " + std::to_string(total) + " layers; it must be " + std::to_string(kGlimmerLayers);
    for (int d = 0; d < n_gpus; ++d) out.insert(out.end(), static_cast<size_t>(counts[static_cast<size_t>(d)]), d);
    return {};
}

// The staggered multi-card prefill (every card reads its own chunk at once) runs when the layers are split over 2+ cards
// without tensor parallel, paged batching, profiling or CPU FFN, with GPU embedding. Its steps capture no drafter taps,
// so only a drafter in use must sit on the tail card; without one the drafter card is irrelevant.
inline bool glimmer_staggered_prefill_ok(int n_cards, bool tp, bool paged, bool profiling, bool use_dflash,
                                         int draft_device, bool cpu_ffn, bool gpu_embed) {
    return n_cards >= 2 && !tp && !paged && !profiling && (!use_dflash || draft_device == n_cards - 1) && !cpu_ffn && gpu_embed;
}

struct GlimmerPlacementRequest {
    uint64_t vram_bytes[kGlimmerMaxGpus] = {};
    int n_gpus = 1;
    int sm_major = 12;
    int sm_minor = 0;
    int sm_count = 170;
    bool is_uma = false;
    bool is_windows = false;

    uint64_t host_ram_available_bytes = 0;
    uint64_t host_pin_ceiling_bytes = 0;
    uint64_t nvme_kv_budget_bytes = 0;
    int kv_resident_override = -1;     // -1 = auto, 0..13 = global NoPE layers pinned in VRAM

    // Model pack byte sizes.
    std::array<uint64_t, kGlimmerLayers> layer_ffn_bytes{};
    std::array<uint64_t, kGlimmerLayers> layer_non_ffn_bytes{};
    uint64_t total_active_bytes = 0;   // optional total pack bytes (if layer arrays are zeroed)
    uint64_t head_and_norms_bytes = 1200ull * kMiB;
    uint64_t draft_bytes = 2200ull * kMiB;
    uint64_t selector_bytes = 512ull * kMiB;
    uint64_t vision_gpu_bytes = 1100ull * kMiB;
    int output_weight_qtype = -1;      // -1 = unknown (legacy auto), else GGUF qtype of output.weight

    // User request parameters (NEVER silently shrunk!).
    int requested_ctx = 32768;         // 4K..1M
    int requested_parallel = 1;        // 1..64
    int prompt_len = 0;                // current prompt length (for layer-outer prefill trigger)
    GlimmerKvFormat kv_override = GlimmerKvFormat::Auto;
    GlimmerDraftPolicy draft_policy = GlimmerDraftPolicy::Auto;
    GlimmerVisionPolicy vision_policy = GlimmerVisionPolicy::Auto;
    bool has_vision = false;
    bool selective_cpu_split = false;  // when true, concentrate CPU FFN groups on fewer layers
    GlimmerArchClass arch_override = GlimmerArchClass::Unknown;
    GlimmerKvFormat swa_kv_override = GlimmerKvFormat::Auto;
    int swa_window = kGlimmerSwaWindow;
    int effective_chunk = 0;           // 0 until backend resolves CLI/env/device limits (#12364)
    bool reserve_rollback = false;     // #12364: include optional 2048-tok SWA rollback slack in budget
    uint64_t vram_reserve_override_bytes = 0; // >0: CLI work reserve (#12760) or headless override (#11621)
    bool vram_reserve_is_floor = true;        // true: max(safety, override) for --vram-reserve-mib; false: exact
};

struct GlimmerPlacementPlan {
    GlimmerArchClass arch = GlimmerArchClass::Unknown;
    GlimmerArchTuning tuning{};

    // Guaranteed unchanged from request.
    int ctx = 32768;
    int parallel = 1;

    // Memory reserves & budgets.
    uint64_t vram_safety_reserve_bytes = 0;
    uint64_t pinned_soft_reserve_bytes = 640ull * kMiB;
    uint64_t pinned_hard_reserve_bytes = 160ull * kMiB;
    uint64_t usable_vram_bytes[kGlimmerMaxGpus] = {};

    // KV configuration.
    GlimmerKvFormat swa_kv_format = GlimmerKvFormat::Fp16;
    GlimmerKvFormat global_kv_format = GlimmerKvFormat::Fp16;
    int prefill_chunk = 256;
    int swa_ring_tokens = 2304;        // 2048 + chunk (2304 for single-seq, 2064 for batch)
    uint64_t swa_kv_bytes = 0;
    uint64_t global_kv_total_bytes = 0;
    uint64_t global_kv_vram_bytes = 0;
    uint64_t global_kv_ram_tier1_bytes = 0;
    uint64_t global_kv_ssd_tier2_bytes = 0;
    int kv_resident_layers = kGlimmerGlobalLayers; // 0..13 global NoPE layers in VRAM; remainder in host-mapped RAM
    uint64_t pinned_kv_budget_bytes = 0;           // Max pinned host RAM for mapped global KV before pageable fallback
    bool swa_rollback = false;                     // #12364: whether optional 2048-tok SWA rollback slack was budgeted
    uint64_t chunk_1024_shortfall_bytes = 0;       // GL-04: missing VRAM bytes to reach chunk=1024 when chosen < 1024

    // Optional subsystems.
    bool draft_enabled = true;
    bool selector_on_host = false;
    GlimmerVisionMode vision_mode = GlimmerVisionMode::Disabled;
    int vision_idle_unload_s = 120;

    // FFN group offload plan (0..78 CPU-owned groups per layer).
    std::array<int, kGlimmerLayers> cpu_ffn_groups{};
    uint64_t total_cpu_ffn_bytes = 0;
    uint64_t total_gpu_ffn_bytes = 0;

    // Execution strategy.
    bool use_layer_outer_prefill = false;
    bool enable_bitplane_head = false; // auto-enabled on SM80+ when > 4.5 bpw LM head & >= 1.5 GiB headroom
    size_t tile_deq_pool_bytes = 32ull * kMiB; // 32 MiB default; 96-160 MiB on Blackwell with free VRAM headroom

    // Dual-GPU byte-balanced layer cut: GPU 0 holds [0, split_layer), GPU 1 holds [split_layer, 52).
    int split_layer = kGlimmerLayers;
    // 3..8 cards: the card of each layer (consecutive layers, every card at least one).
    std::array<int, kGlimmerLayers> layer_dev{};

    // Human-readable diagnostic summary.
    std::string note;
    std::string placement_error;   // 3+ cards: non-empty when even the smallest contiguous placement overfills a card
};

inline uint64_t estimate_global_kv_bytes(int ctx, int parallel, GlimmerKvFormat fmt) noexcept {
    // Round up per-slot context to 64-token pages.
    const uint64_t pages_per_slot = static_cast<uint64_t>(
        (std::max(1, ctx) + kGlimmerGlobalPageTokens - 1) / kGlimmerGlobalPageTokens);
    const uint64_t total_tokens = pages_per_slot * static_cast<uint64_t>(kGlimmerGlobalPageTokens) *
                                  static_cast<uint64_t>(std::max(1, parallel));
    const double bytes = static_cast<double>(total_tokens) *
                         static_cast<double>(kGlimmerGlobalLayers) *
                         kv_bytes_per_token_per_layer(fmt);
    return static_cast<uint64_t>(bytes + 0.5);
}

inline uint64_t estimate_swa_kv_bytes(int swa_ring_tokens, int parallel,
                                      GlimmerKvFormat fmt = GlimmerKvFormat::Fp16) noexcept {
    const double bytes = static_cast<double>(std::max(1, swa_ring_tokens)) *
                         static_cast<double>(std::max(1, parallel)) *
                         static_cast<double>(kGlimmerSwaLayers) *
                         kv_bytes_per_token_per_layer(fmt);
    return static_cast<uint64_t>(bytes + 0.5);
}

// What one request still allocates on a card after the weights: KV cache of its layers, scratch, and the drafter's buffers on the last card.
inline uint64_t glimmer_card_work_bytes(const GlimmerPlacementPlan& plan, int n_global, int n_swa, int chunk, bool last_card,
                                        uint64_t swa_layer_bytes = 0) noexcept {
    // What one request needs on a card after its weights: KV of the global and SWA layers placed there (resolved formats; global
    // layers counted only up to the number kept in VRAM), prefill scratch at this chunk, drafter buffers on the last card.
    // swa_layer_bytes: K+V of one SWA layer as the engine allocates it (ring incl. rollback slack, resolved row size); 0 = planner estimate.
    const int res = std::max(0, plan.kv_resident_layers);
    const uint64_t g_layer = res > 0 ? plan.global_kv_vram_bytes / static_cast<uint64_t>(res) : 0ull;
    return g_layer * static_cast<uint64_t>(std::min(std::max(0, n_global), res)) +
           (swa_layer_bytes ? swa_layer_bytes : plan.swa_kv_bytes / kGlimmerSwaLayers) * static_cast<uint64_t>(std::max(0, n_swa)) +
           estimate_prefill_scratch_bytes(chunk) + (last_card ? 256ull * kMiB : 0ull);
}

// sm_86 tile unpack pool of a card. 1-2 cards: the large pool with 3 GiB free, or the user work reserve + pool + 512 MiB if
// larger (unchanged). 3+ cards: only when the card's budget covers it for every lane
// (need_for_large = lanes * (work + large) + reserve); the 3 GiB rule alone no longer decides there.
inline uint64_t glimmer_sm86_pool_bytes(int num_gpus, uint64_t free_bytes, uint64_t need_for_large, uint64_t current,
                                        uint64_t large, uint64_t user_reserve = 0) noexcept {
    const uint64_t min_free_large = std::max<uint64_t>(3072ull * kMiB, user_reserve + large + 512ull * kMiB);
    const bool big = num_gpus > 2 ? (free_bytes >= need_for_large) : (free_bytes >= min_free_large);
    if (big && current < large) return large;
    if (free_bytes >= std::max<uint64_t>(1024ull * kMiB, user_reserve + 256ull * kMiB) && current < 64ull * kMiB) return 64ull * kMiB;
    return current;
}

// Computes the whole-PC placement plan without silently shrinking ctx or parallel.
inline GlimmerPlacementPlan plan_glimmer_placement(const GlimmerPlacementRequest& req) {
    GlimmerPlacementPlan plan;
    const int n_gpus = std::clamp(req.n_gpus, 1, kGlimmerMaxGpus);
    plan.ctx = std::clamp(req.requested_ctx, 4096, 1048576);
    plan.parallel = std::clamp(req.requested_parallel, 1, 64);

    plan.arch = (req.arch_override != GlimmerArchClass::Unknown)
                    ? req.arch_override
                    : classify_cuda_arch(req.sm_major, req.sm_minor, req.sm_count, req.is_uma);
    plan.tuning = glimmer_arch_tuning(plan.arch);
    plan.pinned_soft_reserve_bytes = plan.tuning.pinned_soft_reserve_bytes;
    plan.pinned_hard_reserve_bytes = plan.tuning.pinned_hard_reserve_bytes;

    // 1. Usable VRAM / UMA budget.
    if (req.is_uma) {
        // On UMA systems with a large BIOS GPU carve-out (e.g. Strix Halo 96 GB GPU / 32 GB OS RAM, #11297),
        // vram_bytes[0] reflects the dedicated carved-out GPU pool which is separate from Linux host RAM.
        // On shared/uncarved UMA (e.g. GB10 128 GB), keep host_ram_available_bytes - 6 GiB for OS safety.
        const bool has_bios_carveout = (req.vram_bytes[0] > req.host_ram_available_bytes + 6ull * kGiB);
        const uint64_t base = (has_bios_carveout || req.host_ram_available_bytes == 0)
                                  ? req.vram_bytes[0]
                                  : req.host_ram_available_bytes;
        plan.vram_safety_reserve_bytes = glimmer_effective_vram_reserve(
            base, true, req.is_windows, req.vram_reserve_override_bytes, req.vram_reserve_is_floor);
        plan.usable_vram_bytes[0] =
            (base > plan.vram_safety_reserve_bytes) ? (base - plan.vram_safety_reserve_bytes) : 0;
    } else {
        plan.vram_safety_reserve_bytes = glimmer_effective_vram_reserve(
            req.vram_bytes[0], false, req.is_windows, req.vram_reserve_override_bytes, req.vram_reserve_is_floor);
        for (int d = 0; d < n_gpus; ++d) {
            const uint64_t res = glimmer_effective_vram_reserve(
                req.vram_bytes[d], false, req.is_windows, req.vram_reserve_override_bytes, req.vram_reserve_is_floor);
            plan.usable_vram_bytes[d] = (req.vram_bytes[d] > res) ? (req.vram_bytes[d] - res) : 0;
        }
    }
    uint64_t total_usable_vram = 0;
    for (int d = 0; d < n_gpus; ++d) total_usable_vram += plan.usable_vram_bytes[d];

    // 2. Host Selector placement (<= 16 GB VRAM discrete).
    if (!req.is_uma && req.vram_bytes[0] > 0 && req.vram_bytes[0] <= 16ull * kGiB + 512ull * kMiB) {
        plan.selector_on_host = true;
    }

    // 3. Universal ALL-GPU Dynamic Elastic Vision placement (Auto -> GpuLazy on all GPUs + UMA; 0 MiB idle via
    //    low-VRAM streaming on tight cards, auto Warm-Keep only when spare VRAM >= 1 GiB; CPU fallback on OOM or --vision-mode cpu).
    if (!req.has_vision) {
        plan.vision_mode = GlimmerVisionMode::Disabled;
    } else if (req.vision_policy == GlimmerVisionPolicy::Cpu) {
        plan.vision_mode = GlimmerVisionMode::Cpu;
    } else if (req.vision_policy == GlimmerVisionPolicy::Gpu) {
        plan.vision_mode = GlimmerVisionMode::GpuLazy;
    } else {
        plan.vision_mode = (req.is_uma || req.vram_bytes[0] > 0) ? GlimmerVisionMode::GpuLazy : GlimmerVisionMode::Cpu;
    }
    plan.vision_idle_unload_s = 120;

    // 4. Draft policy.
    if (req.draft_policy == GlimmerDraftPolicy::Off) {
        plan.draft_enabled = false;
    } else if (req.draft_policy == GlimmerDraftPolicy::On) {
        plan.draft_enabled = true;
    } else {
        plan.draft_enabled = (total_usable_vram >= 12ull * kGiB);
    }

    // 5. Per-layer weight arrays (fill from total_active_bytes if caller left arrays zeroed).
    std::array<uint64_t, kGlimmerLayers> ffn_b = req.layer_ffn_bytes;
    std::array<uint64_t, kGlimmerLayers> non_ffn_b = req.layer_non_ffn_bytes;
    uint64_t sum_ffn = 0, sum_non_ffn = 0;
    for (int l = 0; l < kGlimmerLayers; ++l) {
        sum_ffn += ffn_b[l];
        sum_non_ffn += non_ffn_b[l];
    }
    if (sum_ffn == 0 && sum_non_ffn == 0 && req.total_active_bytes > 0) {
        const uint64_t layer_total = (req.total_active_bytes > req.head_and_norms_bytes)
                                         ? (req.total_active_bytes - req.head_and_norms_bytes)
                                         : req.total_active_bytes;
        const uint64_t per_layer = layer_total / kGlimmerLayers;
        const uint64_t per_ffn = (per_layer * 82ull) / 100ull; // ~82% FFN in Muse-Glimmer
        const uint64_t per_non = per_layer - per_ffn;
        ffn_b.fill(per_ffn);
        non_ffn_b.fill(per_non);
        sum_ffn = per_ffn * kGlimmerLayers;
        sum_non_ffn = per_non * kGlimmerLayers;
    }

    // 6. Compute base non-FFN, non-SWA, non-global-KV VRAM cost (before chunk scaling).
    const uint64_t fixed_no_swa_scratch =
        req.head_and_norms_bytes + sum_non_ffn +
        (plan.draft_enabled ? (req.draft_bytes + (plan.selector_on_host ? 0ull : req.selector_bytes)) : 0ull);

    // 7. Compact SWA ring size (swa_window + write_tokens) & auto SWA KV format (#12364).
    // Keep SWA KV in FP16 whenever parallel <= 32 AND total usable VRAM permits >= 3 GiB of
    // global KV pool after FP16 SWA (avoids Q8_0 1-ULP chunk rounding drift at C=32 on 32 GB GPUs).
    // Only drop SWA to Q8_0 when parallel > 32 or VRAM is tight.
    plan.prefill_chunk = (plan.parallel > 1) ? plan.tuning.preferred_batch_chunk
                                             : plan.tuning.default_prefill_chunk;
    // On tight discrete cards (<= 13 GiB usable), compact solo prefill chunk to 128 when 256 would spill FFN.
    if (plan.parallel == 1 && !req.is_uma && total_usable_vram <= 13ull * kGiB &&
        plan.prefill_chunk > 128 &&
        fixed_no_swa_scratch + sum_ffn + estimate_prefill_scratch_bytes(plan.prefill_chunk) > total_usable_vram) {
        plan.prefill_chunk = 128;
    }
    const int ctx = std::max(64, req.requested_ctx);
    if (req.effective_chunk > 0) {
        plan.prefill_chunk = std::min(ctx, std::clamp(req.effective_chunk, 64, 8192));
    }
    plan.swa_rollback = req.reserve_rollback && plan.parallel <= 4 &&
                        plan.prefill_chunk >= 256 && std::min(ctx, req.swa_window) >= 256;
    // Use the exact same geometry for SWA format selection, candidate chunks, and final placement (#12364/#11809).
    const auto ring_tokens = [&](int chunk) {
        int write = (plan.parallel >= 16) ? std::min(chunk, 64) : chunk;
        if (plan.swa_rollback) write = std::max(write, 2048);
        return (req.swa_window > 0 && req.swa_window < ctx - write) ? (req.swa_window + write) : ctx;
    };
    plan.swa_ring_tokens = ring_tokens(plan.prefill_chunk);
    const uint64_t swa_fp16_bytes = estimate_swa_kv_bytes(plan.swa_ring_tokens, plan.parallel, GlimmerKvFormat::Fp16);
    const uint64_t base_scratch_bytes = estimate_prefill_scratch_bytes(plan.prefill_chunk);
    const uint64_t need_with_fp16_swa = fixed_no_swa_scratch + sum_ffn + swa_fp16_bytes + base_scratch_bytes;
    const bool has_model_weights = (sum_ffn > 0 || sum_non_ffn > 0);
    const bool fp16_swa_has_3gib_global_kv =
        (total_usable_vram >= need_with_fp16_swa + 3ull * kGiB) &&
        (has_model_weights || (swa_fp16_bytes * 100ull <= total_usable_vram * 15ull));
    const bool use_swa_q8 = (plan.parallel > 32) ||
                            (plan.parallel > 1 && !fp16_swa_has_3gib_global_kv);
    plan.swa_kv_format = (req.swa_kv_override != GlimmerKvFormat::Auto)
                             ? req.swa_kv_override
                             : (use_swa_q8 ? GlimmerKvFormat::Q8_0 : GlimmerKvFormat::Fp16);
    plan.swa_kv_bytes = estimate_swa_kv_bytes(plan.swa_ring_tokens, plan.parallel, plan.swa_kv_format);
    uint64_t fixed_vram = fixed_no_swa_scratch + plan.swa_kv_bytes + base_scratch_bytes;

    // 8. Global KV format selection.
    if (req.kv_override != GlimmerKvFormat::Auto) {
        plan.global_kv_format = req.kv_override;
    } else {
        const uint64_t full_need_fp16 =
            fixed_vram + sum_ffn + estimate_global_kv_bytes(plan.ctx, plan.parallel, GlimmerKvFormat::Fp16);
        const uint64_t full_need_q80 =
            fixed_vram + sum_ffn + estimate_global_kv_bytes(plan.ctx, plan.parallel, GlimmerKvFormat::Q8_0);
        const bool fp16_fits_with_headroom =
            (plan.parallel < 8) && (total_usable_vram >= full_need_fp16 + 4ull * kGiB);
        const bool tight_or_long = (plan.ctx >= 131072) || (plan.parallel >= 8) ||
                                   (total_usable_vram < full_need_q80);
        if (fp16_fits_with_headroom || (!tight_or_long && total_usable_vram >= full_need_fp16)) {
            plan.global_kv_format = GlimmerKvFormat::Fp16;
        } else if (!tight_or_long && total_usable_vram >= full_need_q80) {
            plan.global_kv_format = GlimmerKvFormat::Q8_0;
        } else if (plan.tuning.supports_native_nvfp4_kv) {
            plan.global_kv_format = GlimmerKvFormat::Nvfp4; // Meta QAD-native on Blackwell
        } else {
            plan.global_kv_format = GlimmerKvFormat::Q4_1;
        }
    }
    plan.global_kv_total_bytes = estimate_global_kv_bytes(plan.ctx, plan.parallel, plan.global_kv_format);

    // 8b. Unified monotonic prefill chunk planner based on calculated VRAM need + platform margin (GL-04/#11064/#11809).
    // Eliminates inverted BwSmall walls and unlocks 512/1024/2048/4096 chunks on 16-128 GB GPUs (and up to 1024 for 2..15 slots).
    if (plan.parallel < 16 && req.effective_chunk <= 0) {
        const bool slots = (plan.parallel > 1);
        constexpr int kCandidates[5] = {4096, 2048, 1024, 512, 256};
        int wddm_chunk_cap = 4096;
        if (plan.arch == GlimmerArchClass::BwSmall) {
            // Measured on RTX 5060 Ti 16 GB (36 SMs, smaller L2 than BwBig 170+ SMs):
            // chunk=2048 beats chunk=4096 by +4.7-5.7% at 4K/8K prefill while saving 736 MiB scratch VRAM!
            wddm_chunk_cap = 2048;
        }
        if (req.is_windows && glimmer_arch_is_hip(plan.arch)) {
            wddm_chunk_cap = (plan.arch == GlimmerArchClass::Rdna4) ? 1024
                           : (plan.arch == GlimmerArchClass::Rdna2) ? 256
                                                                    : 512;
        } else if (plan.arch == GlimmerArchClass::Rdna2 && req.vram_bytes[0] > 0 &&
                   req.vram_bytes[0] <= 13ull * kGiB) {
            // 12 GB RDNA2 (e.g. RX 6700 XT): keep chunk<=512 so direct_iq_repack retains
            // ~576 MiB of VRAM for repacked IQ matrices (wins BOTH 4K prefill and decode!).
            wddm_chunk_cap = std::min(wddm_chunk_cap, 512);
        }
        int chosen_chunk = plan.prefill_chunk;
        for (int cand : kCandidates) {
            if (cand > wddm_chunk_cap || (slots && (cand > kGlimmerSlotPiece || cand < 512))) continue;
            const uint64_t post_margin = req.is_windows
                ? ((cand >= 2048) ? (768ull * kMiB) :
                   (cand >= 1024) ? (512ull * kMiB) :
                   (cand >= 512)  ? (256ull * kMiB) : 0ull)
                : ((cand >= 2048) ? (512ull * kMiB) :
                   (cand >= 1024) ? (256ull * kMiB) :
                   (cand >= 512)  ? (128ull * kMiB) : 0ull);
            const uint64_t cand_swa = estimate_swa_kv_bytes(ring_tokens(cand), plan.parallel, plan.swa_kv_format);
            const uint64_t cand_scratch = estimate_prefill_scratch_bytes(cand);
            const uint64_t cand_need = fixed_no_swa_scratch + cand_swa + cand_scratch +
                                       sum_ffn + plan.global_kv_total_bytes;
            if (cand == 1024 && total_usable_vram < cand_need + post_margin) {
                plan.chunk_1024_shortfall_bytes = (cand_need + post_margin) - total_usable_vram;
            }
            if (total_usable_vram >= cand_need + post_margin) {
                chosen_chunk = cand;
                break;
            }
        }
        if (chosen_chunk >= 1024) plan.chunk_1024_shortfall_bytes = 0;
        plan.prefill_chunk = chosen_chunk;
        plan.swa_ring_tokens = ring_tokens(plan.prefill_chunk);
        plan.swa_kv_bytes = estimate_swa_kv_bytes(plan.swa_ring_tokens, plan.parallel, plan.swa_kv_format);
        fixed_vram = fixed_no_swa_scratch + plan.swa_kv_bytes +
                     estimate_prefill_scratch_bytes(plan.prefill_chunk);
    }

    // 9. Determine how much global KV stays in VRAM vs zero-copy host-mapped RAM (kv_resident_layers 0..13)
    //    vs Tier-2 SSD, and compute minimum CPU FFN groups needed so everything fits without shrinking ctx/parallel.
    const uint64_t vram_after_fixed = (total_usable_vram > fixed_vram) ? (total_usable_vram - fixed_vram) : 0;
    const bool is_ampere_plus = glimmer_arch_is_ampere_plus(plan.arch);
    const bool supports_bp_head = is_ampere_plus || glimmer_arch_is_hip_wmma(plan.arch);
    const bool is_blackwell = glimmer_arch_is_blackwell(plan.arch);
    // Gate 4-bit bit-plane LM head on native output.weight > 4.5 bpw when qtype is known;
    // keep legacy auto behavior when output_weight_qtype < 0 (unknown).
    const bool bp_qtype_ok = (req.output_weight_qtype < 0) ||
                             glimmer_qtype_benefits_from_bitplane_head(req.output_weight_qtype);
    bool tile_deq_sized_in_batch = false;

    const uint64_t host_kv_usable =
        (req.host_ram_available_bytes > plan.pinned_soft_reserve_bytes)
            ? (req.host_ram_available_bytes - plan.pinned_soft_reserve_bytes)
            : 0ull;
    plan.pinned_kv_budget_bytes =
        (req.host_pin_ceiling_bytes > 0)
            ? std::min(req.host_pin_ceiling_bytes, host_kv_usable)
            : (req.is_windows ? ((host_kv_usable * 40ull) / 100ull) : ((host_kv_usable * 60ull) / 100ull));

    const bool has_kv_res_override = (req.kv_resident_override >= 0);
    const int forced_kv_res = has_kv_res_override
                                  ? std::clamp(req.kv_resident_override, 0, kGlimmerGlobalLayers)
                                  : kGlimmerGlobalLayers;

    auto assign_cpu_ffn_deficit = [&](uint64_t ffn_deficit) {
        if (ffn_deficit == 0) return;
        const bool use_selective = req.selective_cpu_split || plan.tuning.prefers_selective_cpu_split;
        if (use_selective) {
            uint64_t remaining = ffn_deficit;
            for (int l = kGlimmerLayers - 1; l >= 0 && remaining > 0; --l) {
                const uint64_t g_bytes = std::max<uint64_t>(1, ffn_b[l] / kGlimmerFfnGroups);
                const int g_need = static_cast<int>(
                    std::min<uint64_t>(kGlimmerFfnGroups, (remaining + g_bytes - 1) / g_bytes));
                plan.cpu_ffn_groups[l] = g_need;
                const uint64_t freed = static_cast<uint64_t>(g_need) * g_bytes;
                remaining = (remaining > freed) ? (remaining - freed) : 0;
            }
        } else {
            const double avg_layer_ffn =
                static_cast<double>(sum_ffn) / static_cast<double>(kGlimmerLayers);
            const double avg_group = avg_layer_ffn / static_cast<double>(kGlimmerFfnGroups);
            uint64_t total_groups_need =
                (avg_group > 0.0)
                    ? static_cast<uint64_t>((static_cast<double>(ffn_deficit) + avg_group - 1.0) / avg_group)
                    : 0;
            total_groups_need = std::min<uint64_t>(total_groups_need,
                                                   kGlimmerLayers * kGlimmerFfnGroups);
            const int base_g = static_cast<int>(total_groups_need / kGlimmerLayers);
            int rem_g = static_cast<int>(total_groups_need % kGlimmerLayers);
            for (int l = 0; l < kGlimmerLayers; ++l) {
                plan.cpu_ffn_groups[l] = base_g + (rem_g > 0 ? 1 : 0);
                if (rem_g > 0) --rem_g;
            }
        }
    };

    if (!has_kv_res_override && vram_after_fixed >= sum_ffn + plan.global_kv_total_bytes) {
        // Everything fits cleanly in VRAM!
        plan.kv_resident_layers = kGlimmerGlobalLayers;
        plan.global_kv_vram_bytes = plan.global_kv_total_bytes;
        plan.cpu_ffn_groups.fill(0);
        uint64_t free_after_all = vram_after_fixed - (sum_ffn + plan.global_kv_total_bytes);
        // Headroom-aware GPU selector promotion on <=16 GB cards (#12548): when all weights + KV fit
        // with >= selector + 256 MiB spare VRAM, keep the DFlash-2 selector on GPU to unlock Tree-16
        // and the zero-sync CUDA Conditional Graph speculative loop.
        if (plan.selector_on_host && !glimmer_arch_is_hip(plan.arch) && plan.draft_enabled &&
            req.selector_bytes > 0 && free_after_all >= req.selector_bytes + 256ull * kMiB) {
            plan.selector_on_host = false;
            fixed_vram += req.selector_bytes;
            free_after_all -= req.selector_bytes;
        }
        plan.enable_bitplane_head = supports_bp_head && bp_qtype_ok && (free_after_all >= 1536ull * kMiB);
    } else if (plan.parallel > 1) {
        // Multi-request paged KV batching (C2..C64): keep ALL FFN weights 100% GPU-resident whenever possible.
        // If full 13-layer global KV doesn't fit alongside weights, automatically spill excess global NoPE
        // layers to zero-copy host-mapped RAM (kv_resident_layers 0..13) BEFORE spilling FFN weights to CPU!
        const int min_shared_tokens = std::max(plan.ctx, plan.parallel * 4096);
        const uint64_t min_shared_global_kv =
            estimate_global_kv_bytes(min_shared_tokens, 1, plan.global_kv_format);
        if (!has_kv_res_override && vram_after_fixed >= sum_ffn + min_shared_global_kv) {
            plan.kv_resident_layers = kGlimmerGlobalLayers;
            plan.cpu_ffn_groups.fill(0);
            uint64_t rem_for_kv = vram_after_fixed - sum_ffn;
            if (supports_bp_head && bp_qtype_ok && rem_for_kv >= min_shared_global_kv + 1536ull * kMiB) {
                plan.enable_bitplane_head = true;
                rem_for_kv -= kBitplaneHeadBytes;
            }
            if (is_blackwell) {
                const uint64_t kv_headroom =
                    (rem_for_kv > min_shared_global_kv) ? (rem_for_kv - min_shared_global_kv) : 0ull;
                if (kv_headroom >= 512ull * kMiB) {
                    plan.tile_deq_pool_bytes = 160ull * kMiB;
                    rem_for_kv -= (160ull - 32ull) * kMiB;
                } else if (kv_headroom >= 256ull * kMiB) {
                    plan.tile_deq_pool_bytes = 96ull * kMiB;
                    rem_for_kv -= (96ull - 32ull) * kMiB;
                } else {
                    plan.tile_deq_pool_bytes = 32ull * kMiB;
                }
                tile_deq_sized_in_batch = true;
            }
            plan.global_kv_vram_bytes = std::min(plan.global_kv_total_bytes, rem_for_kv);
            const uint64_t kv_overflow = plan.global_kv_total_bytes - plan.global_kv_vram_bytes;
            plan.global_kv_ram_tier1_bytes = std::min(kv_overflow, host_kv_usable);
            plan.global_kv_ssd_tier2_bytes = kv_overflow - plan.global_kv_ram_tier1_bytes;
        } else {
            const uint64_t per_layer_min = std::max<uint64_t>(1ull, min_shared_global_kv / kGlimmerGlobalLayers);
            const bool can_host_map_kv = (!req.is_uma && host_kv_usable >= per_layer_min);
            if (has_kv_res_override) {
                plan.kv_resident_layers = forced_kv_res;
            } else if (can_host_map_kv) {
                const uint64_t vram_left_after_ffn =
                    (vram_after_fixed > sum_ffn) ? (vram_after_fixed - sum_ffn) : 0ull;
                plan.kv_resident_layers = static_cast<int>(
                    std::min<uint64_t>(kGlimmerGlobalLayers, vram_left_after_ffn / per_layer_min));
            } else {
                plan.kv_resident_layers = kGlimmerGlobalLayers;
            }
            const uint64_t min_res_kv =
                (min_shared_global_kv * static_cast<uint64_t>(plan.kv_resident_layers)) /
                static_cast<uint64_t>(kGlimmerGlobalLayers);
            const uint64_t total_res_kv =
                (plan.global_kv_total_bytes * static_cast<uint64_t>(plan.kv_resident_layers)) /
                static_cast<uint64_t>(kGlimmerGlobalLayers);
            if (plan.kv_resident_layers == 0) {
                plan.global_kv_vram_bytes = 0ull;
            } else if (vram_after_fixed >= sum_ffn + min_res_kv) {
                plan.global_kv_vram_bytes = std::min(total_res_kv, vram_after_fixed - sum_ffn);
            } else {
                plan.global_kv_vram_bytes = std::min(min_res_kv, vram_after_fixed / 2);
            }
            const uint64_t kv_overflow = plan.global_kv_total_bytes - plan.global_kv_vram_bytes;
            plan.global_kv_ram_tier1_bytes = std::min(kv_overflow, host_kv_usable);
            plan.global_kv_ssd_tier2_bytes = kv_overflow - plan.global_kv_ram_tier1_bytes;

            const uint64_t vram_for_ffn =
                (vram_after_fixed > plan.global_kv_vram_bytes) ? (vram_after_fixed - plan.global_kv_vram_bytes) : 0;
            const uint64_t ffn_deficit = (sum_ffn > vram_for_ffn) ? (sum_ffn - vram_for_ffn) : 0;
            assign_cpu_ffn_deficit(ffn_deficit);
        }
    } else {
        // Solo C1 placement: spill excess global NoPE KV layers to zero-copy host-mapped RAM
        // (kv_resident_layers 0..13) BEFORE spilling FFN weights to CPU!
        // Only 13 of 52 layers are global (~40 MiB/layer at 128K Q4_1); keeping FFN 100% GPU-resident
        // avoids the severe CPU FFN cliff on 12-16 GB cards while keeping local SWA tiny in VRAM.
        const uint64_t per_layer_kv = std::max<uint64_t>(1ull, plan.global_kv_total_bytes / kGlimmerGlobalLayers);
        const bool can_host_map_kv = (!req.is_uma && host_kv_usable >= plan.global_kv_total_bytes);
        if (has_kv_res_override) {
            plan.kv_resident_layers = forced_kv_res;
            plan.global_kv_vram_bytes =
                (plan.global_kv_total_bytes * static_cast<uint64_t>(plan.kv_resident_layers)) /
                static_cast<uint64_t>(kGlimmerGlobalLayers);
        } else if (can_host_map_kv && sum_ffn > 0) {
            const uint64_t vram_left_after_ffn =
                (vram_after_fixed > sum_ffn) ? (vram_after_fixed - sum_ffn) : 0ull;
            plan.kv_resident_layers = static_cast<int>(
                std::min<uint64_t>(kGlimmerGlobalLayers, vram_left_after_ffn / per_layer_kv));
            plan.global_kv_vram_bytes =
                (plan.global_kv_total_bytes * static_cast<uint64_t>(plan.kv_resident_layers)) /
                static_cast<uint64_t>(kGlimmerGlobalLayers);
        } else {
            plan.kv_resident_layers = kGlimmerGlobalLayers;
            const uint64_t min_kv_vram = std::min(plan.global_kv_total_bytes, vram_after_fixed / 2);
            uint64_t target_kv_vram = std::min(plan.global_kv_total_bytes, vram_after_fixed);
            if (sum_ffn > 0 && target_kv_vram > vram_after_fixed / 2 &&
                host_kv_usable > plan.global_kv_total_bytes) {
                target_kv_vram = min_kv_vram;
            }
            plan.global_kv_vram_bytes = target_kv_vram;
        }
        const uint64_t kv_overflow = plan.global_kv_total_bytes - plan.global_kv_vram_bytes;
        plan.global_kv_ram_tier1_bytes = std::min(kv_overflow, host_kv_usable);
        plan.global_kv_ssd_tier2_bytes = kv_overflow - plan.global_kv_ram_tier1_bytes;

        const uint64_t vram_for_ffn =
            (vram_after_fixed > plan.global_kv_vram_bytes) ? (vram_after_fixed - plan.global_kv_vram_bytes) : 0;
        const uint64_t ffn_deficit = (sum_ffn > vram_for_ffn) ? (sum_ffn - vram_for_ffn) : 0;
        assign_cpu_ffn_deficit(ffn_deficit);
    }

    // 10. Tally GPU vs CPU FFN bytes & Layer-Outer prefill trigger.
    plan.total_cpu_ffn_bytes = 0;
    plan.total_gpu_ffn_bytes = 0;
    for (int l = 0; l < kGlimmerLayers; ++l) {
        const uint64_t cpu_b = (ffn_b[l] * static_cast<uint64_t>(plan.cpu_ffn_groups[l])) /
                               static_cast<uint64_t>(kGlimmerFfnGroups);
        plan.total_cpu_ffn_bytes += cpu_b;
        plan.total_gpu_ffn_bytes += (ffn_b[l] - cpu_b);
    }
    plan.use_layer_outer_prefill = (plan.total_cpu_ffn_bytes > 0 && req.prompt_len > 2048);

    // 10b. Dynamic large prefill/batch scratch panel on Blackwell (SM120/SM121):
    //   >= 512 MiB free headroom -> 160 MiB (fits full 19968x6656 MXFP8 or 2x NVFP4 in one shot)
    //   >= 256 MiB free headroom ->  96 MiB (fits full 19968x6656 NVFP4 in one shot)
    //   otherwise                ->  32 MiB (safe for 8-12 GB cards & non-Blackwell GPUs)
    if (!tile_deq_sized_in_batch) {
        if (is_blackwell) {
            const uint64_t used_vram = fixed_vram + plan.total_gpu_ffn_bytes +
                                       plan.global_kv_vram_bytes +
                                       (plan.enable_bitplane_head ? kBitplaneHeadBytes : 0ull);
            const uint64_t rem_vram = (total_usable_vram > used_vram) ? (total_usable_vram - used_vram) : 0ull;
            const uint64_t per_gpu_headroom = rem_vram / static_cast<uint64_t>(n_gpus);
            if (per_gpu_headroom >= 512ull * kMiB) {
                plan.tile_deq_pool_bytes = 160ull * kMiB;
            } else if (per_gpu_headroom >= 256ull * kMiB) {
                plan.tile_deq_pool_bytes = 96ull * kMiB;
            } else {
                plan.tile_deq_pool_bytes = 32ull * kMiB;
            }
        } else {
            plan.tile_deq_pool_bytes = 32ull * kMiB;
        }
    }

    // 11. Dual-GPU byte-balanced layer cut.
    if (n_gpus == 2 && plan.usable_vram_bytes[0] > 0 && plan.usable_vram_bytes[1] > 0) {
        std::array<uint64_t, kGlimmerLayers> gpu_layer_bytes{};
        uint64_t total_gpu_layer_b = 0;
        for (int l = 0; l < kGlimmerLayers; ++l) {
            const uint64_t cpu_b = (ffn_b[l] * static_cast<uint64_t>(plan.cpu_ffn_groups[l])) /
                                   static_cast<uint64_t>(kGlimmerFfnGroups);
            gpu_layer_bytes[l] = non_ffn_b[l] + (ffn_b[l] - cpu_b);
            total_gpu_layer_b += gpu_layer_bytes[l];
        }
        // Account for head/norms + draft on GPU 1 (tail device).
        const uint64_t tail_overhead =
            req.head_and_norms_bytes + (plan.draft_enabled ? req.draft_bytes : 0);
        const double ratio0 =
            static_cast<double>(plan.usable_vram_bytes[0]) /
            static_cast<double>(plan.usable_vram_bytes[0] + plan.usable_vram_bytes[1]);
        const uint64_t target0 = static_cast<uint64_t>(
            ratio0 * static_cast<double>(total_gpu_layer_b + tail_overhead));
        uint64_t accum = 0;
        int best_cut = kGlimmerLayers / 2;
        uint64_t best_diff = ~uint64_t{0};
        for (int cut = 1; cut < kGlimmerLayers; ++cut) {
            accum += gpu_layer_bytes[cut - 1];
            const uint64_t diff = (accum > target0) ? (accum - target0) : (target0 - accum);
            if (diff < best_diff) {
                best_diff = diff;
                best_cut = cut;
            }
        }
        plan.split_layer = best_cut;
    } else {
        plan.split_layer = kGlimmerLayers;
    }
    if (n_gpus > 2) {
        // Equal layer counts keep the pipeline balanced; the tail also holds the head and the drafter, so it takes fewer when short.
        const uint64_t tail_overhead = req.head_and_norms_bytes + (plan.draft_enabled ? req.draft_bytes : 0) + 1ull * kGiB;
        double share[kGlimmerMaxGpus] = {}, total = 0.0;
        uint64_t room[kGlimmerMaxGpus] = {};   // memory each card has for its layers
        for (int d = 0; d < n_gpus; ++d) {
            uint64_t u = plan.usable_vram_bytes[d];
            if (d == n_gpus - 1) u = (u > tail_overhead) ? (u - tail_overhead) : 0ull;
            room[d] = u;
            share[d] = static_cast<double>(u);
            total += share[d];
        }
        for (int pass = 0; pass < n_gpus; ++pass) {   // no card above the mean of the rest: spare memory does not make a card faster
            const double mean = total / n_gpus;
            total = 0.0;
            for (int d = 0; d < n_gpus; ++d) { share[d] = std::min(share[d], mean); total += share[d]; }
        }
        int start = 0;
        double acc = 0.0;
        for (int d = 0; d < n_gpus; ++d) {
            acc += share[d];
            int end = (d == n_gpus - 1) ? kGlimmerLayers
                                        : static_cast<int>(acc / std::max(1.0, total) * kGlimmerLayers + 0.5);
            end = std::clamp(end, start + 1, kGlimmerLayers - (n_gpus - 1 - d));
            for (int l = start; l < end; ++l) plan.layer_dev[static_cast<size_t>(l)] = d;
            start = end;
        }
        // The even split above can give a small card next to big ones more layers than it holds: when the layers fit in
        // all the cards together, move the boundaries so no card is over its room (forward, then backward for the tail).
        uint64_t layer_b[kGlimmerLayers] = {}, need = 0, have = 0;
        for (int l = 0; l < kGlimmerLayers; ++l) {
            const uint64_t cpu_b = (ffn_b[l] * static_cast<uint64_t>(plan.cpu_ffn_groups[l])) / static_cast<uint64_t>(kGlimmerFfnGroups);
            layer_b[l] = non_ffn_b[l] + (ffn_b[l] - cpu_b);
            need += layer_b[l];
        }
        for (int d = 0; d < n_gpus; ++d) have += room[d];
        if (need <= have) {
            auto load = [&](int d) {
                uint64_t b = 0;
                for (int l = 0; l < kGlimmerLayers; ++l) if (plan.layer_dev[static_cast<size_t>(l)] == d) b += layer_b[l];
                return b;
            };
            auto last_of = [&](int d) { int r = -1; for (int l = 0; l < kGlimmerLayers; ++l) if (plan.layer_dev[static_cast<size_t>(l)] == d) r = l; return r; };
            auto first_of = [&](int d) { for (int l = 0; l < kGlimmerLayers; ++l) if (plan.layer_dev[static_cast<size_t>(l)] == d) return l; return -1; };
            // forward: a card over its room hands its last layers to the next card (which may pass them on);
            // backward: the same towards the previous cards, so layers pushed onto the tail can travel back to free room.
            for (int d = 0; d + 1 < n_gpus; ++d)
                while (load(d) > room[d] && first_of(d) != last_of(d)) plan.layer_dev[static_cast<size_t>(last_of(d))] = d + 1;
            for (int d = n_gpus - 1; d > 0; --d)
                while (load(d) > room[d] && first_of(d) != last_of(d)) plan.layer_dev[static_cast<size_t>(first_of(d))] = d - 1;
            for (int d = 0; d + 1 < n_gpus; ++d)   // a last forward pass, only into cards with room left
                while (load(d) > room[d] && first_of(d) != last_of(d) && load(d + 1) + layer_b[last_of(d)] <= room[d + 1])
                    plan.layer_dev[static_cast<size_t>(last_of(d))] = d + 1;
        }
        // Still over after rebalancing (or the layers never fit): loading would run a card out of memory, so say which.
        for (int d = 0; d < n_gpus && plan.placement_error.empty(); ++d) {
            uint64_t b = 0;
            for (int l = 0; l < kGlimmerLayers; ++l) if (plan.layer_dev[static_cast<size_t>(l)] == d) b += layer_b[l];
            if (b > room[d])
                plan.placement_error = "card " + std::to_string(d) + " needs " + std::to_string(b / kMiB) +
                                       " MiB for its layers but has " + std::to_string(room[d] / kMiB) + " MiB" +
                                       (d == n_gpus - 1 ? " left after the output head and drafter" : "") + "; use fewer cards (--gpus), put a larger card last, or set --layer-split";
        }
    }

    plan.note = std::string("arch=") + glimmer_arch_name(plan.arch) +
                " swa_kv=" + glimmer_kv_format_name(plan.swa_kv_format) +
                " global_kv=" + glimmer_kv_format_name(plan.global_kv_format) +
                " kv_res=" + std::to_string(plan.kv_resident_layers) + "/" + std::to_string(kGlimmerGlobalLayers) +
                " prefill_chunk=" + std::to_string(plan.prefill_chunk) +
                " swa_ring=" + std::to_string(plan.swa_ring_tokens) +
                " ctx=" + std::to_string(plan.ctx) +
                " parallel=" + std::to_string(plan.parallel) +
                " cpu_ffn_mib=" + std::to_string(plan.total_cpu_ffn_bytes / kMiB) +
                " bitplane_head=" + (plan.enable_bitplane_head ? "1" : "0") +
                " tile_deq_mib=" + std::to_string(plan.tile_deq_pool_bytes / kMiB) +
                " layer_outer=" + (plan.use_layer_outer_prefill ? "1" : "0") +
                " split=" + std::to_string(plan.split_layer);
    return plan;
}

// #12364: Re-budget buffers with the finalized chunk size and KV formats.
// Optional 2048-tok SWA rollback history must NEVER force an avoidable CPU FFN spill
// or demote a resident global KV layer out of VRAM!
inline GlimmerPlacementPlan plan_glimmer_buffers(GlimmerPlacementRequest req, int chunk,
                                                 GlimmerKvFormat global, GlimmerKvFormat swa,
                                                 bool rollback) {
    req.effective_chunk = chunk;
    req.kv_override = global;
    req.swa_kv_override = swa;
    req.reserve_rollback = false;
    auto compact = plan_glimmer_placement(req);
    if (!rollback || compact.total_cpu_ffn_bytes > 0) {
        return compact;
    }
    req.reserve_rollback = true;
    auto with_rb = plan_glimmer_placement(req);
    if (with_rb.swa_rollback &&
        (with_rb.total_cpu_ffn_bytes > 0 || with_rb.kv_resident_layers < compact.kv_resident_layers)) {
        return compact;
    }
    return with_rb;
}

} // namespace strata::glimmer
