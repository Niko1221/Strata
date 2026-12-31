#pragma once
// engine/src/glimmer/glimmer_runtime_flags.hpp - Pure host typed runtime flag parsing
// and normalization for Muse-Glimmer.
//
// Host-only C++17/C++20 header: zero CUDA/HIP/SYCL/Metal runtime dependencies.
// Complements glimmer_planner.hpp and glimmer_kv_pool.hpp without duplicating
// placement or KV-pool policy.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace strata::glimmer {

enum class SpecMode : std::uint8_t {
    Default = 0,
    Ze = 1,
};

enum class DraftDevicePref : std::uint8_t {
    Auto = 0,
    Tail = 1,
    Dev0 = 2,
};

enum class VisionFastMode : std::uint8_t {
    Off = 0,
    Stream2Slot = 1,
    Resident = 2,
};

enum class Df2SelectorMode : std::uint8_t {
    Greedy = 0,
    Bellman = 1,
    Viterbi = 2,
    Tree = 3,
};

namespace detail {

constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

constexpr bool eq_ascii_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

} // namespace detail

// Parse a boolean environment value strictly.
// Accepts "1", "true", "on", "yes" -> true and "0", "false", "off", "no" -> false
// (ASCII case-insensitive). Returns fallback for nullptr, empty, or unrecognized strings.
constexpr bool parse_env_bool(const char* val, bool fallback) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    const std::string_view sv(val);
    if (sv == "0" || detail::eq_ascii_icase(sv, "false") ||
        detail::eq_ascii_icase(sv, "off") || detail::eq_ascii_icase(sv, "no")) {
        return false;
    }
    if (sv == "1" || detail::eq_ascii_icase(sv, "true") ||
        detail::eq_ascii_icase(sv, "on") || detail::eq_ascii_icase(sv, "yes")) {
        return true;
    }
    return fallback;
}

// Parse a tri-state boolean: 0 (false), 1 (true), or -1 (unset/empty/unrecognized = auto).
constexpr int parse_env_tristate(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return -1;
    }
    const std::string_view sv(val);
    if (sv == "0" || detail::eq_ascii_icase(sv, "false") ||
        detail::eq_ascii_icase(sv, "off") || detail::eq_ascii_icase(sv, "no")) {
        return 0;
    }
    if (sv == "1" || detail::eq_ascii_icase(sv, "true") ||
        detail::eq_ascii_icase(sv, "on") || detail::eq_ascii_icase(sv, "yes")) {
        return 1;
    }
    return -1;
}

// Strict base-10 integer parser. Rejects nullptr, empty, bool words ("true"/"false"/"on"/"off"),
// whitespace, trailing garbage, overflow, and values outside [min_val, max_val].
constexpr bool parse_env_int_strict(const char* val, int min_val, int max_val, int& out) noexcept {
    if (val == nullptr || val[0] == '\0' || min_val > max_val) {
        return false;
    }
    const std::string_view sv(val);
    std::size_t idx = 0;
    bool negative = false;
    if (sv[idx] == '-') {
        negative = true;
        ++idx;
    } else if (sv[idx] == '+') {
        ++idx;
    }
    if (idx == sv.size()) {
        return false;
    }
    const std::uint64_t limit = negative
        ? (static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ull)
        : static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    std::uint64_t acc = 0;
    for (; idx < sv.size(); ++idx) {
        const char ch = sv[idx];
        if (ch < '0' || ch > '9') {
            return false;
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (acc > (limit - digit) / 10ull) {
            return false;
        }
        acc = acc * 10ull + digit;
    }
    const std::int64_t signed_val = negative
        ? (acc == static_cast<std::uint64_t>(std::numeric_limits<int>::max()) + 1ull
               ? static_cast<std::int64_t>(std::numeric_limits<int>::min())
               : -static_cast<std::int64_t>(acc))
        : static_cast<std::int64_t>(acc);
    if (signed_val < static_cast<std::int64_t>(min_val) ||
        signed_val > static_cast<std::int64_t>(max_val)) {
        return false;
    }
    out = static_cast<int>(signed_val);
    return true;
}

// Parse a strict integer in [min_val, max_val]; return fallback on invalid or out-of-range input.
constexpr int parse_env_int(const char* val, int min_val, int max_val, int fallback) noexcept {
    int parsed = fallback;
    return parse_env_int_strict(val, min_val, max_val, parsed) ? parsed : fallback;
}

// Parse a strict int and clamp it into [clamp_min, clamp_max].
// Returns false (leaving out unchanged) for non-numeric inputs such as "true" or "abc".
constexpr bool parse_env_int_clamped_opt(const char* val, int clamp_min, int clamp_max,
                                         int& out) noexcept {
    if (clamp_min > clamp_max) {
        return false;
    }
    int parsed = 0;
    if (!parse_env_int_strict(val, std::numeric_limits<int>::min(),
                              std::numeric_limits<int>::max(), parsed)) {
        return false;
    }
    out = std::max(clamp_min, std::min(clamp_max, parsed));
    return true;
}

// Parse a strict int and clamp it into [clamp_min, clamp_max]; return fallback on invalid input.
constexpr int parse_env_int_clamped(const char* val, int clamp_min, int clamp_max,
                                    int fallback) noexcept {
    int out = fallback;
    return parse_env_int_clamped_opt(val, clamp_min, clamp_max, out) ? out : fallback;
}

// Parse a finite decimal double >= min_val. Rejects nullptr, empty, leading whitespace,
// hex floats, trailing garbage, NaN/Inf, and values below min_val.
inline double parse_env_double(const char* val, double min_val, double fallback) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    if (std::isspace(static_cast<unsigned char>(val[0]))) {
        return fallback;
    }
    const std::size_t idx = (val[0] == '+' || val[0] == '-') ? 1u : 0u;
    if (val[idx] != '\0' && val[idx] == '0' &&
        (val[idx + 1u] == 'x' || val[idx + 1u] == 'X')) {
        return fallback;
    }
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(val, &end);
    if (errno != 0 || end == val || *end != '\0' || !std::isfinite(d) || d < min_val) {
        return fallback;
    }
    return d;
}

constexpr int parse_tc16_bm(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return 0;
    }
    const std::string_view sv(val);
    if (sv == "16") return 16;
    if (sv == "32") return 32;
    if (sv == "64") return 64;
    return 0;
}

constexpr int parse_tiles70_warps(const char* val, int fallback = 8) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    int parsed = 0;
    if (!parse_env_int_strict(val, 4, 16, parsed)) {
        return fallback;
    }
    if (parsed == 4 || parsed == 8 || parsed == 16) {
        return parsed;
    }
    return fallback;
}

constexpr SpecMode parse_spec_mode(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return SpecMode::Default;
    }
    return detail::eq_ascii_icase(std::string_view(val), "ze")
               ? SpecMode::Ze
               : SpecMode::Default;
}

constexpr DraftDevicePref parse_draft_device_pref(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return DraftDevicePref::Auto;
    }
    const std::string_view sv(val);
    if (detail::eq_ascii_icase(sv, "tail")) {
        return DraftDevicePref::Tail;
    }
    if (sv == "0") {
        return DraftDevicePref::Dev0;
    }
    return DraftDevicePref::Auto;
}

constexpr Df2SelectorMode parse_df2_selector_mode(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return Df2SelectorMode::Tree;
    }
    const std::string_view sv(val);
    if (detail::eq_ascii_icase(sv, "greedy"))  return Df2SelectorMode::Greedy;
    if (detail::eq_ascii_icase(sv, "bellman")) return Df2SelectorMode::Bellman;
    if (detail::eq_ascii_icase(sv, "viterbi")) return Df2SelectorMode::Viterbi;
    if (detail::eq_ascii_icase(sv, "tree"))    return Df2SelectorMode::Tree;
    return Df2SelectorMode::Tree;
}

// Typed snapshot of all Muse-Glimmer runtime environment flags across v0.2.38,
// the opt-in CUDA/ViT perf flags, and the Volta sm_70 packing flags.
struct GlimmerRuntimeFlags {
    static constexpr int kMaxKvSplits = 64;
    static constexpr int kMaxGlobalLayers = 13;
    static constexpr int kMinPrefillChunk = 64;
    static constexpr int kMaxPrefillChunk = 8192;
    static constexpr int kDefaultKvSplitsT1 = 64;
    static constexpr int kDefaultKvSplitsT16 = 32;
    static constexpr int kDefaultV70Blocks = 240;
    static constexpr int kMaxV70Blocks = 4096;
    static constexpr int kDefaultTiles70Warps = 8;
    static constexpr int kMaxNcDeqMib = 16384;
    static constexpr int kMinVramReserveMib = 64;
    static constexpr int kMaxVramReserveMib = 131072;
    static constexpr double kMinVramGibCap = 4.0;

    // ---- v0.2.38 glimmer_engine.cu flags ----
    bool kv_split = true;                 // GLIMMER_KV_SPLIT
    bool fast_exp2 = false;               // GLIMMER_FAST_EXP2
    bool no_tc16 = false;                 // GLIMMER_NO_TC16
    bool profile_ops = false;             // GLIMMER_PROFILE_OPS
    bool profile = false;                 // GLIMMER_PROFILE

    int kv_splits_t1 = kDefaultKvSplitsT1;    // GLIMMER_KV_SPLITS_T1 (clamped [1, 64])
    bool has_kv_splits_t1 = false;
    int kv_splits_t16 = kDefaultKvSplitsT16;  // GLIMMER_KV_SPLITS_T16 (clamped [1, 64])
    bool has_kv_splits_t16 = false;

    SpecMode spec_mode = SpecMode::Default;   // GLIMMER_SPEC_MODE ("ze")
    int tc16_bm_mode = 0;                     // GLIMMER_TC16_BM (0=auto, 16/32/64)
    int kv_resident_override = -1;            // GLIMMER_KV_RESIDENT (-1=auto, 0..13)
    double vram_gib_cap = 0.0;                // GLIMMER_VRAM_GIB (0=disabled, else >= 4.0)
    int vram_reserve_mib = 0;                 // GLIMMER_VRAM_RESERVE_MIB (0=auto, else 64..131072 MiB; #11621)
    int kv_flash_fp32_override = -1;          // GLIMMER_KV_FLASH_FP32 (-1=auto, 0=off, 1=on)
    int sm61_dp4a_override = -1;              // GLIMMER_SM61_DP4A (-1=auto, 0=off, 1=on)
    int prefill_chunk = 0;                    // GLIMMER_PREFILL_CHUNK (0=auto, else 64..8192)
    bool suffix = true;                       // GLIMMER_SUFFIX
    bool bf16_prefill = false;                // GLIMMER_BF16_PREFILL
    bool prefill_mxfp8 = false;               // GLIMMER_PREFILL_MXFP8
    int prefill_mxfp8_override = -1;          // GLIMMER_PREFILL_MXFP8 (-1=auto, 0=off, 1=on)
    int tap_pinned_override = -1;             // GLIMMER_TAP_PINNED (-1=auto, 0=off, 1=on)
    bool disable_iq_repack = false;           // GLIMMER_DISABLE_IQ_REPACK
    bool disable_sm86_tiled = false;          // GLIMMER_DISABLE_SM86_TILED
    bool tiles_sm75 = false;                  // GLIMMER_TILES_SM75
    int tiles_sm75_override = -1;             // GLIMMER_TILES_SM75 (-1=auto [ON on sm_75], 0=off, 1=on)
    bool fuse_q8_epi = true;                  // GLIMMER_FUSE_Q8_EPI
    bool pf_q8tile = true;                    // GLIMMER_PF_Q8TILE
    int nc_deq_mib = -1;                      // GLIMMER_NC_DEQ_MIB (-1=auto, 0=full, >0 MiB)

    // ---- v0.2.38 glimmer_model.hpp & glimmer_vision.cpp flags ----
    DraftDevicePref draft_device = DraftDevicePref::Auto; // GLIMMER_DRAFT_DEVICE
    bool muse_vision_cpu = false;                         // MUSE_VISION_CPU
    int ncxv_threads = 0;                                 // NCXV_THREADS (0=auto, else >= 1)
    bool ncxv_threads_invalid = false;

    // ---- Opt-in perf flags (default OFF; sm_86 defaults ON when unset) ----
    bool q4k_group_repack = false;        // GLIMMER_Q4K_GROUP_REPACK
    int q4k_group_repack_override = -1;   // GLIMMER_Q4K_GROUP_REPACK (-1=auto, 0=off, 1=on)
    bool kvq_tc_split = false;            // GLIMMER_KVQ_TC_SPLIT
    int kvq_tc_split_override = -1;       // GLIMMER_KVQ_TC_SPLIT (-1=auto, 0=off, 1=on)
    bool kv_split_rs = false;             // GLIMMER_KV_SPLIT_RS
    int kv_split_rs_override = -1;        // GLIMMER_KV_SPLIT_RS (-1=auto [ON for SIMT Split-KV], 0=off, 1=on)
    bool sm86_int8_prefill = false;       // GLIMMER_SM86_INT8_PREFILL
    bool batch_sync_consolidate = false;  // GLIMMER_BATCH_SYNC_CONSOLIDATE
    bool vision_gpu_fast = false;         // GLIMMER_VISION_GPU_FAST
    int vision_gpu_fast_override = -1;    // GLIMMER_VISION_GPU_FAST (-1=auto [ON sm_80+], 0=off, 1=on)
    bool vision_gpu_resident = false;     // GLIMMER_VISION_GPU_RESIDENT

    // ---- Volta sm_70 packing flags ----
    bool pack_q4k = true;                       // GLIMMER_PACK_Q4K
    bool tiles70 = true;                        // GLIMMER_TILES70
    int v70_blocks = kDefaultV70Blocks;         // GLIMMER_V70_BLOCKS (unified default, [1, 4096])
    int tiles70_warps = kDefaultTiles70Warps;   // GLIMMER_TILES70_WARPS (4, 8, or 16)

    // ---- DFlash-2 selector / adaptive / tree / suffix flags ----
    Df2SelectorMode df2_selector = Df2SelectorMode::Tree;   // GLIMMER_DF2_SELECTOR
    float df2_tau = 1.5f;                                   // GLIMMER_DF2_TAU [0.1, 10.0]
    float df2_beta0 = 0.5f;                                 // GLIMMER_DF2_BETA0 [0.0, 2.0]
    float df2_beta_deep = 0.5f;                             // GLIMMER_DF2_BETA_DEEP [0.0, 2.0]
    float df2_gamma = 1.0f;                                 // GLIMMER_DF2_GAMMA [0.1, 1.0]
    float df2_logz = 0.0f;                                  // GLIMMER_DF2_LOGZ [0.0, 2.0]
    float df2_tau_ramp = 0.0f;                              // GLIMMER_DF2_TAU_RAMP [0.0, 1.0]
    bool df2_adaptive = false;                              // GLIMMER_DF2_ADAPTIVE
    bool suffix_strict = true;                              // GLIMMER_SUFFIX_STRICT

    constexpr bool ze_spec() const noexcept {
        return spec_mode == SpecMode::Ze;
    }

    constexpr VisionFastMode vision_fast_mode() const noexcept {
        if (!vision_gpu_fast) return VisionFastMode::Off;
        return vision_gpu_resident ? VisionFastMode::Resident : VisionFastMode::Stream2Slot;
    }

    // Clamp programmatically constructed or modified fields to safe invariants.
    constexpr void normalize() noexcept {
        if (kv_splits_t1 < 1) {
            kv_splits_t1 = 1;
        } else if (kv_splits_t1 > kMaxKvSplits) {
            kv_splits_t1 = kMaxKvSplits;
        }
        if (kv_splits_t16 < 1) {
            kv_splits_t16 = 1;
        } else if (kv_splits_t16 > kMaxKvSplits) {
            kv_splits_t16 = kMaxKvSplits;
        }
        if (tc16_bm_mode != 16 && tc16_bm_mode != 32 && tc16_bm_mode != 64) {
            tc16_bm_mode = 0;
        }
        if (kv_resident_override < -1) {
            kv_resident_override = -1;
        } else if (kv_resident_override > kMaxGlobalLayers) {
            kv_resident_override = kMaxGlobalLayers;
        }
        if (!(vram_gib_cap >= kMinVramGibCap)) {
            vram_gib_cap = 0.0;
        }
        if (vram_reserve_mib < kMinVramReserveMib) {
            vram_reserve_mib = 0;
        } else if (vram_reserve_mib > kMaxVramReserveMib) {
            vram_reserve_mib = kMaxVramReserveMib;
        }
        if (kv_flash_fp32_override < -1 || kv_flash_fp32_override > 1) {
            kv_flash_fp32_override = -1;
        }
        if (sm61_dp4a_override < -1 || sm61_dp4a_override > 1) {
            sm61_dp4a_override = -1;
        }
        if (prefill_chunk < 0) {
            prefill_chunk = 0;
        } else if (prefill_chunk > 0) {
            if (prefill_chunk < kMinPrefillChunk) prefill_chunk = kMinPrefillChunk;
            else if (prefill_chunk > kMaxPrefillChunk) prefill_chunk = kMaxPrefillChunk;
        }
        if (tap_pinned_override < -1 || tap_pinned_override > 1) {
            tap_pinned_override = -1;
        }
        if (nc_deq_mib < -1) {
            nc_deq_mib = -1;
        } else if (nc_deq_mib > kMaxNcDeqMib) {
            nc_deq_mib = kMaxNcDeqMib;
        }
        if (ncxv_threads < 0) {
            ncxv_threads = 0;
        }
        if (v70_blocks < 1) {
            v70_blocks = 1;
        } else if (v70_blocks > kMaxV70Blocks) {
            v70_blocks = kMaxV70Blocks;
        }
        if (tiles70_warps != 4 && tiles70_warps != 8 && tiles70_warps != 16) {
            tiles70_warps = kDefaultTiles70Warps;
        }
        if (!(df2_tau >= 0.1f && df2_tau <= 10.0f)) {
            df2_tau = (df2_tau > 10.0f) ? 10.0f : ((df2_tau < 0.1f && df2_tau > 0.0f) ? 0.1f : 1.5f);
        }
        if (!(df2_beta0 >= 0.0f && df2_beta0 <= 2.0f)) {
            df2_beta0 = (df2_beta0 > 2.0f) ? 2.0f : 0.5f;
        }
        if (!(df2_beta_deep >= 0.0f && df2_beta_deep <= 2.0f)) {
            df2_beta_deep = (df2_beta_deep > 2.0f) ? 2.0f : 0.5f;
        }
        if (!(df2_gamma >= 0.1f && df2_gamma <= 1.0f)) {
            df2_gamma = (df2_gamma > 1.0f) ? 1.0f : ((df2_gamma < 0.1f && df2_gamma > 0.0f) ? 0.1f : 1.0f);
        }
        if (!(df2_logz >= 0.0f && df2_logz <= 2.0f)) {
            df2_logz = (df2_logz > 2.0f) ? 2.0f : 0.0f;
        }
        if (!(df2_tau_ramp >= 0.0f && df2_tau_ramp <= 1.0f)) {
            df2_tau_ramp = (df2_tau_ramp > 1.0f) ? 1.0f : 0.0f;
        }
    }

    template <typename Lookup>
    static GlimmerRuntimeFlags from_env(Lookup&& lookup) {
        GlimmerRuntimeFlags f;

        // v0.2.38 glimmer_engine.cu
        f.kv_split = parse_env_bool(lookup("GLIMMER_KV_SPLIT"), true);
        f.fast_exp2 = parse_env_bool(lookup("GLIMMER_FAST_EXP2"), false);
        f.no_tc16 = parse_env_bool(lookup("GLIMMER_NO_TC16"), false);
        f.profile_ops = parse_env_bool(lookup("GLIMMER_PROFILE_OPS"), false);
        f.profile = (lookup("GLIMMER_PROFILE") != nullptr);

        int splits = 0;
        if (parse_env_int_clamped_opt(lookup("GLIMMER_KV_SPLITS_T1"), 1, kMaxKvSplits, splits)) {
            f.kv_splits_t1 = splits;
            f.has_kv_splits_t1 = true;
        }
        if (parse_env_int_clamped_opt(lookup("GLIMMER_KV_SPLITS_T16"), 1, kMaxKvSplits, splits)) {
            f.kv_splits_t16 = splits;
            f.has_kv_splits_t16 = true;
        }

        f.spec_mode = parse_spec_mode(lookup("GLIMMER_SPEC_MODE"));
        f.tc16_bm_mode = parse_tc16_bm(lookup("GLIMMER_TC16_BM"));

        int kv_res = 0;
        if (parse_env_int_clamped_opt(lookup("GLIMMER_KV_RESIDENT"), 0, kMaxGlobalLayers, kv_res)) {
            f.kv_resident_override = kv_res;
        }

        f.vram_gib_cap = parse_env_double(lookup("GLIMMER_VRAM_GIB"), kMinVramGibCap, 0.0);
        f.vram_reserve_mib = parse_env_int(lookup("GLIMMER_VRAM_RESERVE_MIB"),
                                           kMinVramReserveMib, kMaxVramReserveMib, 0);
        f.kv_flash_fp32_override = parse_env_tristate(lookup("GLIMMER_KV_FLASH_FP32"));
        f.sm61_dp4a_override = parse_env_tristate(lookup("GLIMMER_SM61_DP4A"));
        f.prefill_chunk = parse_env_int_clamped(lookup("GLIMMER_PREFILL_CHUNK"),
                                                kMinPrefillChunk, kMaxPrefillChunk, 0);
        f.suffix = parse_env_bool(lookup("GLIMMER_SUFFIX"), true);
        f.bf16_prefill = (lookup("GLIMMER_BF16_PREFILL") != nullptr);
        f.prefill_mxfp8_override = parse_env_tristate(lookup("GLIMMER_PREFILL_MXFP8"));
        f.prefill_mxfp8 = (f.prefill_mxfp8_override == 1);
        f.tap_pinned_override = parse_env_tristate(lookup("GLIMMER_TAP_PINNED"));
        f.disable_iq_repack = parse_env_bool(lookup("GLIMMER_DISABLE_IQ_REPACK"), false);
        f.disable_sm86_tiled = parse_env_bool(lookup("GLIMMER_DISABLE_SM86_TILED"), false);
        f.tiles_sm75_override = parse_env_tristate(lookup("GLIMMER_TILES_SM75"));
        f.tiles_sm75 = (f.tiles_sm75_override == 1);
        f.fuse_q8_epi = parse_env_bool(lookup("GLIMMER_FUSE_Q8_EPI"), true);
        f.pf_q8tile = parse_env_bool(lookup("GLIMMER_PF_Q8TILE"), true);
        f.nc_deq_mib = parse_env_int(lookup("GLIMMER_NC_DEQ_MIB"), 0, kMaxNcDeqMib, -1);

        // v0.2.38 glimmer_model.hpp & glimmer_vision.cpp
        f.draft_device = parse_draft_device_pref(lookup("GLIMMER_DRAFT_DEVICE"));
        f.muse_vision_cpu = parse_env_bool(lookup("MUSE_VISION_CPU"), false);
        if (const char* lim = lookup("NCXV_THREADS"); lim != nullptr && lim[0] != '\0') {
            int parsed = 0;
            if (!parse_env_int_strict(lim, 1, std::numeric_limits<int>::max(), parsed)) {
                f.ncxv_threads_invalid = true;
            } else {
                f.ncxv_threads = parsed;
            }
        }

        // Opt-in perf flags
        f.q4k_group_repack_override = parse_env_tristate(lookup("GLIMMER_Q4K_GROUP_REPACK"));
        f.q4k_group_repack = (f.q4k_group_repack_override == 1);
        f.kvq_tc_split_override = parse_env_tristate(lookup("GLIMMER_KVQ_TC_SPLIT"));
        f.kvq_tc_split = (f.kvq_tc_split_override == 1);
        f.kv_split_rs_override = parse_env_tristate(lookup("GLIMMER_KV_SPLIT_RS"));
        f.kv_split_rs = (f.kv_split_rs_override == 1);
        f.sm86_int8_prefill = parse_env_bool(lookup("GLIMMER_SM86_INT8_PREFILL"), false);
        f.batch_sync_consolidate = parse_env_bool(lookup("GLIMMER_BATCH_SYNC_CONSOLIDATE"), false);
        f.vision_gpu_fast_override = parse_env_tristate(lookup("GLIMMER_VISION_GPU_FAST"));
        f.vision_gpu_fast = (f.vision_gpu_fast_override == 1);
        f.vision_gpu_resident = parse_env_bool(lookup("GLIMMER_VISION_GPU_RESIDENT"), false);

        // Volta sm_70 packing flags
        f.pack_q4k = parse_env_bool(lookup("GLIMMER_PACK_Q4K"), true);
        f.tiles70 = parse_env_bool(lookup("GLIMMER_TILES70"), true);
        f.v70_blocks = parse_env_int_clamped(lookup("GLIMMER_V70_BLOCKS"),
                                             1, kMaxV70Blocks, kDefaultV70Blocks);
        f.tiles70_warps = parse_tiles70_warps(lookup("GLIMMER_TILES70_WARPS"),
                                              kDefaultTiles70Warps);

        // DFlash-2 redesign flags
        f.df2_selector = parse_df2_selector_mode(lookup("GLIMMER_DF2_SELECTOR"));
        f.df2_tau = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_TAU"), 0.1, 1.5));
        f.df2_beta0 = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_BETA0"), 0.0, 0.5));
        f.df2_beta_deep = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_BETA_DEEP"), 0.0, 0.5));
        f.df2_gamma = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_GAMMA"), 0.1, 1.0));
        f.df2_logz = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_LOGZ"), 0.0, 0.0));
        f.df2_tau_ramp = static_cast<float>(parse_env_double(lookup("GLIMMER_DF2_TAU_RAMP"), 0.0, 0.0));
        f.df2_adaptive = parse_env_bool(lookup("GLIMMER_DF2_ADAPTIVE"), false);
        f.suffix_strict = parse_env_bool(lookup("GLIMMER_SUFFIX_STRICT"), true);

        f.normalize();
        return f;
    }

    static GlimmerRuntimeFlags from_process_env() {
        return from_env([](const char* key) -> const char* {
            return std::getenv(key);
        });
    }
};

constexpr void normalize_flags(GlimmerRuntimeFlags& flags) noexcept {
    flags.normalize();
}

} // namespace strata::glimmer
