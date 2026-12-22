#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace strata::glimmer {

enum class KvMode { Fp16, Q8_0, Q5_0, Q4_0 };

enum class VisionGpuMode { Off, Stream2Slot, Resident };

struct HipOptions {
    int hot_layers = -1;
    int slots = 4;
    int chunk = 128;
    int draft_tokens = 4;
};

struct GlimmerLaunchConfig {
    std::string target_gguf;
    std::string draft_gguf;
    int gpus = 1;
    int max_context = 4096;
    KvMode kv_mode = KvMode::Fp16;
    bool elastic = false;
    int kv_init_tokens = 4096;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    int image_cache_mib = 512;
    std::string image_cache_dir;
    int image_cache_disk_mib = 2048;
    int image_cache_disk_days = 30;
    int split_layer = 0;
    int max_batch = 1;
    HipOptions hip{};
    bool vision_gpu = false;
};

struct GlimmerTensorContract {
    std::string_view layer_prefix{"blk."};
    std::string_view dense_qkv_role{"attn_q.weight"};
    std::string_view ffn_gate_role{"ffn_gate.weight"};
    std::string_view ffn_up_role{"ffn_up.weight"};
    std::string_view ffn_down_role{"ffn_down.weight"};
    std::string_view tokenizer_kind{"gguf-bpe"};
    std::string_view container_format{"gguf"};

    constexpr bool valid() const noexcept {
        return !layer_prefix.empty() &&
               !dense_qkv_role.empty() &&
               !ffn_gate_role.empty() &&
               !ffn_up_role.empty() &&
               !ffn_down_role.empty() &&
               !tokenizer_kind.empty() &&
               !container_format.empty();
    }
};

struct GlimmerFamilyDescriptor {
    std::string_view arch_key{"muse-glimmer"};
    std::string_view arch_alias{"muse_glimmer"};
    std::string_view display_name{"Muse-Glimmer-1.5-30B"};
    int num_layers = 52;
    int swa_window = 2048;
    int default_max_context = 32768;
    int default_vocab_size = 202048;
    int kPatchTokenId = 200092;
    int kImageStartTokenId = 200080;
    int kImageEndTokenId = 200081;
    int default_image_size = 896;
    int default_patch_size = 14;
    int default_merge_size = 2;
    std::string_view default_drafter{"dflash2"};
    GlimmerTensorContract tensors{};

    constexpr bool valid() const noexcept {
        return !arch_key.empty() &&
               !arch_alias.empty() &&
               !display_name.empty() &&
               num_layers > 0 &&
               swa_window >= 0 &&
               default_max_context > 0 &&
               default_vocab_size > 0 &&
               kPatchTokenId >= 0 && kPatchTokenId < default_vocab_size &&
               kImageStartTokenId >= 0 && kImageStartTokenId < default_vocab_size &&
               kImageEndTokenId >= 0 && kImageEndTokenId < default_vocab_size &&
               kPatchTokenId != kImageStartTokenId &&
               kPatchTokenId != kImageEndTokenId &&
               kImageStartTokenId != kImageEndTokenId &&
               default_image_size > 0 &&
               default_patch_size > 0 &&
               default_merge_size > 0 &&
               !default_drafter.empty() &&
               tensors.valid();
    }
};

inline constexpr GlimmerFamilyDescriptor kMuseGlimmerDescriptor{};

struct [[nodiscard]] PlanCheck {
    bool ok = true;
    const char* reason = "";
    constexpr explicit operator bool() const noexcept { return ok; }
};

inline constexpr PlanCheck validate_swa_resume(int target_swa_ring_cap, int target_sw_win,
                                               std::int64_t target_swa_oldest, int pos0,
                                               int kv_valid_end, bool kv_corrupted) noexcept {
    if (target_swa_ring_cap < 0) {
        return {false, "target_swa_ring_cap must be >= 0"};
    }
    if (target_sw_win < 0) {
        return {false, "target_sw_win must be >= 0"};
    }
    if (target_swa_oldest < 0) {
        return {false, "target_swa_oldest must be >= 0"};
    }
    if (kv_valid_end < 0) {
        return {false, "kv_valid_end must be >= 0"};
    }
    if (pos0 <= 0) {
        return {true, ""};
    }
    if (kv_corrupted) {
        return {false, "KV cache invalidated by previous cancellation; start from pos0=0"};
    }
    if (pos0 > kv_valid_end) {
        return {false, "Explicit pos0 exceeds initialized KV extent"};
    }
    if (target_swa_ring_cap > 0 && target_swa_oldest > 0) {
        const std::int64_t earliest = (static_cast<std::int64_t>(pos0) + 1 - target_sw_win > 0)
            ? (static_cast<std::int64_t>(pos0) + 1 - target_sw_win)
            : 0;
        if (earliest < target_swa_oldest) {
            return {false, "Explicit pos0 needs SWA keys older than the live ring"};
        }
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_batch_policy(int max_batch, KvMode kv_mode,
                                                 bool elastic) noexcept {
    if (max_batch < 1) {
        return {false, "max_batch must be >= 1"};
    }
    if (max_batch > 1 && elastic) {
        return {false, "--batch > 1 is not supported with --elastic 1"};
    }
    if (max_batch > 1 && (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)) {
        return {false, "--batch > 1 requires --kv fp16 or --kv q8_0"};
    }
    return {true, ""};
}

inline constexpr PlanCheck validate_hip_options(const HipOptions& hip, int max_context,
                                                int slots_max = 16) noexcept {
    if (max_context < 256) {
        return {false, "HIP max_context must be >= 256"};
    }
    if (hip.chunk < 16 || hip.chunk > 65535) {
        return {false, "HIP --chunk must be in 16..65535"};
    }
    if (hip.draft_tokens < 1 || hip.draft_tokens > 15) {
        return {false, "HIP --draft-tokens must be in 1..15"};
    }
    if (hip.slots < 2 || hip.slots > slots_max) {
        return {false, "HIP --tier-slots out of supported range"};
    }
    return {true, ""};
}

inline PlanCheck validate_launch_config(const GlimmerLaunchConfig& cfg) noexcept {
    if (cfg.target_gguf.empty()) {
        return {false, "target_gguf path must not be empty"};
    }
    if (cfg.gpus < 1) {
        return {false, "--gpus must be >= 1"};
    }
    if (cfg.max_context < 1) {
        return {false, "--capacity / --max-context must be >= 1"};
    }
    if (cfg.kv_init_tokens < 1) {
        return {false, "--kv-init must be >= 1"};
    }
    if (cfg.split_layer < 0) {
        return {false, "--split-layer must be >= 0"};
    }
    if (cfg.image_cache_mib < 0) {
        return {false, "--image-cache-mib must be >= 0"};
    }
    if (cfg.image_cache_disk_mib < 0) {
        return {false, "--image-cache-disk-mib must be >= 0"};
    }
    if (cfg.image_cache_disk_days < 0) {
        return {false, "--image-cache-disk-days must be >= 0"};
    }
    if (cfg.max_batch < 1 || cfg.max_batch > 64) {
        return {false, "--batch must be in 1..64"};
    }
    if (cfg.kv_mode != KvMode::Fp16 && cfg.kv_mode != KvMode::Q8_0 &&
        cfg.kv_mode != KvMode::Q5_0 && cfg.kv_mode != KvMode::Q4_0) {
        return {false, "invalid KvMode"};
    }
    return validate_batch_policy(cfg.max_batch, cfg.kv_mode, cfg.elastic);
}

inline constexpr PlanCheck validate_hip_device(int warp_size) noexcept {
    if (warp_size == 32) {
        return {true, ""};
    }
    return {false, "HIP muse-glimmer kernels require wave32 (RDNA2/3/4); wave64 devices are not yet supported"};
}

inline bool parse_env_bool(const char* val, bool fallback) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return fallback;
    }
    const std::string_view sv(val);
    if (sv == "0" || sv == "false" || sv == "FALSE" ||
        sv == "off" || sv == "OFF" || sv == "no" || sv == "NO") {
        return false;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" ||
        sv == "on" || sv == "ON" || sv == "yes" || sv == "YES") {
        return true;
    }
    return fallback;
}

// Returns 0 for false, 1 for true, or -1 when unset/empty/unrecognized (auto mode).
inline int parse_env_tristate(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return -1;
    }
    const std::string_view sv(val);
    if (sv == "0" || sv == "false" || sv == "FALSE" ||
        sv == "off" || sv == "OFF" || sv == "no" || sv == "NO") {
        return 0;
    }
    if (sv == "1" || sv == "true" || sv == "TRUE" ||
        sv == "on" || sv == "ON" || sv == "yes" || sv == "YES") {
        return 1;
    }
    return -1;
}

inline int parse_tc16_bm(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return 0;
    }
    const std::string_view sv(val);
    if (sv == "16") return 16;
    if (sv == "32") return 32;
    if (sv == "64") return 64;
    return 0;
}

inline bool penalty_counts_prompt(const char* env_val) noexcept {
    // Matches glimmer_engine.cu and hip/glimmer_hip.cu: default is false unless explicitly enabled.
    return parse_env_bool(env_val, false);
}

struct GlimmerRuntimeFlags {
    bool penalty_prompt = false;
    bool bf16_prefill = false;
    bool fuse_q8_epi = true;
    bool int8_prefill = false;
    bool profile = false;
    int low_vram_override = -1; // -1 = auto, 0 = off, 1 = on
    int tc16_bm_mode = 0;       // 0 = auto, or 16/32/64
    bool pf_q8_q8tile = true;
    bool pf_kvq_q8tile = true;
    bool pf_q8tile = true;
    bool vision_gpu = false;          // opt-in CUDA BF16 ViT path (default off: CPU path unchanged; 2-slot ~141 MiB transient streaming)
    bool vision_gpu_resident = false; // opt-in persistent ~3.5 GiB VRAM residency in GlimmerVision::Impl (only when vision_gpu is true)
    bool swa_ring_tight = false;      // opt-in right-sized SWA KV ring (default off)
    bool tc16_q4k_gm = false;         // opt-in exact group-major Q4_K TC16 metadata (default off)
    bool kvq_fuse_s2_gate = false;    // opt-in exact fused Q4_0/Q5_0 S2+gate (default off)
    bool kvq_tc_split = false;        // opt-in Tensor Core mma.sync.m16n8k16 Split-KV S1 for Q4_0/Q5_0 (default off)
    bool batch_sync_consolidate = false; // opt-in sampled-batch host-sync consolidation (default off)

    constexpr VisionGpuMode vision_gpu_mode() const noexcept {
        if (!vision_gpu) return VisionGpuMode::Off;
        return vision_gpu_resident ? VisionGpuMode::Resident : VisionGpuMode::Stream2Slot;
    }

    template <typename Lookup>
    static GlimmerRuntimeFlags from_lookup(Lookup&& lookup) {
        GlimmerRuntimeFlags flags;
        flags.penalty_prompt = penalty_counts_prompt(lookup("STRATA_PENALTY_PROMPT"));
        flags.bf16_prefill = parse_env_bool(lookup("GLIMMER_BF16_PREFILL"), false);
        flags.fuse_q8_epi = parse_env_bool(lookup("GLIMMER_FUSE_Q8_EPI"), true);
        flags.int8_prefill = parse_env_bool(lookup("GLIMMER_INT8_PREFILL"), false);
        flags.profile = parse_env_bool(lookup("GLIMMER_PROFILE"), false);
        flags.low_vram_override = parse_env_tristate(lookup("GLIMMER_LOW_VRAM"));
        flags.tc16_bm_mode = parse_tc16_bm(lookup("GLIMMER_TC16_BM"));
        flags.pf_q8_q8tile = parse_env_bool(lookup("GLIMMER_PF_Q8_Q8TILE"), true);
        flags.pf_kvq_q8tile = parse_env_bool(lookup("GLIMMER_PF_KVQ_Q8TILE"), true);
        flags.pf_q8tile = parse_env_bool(lookup("GLIMMER_PF_Q8TILE"), true);
        flags.vision_gpu = parse_env_bool(lookup("GLIMMER_VISION_GPU"), false);
        flags.vision_gpu_resident = parse_env_bool(lookup("GLIMMER_VISION_GPU_RESIDENT"), false);
        flags.swa_ring_tight = parse_env_bool(lookup("GLIMMER_SWA_RING_TIGHT"), false);
        flags.tc16_q4k_gm = parse_env_bool(lookup("GLIMMER_TC16_Q4K_GM"), false);
        flags.kvq_fuse_s2_gate = parse_env_bool(lookup("GLIMMER_KVQ_FUSE_S2_GATE"), false);
        flags.kvq_tc_split = parse_env_bool(lookup("GLIMMER_KVQ_TC_SPLIT"), false);
        flags.batch_sync_consolidate = parse_env_bool(lookup("GLIMMER_BATCH_SYNC_CONSOLIDATE"), false);
        return flags;
    }
};

} // namespace strata::glimmer
