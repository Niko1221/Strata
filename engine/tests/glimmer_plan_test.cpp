#undef NDEBUG
// Pure-host contract tests for Glimmer plan validation, SWA resume rules,
// batch policy checks, and image placeholder protocol validation.

#include "glimmer_plan.hpp"
#include "glimmer_protocol.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string_view>

using strata::glimmer::GlimmerFamilyDescriptor;
using strata::glimmer::GlimmerLaunchConfig;
using strata::glimmer::GlimmerRuntimeFlags;
using strata::glimmer::GlimmerTensorContract;
using strata::glimmer::HipOptions;
using strata::glimmer::KvMode;
using strata::glimmer::PlanCheck;
using strata::glimmer::VisionGpuMode;
using strata::glimmer::image_placeholder_error;
using strata::glimmer::kMuseGlimmerDescriptor;
using strata::glimmer::parse_env_bool;
using strata::glimmer::parse_env_tristate;
using strata::glimmer::parse_tc16_bm;
using strata::glimmer::penalty_counts_prompt;
using strata::glimmer::validate_batch_policy;
using strata::glimmer::validate_hip_device;
using strata::glimmer::validate_hip_options;
using strata::glimmer::validate_launch_config;
using strata::glimmer::validate_swa_resume;

static_assert(kMuseGlimmerDescriptor.valid(), "kMuseGlimmerDescriptor must be valid");
static_assert(kMuseGlimmerDescriptor.tensors.valid(), "kMuseGlimmerDescriptor.tensors must be valid");
static_assert(validate_swa_resume(4096, 2048, 0, 1, 4096, false).ok, "pre-eviction pos0=1 must pass");
static_assert(validate_swa_resume(4096, 2048, 0, 2046, 4096, false).ok, "pre-eviction pos0=2046 must pass");
static_assert(!validate_swa_resume(4096, 2048, 10, 2056, 4096, false).ok, "earliest=9 < oldest=10 must fail");
static_assert(validate_swa_resume(4096, 2048, 10, 2057, 4096, false).ok, "earliest=10 >= oldest=10 must pass");
static_assert(!validate_swa_resume(-1, 2048, 0, 0, 4096, false).ok, "negative ring_cap must fail");
static_assert(!validate_swa_resume(4096, -1, 0, 0, 4096, false).ok, "negative sw_win must fail");
static_assert(!validate_swa_resume(4096, 2048, -1, 0, 4096, false).ok, "negative oldest must fail");
static_assert(!validate_swa_resume(4096, 2048, 0, 0, -1, false).ok, "negative kv_valid_end must fail");
static_assert(validate_batch_policy(1, KvMode::Q4_0, true).ok, "max_batch=1 must allow q4+elastic");
static_assert(!validate_batch_policy(2, KvMode::Fp16, true).ok, "max_batch>1 + elastic must fail");
static_assert(validate_hip_options(HipOptions{}, 4096).ok, "default HipOptions must pass");
static_assert(!validate_hip_options(HipOptions{}, 255).ok, "HIP max_context<256 must fail");
static_assert(validate_hip_device(32).ok, "HIP wave32 must pass");
static_assert(!validate_hip_device(64).ok, "HIP wave64 must fail");
static_assert(!validate_hip_device(0).ok, "HIP warpSize=0 must fail");
static_assert(!validate_hip_device(-1).ok, "HIP warpSize=-1 must fail");
static_assert(image_placeholder_error(1, 0) != nullptr, "(1, 0) must be rejected");
static_assert(image_placeholder_error(0, 1) == nullptr, "(0, 1) must be accepted");

static void check_descriptors() {
    assert(kMuseGlimmerDescriptor.valid());
    assert(kMuseGlimmerDescriptor.tensors.valid());
    // Golden field pins for GlimmerFamilyDescriptor and GlimmerTensorContract.
    assert(kMuseGlimmerDescriptor.arch_key == "muse-glimmer");
    assert(kMuseGlimmerDescriptor.arch_alias == "muse_glimmer");
    assert(kMuseGlimmerDescriptor.display_name == "Muse-Glimmer-1.5-30B");
    assert(kMuseGlimmerDescriptor.num_layers == 52);
    assert(kMuseGlimmerDescriptor.swa_window == 2048);
    assert(kMuseGlimmerDescriptor.default_max_context == 32768);
    assert(kMuseGlimmerDescriptor.default_vocab_size == 202048);
    assert(kMuseGlimmerDescriptor.default_drafter == "dflash2");
    assert(kMuseGlimmerDescriptor.tensors.layer_prefix == "blk.");
    assert(kMuseGlimmerDescriptor.tensors.dense_qkv_role == "attn_q.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_gate_role == "ffn_gate.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_up_role == "ffn_up.weight");
    assert(kMuseGlimmerDescriptor.tensors.ffn_down_role == "ffn_down.weight");
    assert(kMuseGlimmerDescriptor.tensors.tokenizer_kind == "gguf-bpe");
    assert(kMuseGlimmerDescriptor.tensors.container_format == "gguf");

    GlimmerTensorContract bad_tensors{};
    bad_tensors.layer_prefix = "";
    assert(!bad_tensors.valid());

    GlimmerFamilyDescriptor bad_desc = kMuseGlimmerDescriptor;
    bad_desc.num_layers = 0;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.tensors.tokenizer_kind = "";
    assert(!bad_desc.valid());

    // swa_window == 0 remains valid (full-context model).
    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.swa_window = 0;
    assert(bad_desc.valid());

    // Pairwise distinct image token IDs required.
    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kPatchTokenId = bad_desc.kImageStartTokenId;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kPatchTokenId = bad_desc.kImageEndTokenId;
    assert(!bad_desc.valid());

    bad_desc = kMuseGlimmerDescriptor;
    bad_desc.kImageStartTokenId = bad_desc.kImageEndTokenId;
    assert(!bad_desc.valid());
}

static void check_swa_resume() {
    constexpr int sw_win = 2048;
    constexpr int ring_cap = 4096;
    constexpr int kv_valid_end = 4096;

    // target_swa_oldest == 0: MUST pass for every pos0 in 0..4096 (including all of 1..2046).
    for (int pos0 = 0; pos0 <= 4096; ++pos0) {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, pos0, kv_valid_end, false);
        assert(static_cast<bool>(r));
        assert(r.ok);
    }

    // target_swa_oldest > 0: pass iff earliest = max(0, pos0 + 1 - sw_win) >= oldest.
    for (int64_t oldest : {int64_t(1), int64_t(512), int64_t(2048)}) {
        // pos0 <= 0 always resets cleanly even when oldest > 0.
        assert(validate_swa_resume(ring_cap, sw_win, oldest, 0, kv_valid_end, false).ok);
        for (int pos0 = 1; pos0 <= 4096; ++pos0) {
            const int64_t raw = static_cast<int64_t>(pos0) + 1 - sw_win;
            const int64_t earliest = (raw > 0) ? raw : 0;
            const bool expect_ok = (earliest >= oldest);
            const PlanCheck r = validate_swa_resume(ring_cap, sw_win, oldest, pos0, kv_valid_end, false);
            assert(r.ok == expect_ok);
            if (!r.ok) {
                assert(r.reason != nullptr && r.reason[0] != '\0');
            }
        }
    }

    // Corrupted KV fails for any pos0 > 0, passes for pos0 <= 0.
    assert(validate_swa_resume(ring_cap, sw_win, 0, 0, kv_valid_end, true).ok);
    for (int pos0 : {1, 16, 2046, 4096}) {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, pos0, kv_valid_end, true);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }

    // pos0 > kv_valid_end fails.
    {
        const PlanCheck r = validate_swa_resume(ring_cap, sw_win, 0, 101, 100, false);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }

    // target_swa_ring_cap == 0 (linear KV): passes regardless of target_swa_oldest.
    for (int pos0 = 0; pos0 <= 4096; ++pos0) {
        assert(validate_swa_resume(0, sw_win, 1024, pos0, kv_valid_end, false).ok);
    }

    // Golden SWA boundary table.
    struct SwaCase {
        int ring_cap;
        int win;
        int64_t oldest;
        int pos0;
        int kv_valid_end;
        bool corrupted;
        bool expected_ok;
    };
    const SwaCase golden[] = {
        {4096, 2048,    0,    0, 4096, false, true},
        {4096, 2048,    0,    1, 4096, false, true},
        {4096, 2048,    0, 2046, 4096, false, true},
        {4096, 2048,    1, 2047, 4096, false, false},
        {4096, 2048,    1, 2048, 4096, false, true},
        {4096, 2048,   41, 2087, 4096, false, false},
        {4096, 2048,   41, 2088, 4096, false, true},
        { 512,   64,   88,  150,  600, false, false},
        { 512,   64,   88,  151,  600, false, true},
        { 512,   64,   88,  151,  150, false, false},
        { 512,   64,   88,  151,  600, true,  false},
        { 512,   64,   88,    0,  600, true,  true},
        {   0,   64,   88,   10,  600, false, true},
    };
    for (const auto& c : golden) {
        const PlanCheck r = validate_swa_resume(c.ring_cap, c.win, c.oldest, c.pos0, c.kv_valid_end, c.corrupted);
        assert(r.ok == c.expected_ok);
    }

    // Negative ring/window/oldest/extent bounds must fail with non-empty reason.
    const PlanCheck neg_cases[] = {
        validate_swa_resume(-1, 2048, 0, 0, 4096, false),
        validate_swa_resume(4096, -1, 0, 0, 4096, false),
        validate_swa_resume(4096, 2048, -1, 0, 4096, false),
        validate_swa_resume(4096, 2048, 0, 0, -1, false),
    };
    for (const auto& r : neg_cases) {
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
    }
}

static void check_batch_policy() {
    const KvMode all_modes[] = {KvMode::Fp16, KvMode::Q8_0, KvMode::Q5_0, KvMode::Q4_0};

    // max_batch < 1 fails for all kv modes and elastic settings.
    for (int mb : {-2, 0}) {
        for (KvMode kv : all_modes) {
            for (bool elastic : {false, true}) {
                const PlanCheck r = validate_batch_policy(mb, kv, elastic);
                assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
            }
        }
    }

    // max_batch == 1 passes for all kv modes and elastic settings.
    for (KvMode kv : all_modes) {
        assert(validate_batch_policy(1, kv, false).ok);
        assert(validate_batch_policy(1, kv, true).ok);
    }

    // max_batch > 1: elastic fails; q5/q4 fail; fp16/q8 non-elastic pass.
    for (int mb : {2, 4, 16}) {
        for (KvMode kv : all_modes) {
            const PlanCheck re = validate_batch_policy(mb, kv, true);
            assert(!re.ok && re.reason != nullptr && re.reason[0] != '\0');
        }
        assert(validate_batch_policy(mb, KvMode::Fp16, false).ok);
        assert(validate_batch_policy(mb, KvMode::Q8_0, false).ok);
        const PlanCheck r_q5 = validate_batch_policy(mb, KvMode::Q5_0, false);
        const PlanCheck r_q4 = validate_batch_policy(mb, KvMode::Q4_0, false);
        assert(!r_q5.ok && r_q5.reason != nullptr && r_q5.reason[0] != '\0');
        assert(!r_q4.ok && r_q4.reason != nullptr && r_q4.reason[0] != '\0');
    }
}

static void check_launch_and_hip_options() {
    GlimmerLaunchConfig cfg;
    cfg.target_gguf = "Muse-Glimmer-1.5-30B.gguf";
    assert(cfg.vision_gpu == false);
    assert(static_cast<bool>(validate_launch_config(cfg)));

#if __cplusplus >= 202002L
    const GlimmerLaunchConfig desig{
        .target_gguf = "Muse-Glimmer-1.5-30B.gguf",
        .gpus = 1,
        .max_context = 8192,
        .kv_mode = KvMode::Q8_0,
        .elastic = false,
        .max_batch = 4,
        .hip = {.hot_layers = 40, .slots = 4, .chunk = 256, .draft_tokens = 8},
    };
    assert(validate_launch_config(desig).ok);
    assert(validate_hip_options(desig.hip, desig.max_context).ok);
#endif

    // Individual launch config rejections.
    auto bad = cfg;
    bad.target_gguf.clear();
    assert(!validate_launch_config(bad).ok);

    bad = cfg; bad.gpus = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_context = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.kv_init_tokens = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.split_layer = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_mib = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_disk_mib = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.image_cache_disk_days = -1; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 65; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.elastic = true; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.kv_mode = KvMode::Q4_0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 2; bad.kv_mode = KvMode::Q5_0; assert(!validate_launch_config(bad).ok);
    bad = cfg; bad.max_batch = 64; bad.kv_mode = KvMode::Fp16; assert(validate_launch_config(bad).ok);

    // Per-field HIP option bounds.
    HipOptions h{};
    assert(validate_hip_options(h, 256).ok);
    assert(!validate_hip_options(h, 255).ok);
    h = HipOptions{}; h.chunk = 15; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 16; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 65535; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.chunk = 65536; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 0; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 1; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 15; assert(validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.draft_tokens = 16; assert(!validate_hip_options(h, 4096).ok);
    h = HipOptions{}; h.slots = 1; assert(!validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 2; assert(validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 8; assert(validate_hip_options(h, 4096, 8).ok);
    h = HipOptions{}; h.slots = 9; assert(!validate_hip_options(h, 4096, 8).ok);
}

static void check_image_placeholders() {
    // Accepted pairs: (0,0), (0,1), (1,1), (2,2)
    assert(image_placeholder_error(0, 0) == nullptr);
    assert(image_placeholder_error(0, 1) == nullptr);
    assert(image_placeholder_error(1, 1) == nullptr);
    assert(image_placeholder_error(2, 2) == nullptr);

    // Rejected pairs: (0,2), (1,2), (2,1), (1,0)
    for (const auto& pair : (const std::size_t[][2]){{0, 2}, {1, 2}, {2, 1}, {1, 0}}) {
        const char* err = image_placeholder_error(pair[0], pair[1]);
        assert(err != nullptr && err[0] != '\0');
    }
}

static void check_hip_device() {
    const PlanCheck ok = validate_hip_device(32);
    assert(static_cast<bool>(ok) && ok.ok);

    for (int ws : {64, 0, -1}) {
        const PlanCheck r = validate_hip_device(ws);
        assert(!r.ok && r.reason != nullptr && r.reason[0] != '\0');
        const std::string_view msg(r.reason);
        assert(msg.find("wave32") != std::string_view::npos ||
               msg.find("wave64") != std::string_view::npos);
    }
}

static void check_env_flags() {
    // Fallback cases.
    assert(parse_env_bool(nullptr, false) == false);
    assert(parse_env_bool(nullptr, true) == true);
    assert(parse_env_bool("", false) == false);
    assert(parse_env_bool("", true) == true);
    assert(parse_env_bool("unknown", false) == false);
    assert(parse_env_bool("unknown", true) == true);
    assert(parse_env_bool("2", false) == false);
    assert(parse_env_bool("2", true) == true);

    // Explicit false spellings.
    for (const char* v : {"0", "false", "FALSE", "off", "OFF", "no", "NO"}) {
        assert(parse_env_bool(v, true) == false);
        assert(parse_env_bool(v, false) == false);
    }

    // Explicit true spellings.
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        assert(parse_env_bool(v, false) == true);
        assert(parse_env_bool(v, true) == true);
    }

    // STRATA_PENALTY_PROMPT default is false (matches glimmer_engine.cu:3660 and hip/glimmer_hip.cu:315).
    assert(penalty_counts_prompt(nullptr) == false);
    assert(penalty_counts_prompt("") == false);
    assert(penalty_counts_prompt("maybe") == false);
    for (const char* v : {"0", "false", "FALSE", "off", "OFF", "no", "NO"}) {
        assert(penalty_counts_prompt(v) == false);
    }
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        assert(penalty_counts_prompt(v) == true);
    }

    // parse_env_tristate checks.
    assert(parse_env_tristate(nullptr) == -1);
    assert(parse_env_tristate("") == -1);
    assert(parse_env_tristate("auto") == -1);
    for (const char* v : {"0", "false", "FALSE", "off", "OFF", "no", "NO"}) {
        assert(parse_env_tristate(v) == 0);
    }
    for (const char* v : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        assert(parse_env_tristate(v) == 1);
    }

    // parse_tc16_bm checks.
    assert(parse_tc16_bm(nullptr) == 0);
    assert(parse_tc16_bm("") == 0);
    assert(parse_tc16_bm("16") == 16);
    assert(parse_tc16_bm("32") == 32);
    assert(parse_tc16_bm("64") == 64);
    assert(parse_tc16_bm("128") == 0);
    assert(parse_tc16_bm("32x") == 0);

    // GlimmerRuntimeFlags::from_lookup deterministic map checks.
    struct EnvEntry {
        const char* key;
        const char* val;
    };
    auto make_lookup = [](const EnvEntry* entries, std::size_t n) {
        return [entries, n](const char* key) -> const char* {
            for (std::size_t i = 0; i < n; ++i) {
                if (std::strcmp(entries[i].key, key) == 0) return entries[i].val;
            }
            return nullptr;
        };
    };

    {
        const GlimmerRuntimeFlags defaults =
            GlimmerRuntimeFlags::from_lookup([](const char*) -> const char* { return nullptr; });
        assert(defaults.penalty_prompt == false);
        assert(defaults.bf16_prefill == false);
        assert(defaults.fuse_q8_epi == true);
        assert(defaults.int8_prefill == false);
        assert(defaults.profile == false);
        assert(defaults.low_vram_override == -1);
        assert(defaults.tc16_bm_mode == 0);
        assert(defaults.pf_q8_q8tile == true);
        assert(defaults.pf_kvq_q8tile == true);
        assert(defaults.pf_q8tile == true);
        assert(defaults.vision_gpu == false);
        assert(defaults.vision_gpu_resident == false);
        assert(defaults.vision_gpu_mode() == VisionGpuMode::Off);
        assert(defaults.swa_ring_tight == false);
        assert(defaults.tc16_q4k_gm == false);
        assert(defaults.kvq_fuse_s2_gate == false);
        assert(defaults.kvq_tc_split == false);
        assert(defaults.batch_sync_consolidate == false);
    }
    {
        const EnvEntry overrides[] = {
            {"STRATA_PENALTY_PROMPT", "1"},
            {"GLIMMER_BF16_PREFILL", "true"},
            {"GLIMMER_FUSE_Q8_EPI", "0"},
            {"GLIMMER_INT8_PREFILL", "0"},
            {"GLIMMER_PROFILE", "0"},
            {"GLIMMER_LOW_VRAM", "1"},
            {"GLIMMER_TC16_BM", "32"},
            {"GLIMMER_PF_Q8_Q8TILE", "0"},
            {"GLIMMER_PF_KVQ_Q8TILE", "false"},
            {"GLIMMER_PF_Q8TILE", "off"},
            {"GLIMMER_VISION_GPU", "1"},
            {"GLIMMER_VISION_GPU_RESIDENT", "true"},
            {"GLIMMER_SWA_RING_TIGHT", "1"},
            {"GLIMMER_TC16_Q4K_GM", "true"},
            {"GLIMMER_KVQ_FUSE_S2_GATE", "on"},
            {"GLIMMER_KVQ_TC_SPLIT", "1"},
            {"GLIMMER_BATCH_SYNC_CONSOLIDATE", "1"},
        };
        const GlimmerRuntimeFlags flags =
            GlimmerRuntimeFlags::from_lookup(make_lookup(overrides, 17));
        assert(flags.penalty_prompt == true);
        assert(flags.bf16_prefill == true);
        assert(flags.fuse_q8_epi == false);
        assert(flags.int8_prefill == false);
        assert(flags.profile == false);
        assert(flags.low_vram_override == 1);
        assert(flags.tc16_bm_mode == 32);
        assert(flags.pf_q8_q8tile == false);
        assert(flags.pf_kvq_q8tile == false);
        assert(flags.pf_q8tile == false);
        assert(flags.vision_gpu == true);
        assert(flags.vision_gpu_resident == true);
        assert(flags.vision_gpu_mode() == VisionGpuMode::Resident);
        assert(flags.swa_ring_tight == true);
        assert(flags.tc16_q4k_gm == true);
        assert(flags.kvq_fuse_s2_gate == true);
        assert(flags.kvq_tc_split == true);
        assert(flags.batch_sync_consolidate == true);
    }
    {
        const EnvEntry mixed[] = {
            {"STRATA_PENALTY_PROMPT", "yes"},
            {"GLIMMER_BF16_PREFILL", "bogus"},
            {"GLIMMER_FUSE_Q8_EPI", "off"},
            {"GLIMMER_INT8_PREFILL", "1"},
            {"GLIMMER_PROFILE", "on"},
            {"GLIMMER_LOW_VRAM", "0"},
            {"GLIMMER_TC16_BM", "64"},
            {"GLIMMER_KVQ_TC_SPLIT", "0"},
        };
        const GlimmerRuntimeFlags flags =
            GlimmerRuntimeFlags::from_lookup(make_lookup(mixed, 8));
        assert(flags.penalty_prompt == true);
        assert(flags.bf16_prefill == false);
        assert(flags.fuse_q8_epi == false);
        assert(flags.int8_prefill == true);
        assert(flags.profile == true);
        assert(flags.low_vram_override == 0);
        assert(flags.tc16_bm_mode == 64);
        assert(flags.pf_q8_q8tile == true);
        assert(flags.pf_kvq_q8tile == true);
        assert(flags.pf_q8tile == true);
        assert(flags.vision_gpu == false);
        assert(flags.vision_gpu_resident == false);
        assert(flags.vision_gpu_mode() == VisionGpuMode::Off);
        assert(flags.swa_ring_tight == false);
        assert(flags.tc16_q4k_gm == false);
        assert(flags.kvq_fuse_s2_gate == false);
        assert(flags.kvq_tc_split == false);
        assert(flags.batch_sync_consolidate == false);
    }
    // Verify VisionGpuMode matrix (vision_gpu=false always stays Off even if resident=true).
    {
        GlimmerRuntimeFlags f;
        assert(f.vision_gpu_mode() == VisionGpuMode::Off);
        f.vision_gpu_resident = true;
        assert(f.vision_gpu_mode() == VisionGpuMode::Off);
        f.vision_gpu = true;
        f.vision_gpu_resident = false;
        assert(f.vision_gpu_mode() == VisionGpuMode::Stream2Slot);
        f.vision_gpu_resident = true;
        assert(f.vision_gpu_mode() == VisionGpuMode::Resident);
    }
}

int main() {
    check_descriptors();
    check_swa_resume();
    check_batch_policy();
    check_launch_and_hip_options();
    check_hip_device();
    check_env_flags();
    check_image_placeholders();
    std::puts("glimmer_plan_test passed");
    return 0;
}
