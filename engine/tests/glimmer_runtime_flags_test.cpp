#undef NDEBUG

#include "glimmer_runtime_flags.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

using strata::glimmer::DraftDevicePref;
using strata::glimmer::GlimmerRuntimeFlags;
using strata::glimmer::SpecMode;
using strata::glimmer::VisionFastMode;
using strata::glimmer::normalize_flags;
using strata::glimmer::parse_draft_device_pref;
using strata::glimmer::parse_env_bool;
using strata::glimmer::parse_env_double;
using strata::glimmer::parse_env_int;
using strata::glimmer::parse_env_int_clamped;
using strata::glimmer::parse_env_int_clamped_opt;
using strata::glimmer::parse_env_int_strict;
using strata::glimmer::parse_env_tristate;
using strata::glimmer::parse_spec_mode;
using strata::glimmer::parse_tc16_bm;
using strata::glimmer::parse_tiles70_warps;

// Compile-time checks prove pure-host constexpr friendliness.
static_assert(parse_env_bool("true", false));
static_assert(!parse_env_bool("false", true));
static_assert(parse_env_bool("1", false));
static_assert(!parse_env_bool("0", true));
static_assert(parse_env_bool("ON", false));
static_assert(!parse_env_bool("OFF", true));
static_assert(parse_env_bool("Yes", false));
static_assert(!parse_env_bool("No", true));
static_assert(parse_env_bool(nullptr, true));
static_assert(!parse_env_bool("", false));
static_assert(parse_env_bool("garbage", true));

static_assert(parse_env_tristate(nullptr) == -1);
static_assert(parse_env_tristate("") == -1);
static_assert(parse_env_tristate("auto") == -1);
static_assert(parse_env_tristate("0") == 0);
static_assert(parse_env_tristate("false") == 0);
static_assert(parse_env_tristate("1") == 1);
static_assert(parse_env_tristate("true") == 1);

static_assert(parse_env_int("42", 1, 64, 7) == 42);
static_assert(parse_env_int("true", 1, 64, 7) == 7);
static_assert(parse_env_int("false", 0, 64, 7) == 7);
static_assert(parse_env_int_clamped("true", 1, 64, 32) == 32);
static_assert(parse_env_int_clamped("0", 1, 64, 32) == 1);
static_assert(parse_env_int_clamped("999", 1, 64, 32) == 64);

static_assert(parse_tc16_bm("16") == 16);
static_assert(parse_tc16_bm("32") == 32);
static_assert(parse_tc16_bm("64") == 64);
static_assert(parse_tc16_bm("48") == 0);
static_assert(parse_tc16_bm("true") == 0);

static_assert(parse_tiles70_warps("4") == 4);
static_assert(parse_tiles70_warps("8") == 8);
static_assert(parse_tiles70_warps("16") == 16);
static_assert(parse_tiles70_warps("12") == 8);
static_assert(parse_tiles70_warps("true") == 8);

static_assert(parse_spec_mode("ze") == SpecMode::Ze);
static_assert(parse_spec_mode("ZE") == SpecMode::Ze);
static_assert(parse_spec_mode("default") == SpecMode::Default);
static_assert(parse_draft_device_pref("tail") == DraftDevicePref::Tail);
static_assert(parse_draft_device_pref("TAIL") == DraftDevicePref::Tail);
static_assert(parse_draft_device_pref("0") == DraftDevicePref::Dev0);
static_assert(parse_draft_device_pref("1") == DraftDevicePref::Auto);

struct EnvEntry {
    const char* key;
    const char* val;
};

template <std::size_t N>
auto make_lookup(const EnvEntry (&entries)[N]) {
    return [&entries](const char* key) -> const char* {
        for (std::size_t i = 0; i < N; ++i) {
            if (std::strcmp(entries[i].key, key) == 0) return entries[i].val;
        }
        return nullptr;
    };
}

void test_scalar_parsers() {
    assert(parse_env_bool("true", false));
    assert(parse_env_bool("TRUE", false));
    assert(parse_env_bool("1", false));
    assert(!parse_env_bool("false", true));
    assert(!parse_env_bool("FALSE", true));
    assert(!parse_env_bool("0", true));
    assert(parse_env_bool("maybe", true));
    assert(!parse_env_bool("maybe", false));

    int out = -99;
    assert(!parse_env_int_strict(nullptr, -10, 10, out));
    assert(!parse_env_int_strict("", -10, 10, out));
    assert(!parse_env_int_strict("true", 0, 10, out));
    assert(!parse_env_int_strict("false", 0, 10, out));
    assert(!parse_env_int_strict(" 5", 0, 10, out));
    assert(!parse_env_int_strict("5 ", 0, 10, out));
    assert(!parse_env_int_strict("5x", 0, 10, out));
    assert(!parse_env_int_strict("99999999999999999999", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    assert(!parse_env_int_strict("-99999999999999999999", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    assert(!parse_env_int_strict("11", 0, 10, out));
    assert(!parse_env_int_strict("-1", 0, 10, out));
    assert(parse_env_int_strict("0", 0, 10, out) && out == 0);
    assert(parse_env_int_strict("+7", 0, 10, out) && out == 7);
    assert(parse_env_int_strict("-2147483648", std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max(), out) &&
           out == std::numeric_limits<int>::min());
    assert(parse_env_int_strict("2147483647", std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max(), out) &&
           out == std::numeric_limits<int>::max());
    assert(!parse_env_int_strict("2147483648", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    assert(!parse_env_int_strict("-2147483649", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));

    int clamped = 123;
    assert(!parse_env_int_clamped_opt("true", 1, 64, clamped) && clamped == 123);
    assert(!parse_env_int_clamped_opt("", 1, 64, clamped) && clamped == 123);
    assert(parse_env_int_clamped_opt("-5", 1, 64, clamped) && clamped == 1);
    assert(parse_env_int_clamped_opt("128", 1, 64, clamped) && clamped == 64);
    assert(parse_env_int_clamped_opt("24", 1, 64, clamped) && clamped == 24);
    assert(!parse_env_int_clamped_opt("10", 64, 1, clamped));

    assert(std::fabs(parse_env_double("16.5", 4.0, 0.0) - 16.5) < 1e-9);
    assert(parse_env_double("3.99", 4.0, 0.0) == 0.0);
    assert(parse_env_double("true", 4.0, 0.0) == 0.0);
    assert(parse_env_double("nan", 4.0, 0.0) == 0.0);
    assert(parse_env_double("inf", 4.0, 0.0) == 0.0);
    assert(parse_env_double("0x10", 4.0, 0.0) == 0.0);
    assert(parse_env_double(" 12.0", 4.0, 0.0) == 0.0);
    assert(parse_env_double("12.0gb", 4.0, 0.0) == 0.0);
    assert(parse_env_double(nullptr, 4.0, 0.0) == 0.0);
}

void test_defaults() {
    auto empty = [](const char*) -> const char* { return nullptr; };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(empty);

    // v0.2.38 defaults
    assert(f.kv_split);
    assert(!f.fast_exp2);
    assert(!f.no_tc16);
    assert(!f.profile_ops);
    assert(!f.profile);
    assert(f.kv_splits_t1 == 64 && !f.has_kv_splits_t1);
    assert(f.kv_splits_t16 == 32 && !f.has_kv_splits_t16);
    assert(f.spec_mode == SpecMode::Default && !f.ze_spec());
    assert(f.tc16_bm_mode == 0);
    assert(f.kv_resident_override == -1);
    assert(f.vram_gib_cap == 0.0);
    assert(f.kv_flash_fp32_override == -1);
    assert(f.sm61_dp4a_override == -1);
    assert(f.prefill_chunk == 0);
    assert(f.suffix);
    assert(!f.bf16_prefill);
    assert(!f.prefill_mxfp8 && f.prefill_mxfp8_override == -1);
    assert(f.tap_pinned_override == -1);
    assert(!f.disable_iq_repack);
    assert(!f.disable_sm86_tiled);
    assert(!f.disable_sm86_iq_tiled);
    assert(f.repack_reserve_mib == -1);
    assert(!f.iq_repack_inplace_all);
    assert(f.fuse_q8_epi);
    assert(f.pf_q8tile);
    assert(f.nc_deq_mib == -1);
    assert(f.draft_device == DraftDevicePref::Auto);
    assert(!f.muse_vision_cpu);
    assert(f.ncxv_threads == 0 && !f.ncxv_threads_invalid);

    // Opt-in perf flags default OFF
    assert(!f.q4k_group_repack && f.q4k_group_repack_override == -1);
    assert(!f.kvq_tc_split && f.kvq_tc_split_override == -1);
    assert(!f.sm86_int8_prefill);
    assert(!f.batch_sync_consolidate);
    assert(!f.vision_gpu_fast);
    assert(!f.vision_gpu_resident);
    assert(f.vision_fast_mode() == VisionFastMode::Off);

    // Volta sm_70 defaults
    assert(f.pack_q4k);
    assert(f.tiles70);
    assert(f.v70_blocks == GlimmerRuntimeFlags::kDefaultV70Blocks);
    assert(f.tiles70_warps == 8);
}

void test_all_env_vars_parsed() {
    const EnvEntry entries[] = {
        {"GLIMMER_KV_SPLIT", "false"},
        {"GLIMMER_FAST_EXP2", "true"},
        {"GLIMMER_NO_TC16", "1"},
        {"GLIMMER_PROFILE_OPS", "on"},
        {"GLIMMER_PROFILE", "yes"},
        {"GLIMMER_KV_SPLITS_T1", "16"},
        {"GLIMMER_KV_SPLITS_T16", "99"},
        {"GLIMMER_SPEC_MODE", "ze"},
        {"GLIMMER_TC16_BM", "32"},
        {"GLIMMER_KV_RESIDENT", "20"},
        {"GLIMMER_VRAM_GIB", "15.5"},
        {"GLIMMER_KV_FLASH_FP32", "true"},
        {"GLIMMER_SM61_DP4A", "false"},
        {"GLIMMER_PREFILL_CHUNK", "2048"},
        {"GLIMMER_SUFFIX", "0"},
        {"GLIMMER_BF16_PREFILL", "1"},
        {"GLIMMER_PREFILL_MXFP8", "true"},
        {"GLIMMER_TAP_PINNED", "1"},
        {"GLIMMER_DISABLE_IQ_REPACK", "true"},
        {"GLIMMER_DISABLE_SM86_TILED", "1"},
        {"GLIMMER_FUSE_Q8_EPI", "false"},
        {"GLIMMER_PF_Q8TILE", "off"},
        {"GLIMMER_NC_DEQ_MIB", "48"},
        {"GLIMMER_DRAFT_DEVICE", "tail"},
        {"MUSE_VISION_CPU", "true"},
        {"NCXV_THREADS", "6"},
        {"GLIMMER_Q4K_GROUP_REPACK", "1"},
        {"GLIMMER_KVQ_TC_SPLIT", "true"},
        {"GLIMMER_SM86_INT8_PREFILL", "1"},
        {"GLIMMER_BATCH_SYNC_CONSOLIDATE", "ON"},
        {"GLIMMER_VISION_GPU_FAST", "true"},
        {"GLIMMER_VISION_GPU_RESIDENT", "1"},
        {"GLIMMER_PACK_Q4K", "false"},
        {"GLIMMER_TILES70", "0"},
        {"GLIMMER_V70_BLOCKS", "160"},
        {"GLIMMER_TILES70_WARPS", "16"},
    };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(make_lookup(entries));

    assert(!f.kv_split);
    assert(f.fast_exp2);
    assert(f.no_tc16);
    assert(f.profile_ops);
    assert(f.profile);
    assert(f.kv_splits_t1 == 16 && f.has_kv_splits_t1);
    assert(f.kv_splits_t16 == 64 && f.has_kv_splits_t16);
    assert(f.spec_mode == SpecMode::Ze && f.ze_spec());
    assert(f.tc16_bm_mode == 32);
    assert(f.kv_resident_override == 13);
    assert(std::fabs(f.vram_gib_cap - 15.5) < 1e-9);
    assert(f.kv_flash_fp32_override == 1);
    assert(f.sm61_dp4a_override == 0);
    assert(f.prefill_chunk == 2048);
    assert(!f.suffix);
    assert(f.bf16_prefill);
    assert(f.prefill_mxfp8 && f.prefill_mxfp8_override == 1);
    assert(f.tap_pinned_override == 1);
    assert(f.disable_iq_repack);
    assert(f.disable_sm86_tiled);
    assert(!f.fuse_q8_epi);
    assert(!f.pf_q8tile);
    assert(f.nc_deq_mib == 48);
    assert(f.draft_device == DraftDevicePref::Tail);
    assert(f.muse_vision_cpu);
    assert(f.ncxv_threads == 6 && !f.ncxv_threads_invalid);

    assert(f.q4k_group_repack && f.q4k_group_repack_override == 1);
    assert(f.kvq_tc_split && f.kvq_tc_split_override == 1);
    assert(f.sm86_int8_prefill);
    assert(f.batch_sync_consolidate);
    assert(f.vision_gpu_fast);
    assert(f.vision_gpu_resident);
    assert(f.vision_fast_mode() == VisionFastMode::Resident);

    assert(!f.pack_q4k);
    assert(!f.tiles70);
    assert(f.v70_blocks == 160);
    assert(f.tiles70_warps == 16);
}

void test_bad_bool_words_and_vision_modes() {
    // Regression guard: "true" passed to integer env vars must never turn into 0 via atoi.
    const EnvEntry entries[] = {
        {"GLIMMER_KV_SPLITS_T1", "true"},
        {"GLIMMER_KV_SPLITS_T16", "false"},
        {"GLIMMER_KV_RESIDENT", "true"},
        {"GLIMMER_PREFILL_CHUNK", "true"},
        {"GLIMMER_NC_DEQ_MIB", "true"},
        {"GLIMMER_V70_BLOCKS", "true"},
        {"GLIMMER_TILES70_WARPS", "true"},
        {"NCXV_THREADS", "0"},
        {"GLIMMER_VISION_GPU_FAST", "false"},
        {"GLIMMER_VISION_GPU_RESIDENT", "true"},
        {"GLIMMER_DRAFT_DEVICE", "0"},
    };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(make_lookup(entries));
    assert(f.kv_splits_t1 == 64 && !f.has_kv_splits_t1);
    assert(f.kv_splits_t16 == 32 && !f.has_kv_splits_t16);
    assert(f.kv_resident_override == -1);
    assert(f.prefill_chunk == 0);
    assert(f.nc_deq_mib == -1);
    assert(f.v70_blocks == GlimmerRuntimeFlags::kDefaultV70Blocks);
    assert(f.tiles70_warps == 8);
    assert(f.ncxv_threads == 0 && f.ncxv_threads_invalid);
    assert(f.vision_fast_mode() == VisionFastMode::Off);
    assert(f.draft_device == DraftDevicePref::Dev0);

    // Stream2Slot mode when fast=1 and resident=0.
    const EnvEntry stream_entries[] = {
        {"GLIMMER_VISION_GPU_FAST", "1"},
        {"GLIMMER_VISION_GPU_RESIDENT", "0"},
    };
    const GlimmerRuntimeFlags fs = GlimmerRuntimeFlags::from_env(make_lookup(stream_entries));
    assert(fs.vision_fast_mode() == VisionFastMode::Stream2Slot);
}

void test_normalize_clamping() {
    GlimmerRuntimeFlags f;
    f.kv_splits_t1 = 0;
    f.kv_splits_t16 = 999;
    f.tc16_bm_mode = 24;
    f.kv_resident_override = 42;
    f.vram_gib_cap = 2.0;
    f.kv_flash_fp32_override = 9;
    f.sm61_dp4a_override = -5;
    f.prefill_chunk = 16;
    f.tap_pinned_override = 2;
    f.nc_deq_mib = 999999;
    f.ncxv_threads = -3;
    f.v70_blocks = 0;
    f.tiles70_warps = 3;

    normalize_flags(f);
    assert(f.kv_splits_t1 == 1);
    assert(f.kv_splits_t16 == 64);
    assert(f.tc16_bm_mode == 0);
    assert(f.kv_resident_override == 13);
    assert(f.vram_gib_cap == 0.0);
    assert(f.kv_flash_fp32_override == -1);
    assert(f.sm61_dp4a_override == -1);
    assert(f.prefill_chunk == 64);
    assert(f.tap_pinned_override == -1);
    assert(f.nc_deq_mib == 16384);
    assert(f.ncxv_threads == 0);
    assert(f.v70_blocks == 1);
    assert(f.tiles70_warps == 8);

    f.kv_splits_t1 = 100;
    f.kv_splits_t16 = -7;
    f.prefill_chunk = 65536;
    f.kv_resident_override = -9;
    f.nc_deq_mib = -9;
    f.v70_blocks = 99999;
    f.vram_gib_cap = std::numeric_limits<double>::quiet_NaN();
    f.normalize();
    assert(f.kv_splits_t1 == 64);
    assert(f.kv_splits_t16 == 1);
    assert(f.prefill_chunk == 8192);
    assert(f.kv_resident_override == -1);
    assert(f.nc_deq_mib == -1);
    assert(f.v70_blocks == 4096);
    assert(f.vram_gib_cap == 0.0);
}

void test_legacy_presence_flags() {
    const EnvEntry env_zero[] = {
        {"GLIMMER_PROFILE", "0"},
        {"GLIMMER_BF16_PREFILL", "0"},
    };
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    assert(f0.profile);
    assert(f0.bf16_prefill);

    const EnvEntry env_empty[] = {
        {"GLIMMER_PROFILE", ""},
        {"GLIMMER_BF16_PREFILL", ""},
    };
    const GlimmerRuntimeFlags fe = GlimmerRuntimeFlags::from_env(make_lookup(env_empty));
    assert(fe.profile);
    assert(fe.bf16_prefill);
}

void test_prefill_mxfp8_tristate() {
    const EnvEntry env_zero[] = {{"GLIMMER_PREFILL_MXFP8", "0"}};
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    assert(f0.prefill_mxfp8_override == 0 && !f0.prefill_mxfp8);

    const EnvEntry env_false[] = {{"GLIMMER_PREFILL_MXFP8", "false"}};
    const GlimmerRuntimeFlags ff = GlimmerRuntimeFlags::from_env(make_lookup(env_false));
    assert(ff.prefill_mxfp8_override == 0 && !ff.prefill_mxfp8);

    const EnvEntry env_empty[] = {{"GLIMMER_PREFILL_MXFP8", ""}};
    const GlimmerRuntimeFlags fe = GlimmerRuntimeFlags::from_env(make_lookup(env_empty));
    assert(fe.prefill_mxfp8_override == -1 && !fe.prefill_mxfp8);

    const EnvEntry env_bad[] = {{"GLIMMER_PREFILL_MXFP8", "maybe"}};
    const GlimmerRuntimeFlags fb = GlimmerRuntimeFlags::from_env(make_lookup(env_bad));
    assert(fb.prefill_mxfp8_override == -1 && !fb.prefill_mxfp8);
}

void test_sm86_tristate_and_int8_prefill() {
    const EnvEntry env_zero[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "0"},
        {"GLIMMER_KVQ_TC_SPLIT", "false"},
        {"GLIMMER_SM86_INT8_PREFILL", "0"},
    };
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    assert(f0.q4k_group_repack_override == 0 && !f0.q4k_group_repack);
    assert(f0.kvq_tc_split_override == 0 && !f0.kvq_tc_split);
    assert(!f0.sm86_int8_prefill);

    const EnvEntry env_one[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "true"},
        {"GLIMMER_KVQ_TC_SPLIT", "1"},
        {"GLIMMER_SM86_INT8_PREFILL", "true"},
    };
    const GlimmerRuntimeFlags f1 = GlimmerRuntimeFlags::from_env(make_lookup(env_one));
    assert(f1.q4k_group_repack_override == 1 && f1.q4k_group_repack);
    assert(f1.kvq_tc_split_override == 1 && f1.kvq_tc_split);
    assert(f1.sm86_int8_prefill);

    const EnvEntry env_bad[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "maybe"},
        {"GLIMMER_KVQ_TC_SPLIT", ""},
        {"GLIMMER_SM86_INT8_PREFILL", "maybe"},
    };
    const GlimmerRuntimeFlags fb = GlimmerRuntimeFlags::from_env(make_lookup(env_bad));
    assert(fb.q4k_group_repack_override == -1 && !fb.q4k_group_repack);
    assert(fb.kvq_tc_split_override == -1 && !fb.kvq_tc_split);
    assert(!fb.sm86_int8_prefill);
}

void test_sm86_iq_tiled_and_repack_flags() {
    const EnvEntry env_on[] = {
        {"GLIMMER_DISABLE_SM86_IQ_TILED", "1"},
        {"GLIMMER_IQ_REPACK_INPLACE_ALL", "true"},
        {"GLIMMER_REPACK_RESERVE_MIB", "512"},
    };
    const GlimmerRuntimeFlags f1 = GlimmerRuntimeFlags::from_env(make_lookup(env_on));
    assert(f1.disable_sm86_iq_tiled);
    assert(f1.iq_repack_inplace_all);
    assert(f1.repack_reserve_mib == 512);

    const EnvEntry env_off[] = {
        {"GLIMMER_DISABLE_SM86_IQ_TILED", "0"},
        {"GLIMMER_IQ_REPACK_INPLACE_ALL", "false"},
        {"GLIMMER_REPACK_RESERVE_MIB", "64"},
    };
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_off));
    assert(!f0.disable_sm86_iq_tiled);
    assert(!f0.iq_repack_inplace_all);
    assert(f0.repack_reserve_mib == GlimmerRuntimeFlags::kMinRepackReserveMib);

    const EnvEntry env_hi[] = {
        {"GLIMMER_DISABLE_SM86_IQ_TILED", "maybe"},
        {"GLIMMER_REPACK_RESERVE_MIB", "16384"},
    };
    const GlimmerRuntimeFlags fh = GlimmerRuntimeFlags::from_env(make_lookup(env_hi));
    assert(!fh.disable_sm86_iq_tiled);
    assert(fh.repack_reserve_mib == GlimmerRuntimeFlags::kMaxRepackReserveMib);

    const EnvEntry env_bad[] = {{"GLIMMER_REPACK_RESERVE_MIB", "bad"}};
    const GlimmerRuntimeFlags fb = GlimmerRuntimeFlags::from_env(make_lookup(env_bad));
    assert(fb.repack_reserve_mib == -1);

    GlimmerRuntimeFlags fn;
    fn.repack_reserve_mib = -5;
    fn.normalize();
    assert(fn.repack_reserve_mib == -1);
    fn.repack_reserve_mib = 0;
    fn.normalize();
    assert(fn.repack_reserve_mib == GlimmerRuntimeFlags::kMinRepackReserveMib);
    fn.repack_reserve_mib = 99999;
    fn.normalize();
    assert(fn.repack_reserve_mib == GlimmerRuntimeFlags::kMaxRepackReserveMib);
}

void test_from_process_env_smoke() {
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_process_env();
    assert(f.kv_splits_t1 >= 1 && f.kv_splits_t1 <= GlimmerRuntimeFlags::kMaxKvSplits);
    assert(f.kv_splits_t16 >= 1 && f.kv_splits_t16 <= GlimmerRuntimeFlags::kMaxKvSplits);
    assert(f.v70_blocks >= 1 && f.v70_blocks <= GlimmerRuntimeFlags::kMaxV70Blocks);
    assert(f.tiles70_warps == 4 || f.tiles70_warps == 8 || f.tiles70_warps == 16);
}

} // namespace

int main() {
    test_scalar_parsers();
    test_defaults();
    test_all_env_vars_parsed();
    test_bad_bool_words_and_vision_modes();
    test_normalize_clamping();
    test_legacy_presence_flags();
    test_prefill_mxfp8_tristate();
    test_sm86_tristate_and_int8_prefill();
    test_sm86_iq_tiled_and_repack_flags();
    test_from_process_env_smoke();
    std::puts("glimmer_runtime_flags_test passed");
    return 0;
}
