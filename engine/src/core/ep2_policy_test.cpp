#include "strata/core/split_kv_ops.hpp"
#include "strata/core/tp_transport.hpp"
#include "strata/core/ep2_policy.hpp"
#include "split_plane.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

using namespace strata::core;

namespace {

ModelGeometry make_q4_lite() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    return g;
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "ep2_policy_test FAIL: %s\n", msg);
        std::exit(1);
    }
}

}  // namespace

int main() {
    {
        auto set_ep2 = [](const char* value) {
#ifdef _WIN32
            check(_putenv_s("STRATA_EP2", value) == 0, "set test environment");
#else
            check((*value ? setenv("STRATA_EP2", value, 1) : unsetenv("STRATA_EP2")) == 0, "set test environment");
#endif
        };
        set_ep2("");
        check(!ep2_requested(), "tensor parallelism defaults off");
        ep2_cli_requested = true;
        check(ep2_requested(), "CLI alone enables tensor parallelism");
        set_ep2("0");
        check(ep2_requested(), "CLI overrides STRATA_EP2=0");
        ep2_cli_requested = false;
        check(!ep2_requested(), "STRATA_EP2=0 alone stays off");
        set_ep2("1");
        check(ep2_requested(), "legacy STRATA_EP2=1 enables tensor parallelism");
        set_ep2("");
    }
    {
        const uint8_t blob[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        for (int rank = 0; rank < 2; ++rank) {
            uint8_t shard[8] = {};
            ep2_slice_expert(shard, blob, 4, 4, 2, rank);
            for (int i = 0; i < 8; ++i)
                check(shard[i] == 4 * (i / 2) + rank * 2 + i % 2, "expert row and block offsets");
        }
        check(ep2_width_fits(10528, 10528, 10528) && !ep2_width_fits(10528, 10527, 12000) &&
              !ep2_width_fits(10528, 12000, 10527), "both ranks must fit every shard");
    }
    {
        auto g = make_q4_lite();
        const auto p = tp_partition(g, 2);
        check(p.valid && p.local.n_head == 8 && p.local.n_head_kv == 1 && p.routed_aligned(256), "q4 shards");
        check(!tp_partition(g, 4).valid && !tp_partition(g, 0).valid, "invalid shard count");
        g.n_head = 24;
        g.n_head_kv = 4;
        g.n_layers = 48;
        g.n_expert = 512;
        const auto q = tp_partition(g, 4);
        check(q.valid && q.local.n_head == 6 && q.local.n_ff_shexp == 128 && !q.routed_aligned(256), "four shards");
        check(index_owner(7, 4) == 3 && index_owner(0, 0) == -1, "index ownership");
        check(tp_gdn_ranges(12, 36, 4, 2, false).value(2).begin == 30, "tiled ranges");
        check(tp_gdn_ranges(12, 36, 4, 2, true).value(0).count == 9, "grouped ranges");
        QsaState st{};
        check(split_kv_format_supported(st) && split_kv_planes(st).k == KvPlane::F16, "fp16");
        st.kv_int8 = true;
        check(split_kv_planes(st, true).k == KvPlane::F8 && split_kv_planes(st, false).v == KvPlane::I8, "byte planes");
        st.kv_int8 = false;
        st.kv_q4 = st.kv_rot = true;
        check(split_kv_planes(st).k == KvPlane::Q4 && split_kv_planes(st).rotate_k, "q4");
        st.kv_hybrid = true;
        check(!split_kv_planes(st).rotate_k && split_kv_planes(st).rotate_v, "hybrid rotation");
    }
    check(!verify_window_can_shrink(true, 6, 1), "solo tensor serve must propagate the original error");
    check(!verify_window_can_shrink(true, 6, 2), "tensor CLI must not replay after a failure");
    check(verify_window_can_shrink(false, 2, 1) && !verify_window_can_shrink(false, 1, 1), "serve can shrink to one row");
    check(verify_window_can_shrink(false, 3, 2) && !verify_window_can_shrink(false, 2, 2), "CLI can shrink to two rows");
    check(df2_batch_retry_cap(true, 8, 4, 32) == 0, "a two-rank failure must never replay a partially advanced window");
    check(df2_batch_retry_cap(false, 8, 4, 32) == 7, "a regular verifier retries with fewer rows");
    check(df2_batch_retry_cap(false, 8, 4, 7) == 0, "a retry must strictly reduce the cap");
    check(df2_batch_retry_cap(false, 4, 4, 7) == 0, "one row per slot cannot shrink further");
    {
        constexpr int cap = 8, blocks = 16;
        uint32_t flags[2 * cap * blocks]{};
        flags[blocks + 1] = 1;
        flags[(cap + 3) * blocks + blocks - 1] = 1;
        flags[(cap + 6) * blocks] = 1;
        check(ep2_nonfinite_mask(flags, cap, cap, blocks) == 0x4a, "both vocabulary shards flag independent rows");
        check(ep2_nonfinite_mask(flags, 4, cap, blocks) == 0xa, "narrow replay skips stale rows");
        flags[blocks + 1] = 0;
        check(ep2_nonfinite_mask(flags, 4, cap, blocks) == 8, "only the second shard failed");
        check(ep2_nonfinite_mask(flags, 1, cap, blocks) == 0, "clean solo replay after a failed batch");
    }
    // Scale, Q4, INT8 and FP16 stripes. Cross a scratch boundary, clip both
    // endpoints and verify the two owners independently of the inverse gather.
    for (size_t stripe : {32u, 576u, 1024u, 2048u}) {
        const size_t bytes = 2 * ((1048576 / stripe + 5) * stripe);
        std::vector<uint8_t> data(bytes), ranks(bytes, 0), result(bytes, 0);
        for (size_t i = 0; i < bytes; ++i) data[i] = uint8_t(i % 251 + 1);
        const size_t first = stripe + 3, last = bytes - stripe - 8;
        const uint8_t* source = data.data() + first;
        check(conversation_detail::split_plane(source, first, last - first, stripe * 2, 2,
            [&](size_t r, size_t at, uint8_t* p, size_t n) {
                std::memcpy(ranks.data() + r * (bytes / 2) + at, p, n);
                return true;
            }), "restore split planes");
        check(conversation_detail::split_plane(result.data(), 0, bytes, stripe * 2, 2,
            [&](size_t r, size_t at, uint8_t* p, size_t n) {
                std::memcpy(p, ranks.data() + r * (bytes / 2) + at, n);
                return true;
            }), "save split planes");
        bool ok = true;
        for (size_t i = 0; i < bytes; ++i) {
            const auto value = i >= first && i < last ? data[i] : 0;
            const size_t pos = ((i / stripe) % 2) * (bytes / 2) + i / (2 * stripe) * stripe + i % stripe;
            ok &= result[i] == value && ranks[pos] == value;
        }
        check(ok, "split planes preserve byte order and untouched ranges");
    }
    check(!ep2_env_on(nullptr), "null env off");
    check(!ep2_env_on(""), "empty env off");
    check(!ep2_env_on("0"), "0 env off");
    check(ep2_env_on("1"), "1 env on");

    Ep2PolicyInput ok_in{};
    ok_in.enabled = true;
    ok_in.device_count = 2;
    ok_in.g = make_q4_lite();
    ok_in.native_pack = true;
    ok_in.has_native_head = true;
    check(ep2_check(ok_in).ok, "valid q4_lite 2-GPU config accepted");

    {
        Ep2PolicyInput bad = ok_in;
        bad.enabled = false;
        check(!ep2_check(bad).ok, "disabled refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.device_count = 1;
        check(!ep2_check(bad).ok, "1 GPU refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.multi_gpu = true;
        check(!ep2_check(bad).ok, "layer-split refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.has_peer_device = true;
        check(!ep2_check(bad).ok, "peer-device refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.batch = 2;
        bad.has_mtp = false;
        check(ep2_check(bad).ok, "two target-only slots");
        bad.batch = 8;
        check(ep2_check(bad).ok, "eight target-only slots");
        bad.batch = 9;
        check(!ep2_check(bad).ok, "nine target-only slots refused");
        bad.has_mtp = true;
        bad.batch = 8;
        check(ep2_check(bad).ok, "eight MTP slots");
        bad.batch = 9;
        check(!ep2_check(bad).ok, "more than eight slots refused");
        const int rows[] = {5,5,6,6,7,7,0,0};
        int64_t pos[] = {3,4,21,22,15,16,1,2};
        check(ep2_slot_layout(rows, pos, 8, 8, 23) == Ep2LayoutKey{0x66778811ull, false}, "rotated slot key");
        check(ep2_slot_layout(rows, pos, 8, 8, 23, 23) == Ep2LayoutKey{0x66778811ull, true},
              "every row fits at the selection boundary");
        check(ep2_slot_layout(rows, pos, 8, 8, 23, 22) == Ep2LayoutKey{0x66778811ull, false},
              "one long row requires scoring on the same rotated layout");
        check(!ep2_slot_layout(rows, pos, 8, 8, 22), "context limit on every slot");
        check(!ep2_slot_layout(rows, pos, 8, 4, 23), "out-of-range slot");
        pos[1] = 5;
        check(!ep2_slot_layout(rows, pos, 8, 8, 23), "nonconsecutive slot positions");
        const int interleaved[] = {1, 2, 1};
        check(!ep2_slot_layout(interleaved, pos, 3, 4, 23), "interleaved slots refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.g = ModelGeometry{};
        check(!ep2_check(bad).ok, "non-q4_lite geometry refused");
    }
    {
        Ep2PolicyInput ok_mtp = ok_in;
        ok_mtp.has_mtp = true;
        ok_mtp.primary_device = 0;
        ok_mtp.mtp_device = 0;
        check(ep2_check(ok_mtp).ok, "MTP on rank 0 accepted");
    }
    {
        Ep2PolicyInput df2 = ok_in;
        df2.has_dflash2 = true;
        check(!ep2_check(df2).ok, "DFlash2 with output taps refused");
        df2.draft_tap_block = true;
        check(ep2_check(df2).ok, "Qwen4 DFlash2 with block-input taps accepted");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.has_mtp = true;
        bad.has_dflash2 = true;
        bad.draft_tap_block = true;
        check(!ep2_check(bad).ok, "MTP + DFlash2 refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.has_mtp = true;
        bad.has_spec_prob = true;
        check(!ep2_check(bad).ok, "MTP + STRATA_SPEC_PROB refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.has_mtp = true;
        bad.primary_device = 0;
        bad.mtp_device = 1;
        check(ep2_check(bad).ok, "rank 1 MTP allowed");
        bad.mtp_device = 2;
        check(!ep2_check(bad).ok, "MTP on wrong device refused");
    }
    {
        int32_t cb[10] = {99, 99, 99, 99, 99, 99, 99, 99, 99, 99};
        ep2_fill_commit_buf(42, 2, 8, cb);
        check(cb[0] == 2 && cb[1] == 1, "commit header n_keep=2");
        check(cb[2] == 42 && cb[3] == 43, "commit kept positions");
        for (int t = 2; t < 8; ++t) check(cb[2 + t] == -1, "commit rejected slots padded with -1");
        ep2_fill_commit_buf(100, 1, 4, cb);
        check(cb[0] == 1 && cb[1] == 0 && cb[2] == 100 && cb[3] == -1 && cb[4] == -1 && cb[5] == -1,
              "partial acceptance n_keep=1 pads remaining slots with -1");
    }

    const ModelGeometry half = ep2_half_geometry(ok_in.g);
    check(half.n_head == 8 && half.n_head_kv == 1, "QSA half heads");
    check(half.ssm_k_heads == 8 && half.ssm_v_heads == 16, "GDN half heads");
    check(half.ssm_conv_channels == 4096 && half.ssm_value_dim == 2048, "GDN half dims");
    check(half.n_ff_shexp == 256, "shared expert half width");

    for (bool grouped : {false, true}) {
        const Ep2GdnSlices s0 = ep2_gdn_slices(0, grouped);
        const Ep2GdnSlices s1 = ep2_gdn_slices(1, grouped);
        check(s0.q.count == 8 && s1.q.count == 8, "Q head count");
        check(s0.k.count == 8 && s1.k.count == 8, "K head count");
        std::set<int64_t> v_seen;
        auto add_v = [&](const Ep2GdnSlices& s, int rank) {
            int64_t total = 0;
            for (int r = 0; r < s.n_v_ranges; ++r) {
                check((s.v[r].count * 128) % 256 == 0, "V cols multiple of 256");
                for (int64_t h = s.v[r].begin; h < s.v[r].begin + s.v[r].count; ++h) {
                    const int64_t qh = grouped ? (h / 2) : (h % 16);
                    check(qh >= s.q.begin && qh < s.q.begin + s.q.count, "V head pairs with local Q/K head");
                    const int64_t h_local = total;
                    const int64_t qh_local = grouped ? (h_local / 2) : (h_local % 8);
                    check(qh_local == (qh - s.q.begin), "local pairing preserved");
                    (void) rank;
                    check(v_seen.insert(h).second, "disjoint V heads");
                    ++total;
                }
            }
            check(total == 16, "16 V heads per rank");
        };
        add_v(s0, 0);
        add_v(s1, 1);
        check(v_seen.size() == 32, "all 32 V heads covered");
    }

    std::vector<std::pair<int32_t, int32_t>> ranked;
    for (int32_t l = 0; l < 40; ++l)
        for (int32_t e = 0; e < 256; ++e)
            ranked.emplace_back(l, e);
    std::vector<std::pair<int32_t, int32_t>> p0, p1;
    ep2_partition_experts(ranked, 40, 256, 3400, 4800, p0, p1);
    check(p0.size() == 3400 && p1.size() == 4800, "fills exact capacities");
    std::set<std::pair<int32_t, int32_t>> u;
    for (const auto& pr : p0) check(u.insert(pr).second, "p0 unique");
    for (const auto& pr : p1) check(u.insert(pr).second, "p0 and p1 disjoint");
    check(u.size() == 8200, "union size 8200");

    int l0_on_0 = 0, l0_on_1 = 0;
    for (const auto& pr : p0) if (pr.first == 0 && pr.second < 100) ++l0_on_0;
    for (const auto& pr : p1) if (pr.first == 0 && pr.second < 100) ++l0_on_1;
    check(l0_on_0 == 50 && l0_on_1 == 50, "top-100 hot experts on layer 0 balanced 50/50");

    // Verify complete q4_lite (trunk40.gguf) EP2 weight manifest and self-check formatting.
    {
        const auto specs = ep2_required_weights(ok_in.g, true);
        std::set<std::string> names;
        for (const auto& sp : specs) {
            check(names.insert(sp.name).second, "unique required weight name");
        }
        // Expected total: 40*(8 HC + 5 MoE) + 30*9 GDN + 10*10 QSA + 6 PLE + 3 output_hc = 899 tensors.
        check(names.size() == 899, "q4_lite required weight count == 899");
        // Verify QSA indexer names match trunk40.gguf (q_proj/k_proj, NOT attn_q_b/attn_k).
        for (int l = 0; l < 40; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (is_qsa_layer(ok_in.g, l)) {
                check(names.count(p + "indexer.q_proj.weight") == 1, "QSA has indexer.q_proj.weight");
                check(names.count(p + "indexer.k_proj.weight") == 1, "QSA has indexer.k_proj.weight");
                check(names.count(p + "indexer.q_norm.weight") == 1, "QSA has indexer.q_norm.weight");
                check(names.count(p + "indexer.k_norm.weight") == 1, "QSA has indexer.k_norm.weight");
                check(names.count(p + "indexer.attn_q_b.weight") == 0, "no MLA indexer.attn_q_b.weight");
                check(names.count(p + "indexer.attn_k.weight") == 0, "no MLA indexer.attn_k.weight");
                check(names.count(p + "attn_q.weight") == 1, "QSA has attn_q.weight");
                check(names.count(p + "attn_k.weight") == 1, "QSA has attn_k.weight");
                check(names.count(p + "attn_v.weight") == 1, "QSA has attn_v.weight");
                check(names.count(p + "attn_output.weight") == 1, "QSA has attn_output.weight");
            } else {
                check(names.count(p + "attn_qkv.weight") == 1, "GDN has attn_qkv.weight");
                check(names.count(p + "attn_gate.weight") == 1, "GDN has attn_gate.weight");
                check(names.count(p + "ssm_out.weight") == 1, "GDN has ssm_out.weight");
                check(names.count(p + "ssm_a") == 1, "GDN has ssm_a");
                check(names.count(p + "ssm_dt.bias") == 1, "GDN has ssm_dt.bias");
            }
        }
        check(names.count("blk.1.ple_key.weight") == 1, "PLE key present");
        check(names.count("output_hc_norm.weight") == 1, "output_hc_norm present");
        check(ep2_required_weights(ok_in.g, false).size() == 893, "without PLE == 893");

        const std::string msg = ep2_format_missing_weights({"blk.3.indexer.k_proj.weight (missing)",
                                                            "blk.3.indexer.q_proj.weight (missing)"});
        check(msg.find("2 issues") != std::string::npos, "plural count in self-check message");
        check(msg.find("blk.3.indexer.k_proj.weight (missing)") != std::string::npos, "first missing listed");
        check(msg.find("blk.3.indexer.q_proj.weight (missing)") != std::string::npos, "second missing listed");
    }

    // Verify STRATA_EP2_CHECK env parsing.
    check(ep2_check_mode_of(nullptr) == 0, "null check mode == 0");
    check(ep2_check_mode_of("") == 0, "empty check mode == 0");
    check(ep2_check_mode_of("0") == 0, "0 check mode == 0");
    check(ep2_check_mode_of("-1") == 0, "negative check mode == 0");
    check(ep2_check_mode_of("1") == 1, "1 check mode == 1");
    check(ep2_check_mode_of("2") == 2, "2 check mode == 2");

    // Verify QSA sync counts (short, 4.4K long prompt, 32K max context) and single-int idx_block_pos.
    {
        const Ep2QsaSyncCounts s_short = ep2_qsa_sync_counts(128, 16, 64, 2048, 512);
        check(s_short.used_pages == 9, "short prompt pages");
        check(s_short.used_blocks == 4, "short prompt blocks");
        check(s_short.idx_block_pos_bytes == sizeof(int32_t), "idx_block_pos is 1 int32");

        const Ep2QsaSyncCounts s_4k = ep2_qsa_sync_counts(4400, 16, 64, 2048, 512);
        check(s_4k.used_pages == 276, "4.4K prompt pages");
        check(s_4k.used_blocks == 70, "4.4K prompt blocks");
        check(s_4k.idx_block_pos_bytes == sizeof(int32_t), "4.4K idx_block_pos still 1 int32");

        const Ep2QsaSyncCounts s_32k = ep2_qsa_sync_counts(32768, 16, 64, 2048, 512);
        check(s_32k.used_pages == 2048, "32K pages clamped to cap");
        check(s_32k.used_blocks == 512, "32K blocks clamped to cap");
        check(s_32k.idx_block_pos_bytes == sizeof(int32_t), "32K idx_block_pos still 1 int32");
    }

    // Verify 2D strided GDN recurrent state split/merge round-trip for layout [S, h_v, S].
    for (bool grouped : {false, true}) {
        const int64_t S = 128, HV = 32, HVH = 16;
        const size_t full_pitch = ep2_gdn_state_row_stride_bytes(HV, S);
        const size_t half_pitch = ep2_gdn_state_row_stride_bytes(HVH, S);
        check(full_pitch == (size_t) HV * (size_t) S * sizeof(float), "full GDN row pitch");
        check(half_pitch == (size_t) HVH * (size_t) S * sizeof(float), "half GDN row pitch");

        std::vector<float> full((size_t) (S * HV * S), 0.0f);
        for (int64_t r = 0; r < S; ++r)
            for (int64_t h = 0; h < HV; ++h)
                for (int64_t c = 0; c < S; ++c)
                    full[(size_t) ((r * HV + h) * S + c)] = (float) (r * 10000 + h * 200 + c);

        std::vector<float> rank_st[2];
        rank_st[0].assign((size_t) (S * HVH * S), -1.0f);
        rank_st[1].assign((size_t) (S * HVH * S), -1.0f);

        // Simulate sync_from_prefill cudaMemcpy2DAsync.
        for (int rk = 0; rk < 2; ++rk) {
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, grouped);
            int64_t dst_v = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t width_f = ep2_gdn_state_slice_width_bytes(sl.v[vi].count, S) / sizeof(float);
                const size_t src_off = ep2_gdn_state_head_offset_floats(sl.v[vi].begin, S);
                const size_t dst_off = ep2_gdn_state_head_offset_floats(dst_v, S);
                for (int64_t r = 0; r < S; ++r) {
                    const float* sp = full.data() + (size_t) r * (full_pitch / sizeof(float)) + src_off;
                    float* dp = rank_st[rk].data() + (size_t) r * (half_pitch / sizeof(float)) + dst_off;
                    std::copy(sp, sp + width_f, dp);
                }
                dst_v += sl.v[vi].count;
            }
            // Check every (r, local_h, c) matches its expected global head.
            int64_t lh = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                for (int64_t h = sl.v[vi].begin; h < sl.v[vi].begin + sl.v[vi].count; ++h, ++lh) {
                    for (int64_t r = 0; r < S; r += 31) {
                        for (int64_t c = 0; c < S; c += 29) {
                            const float got = rank_st[rk][(size_t) ((r * HVH + lh) * S + c)];
                            const float want = (float) (r * 10000 + h * 200 + c);
                            check(got == want, "GDN 2D split element match");
                        }
                    }
                }
            }
        }

        // Simulate sync_to_prefill cudaMemcpy2DAsync and verify bit-exact round-trip.
        std::vector<float> merged((size_t) (S * HV * S), -99.0f);
        for (int rk = 0; rk < 2; ++rk) {
            const Ep2GdnSlices sl = ep2_gdn_slices(rk, grouped);
            int64_t sv = 0;
            for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                const size_t width_f = ep2_gdn_state_slice_width_bytes(sl.v[vi].count, S) / sizeof(float);
                const size_t dst_off = ep2_gdn_state_head_offset_floats(sl.v[vi].begin, S);
                const size_t src_off = ep2_gdn_state_head_offset_floats(sv, S);
                for (int64_t r = 0; r < S; ++r) {
                    const float* sp = rank_st[rk].data() + (size_t) r * (half_pitch / sizeof(float)) + src_off;
                    float* dp = merged.data() + (size_t) r * (full_pitch / sizeof(float)) + dst_off;
                    std::copy(sp, sp + width_f, dp);
                }
                sv += sl.v[vi].count;
            }
        }
        check(merged == full, "GDN 2D split/merge bit-exact round-trip");
    }

    // Verify exact byte-budgeted expert partitioning with heterogeneous per-layer slot sizes.
    {
        std::vector<uint64_t> lsb(40, 1700000ull);
        for (int l = 0; l < 40; l += 4) lsb[(size_t) l] = 2000000ull;  // larger outlier layers
        const uint64_t b0 = 5700ull << 20;  // ~5.57 GiB (GPU0)
        const uint64_t b1 = 8150ull << 20;  // ~7.96 GiB (GPU1)
        std::vector<std::pair<int32_t, int32_t>> bp0, bp1;
        uint64_t u0 = 0, u1 = 0;
        ep2_partition_experts_bytes(ranked, 40, 256, lsb, b0, b1, -1, -1, bp0, bp1, u0, u1);
        check(u0 <= b0 && u1 <= b1, "byte budgets never exceeded");
        check(u0 + 2000000ull >= b0, "GPU0 byte budget filled within one slot");
        check(u1 + 2000000ull >= b1, "GPU1 byte budget filled within one slot");
        std::set<std::pair<int32_t, int32_t>> bu;
        uint64_t check_u0 = 0, check_u1 = 0;
        for (const auto& pr : bp0) { check(bu.insert(pr).second, "bp0 unique"); check_u0 += lsb[(size_t) pr.first]; }
        for (const auto& pr : bp1) { check(bu.insert(pr).second, "bp0/bp1 disjoint"); check_u1 += lsb[(size_t) pr.first]; }
        check(check_u0 == u0 && check_u1 == u1, "reported byte totals match exact slot sums");
        check(bu.size() == bp0.size() + bp1.size() && bu.size() > 8000 && bu.size() <= 10240, "realistic 2x1080Ti union > 8000");

        // Load-balanced placement: GPU0 has fewer slots (5700 vs 8150 MiB), so it holds MORE of the hottest experts
        // on layer 0 to equalize expected hit load (~50/50) instead of giving GPU1 extra hits.
        int h0 = 0, h1 = 0, t10_0 = 0, t10_1 = 0;
        double w0 = 0.0, w1 = 0.0;
        for (const auto& pr : bp0) {
            if (pr.first == 0) {
                if (pr.second < 100) ++h0;
                if (pr.second < 10) ++t10_0;
                w0 += ep2_expert_rank_weight(pr.second);
            }
        }
        for (const auto& pr : bp1) {
            if (pr.first == 0) {
                if (pr.second < 100) ++h1;
                if (pr.second < 10) ++t10_1;
                w1 += ep2_expert_rank_weight(pr.second);
            }
        }
        const double share0 = w0 / (w0 + w1);
        check(h0 > h1, "smaller-budget GPU0 holds more top-100 hot experts on layer 0");
        check(t10_0 >= 4 && t10_0 <= 7 && t10_0 + t10_1 == 10, "top-10 experts interleaved across both GPUs (low variance)");
        check(share0 > 0.48 && share0 < 0.52, "layer-0 expected hit load balanced within +/-2% of 50/50");

        // Verify STRATA_EP2_CARD_COST parsing, probe normalization, and target share derivation.
        {
            double c0 = 0.0, c1 = 0.0;
            check(ep2_parse_card_cost("1.0,1.6", c0, c1) && std::fabs(c0 - 1.0) < 1e-9 && std::fabs(c1 - 1.6) < 1e-9,
                  "parse STRATA_EP2_CARD_COST=1.0,1.6");
            check(ep2_parse_card_cost("2.0, 3.2", c0, c1) && std::fabs(c0 - 1.0) < 1e-9 && std::fabs(c1 - 1.6) < 1e-9,
                  "parse normalizes scale to min=1.0");
            check(ep2_parse_card_cost("1.6:1.0", c0, c1) && std::fabs(c0 - 1.6) < 1e-9 && std::fabs(c1 - 1.0) < 1e-9,
                  "parse colon-separated swapped costs");
            check(ep2_parse_card_cost("1.0,50.0", c0, c1) && std::fabs(c0 - 1.0) < 1e-9 && std::fabs(c1 - 9.0) < 1e-9,
                  "parse clamps extreme ratio to 9.0");
            check(!ep2_parse_card_cost(nullptr, c0, c1) && !ep2_parse_card_cost("", c0, c1) &&
                      !ep2_parse_card_cost("1.0", c0, c1) && !ep2_parse_card_cost("0,1.6", c0, c1) &&
                      !ep2_parse_card_cost("-1,1.6", c0, c1) && !ep2_parse_card_cost("1.0,abc", c0, c1) &&
                      !ep2_parse_card_cost("1.0,1.6,2.0", c0, c1),
                  "invalid STRATA_EP2_CARD_COST strings rejected");
            ep2_card_costs_from_ms(3.1, 4.96, c0, c1);
            check(std::fabs(c0 - 1.0) < 1e-9 && std::fabs(c1 - 1.6) < 1e-9, "probe ms normalized to cost 1.0,1.6");
            check(std::fabs(ep2_target_share0_from_costs(1.0, 1.6) - (1.6 / 2.6)) < 1e-9,
                  "target hit share0 equalizes hits*cost for 1.0,1.6");
            check(std::fabs(ep2_target_share0_from_costs(1.6, 1.0) - (1.0 / 2.6)) < 1e-9,
                  "target hit share0 equalizes hits*cost for swapped 1.6,1.0");
            ep2_card_costs_from_ms(0.0, 1.0, c0, c1);
            check(c0 == 1.0 && c1 == 1.0, "non-positive probe ms falls back to 1.0,1.0");

            // Probe slot selector spans low/mid/high arena with unique slots.
            const auto pslots = ep2_select_probe_slots(4083, 64);
            check(pslots.size() == 64, "probe selects 64 slots");
            std::set<int32_t> pset(pslots.begin(), pslots.end());
            check(pset.size() == 64, "probe slots strictly unique");
            check(*pset.begin() < 100 && *pset.rbegin() > 3950, "probe slots span full arena");
            check(ep2_select_probe_slots(10, 64).size() == 10, "probe slot count capped to n_slots");
        }

        // Verify speed-aware placement equalizes hits*cost for (1.0, 1.6), swapped (1.6, 1.0), and extreme (1.0, 3.0)
        // while keeping exact per-card slot counts, maximal union, dup=0, and layer-grouped slot layout.
        {
            const Ep2ExpertUnionPlan up = ep2_plan_expert_union(ranked, 40, 256, lsb, b0, b1, -1, -1);
            std::vector<std::pair<int32_t, int32_t>> cp0, cp1;
            const Ep2PlacementSummary s_norm = ep2_assign_expert_union(up, 1.0, 1.6, cp0, cp1);
            check(cp0.size() == bp0.size() && cp1.size() == bp1.size(), "1.0,1.6 preserves exact per-card slot counts");
            std::set<std::pair<int32_t, int32_t>> cu;
            for (size_t i = 0; i < cp0.size(); ++i) {
                check(cu.insert(cp0[i]).second, "cp0 unique");
                if (i > 0) check(cp0[i].first >= cp0[i - 1].first, "cp0 layer-grouped for open_sized alignment");
            }
            for (size_t i = 0; i < cp1.size(); ++i) {
                check(cu.insert(cp1[i]).second, "cp0/cp1 disjoint (dup=0)");
                if (i > 0) check(cp1[i].first >= cp1[i - 1].first, "cp1 layer-grouped for open_sized alignment");
            }
            check(cu.size() == bu.size(), "1.0,1.6 preserves exact maximal union");
            check(s_norm.expected_share0 > 0.58 && s_norm.expected_share0 <= 0.62,
                  "1.0,1.6 shifts expected hit share0 toward 61.5% within GPU0 slot capacity");
            check(s_norm.expected_time_ratio > 0.95 && s_norm.expected_time_ratio < 1.12,
                  "1.0,1.6 brings expected time ratio close to 1.0 (capacity-clamped at 84/204 slots)");

            // Realistic 2x1080Ti capacities (GPU0=4083, GPU1=5099, union=9182/10240): exact hits*cost equalization.
            {
                const Ep2ExpertUnionPlan up_bench = ep2_plan_expert_union(
                    ranked, 40, 256, lsb, 20ull << 30, 20ull << 30, 4083, 5099);
                std::vector<std::pair<int32_t, int32_t>> b0p, b1p;
                const Ep2PlacementSummary sb_norm = ep2_assign_expert_union(up_bench, 1.0, 1.6, b0p, b1p);
                check(b0p.size() == 4083 && b1p.size() == 5099, "bench 4083/5099 exact slot counts preserved");
                check(sb_norm.expected_share0 > 0.605 && sb_norm.expected_share0 < 0.625,
                      "bench 1.0,1.6 hits ~61.5% expected hit share on GPU0");
                check(sb_norm.expected_time_ratio > 0.97 && sb_norm.expected_time_ratio < 1.03,
                      "bench 1.0,1.6 equalizes expected routed-expert time within +/-3%");

                const Ep2PlacementSummary sb_swap = ep2_assign_expert_union(up_bench, 1.6, 1.0, b0p, b1p);
                check(b0p.size() == 4083 && b1p.size() == 5099, "bench swapped exact slot counts preserved");
                check(sb_swap.expected_share0 > 0.375 && sb_swap.expected_share0 < 0.395,
                      "bench swapped 1.6,1.0 hits ~38.5% expected hit share on GPU0 (61.5% on faster GPU1)");
                check(sb_swap.expected_time_ratio > 0.97 && sb_swap.expected_time_ratio < 1.03,
                      "bench swapped 1.6,1.0 equalizes expected routed-expert time within +/-3%");
            }

            // Rank-swapped (GPU0 slow 1.6, GPU1 fast 1.0): hottest experts go to GPU1.
            std::vector<std::pair<int32_t, int32_t>> sp0, sp1;
            const Ep2PlacementSummary s_swap = ep2_assign_expert_union(up, 1.6, 1.0, sp0, sp1);
            check(sp0.size() == bp0.size() && sp1.size() == bp1.size(), "1.6,1.0 preserves exact per-card slot counts");
            check(s_swap.expected_share0 > 0.36 && s_swap.expected_share0 < 0.41,
                  "1.6,1.0 shifts expected hit share0 down to ~38.5% (GPU1 fast gets ~61.5%)");
            check(s_swap.expected_time_ratio > 0.95 && s_swap.expected_time_ratio < 1.05,
                  "1.6,1.0 equalizes expected routed-expert time across cards");
            int swap_t100_0 = 0, swap_t100_1 = 0;
            for (const auto& pr : sp0) if (pr.first == 0 && pr.second < 100) ++swap_t100_0;
            for (const auto& pr : sp1) if (pr.first == 0 && pr.second < 100) ++swap_t100_1;
            check(swap_t100_1 > swap_t100_0, "swapped faster GPU1 holds more top-100 hot experts");

            // Extreme asymmetry (1.0, 3.0): saturates GPU0 with all hottest experts within capacity, union preserved.
            std::vector<std::pair<int32_t, int32_t>> ep0, ep1;
            const Ep2PlacementSummary s_ext = ep2_assign_expert_union(up, 1.0, 3.0, ep0, ep1);
            check(ep0.size() == bp0.size() && ep1.size() == bp1.size(), "1.0,3.0 preserves exact slot counts");
            check(s_ext.expected_share0 >= s_norm.expected_share0, "1.0,3.0 pushes at least as much load to GPU0");
        }

        // Tight remainder packing: when GPU0 has room for one 1.7 MB slot but not a 2.0 MB slot, it still packs a 1.7 MB slot.
        std::vector<std::pair<int32_t, int32_t>> small_ranked = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
        std::vector<std::pair<int32_t, int32_t>> tp0, tp1;
        uint64_t tu0 = 0, tu1 = 0;
        ep2_partition_experts_bytes(small_ranked, 40, 256, lsb, 1800000ull, 2000000ull, -1, -1, tp0, tp1, tu0, tu1);
        check(tp0.size() == 1 && tp0[0] == std::make_pair(1, 0) && tu0 == 1700000ull, "GPU0 packs smaller layer into tight budget");
        check(tp1.size() == 1 && tp1[0] == std::make_pair(0, 0) && tu1 == 2000000ull, "GPU1 takes larger outlier layer");

        // Slot cap respected.
        ep2_partition_experts_bytes(ranked, 40, 256, lsb, b0, b1, 100, 200, tp0, tp1, tu0, tu1);
        check(tp0.size() == 100 && tp1.size() == 200, "explicit slot caps honored");

        // Full model saturation stops cleanly at 10240 with zero duplicates.
        ep2_partition_experts_bytes(ranked, 40, 256, lsb, 20ull << 30, 20ull << 30, -1, -1, tp0, tp1, tu0, tu1);
        check(tp0.size() + tp1.size() == 10240, "saturation caps at total 10240 experts");
        check(tp0.size() == 5120 && tp1.size() == 5120, "saturation balances 50/50");
    }

    // Verify 1-card NativeDense drop + Verifier skip policy gates.
    {
        check(!ep2_should_drop_native_dense(false, 0, false), "EP2 off never drops native dense");
        check(ep2_should_drop_native_dense(true, 0, false), "EP2 active + check=0 drops native dense");
        check(!ep2_should_drop_native_dense(true, 1, false), "STRATA_EP2_CHECK=1 keeps native dense");
        check(!ep2_should_drop_native_dense(true, 2, false), "STRATA_EP2_CHECK=2 keeps native dense");
        check(!ep2_should_drop_native_dense(true, 0, true), "STRATA_EP2_KEEP_NATIVE=1 keeps native dense");

        check(!ep2_should_skip_verifier(false, 0, false), "EP2 off never skips verifier");
        check(ep2_should_skip_verifier(true, 0, true), "EP2 active + check=0 + dropped skips verifier");
        check(ep2_should_skip_verifier(true, 0, false), "EP2 active + check=0 skips verifier");
        check(!ep2_should_skip_verifier(true, 1, false), "STRATA_EP2_CHECK=1 keeps verifier");

        // Serve window-size mask clamping for EP2 / STRATA_EP2_CHECK=1 (drops T=12 when max_t=8).
        const uint64_t serve_mask = (1ull << 1) | (1ull << 2) | (1ull << 3) | (1ull << 4) | (1ull << 12);
        const uint64_t clamped = ep2_clamp_size_mask(serve_mask, 8);
        check(clamped == ((1ull << 1) | (1ull << 2) | (1ull << 3) | (1ull << 4)), "clamps T=12 out of serve window mask");
        check(ep2_clamp_size_mask(serve_mask, 12) == serve_mask, "keeps T=12 when max_t=12");
        check(ep2_clamp_size_mask(serve_mask, 0) == 0u, "max_t=0 yields empty mask");

        // STRATA_EP2_PROFILE cadence helpers.
        check(ep2_profile_every_of(nullptr, nullptr) == 0, "profile unset is off");
        check(ep2_profile_every_of("0", nullptr) == 0, "profile=0 is off");
        check(ep2_profile_every_of("1", nullptr) == 16, "profile=1 defaults to every 16 windows");
        check(ep2_profile_every_of("8", nullptr) == 8, "profile=N uses period N");
        check(ep2_profile_every_of("1", "4") == 4, "STRATA_EP2_PROFILE_EVERY overrides period");
        check(!ep2_should_profile_window(0, 0) && !ep2_should_profile_window(1, 0), "off never profiles");
        check(ep2_should_profile_window(0, 1) && ep2_should_profile_window(1, 1), "every=1 profiles all");
        check(!ep2_should_profile_window(0, 16) && ep2_should_profile_window(1, 16) &&
                  !ep2_should_profile_window(2, 16) && ep2_should_profile_window(17, 16),
              "every=16 profiles window 1, 17, ...");

        // Async commit policy (STRATA_COMMIT_SYNC=1 disables).
        check(ep2_commit_async_of(nullptr), "commit async default on");
        check(ep2_commit_async_of(""), "commit async empty on");
        check(ep2_commit_async_of("0"), "commit async 0 on");
        check(!ep2_commit_async_of("1"), "STRATA_COMMIT_SYNC=1 disables async commit");

        // Demangled kernel-name formatting (including anonymous namespaces and templated args).
        check(ep2_format_demangled_kernel_name(
                  "void strata::kernels::(anonymous namespace)::gr_down_q8_kernel<2>(GrMulti, float*, float*)") ==
                  "gr_down_q8_kernel<2>",
              "anonymous namespace kernel keeps name");
        check(ep2_format_demangled_kernel_name(
                  "void (anonymous namespace)::foo_kernel(int, float*)") == "foo_kernel",
              "top-level anonymous namespace kernel keeps name");
        check(ep2_format_demangled_kernel_name(
                  "void strata::kernels::ep2_moe_combine_allreduce_kernel<4>(float const*, int)") ==
                  "ep2_moe_combine_allreduce_kernel<4>",
              "normal namespaced template kernel");
        check(ep2_format_demangled_kernel_name(
                  "void strata::kernels::foo<strata::core::Bar>(int)") == "foo<strata::core::Bar>",
              "template arg :: does not truncate name");
        check(ep2_format_demangled_kernel_name("copy_from_mapped_kernel") == "copy_from_mapped_kernel",
              "plain unmangled kernel name");
        check(ep2_format_demangled_kernel_name("", "raw_fallback") == "raw_fallback",
              "empty demangled falls back to raw");

        // Split HC and fast Pascal Q8 HC toggles (both default OFF; opt-in via =1).
        check(!ep2_hc_split_of(nullptr), "HC split default off");
        check(!ep2_hc_split_of(""), "HC split empty off");
        check(ep2_hc_split_of("1"), "STRATA_EP2_HC_SPLIT=1 enables split HC");
        check(!ep2_hc_split_of("0"), "STRATA_EP2_HC_SPLIT=0 disables split HC");
        check(!ep2_hc_fast_of(nullptr), "HC fast default off");
        check(!ep2_hc_fast_of(""), "HC fast empty off");
        check(ep2_hc_fast_of("1"), "STRATA_EP2_HC_FAST=1 enables fast HC");
        check(!ep2_hc_fast_of("0"), "STRATA_EP2_HC_FAST=0 disables fast HC");
        const uint32_t max_steps_per_win = 40u * 2u + 81u * 2u;   // 242
        check(ep2_mbox_tag(1u, max_steps_per_win - 1u) < ep2_head_tag(1u), "all 242 step tags fit strictly below head tag");
        check(ep2_head_tag(1u) < ep2_mbox_tag(2u, 0u), "head tag fits strictly below next window step 0 tag");

        // EP2 adaptive residency policy + load-balanced swap planner.
        check(!ep2_adapt_enabled_of(nullptr, 0, false, true), "full residency skips adaptation");
        check(ep2_adapt_enabled_of("1", 0, false, true), "forced full residency adaptation");
        for (int n = 9; n <= 16; ++n) {
            int ids[16]{};
            int64_t positions[16]{};
            for (int t = 0; t < n; ++t) positions[t] = 2048 + t;
            auto scored = ep2_slot_layout(ids, positions, n, 8, 4096, 2048);
            auto identity = ep2_slot_layout(ids, positions, n, 8, 4096, 4096);
            check(scored && !scored.identity && identity.identity && scored.slots == identity.slots &&
                  scored != identity, "wide graph distinguishes scored and identity selection");
        }
        check(ep2_adapt_enabled_of(nullptr, 0), "adapt default on in normal EP2");
        check(!ep2_adapt_enabled_of(nullptr, 1), "adapt default off in STRATA_EP2_CHECK=1");
        check(!ep2_adapt_enabled_of("0", 0), "STRATA_EP2_ADAPT=0 disables adapt");
        check(ep2_adapt_enabled_of("1", 1), "STRATA_EP2_ADAPT=1 overrides check mode");
        check(!ep2_adapt_enabled_of(nullptr, 0, true), "adapt default off in --deterministic mode");
        check(ep2_adapt_enabled_of("1", 0, true), "STRATA_EP2_ADAPT=1 overrides --deterministic");
        check(ep2_adapt_enabled_of(nullptr, 0, false), "adapt stays on without --deterministic");
        check(ep2_deterministic_of("1") && !ep2_deterministic_of("0") && !ep2_deterministic_of("") && !ep2_deterministic_of(nullptr),
              "STRATA_DETERMINISTIC parsing");
        check(ep2_adapt_every_of(nullptr, 0) == 2 && ep2_adapt_every_of(nullptr, 24) == 4, "adapt warmup 2 -> steady 4");
        check(ep2_adapt_max_swaps_of(nullptr) == 5 && ep2_adapt_max_swaps_of("64") == 32, "adapt max_swaps default & clamp");
        {
            const auto w0 = ep2_adapt_window_params(0, nullptr, nullptr, nullptr);
            const auto w1 = ep2_adapt_window_params(1, nullptr, nullptr, nullptr);
            const auto w3 = ep2_adapt_window_params(3, nullptr, nullptr, nullptr);
            const auto w10 = ep2_adapt_window_params(10, nullptr, nullptr, nullptr);
            const auto w30 = ep2_adapt_window_params(30, nullptr, nullptr, nullptr);
            check(w0.every == 1 && w0.max_swaps == 8 && w0.min_usage == 1.0f && w0.min_gain == 0.75f,
                  "first-2-window burst schedule");
            check(w1.every == 1 && w1.max_swaps == 8 && w1.min_usage == 1.0f, "window 1 burst schedule");
            check(w3.every == 1 && w3.max_swaps == 6 && w3.min_usage == 1.5f, "windows 2..7 warmup schedule");
            check(w10.every == 2 && w10.max_swaps == 5 && w10.min_usage == 2.0f, "windows 8..23 mid schedule");
            check(w30.every == 4 && w30.max_swaps == 5 && w30.min_usage == 2.0f, "steady-state schedule");
            const auto ov = ep2_adapt_window_params(0, "3", "12", "2.5");
            check(ov.every == 3 && ov.max_swaps == 12 && ov.min_gain == 2.5f && ov.min_usage == 2.5f,
                  "explicit env overrides respected");
        }
        {
            constexpr int64_t NL = 2, NE = 8;
            std::vector<int32_t> r0(NL * NE, -1), r1(NL * NE, -1);
            std::vector<int32_t> pr(NL * NE, 0);
            for (int i = 0; i < NL * NE; ++i) pr[(size_t) i] = i;
            // Layer 0: GPU0 holds {0, 1, 2}, GPU1 holds {3, 4, 5}, misses are {6, 7}.
            r0[0] = 0; r0[1] = 1; r0[2] = 2;
            r1[3] = 0; r1[4] = 1; r1[5] = 2;
            // Layer 1: GPU0 holds {0, 1}, GPU1 holds {2, 3}, misses are {4..7}.
            r0[NE + 0] = 3; r0[NE + 1] = 4;
            r1[NE + 2] = 3; r1[NE + 3] = 4;

            std::vector<float> usage(NL * NE, 0.0f);
            usage[6] = 5.0f;       // hot miss on L0
            usage[7] = 3.0f;       // warm miss on L0
            usage[NE + 4] = 6.0f;  // hottest miss overall on L1
            usage[0] = 4.0f;       // hot resident on L0 GPU0 (should not be evicted)
            usage[3] = 4.0f;       // hot resident on L0 GPU1

            // Mark expert 2 on L0 GPU0 as active in current window (must NOT be evicted!).
            std::vector<uint8_t> act(NL * NE, 0);
            act[2] = 1;

            // GPU1 is heavily loaded on L0 (10 vs 2), so L0 hot miss should go to GPU0 (coldest inactive victim = 1).
            // GPU0 is heavily loaded on L1 (10 vs 2), so L1 hot miss should go to GPU1 (coldest inactive victim = 3, higher profile rank).
            std::vector<float> ld0 = {2.0f, 10.0f}, ld1 = {10.0f, 2.0f};
            const auto sw = ep2_plan_adaptive_swaps(NL, NE, usage, r0, r1, pr, act, ld0, ld1, 1.0, 1.0, 2.0f, 1.5f, 2);
            check(sw.size() == 2, "capped to max_swaps=2");
            check(sw[0].layer == 1 && sw[0].in_expert == 4 && sw[0].rank == 1 && sw[0].out_expert == 3 && sw[0].slot == 4 &&
                      sw[0].peer_slot < 0,
                  "hottest miss on L1 routes to less-loaded GPU1 evicting coldest profile rank 3");
            check(sw[1].layer == 0 && sw[1].in_expert == 6 && sw[1].rank == 0 && sw[1].out_expert == 1 && sw[1].slot == 1 &&
                      sw[1].peer_slot < 0,
                  "L0 miss routes to less-loaded GPU0 skipping active victim 2 and evicting inactive victim 1");
            // Verify disjointness and uniqueness.
            std::set<std::pair<int32_t, int32_t>> ins, outs;
            for (const auto& s : sw) {
                check(r0[(size_t) (s.layer * NE + s.in_expert)] < 0 && r1[(size_t) (s.layer * NE + s.in_expert)] < 0,
                      "swap in_expert was non-resident on both GPUs");
                check(act[(size_t) (s.layer * NE + s.out_expert)] == 0, "active expert never evicted");
                check(ins.insert({s.layer, s.in_expert}).second, "unique in_expert");
                check(outs.insert({s.layer, s.out_expert}).second, "unique out_expert");
            }

            // Speed-aware miss promotion: equal current loads (5, 5), cost=(1.0, 1.6) routes hot miss to faster GPU0;
            // swapped cost=(1.6, 1.0) routes it to faster GPU1.
            {
                std::vector<float> u2(NL * NE, 0.0f);
                u2[6] = 4.0f;  // miss on L0
                std::vector<float> eq0 = {5.0f, 0.0f}, eq1 = {5.0f, 0.0f};
                const auto sw_fast0 = ep2_plan_adaptive_swaps(NL, NE, u2, r0, r1, pr, act, eq0, eq1, 1.0, 1.6, 2.0f, 1.5f, 4);
                check(sw_fast0.size() == 1 && sw_fast0[0].peer_slot < 0 && sw_fast0[0].rank == 0 &&
                          sw_fast0[0].in_expert == 6 && sw_fast0[0].out_expert == 1,
                      "speed-aware miss promotion prefers faster GPU0 and evicts its coldest inactive victim");
                const auto sw_fast1 = ep2_plan_adaptive_swaps(NL, NE, u2, r0, r1, pr, act, eq0, eq1, 1.6, 1.0, 2.0f, 1.5f, 4);
                check(sw_fast1.size() == 1 && sw_fast1[0].peer_slot < 0 && sw_fast1[0].rank == 1 &&
                          sw_fast1[0].in_expert == 6 && sw_fast1[0].out_expert == 5,
                      "speed-aware miss promotion prefers faster GPU1 when rank-swapped");
            }

            // Speed-aware cross-card hot<->cold rebalancing when no misses exist:
            // GPU1 is 1.6x slower with equal hits (6, 6) -> time 6.0 vs 9.6; hot expert 3 on GPU1 swaps with coldest inactive expert 1 on GPU0.
            {
                std::vector<float> u3(NL * NE, 0.0f);
                u3[3] = 2.5f;  // hot resident on slow GPU1 (slot 0)
                u3[0] = 3.0f;  // hot resident on fast GPU0 (must not be evicted)
                std::vector<float> l0_eq = {6.0f, 0.0f}, l1_eq = {6.0f, 0.0f};
                const auto sw_x = ep2_plan_adaptive_swaps(NL, NE, u3, r0, r1, pr, act, l0_eq, l1_eq, 1.0, 1.6, 2.0f, 1.5f, 4);
                check(sw_x.size() == 1, "plans one cross-card hot<->cold rebalancing swap");
                check(sw_x[0].layer == 0 && sw_x[0].rank == 0 && sw_x[0].in_expert == 3 && sw_x[0].out_expert == 1 &&
                          sw_x[0].slot == 1 && sw_x[0].peer_slot == 0,
                      "moves hot expert 3 from slow GPU1:0 to fast GPU0:1, sending cold inactive expert 1 back to GPU1:0");

                // Already time-balanced (ld0=8.0*1.0 == ld1=5.0*1.6): zero swaps (no thrashing).
                std::vector<float> l0_bal = {8.0f, 0.0f}, l1_bal = {5.0f, 0.0f};
                const auto sw_none = ep2_plan_adaptive_swaps(NL, NE, u3, r0, r1, pr, act, l0_bal, l1_bal, 1.0, 1.6, 2.0f, 1.5f, 4);
                check(sw_none.empty(), "no cross-card swap when layer time is already balanced");
            }
        }
    }

    // Verify Ep2WeightSplit piece partitioning, scratch budget, and bit-exact row/col reconstruction for all 10 matrix shapes.
    {
        const ModelGeometry g = make_q4_lite();
        const ModelGeometry gh = ep2_half_geometry(g);
        constexpr int64_t kGemmScratchElems = 32ll << 20;
        auto q8_bytes = [](int64_t rows, int64_t cols) -> uint64_t {
            return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
        };

        auto test_row_split = [&](int64_t N, int64_t K,
                                  const std::vector<std::pair<int64_t, int64_t>>& r0,
                                  const std::vector<std::pair<int64_t, int64_t>>& r1,
                                  const char* label) {
            Ep2WeightSplit sp{};
            sp.split_axis = 0;
            ep2_add_split_pieces(sp, 0, r0);
            ep2_add_split_pieces(sp, 1, r1);
            check(ep2_validate_split_pieces(sp, N, N / 2), label);
            const int64_t need = ep2_split_scratch_elems_needed(0, N, K, 0, q8_bytes(N / 2, K));
            check(need <= kGemmScratchElems, "row-split fits in 32M FP16 GEMM_SCRATCH");

            // Simulate slicing + reconstruction on row indices (scaled down cols=4 for speed).
            constexpr int64_t C = 4;
            std::vector<uint32_t> full((size_t) (N * C));
            for (int64_t r = 0; r < N; ++r)
                for (int64_t c = 0; c < C; ++c) full[(size_t) (r * C + c)] = (uint32_t) (r * 13 + c + 1);
            std::vector<uint32_t> rk_buf[2];
            const std::vector<std::pair<int64_t, int64_t>>* rgs[2] = {&r0, &r1};
            for (int rk = 0; rk < 2; ++rk) {
                for (const auto& rg : *rgs[rk]) {
                    const size_t base = (size_t) rg.first * C;
                    rk_buf[rk].insert(rk_buf[rk].end(), full.begin() + (ptrdiff_t) base,
                                      full.begin() + (ptrdiff_t) (base + (size_t) rg.second * C));
                }
            }
            std::vector<uint32_t> rec((size_t) (N * C), 0u);
            for (int i = 0; i < sp.n_pieces; ++i) {
                const auto& pc = sp.pieces[i];
                for (int r = 0; r < pc.count; ++r)
                    for (int64_t c = 0; c < C; ++c)
                        rec[(size_t) ((pc.dst_off + r) * C + c)] = rk_buf[pc.rank][(size_t) ((pc.src_off + r) * C + c)];
            }
            check(rec == full, label);
        };

        auto test_col_split = [&](int64_t N, int64_t K,
                                  const std::vector<std::pair<int64_t, int64_t>>& r0,
                                  const std::vector<std::pair<int64_t, int64_t>>& r1,
                                  const char* label) {
            Ep2WeightSplit sp{};
            sp.split_axis = 1;
            sp.rank_cols = (int) (K / 2);
            ep2_add_split_pieces(sp, 0, r0);
            ep2_add_split_pieces(sp, 1, r1);
            check(ep2_validate_split_pieces(sp, K, K / 2), label);
            const int64_t need = ep2_split_scratch_elems_needed(1, N, K, K / 2, q8_bytes(N, K / 2));
            check(need <= kGemmScratchElems, "col-split fits in 32M FP16 GEMM_SCRATCH");

            // Simulate slicing + reconstruction on 4 rows across all K columns.
            constexpr int64_t R = 4;
            std::vector<uint32_t> full((size_t) (R * K));
            for (int64_t r = 0; r < R; ++r)
                for (int64_t c = 0; c < K; ++c) full[(size_t) (r * K + c)] = (uint32_t) (r * 9973 + c + 7);
            std::vector<uint32_t> rk_buf[2];
            const std::vector<std::pair<int64_t, int64_t>>* rgs[2] = {&r0, &r1};
            for (int rk = 0; rk < 2; ++rk) {
                rk_buf[rk].resize((size_t) (R * (K / 2)));
                for (int64_t r = 0; r < R; ++r) {
                    int64_t dst_c = 0;
                    for (const auto& rg : *rgs[rk]) {
                        for (int64_t j = 0; j < rg.second; ++j)
                            rk_buf[rk][(size_t) (r * (K / 2) + dst_c + j)] = full[(size_t) (r * K + rg.first + j)];
                        dst_c += rg.second;
                    }
                }
            }
            std::vector<uint32_t> rec((size_t) (R * K), 0u);
            for (int i = 0; i < sp.n_pieces; ++i) {
                const auto& pc = sp.pieces[i];
                for (int64_t r = 0; r < R; ++r)
                    for (int j = 0; j < pc.count; ++j)
                        rec[(size_t) (r * K + pc.dst_off + j)] = rk_buf[pc.rank][(size_t) (r * (K / 2) + pc.src_off + j)];
            }
            check(rec == full, label);
        };

        // Shared expert (3 matrices)
        test_row_split(g.n_ff_shexp, g.n_embd, {{0, gh.n_ff_shexp}}, {{gh.n_ff_shexp, gh.n_ff_shexp}}, "shexp_gate/up split");
        test_col_split(g.n_embd, g.n_ff_shexp, {{0, gh.n_ff_shexp}}, {{gh.n_ff_shexp, gh.n_ff_shexp}}, "shexp_down split");

        // QSA (4 matrices)
        const int64_t qh = gh.n_head * 2 * g.head_dim;
        const int64_t kvh = gh.n_head_kv * g.head_dim;
        const int64_t oh = gh.n_head * g.head_dim;
        test_row_split(g.n_head * 2 * g.head_dim, g.n_embd, {{0, qh}}, {{qh, qh}}, "qsa_q split");
        test_row_split(g.n_head_kv * g.head_dim, g.n_embd, {{0, kvh}}, {{kvh, kvh}}, "qsa_k/v split");
        test_col_split(g.n_embd, g.n_head * g.head_dim, {{0, oh}}, {{oh, oh}}, "qsa_o split");

        // GDN (3 matrices, both tiled and grouped)
        for (bool grouped : {false, true}) {
            std::vector<std::pair<int64_t, int64_t>> qkv_r[2], v_r[2];
            for (int rk = 0; rk < 2; ++rk) {
                const Ep2GdnSlices sl = ep2_gdn_slices(rk, grouped);
                qkv_r[rk].emplace_back(sl.q.begin * g.ssm_state_size, sl.q.count * g.ssm_state_size);
                qkv_r[rk].emplace_back(g.ssm_k_heads * g.ssm_state_size + sl.k.begin * g.ssm_state_size,
                                       sl.k.count * g.ssm_state_size);
                for (int vi = 0; vi < sl.n_v_ranges; ++vi) {
                    qkv_r[rk].emplace_back(2 * g.ssm_k_heads * g.ssm_state_size + sl.v[vi].begin * g.ssm_state_size,
                                           sl.v[vi].count * g.ssm_state_size);
                    v_r[rk].emplace_back(sl.v[vi].begin * g.ssm_state_size, sl.v[vi].count * g.ssm_state_size);
                }
            }
            test_row_split(g.ssm_conv_channels, g.n_embd, qkv_r[0], qkv_r[1], grouped ? "gdn_qkv grouped" : "gdn_qkv tiled");
            test_row_split(g.ssm_value_dim, g.n_embd, v_r[0], v_r[1], grouped ? "gdn_gate grouped" : "gdn_gate tiled");
            test_col_split(g.n_embd, g.ssm_value_dim, v_r[0], v_r[1], grouped ? "gdn_out grouped" : "gdn_out tiled");
        }

        // Negative validation tests: overlap and gap must fail.
        {
            Ep2WeightSplit bad{};
            ep2_add_split_pieces(bad, 0, {{0, 256}});
            ep2_add_split_pieces(bad, 1, {{128, 256}});
            check(!ep2_validate_split_pieces(bad, 512, 256), "overlapping split rejected");
        }
        {
            Ep2WeightSplit bad{};
            ep2_add_split_pieces(bad, 0, {{0, 200}});
            ep2_add_split_pieces(bad, 1, {{256, 256}});
            check(!ep2_validate_split_pieces(bad, 512, 256), "gapped split rejected");
        }
    }

    // Verify STRATA_EP2_MTP_SPLIT_REDUCE default ON (0 disables).
    check(ep2_mtp_split_reduce_of(nullptr), "mtp split reduce default ON");
    check(ep2_mtp_split_reduce_of(""), "mtp split reduce empty ON");
    check(ep2_mtp_split_reduce_of("1"), "mtp split reduce 1 ON");
    check(!ep2_mtp_split_reduce_of("0"), "mtp split reduce 0 OFF");

    // Verify STRATA_EP2_STAMPS cadence, layout, and exact telescoping accumulation.
    check(ep2_stamps_every_of(nullptr, nullptr) == 0, "stamps unset is off");
    check(ep2_stamps_every_of("0", nullptr) == 0, "stamps=0 is off");
    check(ep2_stamps_every_of("1", nullptr) == 8, "stamps=1 defaults to every 8 windows");
    check(ep2_stamps_every_of("4", nullptr) == 4, "stamps=N uses period N");
    check(ep2_stamps_every_of("1", "3") == 3, "STRATA_EP2_STAMPS_EVERY overrides period");
    check(!ep2_should_stamp_window(0, 0) && !ep2_should_stamp_window(1, 0), "stamps off never samples");
    check(ep2_should_stamp_window(0, 1) && ep2_should_stamp_window(1, 1), "stamps every=1 samples all");
    check(!ep2_should_stamp_window(0, 8) && ep2_should_stamp_window(1, 8) &&
              !ep2_should_stamp_window(2, 8) && ep2_should_stamp_window(9, 8),
          "stamps every=8 samples window 1, 9, ...");
    check(ep2_stamp_total_slots(40) == 6 + 40 * 9, "40-layer stamp buffer slot count");
    check(ep2_stamp_layer_off(0) == kEp2StampHeader, "layer 0 starts right after header");
    check(ep2_stamp_delta_ms(2000ull, 1000ull) == 0.0, "backwards timestamp clamped to 0");
    {
        constexpr int64_t NL = 4;
        const uint8_t is_qsa[NL] = {0, 0, 0, 1};
        std::vector<unsigned long long> s((size_t) ep2_stamp_total_slots(NL), 0ull);
        unsigned long long t = 10'000'000ull;  // 10.000 ms epoch
        s[kEp2StampWinIn] = t;
        s[kEp2StampPleWaitIn] = t + 100'000ull;
        s[kEp2StampPleWaitOut] = t + 150'000ull;  // 0.050 ms PLE wait
        for (int64_t l = 0; l < NL; ++l) {
            unsigned long long* ls = s.data() + ep2_stamp_layer_off(l);
            t += is_qsa[l] ? 300'000ull : 200'000ull;  // hc/ple+mixer
            ls[kEp2StampMixArIn] = t;
            ls[kEp2StampMixArWaitNs] = 25'000ull;
            t += 40'000ull;
            ls[kEp2StampMixArOut] = t;
            t += 60'000ull;  // hc_ffn+router
            ls[kEp2StampRouteIn] = t;
            t += 15'000ull;  // route_plan
            ls[kEp2StampRouteOut] = t;
            t += 120'000ull;  // shexp+moe_gpu
            ls[kEp2StampCombIn] = t;
            ls[kEp2StampMissWaitNs] = (l == 1) ? 80'000ull : 0ull;
            ls[kEp2StampFfnArWaitNs] = 30'000ull;
            t += (l == 1) ? 130'000ull : 50'000ull;
            ls[kEp2StampCombOut] = t;
        }
        t += 400'000ull;  // head_hc+logits
        s[kEp2StampHeadSyncIn] = t;
        s[kEp2StampHeadWaitNs] = 10'000ull;
        t += 20'000ull;  // head_sync
        s[kEp2StampHeadEndOut] = t;

        Ep2StampAccum acc{};
        ep2_accumulate_rank_stamps(acc, 0, NL, is_qsa, true, s.data());
        auto near = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
        check(near(acc.hc_ple_gdn_ms[0], 0.600), "stamps hc/ple+gdn 3x0.200ms");
        check(near(acc.ple_wait_ms[0], 0.050), "stamps ple_wait 0.050ms");
        check(near(acc.hc_qsa_ms[0], 0.300), "stamps hc+qsa 0.300ms");
        check(near(acc.mixer_ar_ms[0], 0.160) && near(acc.mixer_ar_wait_ms[0], 0.100), "stamps mixer_ar + wait");
        check(near(acc.hc_ffn_router_ms[0], 0.240), "stamps hc_ffn+router");
        check(near(acc.route_plan_ms[0], 0.060), "stamps route_plan");
        check(near(acc.shexp_moe_gpu_ms[0], 0.480), "stamps shexp+moe_gpu");
        check(near(acc.ffn_comb_ar_ms[0], 0.280) && near(acc.miss_wait_ms[0], 0.080) &&
                  near(acc.ffn_ar_wait_ms[0], 0.120),
              "stamps ffn_comb+ar + miss + ar_wait");
        check(near(acc.head_hc_logits_ms[0], 0.400) && near(acc.head_sync_ms[0], 0.020) &&
                  near(acc.head_wait_ms[0], 0.010),
              "stamps head_hc+logits + head_sync + wait");
        const double seg_sum = acc.hc_ple_gdn_ms[0] + acc.hc_qsa_ms[0] + acc.mixer_ar_ms[0] +
                               acc.hc_ffn_router_ms[0] + acc.route_plan_ms[0] + acc.shexp_moe_gpu_ms[0] +
                               acc.ffn_comb_ar_ms[0] + acc.head_hc_logits_ms[0] + acc.head_sync_ms[0];
        check(near(seg_sum, acc.total_gpu_ms[0]), "stamps segments telescope exactly to total_gpu_ms");
    }

    {
        Ep2PolicyInput ok_stream = ok_in;
        ok_stream.kv_streamed = true;
        check(ep2_check(ok_stream).ok, "host-backed KV streaming (--kv-resident) accepted under EP2");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.kv_elastic = true;
        check(!ep2_check(bad).ok, "elastic KV (--kv-grow) refused");
    }
    {
        // Long-context sync counts (page_size=4, idx_block=4) at 262K / 393K / 524K / 1M.
        const Ep2QsaSyncCounts s_262k = ep2_qsa_sync_counts(262144, 4, 4, 65536, 65538);
        check(s_262k.used_pages == 65536, "262K pages reach 65536 (past CUDA grid.y 65535 limit)");
        check(s_262k.used_blocks == 65538, "262K blocks clamped to cap");

        const Ep2QsaSyncCounts s_393k = ep2_qsa_sync_counts(393216, 4, 4, 98304, 98306);
        check(s_393k.used_pages == 98304 && s_393k.used_blocks == 98306, "393K pages/blocks exact");

        const Ep2QsaSyncCounts s_524k = ep2_qsa_sync_counts(524288, 4, 4, 131072, 131074);
        check(s_524k.used_pages == 131072 && s_524k.used_blocks == 131074, "524K pages/blocks exact");

        const Ep2QsaSyncCounts s_1m = ep2_qsa_sync_counts(1048576, 4, 4, 262144, 262146);
        check(s_1m.used_pages == 262144 && s_1m.used_blocks == 262146, "1M pages/blocks exact");

        check(ep2_kv_sync_chunk_pages(1024) == 4096, "int8 KV non-P2P chunk is 4096 pages (4 MiB)");
        check(ep2_kv_sync_chunk_pages(2048) == 2048, "fp16 KV non-P2P chunk is 2048 pages (4 MiB)");
        check(ep2_kv_sync_chunk_pages(32) == 131072, "int8 scale non-P2P chunk is 131072 pages");
        check(ep2_kv_sync_chunk_pages(8 << 20) == 1, "oversized page clamps to 1 page");
        check(ep2_kv_sync_chunk_pages(0) == 0, "zero stride returns 0");

        check(ep2_kv_dual_chunk_pages(1024) == 4096, "int8 KV dual-head DMA chunk is 4096 pages (8 MiB)");
        check(ep2_kv_dual_chunk_pages(2048) == 2048, "fp16 KV dual-head DMA chunk is 2048 pages (8 MiB)");
        check(ep2_kv_dual_chunk_pages(8 << 20) == 1, "oversized dual page clamps to 1 page");
        check(ep2_kv_dual_chunk_pages(0) == 0, "zero dual stride returns 0");

        check(std::string(ep2_kv_format_name(true, false, false, false)) == "k8v4", "kv fmt k8v4");
        check(std::string(ep2_kv_format_name(false, true, false, false)) == "q4_0", "kv fmt q4_0");
        check(std::string(ep2_kv_format_name(false, false, true, false)) == "int8", "kv fmt int8");
        check(std::string(ep2_kv_format_name(false, false, true, true)) == "fp8", "kv fmt fp8");
        check(std::string(ep2_kv_format_name(false, false, false, false)) == "fp16", "kv fmt fp16");

        check(ep2_should_split_ss0_kv(true, 0, false), "split ss0 KV enabled for normal EP2");
        check(!ep2_should_split_ss0_kv(false, 0, false), "split ss0 KV off when EP2 unset");
        check(!ep2_should_split_ss0_kv(true, 1, false), "split ss0 KV off in STRATA_EP2_CHECK mode");
        check(!ep2_should_split_ss0_kv(true, 0, true), "split ss0 KV off under multi-GPU layer split");

        check(ep2_head_may_split_p2p(false, false, true, true), "head split allowed after a clean P2P probe");
        check(!ep2_head_may_split_p2p(false, false, true, false), "head not split when the P2P probe failed");
        check(!ep2_head_may_split_p2p(false, false, false, true), "head not split when the probe did not run");
        check(!ep2_head_may_split_p2p(true, false, true, true), "head not split when the host mailbox is forced");
        check(!ep2_head_may_split_p2p(false, true, true, true), "head not split when the probe is forced to fail");
    }

    std::printf("ep2_policy_test: ok\n");
    return 0;
}
