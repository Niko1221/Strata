#include "strata/core/ep2_policy.hpp"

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
        check(!ep2_check(bad).ok, "batch > 1 refused");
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
        Ep2PolicyInput bad = ok_in;
        bad.has_dflash2 = true;
        check(!ep2_check(bad).ok, "DFlash2 refused");
    }
    {
        Ep2PolicyInput bad = ok_in;
        bad.has_mtp = true;
        bad.has_dflash2 = true;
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

        int h0 = 0, h1 = 0;
        for (const auto& pr : bp0) if (pr.first == 0 && pr.second < 100) ++h0;
        for (const auto& pr : bp1) if (pr.first == 0 && pr.second < 100) ++h1;
        check(h0 == 50 && h1 == 50, "byte-budgeted hot layer-0 experts balanced 50/50");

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

    std::printf("ep2_policy_test: ok\n");
    return 0;
}
