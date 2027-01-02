// =============================================================================
// engine/tests/nemochonk/test_tier3_ep_multigpu.cpp
//
// Standalone C++20 verification suite for Tier 3 Multi-GPU Disjoint Expert
// Parallelism (`EP-1` / `EP-2` / `EP-4` in `768`-Dim Latent Space):
//   1. `EpDisjointPlanner` on production-geometry `28 x 128 = 3,584` experts:
//      - `Compact` (`4.95 GiB` trunk + `30.70 GiB` experts) on `2x 24 GiB` GPUs
//        -> `100%` VRAM resident, `0` PCIe/CPU misses, `0` duplicates, `< 2%` skew
//      - `Ultra` (`4.95 GiB` trunk + `42.20 GiB` experts) on `2x 32 GiB` and
//        `4x 16 GiB` GPUs -> `100%` VRAM resident, `0` misses, `< 2%` skew
//      - Absent-STRP fallback & insufficient-VRAM spill accounting
//   2. `EpShortcutMoEExecutor` numerical parity & bandwidth telemetry:
//      - `EP-1 == EP-2 == EP-4` (`max_abs_diff < 1e-5f` in FP32 transport and
//        `< 2e-3f` in compressed `1.5 KiB/row` BF16 latent transport)
//      - Across all `28` `ShortcutMoE` sublayers end-to-end
//      - Across `M = 1` (`C1`), `M = 8` (`DMTP-5` / `C8`), `M = 32`, and `M = 64`
//      - Across all 6 codecs (`MXFP4`, `S2_E8P`, `S3_K`, `S4_K`, `S6_K`, `S8_K`)
//      - Verifying `bytes_transferred_latent <= 0.26 * (M * 3072 * 4 * world_size)`
//      - Verifying linear `SharedExpert` `2x`/`4x` sharding, compact routing
//        bitmap row-skip, deterministic repeatability, and all 3 transport kinds.
// =============================================================================

#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

void check_cond(bool ok, const char* expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_cond(static_cast<bool>(expr), #expr, __LINE__)

constexpr uint64_t GiB(double v) noexcept {
    return static_cast<uint64_t>(v * 1024.0 * 1024.0 * 1024.0);
}

constexpr uint64_t MiB(double v) noexcept {
    return static_cast<uint64_t>(v * 1024.0 * 1024.0);
}

void make_production_pack_metadata(
    uint32_t                          n_layers,
    uint32_t                          n_experts,
    uint64_t                          target_total_expert_bytes,
    double                            zipf_alpha,
    std::vector<StrataExpertEntryV11>& out_entries,
    std::vector<StrpProfileRecord>&   out_strp
) {
    const uint32_t total = n_layers * n_experts;
    out_entries.assign(total, StrataExpertEntryV11{});
    out_strp.assign(total, StrpProfileRecord{});

    // Zipfian probabilities normalized to sum = top_k = 10.0 per layer
    std::vector<double> zipf_p(n_experts, 0.0);
    double zsum = 0.0;
    for (uint32_t e = 0u; e < n_experts; ++e) {
        zipf_p[e] = 1.0 / std::pow(static_cast<double>(e + 1u), zipf_alpha);
        zsum += zipf_p[e];
    }
    for (uint32_t e = 0u; e < n_experts; ++e) {
        zipf_p[e] = std::min(1.0, (zipf_p[e] / zsum) * 10.0);
    }

    // Mix slightly varying 16 KiB-aligned slab sizes around average to mirror mixed-codec packs
    const uint64_t avg_slab_raw = target_total_expert_bytes / total;
    const uint64_t avg_aligned  = (avg_slab_raw / kPageAlignBytes) * kPageAlignBytes;

    const auto blocks = make_production_44_blocks();
    std::vector<uint16_t> moe_lids;
    for (const auto& b : blocks) {
        if (b.ffn == FfnKind::ShortcutMoE) {
            moe_lids.push_back(b.lid);
        }
    }

    uint64_t running_off = 0ull;
    uint64_t running_sum = 0ull;
    for (uint32_t m = 0u; m < n_layers; ++m) {
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const uint32_t idx = m * n_experts + e;
            // Rotate expert IDs per layer so hot experts vary across layers
            const uint32_t perm_e = (e + m * 13u) % n_experts;
            const double   phit   = zipf_p[(e + m * 7u) % n_experts];

            int64_t delta = 0;
            if (e % 4u == 0u) delta = +static_cast<int64_t>(2u * kPageAlignBytes);
            else if (e % 4u == 2u) delta = -static_cast<int64_t>(2u * kPageAlignBytes);

            uint64_t slab_b = static_cast<uint64_t>(std::max<int64_t>(
                static_cast<int64_t>(kPageAlignBytes),
                static_cast<int64_t>(avg_aligned) + delta
            ));
            if (idx + 1u == total) {
                const uint64_t rem = (target_total_expert_bytes > running_sum)
                    ? (target_total_expert_bytes - running_sum) : kPageAlignBytes;
                slab_b = align_up_u64(rem, kPageAlignBytes);
            }
            running_sum += slab_b;

            StrataExpertEntryV11 ent{};
            ent.expert_id   = static_cast<uint16_t>(perm_e);
            ent.w1_code_id  = (e % 3u == 0u) ? CODEC_S4_K : CODEC_MXFP4;
            ent.w2_code_id  = (e % 3u == 0u) ? CODEC_S4_K : CODEC_MXFP4;
            ent.cluster_id  = static_cast<uint16_t>(slab_b / kPageAlignBytes);
            ent.flags       = 0x02u;
            ent.body_offset = running_off;
            ent.body_bytes  = static_cast<uint32_t>(slab_b);
            ent.w2_offset   = static_cast<uint32_t>(slab_b / 2u);
            ent.aux0        = (m < moe_lids.size()) ? moe_lids[m] : m;
            ent.aux1        = std::bit_cast<uint32_t>(static_cast<float>(phit));
            out_entries[idx] = ent;

            out_strp[idx] = StrpProfileRecord{
                static_cast<uint16_t>(m),
                static_cast<uint16_t>(perm_e),
                static_cast<float>(phit),
                static_cast<float>(phit),
                static_cast<uint32_t>(slab_b)
            };

            running_off += slab_b;
        }
    }
}

void verify_disjoint_plan_invariants(const EpClusterPlan& plan, uint32_t expected_layers, uint32_t expected_experts) {
    CHECK(plan.ok);
    CHECK(plan.n_moe_layers == expected_layers);
    CHECK(plan.n_experts == expected_experts);
    CHECK(plan.owner_rank.size() == expected_layers);
    CHECK(plan.resident_in_vram.size() == expected_layers);

    uint32_t total_count = 0u;
    std::vector<uint32_t> rank_counts(plan.world_size, 0u);
    for (uint32_t m = 0u; m < expected_layers; ++m) {
        CHECK(plan.owner_rank[m].size() == expected_experts);
        for (uint32_t e = 0u; e < expected_experts; ++e) {
            const uint8_t r = plan.owner_rank[m][e];
            CHECK(r < plan.world_size);
            ++rank_counts[r];
            ++total_count;
        }
    }
    CHECK(total_count == expected_layers * expected_experts);
    CHECK(plan.total_assigned_experts() == expected_layers * expected_experts);
    for (uint32_t r = 0u; r < plan.world_size; ++r) {
        CHECK(rank_counts[r] == plan.rank_expert_counts[r]);
    }
}

void test_ep_disjoint_planner_production_compact_and_ultra() {
    constexpr uint32_t kLayers  = 28u;
    constexpr uint32_t kExperts = 128u; // 28 x 128 = 3,584 experts
    constexpr uint64_t kTrunkBytes = GiB(4.95);

    // 1. Compact (~35.6 GiB total: 4.95 GiB trunk + 30.70 GiB experts) on 2x 24 GiB GPUs
    {
        std::vector<StrataExpertEntryV11> entries;
        std::vector<StrpProfileRecord>    strp;
        make_production_pack_metadata(kLayers, kExperts, GiB(30.70), 1.0, entries, strp);

        const auto plan = EpDisjointPlanner::plan_ep_cluster(
            2u, GiB(24.0), kTrunkBytes, GiB(1.5), entries, strp
        );
        verify_disjoint_plan_invariants(plan, kLayers, kExperts);
        CHECK(plan.zero_pcie_miss_all_vram);
        CHECK(plan.fits_100pct_vram);
        CHECK(plan.vram_resident_expert_count() == 3584u);
        CHECK(plan.host_spill_expert_count() == 0u);
        CHECK(plan.max_strp_heat_skew_pct < 2.0);
        CHECK(plan.max_byte_skew_pct < 2.0);
        for (uint32_t r = 0u; r < 2u; ++r) {
            CHECK(plan.rank_total_vram_used_bytes[r] <= GiB(24.0));
        }
        std::printf("  [Planner Compact EP-2 2x24GB] %s\n", plan.to_summary().c_str());
    }

    // 2. Ultra (~47.22 GiB total: 4.95 GiB trunk + 42.20 GiB experts) on 2x 32 GiB GPUs
    {
        std::vector<StrataExpertEntryV11> entries;
        std::vector<StrpProfileRecord>    strp;
        make_production_pack_metadata(kLayers, kExperts, GiB(42.20), 1.05, entries, strp);

        const auto plan_2x32 = EpDisjointPlanner::plan_ep_cluster(
            2u, GiB(32.0), kTrunkBytes, GiB(2.0), entries, strp
        );
        verify_disjoint_plan_invariants(plan_2x32, kLayers, kExperts);
        CHECK(plan_2x32.zero_pcie_miss_all_vram);
        CHECK(plan_2x32.fits_100pct_vram);
        CHECK(plan_2x32.vram_resident_expert_count() == 3584u);
        CHECK(plan_2x32.host_spill_expert_count() == 0u);
        CHECK(plan_2x32.max_strp_heat_skew_pct < 2.0);
        for (uint32_t r = 0u; r < 2u; ++r) {
            CHECK(plan_2x32.rank_total_vram_used_bytes[r] <= GiB(32.0));
        }
        std::printf("  [Planner Ultra   EP-2 2x32GB] %s\n", plan_2x32.to_summary().c_str());

        // 3. Ultra on 4x 16 GiB GPUs (tight fit: 4.95 GiB trunk + 10.55 GiB experts/card + 384 MiB KV <= 16 GiB!)
        const auto plan_4x16 = EpDisjointPlanner::plan_ep_cluster(
            4u, GiB(16.0), kTrunkBytes, MiB(384.0), entries, strp
        );
        verify_disjoint_plan_invariants(plan_4x16, kLayers, kExperts);
        CHECK(plan_4x16.zero_pcie_miss_all_vram);
        CHECK(plan_4x16.fits_100pct_vram);
        CHECK(plan_4x16.vram_resident_expert_count() == 3584u);
        CHECK(plan_4x16.host_spill_expert_count() == 0u);
        CHECK(plan_4x16.max_strp_heat_skew_pct < 2.0);
        CHECK(plan_4x16.max_byte_skew_pct < 2.0);
        for (uint32_t r = 0u; r < 4u; ++r) {
            CHECK(plan_4x16.rank_total_vram_used_bytes[r] <= GiB(16.0));
        }
        std::printf("  [Planner Ultra   EP-4 4x16GB] %s\n", plan_4x16.to_summary().c_str());

        // 4. Absent STRP fallback (zeroed aux1 & empty STRP vector -> falls back to body_bytes/uniform)
        auto entries_no_strp = entries;
        for (auto& ent : entries_no_strp) {
            ent.aux1 = 0u;
        }
        const auto plan_no_strp = EpDisjointPlanner::plan_ep_cluster(
            4u, GiB(16.0), kTrunkBytes, MiB(256.0), entries_no_strp, {}
        );
        verify_disjoint_plan_invariants(plan_no_strp, kLayers, kExperts);
        CHECK(plan_no_strp.zero_pcie_miss_all_vram);
        CHECK(plan_no_strp.max_byte_skew_pct < 2.0);

        // 5. Partial VRAM spill detection (4x 12 GiB cannot fit 42.20 GiB experts + 4.95 GiB trunk)
        const auto plan_spill = EpDisjointPlanner::plan_ep_cluster(
            4u, GiB(12.0), kTrunkBytes, MiB(512.0), entries, strp
        );
        verify_disjoint_plan_invariants(plan_spill, kLayers, kExperts);
        CHECK(!plan_spill.zero_pcie_miss_all_vram);
        CHECK(plan_spill.host_spill_expert_count() > 0u);
        CHECK(plan_spill.vram_resident_expert_count() + plan_spill.host_spill_expert_count() == 3584u);
    }
}

QuantizedMatrix make_encoded_matrix(
    uint32_t       rows,
    uint32_t       cols,
    uint8_t        code_id,
    float          std_dev,
    std::mt19937&  rng,
    const uint8_t  e8p_tab[256][8]
) {
    std::normal_distribution<float> nd(0.0f, std_dev);
    QuantizedMatrix m;
    m.rows    = rows;
    m.cols    = cols;
    m.code_id = code_id;
    m.storage.resize(encoded_matrix_bytes(rows, cols, code_id));

    // Encode a bank of up to 32 distinct rows via `encode_matrix` and permute
    // encoded superblocks across remaining rows when `rows > 32` so fixture
    // generation stays fast while every block is 100% genuine codec payload.
    const uint32_t seed_rows = (code_id == CODEC_S2_E8P && rows > 16u)
                             ? 16u
                             : ((rows > 64u && code_id != CODEC_BF16 && code_id != CODEC_F32 && code_id != CODEC_MXFP4) ? 64u : rows);
    std::vector<float> buf(static_cast<size_t>(seed_rows) * cols);
    for (float& x : buf) {
        x = nd(rng);
    }

    if (seed_rows == rows) {
        CHECK(encode_matrix(buf.data(), rows, cols, code_id, m.storage.data(), e8p_tab));
        return m;
    }

    std::vector<uint8_t> bank(encoded_matrix_bytes(seed_rows, cols, code_id));
    CHECK(encode_matrix(buf.data(), seed_rows, cols, code_id, bank.data(), e8p_tab));

    const uint32_t bs   = codec_bytes_per_256(code_id);
    const uint32_t n_sb = cols / kSuperblockWeights;
    const size_t   row_bytes = static_cast<size_t>(n_sb) * bs;
    std::memcpy(m.storage.data(), bank.data(), static_cast<size_t>(seed_rows) * row_bytes);
    for (uint32_t r = seed_rows; r < rows; ++r) {
        const uint32_t src_r = r % seed_rows;
        uint8_t*       dst_r = m.storage.data() + static_cast<size_t>(r) * row_bytes;
        const uint8_t* src_row = bank.data() + static_cast<size_t>(src_r) * row_bytes;
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            const uint32_t src_sb = (sb + (r / seed_rows)) % n_sb;
            std::memcpy(dst_r + static_cast<size_t>(sb) * bs, src_row + static_cast<size_t>(src_sb) * bs, bs);
        }
    }
    return m;
}

void build_moe_fixture(
    const ModelConfig&               cfg,
    const std::vector<uint8_t>&      layer_codecs,
    uint64_t                         seed,
    const uint8_t                    e8p_tab[256][8],
    std::vector<MoeLayerParams>&     out_layers,
    std::vector<StrataExpertEntryV11>& out_entries,
    std::vector<StrpProfileRecord>&  out_strp
) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<float> nd(0.0f, 0.08f);

    out_layers.clear();
    out_layers.resize(cfg.n_moe_layers);
    out_entries.clear();
    out_strp.clear();

    const float inv_sq_dim = 1.0f / std::sqrt(static_cast<float>(cfg.dim));
    const float inv_sq_lat = 1.0f / std::sqrt(static_cast<float>(cfg.latent_dim));
    const float inv_sq_exp = 1.0f / std::sqrt(static_cast<float>(cfg.expert_hidden_dim));
    const float inv_sq_sh  = 1.0f / std::sqrt(static_cast<float>(cfg.shared_hidden_dim));

    uint64_t body_off = 0ull;
    for (uint32_t m = 0u; m < cfg.n_moe_layers; ++m) {
        const uint8_t code = layer_codecs[m % layer_codecs.size()];
        auto& ml = out_layers[m];
        ml.sc_pre_norm.assign(cfg.dim, 1.0f);
        ml.gate = make_encoded_matrix(cfg.n_experts, cfg.dim, CODEC_BF16, 0.12f * inv_sq_dim, rng, e8p_tab);
        ml.router_biases.resize(cfg.n_experts);
        for (float& b : ml.router_biases) {
            b = 0.05f * nd(rng);
        }
        ml.down_proj = make_encoded_matrix(cfg.latent_dim, cfg.dim, CODEC_BF16, 0.20f * inv_sq_dim, rng, e8p_tab);
        ml.up_proj   = make_encoded_matrix(cfg.dim, cfg.latent_dim, CODEC_BF16, 0.25f * inv_sq_lat, rng, e8p_tab);
        ml.shared_w1 = make_encoded_matrix(cfg.shared_hidden_dim, cfg.dim, code, 0.22f * inv_sq_dim, rng, e8p_tab);
        ml.shared_w2 = make_encoded_matrix(cfg.dim, cfg.shared_hidden_dim, code, 0.25f * inv_sq_sh, rng, e8p_tab);

        ml.expert_entries.resize(cfg.n_experts);
        ml.expert_w1.resize(cfg.n_experts);
        ml.expert_w2.resize(cfg.n_experts);

        for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
            ml.expert_w1[e] = make_encoded_matrix(cfg.expert_hidden_dim, cfg.latent_dim, code, 0.25f * inv_sq_lat, rng, e8p_tab);
            ml.expert_w2[e] = make_encoded_matrix(cfg.latent_dim, cfg.expert_hidden_dim, code, 0.25f * inv_sq_exp, rng, e8p_tab);

            const uint32_t w1_b = static_cast<uint32_t>(ml.expert_w1[e].storage.size());
            const uint32_t w2_b = static_cast<uint32_t>(ml.expert_w2[e].storage.size());
            const uint32_t w2_off = static_cast<uint32_t>(align_up_u64(w1_b, kTensorAlignBytes));
            const uint32_t slab_b = static_cast<uint32_t>(align_up_u64(w2_off + w2_b, kPageAlignBytes));

            const float phit = 1.0f / static_cast<float>(1u + ((e + m * 3u) % cfg.n_experts));
            StrataExpertEntryV11 ent{};
            ent.expert_id   = static_cast<uint16_t>(e);
            ent.w1_code_id  = code;
            ent.w2_code_id  = code;
            ent.cluster_id  = static_cast<uint16_t>(slab_b / kPageAlignBytes);
            ent.flags       = ((e % 2u == 0u) && (cfg.expert_hidden_dim >= 128u)) ? 0x02u : 0x00u;
            ent.body_offset = body_off;
            ent.body_bytes  = slab_b;
            ent.w2_offset   = w2_off;
            ent.aux0        = m;
            ent.aux1        = std::bit_cast<uint32_t>(phit);

            ml.expert_entries[e] = ent;
            ml.expert_w2[e].fwht128 = ent.w2_fwht128();
            out_entries.push_back(ent);
            out_strp.push_back(StrpProfileRecord{static_cast<uint16_t>(m), static_cast<uint16_t>(e), phit, phit, slab_b});
            body_off += slab_b;
        }
    }
}

float max_abs_diff_vec(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    CHECK(a.size() == b.size());
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

void make_inputs(uint32_t M, uint32_t dim, uint32_t seed, std::vector<float>& x_sc, std::vector<float>& x_sh) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    x_sc.resize(static_cast<size_t>(M) * dim);
    x_sh.resize(static_cast<size_t>(M) * dim);
    for (float& v : x_sc) v = nd(rng);
    for (float& v : x_sh) v = nd(rng);
    for (uint32_t m = 0u; m < M; ++m) {
        rmsnorm_row(x_sc.data() + static_cast<size_t>(m) * dim, nullptr, x_sc.data() + static_cast<size_t>(m) * dim, dim, 1e-5f);
        rmsnorm_row(x_sh.data() + static_cast<size_t>(m) * dim, nullptr, x_sh.data() + static_cast<size_t>(m) * dim, dim, 1e-5f);
    }
}

void test_28layer_ep1_ep2_ep4_parity_and_bandwidth(const uint8_t e8p_tab[256][8]) {
    ModelConfig cfg{};
    cfg.dim               = 3072u;
    cfg.latent_dim        = 768u;
    cfg.n_moe_layers      = 28u;
    cfg.n_experts         = 16u;
    cfg.experts_top_k     = 10u;
    cfg.expert_hidden_dim = 256u;
    cfg.shared_hidden_dim = 1024u; // 1024 / 4 = 256 (256-superblock aligned across EP-1/2/4!)

    const std::vector<uint8_t> all6 = {
        CODEC_MXFP4, CODEC_S2_E8P, CODEC_S3_K, CODEC_S4_K, CODEC_S6_K, CODEC_S8_K
    };
    std::vector<MoeLayerParams>       moe_layers;
    std::vector<StrataExpertEntryV11> entries;
    std::vector<StrpProfileRecord>    strp;
    build_moe_fixture(cfg, all6, 20261218ull, e8p_tab, moe_layers, entries, strp);

    const EpClusterPlan plan1 = EpDisjointPlanner::plan_ep_cluster(cfg, 1u, GiB(64.0), GiB(1.0), GiB(1.0), entries, strp);
    const EpClusterPlan plan2 = EpDisjointPlanner::plan_ep_cluster(cfg, 2u, GiB(32.0), GiB(1.0), GiB(1.0), entries, strp);
    const EpClusterPlan plan4 = EpDisjointPlanner::plan_ep_cluster(cfg, 4u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);
    CHECK(plan1.zero_pcie_miss_all_vram);
    CHECK(plan2.zero_pcie_miss_all_vram);
    CHECK(plan4.zero_pcie_miss_all_vram);

    const uint32_t batch_sizes[] = {1u, 8u, 32u};
    for (uint32_t M : batch_sizes) {
        std::vector<float> x_sc, x_sh;
        make_inputs(M, cfg.dim, 1000u + M, x_sc, x_sh);

        std::vector<float> u_ep1(static_cast<size_t>(M) * cfg.dim, 0.0f);
        std::vector<float> u_ep2_fp32(u_ep1.size(), 0.0f);
        std::vector<float> u_ep4_fp32(u_ep1.size(), 0.0f);
        std::vector<float> u_ep2_bf16(u_ep1.size(), 0.0f);
        std::vector<float> u_ep4_bf16(u_ep1.size(), 0.0f);
        std::vector<float> u_ep4_bf16_repeat(u_ep1.size(), 0.0f);

        std::string err;

        // EP-1 baseline
        {
            EpShortcutMoEExecutor exec1;
            EpTransportOptions to1{};
            to1.world_size       = 1u;
            to1.max_rows         = 64u;
            to1.transport_kind   = TransportKind::SimInProcess;
            to1.latent_precision = TransportPrecision::Fp32;
            to1.shared_precision = TransportPrecision::Fp32;
            CHECK(exec1.init(cfg, moe_layers, plan1, to1, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
            CHECK(exec1.forward_all_moe_layers(x_sc.data(), x_sh.data(), u_ep1.data(), M, nullptr, nullptr, &err));
            CHECK(exec1.telemetry().total_layer_calls == 28u);
            CHECK(exec1.telemetry().bytes_transferred_latent == 0ull);
        }

        // EP-2 & EP-4 in FP32 transport (`max_abs_diff < 1e-5f`)
        for (uint32_t W : {2u, 4u}) {
            const EpClusterPlan& pl = (W == 2u) ? plan2 : plan4;
            std::vector<float>& out = (W == 2u) ? u_ep2_fp32 : u_ep4_fp32;

            EpShortcutMoEExecutor exec;
            EpTransportOptions to{};
            to.world_size       = W;
            to.max_rows         = 64u;
            to.transport_kind   = TransportKind::SimInProcess;
            to.latent_precision = TransportPrecision::Fp32;
            to.shared_precision = TransportPrecision::Fp32;
            CHECK(exec.init(cfg, moe_layers, pl, to, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
            CHECK(exec.forward_all_moe_layers(x_sc.data(), x_sh.data(), out.data(), M, nullptr, nullptr, &err));
            CHECK(exec.telemetry().total_layer_calls == 28u);
            CHECK(exec.telemetry().zero_pcie_miss_all_vram);
            CHECK(exec.telemetry().total_host_miss_dispatches == 0ull);

            // Verify SharedExpert sharding scales linearly (`1 / W` per rank)
            for (uint32_t p = 0u; p < W; ++p) {
                CHECK(exec.telemetry().per_rank_shared_weight_bytes[p] * W == exec.telemetry().total_shared_weight_bytes);
            }
        }
        const float diff_ep2_fp32 = max_abs_diff_vec(u_ep1, u_ep2_fp32);
        const float diff_ep4_fp32 = max_abs_diff_vec(u_ep1, u_ep4_fp32);
        CHECK(diff_ep2_fp32 < 1e-5f);
        CHECK(diff_ep4_fp32 < 1e-5f);

        // EP-2 & EP-4 in compressed `1.5 KiB/row` BF16 latent transport (`< 2e-3f` and <= 0.26x full-dim FP32!)
        for (uint32_t W : {2u, 4u}) {
            const EpClusterPlan& pl = (W == 2u) ? plan2 : plan4;
            std::vector<float>& out = (W == 2u) ? u_ep2_bf16 : u_ep4_bf16;

            EpShortcutMoEExecutor exec;
            EpTransportOptions to{};
            to.world_size       = W;
            to.max_rows         = 64u;
            to.transport_kind   = TransportKind::SimInProcess;
            to.latent_precision = TransportPrecision::Bf16;
            to.shared_precision = TransportPrecision::Fp32;
            CHECK(exec.init(cfg, moe_layers, pl, to, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));

            std::vector<EpLayerMetrics> per_layer;
            CHECK(exec.forward_all_moe_layers(x_sc.data(), x_sh.data(), out.data(), M, nullptr, &per_layer, &err));
            CHECK(per_layer.size() == 28u);

            const uint64_t single_layer_bound = static_cast<uint64_t>(0.26 * static_cast<double>(M * 3072u * 4u * W));
            for (const auto& lm : per_layer) {
                CHECK(lm.bytes_transferred_latent <= single_layer_bound);
                CHECK(lm.compression_ratio_vs_full_dim >= 4.0);
                for (uint32_t p = 0u; p < W; ++p) {
                    CHECK(lm.per_rank_shared_cols[p] == cfg.shared_hidden_dim / W);
                }
            }

            const uint64_t total_bound = 28ull * single_layer_bound;
            CHECK(exec.telemetry().bytes_transferred_latent <= total_bound);
            CHECK(exec.telemetry().compression_ratio_vs_full_dim >= 4.0);

            if (W == 4u) {
                // Repeat run must be 100% bitwise deterministic!
                CHECK(exec.forward_all_moe_layers(x_sc.data(), x_sh.data(), u_ep4_bf16_repeat.data(), M, nullptr, nullptr, &err));
                CHECK(std::memcmp(u_ep4_bf16.data(), u_ep4_bf16_repeat.data(), u_ep4_bf16.size() * sizeof(float)) == 0);
            }
        }

        const float diff_ep2_bf16 = max_abs_diff_vec(u_ep1, u_ep2_bf16);
        const float diff_ep4_bf16 = max_abs_diff_vec(u_ep1, u_ep4_bf16);
        CHECK(diff_ep2_bf16 < 2e-3f);
        CHECK(diff_ep4_bf16 < 2e-3f);

        std::printf(
            "  [28-Layer Mixed-6-Codecs M=%2u] FP32 diff(EP2=%.2e, EP4=%.2e) | BF16 diff(EP2=%.2e, EP4=%.2e)\n",
            M, diff_ep2_fp32, diff_ep4_fp32, diff_ep2_bf16, diff_ep4_bf16
        );
    }
}

void test_all_6_codecs_matrix_parity(const uint8_t e8p_tab[256][8]) {
    const uint8_t codecs[6] = {
        CODEC_MXFP4, CODEC_S2_E8P, CODEC_S3_K, CODEC_S4_K, CODEC_S6_K, CODEC_S8_K
    };
    const uint32_t batch_sizes[3] = {1u, 8u, 32u};

    ModelConfig cfg{};
    cfg.dim               = 3072u;
    cfg.latent_dim        = 768u;
    cfg.n_moe_layers      = 1u;
    cfg.n_experts         = 16u;
    cfg.experts_top_k     = 10u;
    cfg.expert_hidden_dim = 256u;
    cfg.shared_hidden_dim = 1024u;

    for (uint8_t code : codecs) {
        std::vector<MoeLayerParams>       moe_layers;
        std::vector<StrataExpertEntryV11> entries;
        std::vector<StrpProfileRecord>    strp;
        build_moe_fixture(cfg, {code}, 77700ull + code, e8p_tab, moe_layers, entries, strp);

        const EpClusterPlan plan1 = EpDisjointPlanner::plan_ep_cluster(cfg, 1u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);
        const EpClusterPlan plan2 = EpDisjointPlanner::plan_ep_cluster(cfg, 2u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);
        const EpClusterPlan plan4 = EpDisjointPlanner::plan_ep_cluster(cfg, 4u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);

        for (uint32_t M : batch_sizes) {
            std::vector<float> x_sc, x_sh;
            make_inputs(M, cfg.dim, 5000u + code * 100u + M, x_sc, x_sh);

            std::vector<float> u1(static_cast<size_t>(M) * cfg.dim, 0.0f);
            std::string err;

            EpShortcutMoEExecutor e1;
            EpTransportOptions t1{};
            t1.world_size       = 1u;
            t1.max_rows         = 64u;
            t1.latent_precision = TransportPrecision::Fp32;
            t1.shared_precision = TransportPrecision::Fp32;
            CHECK(e1.init(cfg, moe_layers, plan1, t1, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
            CHECK(e1.forward_layer(0u, x_sc.data(), x_sh.data(), u1.data(), M, nullptr, nullptr, &err));

            for (uint32_t W : {2u, 4u}) {
                const EpClusterPlan& pl = (W == 2u) ? plan2 : plan4;
                std::vector<float> u_fp32(u1.size(), 0.0f), u_bf16(u1.size(), 0.0f);

                EpShortcutMoEExecutor e_fp32, e_bf16;
                EpTransportOptions t_fp32{}, t_bf16{};
                t_fp32.world_size       = W;
                t_fp32.max_rows         = 64u;
                t_fp32.latent_precision = TransportPrecision::Fp32;
                t_fp32.shared_precision = TransportPrecision::Fp32;

                t_bf16.world_size       = W;
                t_bf16.max_rows         = 64u;
                t_bf16.latent_precision = TransportPrecision::Bf16;
                t_bf16.shared_precision = TransportPrecision::Fp32;

                EpLayerMetrics m_fp32{}, m_bf16{};
                CHECK(e_fp32.init(cfg, moe_layers, pl, t_fp32, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
                CHECK(e_bf16.init(cfg, moe_layers, pl, t_bf16, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));

                CHECK(e_fp32.forward_layer(0u, x_sc.data(), x_sh.data(), u_fp32.data(), M, nullptr, &m_fp32, &err));
                CHECK(e_bf16.forward_layer(0u, x_sc.data(), x_sh.data(), u_bf16.data(), M, nullptr, &m_bf16, &err));

                const float d_fp32 = max_abs_diff_vec(u1, u_fp32);
                const float d_bf16 = max_abs_diff_vec(u1, u_bf16);
                CHECK(d_fp32 < 1e-5f);
                CHECK(d_bf16 < 2e-3f);

                const uint64_t bound = static_cast<uint64_t>(0.26 * static_cast<double>(M * 3072u * 4u * W));
                CHECK(m_bf16.bytes_transferred_latent <= bound);
                CHECK(m_bf16.compression_ratio_vs_full_dim >= 4.0);
            }
        }
        std::printf("  [Codec %-6s] EP-1 == EP-2 == EP-4 passed across M={1, 8, 32}\n", codec_name(code));
    }
}

void test_transport_backends_bitmap_skip_and_m64(const uint8_t e8p_tab[256][8]) {
    ModelConfig cfg{};
    cfg.dim               = 3072u;
    cfg.latent_dim        = 768u;
    cfg.n_moe_layers      = 1u;
    cfg.n_experts         = 16u;
    cfg.experts_top_k     = 2u; // Sparse top-k so EP-4 skips unhit ranks via routing bitmap!
    cfg.expert_hidden_dim = 256u;
    cfg.shared_hidden_dim = 1024u;

    std::vector<MoeLayerParams>       moe_layers;
    std::vector<StrataExpertEntryV11> entries;
    std::vector<StrpProfileRecord>    strp;
    build_moe_fixture(cfg, {CODEC_MXFP4}, 99123ull, e8p_tab, moe_layers, entries, strp);

    const EpClusterPlan plan1 = EpDisjointPlanner::plan_ep_cluster(cfg, 1u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);
    const EpClusterPlan plan4 = EpDisjointPlanner::plan_ep_cluster(cfg, 4u, GiB(16.0), GiB(1.0), GiB(1.0), entries, strp);

    // 1. Verify all 3 TransportKind backends produce bitwise-identical output on M = 64 (`C8` max verify rows)
    std::vector<float> x_sc, x_sh;
    make_inputs(64u, cfg.dim, 8888u, x_sc, x_sh);
    std::vector<float> u_ref(64u * cfg.dim, 0.0f);
    std::vector<float> u_sim(64u * cfg.dim, 0.0f);
    std::vector<float> u_pin(64u * cfg.dim, 0.0f);
    std::vector<float> u_p2p(64u * cfg.dim, 0.0f);

    std::string err;
    {
        EpShortcutMoEExecutor e1;
        EpTransportOptions t1{};
        t1.world_size = 1u;
        t1.max_rows   = 64u;
        t1.latent_precision = TransportPrecision::Fp32;
        CHECK(e1.init(cfg, moe_layers, plan1, t1, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
        CHECK(e1.forward_layer(0u, x_sc.data(), x_sh.data(), u_ref.data(), 64u, nullptr, nullptr, &err));
    }

    auto run_backend = [&](TransportKind kind, std::vector<float>& out, EpLayerMetrics& metrics) {
        EpShortcutMoEExecutor ex;
        EpTransportOptions to{};
        to.world_size       = 4u;
        to.max_rows         = 64u;
        to.transport_kind   = kind;
        to.latent_precision = TransportPrecision::Bf16;
        to.shared_precision = TransportPrecision::Fp32;
        CHECK(ex.init(cfg, moe_layers, plan4, to, reinterpret_cast<const uint8_t*>(e8p_tab), nullptr, &err));
        if (kind == TransportKind::HostPinnedRing) {
            CHECK(ex.transport().pinned_ring_bytes() > 0ull);
        } else if (kind == TransportKind::NvlinkOrPcieP2P) {
            CHECK(ex.transport().p2p_peer_access_enabled(0u, 3u));
        }
        CHECK(ex.forward_layer(0u, x_sc.data(), x_sh.data(), out.data(), 64u, nullptr, &metrics, &err));
    };

    EpLayerMetrics m_sim{}, m_pin{}, m_p2p{};
    run_backend(TransportKind::SimInProcess, u_sim, m_sim);
    run_backend(TransportKind::HostPinnedRing, u_pin, m_pin);
    run_backend(TransportKind::NvlinkOrPcieP2P, u_p2p, m_p2p);

    CHECK(std::memcmp(u_sim.data(), u_pin.data(), u_sim.size() * sizeof(float)) == 0);
    CHECK(std::memcmp(u_sim.data(), u_p2p.data(), u_sim.size() * sizeof(float)) == 0);
    CHECK(max_abs_diff_vec(u_ref, u_sim) < 2e-3f);
    CHECK(m_sim.skipped_rank_row_transmissions > 0u);
    CHECK(m_sim.bytes_transferred_latent < 64ull * 768ull * 2ull * 2ull * 4ull); // Strictly less than full 4-rank due to bitmap skip!

    // 2. Direct compact routing bitmap unit verification
    std::vector<int32_t> fake_topk = {
        // Row 0 hits only owner(0) and owner(1); Row 1 hits only owner(0)
        0, 0,
        0, 0
    };
    // Find an expert owned by rank 0 and an expert owned by rank 1
    int32_t exp_r0 = -1, exp_r1 = -1;
    for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
        if (plan4.owner_of(0u, e) == 0u && exp_r0 < 0) exp_r0 = static_cast<int32_t>(e);
        if (plan4.owner_of(0u, e) == 1u && exp_r1 < 0) exp_r1 = static_cast<int32_t>(e);
    }
    CHECK(exp_r0 >= 0 && exp_r1 >= 0);
    fake_topk = {exp_r0, exp_r1, exp_r0, exp_r0};
    std::vector<uint8_t> packed_bmp, row_masks;
    LatentEpTransport::build_routing_bitmap(2u, 2u, fake_topk.data(), nullptr, 0u, plan4, 4u, packed_bmp, row_masks);
    CHECK(packed_bmp.size() == 1u); // 2 rows * 4 bits = 1 byte!
    CHECK(LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 0u, 0u, 4u));
    CHECK(LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 0u, 1u, 4u));
    CHECK(!LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 0u, 2u, 4u));
    CHECK(!LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 0u, 3u, 4u));
    CHECK(LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 1u, 0u, 4u));
    CHECK(!LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 1u, 1u, 4u));
    CHECK(!LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 1u, 2u, 4u));
    CHECK(!LatentEpTransport::query_routing_bitmap(packed_bmp.data(), 1u, 3u, 4u));

    std::printf("  [Backends + M=64 + Bitmap Skip] SimInProcess == HostPinnedRing == NvlinkOrPcieP2P (skipped=%u)\n",
                m_sim.skipped_rank_row_transmissions);
}

} // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();

    alignas(64) uint8_t e8p_tab[256][8]{};
    fill_canonical_e8p_table(e8p_tab);

    std::printf("Running Tier 3 Multi-GPU EP tests...\n");
    test_ep_disjoint_planner_production_compact_and_ultra();
    test_28layer_ep1_ep2_ep4_parity_and_bandwidth(e8p_tab);
    test_all_6_codecs_matrix_parity(e8p_tab);
    test_transport_backends_bitmap_skip_and_m64(e8p_tab);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("PASS: test_tier3_ep_multigpu (%.1f ms)\n", ms);
    return 0;
}
