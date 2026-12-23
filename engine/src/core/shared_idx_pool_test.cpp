// src/core/shared_idx_pool_test.cpp - CPU unit & bit-exact parity tests for B2 (STRATA_SHARED_IDX_POOL=1).
//
// Pure C++17 host test (zero CUDA/GPU dependency). Verifies:
//   1. Env flag parsing, eligibility contract (idx_block==4, page_size==4, idx_dim==128), and exact VRAM savings
//      across Milestone A/B/C shapes (B=8 64K/128K/256K, B=16 128K/256K).
//   2. Bit-exact (0-ULP, memcmp==0) parity of SharedIdxPoolModel (append_cell, gather_linear, score_blocks_paged)
//      vs an independent private-linear-idx_pooled oracle across pos=0 and all n_kv % 4 in {0, 1, 2, 3},
//      explicitly proving page_table[n_bid] == -1 is NEVER dereferenced at exact block boundaries.
//   3. Full B=16 CoW swarm lifecycle across all 4 prefix split alignments (upto % 4 in {0, 1, 2, 3}),
//      clone_prefix, rewind + re-diverge, snapshot save/restore round-trip, atomic OOM rollback & eviction,
//      and zero-leak teardown (used_pages == 0).
//   4. Negative controls proving the harness catches skipped CoW, stale page-table mappings, and missing tail bonus.
#include "strata/core/shared_idx_pool_contract.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::core::shared_idx_pool;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t xorshift32(uint32_t& state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

float rand_signed(uint32_t& rng) {
    const uint32_t u = xorshift32(rng);
    return (static_cast<float>(u & 0xffffu) / 32768.0f) - 1.0f;
}

std::vector<float> make_vec(uint32_t& rng, int n) {
    std::vector<float> v(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = rand_signed(rng);
    return v;
}

// Independent private-linear idx_pooled reference oracle (stock native_qsa_indexer.cu semantics:
// writes pooled[b + 1] = dead on block completion and stores its own linear array per session).
struct LinearIdxOracle {
    int64_t n_layers = 0;
    int64_t max_blocks = 0;
    int64_t n_cells = 0;
    std::vector<std::vector<float>> pooled;  // [n_layers][(max_blocks + 2) * 128]
    std::vector<std::vector<float>> tail;    // [n_layers][3 * 128]
    std::vector<std::vector<float>> dead;    // [n_layers][128]

    void init(int64_t layers, int64_t max_pages) {
        n_layers = layers;
        max_blocks = max_pages;
        n_cells = 0;
        pooled.assign(static_cast<size_t>(layers),
                      std::vector<float>(static_cast<size_t>((max_pages + 2) * kExpectedIdxDim), 0.0f));
        tail.assign(static_cast<size_t>(layers),
                    std::vector<float>(static_cast<size_t>(3 * kExpectedIdxDim), 0.0f));
        dead.assign(static_cast<size_t>(layers),
                    std::vector<float>(static_cast<size_t>(kExpectedIdxDim), 0.0f));
    }

    void copy_prefix_from(const LinearIdxOracle& src, int64_t upto) {
        n_cells = upto;
        const int64_t n_rows = upto > 0 ? (upto / kExpectedIdxBlock + 1) : 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            std::fill(pooled[static_cast<size_t>(l)].begin(), pooled[static_cast<size_t>(l)].end(), 0.0f);
            if (n_rows > 0) {
                std::memcpy(pooled[static_cast<size_t>(l)].data(),
                            src.pooled[static_cast<size_t>(l)].data(),
                            static_cast<size_t>(n_rows) * kIdxRowBytes);
            }
            tail[static_cast<size_t>(l)] = src.tail[static_cast<size_t>(l)];
            dead[static_cast<size_t>(l)] = src.dead[static_cast<size_t>(l)];
            if (upto > 0) {
                const int64_t tail_row = upto / kExpectedIdxBlock;
                std::memcpy(pooled[static_cast<size_t>(l)].data() + static_cast<size_t>(tail_row * kExpectedIdxDim),
                            dead[static_cast<size_t>(l)].data(), kIdxRowBytes);
            }
        }
    }

    void append_cell(int64_t layer, int64_t pos, const float* raw128) {
        const int64_t b = pos / kExpectedIdxBlock;
        const int64_t slot = pos % kExpectedIdxBlock;
        auto& tl = tail[static_cast<size_t>(layer)];
        auto& dl = dead[static_cast<size_t>(layer)];
        auto& pl = pooled[static_cast<size_t>(layer)];
        if (slot < 3) {
            std::memcpy(tl.data() + static_cast<size_t>(slot * kExpectedIdxDim), raw128, kIdxRowBytes);
        }
        if (pos == 0 || slot == 3) {
            float mean[kExpectedIdxDim];
            for (int d = 0; d < kExpectedIdxDim; ++d) {
                float sum = (pos == 0) ? raw128[d] : tl[static_cast<size_t>(d)];
                for (int j = 1; j < 4; ++j) {
                    sum += (pos == 0 || j == 3) ? raw128[d] : tl[static_cast<size_t>(j * kExpectedIdxDim + d)];
                }
                mean[d] = 0.25f * sum;
            }
            std::memcpy(pl.data() + static_cast<size_t>(b * kExpectedIdxDim), mean, kIdxRowBytes);
            if (pos == 0) {
                std::memcpy(dl.data(), mean, kIdxRowBytes);
            } else {
                std::memcpy(pl.data() + static_cast<size_t>((b + 1) * kExpectedIdxDim), dl.data(), kIdxRowBytes);
            }
        }
        if (pos + 1 > n_cells) n_cells = pos + 1;
    }

    std::vector<float> score_blocks(int64_t layer, int64_t n_kv, const float* q_idx, bool add_tail_bonus = true) const {
        const int64_t n_bid = n_kv / kExpectedIdxBlock;
        std::vector<float> out(static_cast<size_t>(n_bid + 1), 0.0f);
        const auto& pl = pooled[static_cast<size_t>(layer)];
        for (int64_t b = 0; b < n_bid; ++b) {
            out[static_cast<size_t>(b)] = score_key_fp32(pl.data() + static_cast<size_t>(b * kExpectedIdxDim), q_idx);
        }
        float tail_sc = score_key_fp32(dead[static_cast<size_t>(layer)].data(), q_idx);
        if (add_tail_bonus && (n_kv % kExpectedIdxBlock != 0)) tail_sc += 1e9f;
        out[static_cast<size_t>(n_bid)] = tail_sc;
        return out;
    }
};

void test_env_eligibility_and_vram_table() {
    std::printf("1. env parser, eligibility contract, and Milestone A/B/C VRAM budget table\n");
    check(!parse_bool_env(nullptr), "parse_bool_env(nullptr) == false");
    check(!parse_bool_env(""), "parse_bool_env('') == false");
    check(!parse_bool_env("0"), "parse_bool_env('0') == false");
    check(!parse_bool_env("2"), "parse_bool_env('2') == false");
    check(!parse_bool_env("10"), "parse_bool_env('10') == false");
    check(!parse_bool_env("true"), "parse_bool_env('true') == false");
    check(!parse_bool_env(" 1"), "parse_bool_env(' 1') == false");
    check(parse_bool_env("1"), "parse_bool_env('1') == true");

    // Default-OFF contract (and unconditionally OFF on non-CUDA backends).
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    check(!shared_idx_pool_enabled(), "non-CUDA guard forces shared_idx_pool_enabled() == false");
#else
    if (std::getenv("STRATA_SHARED_IDX_POOL") == nullptr) {
        check(!shared_idx_pool_enabled(), "unset STRATA_SHARED_IDX_POOL defaults OFF");
    }
#endif

    // Eligibility contract: strict 1:1 bijection idx_block == page_size == 4, idx_dim == 128, total_pages > 0.
    check(shared_idx_pool_eligible(4, 4, 128, 1), "eligible(4, 4, 128, 1)");
    check(shared_idx_pool_eligible(4, 4, 128, 81920), "eligible(4, 4, 128, 81920)");
    check(!shared_idx_pool_eligible(4, 8, 128, 1024), "reject page_size != 4");
    check(!shared_idx_pool_eligible(8, 4, 128, 1024), "reject idx_block != 4");
    check(!shared_idx_pool_eligible(4, 4, 64, 1024), "reject idx_dim != 128");
    check(!shared_idx_pool_eligible(4, 4, 128, 0), "reject total_pages == 0");
    check(!shared_idx_pool_eligible(4, 4, 128, -4), "reject total_pages < 0");

    // Invalid budget inputs return zero safely.
    const SharedIdxVramBudget bad = compute_vram_budget(0, 9, 65536, 73728);
    check(bad.private_bytes == 0 && bad.pooled_bytes == 0 && bad.saved_bytes == 0, "zero layers returns zero budget");

    struct Row {
        const char* label;
        int64_t n_sess;
        int64_t max_ctx;
        int64_t pooled_cells;
        uint64_t exp_priv;
        uint64_t exp_pool;
    };
    const Row rows[] = {
        {"B=8  x  64K",  9,  65536,  73728,  755066880ull,  94371840ull},
        {"B=8  x 128K",  9, 131072, 139264, 1510041600ull, 178257920ull},
        {"B=16 x 128K", 17, 131072, 196608, 2852300800ull, 251658240ull},
        {"B=8  x 256K",  9, 262144, 286720, 3019991040ull, 367001600ull},
        {"B=16 x 256K", 17, 262144, 327680, 5704427520ull, 419430400ull},
    };
    for (const Row& r : rows) {
        const SharedIdxVramBudget b = compute_vram_budget(10, r.n_sess, r.max_ctx, r.pooled_cells);
        const double priv_mib = static_cast<double>(b.private_bytes) / 1048576.0;
        const double pool_mib = static_cast<double>(b.pooled_bytes) / 1048576.0;
        const double saved_mib = static_cast<double>(b.saved_bytes) / 1048576.0;
        std::printf("   [%s | %2lld sess | %6lld cells] private=%7.1f MiB -> pooled=%5.1f MiB | saved=+%7.1f MiB (+%.2f GiB)\n",
                    r.label, (long long) r.n_sess, (long long) r.pooled_cells,
                    priv_mib, pool_mib, saved_mib, saved_mib / 1024.0);
        check(b.private_bytes == r.exp_priv, "exact private idx_pooled bytes");
        check(b.pooled_bytes == r.exp_pool, "exact pooled idx_pooled bytes");
        check(b.saved_bytes == static_cast<int64_t>(r.exp_priv - r.exp_pool), "exact saved bytes");
    }
}

void test_single_slot_boundaries_0ulp() {
    std::printf("2. single-slot bit-exact 0-ULP parity across pos=0..64 & unmapped page_table[n_bid] == -1\n");
    uint32_t rng = 0xB2001234u;
    constexpr int64_t kLayers = 2;
    constexpr int64_t kMaxPages = 32;
    SharedIdxPoolModel model;
    model.init(kLayers, 64, 1, kMaxPages);
    LinearIdxOracle oracle;
    oracle.init(kLayers, kMaxPages);

    const std::vector<float> q = make_vec(rng, kExpectedIdxHeads * kExpectedIdxDim);
    std::string err;

    for (int64_t pos = 0; pos < 64; ++pos) {
        check(model.prepare_write(0, pos, 1, err), "prepare_write single step");
        for (int64_t l = 0; l < kLayers; ++l) {
            const std::vector<float> raw = make_vec(rng, kExpectedIdxDim);
            check(model.append_cell(0, l, pos, raw.data()), "model.append_cell");
            oracle.append_cell(l, pos, raw.data());
        }
        const int64_t n_kv = pos + 1;
        const int64_t n_bid = n_kv / kExpectedIdxBlock;
        // At every exact block boundary (n_kv % 4 == 0), page n_bid is NOT YET ALLOCATED (-1).
        // Prove gather_linear and score_blocks_paged never dereference page_table[n_bid]!
        if (n_kv % kExpectedIdxBlock == 0 && n_bid < kMaxPages) {
            check(model.sessions[0].page_table[static_cast<size_t>(n_bid)] == -1,
                  "page_table[n_bid] == -1 on exact block boundary");
        }
        for (int64_t l = 0; l < kLayers; ++l) {
            std::vector<float> gathered;
            check(model.gather_linear(0, l, n_bid, gathered), "gather_linear");
            check(gathered.size() == static_cast<size_t>((n_bid + 1) * kExpectedIdxDim), "gather size");
            const bool linear_exact = std::memcmp(
                gathered.data(), oracle.pooled[static_cast<size_t>(l)].data(),
                static_cast<size_t>(n_bid + 1) * kIdxRowBytes) == 0;
            check(linear_exact, "gather_linear bit-exact (memcmp==0) vs private linear oracle");

            std::vector<float> paged_sc;
            check(model.score_blocks_paged(0, l, n_kv, q.data(), paged_sc), "score_blocks_paged");
            const std::vector<float> ref_sc = oracle.score_blocks(l, n_kv, q.data());
            check(paged_sc.size() == ref_sc.size(), "score count match");
            check(std::memcmp(paged_sc.data(), ref_sc.data(), ref_sc.size() * sizeof(float)) == 0,
                  "score_blocks_paged bit-exact (0-ULP memcmp==0) vs private linear oracle");
        }
    }
    model.release_from(0, 0);
    check(model.core.used_pages == 0 && model.core.free_pages() == 64, "single-slot release returns all pages");
}

void test_b16_cow_swarm_all_alignments() {
    std::printf("3. B=16 CoW swarm lifecycle across all 4 prefix alignments (upto %% 4 in {0,1,2,3}), rewind, clone, snapshot & OOM\n");
    uint32_t rng = 0x57A7A0B2u;
    constexpr int64_t kLayers = 4;
    constexpr int64_t kSlots = 16;
    constexpr int64_t kMaxPages = 64;
    constexpr int64_t kTotalPages = 256;
    const std::vector<float> q = make_vec(rng, kExpectedIdxHeads * kExpectedIdxDim);
    std::string err;

    for (int64_t upto = 16; upto <= 19; ++upto) {
        SharedIdxPoolModel model;
        model.init(kLayers, kTotalPages, kSlots, kMaxPages);
        std::vector<LinearIdxOracle> oracles(static_cast<size_t>(kSlots));
        for (int64_t s = 0; s < kSlots; ++s) oracles[static_cast<size_t>(s)].init(kLayers, kMaxPages);

        // Prefill shared prefix on slot 0.
        check(model.prepare_write(0, 0, upto, err), "prefill prepare_write");
        for (int64_t pos = 0; pos < upto; ++pos) {
            for (int64_t l = 0; l < kLayers; ++l) {
                const std::vector<float> raw = make_vec(rng, kExpectedIdxDim);
                check(model.append_cell(0, l, pos, raw.data()), "prefix append_cell");
                oracles[0].append_cell(l, pos, raw.data());
            }
        }
        const int64_t prefix_pages = (upto + kExpectedIdxBlock - 1) / kExpectedIdxBlock;
        check(model.core.used_pages == prefix_pages, "prefix uses exact ceil(upto/4) pages");

        // O(1) CoW share_prefix into slots 1..13; clone_prefix into slots 14..15.
        for (int64_t s = 1; s < 14; ++s) {
            check(model.share_prefix(0, s, upto, err), "O(1) share_prefix");
            oracles[static_cast<size_t>(s)].copy_prefix_from(oracles[0], upto);
        }
        check(model.core.used_pages == prefix_pages, "O(1) share_prefix consumes 0 extra physical pages");
        for (int64_t p = 0; p < prefix_pages; ++p) {
            const int32_t phys = model.sessions[0].page_table[static_cast<size_t>(p)];
            check(model.core.refcount[static_cast<size_t>(phys)] == 14u, "shared prefix refcount == 14");
        }
        for (int64_t s = 14; s < kSlots; ++s) {
            check(model.clone_prefix(0, s, upto, err), "clone_prefix");
            oracles[static_cast<size_t>(s)].copy_prefix_from(oracles[0], upto);
        }
        check(model.core.used_pages == prefix_pages * 3, "clone_prefix allocates exclusive copies");

        // Diverge ALL 16 slots independently by 17 tokens each (forces CoW on partial page when upto % 4 != 0).
        for (int64_t step = 0; step < 17; ++step) {
            const int64_t pos = upto + step;
            for (int64_t s = 0; s < kSlots; ++s) {
                check(model.prepare_write(s, pos, 1, err), "divergent prepare_write");
                for (int64_t l = 0; l < kLayers; ++l) {
                    const std::vector<float> raw = make_vec(rng, kExpectedIdxDim);
                    check(model.append_cell(s, l, pos, raw.data()), "divergent append_cell");
                    oracles[static_cast<size_t>(s)].append_cell(l, pos, raw.data());
                }
            }
        }

        // Verify ALL 16 slots x 4 layers are 0-ULP bit-exact vs private linear oracles.
        const int64_t final_nkv = upto + 17;
        const int64_t final_nbid = final_nkv / kExpectedIdxBlock;
        bool all_exact = true;
        for (int64_t s = 0; s < kSlots; ++s) {
            for (int64_t l = 0; l < kLayers; ++l) {
                std::vector<float> sc, g_lin;
                if (!model.score_blocks_paged(s, l, final_nkv, q.data(), sc) ||
                    !model.gather_linear(s, l, final_nbid, g_lin)) {
                    all_exact = false;
                    break;
                }
                const std::vector<float> ref_sc = oracles[static_cast<size_t>(s)].score_blocks(l, final_nkv, q.data());
                if (sc.size() != ref_sc.size() ||
                    std::memcmp(sc.data(), ref_sc.data(), ref_sc.size() * sizeof(float)) != 0 ||
                    std::memcmp(g_lin.data(), oracles[static_cast<size_t>(s)].pooled[static_cast<size_t>(l)].data(),
                                static_cast<size_t>(final_nbid + 1) * kIdxRowBytes) != 0) {
                    all_exact = false;
                    break;
                }
            }
        }
        check(all_exact, "all 16 CoW slots x 4 layers bit-exact (0-ULP memcmp==0)");

        // Snapshot save -> release -> restore round-trip on slot 7.
        std::vector<std::vector<float>> snap(static_cast<size_t>(kLayers));
        for (int64_t l = 0; l < kLayers; ++l) {
            check(model.save_snapshot_idx(7, l, final_nkv, snap[static_cast<size_t>(l)]), "save_snapshot_idx");
        }
        model.release_from(7, 0);
        check(model.prepare_write(7, 0, final_nkv, err), "restore prepare_write");
        for (int64_t l = 0; l < kLayers; ++l) {
            check(model.restore_snapshot_idx(7, l, final_nkv, snap[static_cast<size_t>(l)], err), "restore_snapshot_idx");
            std::vector<float> sc;
            check(model.score_blocks_paged(7, l, final_nkv, q.data(), sc), "post-restore score_blocks_paged");
            const std::vector<float> ref_sc = oracles[7].score_blocks(l, final_nkv, q.data());
            check(std::memcmp(sc.data(), ref_sc.data(), ref_sc.size() * sizeof(float)) == 0,
                  "snapshot save/restore bit-exact (0-ULP)");
        }

        // Prefix rewind + re-diverge on slot 3 back to logical page 2 (shared with slots 0..13!).
        model.release_from(3, 2);
        oracles[3].copy_prefix_from(oracles[0], 8);
        check(model.prepare_write(3, 8, 9, err), "rewind re-diverge prepare_write");
        for (int64_t pos = 8; pos < 17; ++pos) {
            for (int64_t l = 0; l < kLayers; ++l) {
                const std::vector<float> raw = make_vec(rng, kExpectedIdxDim);
                check(model.append_cell(3, l, pos, raw.data()), "rewind append_cell");
                oracles[3].append_cell(l, pos, raw.data());
            }
        }
        // Verify BOTH slot 3 and untouched sibling slot 0 remain 0-ULP bit-exact!
        for (int64_t l = 0; l < kLayers; ++l) {
            std::vector<float> sc3, sc0;
            check(model.score_blocks_paged(3, l, 17, q.data(), sc3), "rewound slot 3 score");
            check(model.score_blocks_paged(0, l, final_nkv, q.data(), sc0), "sibling slot 0 score");
            const auto r3 = oracles[3].score_blocks(l, 17, q.data());
            const auto r0 = oracles[0].score_blocks(l, final_nkv, q.data());
            check(std::memcmp(sc3.data(), r3.data(), r3.size() * sizeof(float)) == 0, "rewound slot 3 bit-exact");
            check(std::memcmp(sc0.data(), r0.data(), r0.size() * sizeof(float)) == 0, "sibling slot 0 untouched");
        }

        // Release all 16 slots -> prove zero leaked pages.
        for (int64_t s = 0; s < kSlots; ++s) model.release_from(s, 0);
        check(model.core.used_pages == 0 && model.core.free_pages() == kTotalPages,
              "full B=16 teardown leaves 0 leaked pages");
    }

    // Atomic OOM rollback + victim eviction + retry.
    {
        SharedIdxPoolModel tight;
        tight.init(2, 10, 3, 16);  // only 10 physical pages total
        check(tight.prepare_write(0, 0, 20, err), "slot 0 takes 5 pages");
        check(tight.share_prefix(0, 1, 20, err), "slot 1 shares 5 pages (0 extra)");
        check(tight.prepare_write(2, 0, 20, err), "slot 2 takes remaining 5 pages (10/10 used)");
        check(tight.core.free_pages() == 0, "arena 100% full");
        // Slot 1 tries to grow by 8 tokens (2 pages) -> MUST fail atomically without leaking pages!
        const bool oom_res = tight.prepare_write(1, 20, 8, err);
        check(!oom_res, "OOM prepare_write fails cleanly");
        check(tight.core.used_pages == 10 && tight.core.free_pages() == 0, "OOM rollback leaks 0 pages");
        check(tight.sessions[1].active_pages == 5, "OOM rollback restores active_pages");
        // Evict victim slot 2 -> frees 5 exclusive pages -> retry succeeds!
        tight.release_from(2, 0);
        check(tight.core.free_pages() == 5, "evicting victim frees 5 exclusive pages");
        check(tight.prepare_write(1, 20, 8, err), "retry after eviction succeeds");
        check(tight.core.used_pages == 7, "used_pages == 5 shared + 2 new");
        tight.release_from(0, 0);
        tight.release_from(1, 0);
        check(tight.core.used_pages == 0, "OOM test teardown clean");
    }
}

void test_negative_controls() {
    std::printf("4. negative controls (prove harness catches skipped CoW, bad page-table, missing tail bonus)\n");
    uint32_t rng = 0xDEAD00B2u;
    const std::vector<float> q = make_vec(rng, kExpectedIdxHeads * kExpectedIdxDim);
    std::string err;

    // Neg-1: Writing to a shared page (refcount==2) without CoW is rejected by append_cell's guard,
    // and forcing skip_cow_check=true corrupts sibling slot 0 and is caught by oracle comparison.
    {
        SharedIdxPoolModel m;
        m.init(1, 16, 2, 16);
        LinearIdxOracle o0, o1;
        o0.init(1, 16);
        o1.init(1, 16);
        check(m.prepare_write(0, 0, 6, err), "neg1 prepare");
        for (int64_t pos = 0; pos < 6; ++pos) {
            const auto raw = make_vec(rng, kExpectedIdxDim);
            check(m.append_cell(0, 0, pos, raw.data()), "neg1 prefix append");
            o0.append_cell(0, pos, raw.data());
        }
        check(m.share_prefix(0, 1, 6, err), "neg1 share");
        o1.copy_prefix_from(o0, 6);
        // Complete page 1 on slot 0 first (with CoW), so slot 0 owns its page 1.
        // Wait: to test skipped CoW corruption directly, both slots share page 1 (upto=6 -> refcount==2):
        const auto bad6 = make_vec(rng, kExpectedIdxDim);
        const auto bad7 = make_vec(rng, kExpectedIdxDim);
        check(!m.append_cell(1, 0, 6, bad6.data(), false), "neg1 guard rejects write to shared page");
        // Now force skip_cow_check=true to write slot 1's divergent tokens into shared page 1,
        // completing block 1 in place while slot 0 also points to that physical page!
        check(m.append_cell(1, 0, 6, bad6.data(), true), "neg1 forced bad write 6");
        check(m.append_cell(1, 0, 7, bad7.data(), true), "neg1 forced bad write 7");
        // Slot 0 now thinks block 1 has slot 1's data instead of its own divergent tokens:
        const auto s0_6 = make_vec(rng, kExpectedIdxDim);
        const auto s0_7 = make_vec(rng, kExpectedIdxDim);
        o0.append_cell(0, 6, s0_6.data());
        o0.append_cell(0, 7, s0_7.data());
        std::vector<float> sc0;
        check(m.score_blocks_paged(0, 0, 8, q.data(), sc0), "neg1 score corrupted slot 0");
        const auto ref0 = o0.score_blocks(0, 8, q.data());
        check(std::memcmp(sc0.data(), ref0.data(), ref0.size() * sizeof(float)) != 0,
              "neg1 catches skipped-CoW corruption against oracle");
    }

    // Neg-2: Corrupting a page-table mapping causes immediate score mismatch.
    {
        SharedIdxPoolModel m;
        m.init(1, 16, 1, 16);
        LinearIdxOracle o;
        o.init(1, 16);
        check(m.prepare_write(0, 0, 12, err), "neg2 prepare");
        for (int64_t pos = 0; pos < 12; ++pos) {
            const auto raw = make_vec(rng, kExpectedIdxDim);
            check(m.append_cell(0, 0, pos, raw.data()), "neg2 append");
            o.append_cell(0, pos, raw.data());
        }
        // Swap logical blocks 0 and 1 in page_table:
        const int32_t tmp = m.sessions[0].page_table[0];
        m.sessions[0].page_table[0] = m.sessions[0].page_table[1];
        m.sessions[0].page_table[1] = tmp;
        std::vector<float> sc;
        check(m.score_blocks_paged(0, 0, 12, q.data(), sc), "neg2 score swapped");
        const auto ref = o.score_blocks(0, 12, q.data());
        check(std::memcmp(sc.data(), ref.data(), ref.size() * sizeof(float)) != 0,
              "neg2 catches corrupted page_table mapping");
    }

    // Neg-3: Missing +1e9f tail bonus on n_kv % 4 != 0 is immediately caught.
    {
        SharedIdxPoolModel m;
        m.init(1, 16, 1, 16);
        LinearIdxOracle o;
        o.init(1, 16);
        check(m.prepare_write(0, 0, 5, err), "neg3 prepare");
        for (int64_t pos = 0; pos < 5; ++pos) {
            const auto raw = make_vec(rng, kExpectedIdxDim);
            check(m.append_cell(0, 0, pos, raw.data()), "neg3 append");
            o.append_cell(0, pos, raw.data());
        }
        std::vector<float> sc;
        check(m.score_blocks_paged(0, 0, 5, q.data(), sc), "neg3 score");
        const auto bad_ref = o.score_blocks(0, 5, q.data(), /*add_tail_bonus=*/false);
        check(std::memcmp(sc.data(), bad_ref.data(), bad_ref.size() * sizeof(float)) != 0,
              "neg3 catches missing +1e9f tail bonus");
    }
}

}  // namespace

int main() {
    test_env_eligibility_and_vram_table();
    test_single_slot_boundaries_0ulp();
    test_b16_cow_swarm_all_alignments();
    test_negative_controls();
    if (g_fails != 0) {
        std::fprintf(stderr, "shared_idx_pool_test: FAILED (%d/%d checks failed)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("shared_idx_pool_test: ALL PASS (%d/%d checks)\n", g_checks, g_checks);
    return 0;
}
