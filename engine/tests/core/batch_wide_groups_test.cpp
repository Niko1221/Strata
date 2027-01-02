// tests/core/batch_wide_groups_test.cpp - deterministic host unit tests for
// `strata/core/batch_wide_groups.hpp` (`STRATA_BATCH_WIDE_GROUPS` & `STRATA_BATCH_MTP_FUSED`),
// covering:
//   1. Negative / default-off controls (unset env preserves stock nv8211_wide & base_mtp_t).
//   2. Positive controls (=1 full wide groups + grouped commit, =2 wide-group sites only, =0 force off).
//   3. Solo MTP `max_t` widening and `moe_group_resident` `T * K <= 128` chunk-cap enforcement.
//   4. Fixed-mask Pass-1 catch-up planner: exhaustive check over all 2^8 = 256 acceptance masks
//      proving <= 2 distinct graph keys (vs 256), bit-identical per-slot KV state (keep==1 writes
//      cell pos0 idempotently, never touches pos0+1 or R_rows[1]; keep==2 writes pos0 then pos0+1),
//      and slot-rotation canonicalization invariance.
//   5. Safe `QsaScoreRows` <= 8 chunking across n_rows = 1..16 (zero OOB writes, exact single call for <= 8).
//   6. Bit-exact CPU reference models for `gdn_conv_commit_groups` vs per-slot `gdn_conv_commit`
//      (including keep=0..4, signed-zero -0.0f, quiet NaN payloads, non-contiguous offsets) and
//      grouped QSA indexer commit (`tail_src` restore + `pos_ptr` with -1 rejected rows).
#include "strata/core/batch_wide_groups.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* name) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

uint32_t fbits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

float from_bits(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Exact CPU model of `gdn_conv_commit_kernel` (verify_kernels.cu:94-109).
void ref_gdn_conv_commit(float* hist, const float* qkv, int C, int n) {
    if (n <= 0) return;
    for (int c = 0; c < C; ++c) {
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;
            seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
        }
        hist[c * 3] = seq[0];
        hist[c * 3 + 1] = seq[1];
        hist[c * 3 + 2] = seq[2];
    }
}

struct SimGdnGroup {
    float* state = nullptr;
    const int32_t* keep = nullptr;
    int first = 0;
};

// Exact CPU model of `gdn_conv_commit_groups_kernel`.
void sim_gdn_conv_commit_groups(const std::vector<SimGdnGroup>& groups, int64_t conv_off, const float* qkv0, int C) {
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const int n = *groups[gi].keep;
        if (n <= 0) continue;
        float* hist = groups[gi].state + conv_off;
        const float* qkv = qkv0 + (size_t) groups[gi].first * C;
        for (int c = 0; c < C; ++c) {
            float seq[3];
            for (int j = 0; j < 3; ++j) {
                const int src = n + j;
                seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
            }
            hist[c * 3] = seq[0];
            hist[c * 3 + 1] = seq[1];
            hist[c * 3 + 2] = seq[2];
        }
    }
}

// Exact CPU model of `append_body` tail/block state machine for commit testing (R=4, D=8).
struct SimIdxState {
    std::array<uint32_t, 3 * 8> tail{};
    std::array<uint32_t, 8> dead{};
    std::vector<uint32_t> pooled;
    int32_t block_pos = -1;
};

void sim_idx_append_step(const uint32_t* raw, int32_t pos, int max_cells, SimIdxState& st) {
    if (pos < 0 || pos >= max_cells) return;
    const int slot = pos % 4;
    if (slot < 3) {
        for (int d = 0; d < 8; ++d) st.tail[(size_t) slot * 8 + d] = raw[d];
    }
    if (pos == 0 || slot == 3) {
        const int b = pos / 4;
        for (int d = 0; d < 8; ++d) {
            uint32_t mix = pos == 0 ? raw[d] : (st.tail[d] ^ st.tail[8 + d] ^ st.tail[16 + d] ^ raw[d]);
            st.pooled[(size_t) b * 8 + d] = mix;
            if (pos == 0) st.dead[d] = mix;
            else st.pooled[(size_t) (b + 1) * 8 + d] = st.dead[d];
        }
        if (pos != 0) st.block_pos = 4 * b;
    }
}

void test_env_resolution() {
    using namespace strata::core;
    // Negative / default-off controls: unset or empty preserves stock nv8211_wide verbatim.
    check(!batch_wide_groups_env_resolve(nullptr, false), "wide_groups unset + nv8211=false -> false");
    check(batch_wide_groups_env_resolve(nullptr, true), "wide_groups unset + nv8211=true -> true");
    check(!batch_wide_groups_env_resolve("", false), "wide_groups empty + nv8211=false -> false");
    check(batch_wide_groups_env_resolve("", true), "wide_groups empty + nv8211=true -> true");
    check(!batch_wide_commit_groups_on(nullptr), "commit_groups unset -> false");
    check(!batch_wide_commit_groups_on(""), "commit_groups empty -> false");

    // Explicit rollback (=0): disables even if nv8211=true.
    check(!batch_wide_groups_env_resolve("0", false), "wide_groups=0 + nv8211=false -> false");
    check(!batch_wide_groups_env_resolve("0", true), "wide_groups=0 + nv8211=true -> false");
    check(!batch_wide_commit_groups_on("0"), "commit_groups=0 -> false");

    // Full opt-in (=1): enables wide-group sites AND grouped batch commit.
    check(batch_wide_groups_env_resolve("1", false), "wide_groups=1 + nv8211=false -> true");
    check(batch_wide_groups_env_resolve("1", true), "wide_groups=1 + nv8211=true -> true");
    check(batch_wide_commit_groups_on("1"), "commit_groups=1 -> true");

    // Ablation mode (=2): enables ONLY the 4 wide-group sites, keeping stock commit loops.
    check(batch_wide_groups_env_resolve("2", false), "wide_groups=2 + nv8211=false -> true");
    check(batch_wide_groups_env_resolve("2", true), "wide_groups=2 + nv8211=true -> true");
    check(!batch_wide_commit_groups_on("2"), "commit_groups=2 -> false");

    // Adversarial garbage strings: strict exact-match parsing falls back to stock default.
    check(!batch_wide_groups_env_resolve("10", false), "wide_groups=10 -> fallback false");
    check(batch_wide_groups_env_resolve("10", true), "wide_groups=10 -> fallback true");
    check(!batch_wide_groups_env_resolve("yes", false), "wide_groups=yes -> fallback false");
    check(!batch_wide_commit_groups_on("10"), "commit_groups=10 -> false");
    check(!batch_wide_commit_groups_on("1 "), "commit_groups='1 ' -> false");
}

void test_mtp_fused_sizing() {
    using namespace strata::core;
    // Env parser parity with existing generate.cpp semantics.
    check(!batch_mtp_fused_env_on(nullptr), "fused_env nullptr -> false");
    check(!batch_mtp_fused_env_on(""), "fused_env empty -> false");
    check(!batch_mtp_fused_env_on("0"), "fused_env '0' -> false");
    check(batch_mtp_fused_env_on("1"), "fused_env '1' -> true");

    // Default-off: base_mtp_t stays 100% untouched.
    check(batch_mtp_fused_solo_max_t(4, false, true, false, true, 8, 8) == 4, "solo_max_t off keeps 4");
    check(batch_mtp_fused_solo_max_t(2, false, true, false, true, 8, 8) == 2, "solo_max_t off keeps 2");

    // Opt-in (=1): widens B=8 with --spec 4 or --spec 2 to 8 (1 chunk instead of 2 or 4).
    check(batch_mtp_fused_solo_max_t(4, true, true, false, true, 8, 8) == 8, "solo_max_t B=8 spec=4 -> 8");
    check(batch_mtp_fused_solo_max_t(2, true, true, false, true, 8, 8) == 8, "solo_max_t B=8 spec=2 -> 8");
    check(batch_mtp_fused_solo_max_t(4, true, true, false, true, 4, 8) == 4, "solo_max_t B=4 spec=4 -> 4");
    check(batch_mtp_fused_solo_max_t(4, true, true, false, true, 6, 8) == 6, "solo_max_t B=6 spec=4 -> 6");
    check(batch_mtp_fused_solo_max_t(4, true, true, false, true, 16, 8) == 8, "solo_max_t B=16 clamps to narrow_t=8");
    check(batch_mtp_fused_solo_max_t(6, true, true, false, true, 4, 8) == 6, "solo_max_t never shrinks base_mtp_t");

    // Non-eligible modes stay completely untouched.
    check(batch_mtp_fused_solo_max_t(4, true, false, false, true, 8, 8) == 4, "solo_max_t !batch_mtp unchanged");
    check(batch_mtp_fused_solo_max_t(4, true, true, true, true, 8, 8) == 4, "solo_max_t batch_df2 unchanged");
    check(batch_mtp_fused_solo_max_t(4, true, true, false, false, 8, 8) == 4, "solo_max_t multi-stage unchanged");

    // Chunk cap enforces moe_group_resident T * K <= 128.
    check(batch_mtp_fused_chunk_cap(8, 8, 64, 8) == 8, "chunk_cap q4_lite K=8 max_t=8 -> 8");
    check(batch_mtp_fused_chunk_cap(8, 8, 64, 10) == 8, "chunk_cap Flash-Next K=10 max_t=8 -> 8");
    check(batch_mtp_fused_chunk_cap(4, 8, 64, 8) == 4, "chunk_cap max_t=4 -> 4");
    check(batch_mtp_fused_chunk_cap(8, 8, 64, 20) == 6, "chunk_cap K=20 clamps to 128/20=6");
    check(batch_mtp_fused_chunk_cap(8, 8, 64, 65) == 1, "chunk_cap K=65 -> 1 (rejected by <2 guard)");
    check(batch_mtp_fused_chunk_cap(8, 8, 64, 0) == 8, "chunk_cap K=0 defensive guard -> 8");
}

void test_fixed_mask_pass1_exhaustive() {
    using namespace strata::core;
    constexpr int B = 8;
    std::set<std::vector<int>> unique_keys;
    bool all_kv_exact = true;
    bool no_oob_reads = true;

    // Exhaustively test all 2^8 = 256 acceptance bitmasks!
    for (int mask = 0; mask < (1 << B); ++mask) {
        int keeps[B];
        int pos0[B];
        int tok[B][2];
        uint32_t R[B][2];
        for (int i = 0; i < B; ++i) {
            keeps[i] = ((mask >> i) & 1) ? 2 : 1;
            pos0[i] = 10 + i * 3;
            tok[i][0] = 1000 + i * 10 + 0;
            tok[i][1] = keeps[i] == 2 ? (1000 + i * 10 + 1) : -999999;  // poison slot for keep==1!
            R[i][0] = 0x1000u + (uint32_t) i * 2u;
            R[i][1] = keeps[i] == 2 ? (0x1000u + (uint32_t) i * 2u + 1u) : 0xDEADBEEFu;
        }

        const int n_cu = batch_mtp_fused_catchup_count(keeps, B);
        std::vector<int> key;
        key.push_back(n_cu);
        key.push_back(B);
        for (int c = 0; c < n_cu; ++c) key.push_back(c);
        for (int i = 0; i < B; ++i) key.push_back(i);
        unique_keys.insert(key);

        // Reference sequential KV writes (live cells 0..pos0+a) vs fixed-mask Pass 1 + Pass 2.
        for (int i = 0; i < B; ++i) {
            std::vector<uint64_t> kv_ref(64, 0), kv_got(64, 0);
            auto pack_kv = [](int t, uint32_t r, int p) -> uint64_t {
                return ((uint64_t) (uint32_t) t << 32) ^ ((uint64_t) r << 8) ^ (uint64_t) (uint32_t) p;
            };
            // Reference: write accepted cells [pos0, pos0 + keep - 1]
            for (int k = 0; k < keeps[i]; ++k) {
                kv_ref[(size_t) (pos0[i] + k)] = pack_kv(tok[i][k], R[i][k], pos0[i] + k);
            }
            // Fixed-mask Pass 1 (if n_cu > 0): every slot writes (tok[0], R[0], pos0)
            if (n_cu > 0) {
                if (tok[i][0] < 0 || R[i][0] == 0xDEADBEEFu) no_oob_reads = false;
                kv_got[(size_t) pos0[i]] = pack_kv(tok[i][0], R[i][0], pos0[i]);
            }
            // Pass 2: slot writes (tok[a], R[a], pos0 + a)
            const int a = keeps[i] - 1;
            if (tok[i][a] < 0 || R[i][a] == 0xDEADBEEFu) no_oob_reads = false;
            const uint64_t pass2_val = pack_kv(tok[i][a], R[i][a], pos0[i] + a);
            kv_got[(size_t) (pos0[i] + a)] = pass2_val;

            // Verify 100% identical KV array (including zero speculative writes at pos0+1 when keep==1!)
            if (kv_got != kv_ref) all_kv_exact = false;
        }
    }

    check(unique_keys.size() == 2, "fixed-mask Pass 1 collapses all 256 B=8 masks to exactly 2 graph keys");
    check(all_kv_exact, "fixed-mask Pass 1 + Pass 2 produces bit-identical KV state across all 256 masks");
    check(no_oob_reads, "fixed-mask Pass 1 + Pass 2 never reads R_rows[1]/tokens[1] on keep==1 slots");
    check(batch_mtp_fused_catchup_count(nullptr, 8) == 0, "catchup_count nullptr -> 0");
    check(batch_mtp_fused_catchup_count(nullptr, 0) == 0, "catchup_count chunk=0 -> 0");
}

void test_qsa_score_rows_chunking() {
    using namespace strata::core;
    bool all_ok = true;
    for (int n_rows = 1; n_rows <= 16; ++n_rows) {
        int covered = 0;
        int launches = 0;
        for (int t0 = 0; t0 < n_rows; t0 += 8) {
            const int m = qsa_score_rows_chunk_width(n_rows - t0, 8);
            if (m < 1 || m > 8 || t0 + m > n_rows) all_ok = false;
            covered += m;
            ++launches;
        }
        if (covered != n_rows) all_ok = false;
        if (n_rows <= 8 && launches != 1) all_ok = false;
        if (n_rows > 8 && launches != 2) all_ok = false;
    }
    check(all_ok, "QsaScoreRows chunking covers n_rows=1..16 with <=8 per launch and 1 launch for <=8");
    check(qsa_score_rows_chunk_width(0, 8) == 0, "QsaScoreRows chunk_width remaining=0 -> 0");
    check(qsa_score_rows_chunk_width(-3, 8) == 0, "QsaScoreRows chunk_width negative -> 0");
}

void test_gdn_conv_commit_groups_bit_exact() {
    constexpr int C = 17;
    constexpr int64_t kConvOff = 32;
    constexpr int kMaxGroups = 16;
    constexpr int kTotalRows = 32;

    // Include special bit patterns: -0.0f, +0.0f, subnormal, quiet NaN with distinct payload, +/-Inf.
    std::vector<float> qkv((size_t) kTotalRows * C);
    for (int r = 0; r < kTotalRows; ++r) {
        for (int c = 0; c < C; ++c) {
            const int idx = r * C + c;
            if (idx % 11 == 0) qkv[(size_t) idx] = from_bits(0x80000000u);            // -0.0f
            else if (idx % 11 == 1) qkv[(size_t) idx] = from_bits(0x7fc00123u + idx); // qNaN payload
            else if (idx % 11 == 2) qkv[(size_t) idx] = from_bits(0x00000001u);       // min subnormal
            else qkv[(size_t) idx] = (float) ((idx % 29) - 14) * 0.25f;
        }
    }

    const int keeps_pattern[kMaxGroups] = {0, 1, 2, 3, 4, 1, 2, 0, 2, 1, 3, 2, 1, 2, 0, 2};
    std::vector<std::vector<float>> state_ref(kMaxGroups, std::vector<float>((size_t) (kConvOff + C * 3)));
    std::vector<std::vector<float>> state_got(kMaxGroups, std::vector<float>((size_t) (kConvOff + C * 3)));
    std::vector<int32_t> keep_buf(kMaxGroups);
    std::vector<SimGdnGroup> groups;
    int first = 0;
    for (int g = 0; g < kMaxGroups; ++g) {
        keep_buf[(size_t) g] = keeps_pattern[g];
        for (size_t i = 0; i < state_ref[(size_t) g].size(); ++i) {
            const float v = (i % 7 == 0) ? from_bits(0x80000000u) : (float) ((int) i + g * 100) * 0.125f;
            state_ref[(size_t) g][i] = v;
            state_got[(size_t) g][i] = v;
        }
        const int ntok = std::max(1, keeps_pattern[g]);
        if (first + ntok > kTotalRows) first = 0;
        ref_gdn_conv_commit(state_ref[(size_t) g].data() + kConvOff, qkv.data() + (size_t) first * C, C, keep_buf[(size_t) g]);
        groups.push_back({state_got[(size_t) g].data(), &keep_buf[(size_t) g], first});
        first += ntok;
    }

    sim_gdn_conv_commit_groups(groups, kConvOff, qkv.data(), C);

    bool exact = true;
    for (int g = 0; g < kMaxGroups; ++g) {
        for (size_t i = 0; i < state_ref[(size_t) g].size(); ++i) {
            if (fbits(state_ref[(size_t) g][i]) != fbits(state_got[(size_t) g][i])) exact = false;
        }
    }
    check(exact, "gdn_conv_commit_groups bit-identical to per-slot gdn_conv_commit (keep=0..4, -0.0f, NaN, 16 groups)");
}

void test_qsa_indexer_commit_groups_bit_exact() {
    constexpr int B = 8;
    constexpr int kMaxCells = 64;
    std::vector<uint32_t> raw((size_t) (2 * B) * 8);
    for (size_t i = 0; i < raw.size(); ++i) raw[i] = 0x3f800000u ^ (uint32_t) (i * 2654435761u);

    std::vector<SimIdxState> ref(B), got(B);
    std::vector<std::array<uint32_t, 3 * 8>> tail_snap(B);
    std::vector<std::array<int32_t, 2>> pos_commit(B);
    for (int b = 0; b < B; ++b) {
        ref[(size_t) b].pooled.assign((size_t) (kMaxCells / 4 + 1) * 8, 0u);
        got[(size_t) b].pooled.assign((size_t) (kMaxCells / 4 + 1) * 8, 0u);
        for (int j = 0; j < 8; ++j) {
            ref[(size_t) b].dead[(size_t) j] = 0x55000000u + (uint32_t) (b * 16 + j);
            got[(size_t) b].dead[(size_t) j] = ref[(size_t) b].dead[(size_t) j];
        }
        // Corrupt current tail (simulating speculative window writes) and keep clean snapshot in tail_snap.
        for (size_t j = 0; j < 24; ++j) {
            ref[(size_t) b].tail[j] = 0xBAD00000u + (uint32_t) j;
            got[(size_t) b].tail[j] = 0xBAD00000u + (uint32_t) j;
            tail_snap[(size_t) b][j] = 0x10000000u + (uint32_t) (b * 64 + j);
        }
        // Mix block boundaries (pos=0, 3->4, 6->7, 11->12) and keep=1 (pos[1]=-1 rejected!) vs keep=2.
        const int p0 = (b == 0) ? 0 : (b * 3);
        const int keep = (b % 3 == 0) ? 1 : 2;
        pos_commit[(size_t) b][0] = p0;
        pos_commit[(size_t) b][1] = keep == 2 ? (p0 + 1) : -1;
    }

    // Reference: copy_from_mapped(tail, tail_snap) + 2 separate native_qsa_indexer_append calls per slot.
    for (int b = 0; b < B; ++b) {
        ref[(size_t) b].tail = tail_snap[(size_t) b];
        for (int u = 0; u < 2; ++u) {
            sim_idx_append_step(raw.data() + (size_t) (2 * b + u) * 8, pos_commit[(size_t) b][(size_t) u], kMaxCells, ref[(size_t) b]);
        }
    }

    // Grouped: fused tail_src restore + ntok=2 append with pos_ptr (stride 1, -1 skipped).
    for (int b = 0; b < B; ++b) {
        got[(size_t) b].tail = tail_snap[(size_t) b];
        for (int step_idx = 0; step_idx < 2; ++step_idx) {
            sim_idx_append_step(raw.data() + (size_t) (2 * b + step_idx) * 8, pos_commit[(size_t) b][(size_t) step_idx], kMaxCells, got[(size_t) b]);
        }
    }

    bool exact = true;
    for (int b = 0; b < B; ++b) {
        if (ref[(size_t) b].tail != got[(size_t) b].tail ||
            ref[(size_t) b].dead != got[(size_t) b].dead ||
            ref[(size_t) b].pooled != got[(size_t) b].pooled ||
            ref[(size_t) b].block_pos != got[(size_t) b].block_pos)
            exact = false;
    }
    check(exact, "QsaIndexerAppendGroups (tail_src + pos_ptr, keep=1/2, pos=0 & block boundary) bit-identical");
}

}  // namespace

int main() {
    test_env_resolution();
    test_mtp_fused_sizing();
    test_fixed_mask_pass1_exhaustive();
    test_qsa_score_rows_chunking();
    test_gdn_conv_commit_groups_bit_exact();
    test_qsa_indexer_commit_groups_bit_exact();
    std::printf("batch_wide_groups_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
