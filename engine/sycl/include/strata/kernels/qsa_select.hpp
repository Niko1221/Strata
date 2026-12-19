// engine/sycl/include/strata/kernels/qsa_select.hpp - SYCL shadow capping QsaScoreGroups to <= 2048 B at W=128.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {

struct QsaScoreRows {
    const float* pooled[8] = {};
    const float* dead[8] = {};
    int n = 0;
};
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);

struct QsaScoreKeys {
    const float* pooled;
    const float* dead;
};

template <class Keys>
inline void qsa_block_scores_window(int begin, int end, Keys keys, const float* q_idx, const int32_t* steps,
                                    int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    for (int first = begin; first < end; ) {
        QsaScoreRows rows;
        constexpr int capacity = sizeof(rows.pooled) / sizeof(rows.pooled[0]);
        rows.n = end - first < capacity ? end - first : capacity;
        for (int i = 0; i < rows.n; ++i) {
            const auto key = keys(first + i);
            rows.pooled[i] = key.pooled;
            rows.dead[i] = key.dead;
        }
        qsa_block_scores_rows(rows, q_idx + first * s.idx_n_head * s.idx_dim, steps + first * kStepCount,
                              rows.n, max_blocks, s, scores + first * max_blocks, stream);
        first += rows.n;
    }
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1);

bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream);

inline constexpr int kScoreMaxGroups = (kWindowMaxT > 16 ? 16 : kWindowMaxT);
struct QsaScoreGroups {
    const float* pooled[kScoreMaxGroups] = {};
    const float* dead[kScoreMaxGroups] = {};
    int first[kScoreMaxGroups] = {};
    int ntok[kScoreMaxGroups] = {};
    int ng = 0;
};
static_assert(sizeof(QsaScoreGroups) <= 2048, "kernel param limit");

bool qsa_block_scores_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);
void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch);
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);
int64_t qsa_topk_multi_scratch_ints(int64_t nq);
bool qsa_two_pass_on();
bool qsa_two_pass_check_on();
int64_t qsa_two_pass_min_blocks();
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks);
void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);
bool qsa_lsa_scan_enabled();
bool qsa_lsa_exact_mode();
int64_t qsa_lsa_min_blocks();
int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks);
uint64_t qsa_lsa_scratch_bytes(int64_t nq);
bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch = nullptr, uint64_t scratch_bytes = 0,
                          int64_t pooled_prep_blocks = 0);

inline constexpr int kWardWinBlocks = 128;
inline constexpr int kWardCentroids = 64;
inline constexpr int kWardMaxMembers = 8;
inline constexpr int kWardSinkBlocks = 4;
inline constexpr int kWardExactTailBlocks = 128;

struct QsaWardState {
    uint16_t* centroids = nullptr;
    int32_t* members = nullptr;
    uint8_t* member_cnt = nullptr;
    int32_t* clustered_wins = nullptr;
    int max_wins = 0;
};

bool qsa_ward_lsa_enabled();
void qsa_ward_lsa_set(bool on);
uint64_t qsa_ward_state_bytes(int max_ctx);
bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out);
void qsa_ward_state_reset(const QsaWardState& st, void* stream);
void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream);
void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream);
bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks = -1);

}  // namespace strata::kernels
