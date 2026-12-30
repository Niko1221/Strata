// STRATA_SELECT_TWO_PASS (qsa_two_pass.hpp) against today's prompt scorer, GPU, synthetic, no model: for prompt
// chunks of 256 queries at depths from 2K to 256K and several kinds of keys (normal, indexer-like, wide magnitudes,
// small integers with exact ties, near-duplicate and duplicate keys), qsa_block_topk over the two-pass row must return
// exactly the ids it returns over qsa_block_scores_tc's row, every scored-again block must hold today's score bit for
// bit, and every kept single-pass score must lie inside its bound (qsa_two_pass_check's counters).  Then, for the
// larger cases, the time of each scorer (one synthetic run, not a benchmark).  Needs CUDA sm_80+ (77 = skipped
// otherwise, and on HIP).
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace tp = strata::kernels::two_pass;

namespace strata::kernels {
void qsa_two_pass_set_test_config(int f16_mode, int fp32_norm, int tie_fast, int f16_fast);
void qsa_two_pass_set_singlepass_for_test(int on);
}  // namespace strata::kernels

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}

enum Kind { kNormal, kIndexer, kWide, kSmall, kNear, kDup, kOverflow, kKinds };
const char* kKindName[kKinds] = {"normal", "indexer-like", "wide magnitudes", "small integers", "near-duplicate keys",
                                 "duplicate keys", "overflow/non-finite"};

struct Case { int64_t ctx, queries; Kind kind; bool time; };

// stride: the score row's stride in blocks; 0 = the case's own (ctx / 4 + 2), else the engine's (--max-context 262144:
// 65,538, so qsa_block_topk takes the engine's dispatch on this card)
bool run(const Case& c, int64_t stride, const char* tag = nullptr, bool ref_topk_ground_truth = false) {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, H = s.idx_n_head, own = c.ctx / s.idx_block + 2;
    const int64_t max_blocks = stride > own ? stride : own;
    const int64_t nq = c.queries, nq_cap = std::max<int64_t>(256, nq), cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(77001 + (unsigned) c.ctx + 13 * (unsigned) c.queries + 1009 * (unsigned) c.kind);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> small(-3, 3), expo(-16, 16), coin(0, 9);
    std::vector<float> pooled((size_t) (max_blocks * D)), dead((size_t) D), q((size_t) (nq * H * D));
    auto unit = [&](float* v, int n, float norm) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (double) v[i] * v[i];
        const float f = ss > 0 ? (float) (norm / std::sqrt(ss)) : 0.f;
        for (int i = 0; i < n; ++i) v[i] *= f;
    };
    for (int64_t b = 0; b < max_blocks; ++b) {
        float* kb = pooled.data() + b * D;
        if (c.kind == kIndexer) {   // the mean of 4 RMS-normed cell keys, as the indexer pools them
            for (int i = 0; i < D; ++i) kb[i] = 0.f;
            for (int cell = 0; cell < 4; ++cell) {
                float ck_[128];
                for (int i = 0; i < D; ++i) ck_[i] = nd(rng);
                unit(ck_, (int) D, std::sqrt((float) D));
                for (int i = 0; i < D; ++i) kb[i] += 0.25f * ck_[i];
            }
        } else if (c.kind == kNear && b > 0 && coin(rng) < 5) {   // half the keys a hair from the one before
            for (int i = 0; i < D; ++i) kb[i] = kb[i - D] * (1.0f + 1e-6f * nd(rng));
        } else if (c.kind == kDup && b >= 8 && coin(rng) < 5) {   // half the keys copies of an earlier one: exact ties
            const int64_t src = (int64_t) (rng() % (uint32_t) b);
            std::memcpy(kb, pooled.data() + src * D, (size_t) D * 4);
        } else {
            for (int i = 0; i < D; ++i) {
                if (c.kind == kWide) kb[i] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                else if (c.kind == kSmall) kb[i] = (float) small(rng);
                else kb[i] = nd(rng);
            }
            if (c.kind == kOverflow) {
                if (b == 17) kb[0] = 65520.0f;                                        // > kF16MaxFinite
                else if (b == 33) kb[5] = -70000.0f;                                  // negative > kF16MaxFinite
                else if (b == 65) kb[11] = std::numeric_limits<float>::infinity();    // +inf
                else if (b == 99) kb[13] = std::numeric_limits<float>::quiet_NaN();   // NaN
            }
        }
    }
    for (auto& v : dead) v = nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int64_t h = 0; h < H; ++h) {
            float* qh = q.data() + (i * H + h) * D;
            if (c.kind == kIndexer) {   // RMS-normed, leaning towards a few keys (a peaked score row)
                for (int j = 0; j < D; ++j) qh[j] = nd(rng);
                for (int r = 0; r < 3; ++r) {
                    const float* kb = pooled.data() + (int64_t) (rng() % (uint32_t) (max_blocks - 2)) * D;
                    for (int j = 0; j < D; ++j) qh[j] += 0.5f * kb[j];
                }
                unit(qh, (int) D, std::sqrt((float) D));
            } else {
                for (int j = 0; j < D; ++j) {
                    if (c.kind == kWide) qh[j] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                    else if (c.kind == kSmall) qh[j] = (float) small(rng);
                    else qh[j] = nd(rng);
                }
                if (c.kind == kOverflow && h == 0) {
                    if (i == 3) qh[7] = 65505.0f;
                    else if (i == 19) qh[9] = -std::numeric_limits<float>::infinity();
                    else if (i == 35) qh[15] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = c.ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    const int64_t last_nbid = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)], active = last_nbid + 1;
    float *dp, *dd, *dq, *ref, *two;
    int32_t *dt, *ref_ids, *two_ids, *band_ids = nullptr;
    void* scratch;
    const uint64_t sbytes = k::qsa_two_pass_scratch_bytes(nq_cap, max_blocks);
    const size_t n_sc = (size_t) (nq * max_blocks), n_id = (size_t) (nq * cap);
    ck(cudaMalloc(&dp, pooled.size() * 4)); ck(cudaMalloc(&dd, dead.size() * 4)); ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dt, steps.size() * 4)); ck(cudaMalloc(&ref, n_sc * 4)); ck(cudaMalloc(&two, n_sc * 4));
    ck(cudaMalloc(&ref_ids, n_id * 4)); ck(cudaMalloc(&two_ids, n_id * 4)); ck(cudaMalloc(&band_ids, n_id * 4));
    ck(cudaMalloc(&scratch, sbytes));
    ck(cudaMemcpy(dp, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dd, dead.data(), dead.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dt, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemset(ref, 0x7f, n_sc * 4)); ck(cudaMemset(two, 0x3e, n_sc * 4));
    ck(cudaMemset(ref_ids, 0xff, n_id * 4)); ck(cudaMemset(two_ids, 0xee, n_id * 4)); ck(cudaMemset(band_ids, 0xdd, n_id * 4));
    if (!k::qsa_block_scores_tc(dp, dd, dq, dt, nq, max_blocks, s, ref, nullptr, active)) {
        std::puts("SKIP: no tensor-core scorer on this card");
        std::exit(77);
    }
    if (ref_topk_ground_truth) {
        k::qsa_block_topk_ref(ref, dt, nq, max_blocks, cap, s, ref_ids, nullptr);
    } else {
        k::qsa_block_topk(ref, dt, nq, max_blocks, cap, s, ref_ids, nullptr, active);
    }
    unsigned long long st0[tp::kStatCount];
    k::qsa_two_pass_stats(st0, true, nullptr);   // zero the counters
    if (!k::qsa_two_pass_keys(dp, last_nbid, nq_cap, max_blocks, scratch, sbytes, nullptr) ||
        !k::qsa_block_scores_two_pass(dp, dd, dq, dt, nq, nq_cap, max_blocks, s, two, scratch, sbytes, nullptr, active)) {
        std::fprintf(stderr, "FAIL: the two-pass scorer did not run (ctx %lld)\n", (long long) c.ctx);
        return false;
    }
    k::qsa_block_topk(two, dt, nq, max_blocks, cap, s, two_ids, nullptr, active);
    const bool tested_band_topk =
        (k::qsa_two_pass_f16_mode() == 2) &&
        k::qsa_block_topk_two_pass(two, dt, nq, nq_cap, max_blocks, cap, s, band_ids, scratch, sbytes, nullptr);
    k::qsa_two_pass_check(two, tested_band_topk ? band_ids : two_ids, ref, ref_ids, dt, nq, nq_cap, max_blocks, cap, scratch, nullptr);
    ck(cudaDeviceSynchronize());
    unsigned long long st[tp::kStatCount];
    if (!k::qsa_two_pass_stats(st, true, nullptr)) { std::fprintf(stderr, "FAIL: counters\n"); return false; }
    // the ids on the host too, every entry qsa_block_topk and qsa_block_topk_two_pass wrote
    std::vector<int32_t> a(n_id), b(n_id), bb(tested_band_topk ? n_id : 0);
    ck(cudaMemcpy(a.data(), ref_ids, n_id * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(), two_ids, n_id * 4, cudaMemcpyDeviceToHost));
    if (tested_band_topk) ck(cudaMemcpy(bb.data(), band_ids, n_id * 4, cudaMemcpyDeviceToHost));
    int64_t bad_q = 0, bad_band_q = 0, compared = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t n_kv = steps[(size_t) (i * k::kStepCount + k::kStepNKv)];
        const int64_t w = std::min<int64_t>(n_kv, steps[(size_t) (i * k::kStepCount + k::kStepWidth)]);
        compared += w;
        if (std::memcmp(a.data() + i * cap, b.data() + i * cap, (size_t) w * sizeof(int32_t)) != 0) ++bad_q;
        if (tested_band_topk &&
            std::memcmp(a.data() + i * cap, bb.data() + i * cap, (size_t) w * sizeof(int32_t)) != 0)
            ++bad_band_q;
    }
    const bool ok = bad_q == 0 && bad_band_q == 0 && st[tp::kChkIdQueries] == 0 && st[tp::kChkRescoredDiff] == 0 &&
                    st[tp::kChkKeptOut] == 0 && st[tp::kChkQueries] == (unsigned long long) nq;
    float ratio;
    const uint32_t rb = (uint32_t) st[tp::kChkRatioMax];
    std::memcpy(&ratio, &rb, 4);
    const unsigned long long kept = st[tp::kStQueries] - st[tp::kStFull];
    std::printf("%s%s ctx=%7lld stride=%5lld queries=%3lld %-20s: ids %lld/%lld queries differ (%lld ids compared); scored "
                "again %llu (%.1f per query), %llu of %llu scored-again blocks not bitwise; flagged %llu (%llu tiles in "
                "full); kept %llu, outside the bound %llu, max |S1-S3|/eps %.4f\n",
                ok ? "ok  " : "FAIL", tag ? tag : "", (long long) c.ctx, (long long) max_blocks, (long long) nq,
                kKindName[c.kind], (long long) bad_q, (long long) bad_band_q, (long long) compared, st[tp::kStBand],
                kept ? (double) st[tp::kStBand] / kept : 0.0, st[tp::kChkRescoredDiff], st[tp::kChkRescored],
                st[tp::kStFull], st[tp::kStFullTiles], st[tp::kChkKept], st[tp::kChkKeptOut], (double) ratio);
    if (ok && c.time && stride > 0) {   // one synthetic observation of each scorer (the bench worker measures the engine)
        cudaEvent_t e0, e1, e2;
        ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1)); ck(cudaEventCreate(&e2));
        constexpr int N = 5;
        ck(cudaEventRecord(e0));
        for (int r = 0; r < N; ++r) k::qsa_block_scores_tc(dp, dd, dq, dt, nq, max_blocks, s, ref, nullptr, active);
        ck(cudaEventRecord(e1));
        for (int r = 0; r < N; ++r)
            k::qsa_block_scores_two_pass(dp, dd, dq, dt, nq, nq_cap, max_blocks, s, two, scratch, sbytes, nullptr, active);
        ck(cudaEventRecord(e2));
        ck(cudaEventSynchronize(e2));
        float t3 = 0, t2 = 0;
        ck(cudaEventElapsedTime(&t3, e0, e1)); ck(cudaEventElapsedTime(&t2, e1, e2));
        std::printf("     time per call (synthetic, one run): 3xTF32 scorer %.3f ms, two-pass %.3f ms (keys once per chunk "
                    "not included)\n", t3 / N, t2 / N);
        k::qsa_two_pass_stats(st, true, nullptr);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    }
    ck(cudaFree(dp)); ck(cudaFree(dd)); ck(cudaFree(dq)); ck(cudaFree(dt)); ck(cudaFree(ref)); ck(cudaFree(two));
    ck(cudaFree(ref_ids)); ck(cudaFree(two_ids)); ck(cudaFree(band_ids)); ck(cudaFree(scratch));
    return ok;
}

bool run_f16_opt_flags_suite() {
    struct Cfg { const char* name; int fp32_norm; int tie_fast; int f16_fast; };
    const Cfg cfgs[] = {
        {" [f16v2 base]     ", 0, 0, 0},
        {" [f16v2 fp32norm] ", 1, 0, 0},
        {" [f16v2 tiefast]  ", 0, 1, 0},
        {" [f16v2 f16fast]  ", 0, 0, 1},
        {" [f16v2 all3]     ", 1, 1, 1},
    };
    const Case f16_cases[] = {
        {20481, 256, kSmall, false},
        {32768, 256, kIndexer, false},
        {32768, 512, kIndexer, false},   // triggers tp_pack_keys (nq >= 512)
        {40000, 256, kWide, false},
        {70000, 256, kDup, false},
        {24576, 64, kOverflow, false},   // > 65504.0f, +inf, -inf, NaN fail-closed guard
    };
    bool ok = true;
    for (const Cfg& cfg : cfgs) {
        k::qsa_two_pass_set_test_config(2, cfg.fp32_norm, cfg.tie_fast, cfg.f16_fast);
        for (const int64_t stride : {(int64_t) 0, (int64_t) 65538}) {
            for (const Case& c : f16_cases) {
                if (c.queries == 512 && stride == 65538) continue;   // keep scratch footprint modest
                ok = run(c, stride, cfg.name, true) && ok;
            }
        }
    }
    k::qsa_two_pass_set_test_config(-1, -1, -1, -1);
    return ok;
}

bool run_f16_singlepass_case(const Case& c, int64_t stride, bool run_abba_timing) {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, H = s.idx_n_head, own = c.ctx / s.idx_block + 2;
    const int64_t max_blocks = stride > own ? stride : own;
    const int64_t nq = c.queries, nq_cap = std::max<int64_t>(256, nq), cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(88001 + (unsigned) c.ctx + 17 * (unsigned) c.queries + 1013 * (unsigned) c.kind);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> small(-3, 3), expo(-16, 16), coin(0, 9);
    std::vector<float> pooled((size_t) (max_blocks * D)), dead((size_t) D), q((size_t) (nq * H * D));
    auto unit = [&](float* v, int n, float norm) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double) v[i] * v[i];
        const float f = ss > 0.0 ? (float) (norm / std::sqrt(ss)) : 0.f;
        for (int i = 0; i < n; ++i) v[i] *= f;
    };
    for (int64_t b = 0; b < max_blocks; ++b) {
        float* kb = pooled.data() + b * D;
        if (c.kind == kIndexer) {
            for (int i = 0; i < D; ++i) kb[i] = 0.f;
            for (int cell = 0; cell < 4; ++cell) {
                float ck_[128];
                for (int i = 0; i < D; ++i) ck_[i] = nd(rng);
                unit(ck_, (int) D, std::sqrt((float) D));
                for (int i = 0; i < D; ++i) kb[i] += 0.25f * ck_[i];
            }
        } else if (c.kind == kDup && b >= 8 && coin(rng) < 5) {
            const int64_t src = (int64_t) (rng() % (uint32_t) b);
            std::memcpy(kb, pooled.data() + src * D, (size_t) D * 4);
        } else {
            for (int i = 0; i < D; ++i) {
                if (c.kind == kWide) kb[i] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                else if (c.kind == kSmall) kb[i] = (float) small(rng);
                else kb[i] = nd(rng);
            }
            if (c.kind == kOverflow) {
                if (b == 17) kb[0] = 65520.0f;
                else if (b == 33) kb[5] = -70000.0f;
                else if (b == 65) kb[11] = std::numeric_limits<float>::infinity();
                else if (b == 99) kb[13] = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }
    for (auto& v : dead) v = nd(rng);
    for (int64_t i = 0; i < nq; ++i) {
        for (int64_t h = 0; h < H; ++h) {
            float* qh = q.data() + (i * H + h) * D;
            if (c.kind == kIndexer) {
                for (int j = 0; j < D; ++j) qh[j] = nd(rng);
                for (int r = 0; r < 3; ++r) {
                    const float* kb = pooled.data() + (int64_t) (rng() % (uint32_t) (max_blocks - 2)) * D;
                    for (int j = 0; j < D; ++j) qh[j] += 0.5f * kb[j];
                }
                unit(qh, (int) D, std::sqrt((float) D));
            } else {
                for (int j = 0; j < D; ++j) {
                    if (c.kind == kWide) qh[j] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                    else if (c.kind == kSmall) qh[j] = (float) small(rng);
                    else qh[j] = nd(rng);
                }
                if (c.kind == kOverflow && h == 0) {
                    if (i == 3) qh[7] = 65505.0f;
                    else if (i == 19) qh[9] = -std::numeric_limits<float>::infinity();
                    else if (i == 35) qh[15] = std::numeric_limits<float>::quiet_NaN();
                }
            }
        }
    }
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = c.ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    const int64_t last_nbid = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)], active = last_nbid + 1;
    const size_t n_sc = (size_t) (nq * max_blocks), n_id = (size_t) (nq * cap);

    // Scratch large enough for both singlepass and f16v2 exact comparison.
    k::qsa_two_pass_set_singlepass_for_test(1);
    const uint64_t sp_bytes = k::qsa_two_pass_scratch_bytes(nq_cap, max_blocks);
    k::qsa_two_pass_set_singlepass_for_test(0);
    k::qsa_two_pass_set_test_config(2, 0, 0, 0);
    const uint64_t v2_bytes = k::qsa_two_pass_scratch_bytes(nq_cap, max_blocks);
    const uint64_t sbytes = std::max(sp_bytes, v2_bytes);

    float *dp, *dd, *dq, *ref_sc, *sp_sc, *v2_sc;
    int32_t *dt, *ref_ids, *sp_ids, *sp_ref_ids, *v2_ids;
    void* scratch;
    ck(cudaMalloc(&dp, pooled.size() * 4)); ck(cudaMalloc(&dd, dead.size() * 4)); ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dt, steps.size() * 4)); ck(cudaMalloc(&ref_sc, n_sc * 4)); ck(cudaMalloc(&sp_sc, n_sc * 4));
    ck(cudaMalloc(&v2_sc, n_sc * 4)); ck(cudaMalloc(&ref_ids, n_id * 4)); ck(cudaMalloc(&sp_ids, n_id * 4));
    ck(cudaMalloc(&sp_ref_ids, n_id * 4)); ck(cudaMalloc(&v2_ids, n_id * 4)); ck(cudaMalloc(&scratch, sbytes));
    ck(cudaMemcpy(dp, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dd, dead.data(), dead.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dt, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemset(ref_sc, 0, n_sc * 4)); ck(cudaMemset(sp_sc, 0, n_sc * 4)); ck(cudaMemset(v2_sc, 0, n_sc * 4));
    ck(cudaMemset(ref_ids, 0xff, n_id * 4)); ck(cudaMemset(sp_ids, 0xee, n_id * 4));
    ck(cudaMemset(sp_ref_ids, 0xdd, n_id * 4)); ck(cudaMemset(v2_ids, 0xcc, n_id * 4));

    // Exact 3xTF32 reference.
    if (!k::qsa_block_scores_tc(dp, dd, dq, dt, nq, max_blocks, s, ref_sc, nullptr, active)) {
        std::puts("SKIP singlepass: no tensor-core scorer");
        std::exit(77);
    }
    k::qsa_block_topk_ref(ref_sc, dt, nq, max_blocks, cap, s, ref_ids, nullptr);

    // Single-pass FP16 scoring + direct single-pass radix top-K.
    k::qsa_two_pass_set_singlepass_for_test(1);
    const bool sp_keys_ok = k::qsa_two_pass_keys(dp, last_nbid, nq_cap, max_blocks, scratch, sp_bytes, nullptr);
    const bool sp_sc_ok = sp_keys_ok && k::qsa_block_scores_two_pass(dp, dd, dq, dt, nq, nq_cap, max_blocks, s,
                                                                     sp_sc, scratch, sp_bytes, nullptr, active);
    const bool sp_tk_ok = sp_sc_ok && k::qsa_block_topk_two_pass(sp_sc, dt, nq, nq_cap, max_blocks, cap, s,
                                                                 sp_ids, scratch, sp_bytes, nullptr);
    // Exact reference top-K over the singlepass FP16 scores (must be 0-ULP bit-exact to tp_topk_singlepass_kernel).
    k::qsa_block_topk_ref(sp_sc, dt, nq, max_blocks, cap, s, sp_ref_ids, nullptr);
    ck(cudaDeviceSynchronize());

    std::vector<float> h_ref_sc(n_sc), h_sp_sc(n_sc);
    std::vector<int32_t> h_ref_ids(n_id), h_sp_ids(n_id), h_sp_ref_ids(n_id);
    ck(cudaMemcpy(h_ref_sc.data(), ref_sc, n_sc * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_sp_sc.data(), sp_sc, n_sc * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_ref_ids.data(), ref_ids, n_id * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_sp_ids.data(), sp_ids, n_id * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(h_sp_ref_ids.data(), sp_ref_ids, n_id * 4, cudaMemcpyDeviceToHost));

    int64_t bad_topk_q = 0, bad_order_q = 0, sparse_q = 0;
    double sum_cell_ovl = 0.0, min_cell_ovl = 100.0;
    double sum_blk_ovl = 0.0, min_blk_ovl = 100.0;
    double max_sc_abs = 0.0, max_sc_scale = 0.0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t n_kv = steps[(size_t) (i * k::kStepCount + k::kStepNKv)];
        const int64_t n_bid = steps[(size_t) (i * k::kStepCount + k::kStepNBid)];
        const int64_t w = std::min<int64_t>(n_kv, steps[(size_t) (i * k::kStepCount + k::kStepWidth)]);
        const int32_t* a = h_ref_ids.data() + i * cap;
        const int32_t* b = h_sp_ids.data() + i * cap;
        const int32_t* br = h_sp_ref_ids.data() + i * cap;
        if (std::memcmp(b, br, (size_t) w * sizeof(int32_t)) != 0) ++bad_topk_q;
        bool asc_ok = true;
        for (int64_t j = 0; j < w; ++j) {
            if (b[j] < 0 || b[j] >= n_kv || (j > 0 && b[j] <= b[j - 1])) asc_ok = false;
        }
        if (!asc_ok) ++bad_order_q;

        if (c.kind != kOverflow) {
            for (int64_t bl = 0; bl <= n_bid && bl < max_blocks; ++bl) {
                const float r = h_ref_sc[(size_t) (i * max_blocks + bl)];
                const float g = h_sp_sc[(size_t) (i * max_blocks + bl)];
                if (std::isfinite(r) && std::isfinite(g)) {
                    max_sc_abs = std::max(max_sc_abs, (double) std::fabs(r - g));
                    if (bl < n_bid) max_sc_scale = std::max(max_sc_scale, (double) std::fabs(r));
                }
            }
        }
        if (n_kv > w) {
            int64_t pa = 0, pb = 0, inter_cells = 0;
            while (pa < w && pb < w) {
                if (a[pa] == b[pb]) { ++inter_cells; ++pa; ++pb; }
                else if (a[pa] < b[pb]) ++pa;
                else ++pb;
            }
            const double cell_pct = 100.0 * (double) inter_cells / (double) w;
            sum_cell_ovl += cell_pct;
            min_cell_ovl = std::min(min_cell_ovl, cell_pct);

            // Unique block-ID set overlap (top-512 blocks).
            std::vector<int32_t> ba, bb;
            ba.reserve((size_t) (w / s.idx_block + 2));
            bb.reserve((size_t) (w / s.idx_block + 2));
            for (int64_t j = 0; j < w; ++j) {
                const int32_t x = a[j] / (int32_t) s.idx_block;
                if (ba.empty() || ba.back() != x) ba.push_back(x);
                const int32_t y = b[j] / (int32_t) s.idx_block;
                if (bb.empty() || bb.back() != y) bb.push_back(y);
            }
            size_t ia = 0, ib = 0, inter_blks = 0;
            while (ia < ba.size() && ib < bb.size()) {
                if (ba[ia] == bb[ib]) { ++inter_blks; ++ia; ++ib; }
                else if (ba[ia] < bb[ib]) ++ia;
                else ++ib;
            }
            const double blk_pct = !ba.empty() ? (100.0 * (double) inter_blks / (double) ba.size()) : 100.0;
            sum_blk_ovl += blk_pct;
            min_blk_ovl = std::min(min_blk_ovl, blk_pct);
            ++sparse_q;
        }
    }
    const double avg_blk_ovl = sparse_q > 0 ? (sum_blk_ovl / (double) sparse_q) : 100.0;
    const double avg_cell_ovl = sparse_q > 0 ? (sum_cell_ovl / (double) sparse_q) : 100.0;
    const double max_sc_rel = max_sc_scale > 0.0 ? (max_sc_abs / max_sc_scale) : max_sc_abs;
    const bool ok = sp_keys_ok && sp_sc_ok && sp_tk_ok && bad_topk_q == 0 && bad_order_q == 0 &&
                    (c.kind != kIndexer || sparse_q == 0 || avg_blk_ovl >= 98.0);
    std::printf("%s [f16 singlepass] ctx=%7lld stride=%5lld queries=%3lld %-16s: topk_vs_ref=%lld bad_ord=%lld | "
                "top-512 blk overlap=%.3f%% (min %.2f%%), cell overlap=%.3f%% (min %.2f%%) | max score diff=%.3g (rel %.3g)\n",
                ok ? "ok  " : "FAIL", (long long) c.ctx, (long long) max_blocks, (long long) nq, kKindName[c.kind],
                (long long) bad_topk_q, (long long) bad_order_q, avg_blk_ovl, min_blk_ovl, avg_cell_ovl, min_cell_ovl,
                max_sc_abs, max_sc_rel);

    if (ok && run_abba_timing) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1));
        constexpr int N = 5;
        auto time_fn = [&](auto fn) -> float {
            float ms = 0.0f;
            ck(cudaEventRecord(e0));
            for (int r = 0; r < N; ++r) fn();
            ck(cudaEventRecord(e1));
            ck(cudaEventSynchronize(e1));
            ck(cudaEventElapsedTime(&ms, e0, e1));
            return ms / (float) N;
        };
        auto run_tc3 = [&]() {
            k::qsa_block_scores_tc(dp, dd, dq, dt, nq, max_blocks, s, ref_sc, nullptr, active);
            k::qsa_block_topk(ref_sc, dt, nq, max_blocks, cap, s, ref_ids, nullptr, active);
        };
        auto run_tp2 = [&]() {
            k::qsa_two_pass_set_singlepass_for_test(0);
            k::qsa_two_pass_set_test_config(2, 0, 0, 0);
            k::qsa_two_pass_keys(dp, last_nbid, nq_cap, max_blocks, scratch, v2_bytes, nullptr);
            k::qsa_block_scores_two_pass(dp, dd, dq, dt, nq, nq_cap, max_blocks, s, v2_sc, scratch, v2_bytes, nullptr, active);
            k::qsa_block_topk_two_pass(v2_sc, dt, nq, nq_cap, max_blocks, cap, s, v2_ids, scratch, v2_bytes, nullptr);
        };
        auto run_sp1 = [&]() {
            k::qsa_two_pass_set_singlepass_for_test(1);
            k::qsa_two_pass_keys(dp, last_nbid, nq_cap, max_blocks, scratch, sp_bytes, nullptr);
            k::qsa_block_scores_two_pass(dp, dd, dq, dt, nq, nq_cap, max_blocks, s, sp_sc, scratch, sp_bytes, nullptr, active);
            k::qsa_block_topk_two_pass(sp_sc, dt, nq, nq_cap, max_blocks, cap, s, sp_ids, scratch, sp_bytes, nullptr);
        };
        run_tc3(); run_tp2(); run_sp1();
        ck(cudaDeviceSynchronize());
        const float tc_ms = time_fn(run_tc3);
        const float tp_a1 = time_fn(run_tp2), sp_b1 = time_fn(run_sp1), sp_b2 = time_fn(run_sp1), tp_a2 = time_fn(run_tp2);
        const float tp_ms = 0.5f * (tp_a1 + tp_a2), sp_ms = 0.5f * (sp_b1 + sp_b2);
        std::printf("     ABBA score+topk time (ctx=%lld nq=%lld): 3xTF32 %.3f ms | F16_EXACT=2 %.3f ms | "
                    "F16_SINGLEPASS %.3f ms (%.2fx vs F16_EXACT=2, %.2fx vs 3xTF32)\n",
                    (long long) c.ctx, (long long) nq, tc_ms, tp_ms, sp_ms, tp_ms / sp_ms, tc_ms / sp_ms);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    k::qsa_two_pass_set_singlepass_for_test(-1);
    k::qsa_two_pass_set_test_config(-1, -1, -1, -1);
    ck(cudaFree(dp)); ck(cudaFree(dd)); ck(cudaFree(dq)); ck(cudaFree(dt));
    ck(cudaFree(ref_sc)); ck(cudaFree(sp_sc)); ck(cudaFree(v2_sc));
    ck(cudaFree(ref_ids)); ck(cudaFree(sp_ids)); ck(cudaFree(sp_ref_ids)); ck(cudaFree(v2_ids)); ck(cudaFree(scratch));
    return ok;
}

bool run_f16_singlepass_suite() {
    k::qsa_two_pass_set_singlepass_for_test(1);
    const bool min_ok = (std::getenv("STRATA_SELECT_TP_MIN_BLOCKS") != nullptr ||
                         std::getenv("STRATA_SELECT_TWO_PASS_MIN") != nullptr ||
                         k::qsa_two_pass_min_blocks() == 512);
    if (!min_ok) {
        std::fprintf(stderr, "FAIL: STRATA_SELECT_F16_SINGLEPASS default min_blocks=%lld (expected 512)\n",
                     (long long) k::qsa_two_pass_min_blocks());
    }
    k::qsa_two_pass_set_singlepass_for_test(-1);
    const Case sp_cases[] = {
        {2048, 256, kIndexer, false},
        {2100, 256, kIndexer, false},
        {4096, 256, kIndexer, true},
        {8192, 256, kIndexer, false},
        {16384, 256, kIndexer, true},
        {32768, 256, kIndexer, true},
        {32768, 512, kIndexer, false},
        {32768, 256, kNormal, false},
        {20481, 256, kSmall, false},
        {32768, 256, kDup, false},
        {24576, 64, kOverflow, false},
        {65536, 256, kIndexer, false},
    };
    bool ok = min_ok;
    for (const int64_t stride : {(int64_t) 0, (int64_t) 65538}) {
        for (const Case& c : sp_cases) {
            if (c.queries == 512 && stride == 65538) continue;
            ok = run_f16_singlepass_case(c, stride, c.time && stride == 0) && ok;
        }
    }
    ok = run_f16_singlepass_case({32768, 2048, kIndexer, true}, 0, true) && ok;
    k::qsa_two_pass_set_singlepass_for_test(-1);
    k::qsa_two_pass_set_test_config(-1, -1, -1, -1);
    return ok;
}
}  // namespace

int main() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // AMD: the two-pass scorer is CUDA-only (qsa_select.cu builds stubs under HIP), so the engine keeps today's scorer
    std::puts("SKIP: the two-pass scorer is CUDA-only");
    return 77;
#endif
#if defined(_WIN32)
    if (std::getenv("STRATA_SELECT_TWO_PASS") == nullptr) _putenv_s("STRATA_SELECT_TWO_PASS", "1");
#else
    setenv("STRATA_SELECT_TWO_PASS", "1", 0);   // read once, at the first call
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    if (!k::qsa_two_pass_on()) {
        std::puts("FAIL: STRATA_SELECT_TWO_PASS is set to something other than 1");
        return 1;
    }
    const Case cases[] = {
        {2100, 64, kNormal, false},     {4096, 256, kNormal, false},   {9000, 37, kNormal, false},
        {20000, 256, kNormal, false},   {20481, 256, kSmall, false},   {32768, 256, kIndexer, false},
        {40000, 256, kWide, false},     {50000, 200, kNear, false},    {70000, 256, kDup, false},
        {131072, 256, kIndexer, false}, {131075, 129, kNormal, false}, {262144, 256, kIndexer, true},
        {262144, 256, kNormal, true},   {200003, 256, kSmall, false},  {65536, 256, kIndexer, true},
    };
    bool all = true;
    for (const int64_t stride : {(int64_t) 0, (int64_t) 65538})
        for (const Case& c : cases) all = run(c, stride) && all;
    all = run_f16_opt_flags_suite() && all;
    all = run_f16_singlepass_suite() && all;
    if (!all) {
        std::puts("FAIL: the two-pass selection differs from the 3xTF32 scorer's");
        return 1;
    }
    std::puts("PASS: two-pass ids identical to the 3xTF32 scorer's, scored-again blocks bitwise, kept blocks inside the bound");
    return 0;
}
