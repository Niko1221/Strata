// src/core/mtp_chats.cpp - the draft layer for several chats at once, STRATA_CHATS_DRAFTS and STRATA_CHATS_CTX (core/chats.hpp).
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// draft_slots() (mtp.cpp) drafts for all chats in one pass, but it always makes the asked number of drafts, runs one pass per accepted row with a host wait
// in between, launches every kernel by itself unless exactly 16, 32, 64 or all its chats draft, and reads the whole draft vocabulary each time.  Here:
//   * the accepted rows of all chats go through the layer's front in one pass (they only write K/V, each into its own cell);
//   * the chain is one captured graph per step and set of chats, from the third time that set drafts;
//   * after a step the caller sees the drafts and their probabilities and says whether another one is worth it;
//   * the two-tier draft vocabulary is used as a single chat uses it: the large part is read while one of the chats needs it;
//   * a chat whose next drafts come from the lookup takes part in the first pass only, so its drafter keeps its context.
// Drafts are guesses: whatever this file computes, the verifier decides every token.
#include "strata/core/chats.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/chats_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/cpu_relax.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

#if STRATA_CHATS_BUILT

bool MtpDrafter::can_draft_chats(const BatchSlotDraft* items, int n_items, int n_drafts) const {
    if (!can_draft_rows(items, n_items, n_drafts, kChatDrafts, chats::kRowsPerChat)) return false;
    if (n_items > std::min(max_t_, strata::kernels::kQsaAttnMaxSlots) || !st_.kv_int8 || st_.kv_q4) return false;
    for (int i = 0; i < n_items; ++i)
        if (items[i].slot->st_.shared_kv || !items[i].slot->kv_only_slot_) return false;   // (their pages, their own buffers: draft_slots)
    return true;
}

bool MtpDrafter::draft_chats(const BatchSlotDraft* items, int n_items, int most, int sure, const std::function<bool(int)>& more, int& done, std::string& err) {
    using namespace strata::kernels;
    using Clock = std::chrono::steady_clock;
    done = 0;
    if (!decode_ready(err)) return false;
    if (!can_draft_chats(items, n_items, std::max(1, most))) { err = "mtp chats: preconditions not met"; return false; }
    const OnDevice on_device(device_);
    const KqpFastDraftScope fast(kqp_parallel_active());   // a drafter: the verifier checks every token
    if (!drain_pending(err) || !ensure_batch_mtp_buffers(err, items[0].slot->cap_)) return false;
    const int M = bm_max_t_;
    const int64_t NH = g_->n_head, NKV = g_->n_head_kv, HCN = g_->hc * g_->n_embd;
    if (h_bm_rows_ == nullptr) {
        void* h = nullptr;
        void* d = nullptr;
        const size_t bytes = (size_t) (2 * M) * sizeof(const float*) + 64;
        if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**) &m_bm_rows_, h, 0) != cudaSuccess ||
            cudaMalloc(&d, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (h != nullptr) cudaFreeHost(h);
            err = "mtp chats: no memory for the row table";
            return false;
        }
        std::memset(h, 0, bytes);
        h_bm_rows_ = (const float**) h;
        bm_rows_ = (const float**) d;
    }
    const auto t0 = Clock::now();

    // the chats in the order of their drafters, so that a set of chats finds its graphs however the step held them
    std::vector<int> order((size_t) n_items), chain;
    for (int i = 0; i < n_items; ++i) order[(size_t) i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return items[a].slot < items[b].slot; });
    int tier = 0;
    for (const int i : order) {
        const BatchSlotDraft& it = items[i];
        tier = std::max(tier, it.slot->vocab_tier_.step_round(it.tokens, it.keep));
        if (!it.rows_only && most > 0) chain.push_back(i);
    }
    auto put_step = [&](int row, int64_t cell) {
        int32_t* st = h_bm_step_ + (size_t) row * 4;
        st[0] = (int32_t) cell;
        st[1] = (int32_t) (cell + 1);
        st[2] = (int32_t) ((cell + 1) / 4);
        st[3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_bm_pos_[row * NH + h] = (int32_t) cell;
        for (int64_t h = 0; h < NKV; ++h) h_bm_pos_kv_[row * NKV + h] = (int32_t) cell;
    };
    auto failed = [&](const char* what) {
        err = std::string("mtp chats: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };

    // ---- the chain's inputs, all steps at once: rows M .. (1 + d) * M + i.  Before the first pass, whose rows are 0 .. M - 1
    const int A = (int) chain.size();
    QsaState* states[kQsaAttnMaxSlots] = {};
    int64_t window = 0, cap = 0;
    for (int i = 0; i < A; ++i) {
        const BatchSlotDraft& it = items[chain[(size_t) i]];
        const int a = it.keep - 1;
        states[i] = &it.slot->kv_state_rw();
        window = it.slot->window_;
        cap = it.slot->cap_;
        h_bm_tok_[M + i] = it.tokens[a];
        h_bm_rows_[M + i] = it.R_rows + (size_t) a * (size_t) HCN;
        h_bm_floor_[i] = (int32_t) std::min<int64_t>(it.slot->cell_floor(), 0x7fffffff);
        for (int d = 0; d < most; ++d) {
            put_step((1 + d) * M + i, it.pos0 + a + d);
            h_bm_out_[d * M + i] = -1;
            std::memset(&h_bm_prob_[d * M + i], 0xff, sizeof(float));   // (a NaN no probability is)
        }
    }

    // ---- the accepted rows: K/V only, any number of them per chat in one launch, as each has a cell of its own
    {
        QsaState* st_rows[kQsaAttnMaxSlots] = {};
        int n = 0;
        auto launch = [&]() -> bool {
            if (n == 0) return true;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            const MappedCopy in[5] = {{bm_tok_, m_bm_tok_, n}, {bm_step_, m_bm_step_, (int64_t) n * 4}, {bm_pos_, m_bm_pos_, n * NH}, {bm_pos_kv_, m_bm_pos_kv_, n * NKV},
                                      {bm_rows_, m_bm_rows_, (int64_t) n * 2}};
            copy_from_mapped_multi(in, 5, cs_);
            gather_rows_indirect_f32(bm_rows_, bm_Rin_cu_, n, HCN, cs_);
            if (!record_front_slots(n, bm_tok_, bm_step_, bm_pos_, bm_Rin_cu_, st_rows, cs_, err, bm_pos_kv_)) return false;
            n = 0;
            return true;
        };
        const int most_rows = std::min(M, kQsaAttnMaxSlots);
        for (const int i : order) {
            const BatchSlotDraft& it = items[i];
            const int rows = it.rows_only || most <= 0 ? it.keep : it.keep - 1;
            for (int c = 0; c < rows; ++c) {
                if (n == most_rows) {   // more than the buffers hold: the staging is read before it is written again
                    if (!launch()) return false;
                    if (cudaStreamSynchronize(cs_) != cudaSuccess) return failed("the accepted rows");
                }
                h_bm_tok_[n] = it.tokens[c];
                h_bm_rows_[n] = it.R_rows + (size_t) c * (size_t) HCN;
                put_step(n, it.pos0 + c);
                st_rows[n++] = &it.slot->kv_state_rw();
            }
        }
        if (!launch()) return false;
    }

    // ---- the chain
    bm_head_rows_ = vocab_tier_.enabled() ? vocab_tier_.rows_for_tier(tier) : 0;
    struct AllRows { int64_t& r; ~AllRows() { r = 0; } } all_rows{bm_head_rows_};
    static const bool no_graphs = [] { const char* v = std::getenv("STRATA_BATCH_MTP_NOGRAPH"); return v != nullptr && v[0] != '\0' && v[0] != '0'; }();
    std::vector<uintptr_t> key;
    bool graphs = false;
    if (A > 0) {
        key = {(uintptr_t) 0x43484154u, (uintptr_t) 0, (uintptr_t) A, (uintptr_t) bm_head_rows_, (uintptr_t) ((uint64_t) window ^ ((uint64_t) cap << 24))};
        for (int i = 0; i < A; ++i) key.push_back((uintptr_t) states[i]);
        graphs = !no_graphs && ++bm_seen_[key] > 2;
    }
    // step d: the first reads the accepted rows' residuals and tokens, the others what the step before left in R_ and out_ids_
    auto record = [&](int d) -> bool {
        int32_t* st = bm_step_ + (size_t) (1 + d) * M * 4;
        int32_t* ps = bm_pos_ + (size_t) (1 + d) * M * NH;
        int32_t* pk = bm_pos_kv_ + (size_t) (1 + d) * M * NKV;
        MappedCopy in[6] = {{st, m_bm_step_ + (size_t) (1 + d) * M * 4, (int64_t) A * 4}, {ps, m_bm_pos_ + (size_t) (1 + d) * M * NH, A * NH},
                            {pk, m_bm_pos_kv_ + (size_t) (1 + d) * M * NKV, A * NKV}};
        int n = 3;
        if (d == 0) {
            in[n++] = {bm_tok_ + M, m_bm_tok_ + M, A};
            in[n++] = {bm_floor_, m_bm_floor_, A};
            in[n++] = {bm_rows_ + M, m_bm_rows_ + M, (int64_t) A * 2};
        }
        copy_from_mapped_multi(in, n, cs_);
        if (d == 0) gather_rows_indirect_f32(bm_rows_ + M, bm_Rin_acc_, A, HCN, cs_);
        return record_front_slots(A, d == 0 ? bm_tok_ + M : out_ids_, st, ps, d == 0 ? bm_Rin_acc_ : R_, states, cs_, err, pk) &&
               record_rest_slots(A, st, ps, states, cs_, err, window, cap, d, bm_floor_);
    };
    auto step_graph = [&](int d, cudaGraphExec_t& exec) -> bool {   // false: only an error that ends the run
        exec = nullptr;
        key[1] = (uintptr_t) d;
        const auto it = bm_graphs_.find(key);
        if (it != bm_graphs_.end()) {
            bm_used_[key] = ++bm_tick_;
            exec = it->second;
            return true;
        }
        if (bm_graphs_.size() >= 96) {   // the one not used for the longest time goes
            auto victim = bm_used_.begin();
            for (auto u = bm_used_.begin(); u != bm_used_.end(); ++u) if (u->second < victim->second) victim = u;
            (void) cudaStreamSynchronize(cs_);
            const auto g = bm_graphs_.find(victim->first);
            if (g != bm_graphs_.end()) { cudaGraphExecDestroy(g->second); bm_graphs_.erase(g); }
            bm_used_.erase(victim);
        }
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return failed("begin capture");
        const bool ok = record(d);
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        cudaGraphExec_t got = nullptr;
        const cudaError_t ie = !ok || ce != cudaSuccess ? cudaErrorUnknown : cudaGraphInstantiate(&got, graph, 0);
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (!ok) return false;
        if (ie != cudaSuccess) {   // no room: this set of chats goes on without graphs
            (void) cudaGetLastError();
            graphs = false;
            return true;
        }
        if (cudaGraphUpload(got, cs_) != cudaSuccess) (void) cudaGetLastError();
        bm_graphs_[key] = got;
        bm_used_[key] = ++bm_tick_;
        exec = got;
        return true;
    };
    auto launch_step = [&](int d) -> bool {
        cudaGraphExec_t exec = nullptr;
        if (graphs && !step_graph(d, exec)) return false;
        if (exec != nullptr) {
            if (cudaGraphLaunch(exec, cs_) != cudaSuccess) return failed("launch");
        } else if (!record(d)) {
            return false;
        }
        (void) cudaStreamQuery(cs_);   // (Windows: submit now)
        return true;
    };

    // host side: the n-gram table's rows of the next tokens, fetched while the card drafts (as draft_slots does)
    int32_t ple_prev[kQsaAttnMaxSlots][2] = {};
    SessionState* ple_ss[kQsaAttnMaxSlots] = {};
    auto fetch_ple = [&](int i, int32_t tok) {
        SessionState* pss = ple_ss[i];
        if (pss == nullptr || tok < 0) return;
        uint32_t rows16[PLE_N_HEADS];
        ngram_rows(&tok, ple_prev[i], 1, pss->ple.consts, rows16);
        ple_prev[i][0] = ple_prev[i][1];
        ple_prev[i][1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    if (A > 0) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        int launched = 0;
        sure = std::clamp(sure, 1, most);
        for (; launched < sure; ++launched)
            if (!launch_step(launched)) return false;
        for (int i = 0; i < A; ++i) {
            const BatchSlotDraft& it = items[chain[(size_t) i]];
            SessionState* pss = it.slot->ple_session();
            if (pss == nullptr || !pss->ple.ready() || pss->ple.table == nullptr) continue;
            ple_ss[i] = pss;
            ple_prev[i][0] = pss->ple_prev[0];
            ple_prev[i][1] = pss->ple_prev[1];
            fetch_ple(i, it.tokens[it.keep - 1]);
        }
        progress_at("mtp chats: waiting for the GPU");
        for (int d = 0; d < launched; ++d) {
            for (int i = 0; i < A; ++i) {
                volatile const int32_t* tok = h_bm_out_ + d * M + i;
                volatile const uint32_t* p = (volatile const uint32_t*) h_bm_prob_ + d * M + i;
                uint32_t spins = 0;
                bool ended = false;
                while (*tok == -1 || *p == 0xffffffffu) {
                    strata_cpu_pause();
                    if (ended) { err = "mtp chats: a step ended without its drafts"; return false; }
                    if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) {
                        if (cudaStreamSynchronize(cs_) != cudaSuccess) return failed("the chain");
                        ended = true;   // everything has run: one more look
                    }
                }
                strata_load_fence();
                const BatchSlotDraft& it = items[chain[(size_t) i]];
                it.out_drafts[d] = *tok;
                if (it.out_prob != nullptr) it.out_prob[d] = ((volatile const float*) h_bm_prob_)[d * M + i];
                fetch_ple(i, it.out_drafts[d]);
            }
            done = d + 1;
            // (The place to start the next check early: with the launch of step most - 1 every chat of the chain is going to have all its drafts, so when the
            // caller sends them all whatever they are, the rows of the next step are known here, one step of the chain before their last tokens.)
            if (done == launched && launched < most && more(done) && !launch_step(launched++)) return false;
        }
    }
    // the verifier's next step overwrites the residual rows this one read, and the next round these inputs
    if (cudaStreamSynchronize(cs_) != cudaSuccess) return failed("sync");
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    for (int i = 0; i < n_items; ++i) {
        items[i].slot->ms_draft += ms / (double) n_items;
        ++items[i].slot->rounds;
    }
    return true;
}

namespace {
strata::kernels::KvQ8Pools q8_pools(const QsaState& s) { return {s.k_q, s.v_q, s.k_scale, s.v_scale, s.page_table}; }
bool q8_plain(const QsaState& s) {
    return s.kv_int8 && !s.kv_q4 && !s.kv_hybrid && s.kv_mode != 1 && !s.shared_kv && s.k_q && s.v_q && s.k_scale && s.v_scale && s.page_table;
}
}  // namespace

int64_t MtpDrafter::take_context(MtpDrafter& main, int64_t from, int64_t upto) {
    if (!chats::context() || upto <= 0 || main.kv_skipped_ || kv_skipped_ || window_ <= 0 || main.device_ != device_ || main.cs_ == nullptr ||
        !q8_plain(st_) || !q8_plain(main.st_) || st_.kv_rot != main.st_.kv_rot || upto > st_.max_cells || upto > main.st_.max_cells)
        return upto;
    const strata::kernels::QsaShapes s = qsa_shapes(*g_);
    from = std::max<int64_t>({from, (int64_t) 0, upto - window_, main.window_ > 0 ? upto - main.window_ : 0});
    vocab_tier_.hold_rounds = main.vocab_tier_.hold_rounds;
    vocab_tier_.active_tier = main.vocab_tier_.active_tier;
    if (from >= upto) return upto;
    const OnDevice on_device(device_);
    strata::kernels::kv_copy_cells_q8(q8_pools(main.st_), q8_pools(st_), from, upto - from, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, main.cs_);
    return from;
}

int64_t MtpDrafter::give_context(MtpDrafter& main, int64_t upto, int64_t top) {
    if (!chats::context() || upto <= 0 || main.kv_skipped_ || kv_skipped_ || window_ <= 0 || main.device_ != device_ || main.cs_ == nullptr ||
        !q8_plain(st_) || !q8_plain(main.st_) || st_.kv_rot != main.st_.kv_rot || upto > st_.max_cells || upto > main.st_.max_cells)
        return upto;
    const strata::kernels::QsaShapes s = qsa_shapes(*g_);
    const int64_t from = std::max<int64_t>({cell_floor_, (int64_t) 0, upto - window_, top - st_.n_slots * s.page_size});   // (older cells: the ring has gone over them)
    main.vocab_tier_.hold_rounds = vocab_tier_.hold_rounds;
    main.vocab_tier_.active_tier = vocab_tier_.active_tier;
    if (from >= upto) return upto;
    const OnDevice on_device(device_);
    strata::kernels::kv_copy_cells_q8(q8_pools(st_), q8_pools(main.st_), from, upto - from, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, main.cs_);
    return from;
}

#endif  // STRATA_CHATS_BUILT

}  // namespace strata::core
