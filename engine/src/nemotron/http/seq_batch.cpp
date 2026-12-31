// http: multi-sequence continuous batching - the dispatcher thread over the decode slots

#include "http/seq_batch.hpp"

#include "tokenizer/tokenizer.hpp"

namespace strata::nemotron {

namespace {
// strict ascending argmax: the lowest id wins a tie (the qwen4 sampler rule)
int pick_token(const float* lg, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (lg[i] > lg[best]) best = i;
    return best;
}
}  // namespace

SeqBatcher::SeqBatcher(GpuForward* fw, const Tokenizer* tk, int eos, int im_end)
    : fw_(fw), tk_(tk), eos_(eos), im_end_(im_end) {
    slots_.assign((size_t)fw_->n_seqs(), Slot{});
    th_ = std::thread([this] { run(); });
}

SeqBatcher::~SeqBatcher() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void SeqBatcher::submit(const std::vector<int32_t>& prompt, int max_tokens, BatchReply* out) {
    Job j;
    j.prompt = prompt;
    j.max_tokens = max_tokens;
    j.out = out;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pending_.push_back(&j);
    }
    cv_.notify_all();
    std::unique_lock<std::mutex> lk(j.mu);
    j.cv.wait(lk, [&] { return j.done; });
}

void SeqBatcher::finish_slot(int s, bool stop_eos) {
    Slot& sl = slots_[(size_t)s];
    Job* j = sl.job;
    sl.job = nullptr;
    sl.feed = -1;
    if (!j) return;
    j->out->gen = std::move(sl.gen);
    j->out->content = std::move(sl.content);
    j->out->n_gen = sl.n_gen;
    j->out->stop_eos = stop_eos;
    {
        std::lock_guard<std::mutex> lk(j->mu);
        j->done = true;
    }
    j->cv.notify_one();
}

void SeqBatcher::run() {
    const int S = (int)slots_.size();
    const int V = (int)fw_->logits().size();
    std::vector<int32_t> toks((size_t)S);
    std::vector<int> sids((size_t)S);
    for (;;) {
        bool any = false;
        // admit the queued prompts into the free slots (one prompt per free slot, in arrival order)
        for (int s = 0; s < S; ++s) {
            if (slots_[(size_t)s].job) {
                any = true;
                continue;
            }
            Job* j = nullptr;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (stop_) return;
                if (!pending_.empty()) {
                    j = pending_.front();
                    pending_.pop_front();
                }
            }
            if (!j) continue;
            fw_->prefill_seq(s, j->prompt.data(), (int64_t)j->prompt.size());
            Slot& sl = slots_[(size_t)s];
            sl.job = j;
            sl.feed = -1;
            sl.n_gen = 0;
            sl.gen.clear();
            sl.content.clear();
            const int best = pick_token(fw_->logits().data(), V);
            if (best == eos_ || best == im_end_) {
                finish_slot(s, true);   // the solo loop breaks before emitting the stop token
            } else {
                sl.gen.push_back(best);
                sl.content += tk_->piece_bytes(best);
                ++sl.n_gen;
                if (sl.n_gen >= j->max_tokens) finish_slot(s, false);
                else sl.feed = best;
            }
            any = true;
        }
        if (!any) {
            std::unique_lock<std::mutex> lk(mu_);
            if (stop_) return;
            if (pending_.empty()) cv_.wait(lk, [&] { return stop_ || !pending_.empty(); });
            continue;
        }
        // one decode step for all slots that have a token to feed
        int n = 0;
        for (int s = 0; s < S; ++s)
            if (slots_[(size_t)s].job && slots_[(size_t)s].feed >= 0) {
                toks[(size_t)n] = slots_[(size_t)s].feed;
                sids[(size_t)n] = s;
                ++n;
            }
        if (n <= 0) continue;
        fw_->step_batch(toks.data(), sids.data(), n);
        const std::vector<float>& bl = fw_->batch_logits();
        for (int i = 0; i < n; ++i) {
            const int s = sids[(size_t)i];
            Slot& sl = slots_[(size_t)s];
            const int best = pick_token(bl.data() + (size_t)i * (size_t)V, V);
            if (best == eos_ || best == im_end_) {
                finish_slot(s, true);
            } else {
                sl.gen.push_back(best);
                sl.content += tk_->piece_bytes(best);
                ++sl.n_gen;
                if (sl.n_gen >= sl.job->max_tokens) finish_slot(s, false);
                else sl.feed = best;
            }
        }
    }
}

}  // namespace strata::nemotron
