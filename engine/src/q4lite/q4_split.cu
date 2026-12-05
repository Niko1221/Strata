// src/q4lite/q4_split.cu - q4dev: Q4Engine, the forward pass over one or more Q4Stage objects (a layer split over several cards).  See q4_engine.hpp.
#include "q4_engine.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::q4lite {

namespace {
bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
// every Q4Engine call returns with this device current (the last stage's: the drafter runs there)
struct DevGuard {
    int dev;
    explicit DevGuard(int d) : dev(d) {}
    ~DevGuard() { cudaSetDevice(dev); }
};
}  // namespace

Q4Engine::~Q4Engine() { release(); }

// ---- q4dev stage threads: one host thread per stage issues that stage's kernels, so a stage blocked in cudaLaunchKernel (a full launch queue) no longer holds
// back the other card.  Hand-overs keep their two pinned buffers and events; the counters order the event records between the threads (a wait must see the
// record of ITS hand-over, not an older one).
void Q4Engine::stop_threads() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    for (auto& w : wk_) if (w->th.joinable()) w->th.join();
    wk_.clear();
    quit_ = false;
    failed_ = false;
    werr_.clear();
}

void Q4Engine::worker_main(int i) {
    cudaSetDevice(st_[static_cast<size_t>(i)]->device());
    Worker& w = *wk_[static_cast<size_t>(i)];
    for (;;) {
        std::function<bool(std::string&)> fn;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !w.q.empty(); });
            if (w.q.empty()) return;
            fn = std::move(w.q.front());
            w.q.pop_front();
            w.busy = true;
            if (failed_) {   // an earlier job failed: the rest of the queue is dropped (sync() reports the error)
                w.busy = false;
                cv_.notify_all();
                continue;
            }
        }
        std::string e;
        const bool ok = fn(e);
        {
            std::lock_guard<std::mutex> lk(mu_);
            w.busy = false;
            if (!ok && !failed_) { failed_ = true; werr_ = "stage " + std::to_string(i) + ": " + e; }
        }
        cv_.notify_all();
    }
}

void Q4Engine::post(int i, std::function<bool(std::string&)> fn, bool is_fwd) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        Worker& w = *wk_[static_cast<size_t>(i)];
        if (is_fwd) {
            ++w.fwd_posted;
            w.q.push_back([this, i, f = std::move(fn)](std::string& e) {
                const bool ok = f(e);
                std::lock_guard<std::mutex> l2(mu_);
                ++wk_[static_cast<size_t>(i)]->fwd_done;
                return ok;
            });
        } else {
            w.q.push_back(std::move(fn));
        }
    }
    cv_.notify_all();
}

bool Q4Engine::idle_locked() const {
    for (const auto& w : wk_) if (w->busy || !w->q.empty()) return false;
    return true;
}

bool Q4Engine::sync(std::string& err) {
    if (wk_.empty()) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return idle_locked(); });
    if (failed_) { err = werr_; return false; }
    return true;
}

bool Q4Engine::post_last(std::function<bool(std::string&)> fn, std::string& err) {
    if (wk_.empty()) {
        const DevGuard g(st_.back()->device());
        return fn(err);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (failed_) { err = werr_; return false; }
    }
    post(static_cast<int>(st_.size()) - 1, std::move(fn), false);
    return true;
}

bool Q4Engine::wait_cnt(const long Hop::*cnt, int hop, long need) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return failed_ || quit_ || hops_[static_cast<size_t>(hop)].*cnt >= need; });
    return !failed_ && !quit_;
}

void Q4Engine::bump(long Hop::*cnt, int hop) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++(hops_[static_cast<size_t>(hop)].*cnt);
    }
    cv_.notify_all();
}

void Q4Engine::release() {
    stop_threads();
    for (Hop& h : hops_) {
        for (int b = 0; b < 2; ++b) {
            if (h.h_pinned[b]) cudaFreeHost(h.h_pinned[b]);
            if (h.ev_h[b]) cudaEventDestroy(h.ev_h[b]);
            if (h.ev_used[b]) cudaEventDestroy(h.ev_used[b]);
        }
    }
    hops_.clear();
    if (k_pinned) { cudaFreeHost(k_pinned); k_pinned = nullptr; }
    if (ev_k) { cudaEventDestroy(ev_k); ev_k = nullptr; }
}

bool Q4Engine::set_stages(const std::vector<Q4Stage*>& stages, std::string& err) {
    release();
    st_ = stages;
    if (st_.empty()) { err = "engine: no stages"; return false; }
    const Q4Stage& last = *st_.back();
    if (!last.is_last()) { err = "engine: the last stage does not end with the last layer"; return false; }
    if (!st_.front()->is_first()) { err = "engine: the first stage does not start at layer 0"; return false; }
    for (size_t i = 0; i + 1 < st_.size(); ++i)
        if (st_[i]->opt.layer_end != st_[i + 1]->opt.layer_begin) { err = "engine: the stages' layers do not join"; return false; }
    opt = last.opt;
    hd_ = static_cast<size_t>(last.model().cfg.hcD());
    const DevGuard g(last.device());
    hops_.resize(st_.size() - 1);
    const size_t hb = static_cast<size_t>(opt.max_tokens) * hd_ * sizeof(float);
    for (size_t i = 0; i + 1 < st_.size(); ++i)
        for (int b = 0; b < 2; ++b) {
            if (!ck(cudaSetDevice(st_[i]->device()), "cudaSetDevice", err) ||
                !ck(cudaHostAlloc(reinterpret_cast<void**>(&hops_[i].h_pinned[b]), hb, cudaHostAllocPortable), "pinned streams buffer", err) ||
                !ck(cudaEventCreateWithFlags(&hops_[i].ev_h[b], cudaEventDisableTiming), "event", err) ||
                !ck(cudaSetDevice(st_[i + 1]->device()), "cudaSetDevice", err) ||
                !ck(cudaEventCreateWithFlags(&hops_[i].ev_used[b], cudaEventDisableTiming), "event", err))
                return false;
        }
    if (st_.size() > 1) {
        if (!ck(cudaSetDevice(last.device()), "cudaSetDevice", err) || !ck(cudaHostAlloc(reinterpret_cast<void**>(&k_pinned), 64, cudaHostAllocPortable), "pinned keep", err) ||
            !ck(cudaEventCreateWithFlags(&ev_k, cudaEventDisableTiming), "event", err))
            return false;
        const char* th = std::getenv("STRATA_Q4_STAGE_THREADS");
        if (!(th && th[0] == '0') && !std::getenv("STRATA_Q4_NO_PIPE")) {
            for (size_t i = 0; i < st_.size(); ++i) wk_.push_back(std::make_unique<Worker>());
            for (size_t i = 0; i < st_.size(); ++i) wk_[i]->th = std::thread([this, i] { worker_main(static_cast<int>(i)); });
            std::fprintf(stderr, "q4dev: %zu stage threads\n", st_.size());
        }
    }
    return true;
}

bool Q4Engine::hop_out(int i, long seq, int N, std::string& err) {
    Q4Stage& a = *st_[static_cast<size_t>(i)];
    Hop& h = hops_[static_cast<size_t>(i)];
    const size_t bytes = static_cast<size_t>(N) * hd_ * sizeof(float);
    const int t = static_cast<int>(seq & 1);
    // the buffer of this turn was last read by stage i + 1 two hand-overs ago (ev_used: a no-op before its first record)
    return ck(cudaSetDevice(a.device()), "cudaSetDevice", err) &&
           ck(cudaStreamWaitEvent(a.stream(), h.ev_used[t], 0), "event wait", err) &&
           ck(cudaMemcpyAsync(h.h_pinned[t], a.io_streams(), bytes, cudaMemcpyDeviceToHost, a.stream()), "streams D2H", err) &&
           ck(cudaEventRecord(h.ev_h[t], a.stream()), "event record", err);
}
bool Q4Engine::hop_in(int i, long seq, int N, std::string& err) {
    Q4Stage& b = *st_[static_cast<size_t>(i) + 1];
    Hop& h = hops_[static_cast<size_t>(i)];
    const size_t bytes = static_cast<size_t>(N) * hd_ * sizeof(float);
    const int t = static_cast<int>(seq & 1);
    return ck(cudaSetDevice(b.device()), "cudaSetDevice", err) &&
           ck(cudaStreamWaitEvent(b.stream(), h.ev_h[t], 0), "event wait", err) &&
           ck(cudaMemcpyAsync(b.io_streams(), h.h_pinned[t], bytes, cudaMemcpyHostToDevice, b.stream()), "streams H2D", err) &&
           ck(cudaEventRecord(h.ev_used[t], b.stream()), "event record", err);
}
// on the calling thread, with every stage thread idle
bool Q4Engine::pass_streams(int i, int N, std::string& err) {
    const long seq = hops_[static_cast<size_t>(i)].seq++;
    if (!hop_out(i, seq, N, err) || !hop_in(i, seq, N, err)) return false;
    bump(&Hop::h_cnt, i);
    bump(&Hop::used_cnt, i);
    return true;
}

bool Q4Engine::pass_keep(std::string& err) {
    if (!sync(err)) return false;
    Q4Stage& last = *st_.back();
    if (!ck(cudaSetDevice(last.device()), "cudaSetDevice", err) ||
        !ck(cudaMemcpyAsync(k_pinned, last.keep_dev(), sizeof(int), cudaMemcpyDeviceToHost, last.stream()), "keep D2H", err) ||
        !ck(cudaEventRecord(ev_k, last.stream()), "event record", err))
        return false;
    for (size_t i = 0; i + 1 < st_.size(); ++i) {
        Q4Stage& s = *st_[i];
        if (!ck(cudaSetDevice(s.device()), "cudaSetDevice", err) || !ck(cudaStreamWaitEvent(s.stream(), ev_k, 0), "event wait", err) ||
            !ck(cudaMemcpyAsync(s.keep_dev(), k_pinned, sizeof(int), cudaMemcpyHostToDevice, s.stream()), "keep H2D", err) || !s.commit_launch(err))
            return false;
    }
    return true;
}

void Q4Engine::set_graphs(bool on) {
    std::string e;
    sync(e);
    for (Q4Stage* s : st_) { cudaSetDevice(s->device()); s->set_graphs(on); }
    cudaSetDevice(st_.back()->device());
}
void Q4Engine::reset() {
    std::string e;
    sync(e);
    for (Q4Stage* s : st_) { cudaSetDevice(s->device()); s->reset(); }
    cudaSetDevice(st_.back()->device());
}
void Q4Engine::set_loop_bypass(bool b) { std::string e; sync(e); for (Q4Stage* s : st_) s->set_loop_bypass(b); }
bool Q4Engine::loop_loaded() const { return st_.back()->loop_loaded(); }
int Q4Engine::pos() const {
    if (!wk_.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        const Worker& lw = *wk_.back();
        if (lw.fwd_posted != lw.fwd_done) return lpos_;
    }
    return st_.back()->pos();
}
int Q4Engine::vocab() const { return st_.back()->vocab(); }
void Q4Engine::hint_next(const int* ids, int n) {
    if (ids && n > 0) hint_.assign(ids, ids + n);
    else hint_.clear();
}

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    const DevGuard g(st_.back()->device());
    double ms = 0;
    const int n = static_cast<int>(st_.size());
    if (!wk_.empty() && N > 1 && n_logits == 0 && !argmax_out && !opt.capture && !opt.profile) {
        // a prompt chunk: queued on the stage threads (at most two chunks ahead of the last stage)
        std::vector<long> seqs(static_cast<size_t>(n - 1));
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return failed_ || wk_.back()->fwd_posted - wk_.back()->fwd_done < 2; });
            if (failed_) { err = werr_; return false; }
            // the position after every queued chunk: only forward jobs move it (a queued snapshot or drafter step does not), so the base is the last stage's own
            // position when none of them is pending there (a snapshot queued at a request's start left the stale lpos_ of the previous request in use)
            const Worker& lw = *wk_.back();
            lpos_ = (lw.fwd_posted == lw.fwd_done ? st_.back()->pos() : lpos_) + N;
        }
        for (int h = 0; h + 1 < n; ++h) seqs[static_cast<size_t>(h)] = hops_[static_cast<size_t>(h)].seq++;
        auto ids_c = std::make_shared<std::vector<int>>(ids, ids + N);
        auto hint_c = std::make_shared<std::vector<int>>(std::move(hint_));
        hint_.clear();
        for (int i = 0; i < n; ++i) {
            const long in_seq = i > 0 ? seqs[static_cast<size_t>(i - 1)] : -1, out_seq = i + 1 < n ? seqs[static_cast<size_t>(i)] : -1;
            post(i, [this, i, n, N, in_seq, out_seq, ids_c, hint_c](std::string& e) {
                Q4Stage& S = *st_[static_cast<size_t>(i)];
                if (i > 0) {
                    if (!wait_cnt(&Hop::h_cnt, i - 1, in_seq + 1)) { e = "aborted"; return false; }
                    if (!hop_in(i - 1, in_seq, N, e)) return false;
                    bump(&Hop::used_cnt, i - 1);
                }
                if (!ck(cudaSetDevice(S.device()), "cudaSetDevice", e)) return false;
                S.hint_next(hint_c->empty() ? nullptr : hint_c->data(), static_cast<int>(hint_c->size()));
                S.defer_sync = true;
                const bool ok = S.forward(ids_c->data(), N, 0, nullptr, e);
                S.defer_sync = false;
                if (!ok) return false;
                if (i + 1 < n) {
                    if (!wait_cnt(&Hop::used_cnt, i, out_seq - 1)) { e = "aborted"; return false; }   // the record of hand-over out_seq - 2 (the same buffer) is issued
                    if (!hop_out(i, out_seq, N, e)) return false;
                    bump(&Hop::h_cnt, i);
                }
                return true;
            }, true);
        }
        last_forward_ms = 0;
        return true;
    }
    if (!sync(err)) return false;
    for (int i = 0; i < n; ++i) {
        const bool last = i == n - 1;
        if (i > 0 && !pass_streams(i - 1, N, err)) return false;
        if (!ck(cudaSetDevice(st_[static_cast<size_t>(i)]->device()), "cudaSetDevice", err)) return false;
        Q4Stage& S = *st_[static_cast<size_t>(i)];
        // q4dev: a prompt chunk without logits does not wait for the GPU: stage i reads the next chunk while stage i + 1 is still on this one
        S.defer_sync = n > 1 && N > 1 && n_logits == 0 && !argmax_out && !std::getenv("STRATA_Q4_NO_PIPE");
        if (!hint_.empty()) S.hint_next(hint_.data(), static_cast<int>(hint_.size()));
        static const bool sprof = std::getenv("STRATA_Q4_SPLIT_PROF") != nullptr;
        static double host_ms[8] = {0};
        static long calls = 0;
        const auto th = std::chrono::steady_clock::now();
        const bool ok = S.forward(ids, N, last ? n_logits : 0, last ? logits : nullptr, err, last ? argmax_out : nullptr);
        S.defer_sync = false;
        if (sprof && N > 1) {
            host_ms[i] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th).count();
            if (last && ++calls % 8 == 0) std::fprintf(stderr, "q4dev split prof: %ld prompt chunks, host ms in forward: stage0 %.0f stage1 %.0f\n", calls, host_ms[0], host_ms[1]);
        }
        if (!ok) return false;
        ms += S.last_forward_ms;
    }
    hint_.clear();
    last_forward_ms = ms;
    return true;
}

bool Q4Engine::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    const int n = static_cast<int>(st_.size());
    for (int i = 0; i < n; ++i) {
        if (i > 0 && !pass_streams(i - 1, N, err)) return false;
        if (!ck(cudaSetDevice(st_[static_cast<size_t>(i)]->device()), "cudaSetDevice", err)) return false;
        if (!st_[static_cast<size_t>(i)]->forward_spec(ids, N, i == n - 1 ? argmax_out : nullptr, err)) return false;
    }
    return true;
}

bool Q4Engine::spec_commit(int n_keep, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    for (Q4Stage* s : st_) {
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->spec_commit(n_keep, err)) return false;
    }
    return true;
}

bool Q4Engine::window_ok(int N) const {
    for (const Q4Stage* s : st_) if (!s->window_ok(N)) return false;
    return true;
}

bool Q4Engine::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    const int n = static_cast<int>(st_.size());
    for (int i = 0; i < n; ++i) {
        const bool last = i == n - 1;
        if (i > 0 && !pass_streams(i - 1, N, err)) return false;
        if (!ck(cudaSetDevice(st_[static_cast<size_t>(i)]->device()), "cudaSetDevice", err)) return false;
        if (!st_[static_cast<size_t>(i)]->spec_launch(ids, N, err, last ? sample : true)) return false;   // before the last: the verify only
    }
    if (n > 1 && !sample && !pass_keep(err)) return false;   // greedy: the others commit with the last stage's count
    return true;
}

bool Q4Engine::spec_logits(float* host, int N, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    cudaSetDevice(st_.back()->device());
    return st_.back()->spec_logits(host, N, err);
}

bool Q4Engine::spec_commit_keep(int keep, int next_tok, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    for (Q4Stage* s : st_) {
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->spec_commit_keep(keep, next_tok, err)) return false;
    }
    return true;
}

void Q4Engine::spec_finish(int keep) {
    std::string e;
    sync(e);
    for (Q4Stage* s : st_) { cudaSetDevice(s->device()); s->spec_finish(keep); }
    cudaSetDevice(st_.back()->device());
}

Q4Engine::SpecDev Q4Engine::spec_dev() const { return st_.back()->spec_dev(); }
const float* Q4Engine::streams_dev() const { return st_.back()->streams_dev(); }
cudaStream_t Q4Engine::stream() const { return st_.back()->stream(); }
const std::map<std::string, std::vector<float>>& Q4Engine::captures() const { return st_.back()->captures(); }

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    cudaSetDevice(st_.back()->device());
    return st_.back()->last_streams(out, rows, err);
}

std::string Q4Engine::profile_report(bool reset) {
    std::string e;
    sync(e);
    if (st_.size() == 1) return st_.back()->profile_report(reset);
    std::string r;
    for (size_t i = 0; i < st_.size(); ++i)
        r += "  [stage " + std::to_string(i) + ": layers " + std::to_string(st_[i]->opt.layer_begin) + ".." + std::to_string(st_[i]->opt.layer_end - 1) + ", device " +
             std::to_string(st_[i]->device()) + "]\n" + st_[i]->profile_report(reset);
    return r;
}

// ---- conversation cache: the stages' blobs one after the other
size_t Q4Engine::snap_bytes() const {
    size_t b = 0;
    for (const Q4Stage* s : st_) b += s->snap_bytes();
    return b;
}
bool Q4Engine::snap_save(uint8_t* host, std::string& err) {
    const DevGuard g(st_.back()->device());
    size_t off = 0;
    if (!wk_.empty()) {   // queued behind the stages' chunks (the buffer must stay alive until sync())
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (failed_) { err = werr_; return false; }
        }
        const int expect = pos();   // the position the caller records this snapshot under
        for (size_t i = 0; i < st_.size(); ++i) {
            Q4Stage* s = st_[i];
            uint8_t* p = host + off;
            post(static_cast<int>(i), [s, p, i, expect](std::string& e) {
                if (s->pos() != expect) {   // never a snapshot under a wrong position: a bad header makes snap_load refuse it (the prompt is read again)
                    std::fprintf(stderr, "q4dev cache: stage %zu is at %d, not %d: snapshot dropped\n", i, s->pos(), expect);
                    std::memset(p, 0, 16);
                    return true;
                }
                return s->snap_save(p, e);
            }, false);
            off += s->snap_bytes();
        }
        return true;
    }
    for (Q4Stage* s : st_) {
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->snap_save(host + off, err)) return false;
        off += s->snap_bytes();
    }
    return true;
}
bool Q4Engine::snap_load(const uint8_t* host, int& pos_out, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    size_t off = 0;
    int p0 = -1;
    for (Q4Stage* s : st_) {
        int p = 0;
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->snap_load(host + off, p, err)) return false;
        if (p0 >= 0 && p != p0) { err = "snapshot: the stages disagree on the position"; return false; }
        p0 = p;
        off += s->snap_bytes();
    }
    pos_out = p0;
    return true;
}
size_t Q4Engine::kv_bytes(int pos) const {
    size_t b = 0;
    for (const Q4Stage* s : st_) b += s->kv_bytes(pos);
    return b;
}
bool Q4Engine::kv_save(int pos, uint8_t* host, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    size_t off = 0;
    for (Q4Stage* s : st_) {
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->kv_save(pos, host + off, err)) return false;
        off += s->kv_bytes(pos);
    }
    return true;
}
bool Q4Engine::kv_load(int pos, const uint8_t* host, std::string& err) {
    if (!sync(err)) return false;
    const DevGuard g(st_.back()->device());
    size_t off = 0;
    for (Q4Stage* s : st_) {
        if (!ck(cudaSetDevice(s->device()), "cudaSetDevice", err) || !s->kv_load(pos, host + off, err)) return false;
        off += s->kv_bytes(pos);
    }
    return true;
}

}  // namespace strata::q4lite
